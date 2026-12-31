// The x86-64 translator against the interpreter. Random blocks run once through each, from the same registers and memory; then
// X0..X30, SP, PC, NZCV, V0..V31, the exception registers, the instruction count and RAM have to be equal.
// Directed cases follow: TLB maintenance, permission changes, self-modifying code, and several CPUs at once.
//
//   X86JitDiffTest [cases] [seed]
#include "../src/Platform/X86Jit.hpp"
#include "Clock.hpp"
#include "CpuState.hpp"
#include "Decoder.hpp"
#include "Exception.hpp"
#include "Interpreter.hpp"
#include "Memory.hpp"
#include "Mmio.hpp"
#include "Mmu.hpp"
#include "Pac.hpp"
#include "SysReg.hpp"

#include <algorithm>
#include <chrono>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <atomic>
#include <string>
#include <vector>

using namespace Types;
using Decoder::Op;

static constexpr U64 RAM_BASE = 0x80000000ull;
static constexpr U64 RAM_SIZE = 64ull << 20;
static constexpr U64 TABLES = RAM_BASE;
static constexpr U64 CODE_PHYS = RAM_BASE + (1ull << 20);
static constexpr U64 CODE_BYTES = 1ull << 20;
static constexpr U64 VECTOR_PHYS = RAM_BASE + (3ull << 20);
static constexpr U64 DATA_PHYS = RAM_BASE + (4ull << 20);
static constexpr U32 DATA_PAGES = 8;
static constexpr U64 KERNEL_CODE = 0xFFFFFFC008000000ull;
static constexpr U64 KERNEL_VECTORS = KERNEL_CODE + CODE_BYTES;
static constexpr U64 KERNEL_ALIAS = KERNEL_CODE + (2ull << 20); // the code again, writable
static constexpr U64 KERNEL_DATA = 0xFFFFFFC009000000ull;
static constexpr U64 USER_CODE = 0x0000005500000000ull;
static constexpr U64 USER_DATA = 0x0000005600000000ull;
static constexpr U32 HVC = 0xD4000002u;
static constexpr U32 JIT_CORE = 0;
static constexpr U32 REFERENCE_CORE = 8;
static constexpr U32 CPUS = 4;

static CpuState::Core gCores[Types::NUM_CORES];
static U64 gState = 1;
static U32 gFailures = 0;
static U64 gOpCount[0x3000];

static U64 Random()
{
    gState ^= gState << 13;
    gState ^= gState >> 7;
    gState ^= gState << 17;
    return gState * 0x2545F4914F6CDD1Dull;
}
static U32 Below(U32 n) { return static_cast<U32>((Random() >> 32) % n); }
static bool Chance(U32 percent) { return Below(100) < percent; }

static U8* Host(U64 phys) { return static_cast<U8*>(Memory::ResolveHost(phys, 1)); }
static void Put64(U64 phys, U64 value) { std::memcpy(Host(phys), &value, 8); }

// ------------------------------------------------------------------------------------------------------- address space

static U64 gNextTable = TABLES;
static U64 gRootLow = 0;
static U64 gRootHigh = 0;

static U64 NewTable()
{
    const U64 table = gNextTable;
    gNextTable += 4096;
    std::memset(Host(table), 0, 4096);
    return table;
}

static U64 LeafAddress(U64 root, U64 va)
{
    U64 table = root;
    for (U32 shift = 30; shift > 12; shift -= 9)
    {
        U64* entry = reinterpret_cast<U64*>(Host(table + ((va >> shift) & 511) * 8));
        if ((*entry & 1) == 0) *entry = NewTable() | 3;
        table = *entry & 0x0000FFFFFFFFF000ull;
    }
    return table + ((va >> 12) & 511) * 8;
}

static constexpr U64 PTE = 3 | (1ull << 10) | (3ull << 8);
static constexpr U64 PTE_USER = 1ull << 6;
static constexpr U64 PTE_READ_ONLY = 1ull << 7;
static constexpr U64 PTE_NOT_GLOBAL = 1ull << 11;
static constexpr U64 PTE_DBM = 1ull << 51;
static constexpr U64 PTE_PXN = 1ull << 53;
static constexpr U64 PTE_UXN = 1ull << 54;

static U64 DataEntry(U32 page, bool user)
{
    const U64 base = (DATA_PHYS + page * 4096ull) | PTE | PTE_PXN | PTE_UXN | (user ? PTE_USER | PTE_NOT_GLOBAL : 0);
    if (page == 4) return base | PTE_READ_ONLY;
    if (page == 5) return 0;
    if (page == 6) return base & ~(1ull << 10); // access flag to be set by the walk
    if (page == 7) return base | PTE_READ_ONLY | PTE_DBM;
    return base;
}

static void BuildTables()
{
    gRootLow = NewTable();
    gRootHigh = NewTable();
    for (U64 offset = 0; offset < CODE_BYTES; offset += 4096)
    {
        Put64(LeafAddress(gRootHigh, KERNEL_CODE + offset), (CODE_PHYS + offset) | PTE | PTE_UXN | PTE_READ_ONLY);
        Put64(LeafAddress(gRootLow, USER_CODE + offset), (CODE_PHYS + offset) | PTE | PTE_USER | PTE_NOT_GLOBAL | PTE_PXN | PTE_READ_ONLY);
    }
    Put64(LeafAddress(gRootHigh, KERNEL_VECTORS), VECTOR_PHYS | PTE | PTE_UXN | PTE_READ_ONLY);
    for (U64 offset = 0; offset < 4096; offset += 4) std::memcpy(Host(VECTOR_PHYS + offset), &HVC, 4);
    for (U32 page = 0; page < DATA_PAGES; ++page)
    {
        Put64(LeafAddress(gRootHigh, KERNEL_DATA + page * 4096ull), DataEntry(page, false));
        Put64(LeafAddress(gRootLow, USER_DATA + page * 4096ull), DataEntry(page, true));
    }
}

static void SetRegister(CpuState::Core& core, U8 op1, U8 crn, U8 crm, U8 op2, U64 value)
{
    Status status = Status::Ok;
    const U8 el = core.currentEl;
    core.currentEl = 1;
    SysReg::Write(core, SysReg::PackEncoding(3, op1, crn, crm, op2), value, status);
    core.currentEl = el;
    if (!IsOk(status)) { std::fprintf(stderr, "cannot write a system register\n"); std::exit(1); }
}

static constexpr U64 TCR = 25ull | (25ull << 16) | (2ull << 30) | (1ull << 22) | (2ull << 32) | (1ull << 37) | (1ull << 39) | (1ull << 40);
static U64 gPacEnable = 0;
static constexpr U64 SCTLR = 0x30D00800ull | 1 | 4 | (1ull << 12) | (1ull << 26) | (1ull << 23);

static void PrepareCore(CpuState::Core& core, U32 index)
{
    CpuState::Reset(core, index);
    core.currentEl = 1;
    core.vbar[1] = KERNEL_VECTORS;
    SetRegister(core, 0, 10, 2, 0, 0xFF);
    SetRegister(core, 0, 2, 0, 2, TCR);
    SetRegister(core, 0, 2, 0, 0, gRootLow);
    SetRegister(core, 0, 2, 0, 1, gRootHigh | (7ull << 48));
    SetRegister(core, 0, 1, 0, 0, SCTLR | gPacEnable);

    Mmu::Context context = {};
    context.sctlr = SCTLR | gPacEnable;
    context.tcr = TCR;
    context.ttbr0 = gRootLow;
    context.ttbr1 = gRootHigh | (7ull << 48);
    context.mair = 0xFF;
    context.asid = 7;
    context.enabled = true;
    Mmu::SetContext(index, context);
}

// ------------------------------------------------------------------------------------------------- random instructions

struct Pattern { U32 value; U32 mask; U32 weight; const char* name; };

// `value` holds the fixed bits, `mask` says which those are; the others are random and the decoder has the last word.
static const Pattern PATTERNS[] = {
    { 0x10000000, 0x1F000000, 2, "adr" },
    { 0x11000000, 0x1F800000, 12, "add/sub immediate" },
    { 0x12000000, 0x1F800000, 8, "logical immediate" },
    { 0x12800000, 0x1F800000, 6, "move wide" },
    { 0x13000000, 0x1F800000, 10, "bitfield" },
    { 0x13800000, 0x7FA00000, 3, "extract" },
    { 0x0A000000, 0x1F000000, 10, "logical shifted" },
    { 0x0B000000, 0x1F200000, 10, "add/sub shifted" },
    { 0x0B200000, 0x1FE00000, 8, "add/sub extended" },
    { 0x1A000000, 0x1FE0FC00, 4, "add/sub carry" },
    { 0x1A400000, 0x1FE00410, 6, "conditional compare" },
    { 0x1A800000, 0x3FE00800, 8, "conditional select" },
    { 0x1AC00000, 0x7FE0C000, 6, "two source" },
    { 0x5AC00000, 0x7FFFE000, 5, "one source" },
    { 0x1B000000, 0x7F000000, 6, "three source" },
    { 0x38000000, 0x3F200000, 12, "load/store 9-bit" },
    { 0x38200800, 0x3F200C00, 10, "load/store register offset" },
    { 0x39000000, 0x3F000000, 10, "load/store 12-bit" },
    { 0x28000000, 0x3E000000, 12, "load/store pair" },
    { 0x18000000, 0x3FFF0000, 2, "load literal" },
    { 0x38200000, 0x3F200C00, 8, "atomic memory" },
    { 0x08800000, 0x3F800000, 5, "ordered and compare-swap" },
    { 0x08200000, 0xBFA08000, 2, "compare-swap pair" },
    { 0x3C000000, 0x3F200000, 5, "vector load/store 9-bit" },
    { 0x3C200800, 0x3F200C00, 4, "vector load/store register offset" },
    { 0x3D000000, 0x3F000000, 5, "vector load/store 12-bit" },
    { 0x2C000000, 0x3E000000, 5, "vector load/store pair" },
    { 0x0C000000, 0xBFA00000, 3, "structures" },
    { 0x0C800000, 0xBFA00000, 3, "structures, post-index" },
    { 0x0D000000, 0xBF800000, 2, "single structures" },
    { 0x0E200400, 0x9F200400, 10, "vector three same" },
    { 0x0E200800, 0x9F3E0C00, 6, "vector two register" },
    { 0x0E000400, 0x9FE08400, 5, "vector copy" },
    { 0x0F000400, 0x9FF80400, 3, "vector immediate" },
    { 0x0F000400, 0x9F800400, 6, "vector shift immediate" },
    { 0x0E000800, 0xBF208C00, 3, "vector permute" },
    { 0x2E000000, 0xBFE08400, 2, "vector extract" },
    { 0x0E000000, 0xBFE08C00, 2, "table lookup" },
    { 0x0E300800, 0x9F3E0C00, 2, "across lanes" },
    { 0x5E200400, 0xDF200400, 2, "scalar three same" },
    { 0x5F000400, 0xDF800400, 2, "scalar shift" },
    { 0x1E200000, 0x7F200000, 8, "scalar floating point" },
    { 0x1E200800, 0xFF200C00, 6, "floating two source" },
    { 0x1F000000, 0xFF000000, 2, "floating three source" },
    { 0x54000000, 0xFF000010, 6, "b.cond" },
    { 0x34000000, 0x7E000000, 5, "cbz" },
    { 0x36000000, 0x7E000000, 5, "tbz" },
    { 0x14000000, 0xFC000000, 1, "b" },
    { 0x94000000, 0xFC000000, 1, "bl" },
};

static bool Usable(const Decoder::Instruction& i)
{
    switch (i.op)
    {
        // Leaves the block for good, waits, or is random by design.
        case Op::Hvc: case Op::Smc: case Op::Hlt: case Op::Wfi: case Op::Wfe: case Op::Eret: case Op::Eretaa: case Op::Eretab: case Op::Irg:
        // Come as pairs or with a known target instead.
        case Op::Ldxr: case Op::Ldaxr: case Op::Stxr: case Op::Stlxr: case Op::Ldxp: case Op::Stxp:
        case Op::Br: case Op::Blr: case Op::Ret: case Op::Braa: case Op::Brab: case Op::Blraa: case Op::Blrab: case Op::Retaa: case Op::Retab:
        case Op::Sys: case Op::Sysl: case Op::Msr: case Op::Mrs: return false;
        default: return true;
    }
}

static bool WritesSp(const Decoder::Instruction& i)
{
    if (i.rd != 31) return false;
    return i.op == Op::AddImm || i.op == Op::SubImm || i.op == Op::AndImm || i.op == Op::OrrImm || i.op == Op::EorImm || i.op == Op::AddExtended || i.op == Op::SubExtended;
}

static constexpr U32 COUNTER = 26; // loop counter; no random instruction names it

static bool Names(U32 raw, U32 reg) { return (raw & 31) == reg || ((raw >> 5) & 31) == reg || ((raw >> 10) & 31) == reg || ((raw >> 16) & 31) == reg; }

// CASP and exclusive pairs also use the next register.
static U32 RandomInstruction(U32 position, U32 length)
{
    static U32 totalWeight = 0;
    if (totalWeight == 0) for (const Pattern& p : PATTERNS) totalWeight += p.weight;

    while (true)
    {
        U32 pick = Below(totalWeight);
        const Pattern* pattern = PATTERNS;
        while (pick >= pattern->weight) { pick -= pattern->weight; ++pattern; }

        U32 raw = (static_cast<U32>(Random() >> 16) & ~pattern->mask) | pattern->value;
        const bool memory = (raw & 0x0A000000) == 0x08000000;

        if (memory && Chance(85)) raw = (raw & ~(31u << 5)) | ((Chance(85) ? 19 + Below(5) : 31) << 5);
        if (memory && (pattern->value & 0x3F200C00) == 0x38200800 && Chance(85)) raw = (raw & ~(31u << 16)) | ((24 + Below(2)) << 16);
        if ((pattern->value & 0x3F000000) == 0x39000000 || pattern->value == 0x3D000000) raw &= ~(0x380000u); // stay near the base
        if (pattern->value == 0x18000000) raw = (raw & ~0xFFFFE0u) | (Below(32) << 5);

        // Keep the pointers alive for a while.
        if (!memory && (raw & 31) >= 19 && (raw & 31) <= 25 && Chance(80)) raw = (raw & ~31u) | Below(19);

        const bool conditional = (raw & 0xFF000010) == 0x54000000 || (raw & 0x7E000000) == 0x34000000;
        const U32 forward = 1 + Below(length - position); // the word after the last one is the HVC
        if (conditional) raw = (raw & ~0x00FFFFE0u) | (forward << 5);
        if ((raw & 0x7E000000) == 0x36000000) raw = (raw & ~0x0007FFE0u) | (forward << 5);
        if ((raw & 0x7C000000) == 0x14000000) raw = (raw & 0xFC000000u) | forward;

        if (Names(raw, COUNTER) || Names(raw, COUNTER - 1)) { if (!conditional) continue; if ((raw & 31) == COUNTER) continue; }

        Decoder::Instruction decoded;
        Decoder::Decode(raw, decoded);
        if (!Usable(decoded)) continue;
        if (decoded.op == Op::Unknown && Chance(97)) continue;
        if (WritesSp(decoded) && Chance(80)) continue;
        gOpCount[static_cast<U32>(decoded.op)] += 1;
        return raw;
    }
}

static U32 SystemInstruction(bool el1)
{
    const U32 rt = Below(19);
    switch (Below(el1 ? 14 : 8))
    {
        case 0: return 0xD53B4200 | rt; // mrs nzcv
        case 1: return 0xD51B4200 | rt; // msr nzcv
        case 2: return 0xD53BD040 | rt; // mrs tpidr_el0
        case 3: return 0xD51BD040 | rt; // msr tpidr_el0
        case 4: return 0xD5033BBF;      // dmb ish
        case 5: return 0xD5033B9F;      // dsb ish
        case 6: return 0xD5033FDF;      // isb
        case 7: return 0xD50B7420 | (19 + Below(5)); // dc zva
        case 8: return 0xD53B4220 | rt; // mrs daif
        case 9: return 0xD51B4220 | rt; // msr daif
        case 10: return 0xD50340DF | (Below(16) << 8); // msr daifset
        case 11: return 0xD50340FF | (Below(16) << 8); // msr daifclr
        case 12: return 0xD5384100 | rt; // mrs sp_el0
        default: return 0xD538D080 | rt; // mrs tpidr_el1
    }
}

static U64 RandomValue()
{
    static constexpr U64 EDGES[] = { 0, 1, 2, 31, 32, 63, 64, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF, 0x100000000ull,
                                     0x7FFFFFFFFFFFFFFFull, 0x8000000000000000ull, ~0ull, ~0ull - 1, 0xFFFFFFFF80000000ull, 0xFFFFFFFF7FFFFFFFull };
    if (Chance(45)) return EDGES[Below(sizeof(EDGES) / sizeof(EDGES[0]))];
    if (Chance(30)) return Random() >> Below(64);
    return Random();
}

static U64 RandomFloat()
{
    static constexpr U64 EDGES[] = { 0, 0x8000000000000000ull, 0x3FF0000000000000ull, 0xBFF0000000000000ull, 0x7FF0000000000000ull, 0xFFF0000000000000ull,
                                     0x7FF8000000000000ull, 0x7FF0000000000001ull, 0x3F8000003F800000ull, 0x7F8000007F800000ull, 0x7FC000007FC00000ull,
                                     0x0000000000000001ull, 0x41E0000000000000ull, 0xC1E0000000000000ull, 0x43E0000000000000ull, 0x4F0000004F000000ull };
    if (Chance(35)) return EDGES[Below(sizeof(EDGES) / sizeof(EDGES[0]))];
    if (Chance(30)) { const double d = static_cast<double>(static_cast<I64>(Random() >> Below(64))) / 256.0; U64 raw; std::memcpy(&raw, &d, 8); return raw; }
    if (Chance(30)) { const float f = static_cast<float>(static_cast<I32>(Random())) / 256.0f; U32 raw; std::memcpy(&raw, &f, 4); return raw | (U64(raw) << 32); }
    return Random();
}

static U64 RandomPointer(bool user)
{
    const U64 base = user ? USER_DATA : KERNEL_DATA;
    const U32 page = Chance(75) ? Below(4) : Below(DATA_PAGES);
    U32 offset = Below(4096);
    if (Chance(80)) offset &= ~15u;
    if (Chance(12)) offset = 4096 - 1 - Below(24);
    const U64 address = base + page * 4096ull + offset;
    return user && Chance(20) ? address | (U64(Below(256)) << 56) : address;
}

// ------------------------------------------------------------------------------------------------------------ one case

static std::vector<U8> gDataBefore(DATA_PAGES * 4096);
static std::vector<U8> gDataReference(DATA_PAGES * 4096);
static constexpr U32 CLREX = 0xD5033F5F;
static U64 gCodeCursor = 0;
static U64 gSkipped = 0;

static bool Stopped(const CpuState::Core& core, U64 end) { return core.pc == end || (core.currentEl == 1 && core.pc >= KERNEL_VECTORS && core.pc < KERNEL_VECTORS + 4096); }

static bool RunReference(CpuState::Core& core, U64 end)
{
    Interpreter::ClearExclusiveMonitor(core);
    for (U32 step = 0; step < 20000; ++step)
    {
        if (Stopped(core, end)) return true;
        core.exitRequest = 0;
        if (!IsOk(Interpreter::Step(core))) return false;
    }
    return false;
}

static bool SameState(const CpuState::Core& a, const CpuState::Core& b, U64 jitPc, char* why, size_t whyBytes)
{
    const auto differ = [&](const char* what, U32 index, U64 x, U64 y)
    {
        std::snprintf(why, whyBytes, "%s%u: interpreter %016" PRIx64 " jit %016" PRIx64, what, index, x, y);
        return false;
    };
    for (U32 r = 0; r < 31; ++r) if (a.x[r] != b.x[r]) return differ("x", r, a.x[r], b.x[r]);
    for (U32 r = 0; r < 2; ++r) if (a.sp[r] != b.sp[r]) return differ("sp_el", r, a.sp[r], b.sp[r]);
    if (a.pc != jitPc) return differ("pc", 0, a.pc, jitPc);
    if (CpuState::PackNzcv(a) != CpuState::PackNzcv(b)) return differ("nzcv", 0, CpuState::PackNzcv(a), CpuState::PackNzcv(b));
    if (a.currentEl != b.currentEl || a.daif != b.daif || a.pan != b.pan) return differ("pstate", 0, a.currentEl | a.daif << 8, b.currentEl | b.daif << 8);
    for (U32 r = 0; r < 32; ++r)
    {
        if (a.v[r].lo != b.v[r].lo) return differ("v.lo ", r, a.v[r].lo, b.v[r].lo);
        if (a.v[r].hi != b.v[r].hi) return differ("v.hi ", r, a.v[r].hi, b.v[r].hi);
    }
    if (a.esr[1] != b.esr[1]) return differ("esr_el", 1, a.esr[1], b.esr[1]);
    if (a.elr[1] != b.elr[1]) return differ("elr_el", 1, a.elr[1], b.elr[1]);
    if (a.far[1] != b.far[1]) return differ("far_el", 1, a.far[1], b.far[1]);
    if (a.spsr[1] != b.spsr[1]) return differ("spsr_el", 1, a.spsr[1], b.spsr[1]);
    if (a.instructionsRetired + 1 != b.instructionsRetired) return differ("retired", 0, a.instructionsRetired + 1, b.instructionsRetired); // and the HVC
    return true;
}

static void Report(const char* title, const std::vector<U32>& code, const CpuState::Core& start, const char* why)
{
    gFailures += 1;
    if (gFailures > 12) return;
    std::printf("MISMATCH %s el%u pan%u: %s\n", title, start.currentEl, start.pan, why);
    for (U32 r = 0; r < 31; ++r) std::printf("%sx%u=%" PRIx64, r % 8 == 0 ? "\n   " : " ", r, start.x[r]);
    std::printf("\n");
    for (size_t i = 0; i < code.size(); ++i)
    {
        if (code[i] == 0xD503201F) continue;
        Decoder::Instruction decoded;
        Decoder::Decode(code[i], decoded);
        std::printf("   +%02zx %08x %-16s rd%u rn%u rm%u ra%u rt2=%u size%u imm%" PRId64 "\n", i * 4, code[i], Decoder::OpName(decoded.op), decoded.rd, decoded.rn, decoded.rm, decoded.ra,
                    decoded.rt2, decoded.accessSize, decoded.immediate);
    }
}

static U64 PlaceCode(const std::vector<U32>& code)
{
    const U64 bytes = code.size() * 4;
    if (gCodeCursor + bytes > CODE_BYTES)
    {
        gCodeCursor = 0;
        X86Jit::DropEverything(*X86Jit::CpuAt(JIT_CORE)); // nothing told the translator that this code changed
    }
    const U64 at = gCodeCursor;
    std::memcpy(Host(CODE_PHYS + at), code.data(), bytes);
    gCodeCursor += bytes + (Below(8) == 0 ? 4 * Below(64) : 0);
    return at;
}

// Linked blocks leave only when asked to: a translation that loops for ever is stopped here and then reported.
static std::atomic<U64> gRuns{0};

static void Watchdog()
{
    for (U64 seen = ~0ull;;)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        const U64 now = gRuns.load();
        if ((now & 1) != 0 && now == seen) X86Jit::RequestStop(JIT_CORE);
        seen = now;
    }
}

// Runs one case on both; an empty string means they agree.
static std::string Difference(const std::vector<U32>& code, const CpuState::Core& start)
{
    CpuState::Core& reference = gCores[REFERENCE_CORE];
    CpuState::Core& jit = gCores[JIT_CORE];
    X86Jit::Cpu& cpu = *X86Jit::CpuAt(JIT_CORE);
    const U64 at = PlaceCode(code);
    const U64 pc = (start.currentEl == 0 ? USER_CODE : KERNEL_CODE) + at;
    const U64 end = pc + (code.size() - 1) * 4;

    std::memcpy(gDataBefore.data(), Host(DATA_PHYS), gDataBefore.size());

    reference = start;
    reference.coreIndex = REFERENCE_CORE;
    reference.pc = pc;
    // EL0 code ends in an SVC, which both sides take; EL1 code ends in the HVC, which only the translator reaches.
    if (!RunReference(reference, start.currentEl == 0 ? 0x5A5A5A5A5A5A5A5Aull : end)) 
    {
        // The code loops for ever, so there is nothing to compare.
        gSkipped += 1;
        std::memcpy(Host(DATA_PHYS), gDataBefore.data(), gDataBefore.size());
        for (CpuState::Core* core : { &reference, &jit }) SetRegister(*core, 3, 13, 0, 2, 0); // the one register outside of Core that cases write
        return {};
    }
    std::memcpy(gDataReference.data(), Host(DATA_PHYS), gDataReference.size());
    std::memcpy(Host(DATA_PHYS), gDataBefore.data(), gDataBefore.size());

    jit = start;
    jit.coreIndex = JIT_CORE;
    jit.pc = pc;

    gRuns += 1;
    const X86Jit::Exit exit = X86Jit::Run(cpu, 1u << 20);
    gRuns += 1;
    U64 jitPc = jit.pc;
    if (exit == X86Jit::Exit::Stop) return "the jit did not finish";
    if (exit != X86Jit::Exit::Hvc) { char why[64]; std::snprintf(why, sizeof(why), "exit %u at %" PRIx64, static_cast<U32>(exit), jit.pc); return why; }
    jitPc -= 4;

    char why[128];
    if (!SameState(reference, jit, jitPc, why, sizeof(why))) return why;
    if (std::memcmp(gDataReference.data(), Host(DATA_PHYS), gDataReference.size()) != 0)
    {
        U32 at2 = 0;
        while (gDataReference[at2] == Host(DATA_PHYS)[at2]) ++at2;
        std::snprintf(why, sizeof(why), "RAM at data+%x: interpreter %02x jit %02x", at2, gDataReference[at2], Host(DATA_PHYS)[at2]);
        return why;
    }
    return {};
}

static void RunCase(const char* title, const std::vector<U32>& code, const CpuState::Core& start)
{
    const std::vector<U8> data(Host(DATA_PHYS), Host(DATA_PHYS) + DATA_PAGES * 4096);
    std::string why = Difference(code, start);
    if (why.empty()) return;
    // Reduce it: whatever can become a NOP without losing the failure is not part of it.
    std::vector<U32> reduced = code;
    const auto again = [&](const std::vector<U32>& candidate)
    {
        std::memcpy(Host(DATA_PHYS), data.data(), data.size());
        return Difference(candidate, start);
    };
    if (gFailures < 12 && !again(code).empty())
    {
        for (size_t i = 0; i + 1 < reduced.size(); ++i)
        {
            const U32 saved = reduced[i];
            if (saved == CLREX) continue; // keeps the monitor of the previous case out
            reduced[i] = 0xD503201F;
            const std::string now = again(reduced);
            if (now.empty()) reduced[i] = saved; else why = now;
        }
    }
    Report(title, reduced, start, why.c_str());
}

static CpuState::Core RandomStart(bool user)
{
    CpuState::Core start = {};
    start.currentEl = user ? 0 : 1;
    start.spSel = user ? 0 : 1;
    start.daif = user ? 0 : 0xF;
    start.pan = !user && Chance(50);
    start.vbar[1] = KERNEL_VECTORS;
    for (U64& x : start.x) x = RandomValue();
    for (U32 r = 19; r < 24; ++r) start.x[r] = RandomPointer(user || Chance(25));
    start.x[24] = static_cast<U64>(static_cast<I64>(Below(512)) - 256);
    start.x[25] = Below(256);
    start.x[COUNTER] = 1 + Below(3);
    start.sp[0] = RandomPointer(user) & ~15ull & (user ? 0x00FFFFFFFFFFFFFFull : ~0ull);
    start.sp[1] = RandomPointer(false) & ~15ull;
    start.flags = { static_cast<U8>(Below(2)), static_cast<U8>(Below(2)), static_cast<U8>(Below(2)), static_cast<U8>(Below(2)) };
    for (CpuState::Vector& v : start.v) v = { RandomFloat(), RandomFloat() };
    return start;
}

static void RandomCase()
{
    // At EL0 an HVC is undefined, so the block ends in an SVC there and the vector's HVC stops it.
    const bool user = Chance(40);
    std::vector<U32> code;
    const U32 length = 1 + Below(24);
    code.push_back(CLREX);

    const U32 bodyStart = static_cast<U32>(code.size());
    while (code.size() < bodyStart + length)
    {
        const U32 position = static_cast<U32>(code.size()) - bodyStart;
        const U32 left = length - position;
        if (Chance(6)) { code.push_back(SystemInstruction(!user)); continue; }
        if (left >= 3 && Chance(6)) // an exclusive pair
        {
            const U32 size = Below(4);
            const U32 rn = Chance(90) ? 19 + Below(5) : 31;
            const U32 rt = Below(9);
            const bool ordered = Chance(50);
            if (size >= 2 && Chance(30))
            {
                code.push_back(0x88600000u | ((size - 2) << 30) | (31u << 16) | (ordered << 15) | ((rt + 1) << 10) | (rn << 5) | rt); // ld(a)xp
                code.push_back(0x91000400u | (rt << 5) | rt);
                code.push_back(0x88200000u | ((size - 2) << 30) | ((10 + Below(4)) << 16) | (ordered << 15) | ((rt + 1) << 10) | (rn << 5) | rt); // st(l)xp
            }
            else
            {
                code.push_back(0x085F7C00u | (size << 30) | (ordered << 15) | (rn << 5) | rt);
                code.push_back(0x91000400u | (rt << 5) | rt);
                code.push_back(0x08007C00u | (size << 30) | ((10 + Below(4)) << 16) | (ordered << 15) | ((Chance(90) ? rt : 31u) << 0) | (rn << 5));
            }
            continue;
        }
        if (left >= 3 && Chance(4)) // an indirect branch to the word after it
        {
            const U32 rt = Below(19);
            const U32 kind = Below(3); // br, blr, ret
            code.push_back(0x10000040u | rt);
            code.push_back(0xD61F0000u | (kind << 21) | (rt << 5));
            continue;
        }
        code.push_back(RandomInstruction(position, length));
    }
    if (Chance(30)) // once or twice more through the block, which then runs with warm TLBs and linked blocks
    {
        code.push_back(0x71000400u | (COUNTER << 5) | COUNTER);
        const U32 back = static_cast<U32>(-(static_cast<I32>(code.size()) - static_cast<I32>(bodyStart))) & 0x7FFFF;
        code.push_back(0x54000001u | (back << 5));
    }
    code.push_back(user ? 0xD4000001u : HVC);
    RunCase("random", code, RandomStart(user));
}

// Every pattern on its own, so that a failure names the instruction.
static void SingleCase(const Pattern& pattern)
{
    const bool user = Chance(30);
    for (U32 attempt = 0; attempt < 200; ++attempt)
    {
        U32 raw = (static_cast<U32>(Random() >> 16) & ~pattern.mask) | pattern.value;
        const bool memory = (raw & 0x0A000000) == 0x08000000;
        if (memory && Chance(90)) raw = (raw & ~(31u << 5)) | ((19 + Below(5)) << 5);
        if ((raw & 0xFF000010) == 0x54000000 || (raw & 0x7E000000) == 0x34000000) raw = (raw & ~0x00FFFFE0u) | (1u << 5);
        if ((raw & 0x7E000000) == 0x36000000) raw = (raw & ~0x0007FFE0u) | (1u << 5);
        if ((raw & 0x7C000000) == 0x14000000) raw = (raw & 0xFC000000u) | 1;
        Decoder::Instruction decoded;
        Decoder::Decode(raw, decoded);
        if (!Usable(decoded) || decoded.op == Op::Unknown) continue;
        gOpCount[static_cast<U32>(decoded.op)] += 1;
        RunCase(pattern.name, { raw, user ? 0xD4000001u : HVC }, RandomStart(user));
        return;
    }
}

// ------------------------------------------------------------------------------------------------------------ directed

static void Expect(bool ok, const char* what)
{
    if (ok) return;
    gFailures += 1;
    std::printf("FAIL %s\n", what);
}

static CpuState::Core KernelStart()
{
    CpuState::Core start = {};
    start.currentEl = 1;
    start.spSel = 1;
    start.daif = 0xF;
    start.vbar[1] = KERNEL_VECTORS;
    return start;
}

static X86Jit::Exit RunJit(const std::vector<U32>& code, CpuState::Core start, U32 index = JIT_CORE)
{
    const U64 pc = KERNEL_CODE + PlaceCode(code);
    gCores[index] = start;
    gCores[index].coreIndex = index;
    gCores[index].pc = pc;
    return X86Jit::Run(*X86Jit::CpuAt(index), 1u << 24);
}

// The guest changes a page table entry and invalidates it; the next access must see the new entry.
static void TlbMaintenance()
{
    CpuState::Core& core = gCores[JIT_CORE];
    const U64 page = KERNEL_DATA + 0x1000;
    const U64 leaf = LeafAddress(gRootHigh, page);
    const U64 original = DataEntry(1, false);
    Put64(DATA_PHYS + 0x1000, 0x1111);
    Put64(DATA_PHYS + 0x2000, 0x2222);

    CpuState::Core start = KernelStart();
    start.x[0] = page;
    start.x[1] = KERNEL_DATA + 0x3000; // where the entry is mapped for the guest
    start.x[2] = (DATA_PHYS + 0x2000) | PTE | PTE_PXN | PTE_UXN;
    start.x[3] = (page >> 12) & ((1ull << 44) - 1);

    // Miss, hit, remap, TLBI VAALE1IS, DSB, ISB, load again. The table is reached through page 3.
    Put64(LeafAddress(gRootHigh, KERNEL_DATA + 0x3000), (leaf & ~4095ull) | PTE | PTE_PXN | PTE_UXN);
    X86Jit::DropEverything(*X86Jit::CpuAt(JIT_CORE));
    start.x[1] = KERNEL_DATA + 0x3000 + (leaf & 4095);
    RunJit({ 0xF9400004, 0xF9400005, 0xF9000022, 0xD5033B9F, 0xD50883E3, 0xD5033B9F, 0xD5033FDF, 0xF9400006, HVC }, start);
    Expect(core.x[4] == 0x1111 && core.x[5] == 0x1111 && core.x[6] == 0x2222, "TLBI by address makes a new mapping visible");

    // Read-only from now on: the cached write permission must go.
    start.x[2] = original | PTE_READ_ONLY;
    start.x[7] = 0x3333;
    RunJit({ 0xF9000007, 0xF9000022, 0xD5033B9F, 0xD508831F, 0xD5033B9F, 0xD5033FDF, 0xF9000007, HVC }, start);
    Expect((core.esr[1] >> 26) == 0x25 && (core.esr[1] & 0x7F) == 0x4F && core.far[1] == page, "a store to a page that became read-only faults");

    // Range invalidation of a high address.
    start.x[2] = original;
    RunJit({ 0xF9000022, 0xD5033B9F, 0xD50882A3, 0xD5033B9F, 0xD5033FDF, 0xF9400006, HVC }, start);
    Expect(core.x[6] == 0x1111, "TLBI by range reaches kernel addresses");

    Put64(leaf, original);
    Put64(LeafAddress(gRootHigh, KERNEL_DATA + 0x3000), DataEntry(3, false));
    X86Jit::DropEverything(*X86Jit::CpuAt(JIT_CORE));
}

// Mapped only while SelfModifyingCode runs. A random case that wrote to its own code would hand the second run different code and data.
static void MapCodeAlias(bool mapped)
{
    for (U64 offset = 0; offset < CODE_BYTES; offset += 4096)
    {
        Put64(LeafAddress(gRootHigh, KERNEL_ALIAS + offset), mapped ? (CODE_PHYS + offset) | PTE | PTE_UXN | PTE_PXN : 0);
    }
    X86Jit::DropEverything(*X86Jit::CpuAt(JIT_CORE));
}

// A loop whose body is rewritten by the guest on every pass, with IC IVAU and with IC IALLU.
static void SelfModifyingCode()
{
    CpuState::Core& core = gCores[JIT_CORE];
    for (const U32 maintenance : { 0xD50B7523u, 0xD508751Fu }) // ic ivau, x3 / ic iallu
    {
        CpuState::Core start = KernelStart();
        start.x[0] = 0;
        start.x[1] = 0x91000400; // add x0, x0, #1, and #imm grows
        start.x[2] = 200;
        start.x[5] = KERNEL_ALIAS - KERNEL_CODE;
        // 0: adr x3, target  1: str w1, [x3, x5]  2: dsb  3: ic  4: dsb  5: isb  6: target  7: add w1, w1, #0x400  8: subs x2, x2, #1  9: b.ne 0  10: hvc
        RunJit({ 0x100000C3, 0xB8256861, 0xD5033B9F, maintenance, 0xD5033B9F, 0xD5033FDF, 0xD503201F, 0x11100021, 0xF1000442, 0x54FFFEE1, HVC }, start);
        U64 expected = 0;
        for (U32 i = 0; i < 200; ++i) expected += 1 + i;
        Expect(core.x[0] == expected, maintenance == 0xD508751Fu ? "self-modifying code with IC IALLU" : "self-modifying code with IC IVAU");
    }
}

// The interpreter ignores cache maintenance, so random cases leave it out. ART cleans code pages that it may only read and execute: without
// CM in the syndrome Linux takes the fault for a forbidden write and kills the process.
static void CacheMaintenanceFault()
{
    CpuState::Core start = KernelStart();
    start.x[3] = KERNEL_DATA + 5 * 4096; // not mapped
    RunJit({ 0xD50B7523, HVC }, start); // ic ivau, x3
    const CpuState::Core& core = gCores[JIT_CORE];
    Expect(core.esr[1] == ((0x25ull << 26) | (1ull << 25) | (1ull << 8) | (1ull << 6) | 7), "IC IVAU on an unmapped page reports CM and WnR");
    Expect(core.far[1] == start.x[3], "IC IVAU on an unmapped page reports its address");
}

// Maintenance for a CPU that is not running piles up. When it runs again it has to see new code, and more TLBIs than its mailbox holds must
// not cost it its translations.
static void IdleCpu()
{
    static constexpr U32 IDLE = 1;
    PrepareCore(gCores[IDLE], IDLE);
    const U64 target = PlaceCode({ 0xD2800020, HVC }); // mov x0, #1
    const auto runTarget = [&]
    {
        gCores[IDLE] = KernelStart();
        gCores[IDLE].coreIndex = IDLE;
        gCores[IDLE].pc = KERNEL_CODE + target;
        X86Jit::PrepareThread(*X86Jit::CpuAt(IDLE));
        X86Jit::Run(*X86Jit::CpuAt(IDLE), ~0ull);
        X86Jit::PrepareThread(*X86Jit::CpuAt(JIT_CORE));
        return gCores[IDLE].x[0];
    };
    Expect(runTarget() == 1, "the idle CPU's code before the change");

    const U64 flushes = X86Jit::StatsOf(IDLE).fullFlushes;
    const U64 overflows = X86Jit::StatsOf(IDLE).overflows;
    CpuState::Core start = KernelStart();
    start.x[0] = 0xD2800040; // mov x0, #2
    start.x[1] = KERNEL_ALIAS + target;
    start.x[2] = 1000;
    start.x[3] = KERNEL_CODE + (target & ~4095ull);
    start.x[4] = (KERNEL_DATA >> 12) & ((1ull << 44) - 1);
    start.x[5] = 64;
    // str w0,[x1]; dsb; 1: ic ivau,x3; add x3,x3,#64; subs x5,x5,#1; b.ne 1b; dsb; 2: tlbi vaale1is,x4; subs x2,x2,#1; b.ne 2b; dsb; isb; hvc
    RunJit({ 0xB9000020, 0xD5033B9F, 0xD50B7523, 0x91010063, 0xF10004A5, 0x54FFFFA1, 0xD5033B9F, 0xD50883E4, 0xF1000442, 0x54FFFFC1, 0xD5033B9F, 0xD5033FDF, HVC }, start);
    Expect(runTarget() == 2, "an idle CPU sees code that changed while its mailbox overflowed");
    Expect(X86Jit::StatsOf(IDLE).overflows > overflows, "a thousand TLBIs overflow the mailbox");
    Expect(X86Jit::StatsOf(IDLE).fullFlushes == flushes, "TLB maintenance alone does not drop translated code");
}

static void SystemRegisterContext()
{
    // Switching TTBR0 changes what a user address means, and switching back finds the first mapping again.
    const U64 other = NewTable();
    Put64(LeafAddress(other, USER_DATA), (DATA_PHYS + 0x2000) | PTE | PTE_USER | PTE_NOT_GLOBAL | PTE_PXN | PTE_UXN);
    Put64(DATA_PHYS, 0xAAAA);
    Put64(DATA_PHYS + 0x2000, 0xBBBB);
    CpuState::Core start = KernelStart();
    start.x[0] = USER_DATA;
    start.x[1] = gRootLow;
    start.x[2] = other;
    start.x[3] = gRootHigh | (7ull << 48);
    start.x[4] = gRootHigh | (8ull << 48);
    // ldtr x5 / msr ttbr1 x4 / msr ttbr0 x2 / isb / ldtr x6 / ldr x9 / msr ttbr1 x3 / msr ttbr0 x1 / isb / ldtr x7 / ldr x8 / hvc
    RunJit({ 0xF8400805, 0xD5182024, 0xD5182002, 0xD5033FDF, 0xF8400806, 0xF9400009, 0xD5182023, 0xD5182001, 0xD5033FDF, 0xF8400807, 0xF9400008, HVC }, start);
    const CpuState::Core& core = gCores[JIT_CORE];
    Expect(core.x[5] == 0xAAAA && core.x[6] == 0xBBBB && core.x[9] == 0xBBBB && core.x[7] == 0xAAAA && core.x[8] == 0xAAAA, "address space switches");
}

static void Interrupts()
{
    CpuState::Core start = KernelStart();
    CpuState::Core& core = gCores[JIT_CORE];
    Exception::SetPendingIrq(JIT_CORE, true);
    // Masked: nothing happens until DAIFClr.  add / msr daifclr, #2 / add
    RunJit({ 0x91000400, 0x91000400, 0xD50342FF, 0x91000400, HVC }, start);
    Expect(core.x[0] == 2 && core.pc == KERNEL_VECTORS + 0x280 + 4 && core.instructionsRetired == 4, "a pending interrupt is taken where it is unmasked");
    Exception::SetPendingIrq(JIT_CORE, false);
}

// A breakpoint stops in front of its instruction, also when a translation already runs through it or jumps to it, and is gone when removed.
static void Breakpoints()
{
    CpuState::Core& core = gCores[JIT_CORE];
    X86Jit::Cpu& cpu = *X86Jit::CpuAt(JIT_CORE);
    CpuState::Core start = KernelStart();
    start.x[1] = 3;
    // 0: add x0, x0, #1  1: add x0, x0, #1  2: subs x1, x1, #1  3: b.ne 0  4: hvc
    const std::vector<U32> code = { 0x91000400, 0x91000400, 0xF1000421, 0x54FFFFA1, HVC };
    Expect(RunJit(code, start) == X86Jit::Exit::Hvc && core.x[0] == 6, "a loop without a breakpoint");
    const U64 at = core.pc - 5 * 4;

    const auto again = [&] { const U64 pc = at; core = start; core.pc = pc; return X86Jit::Run(cpu, 1u << 24); };
    const auto step = [&](const U64* points, U32 count)
    {
        X86Jit::SetBreakpoints(cpu, nullptr, 0);
        X86Jit::Run(cpu, 1);
        X86Jit::SetBreakpoints(cpu, points, count);
    };

    for (const U32 word : { 0u, 1u, 3u })
    {
        const U64 points[2] = { at + word * 4, at + 0x100000 };
        X86Jit::SetBreakpoints(cpu, points, 2);
        Expect(again() == X86Jit::Exit::Breakpoint && core.pc == points[0] && core.instructionsRetired == word && core.x[0] == std::min(word, 2u), "the first arrival at a breakpoint");
        X86Jit::SetBreakpoints(cpu, nullptr, 0);
        Expect(X86Jit::Run(cpu, 1u << 24) == X86Jit::Exit::Hvc && core.x[0] == 6 && core.instructionsRetired == 13, "the program goes on when the breakpoint is removed");
    }

    const U64 loop = at;
    X86Jit::SetBreakpoints(cpu, &loop, 1);
    Expect(again() == X86Jit::Exit::Breakpoint, "a breakpoint on the target of a loop");
    step(&loop, 1);
    Expect(core.x[1] == 2 && X86Jit::Run(cpu, 1u << 24) == X86Jit::Exit::Breakpoint && core.pc == loop && core.x[0] == 2, "a breakpoint is hit again after a step over it");
    X86Jit::SetBreakpoints(cpu, nullptr, 0);
    Expect(again() == X86Jit::Exit::Hvc && core.x[0] == 6, "a loop after its breakpoint was removed");
}

// Several CPUs on shared words: exclusives, LSE, and a lock around a plain counter.
static void SharedMemory()
{
    static constexpr U32 ROUNDS = 100000;
    std::memset(Host(DATA_PHYS), 0, 4096);
    const std::vector<U32> code = {
        // x0 exclusive counter, x1 LSE counter, x2 lock, x3 plain counter, x4 rounds, x5 = 1, x12 128-bit counter
        0xC85FFC06, 0x910004C6, 0xC807FC06, 0x35FFFFA7,             // 1: ldaxr x6,[x0]; add x6,x6,#1; stlxr w7,x6,[x0]; cbnz w7,1b
        0xF8250028,                                                 // ldadd x5, x8, [x1]
        0xAA1F03E9, 0xC8E9FC45, 0xB5FFFFC9,                         // 2: mov x9,xzr; casal x9,x5,[x2]; cbnz x9,2b
        0xF940006A, 0x9100054A, 0xF900006A, 0xC89FFC5F,             // ldr x10,[x3]; add; str; stlr xzr,[x2]
        0xC87FB98D, 0x910005AD, 0x910005CE, 0xC82FB98D, 0x35FFFF8F, // 3: ldaxp x13,x14,[x12]; add; add; stlxp w15,x13,x14,[x12]; cbnz w15,3b
        0xF1000484, 0x54FFFDE1, HVC };                              // subs x4,x4,#1; b.ne 1b
    const U64 at = KERNEL_CODE + PlaceCode(code);
    std::vector<std::thread> threads;
    X86Jit::Exit exits[CPUS] = {};

    for (U32 index = 0; index < CPUS; ++index)
    {
        CpuState::Core& core = gCores[index];
        PrepareCore(core, index);
        core = KernelStart();
        core.coreIndex = index;
        core.pc = at;
        core.x[0] = KERNEL_DATA;
        core.x[1] = KERNEL_DATA + 64;
        core.x[2] = KERNEL_DATA + 128;
        core.x[3] = KERNEL_DATA + 192;
        core.x[4] = ROUNDS;
        core.x[5] = 1;
        core.x[12] = KERNEL_DATA + 256;
        threads.emplace_back([index, &exits]
        {
            X86Jit::PrepareThread(*X86Jit::CpuAt(index));
            exits[index] = X86Jit::Run(*X86Jit::CpuAt(index), ~0ull);
        });
    }
    for (std::thread& thread : threads) thread.join();
    U64 words[34];
    std::memcpy(words, Host(DATA_PHYS), sizeof(words));
    const U64 want = U64(ROUNDS) * CPUS;
    for (const X86Jit::Exit exit : exits) Expect(exit == X86Jit::Exit::Hvc, "every CPU reached the end");
    Expect(words[0] == want, "LDAXR/STLXR counter");
    Expect(words[8] == want, "LDADD counter");
    Expect(words[24] == want, "counter behind a CASAL lock");
    Expect(words[32] == want && words[33] == want, "LDAXP/STLXP counter");
}

// One CPU takes a mapping away while others use it. After its DSB no other CPU may still write through the old one.
static void Shootdown()
{
    static constexpr U32 ROUNDS = 3000;
    const U64 page = KERNEL_DATA + 0x1000;
    const U64 leaf = LeafAddress(gRootHigh, page);
    Put64(LeafAddress(gRootHigh, KERNEL_DATA + 0x3000), (leaf & ~4095ull) | PTE | PTE_PXN | PTE_UXN);
    const U64 first = DataEntry(1, false);
    const U64 second = (DATA_PHYS + 0x2000) | PTE | PTE_PXN | PTE_UXN;

    // Writers: str x5,[x0]; add x5,x5,#1; ldr x6,[x1]; cbz x6, 1b; hvc
    const U64 writer = KERNEL_CODE + PlaceCode({ 0xF9000005, 0x910004A5, 0xF9400026, 0xB4FFFFA6, HVC });
    // Owner: map to the second page and shoot down; read the first page twice through its own mapping: it must stand still. Map back.
    const U64 owner = KERNEL_CODE + PlaceCode({
        0xF9000043, 0xD5033B9F, 0xD50883E4, 0xD5033B9F, 0xD5033FDF, // str x3,[x2]; dsb; tlbi vaale1is; dsb; isb
        0xF94000E8, 0xD503203F, 0xD503203F, 0xD503203F, 0xD503203F, 0xF94000E9, 0xCB080129, 0xAA09014A, // ldr x8,[x7]; yield*4; ldr x9,[x7]; sub x9,x9,x8; orr x10,x10,x9
        0xF900004B, 0xD5033B9F, 0xD50883E4, 0xD5033B9F,             // str x11,[x2]; dsb; tlbi; dsb
        0xF1000484 + 0x108, 0x54FFFDC1, HVC });                     // subs x12,x12,#1; b.ne
    const U64 aliasLeaf = LeafAddress(gRootHigh, KERNEL_DATA + 0x10000);
    Put64(aliasLeaf, first);

    std::vector<std::thread> threads;
    std::memset(Host(DATA_PHYS), 0, 4096);
    for (U32 index = 0; index < CPUS; ++index)
    {
        CpuState::Core& core = gCores[index];
        PrepareCore(core, index);
        core = KernelStart();
        core.coreIndex = index;
        core.pc = index == 0 ? owner : writer;
        core.x[0] = page;
        core.x[1] = KERNEL_DATA; // stop flag
        if (index == 0)
        {
            core.x[2] = KERNEL_DATA + 0x3000 + (leaf & 4095);
            core.x[3] = second;
            core.x[4] = (page >> 12) & ((1ull << 44) - 1);
            core.x[7] = KERNEL_DATA + 0x10000;
            core.x[11] = first;
            core.x[12] = ROUNDS;
        }
        threads.emplace_back([index]
        {
            X86Jit::PrepareThread(*X86Jit::CpuAt(index));
            X86Jit::Run(*X86Jit::CpuAt(index), ~0ull);
            if (index == 0) __atomic_store_n(reinterpret_cast<U64*>(Host(DATA_PHYS)), 1, __ATOMIC_SEQ_CST);
        });
    }
    for (std::thread& thread : threads) thread.join();
    Expect(gCores[0].x[12] == 0 && gCores[0].x[10] == 0, "no CPU writes through a mapping after TLBI and DSB");
    Put64(leaf, first);
    Put64(aliasLeaf, 0);
    Put64(LeafAddress(gRootHigh, KERNEL_DATA + 0x3000), DataEntry(3, false));
}

// Not a pass/fail test: guest instructions per second for a loop of integer, memory and branch instructions.
static void Speed()
{
    // 1: ldr x5,[x0,x3,lsl #3]; add x6,x6,x5; eor x7,x7,x6,lsr #7; str x7,[x1,x3,lsl #3]; add x3,x3,#1; and x3,x3,#255; subs x4,x4,#1; b.ne 1b; hvc
    const std::vector<U32> code = { 0xF8637805, 0x8B0500C6, 0xCA461CE7, 0xF8237827, 0x91000463, 0x92401C63, 0xF1000484, 0x54FFFF21, HVC };
    CpuState::Core start = KernelStart();
    start.x[0] = KERNEL_DATA;
    start.x[1] = KERNEL_DATA + 0x1000;
    const auto now = [] { return std::chrono::steady_clock::now(); };
    const auto seconds = [](auto from, auto to) { return std::chrono::duration<double>(to - from).count(); };

    start.x[4] = 100'000'000;
    const auto a = now();
    const U64 pc = KERNEL_CODE + PlaceCode(code);
    gCores[JIT_CORE] = start;
    gCores[JIT_CORE].coreIndex = JIT_CORE;
    gCores[JIT_CORE].pc = pc;
    X86Jit::Run(*X86Jit::CpuAt(JIT_CORE), ~0ull);
    const auto b = now();
    const double jit = gCores[JIT_CORE].instructionsRetired / seconds(a, b) / 1e6;

    start.x[4] = 2'000'000;
    CpuState::Core& reference = gCores[REFERENCE_CORE];
    reference = start;
    reference.coreIndex = REFERENCE_CORE;
    reference.pc = pc;
    const auto c = now();
    while (reference.pc != pc + 32) { reference.exitRequest = 0; Interpreter::Step(reference); }
    const auto d = now();
    const double interpreter = reference.instructionsRetired / seconds(c, d) / 1e6;
    std::printf("speed: interpreter %.1f MIPS, x86-jit %.1f MIPS (%.0fx), one CPU, synthetic loop\n", interpreter, jit, jit / interpreter);
}

// Arguments: cases, seed, and anything third to leave out what needs several free host cores.
int main(int argc, char** argv)
{
    const U64 cases = argc > 1 ? std::strtoull(argv[1], nullptr, 0) : 200000;
    gState = (argc > 2 ? std::strtoull(argv[2], nullptr, 0) : 1) * 0x9E3779B97F4A7C15ull | 1;

    Memory::Config memory = { RAM_BASE, RAM_SIZE };
    if (!IsOk(Memory::Initialise(memory)) || !IsOk(Mmio::Initialise()) || !IsOk(Decoder::Initialise()) || !IsOk(SysReg::Initialise()) || !IsOk(Exception::Initialise()) ||
        !IsOk(Mmu::Initialise()) || !IsOk(Interpreter::Initialise()))
    {
        std::fprintf(stderr, "setup failed\n");
        return 1;
    }
    Mmio::Freeze();
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    Clock::Initialise(Clock::DefaultConfig());
    BuildTables();
    if ((gState >> 7) & 1) gPacEnable = Pac::SCTLR_ENABLE_MASK;
    std::printf("pointer authentication: %s\n", gPacEnable != 0 ? "on" : "off");
    if (!X86Jit::Initialise(gCores, CPUS, 16ull << 20)) { std::fprintf(stderr, "no code region\n"); return 1; }
    X86Jit::PrepareThread(*X86Jit::CpuAt(JIT_CORE));
    PrepareCore(gCores[JIT_CORE], JIT_CORE);
    PrepareCore(gCores[REFERENCE_CORE], REFERENCE_CORE);

    std::thread(Watchdog).detach();

    TlbMaintenance();
    MapCodeAlias(true);
    SelfModifyingCode();
    IdleCpu();
    CacheMaintenanceFault();
    MapCodeAlias(false);
    SystemRegisterContext();
    PrepareCore(gCores[JIT_CORE], JIT_CORE);
    X86Jit::ContextChanged(*X86Jit::CpuAt(JIT_CORE));
    Interrupts();
    Breakpoints();
    for (U64 offset = 0; offset < DATA_PAGES * 4096ull; offset += 8) Put64(DATA_PHYS + offset, RandomFloat());

    U64 singles = 0;
    for (const Pattern& pattern : PATTERNS)
    {
        for (U32 i = 0; i < std::max<U64>(cases / 100, 50); ++i, ++singles) SingleCase(pattern);
    }
    std::printf("single instructions: %" PRIu64 " cases, %u mismatches\n", singles, gFailures);
    for (U64 i = 0; i < cases; ++i) RandomCase();

    U64 instructions = 0;
    U32 kinds = 0;
    for (const U64 n : gOpCount) { instructions += n; kinds += n != 0; }
    std::printf("random blocks: %" PRIu64 " cases; %" PRIu64 " random instructions of %u kinds in all; %" PRIu64 " skipped because they loop for ever\n", cases, instructions, kinds, gSkipped);

    Exception::SetPendingIrq(JIT_CORE, false);
    const auto timed = [](const char* name, void (*test)())
    {
        const auto begin = std::chrono::steady_clock::now();
        std::thread(test).join();
        std::printf("%s: %.2f s\n", name, std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count());
    };
    if (argc <= 3) timed("shared memory on 4 CPUs", SharedMemory);
    if (argc <= 3) timed("shootdown on 4 CPUs", Shootdown);
    X86Jit::ContextChanged(*X86Jit::CpuAt(JIT_CORE));
    PrepareCore(gCores[JIT_CORE], JIT_CORE);
    PrepareCore(gCores[REFERENCE_CORE], REFERENCE_CORE);
    if (gFailures == 0 && argc <= 3) Speed();

    const X86Jit::Stats stats = X86Jit::StatsOf(JIT_CORE);
    std::printf("jit: %" PRIu64 " blocks, %" PRIu64 " code bytes, %" PRIu64 " flushes, %" PRIu64 " helper calls, %" PRIu64 " TLB fills, %" PRIu64 " killed blocks\n", stats.blocks,
                stats.codeBytes, stats.fullFlushes, stats.helperCalls, stats.tlbFills, stats.killedBlocks);
    std::printf("%s: %u mismatches\n", gFailures == 0 ? "PASS" : "FAIL", gFailures);
    X86Jit::Shutdown();
    return gFailures == 0 ? 0 : 1;
}
