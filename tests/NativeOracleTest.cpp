// The interpreter against this host's own ARM64 CPU. X86JitDiffTest takes the interpreter for the truth, so what the interpreter or the decoder
// gets wrong passes there; here the silicon is the reference. Random data-processing instructions (integer, floating point, SIMD, crypto) run
// once natively and once through Interpreter::Execute, and X0..X30, NZCV and V0..V31 have to be equal.
//
// Which of two NaN operands an operation returns is counted but does not fail the test: the interpreter leaves that to the host.
//
//   NativeOracleTest [instructions] [seed]                 on an ARM64 host
//   NativeOracleTest [instructions] [seed] record FILE     the same, and writes down what the CPU answered
//   NativeOracleTest [instructions] [seed] replay FILE     on any host: the interpreter as built there against those answers
#include "CpuState.hpp"
#include "Decoder.hpp"
#include "Interpreter.hpp"

#include <cinttypes>
#include <csetjmp>
#include <csignal>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

#include <sys/mman.h>
#ifdef __APPLE__
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#endif

using namespace Types;
using Decoder::Op;

struct alignas(16) Native
{
    U64 x[32];
    U64 v[64];
    U64 nzcv;
    U64 hostSp;
    U64 code;
    U64 pad;
};
static_assert(offsetof(Native, v) == 256 && offsetof(Native, nzcv) == 768);

// SP points at the block while the instruction runs, so every other register is free for it.
#if defined(__aarch64__)
extern "C" void RunNative(Native* state);
#ifdef __APPLE__
#define SYMBOL(name) "_" name
#else
#define SYMBOL(name) name
#endif
#define PAIRS(op) \
    op " q0, q1, [sp, #256]\n" op " q2, q3, [sp, #288]\n" op " q4, q5, [sp, #320]\n" op " q6, q7, [sp, #352]\n" \
    op " q8, q9, [sp, #384]\n" op " q10, q11, [sp, #416]\n" op " q12, q13, [sp, #448]\n" op " q14, q15, [sp, #480]\n" \
    op " q16, q17, [sp, #512]\n" op " q18, q19, [sp, #544]\n" op " q20, q21, [sp, #576]\n" op " q22, q23, [sp, #608]\n" \
    op " q24, q25, [sp, #640]\n" op " q26, q27, [sp, #672]\n" op " q28, q29, [sp, #704]\n" op " q30, q31, [sp, #736]\n"
#define GENERAL(op) \
    op " x2, x3, [sp, #16]\n" op " x4, x5, [sp, #32]\n" op " x6, x7, [sp, #48]\n" op " x8, x9, [sp, #64]\n" \
    op " x10, x11, [sp, #80]\n" op " x12, x13, [sp, #96]\n" op " x14, x15, [sp, #112]\n" op " x20, x21, [sp, #160]\n" \
    op " x22, x23, [sp, #176]\n" op " x24, x25, [sp, #192]\n" op " x26, x27, [sp, #208]\n" op " x28, x29, [sp, #224]\n"
// The code slot is: b back-to-NativeReturn is out of reach of a direct branch, so the slot is reached by BR x16 and left through BR x17;
// both are reloaded or saved around it, and no tested instruction names x16..x18.
asm(".text\n.p2align 4\n.globl " SYMBOL("RunNative") "\n" SYMBOL("RunNative") ":\n"
    "stp x29, x30, [sp, #-176]!\nstp x19, x20, [sp, #16]\nstp x21, x22, [sp, #32]\nstp x23, x24, [sp, #48]\nstp x25, x26, [sp, #64]\n"
    "stp x27, x28, [sp, #80]\nstp d8, d9, [sp, #96]\nstp d10, d11, [sp, #112]\nstp d12, d13, [sp, #128]\nstp d14, d15, [sp, #144]\n"
    "mov x17, sp\nstr x17, [x0, #776]\nmov sp, x0\n" PAIRS("ldp") "ldr x16, [sp, #768]\nmsr nzcv, x16\n" GENERAL("ldp")
    "ldp x0, x1, [sp]\nldr x19, [sp, #152]\nldr x30, [sp, #240]\nldr x16, [sp, #784]\nadr x17, 1f\nbr x16\n"
    "1:\n" "stp x0, x1, [sp]\nstr x19, [sp, #152]\nstr x30, [sp, #240]\n" GENERAL("stp") PAIRS("stp")
    "mrs x16, nzcv\nstr x16, [sp, #768]\nldr x17, [sp, #776]\nmov sp, x17\n"
    "ldp x19, x20, [sp, #16]\nldp x21, x22, [sp, #32]\nldp x23, x24, [sp, #48]\nldp x25, x26, [sp, #64]\nldp x27, x28, [sp, #80]\n"
    "ldp d8, d9, [sp, #96]\nldp d10, d11, [sp, #112]\nldp d12, d13, [sp, #128]\nldp d14, d15, [sp, #144]\nldp x29, x30, [sp], #176\nret\n");

static sigjmp_buf gEscape;
static void OnIllegal(int) { siglongjmp(gEscape, 1); }

static U32* gCode = nullptr;

static bool Prepare()
{
#ifdef __APPLE__
    gCode = static_cast<U32*>(mmap(nullptr, 16384, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANON | MAP_JIT, -1, 0));
#else
    gCode = static_cast<U32*>(mmap(nullptr, 16384, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
#endif
    if (gCode == MAP_FAILED) { std::perror("mmap"); return false; }
    static U8 stack[65536];
    stack_t alternate = {};
    alternate.ss_sp = stack;
    alternate.ss_size = sizeof(stack);
    sigaltstack(&alternate, nullptr);
    struct sigaction action = {};
    action.sa_handler = OnIllegal;
    action.sa_flags = SA_ONSTACK | SA_NODEFER;
    sigaction(SIGILL, &action, nullptr);
    return true;
}

// False when this CPU does not have the instruction.
static bool RunOnce(U32 raw, Native& native)
{
    native.code = reinterpret_cast<U64>(gCode);
#ifdef __APPLE__
    pthread_jit_write_protect_np(0);
#endif
    gCode[0] = raw;
    gCode[1] = 0xD61F0220; // br x17
#ifdef __APPLE__
    pthread_jit_write_protect_np(1);
    sys_icache_invalidate(gCode, 8);
#else
    __builtin___clear_cache(reinterpret_cast<char*>(gCode), reinterpret_cast<char*>(gCode + 2));
#endif
    if (sigsetjmp(gEscape, 1) != 0) return false;
    RunNative(&native);
    return true;
}
#else
static bool Prepare() { std::printf("this host is not ARM64; it can only replay\n"); return false; }
static bool RunOnce(U32, Native&) { return false; }
#endif

// What an instruction changed: only its destination and the flags.
struct Answer { U32 raw; U32 nzcv; U64 x, lo, hi; U64 legal; };

static bool IsNan(U64 lane, U32 size)
{
    if (size == 2) return (lane & 0x7FFF) > 0x7C00;
    if (size == 4) return (lane & 0x7FFFFFFF) > 0x7F800000;
    return size == 8 && (lane & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull;
}

// Equal but for lanes that are NaN on both sides.
static bool SameButNan(U64 a, U64 b, U32 size)
{
    if (size != 2 && size != 4 && size != 8) return false;
    const U32 bits = size * 8;
    for (U32 at = 0; at < 64; at += bits)
    {
        const U64 mask = bits == 64 ? ~0ull : (1ull << bits) - 1;
        const U64 x = (a >> at) & mask, y = (b >> at) & mask;
        if (x != y && !(IsNan(x, size) && IsNan(y, size))) return false;
    }
    return true;
}

static U64 gState = 1;
static U64 Random()
{
    gState ^= gState << 13; gState ^= gState >> 7; gState ^= gState << 17;
    return gState * 0x2545F4914F6CDD1Dull;
}
static U32 Below(U32 n) { return static_cast<U32>((Random() >> 32) % n); }

static U64 RandomBits()
{
    static constexpr U64 EDGES[] = { 0, 1, 0x8000000000000000ull, ~0ull, 0x7FFFFFFFFFFFFFFFull, 0x3FF0000000000000ull, 0x3FE0000000000000ull, 0xBFF0000000000000ull,
        0x7FF0000000000000ull, 0xFFF0000000000000ull, 0x7FF8000000000000ull, 0x7FF0000000000001ull, 0x3F8000003F000000ull, 0x7F8000007F800000ull, 0x7FC000007F800001ull,
        0x3C003C0038003800ull, 0x7C007E007C01FC00ull, 0x0000000100000001ull, 0x8000000080000000ull, 0x43E0000000000000ull, 0x4F0000004F000000ull, 0x00FF00FF00FF00FFull };
    const auto single = [] { const float f = static_cast<float>(static_cast<I32>(Below(4001)) - 1000) / 4.0f; U32 raw; std::memcpy(&raw, &f, 4); return raw; };
    switch (Below(6))
    {
        case 0: return EDGES[Below(sizeof(EDGES) / sizeof(EDGES[0]))];
        case 1: return single() | (U64(single()) << 32);
        case 2: { const double d = (static_cast<double>(Below(4001)) - 1000) / 4; U64 raw; std::memcpy(&raw, &d, 8); return raw; }
        case 3: return Random() >> Below(64);
        default: return Random();
    }
}

struct Pattern { U32 value; U32 mask; };
static constexpr Pattern PATTERNS[] = {
    { 0x11000000, 0x1F800000 }, { 0x12000000, 0x1F800000 }, { 0x12800000, 0x1F800000 }, { 0x13000000, 0x1F800000 }, { 0x13800000, 0x7FA00000 },
    { 0x0A000000, 0x1F000000 }, { 0x0B000000, 0x1F200000 }, { 0x0B200000, 0x1FE00000 }, { 0x1A000000, 0x1FE0FC00 }, { 0x1A400000, 0x1FE00410 },
    { 0x1A800000, 0x3FE00800 }, { 0x1AC00000, 0x7FE08000 }, { 0x5AC00000, 0x7FFFE000 }, { 0x1B000000, 0x7F000000 }, { 0x3A000400, 0xFFE07C10 }, { 0x3A00080D, 0xFFFFBC1F },
    { 0x0E200400, 0x9F200400 }, { 0x0E200000, 0x9F200C00 }, { 0x0E200800, 0x9F3E0C00 }, { 0x0E300800, 0x9F3E0C00 }, { 0x0E000400, 0x9FE08400 }, { 0x0F000400, 0x9FF80400 },
    { 0x0F000400, 0x9F800400 }, { 0x0F000000, 0x9F000400 }, { 0x0E000800, 0xBF208C00 }, { 0x2E000000, 0xBFE08400 }, { 0x0E000000, 0xBFE08C00 }, { 0x0E400400, 0x9F60C400 },
    { 0x0E780800, 0x9F7E0C00 }, { 0x0E008400, 0x9F208400 }, { 0x5E200400, 0xDF200400 }, { 0x5E200000, 0xDF200C00 }, { 0x5E200800, 0xDF3E0C00 }, { 0x5E300800, 0xDF3E0C00 },
    { 0x5E000400, 0xDFE08400 }, { 0x5F000400, 0xDF800400 }, { 0x5F000000, 0xDF000400 }, { 0x4E280800, 0xFF3E0C00 }, { 0x5E000000, 0xFF208C00 }, { 0x5E280800, 0xFF3E0C00 },
    { 0xCE000000, 0xFF000000 }, { 0x1E200000, 0x7F20FC00 }, { 0x1E000000, 0x7F200000 }, { 0x1E204000, 0xFF207C00 }, { 0x1E202000, 0xFF20FC07 }, { 0x1E201000, 0xFF201FE0 },
    { 0x1E200400, 0xFF200C00 }, { 0x1E200800, 0xFF200C00 }, { 0x1E200C00, 0xFF200C00 }, { 0x1F000000, 0xFF000000 },
};

static bool Testable(const Decoder::Instruction& i, U32 raw)
{
    for (U32 shift : { 0u, 5u, 10u, 16u }) { const U32 r = (raw >> shift) & 31; if (r >= 16 && r <= 18) return false; }
    const bool stackForm = (raw & 0x1F000000) == 0x11000000 || (raw & 0x1F800000) == 0x12000000 || (raw & 0x1FE00000) == 0x0B200000;
    if (stackForm && ((raw & 31) == 31 || ((raw >> 5) & 31) == 31)) return false;
    // Signed with keys that a user program cannot read.
    if ((raw & 0xFFFF0000) == 0xDAC10000 || (raw & 0xFFE0FC00) == 0x9AC03000) return false;
    return i.op != Op::Irg && i.op != Op::Gmi && i.op != Op::Subp;
}

int main(int argc, char** argv)
{
    const U64 count = argc > 1 ? std::strtoull(argv[1], nullptr, 0) : 3000000;
    gState = (argc > 2 ? std::strtoull(argv[2], nullptr, 0) : 1) * 0x9E3779B97F4A7C15ull | 1;

    const char* const mode = argc > 4 ? argv[3] : "";
    const bool replay = std::strcmp(mode, "replay") == 0, record = std::strcmp(mode, "record") == 0;
    std::FILE* const file = replay || record ? std::fopen(argv[4], replay ? "rb" : "wb") : nullptr;
    if ((replay || record) && !file) { std::perror(argv[4]); return 1; }
    if (!replay && !Prepare()) return 77;

    static CpuState::Core core;
    static Native native;
    std::map<std::string, U64> wrong, missing, refused;
    U64 compared = 0, nanChoices = 0;
    for (U64 n = 0; n < count; ++n)
    {
        const Pattern& pattern = PATTERNS[Below(sizeof(PATTERNS) / sizeof(PATTERNS[0]))];
        const U32 raw = (static_cast<U32>(Random() >> 16) & ~pattern.mask) | pattern.value;
        Decoder::Instruction decoded;
        Decoder::Decode(raw, decoded);
        if (!Testable(decoded, raw)) continue;

        CpuState::Reset(core, 0);
        for (U32 r = 0; r < 31; ++r) native.x[r] = core.x[r] = RandomBits();
        for (U32 r = 0; r < 32; ++r) { native.v[r * 2] = core.v[r].lo = RandomBits(); native.v[r * 2 + 1] = core.v[r].hi = Below(3) == 0 ? core.v[r].lo : RandomBits(); }
        // Equal and nearly equal operands are what comparisons go wrong on.
        if (Below(4) == 0) { const U32 a = (raw >> 5) & 31, b = (raw >> 16) & 31; core.v[b] = core.v[a]; native.v[b * 2] = native.v[a * 2]; native.v[b * 2 + 1] = native.v[a * 2 + 1]; }
        const U32 nzcv = Below(16);
        CpuState::UnpackNzcv(core, nzcv << 28);
        native.nzcv = U64(nzcv) << 28;
        const CpuState::Core start = core;

        bool legal = false;
        const U32 rd = raw & 31;
        if (replay)
        {
            Answer answer;
            if (std::fread(&answer, sizeof(answer), 1, file) != 1 || answer.raw != raw) { std::printf("the file belongs to another seed, count or version\n"); return 1; }
            legal = answer.legal != 0;
            native.nzcv = U64(answer.nzcv) << 28;
            native.x[rd] = answer.x;
            native.v[rd * 2] = answer.lo;
            native.v[rd * 2 + 1] = answer.hi;
        }
        else legal = RunOnce(raw, native);
        if (record)
        {
            const Answer answer = { raw, static_cast<U32>(native.nzcv >> 28), native.x[rd], native.v[rd * 2], native.v[rd * 2 + 1], legal };
            if (std::fwrite(&answer, sizeof(answer), 1, file) != 1) { std::perror("write"); return 1; }
        }

        const bool known = decoded.op != Op::Unknown;
        const bool accepted = known && Types::IsOk(Interpreter::Execute(core, decoded));
        if (!legal || !accepted)
        {
            // Those without a name are told apart by their opcode fields.
            char text[64] = "";
            if (!known) std::snprintf(text, sizeof(text), "%08x", raw & 0xFFE0FC00);
            if (legal != accepted) (legal ? missing : refused)[known ? Decoder::OpName(decoded.op) : text] += 1;
            continue;
        }
        compared += 1;

        char why[96] = {};
        bool nan = false;
        for (U32 r = 0; r < 31 && !why[0]; ++r) if (r != 16 && r != 17 && r != 18 && core.x[r] != native.x[r]) std::snprintf(why, sizeof(why), "x%u: cpu %016" PRIx64 " interpreter %016" PRIx64, r, native.x[r], core.x[r]);
        for (U32 r = 0; r < 64 && !why[0]; ++r)
        {
            const U64 mine = (r & 1) ? core.v[r / 2].hi : core.v[r / 2].lo;
            if (mine != native.v[r] && SameButNan(mine, native.v[r], decoded.elementSize)) nan = true;
            else if (mine != native.v[r]) std::snprintf(why, sizeof(why), "v%u.%s: cpu %016" PRIx64 " interpreter %016" PRIx64, r / 2, (r & 1) ? "hi" : "lo", native.v[r], mine);
        }
        const U32 flags = CpuState::PackNzcv(core) >> 28;
        const U32 expected = static_cast<U32>(native.nzcv >> 28);
        if (!why[0] && flags != expected) std::snprintf(why, sizeof(why), "nzcv: cpu %x interpreter %x", expected, flags);
        if (!why[0]) { nanChoices += nan; continue; }
        if (++wrong[Decoder::OpName(decoded.op)] > 2) continue;
        const U32 rn = (raw >> 5) & 31, rm = (raw >> 16) & 31;
        std::printf("MISMATCH %08x %-18s %s\n    vn=%016" PRIx64 "%016" PRIx64 " vm=%016" PRIx64 "%016" PRIx64 " nzcv=%x\n", raw, Decoder::OpName(decoded.op), why, start.v[rn].hi, start.v[rn].lo,
                    start.v[rm].hi, start.v[rm].lo, nzcv);
    }
    std::printf("%" PRIu64 " instructions compared with the CPU; %" PRIu64 " chose another NaN\n", compared, nanChoices);
    if (file && std::fclose(file) != 0) { std::perror("close"); return 1; }
    for (const auto& [name, times] : wrong) std::printf("wrong result: %s (%" PRIu64 " times)\n", name.c_str(), times);
    for (const auto& [name, times] : missing) std::printf("this CPU runs it, the interpreter does not: %s (%" PRIu64 " times)\n", name.c_str(), times);
    for (const auto& [name, times] : refused) std::printf("the interpreter runs it, this CPU does not: %s (%" PRIu64 " times)\n", name.c_str(), times);
    std::printf("%s\n", wrong.empty() ? "PASS" : "FAIL");
    return wrong.empty() ? 0 : 1;
}
