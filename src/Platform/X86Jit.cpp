#include "X86Jit.hpp"

#include "Decoder.hpp"
#include "Exception.hpp"
#include "Interpreter.hpp"
#include "JitMemory.hpp"
#include "Log.hpp"
#include "Memory.hpp"
#include "Mmu.hpp"
#include "Pac.hpp"
#include "SysReg.hpp"
#include "X86Emitter.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <new>
#include <vector>

#include <sys/mman.h>

using namespace X86;
using Types::I32;
using Types::I64;
using Types::U16;
using Types::U32;
using Types::U64;
using Types::U8;
using Decoder::Op;

namespace
{
    constexpr U32 TLB_LINES = 1024;
    constexpr U32 TLB_LINE_SHIFT = 5;
    constexpr U32 JUMP_LINES = 16384;
    constexpr U32 USER_TABLES = 8;
    constexpr U32 MAX_BLOCK = 64;
    constexpr U32 BLOCK_BUCKETS = 1u << 18;
    constexpr U32 PAGE_BUCKETS = 1u << 16;
    constexpr U64 BLOCK_RESERVE = 192 * 1024;
    constexpr U64 META_BYTES = 256ull << 20;
    constexpr U64 META_RESERVE = 64 * 1024;
    constexpr U64 INVALID_TAG = 1; // never page aligned
    constexpr U32 CODE_PAGES = 1u << 22; // hashed physical pages that some CPU translated from
    constexpr U32 PAGE_FILTER = 1u << 15;
    constexpr U32 MAILBOX = 256;
    constexpr U64 RANGE_PAGE_LIMIT = 64;
    constexpr U64 KEY_STEP = 1u << 8; // the mode lives in the low byte of a jump key

    constexpr U32 EXIT_MAINTENANCE = 1u << 16;
    constexpr U32 EXIT_STOP = 1u << 17;
    constexpr U32 SYNCHRONOUS_EXITS = Types::EXIT_FAULT | Types::EXIT_ERET | Types::EXIT_WORLD;

    constexpr U8 LR = 30;
    constexpr U8 ZR = 31;
    constexpr U8 SP = 31; // register-cache slot 31 is the current stack pointer

    constexpr U8 MODE_EL_MASK = 3;
    constexpr U8 MODE_SPSEL = 4;
    constexpr U8 MODE_PAN = 8;
    constexpr U8 MODE_UAO = 16;

    constexpr U64 PSTATE_AARCH32 = 1u << 4;

    struct TlbLine
    {
        U64 readTag;
        U64 writeTag;
        U64 addend;
        U64 unused;
    };

    struct Table
    {
        TlbLine lines[TLB_LINES];
        bool used;
        bool contextual; // holds something that belongs to one address space

        void Flush()
        {
            contextual = false;
            if (!used) return;
            used = false;
            for (TlbLine& line : lines) { line.readTag = INVALID_TAG; line.writeTag = INVALID_TAG; }
        }
    };

    struct UserSpace
    {
        U64 ttbr0;
        U16 asid;
        bool valid;
        U64 lastUse;
        U64 key;
        Table table;
    };

    struct JumpLine
    {
        U64 pc;
        U64 key;
        const U8* code;
        U64 unused;
    };

    struct Block
    {
        U64 pc;
        U64 phys;
        Block* nextInBucket;
        Block* nextInPage;
        U8* entry;
        const U32* words;
        U16 count;
        U8 mode;
        bool dead;
    };

    struct Site
    {
        Decoder::Instruction insn;
        U64 pc;
        U16 remaining; // instructions of the block after this one
        bool endsBlock;
        bool unprivileged;
    };

    enum class Maintenance : U8 { TlbOperand, CodeLine, CodePage, CodeAll };

    struct Message
    {
        Maintenance kind;
        U8 crm;
        U8 op2;
        U64 operand;
    };

    struct Exclusive
    {
        U64 address;
        U64 lo;
        U64 hi;
        U64 size;
    };
}

struct X86Jit::Cpu
{
    // ---- read and written by generated code, relative to r14
    CpuState::Core* core;
    TlbLine* table;
    TlbLine* userTable;
    U64 jumpKey;
    U8* linkSite;    // a jump that wants to go straight to the next block ...
    U64 linkPhys;    // ... and the physical page it is in
    Exclusive exclusive;
    U32 pendingShootdown;
    U32 exitReason; // 1 + Exit
    JumpLine jumps[JUMP_LINES];

    // ---- everything else
    U32 index;
    Table kernel[2]; // by PAN
    UserSpace users[USER_TABLES];
    UserSpace* user;
    U64 kernelKey;
    U64 nextKey;
    U64 useClock;
    bool contextDirty;
    bool contextKnown;
    Mmu::Context context;
    U8 lastMode;

    JitMemory::Region region;
    U8* codeStart; // past the fixed stubs
    U8* codeEnd;
    U8* cursor;
    U8* exitStub;
    void (*enter)(Cpu*, const U8*);

    U8* meta;
    U8* metaCursor;

    Block* buckets[BLOCK_BUCKETS];
    Block* pages[PAGE_BUCKETS];
    U64 pageFilter[PAGE_FILTER / 64]; // virtual pages in the jump cache

    std::mutex mailMutex;
    Message mail[MAILBOX];
    U32 mailCount;
    U64 codeSctlr; // what the translations were made for
    bool mailOverflow;
    bool mailCodeLost; // the overflow swallowed more than TLB maintenance
    std::atomic<U64> mailPosted;
    std::atomic<U64> mailDone;
    std::atomic<U32> running;
    U64 waitFor[Types::NUM_CORES];

    U64 breakpoints[MAX_BREAKPOINTS];
    U32 breakpointCount;

    U32 waitedEvents;
    Stats stats;
};

using X86Jit::Cpu;

static std::unique_ptr<Cpu> gCpus[Types::NUM_CORES];
static U32 gCpuCount = 0;
static std::atomic<U8>* gCodePages = nullptr;
static bool gProfile = false;
static std::atomic<U64> gProfileCounts[0x3000];

static U32 CodePageSlot(U64 phys)
{
    return static_cast<U32>(phys >> Types::PAGE_SHIFT) & (CODE_PAGES - 1);
}

static std::atomic_ref<U32> ExitWord(Cpu& cpu)
{
    return std::atomic_ref<U32>(cpu.core->exitRequest);
}

// ------------------------------------------------------------------------------------------------ translations and TLBs

static void NewKernelKey(Cpu& cpu)
{
    cpu.nextKey += KEY_STEP;
    cpu.kernelKey = cpu.nextKey;
}

static void NewUserKey(Cpu& cpu, UserSpace& space)
{
    cpu.nextKey += KEY_STEP;
    space.key = cpu.nextKey;
}

static void FlushJumps(Cpu& cpu)
{
    NewKernelKey(cpu);
    for (UserSpace& space : cpu.users) NewUserKey(cpu, space);
    std::memset(cpu.pageFilter, 0, sizeof(cpu.pageFilter));
    cpu.jumpKey = ~U64(0);
}

static void FlushTranslations(Cpu& cpu)
{
    Mmu::InvalidateAll();
    for (Table& table : cpu.kernel) table.Flush();
    for (UserSpace& space : cpu.users) space.table.Flush();
    FlushJumps(cpu);
}

static U32 PageFilterBit(U64 page)
{
    return static_cast<U32>((page * 0x9E3779B97F4A7C15ull) >> 49); // 15 bits
}

static void FlushPage(Cpu& cpu, U64 address)
{
    if (Mmu::MayHoldBlock(address))
    {
        FlushTranslations(cpu);
        return;
    }

    Mmu::InvalidateVa(address);

    const U64 tag = Mmu::StripTag(address) & ~Types::PAGE_MASK;
    const U32 slot = static_cast<U32>(tag >> Types::PAGE_SHIFT) & (TLB_LINES - 1);
    const auto drop = [&](Table& table)
    {
        TlbLine& line = table.lines[slot];
        if (line.readTag == tag) line.readTag = INVALID_TAG;
        if (line.writeTag == tag) line.writeTag = INVALID_TAG;
    };

    for (Table& table : cpu.kernel) drop(table);
    if ((tag >> 63) == 0)
    {
        for (UserSpace& space : cpu.users) drop(space.table);
    }

    const U32 bit = PageFilterBit(tag >> Types::PAGE_SHIFT);
    if ((cpu.pageFilter[bit / 64] >> (bit % 64)) & 1) FlushJumps(cpu);
}

static void ApplyTlbi(Cpu& cpu, U32 crm, U32 op2, U64 operand)
{
    if (Mmu::IsRangeMaintenance(crm))
    {
        const U64 pages = Mmu::PageCountFromRangeOperand(operand);
        const U64 base = Mmu::AddressFromRangeOperand(operand);

        if (pages > RANGE_PAGE_LIMIT) { FlushTranslations(cpu); return; }
        for (U64 page = 0; page < pages; ++page) FlushPage(cpu, base + (page << Types::PAGE_SHIFT));
        return;
    }

    if (op2 == 2) // by ASID
    {
        const U16 asid = static_cast<U16>(operand >> 48);

        Mmu::InvalidateAsid(asid);
        for (UserSpace& space : cpu.users)
        {
            if (space.valid && space.asid == asid) { space.table.Flush(); NewUserKey(cpu, space); }
        }
        for (Table& table : cpu.kernel) if (table.contextual) table.Flush();
        cpu.jumpKey = ~U64(0);
        return;
    }

    if ((op2 & 1) != 0) { FlushPage(cpu, Mmu::AddressFromOperand(operand)); return; }

    FlushTranslations(cpu);
}

// Every cached line belongs to the tables it was walked from; pick the ones for the current registers.
static void FlushCode(Cpu& cpu);

static void SyncContext(Cpu& cpu)
{
    const U32 index = cpu.index;
    const auto stored = [index](U8 op1, U8 crn, U8 crm, U8 op2) { return SysReg::ReadStored(index, SysReg::PackEncoding(3, op1, crn, crm, op2)); };

    Mmu::Context next = {};
    next.sctlr = stored(0, 1, 0, 0);
    next.ttbr0 = stored(0, 2, 0, 0);
    next.ttbr1 = stored(0, 2, 0, 1);
    next.tcr = stored(0, 2, 0, 2);
    next.mair = stored(0, 10, 2, 0);
    next.asid = static_cast<U16>(((next.tcr >> 22) & 1 ? next.ttbr1 : next.ttbr0) >> 48);
    next.enabled = (next.sctlr & 1) != 0;

    cpu.contextDirty = false;

    const Mmu::Context& old = cpu.context;
    const U64 base = next.ttbr0 & 0x0000FFFFFFFFFFFEull;
    const U64 kernelBase = next.ttbr1 & 0x0000FFFFFFFFFFFEull;
    const bool regime = !cpu.contextKnown || old.enabled != next.enabled || old.tcr != next.tcr || old.mair != next.mair || old.sctlr != next.sctlr ||
                        (old.ttbr1 & 0x0000FFFFFFFFFFFEull) != kernelBase;
    const bool space = !cpu.contextKnown || (old.ttbr0 & 0x0000FFFFFFFFFFFEull) != base || old.asid != next.asid;

    if (!regime && !space) return;

    if (((cpu.codeSctlr ^ next.sctlr) & Pac::SCTLR_ENABLE_MASK) != 0) FlushCode(cpu); // blocks leave out PAC instructions that do nothing
    cpu.codeSctlr = next.sctlr;

    Mmu::SetContext(index, next);
    cpu.context = next;
    cpu.contextKnown = true;

    if (regime)
    {
        FlushTranslations(cpu);
        for (UserSpace& user : cpu.users) user.valid = false;
        cpu.user = nullptr;
    }
    else
    {
        for (Table& table : cpu.kernel) if (table.contextual) table.Flush();
    }

    UserSpace* chosen = nullptr;
    for (UserSpace& user : cpu.users)
    {
        if (user.valid && user.ttbr0 == base && user.asid == next.asid) { chosen = &user; break; }
    }

    if (!chosen)
    {
        chosen = &cpu.users[0];
        for (UserSpace& user : cpu.users)
        {
            if (!user.valid) { chosen = &user; break; }
            if (user.lastUse < chosen->lastUse) chosen = &user;
        }
        chosen->table.Flush();
        chosen->ttbr0 = base;
        chosen->asid = next.asid;
        chosen->valid = true;
        NewUserKey(cpu, *chosen);
    }

    chosen->lastUse = ++cpu.useClock;
    cpu.user = chosen;
    cpu.userTable = chosen->table.lines;
}

static U8 ModeOf(const CpuState::Core& core)
{
    if (core.currentEl == 0) return 0;

    return static_cast<U8>((core.currentEl & MODE_EL_MASK) | (core.spSel ? MODE_SPSEL : 0) | (core.pan ? MODE_PAN : 0) | (core.uao ? MODE_UAO : 0));
}

static Table& TableFor(Cpu& cpu, bool unprivileged)
{
    if (cpu.core->currentEl == 0 || unprivileged) return cpu.user->table;

    return cpu.kernel[cpu.core->pan ? 1 : 0];
}

// After an access went through: let generated code do the next one.
static void FillLine(Cpu& cpu, U64 address, bool write, bool unprivileged)
{
    if ((cpu.context.sctlr & 2) != 0) return; // the guest wants alignment faults
    if (unprivileged && cpu.core->uao != 0) return;

    Mmu::TranslationResult result = {};
    Mmu::FaultInfo fault = {};
    const Types::AccessType type = write ? Types::AccessType::Write : Types::AccessType::Read;
    const Types::Status status = unprivileged ? Mmu::TranslateUnprivileged(*cpu.core, address, type, result, fault)
                                              : Mmu::Translate(*cpu.core, address, type, result, fault);
    if (!Types::IsOk(status) || result.host == nullptr) return;

    const U64 tag = Mmu::StripTag(address) & ~Types::PAGE_MASK;
    Table& table = TableFor(cpu, unprivileged);
    TlbLine& line = table.lines[(tag >> Types::PAGE_SHIFT) & (TLB_LINES - 1)];
    const U64 addend = (reinterpret_cast<U64>(result.host) & ~Types::PAGE_MASK) - tag;

    if (line.addend != addend || (line.readTag != tag && line.writeTag != tag))
    {
        line.readTag = INVALID_TAG;
        line.writeTag = INVALID_TAG;
        line.addend = addend;
    }

    line.readTag = tag;
    if (write) line.writeTag = tag;
    table.used = true;
    if ((tag >> 63) == 0 || !result.global) table.contextual = true;
    cpu.stats.tlbFills += 1;
}

// ------------------------------------------------------------------------------------------------------- code lifetime

static U32 BlockBucket(U64 pc, U64 phys, U8 mode)
{
    const U64 mixed = (phys >> 2) * 0x9E3779B97F4A7C15ull ^ (pc >> 12) * 0xC2B2AE3D27D4EB4Full ^ mode;
    return static_cast<U32>((mixed >> 32) ^ mixed) & (BLOCK_BUCKETS - 1);
}

static U32 PageBucket(U64 phys)
{
    return static_cast<U32>(((phys >> Types::PAGE_SHIFT) * 0x9E3779B97F4A7C15ull) >> 48);
}

static void FlushCode(Cpu& cpu)
{
    cpu.cursor = cpu.codeStart;
    cpu.metaCursor = cpu.meta;
    cpu.linkSite = nullptr;
    std::memset(cpu.buckets, 0, sizeof(cpu.buckets));
    std::memset(cpu.pages, 0, sizeof(cpu.pages));
    FlushJumps(cpu);
    cpu.stats.fullFlushes += 1;
}

static void* AllocateMeta(Cpu& cpu, U64 bytes)
{
    U8* at = cpu.metaCursor;
    cpu.metaCursor += (bytes + 15) & ~U64(15);
    return at;
}

// The guest said that [start, start + bytes) may have new instructions. Most of the time they are the same as before.
static void InvalidateCode(Cpu& cpu, U64 start, U64 bytes)
{
    for (Block* block = cpu.pages[PageBucket(start)]; block; block = block->nextInPage)
    {
        if (block->dead || block->phys >= start + bytes || block->phys + block->count * 4ull <= start) continue;

        const void* now = Memory::ResolveHost(block->phys, block->count * 4ull);
        if (now && std::memcmp(now, block->words, block->count * 4ull) == 0) continue;

        block->dead = true;
        cpu.stats.killedBlocks += 1;

        // Whoever still jumps here leaves to the dispatcher with the block's own pc.
        Emitter e;
        e.p = block->entry;
        e.MovImm(RAX, block->pc);
        e.Store64({ R15, static_cast<I32>(offsetof(CpuState::Core, pc)) - 128 }, RAX);
        e.JmpTo(cpu.exitStub);
    }
}

static void Apply(Cpu& cpu, const Message& message)
{
    switch (message.kind)
    {
        case Maintenance::TlbOperand: ApplyTlbi(cpu, message.crm, message.op2, message.operand); break;
        case Maintenance::CodeLine: InvalidateCode(cpu, message.operand & ~U64(63), 64); break;
        case Maintenance::CodePage: InvalidateCode(cpu, message.operand, Types::PAGE_SIZE); break;
        case Maintenance::CodeAll: cpu.stats.guestFlushes += 1; FlushCode(cpu); break;
    }
}

static void ServiceMail(Cpu& cpu)
{
    Message local[MAILBOX];
    U32 count = 0;
    bool overflow = false;
    bool codeLost = false;
    U64 posted = 0;

    {
        std::lock_guard<std::mutex> lock(cpu.mailMutex);
        count = cpu.mailCount;
        overflow = cpu.mailOverflow;
        std::copy_n(cpu.mail, count, local);
        cpu.mailCount = 0;
        cpu.mailOverflow = false;
        codeLost = cpu.mailCodeLost;
        cpu.mailCodeLost = false;
        posted = cpu.mailPosted.load(std::memory_order_relaxed);
    }

    if (overflow)
    {
        FlushTranslations(cpu);
        cpu.stats.overflows += 1;
        if (codeLost) FlushCode(cpu);
    }

    // After an overflow the TLB maintenance is done, and what is left says which code changed.
    for (U32 i = 0; i < count && !codeLost; ++i)
    {
        if (!overflow || local[i].kind != Maintenance::TlbOperand) Apply(cpu, local[i]);
    }

    cpu.mailDone.store(posted, std::memory_order_release);
}

// The target compares a code page with RAM when it reads the message, so one unread message serves every line of the page. A guest cleans
// 64 lines in a row; without this, four pages fill the mailbox of an idle CPU. The target's mailbox lock is held.
static bool AlreadyPosted(const Cpu& target, const Message& message)
{
    if (message.kind != Maintenance::CodePage) return false;
    for (U32 i = target.mailCount; i-- > 0;)
    {
        if (target.mail[i].kind == Maintenance::CodePage && target.mail[i].operand == message.operand) return true;
    }
    return false;
}

static void Broadcast(Cpu& cpu, const Message& message)
{
    for (U32 i = 0; i < gCpuCount; ++i)
    {
        Cpu& target = *gCpus[i];
        if (&target == &cpu) continue;

        {
            std::lock_guard<std::mutex> lock(target.mailMutex);
            if (!AlreadyPosted(target, message))
            {
                if (target.mailCount < MAILBOX) target.mail[target.mailCount++] = message;
                else
                {
                    target.mailOverflow = true;
                    if (message.kind != Maintenance::TlbOperand) target.mailCodeLost = true;
                }
            }
            cpu.waitFor[i] = target.mailPosted.fetch_add(1, std::memory_order_seq_cst) + 1;
        }

        ExitWord(target).fetch_or(EXIT_MAINTENANCE, std::memory_order_seq_cst);
    }

    cpu.pendingShootdown = 1;
    cpu.stats.shootdowns += 1;
}

static void WaitForShootdowns(Cpu& cpu)
{
    if (!cpu.pendingShootdown) return;
    cpu.pendingShootdown = 0;
    U32 spins = 0;

    for (U32 i = 0; i < gCpuCount; ++i)
    {
        Cpu& target = *gCpus[i];
        if (&target == &cpu) continue;

        while (target.mailDone.load(std::memory_order_acquire) < cpu.waitFor[i] && target.running.load(std::memory_order_seq_cst) != 0)
        {
            // The target may be waiting for this CPU in the same way.
            if (cpu.mailDone.load(std::memory_order_relaxed) < cpu.mailPosted.load(std::memory_order_acquire)) ServiceMail(cpu);
            // On a host with fewer free cores than CPUs the target may not even be running.
            if (++spins % 256 == 0) std::this_thread::yield();
            else __builtin_ia32_pause();
        }
    }
}

// --------------------------------------------------------------------------------------- what generated code calls

using Helper = U32 (*)(Cpu*, const Site*, U64);

static void Undefined(Cpu& cpu, const Site& site, Types::Status status)
{
    static std::mutex mutex;
    static U32 seen[64];
    static U32 count = 0;

    {
        std::lock_guard<std::mutex> lock(mutex);
        if (count < 64 && std::find(seen, seen + count, site.insn.raw) == seen + count)
        {
            seen[count++] = site.insn.raw;
            LOG_WARN(Log::Category::Cpu, "x86-jit: undefined instruction 0x%08x (%s, %s) at 0x%llx el%u", site.insn.raw, Decoder::OpName(site.insn.op),
                     Types::StatusName(status), static_cast<unsigned long long>(site.pc), cpu.core->currentEl);
        }
    }

    Exception::RaiseUndefined(*cpu.core);
}

// The block counted all its instructions on entry. 1: leave the block.
static U32 Finish(Cpu& cpu, const Site& site, bool counted)
{
    CpuState::Core& core = *cpu.core;

    if (counted) core.instructionsRetired -= 1;

    const U32 requests = ExitWord(cpu).fetch_and(~SYNCHRONOUS_EXITS, std::memory_order_acq_rel) & ~SYNCHRONOUS_EXITS;

    if (core.pc == site.pc + 4 && requests == 0 && !site.endsBlock) return 0;

    core.instructionsRetired -= site.remaining;
    return 1;
}

static U32 ExecuteSite(Cpu& cpu, const Site& site)
{
    cpu.stats.helperCalls += 1;
    if (gProfile) gProfileCounts[static_cast<U32>(site.insn.op)].fetch_add(1, std::memory_order_relaxed);

    const Types::Status status = Interpreter::Execute(*cpu.core, site.insn);

    if (!Types::IsOk(status))
    {
        cpu.core->instructionsRetired -= 1;
        Undefined(cpu, site, status);
    }

    return Finish(cpu, site, Types::IsOk(status));
}

template <typename T> static T AtomicModify(Op op, T* host, T operand)
{
    using Signed = std::make_signed_t<T>;
    std::atomic_ref<T> cell(*host);
    T old = cell.load(std::memory_order_relaxed);

    while (true)
    {
        T next = old;
        switch (op)
        {
            case Op::Swp: next = operand; break;
            case Op::LdAdd: next = static_cast<T>(old + operand); break;
            case Op::LdClr: next = static_cast<T>(old & ~operand); break;
            case Op::LdEor: next = static_cast<T>(old ^ operand); break;
            case Op::LdSet: next = static_cast<T>(old | operand); break;
            case Op::LdUmax: next = std::max(old, operand); break;
            case Op::LdUmin: next = std::min(old, operand); break;
            case Op::LdSmax: next = static_cast<Signed>(old) > static_cast<Signed>(operand) ? old : operand; break;
            case Op::LdSmin: next = static_cast<Signed>(old) < static_cast<Signed>(operand) ? old : operand; break;
            default: break;
        }
        if (cell.compare_exchange_weak(old, next, std::memory_order_seq_cst)) return old;
    }
}

static U64 AtomicModifySized(Op op, void* host, U64 operand, U32 bytes)
{
    if (bytes == 8) return AtomicModify<U64>(op, static_cast<U64*>(host), operand);
    if (bytes == 4) return AtomicModify<U32>(op, static_cast<U32*>(host), static_cast<U32>(operand));
    if (bytes == 2) return AtomicModify<U16>(op, static_cast<U16*>(host), static_cast<U16>(operand));
    return AtomicModify<U8>(op, static_cast<U8*>(host), static_cast<U8>(operand));
}

// Returns whether the store happened; `expected` receives what was there.
static bool CompareSwapSized(void* host, U64& expected, U64 desired, U32 bytes)
{
    const auto swap = [&]<typename T>(T* cell)
    {
        T old = static_cast<T>(expected);
        const bool done = std::atomic_ref<T>(*cell).compare_exchange_strong(old, static_cast<T>(desired), std::memory_order_seq_cst);
        expected = old;
        return done;
    };

    if (bytes == 8) return swap(static_cast<U64*>(host));
    if (bytes == 4) return swap(static_cast<U32*>(host));
    if (bytes == 2) return swap(static_cast<U16*>(host));
    return swap(static_cast<U8*>(host));
}

static bool CompareSwap16(void* host, U64& lo, U64& hi, U64 newLo, U64 newHi)
{
    bool done = false;
    __asm__ __volatile__("lock cmpxchg16b %1" : "=@ccz"(done), "+m"(*static_cast<unsigned __int128*>(host)), "+a"(lo), "+d"(hi)
                         : "b"(newLo), "c"(newHi) : "memory");
    return done;
}

static bool IsAtomicOp(Op op)
{
    switch (op)
    {
        case Op::Ldxr: case Op::Ldaxr: case Op::Ldxp: case Op::Stxr: case Op::Stlxr: case Op::Stxp: case Op::Cas: case Op::Casp:
        case Op::Swp: case Op::LdAdd: case Op::LdClr: case Op::LdEor: case Op::LdSet: case Op::LdSmax: case Op::LdSmin:
        case Op::LdUmax: case Op::LdUmin: return true;
        default: return false;
    }
}

// Exclusives and LSE atomics on RAM, with host atomics. An exclusive pair is value based: the store succeeds when memory
// still holds what the load saw. Sets pc, to a vector if it aborts. False: let the interpreter do it (alignment, device memory).
static bool ExecuteAtomic(Cpu& cpu, const Decoder::Instruction& insn)
{
    CpuState::Core& core = *cpu.core;
    const U32 bytes = insn.accessSize;
    const bool pair = insn.op == Op::Ldxp || insn.op == Op::Stxp || insn.op == Op::Casp;
    const bool load = insn.op == Op::Ldxr || insn.op == Op::Ldaxr || insn.op == Op::Ldxp;
    const bool conditional = insn.op == Op::Stxr || insn.op == Op::Stlxr || insn.op == Op::Stxp;
    const U32 total = pair ? bytes * 2 : bytes;
    const U64 address = Mmu::StripTag(CpuState::ReadGprOrSp(core, insn.rn));
    const U64 mask = bytes == 8 ? ~U64(0) : (U64(1) << (bytes * 8)) - 1;

    if ((address & (total - 1)) != 0) return false;

    if (conditional && (cpu.exclusive.address != address || cpu.exclusive.size != total))
    {
        cpu.exclusive.size = 0;
        CpuState::WriteGpr(core, insn.rm, 1);
        core.pc += 4;
        return true;
    }

    Mmu::TranslationResult where = {};
    Mmu::FaultInfo fault = {};
    const Types::Status status = Mmu::Translate(core, address, load ? Types::AccessType::Read : Types::AccessType::Write, where, fault);
    if (!Types::IsOk(status))
    {
        if (load) return false;
        // Not through the interpreter: it would walk again, and by then another CPU may have made the page writable.
        cpu.exclusive.size = 0;
        Interpreter::AbortAtomic(core, address, status);
        return true;
    }
    if (where.host == nullptr) return false;

    if (load)
    {
        U64 lo = 0;
        U64 hi = 0;
        if (total == 16)
        {
            // An aligned 16-byte load is atomic on every x86-64 CPU with AVX, and those are the only ones with SSE4.2 this has to run on.
            // cmpxchg16b would write, which a read-only page does not allow.
            __asm__ __volatile__("movdqa %2, %%xmm0\n\tmovq %%xmm0, %0\n\tpextrq $1, %%xmm0, %1" : "=r"(lo), "=r"(hi) : "m"(*static_cast<unsigned __int128*>(where.host)) : "xmm0");
        }
        else if (total == 8) lo = __atomic_load_n(static_cast<U64*>(where.host), __ATOMIC_ACQUIRE);
        else if (total == 4) lo = __atomic_load_n(static_cast<U32*>(where.host), __ATOMIC_ACQUIRE);
        else if (total == 2) lo = __atomic_load_n(static_cast<U16*>(where.host), __ATOMIC_ACQUIRE);
        else lo = __atomic_load_n(static_cast<U8*>(where.host), __ATOMIC_ACQUIRE);

        cpu.exclusive = { address, lo, hi, total };
        if (pair && bytes == 4)
        {
            CpuState::WriteGpr(core, insn.rd, lo & 0xFFFFFFFFull);
            CpuState::WriteGpr(core, insn.rt2, lo >> 32);
        }
        else
        {
            CpuState::WriteGpr(core, insn.rd, lo);
            if (pair) CpuState::WriteGpr(core, insn.rt2, hi);
        }
        core.pc += 4;        return true;
    }

    if (conditional)
    {
        bool done = false;
        const U64 first = CpuState::ReadGpr(core, insn.rd);
        const U64 second = pair ? CpuState::ReadGpr(core, insn.rt2) : 0;

        if (total == 16) done = CompareSwap16(where.host, cpu.exclusive.lo, cpu.exclusive.hi, first, second);
        else if (pair) done = CompareSwapSized(where.host, cpu.exclusive.lo, (first & 0xFFFFFFFFull) | (second << 32), 8);
        else done = CompareSwapSized(where.host, cpu.exclusive.lo, first, bytes);

        cpu.exclusive.size = 0;
        CpuState::WriteGpr(core, insn.rm, done ? 0 : 1);
        core.pc += 4;        return true;
    }

    if (insn.op == Op::Cas)
    {
        U64 expected = CpuState::ReadGpr(core, insn.rm) & mask;
        CompareSwapSized(where.host, expected, CpuState::ReadGpr(core, insn.rd), bytes);
        CpuState::WriteGpr(core, insn.rm, expected);
        core.pc += 4;        return true;
    }

    if (insn.op == Op::Casp)
    {
        U64 lo = CpuState::ReadGpr(core, insn.rm) & mask;
        U64 hi = CpuState::ReadGpr(core, insn.rm + 1u) & mask;
        const U64 newLo = CpuState::ReadGpr(core, insn.rd);
        const U64 newHi = CpuState::ReadGpr(core, insn.rd + 1u);

        if (bytes == 8) CompareSwap16(where.host, lo, hi, newLo, newHi);
        else
        {
            U64 joined = lo | (hi << 32);
            CompareSwapSized(where.host, joined, (newLo & mask) | (newHi << 32), 8);
            lo = joined & mask;
            hi = joined >> 32;
        }
        CpuState::WriteGpr(core, insn.rm, lo);
        CpuState::WriteGpr(core, insn.rm + 1u, hi);
        core.pc += 4;        return true;
    }

    const U64 old = AtomicModifySized(insn.op, where.host, CpuState::ReadGpr(core, insn.rm), bytes);
    CpuState::WriteGpr(core, insn.rd, old);
    core.pc += 4;    return true;
}

static bool IsStoreOp(Op op)
{
    switch (op)
    {
        case Op::StrImm: case Op::StrReg: case Op::Stur: case Op::Sturb: case Op::Stlr: case Op::Stp: case Op::Sttr: case Op::Sttrb: case Op::Sttrh:
        case Op::FpStr: case Op::FpStp: case Op::Stxr: case Op::Stlxr: case Op::Stxp: case Op::Cas: case Op::Casp: case Op::Swp:
        case Op::LdAdd: case Op::LdClr: case Op::LdEor: case Op::LdSet: case Op::LdSmax: case Op::LdSmin: case Op::LdUmax: case Op::LdUmin:
        case Op::St1Multiple: case Op::St2Multiple: case Op::St3Multiple: case Op::St4Multiple: case Op::St1Single: case Op::St2Single:
        case Op::St3Single: case Op::St4Single: case Op::Sys: return true;
        default: return false;
    }
}

// A memory access whose page is not in the inline table.
static U32 HelperMemory(Cpu* cpu, const Site* site, U64 address)
{
    CpuState::Core& core = *cpu->core;
    U32 leave = 0;

    core.pc = site->pc;

    if (IsAtomicOp(site->insn.op) && ExecuteAtomic(*cpu, site->insn))
    {
        cpu->stats.helperCalls += 1;
        leave = Finish(*cpu, *site, false);
    }
    else
    {
        leave = ExecuteSite(*cpu, *site);
    }

    // Finish() moved pc on only when the access worked.
    if (core.pc == site->pc + 4) FillLine(*cpu, address, IsStoreOp(site->insn.op), site->unprivileged);

    return leave;
}

static U32 HelperExecute(Cpu* cpu, const Site* site, U64)
{
    cpu->core->pc = site->pc;

    if (IsAtomicOp(site->insn.op) && ExecuteAtomic(*cpu, site->insn))
    {
        return Finish(*cpu, *site, false);
    }

    return ExecuteSite(*cpu, *site);
}

// The guest may have unmasked interrupts while one is waiting.
static U32 HelperInterrupts(Cpu* cpu, const Site* site, U64)
{
    if (!Exception::HasPendingInterrupt(*cpu->core)) return 0;

    cpu->core->pc = site->pc + 4;
    cpu->core->instructionsRetired -= site->remaining;
    return 1;
}

static U32 HelperBarrier(Cpu* cpu, const Site* site, U64)
{
    cpu->core->pc = site->pc + 4;
    const U64 flushes = cpu->stats.fullFlushes;
    WaitForShootdowns(*cpu);
    const U32 leave = Finish(*cpu, *site, false);
    if (leave == 0 && cpu->stats.fullFlushes != flushes) // this block is gone; its links must not be patched any more
    {
        cpu->core->instructionsRetired -= site->remaining;
        return 1;
    }
    return leave;
}

static U32 Leave(Cpu& cpu, const Site& site, X86Jit::Exit reason, U64 pc)
{
    cpu.core->pc = pc;
    cpu.core->instructionsRetired -= site.remaining;
    cpu.exitReason = 1 + static_cast<U32>(reason);
    return 1;
}

static U32 HelperSystem(Cpu* cpu, const Site* site, U64)
{
    CpuState::Core& core = *cpu->core;
    const Decoder::Instruction& insn = site->insn;
    const U32 op1 = (insn.raw >> 16) & 7;
    const U32 crn = (insn.raw >> 12) & 15;
    const U32 crm = (insn.raw >> 8) & 15;
    const U32 op2 = (insn.raw >> 5) & 7;

    core.pc = site->pc;

    switch (insn.op)
    {
        case Op::Hvc:
            if (core.currentEl == 0) { Undefined(*cpu, *site, Types::Status::Permission); return Finish(*cpu, *site, true); }
            return Leave(*cpu, *site, X86Jit::Exit::Hvc, site->pc + 4);
        case Op::Smc:
            if (core.currentEl == 0) { Undefined(*cpu, *site, Types::Status::Permission); return Finish(*cpu, *site, true); }
            return Leave(*cpu, *site, X86Jit::Exit::Smc, site->pc);
        case Op::Hlt: return Leave(*cpu, *site, X86Jit::Exit::Halt, site->pc);
        case Op::Wfi: return Leave(*cpu, *site, X86Jit::Exit::Wfi, site->pc + 4);
        case Op::Wfe:
            for (U32 i = 0; i < 16; ++i) __builtin_ia32_pause();
            core.pc += 4;
            return Finish(*cpu, *site, false);
        case Op::Clrex:
            cpu->exclusive.size = 0;
            core.pc += 4;
            return Finish(*cpu, *site, false);
        case Op::Eret:
        case Op::Eretaa:
        case Op::Eretab:
            if (core.currentEl == 1 && (core.spsr[1] & PSTATE_AARCH32) != 0) return Leave(*cpu, *site, X86Jit::Exit::Aarch32, site->pc);
            cpu->exclusive.size = 0;
            break;
        case Op::Msr:
        {
            const U32 leave = ExecuteSite(*cpu, *site);
            if ((crn == 1 && crm == 0) || (crn == 2 && crm == 0) || crn == 10) cpu->contextDirty = true;
            return leave;
        }
        case Op::Sys:
        {
            const U64 value = CpuState::ReadGpr(core, insn.rd);

            if (crn == 8)
            {
                const Message message = { Maintenance::TlbOperand, static_cast<U8>(crm), static_cast<U8>(op1 == 0 ? op2 : 0), value };
                Apply(*cpu, message);
                if (crm != 7 && crm != 6) Broadcast(*cpu, message);
                core.pc += 4;
                return Finish(*cpu, *site, false);
            }

            if (crn == 7 && op1 == 0 && (crm == 1 || crm == 5) && op2 == 0) // IC IALLUIS, IC IALLU
            {
                const Message message = { Maintenance::CodeAll, 0, 0, 0 };
                core.pc += 4;
                const U32 leave = Finish(*cpu, *site, false);
                Apply(*cpu, message); // the site is gone after this
                if (crm == 1) Broadcast(*cpu, message);
                (void)leave;
                return 1;
            }

            if (crn == 7 && op1 == 3 && crm == 5 && op2 == 1) // IC IVAU
            {
                Mmu::TranslationResult where = {};
                Mmu::FaultInfo fault = {};
                const U64 address = Mmu::StripTag(value);

                if (!Types::IsOk(Mmu::Translate(core, address, Types::AccessType::Read, where, fault)))
                {
                    Exception::RaiseCacheMaintenanceAbort(core, address, fault.faultStatusCode);
                    return Finish(*cpu, *site, false);
                }

                std::atomic_thread_fence(std::memory_order_seq_cst);
                if (gCodePages[CodePageSlot(where.physicalAddress)].load(std::memory_order_relaxed) != 0)
                {
                    const Message message = { Maintenance::CodeLine, 0, 0, where.physicalAddress };
                    Apply(*cpu, message);
                    Broadcast(*cpu, { Maintenance::CodePage, 0, 0, where.physicalAddress & ~Types::PAGE_MASK });
                }
                core.pc += 4;
                return Finish(*cpu, *site, false);
            }
            break;
        }
        default: break;
    }

    return ExecuteSite(*cpu, *site);
}

// ---------------------------------------------------------------------------------------------------------- translator

namespace
{
    constexpr I32 CoreOffset(size_t offset) { return static_cast<I32>(offset) - 128; }
    constexpr Mem CoreMem(size_t offset) { return { R15, CoreOffset(offset) }; }
    constexpr Mem CpuMem(size_t offset) { return { R14, static_cast<I32>(offset) }; }
    constexpr Mem PcMem() { return CoreMem(offsetof(CpuState::Core, pc)); }
    constexpr size_t FLAGS = offsetof(CpuState::Core, flags);
    constexpr Mem FlagN() { return CoreMem(FLAGS + 0); }
    constexpr Mem FlagZ() { return CoreMem(FLAGS + 1); }
    constexpr Mem FlagC() { return CoreMem(FLAGS + 2); }
    constexpr Mem FlagV() { return CoreMem(FLAGS + 3); }

    constexpr Reg POOL[] = { RBX, RBP, RSI, RDI, R8, R9, R10, R11, R12 };
    constexpr U32 POOL_SIZE = sizeof(POOL);
    constexpr U8 FREE = 0xFF;

    struct RegState
    {
        U8 guest[POOL_SIZE]; // which guest register each pool register holds
        bool dirty[POOL_SIZE];
        U8 where[32];        // the reverse
        U64 constant[32];
        U32 known;           // the value is `constant`
        U32 pending;         // ... and only there: neither in a register nor in memory
    };

    enum class FlagKind : U8 { None, Sub, Add, Logic };

    struct Cold
    {
        Label from;
        RegState before;
        U8 after[POOL_SIZE];
        Site* site;
        Helper helper;
        U8* join;
    };

    struct LinkStub
    {
        U8* jump; // just past the rel32
        U64 target;
    };

    enum class FlagUse : U8 { None, Reads, Writes, Unknown };

    FlagUse FlagUseOf(Op op)
    {
        switch (op)
        {
            case Op::AddsImm: case Op::SubsImm: case Op::AndsImm: case Op::AddsShifted: case Op::SubsShifted: case Op::AddsExtended:
            case Op::SubsExtended: case Op::AndsShifted: case Op::BicsShifted: return FlagUse::Writes;
            case Op::Adr: case Op::Adrp: case Op::AddImm: case Op::SubImm: case Op::AndImm: case Op::OrrImm: case Op::EorImm: case Op::Movn:
            case Op::Movz: case Op::Movk: case Op::Sbfm: case Op::Bfm: case Op::Ubfm: case Op::Extr: case Op::AddShifted: case Op::SubShifted:
            case Op::AddExtended: case Op::SubExtended: case Op::AndShifted: case Op::BicShifted: case Op::OrrShifted: case Op::OrnShifted:
            case Op::EorShifted: case Op::EonShifted: case Op::Madd: case Op::Msub: case Op::Smaddl: case Op::Smsubl: case Op::Umaddl:
            case Op::Umsubl: case Op::Smulh: case Op::Umulh: case Op::Udiv: case Op::Sdiv: case Op::Lslv: case Op::Lsrv: case Op::Asrv:
            case Op::Rorv: case Op::Rev: case Op::Rev32: case Op::Rbit: case Op::Clz: case Op::Nop: case Op::BtiHint: return FlagUse::None;
            default: return FlagUse::Unknown;
        }
    }

    class Translator
    {
    public:
        Translator(Cpu& owner, U64 blockPc, U64 blockPhys, U8 blockMode) : cpu(owner), pc(blockPc), phys(blockPhys), mode(blockMode), el(blockMode & MODE_EL_MASK) {}

        U8* Translate(const U32* words, U32& count);

    private:
        Cpu& cpu;
        Emitter e;
        U64 pc;
        U64 phys;
        U8 mode;
        U8 el;
        U64 at = 0;       // pc of the current instruction
        U32 position = 0;
        U32 total = 0;
        Decoder::Instruction insns[MAX_BLOCK];
        RegState regs;
        U32 pinned = 0;
        U32 clock = 0;
        U32 used[POOL_SIZE] = {};
        FlagKind fused = FlagKind::None;     // the host flags hold the guest's
        FlagKind nextFused = FlagKind::None;
        bool ended = false;
        std::vector<Cold> cold;
        std::vector<LinkStub> stubs;

        // ---- register cache
        Mem GuestMem(U32 g) const
        {
            if (g < 31) return CoreMem(offsetof(CpuState::Core, x) + g * 8);
            const U32 bank = (el == 0 || (mode & MODE_SPSEL) == 0) ? 0 : el;
            return CoreMem(offsetof(CpuState::Core, sp) + bank * 8);
        }

        void StoreConstant(U32 g, U64 value)
        {
            if (static_cast<I64>(value) == static_cast<I32>(value)) { e.StoreImm(GuestMem(g), static_cast<I32>(value), 8); return; }
            e.MovImm(RAX, value);
            e.Store64(GuestMem(g), RAX);
        }

        // Everything the guest can see goes to memory. Clobbers RAX when a wide constant is waiting; keeps the flags.
        void Spill(const RegState& state)
        {
            for (U32 i = 0; i < POOL_SIZE; ++i)
            {
                if (state.guest[i] != FREE && state.dirty[i]) e.Store64(GuestMem(state.guest[i]), POOL[i]);
            }
            for (U32 g = 0; g < 32; ++g)
            {
                if ((state.pending >> g) & 1) StoreConstant(g, state.constant[g]);
            }
        }

        void SpillAll()
        {
            Spill(regs);
            for (bool& dirty : regs.dirty) dirty = false;
            regs.pending = 0;
        }

        void ForgetAll()
        {
            for (U8& g : regs.guest) g = FREE;
            for (bool& dirty : regs.dirty) dirty = false;
            for (U8& w : regs.where) w = FREE;
            regs.known = 0;
            regs.pending = 0;
            pinned = 0;
        }

        U32 Allocate()
        {
            U32 best = POOL_SIZE;
            for (U32 i = 0; i < POOL_SIZE; ++i)
            {
                if ((pinned >> i) & 1) continue;
                if (regs.guest[i] == FREE) { best = i; break; }
                if (best == POOL_SIZE || used[i] < used[best]) best = i;
            }
            if (best == POOL_SIZE) __builtin_trap();

            const U8 old = regs.guest[best];
            if (old != FREE)
            {
                if (regs.dirty[best]) e.Store64(GuestMem(old), POOL[best]);
                regs.where[old] = FREE;
            }
            regs.guest[best] = FREE;
            regs.dirty[best] = false;
            pinned |= 1u << best;
            used[best] = ++clock;
            return best;
        }

        void Bind(U32 slot, U32 g)
        {
            regs.guest[slot] = static_cast<U8>(g);
            regs.where[g] = static_cast<U8>(slot);
        }

        // The guest register's value, for reading. Slot 31 is SP.
        Reg UseSp(U32 g)
        {
            U32 slot = regs.where[g];
            if (slot != FREE)
            {
                pinned |= 1u << slot;
                used[slot] = ++clock;
                return POOL[slot];
            }
            slot = Allocate();
            if ((regs.pending >> g) & 1)
            {
                e.MovImm(POOL[slot], regs.constant[g]);
                regs.pending &= ~(1u << g);
                regs.dirty[slot] = true;
            }
            else
            {
                e.Load64(POOL[slot], GuestMem(g));
            }
            Bind(slot, g);
            return POOL[slot];
        }

        // Slot 31 reads as zero, in `scratch`.
        Reg Use(U32 g, Reg scratch)
        {
            if (g == ZR) { e.MovImm(scratch, 0); return scratch; }
            return UseSp(g);
        }

        // A register to write the guest register's whole new value to.
        Reg DefSp(U32 g)
        {
            regs.known &= ~(1u << g);
            regs.pending &= ~(1u << g);
            U32 slot = regs.where[g];
            if (slot == FREE)
            {
                slot = Allocate();
                Bind(slot, g);
            }
            pinned |= 1u << slot;
            used[slot] = ++clock;
            regs.dirty[slot] = true;
            return POOL[slot];
        }

        Reg Def(U32 g, Reg scratch) { return g == ZR ? scratch : DefSp(g); }

        void DefConstant(U32 g, U64 value)
        {
            if (g == ZR) return;
            const U32 slot = regs.where[g];
            if (slot != FREE)
            {
                regs.guest[slot] = FREE;
                regs.dirty[slot] = false;
                regs.where[g] = FREE;
            }
            regs.known |= 1u << g;
            regs.pending |= 1u << g;
            regs.constant[g] = value;
        }

        bool Known(U32 g) const { return ((regs.known >> g) & 1) != 0; }

        // ---- helpers
        Site* NewSite(const Decoder::Instruction& insn, bool endsBlock, bool unprivileged)
        {
            Site* site = static_cast<Site*>(AllocateMeta(cpu, sizeof(Site)));
            site->insn = insn;
            site->pc = at;
            site->remaining = static_cast<U16>(total - position - 1);
            site->endsBlock = endsBlock;
            site->unprivileged = unprivileged;
            return site;
        }

        void Call(Site* site, Helper helper)
        {
            e.Mov(true, RDI, R14);
            e.MovImm(RSI, reinterpret_cast<U64>(site));
            e.MovImm(RAX, reinterpret_cast<U64>(helper));
            e.CallReg(RAX);
        }

        // In line, with no register state kept across.
        void CallOut(const Decoder::Instruction& insn, Helper helper, bool endsBlock)
        {
            Site* site = NewSite(insn, endsBlock, false);
            SpillAll();
            ForgetAll();
            Call(site, helper);
            if (endsBlock)
            {
                e.JmpTo(cpu.exitStub);
                ended = true;
                return;
            }
            e.Test(false, RAX, RAX);
            e.JccTo(CC_NE, cpu.exitStub);
        }

        // Begin an instruction with an out-of-line path. All guest inputs must be in registers by now, none changed yet.
        Cold& BeginCold(const Decoder::Instruction& insn, Helper helper, bool unprivileged = false)
        {
            cold.emplace_back();
            Cold& path = cold.back();
            path.before = regs;
            path.site = NewSite(insn, false, unprivileged);
            path.helper = helper;
            return path;
        }

        void EndCold(Cold& path)
        {
            std::copy_n(regs.guest, POOL_SIZE, path.after);
            path.join = e.p;
        }

        void EmitColdPaths();

        // ---- flags
        bool FlagsDead() const
        {
            for (U32 next = position + 1; next < total; ++next)
            {
                switch (FlagUseOf(insns[next].op))
                {
                    case FlagUse::None: continue;
                    case FlagUse::Writes: return true;
                    default: return false;
                }
            }
            return false;
        }

        void StoreFlags(FlagKind kind)
        {
            nextFused = kind;
            if (FlagsDead()) return;
            e.SetMem(CC_S, FlagN());
            e.SetMem(CC_E, FlagZ());
            if (kind == FlagKind::Logic)
            {
                e.StoreImm(FlagC(), 0, 2);
                return;
            }
            e.SetMem(kind == FlagKind::Sub ? CC_AE : CC_B, FlagC());
            e.SetMem(CC_O, FlagV());
        }

        // The x86 condition that stands for the guest's. Uses the live host flags if it can, else loads the guest's (clobbers DL).
        Cond Condition(U32 code)
        {
            if (fused != FlagKind::None)
            {
                static constexpr Cond SUB[14] = { CC_E, CC_NE, CC_AE, CC_B, CC_S, CC_NS, CC_O, CC_NO, CC_A, CC_BE, CC_GE, CC_L, CC_G, CC_LE };
                Cond c = SUB[code];
                const U32 pair = code >> 1;
                if (fused == FlagKind::Sub) return c;
                if (pair == 1) return static_cast<Cond>(c ^ 1); // carry is not inverted
                if (pair != 4) return c;
            }

            const Cond invert = static_cast<Cond>(code & 1);
            const auto flip = [invert](Cond c) { return static_cast<Cond>(c ^ invert); };
            switch (code >> 1)
            {
                case 0: e.AluMI8(CMP, FlagZ(), 0); return flip(CC_NE);
                case 1: e.AluMI8(CMP, FlagC(), 0); return flip(CC_NE);
                case 2: e.AluMI8(CMP, FlagN(), 0); return flip(CC_NE);
                case 3: e.AluMI8(CMP, FlagV(), 0); return flip(CC_NE);
                case 4: e.LoadZx(RDX, FlagC(), 1); e.AluR8M(CMP, RDX, FlagZ()); return flip(CC_A);
                case 5: e.LoadZx(RDX, FlagN(), 1); e.AluR8M(CMP, RDX, FlagV()); return flip(CC_E);
                default:
                    e.LoadZx(RDX, FlagN(), 1);
                    e.AluR8M(XOR, RDX, FlagV());
                    e.AluR8M(OR, RDX, FlagZ());
                    return flip(CC_E);
            }
        }

        // ---- integer
        // d = a op b for registers; any of them may coincide.
        void Combine(Alu op, bool w, Reg d, Reg a, Reg b)
        {
            if (d == a) { e.AluRR(op, w, d, b); return; }
            if (d == b)
            {
                if (op != SUB) { e.AluRR(op, w, d, a); return; }
                e.Mov(w, RAX, a);
                e.AluRR(op, w, RAX, b);
                e.Mov(w, d, RAX);
                return;
            }
            e.Mov(w, d, a);
            e.AluRR(op, w, d, b);
        }

        void CombineImm(Alu op, bool w, Reg d, Reg a, U64 imm)
        {
            const I64 value = w ? static_cast<I64>(imm) : static_cast<I64>(static_cast<I32>(imm));
            if (value != static_cast<I32>(value))
            {
                e.MovImm(RDX, imm);
                Combine(op, w, d, a, RDX);
                return;
            }
            if (d != a) e.Mov(w, d, a);
            e.AluRI(op, w, d, static_cast<I32>(value));
        }

        void AddSub(const Decoder::Instruction& i, bool subtract, bool flags);
        void AddSubImm(const Decoder::Instruction& i, bool subtract, bool flags);
        void Logical(const Decoder::Instruction& i);
        void LogicalImm(const Decoder::Instruction& i);
        void Bitfield(const Decoder::Instruction& i);
        void Multiply(const Decoder::Instruction& i);
        void Divide(const Decoder::Instruction& i);
        void Select(const Decoder::Instruction& i);
        void ConditionalCompare(const Decoder::Instruction& i);
        void Carry(const Decoder::Instruction& i);
        void ReverseBits(const Decoder::Instruction& i);

        // The second operand of a shifted- or extended-register instruction, in a register the caller must not change.
        Reg ShiftedOperand(const Decoder::Instruction& i)
        {
            Reg b = Use(i.rm, RDX);
            if (i.shiftAmount == 0) return b;
            static constexpr Shift KIND[4] = { SHL, SHR, SAR, ROR };
            if (b != RDX) e.Mov(i.is64Bit, RDX, b);
            e.ShiftImm(KIND[static_cast<U8>(i.shiftType)], i.is64Bit, RDX, i.shiftAmount);
            return RDX;
        }

        void Extend(Reg d, Reg s, Decoder::ExtendType type)
        {
            const U32 bytes = 1u << (static_cast<U8>(type) & 3);
            if (static_cast<U8>(type) >= 4) e.MovSxReg(true, d, s, bytes);
            else e.MovZxReg(d, s, bytes);
        }

        // ---- memory
        // Leaves the untagged address in RAX. Everything it needs is in registers already.
        struct Address { Reg base; Reg index; bool constant; U64 value; };
        Address PrepareAddress(const Decoder::Instruction& i)
        {
            Address a = { NO_REG, NO_REG, false, 0 };
            if (i.indexMode == Decoder::IndexMode::Literal) { a.constant = true; a.value = at + static_cast<U64>(i.immediate); return a; }
            const bool indexed = i.indexMode == Decoder::IndexMode::RegisterOffset;
            const bool writeback = i.indexMode == Decoder::IndexMode::PreIndex || i.indexMode == Decoder::IndexMode::PostIndex;
            if (Known(i.rn) && !indexed && !writeback && i.rn != SP)
            {
                a.constant = true;
                a.value = regs.constant[i.rn] + static_cast<U64>(i.immediate);
                return a;
            }
            a.base = UseSp(i.rn);
            if (indexed && i.rm != ZR) a.index = UseSp(i.rm);
            return a;
        }

        void EmitAddress(const Decoder::Instruction& i, const Address& a, bool strip)
        {
            if (a.constant) { e.MovImm(RAX, strip ? Mmu::StripTag(a.value) : a.value); return; }
            if (i.indexMode == Decoder::IndexMode::RegisterOffset)
            {
                if (a.index == NO_REG) e.Mov(true, RAX, a.base);
                else if ((static_cast<U8>(i.extendType) & 3) == 3 && i.shiftAmount <= 3) e.Lea(true, RAX, { a.base, 0, a.index, i.shiftAmount });
                else
                {
                    Extend(RDX, a.index, i.extendType);
                    if (i.shiftAmount <= 3) e.Lea(true, RAX, { a.base, 0, RDX, i.shiftAmount });
                    else { e.ShiftImm(SHL, true, RDX, i.shiftAmount); e.Lea(true, RAX, { a.base, 0, RDX, 0 }); }
                }
            }
            else
            {
                const I32 offset = i.indexMode == Decoder::IndexMode::PostIndex ? 0 : static_cast<I32>(i.immediate);
                if (offset == 0) e.Mov(true, RAX, a.base);
                else e.Lea(true, RAX, { a.base, offset });
            }
            if (strip) Strip();
        }

        void Strip() { e.ShiftImm(SHL, true, RAX, 8); e.ShiftImm(SAR, true, RAX, 8); }

        // RAX: guest address to host address. Clobbers RCX and RDX.
        void Lookup(Cold& path, U32 bytes, bool write, bool unprivileged)
        {
            e.Mov(false, RCX, RAX);
            e.ShiftImm(SHR, false, RCX, static_cast<U8>(Types::PAGE_SHIFT - TLB_LINE_SHIFT));
            e.AluRI(AND, false, RCX, static_cast<I32>((TLB_LINES - 1) << TLB_LINE_SHIFT));
            if (bytes > 1) e.Lea(true, RDX, { RAX, static_cast<I32>(bytes - 1) });
            else e.Mov(true, RDX, RAX);
            e.AluRI(AND, true, RDX, -4096);
            Reg table = R13;
            if (unprivileged && el != 0) { e.AluRM(ADD, true, RCX, CpuMem(offsetof(Cpu, userTable))); table = NO_REG; }
            const auto line = [&](size_t offset) -> Mem
            {
                if (table == NO_REG) return { RCX, static_cast<I32>(offset) };
                return { R13, static_cast<I32>(offset), RCX, 0 };
            };
            e.AluRM(CMP, true, RDX, line(write ? offsetof(TlbLine, writeTag) : offsetof(TlbLine, readTag)));
            e.Jcc(CC_NE, path.from);
            e.AluRM(ADD, true, RAX, line(offsetof(TlbLine, addend)));
        }

        bool NeedsStrip(bool unprivileged) const { return el == 0 || unprivileged; }

        void Writeback(const Decoder::Instruction& i, const Address& a)
        {
            if (i.indexMode != Decoder::IndexMode::PreIndex && i.indexMode != Decoder::IndexMode::PostIndex) return;
            if (i.immediate != 0) e.Lea(true, a.base, { a.base, static_cast<I32>(i.immediate) });
            regs.dirty[regs.where[i.rn]] = true;
            regs.known &= ~(1u << i.rn);
        }

        bool HasWriteback(const Decoder::Instruction& i) const
        {
            return i.indexMode == Decoder::IndexMode::PreIndex || i.indexMode == Decoder::IndexMode::PostIndex;
        }

        void LoadStore(const Decoder::Instruction& i, bool store, bool isSigned, bool unprivileged);
        void LoadStorePair(const Decoder::Instruction& i, bool store);
        void VectorLoadStore(const Decoder::Instruction& i, bool store, bool pair);
        void VectorMultiple(const Decoder::Instruction& i, bool store);
        void ExclusiveLoad(const Decoder::Instruction& i);
        void ExclusiveStore(const Decoder::Instruction& i);
        void AtomicModify(const Decoder::Instruction& i);
        void CompareAndSwap(const Decoder::Instruction& i);
        void ZeroCacheLine(const Decoder::Instruction& i);

        // ---- vector and floating point: values stay in memory between instructions
        Mem Vec(U32 n, U32 byte = 0) const { return CoreMem(offsetof(CpuState::Core, v) + n * 16 + byte); }
        bool Vector(const Decoder::Instruction& i);
        bool Floating(const Decoder::Instruction& i);

        // ---- control flow
        void ExitDirect(U64 target);
        void ExitIndirect(); // target in RAX
        void ExitConditional(Cond c, U64 target);
        bool System(const Decoder::Instruction& i);
        void InterruptCheck(const Decoder::Instruction& i);

        void One(const Decoder::Instruction& i);
    };
}

void Translator::EmitColdPaths()
{
    for (Cold& path : cold)
    {
        e.Bind(path.from);
        e.Mov(true, RDX, RAX);
        Spill(path.before);
        Call(path.site, path.helper);
        e.Test(false, RAX, RAX);
        e.JccTo(CC_NE, cpu.exitStub);
        for (U32 i = 0; i < POOL_SIZE; ++i)
        {
            if (path.after[i] != FREE) e.Load64(POOL[i], GuestMem(path.after[i]));
        }
        e.JmpTo(path.join);
    }

    for (const LinkStub& stub : stubs)
    {
        Emitter::Patch(stub.jump, e.p);
        e.MovImm(RAX, stub.target);
        e.Store64(PcMem(), RAX);
        e.MovImm(RAX, reinterpret_cast<U64>(stub.jump));
        e.Store64(CpuMem(offsetof(Cpu, linkSite)), RAX);
        e.MovImm(RAX, phys & ~Types::PAGE_MASK);
        e.Store64(CpuMem(offsetof(Cpu, linkPhys)), RAX);
        e.JmpTo(cpu.exitStub);
    }
}

void Translator::AddSubImm(const Decoder::Instruction& i, bool subtract, bool flags)
{
    const U64 imm = static_cast<U64>(i.immediate);

    if (!flags && Known(i.rn) && i.rn != SP && i.rd != SP)
    {
        const U64 value = subtract ? regs.constant[i.rn] - imm : regs.constant[i.rn] + imm;
        DefConstant(i.rd, i.is64Bit ? value : value & 0xFFFFFFFFull);
        return;
    }

    const Reg a = UseSp(i.rn);

    if (flags)
    {
        if (i.rd == ZR && subtract) e.AluRI(CMP, i.is64Bit, a, static_cast<I32>(imm));
        else CombineImm(subtract ? SUB : ADD, i.is64Bit, Def(i.rd, RAX), a, imm);
        StoreFlags(subtract ? FlagKind::Sub : FlagKind::Add);
        return;
    }

    const Reg d = DefSp(i.rd);
    if (imm == 0) e.Mov(i.is64Bit, d, a);
    else e.Lea(i.is64Bit, d, { a, subtract ? -static_cast<I32>(imm) : static_cast<I32>(imm) });
}

void Translator::AddSub(const Decoder::Instruction& i, bool subtract, bool flags)
{
    const bool extended = i.op == Op::AddExtended || i.op == Op::AddsExtended || i.op == Op::SubExtended || i.op == Op::SubsExtended;
    Reg a = NO_REG;
    Reg b = NO_REG;

    if (extended)
    {
        a = UseSp(i.rn);
        const Reg m = Use(i.rm, RDX);
        Extend(RDX, m, i.extendType);
        e.ShiftImm(SHL, true, RDX, i.shiftAmount);
        b = RDX;
    }
    else
    {
        a = Use(i.rn, RCX);
        // add with a small left shift is one lea
        if (!subtract && !flags && i.rn != ZR && i.rm != ZR && i.shiftType == Decoder::ShiftType::Lsl && i.shiftAmount <= 3)
        {
            const Reg m = UseSp(i.rm);
            const Reg d = Def(i.rd, RAX);
            e.Lea(i.is64Bit, d, { a, 0, m, i.shiftAmount });
            return;
        }
        b = ShiftedOperand(i);
    }

    if (i.rd == ZR && flags && subtract)
    {
        e.AluRR(CMP, i.is64Bit, a, b);
        StoreFlags(FlagKind::Sub);
        return;
    }

    const Reg d = (extended && !flags) ? DefSp(i.rd) : Def(i.rd, RAX);
    Combine(subtract ? SUB : ADD, i.is64Bit, d, a, b);
    if (flags) StoreFlags(subtract ? FlagKind::Sub : FlagKind::Add);
}

void Translator::LogicalImm(const Decoder::Instruction& i)
{
    const bool flags = i.op == Op::AndsImm;
    const Alu op = i.op == Op::OrrImm ? OR : i.op == Op::EorImm ? XOR : AND;
    const U64 imm = static_cast<U64>(i.immediate);

    if (i.op == Op::OrrImm && i.rn == ZR && i.rd != SP) { DefConstant(i.rd, i.is64Bit ? imm : imm & 0xFFFFFFFFull); return; }

    const Reg a = Use(i.rn, RCX);
    const Reg d = flags ? Def(i.rd, RAX) : DefSp(i.rd);
    CombineImm(op, i.is64Bit, d, a, i.is64Bit ? imm : imm & 0xFFFFFFFFull);
    if (flags) StoreFlags(FlagKind::Logic);
}

void Translator::Logical(const Decoder::Instruction& i)
{
    const bool flags = i.op == Op::AndsShifted || i.op == Op::BicsShifted;
    const bool invert = i.op == Op::BicShifted || i.op == Op::OrnShifted || i.op == Op::EonShifted || i.op == Op::BicsShifted;
    Alu op = AND;
    if (i.op == Op::OrrShifted || i.op == Op::OrnShifted) op = OR;
    if (i.op == Op::EorShifted || i.op == Op::EonShifted) op = XOR;

    if (op == OR && i.rn == ZR && i.shiftAmount == 0) // mov, mvn
    {
        if (i.rm == ZR) { DefConstant(i.rd, invert ? (i.is64Bit ? ~U64(0) : 0xFFFFFFFFull) : 0); return; }
        if (!invert && Known(i.rm)) { DefConstant(i.rd, i.is64Bit ? regs.constant[i.rm] : regs.constant[i.rm] & 0xFFFFFFFFull); return; }
        const Reg m = UseSp(i.rm);
        const Reg d = Def(i.rd, RAX);
        if (d != m || !i.is64Bit) e.Mov(i.is64Bit, d, m);
        if (invert) e.Not(i.is64Bit, d);
        return;
    }

    const Reg a = Use(i.rn, RCX);
    Reg b = ShiftedOperand(i);
    if (invert)
    {
        if (b != RDX) e.Mov(i.is64Bit, RDX, b);
        e.Not(i.is64Bit, RDX);
        b = RDX;
    }

    if (flags && i.rd == ZR)
    {
        e.Test(i.is64Bit, a, b);
        StoreFlags(FlagKind::Logic);
        return;
    }

    const Reg d = Def(i.rd, RAX);
    Combine(op, i.is64Bit, d, a, b);
    if (flags) StoreFlags(FlagKind::Logic);
}

void Translator::Bitfield(const Decoder::Instruction& i)
{
    const bool w = i.is64Bit;
    const U32 width = w ? 64 : 32;
    const U32 immr = static_cast<U32>(i.immediate);
    const U32 imms = i.shiftAmount;
    const bool isSigned = i.op == Op::Sbfm;
    const U32 up = width - 1 - imms;
    const U32 down = imms >= immr ? immr + up : immr - imms - 1;

    const Reg n = Use(i.rn, RCX);

    if (i.op != Op::Bfm)
    {
        const Reg d = Def(i.rd, RAX);
        if (immr == 0 && (imms == 7 || imms == 15 || (imms == 31 && w)))
        {
            const U32 bytes = (imms + 1) / 8;
            if (isSigned) e.MovSxReg(w, d, n, bytes);
            else e.MovZxReg(d, n, bytes);
            return;
        }
        if (d != n || !w) e.Mov(w, d, n);
        e.ShiftImm(SHL, w, d, static_cast<U8>(up));
        e.ShiftImm(isSigned ? SAR : SHR, w, d, static_cast<U8>(down));
        return;
    }

    if (i.rd == ZR) return;

    const U32 bits = imms >= immr ? imms - immr + 1 : imms + 1;
    const U32 lsb = imms >= immr ? 0 : width - immr;
    const U64 ones = bits >= 64 ? ~U64(0) : (U64(1) << bits) - 1;
    U64 keep = ~(ones << lsb);
    if (!w) keep &= 0xFFFFFFFFull;

    e.Mov(w, RAX, n);
    e.ShiftImm(SHL, w, RAX, static_cast<U8>(up));
    e.ShiftImm(SHR, w, RAX, static_cast<U8>(down));

    const Reg d = UseSp(i.rd);
    regs.dirty[regs.where[i.rd]] = true;
    regs.known &= ~(1u << i.rd);
    CombineImm(AND, w, d, d, keep);
    e.AluRR(OR, w, d, RAX);
}

void Translator::Multiply(const Decoder::Instruction& i)
{
    bool subtract = false;
    bool w = true;
    const Reg n = Use(i.rn, RAX);
    const Reg m = Use(i.rm, RDX);

    switch (i.op)
    {
        case Op::Madd: case Op::Msub:
            subtract = i.op == Op::Msub;
            w = i.is64Bit;
            if (n != RAX) e.Mov(w, RAX, n);
            break;
        case Op::Smaddl: case Op::Smsubl:
            subtract = i.op == Op::Smsubl;
            e.MovSxReg(true, RAX, n, 4);
            e.MovSxReg(true, RDX, m, 4);
            break;
        case Op::Umaddl: case Op::Umsubl:
            subtract = i.op == Op::Umsubl;
            e.Mov(false, RAX, n);
            e.Mov(false, RDX, m);
            break;
        default: // the high half
        {
            if (n != RAX) e.Mov(true, RAX, n);
            if (i.op == Op::Umulh) e.MulRax(true, m); else e.ImulRax(true, m);
            const Reg d = Def(i.rd, RAX);
            e.Mov(true, d, RDX);
            return;
        }
    }

    e.Imul(w, RAX, (i.op == Op::Madd || i.op == Op::Msub) ? m : RDX);

    if (subtract)
    {
        const Reg a = Use(i.ra, RDX);
        const Reg d = Def(i.rd, RCX);
        if (a != RDX) e.Mov(w, RDX, a);
        e.AluRR(SUB, w, RDX, RAX);
        e.Mov(w, d, RDX);
        return;
    }

    if (i.ra != ZR) e.AluRR(ADD, w, RAX, UseSp(i.ra));
    const Reg d = Def(i.rd, RCX);
    e.Mov(w, d, RAX);
}

void Translator::Divide(const Decoder::Instruction& i)
{
    const bool w = i.is64Bit;
    if (i.rm == ZR) { DefConstant(i.rd, 0); return; }

    const Reg m = UseSp(i.rm);
    const Reg n = Use(i.rn, RCX);
    const Reg d = Def(i.rd, RCX);
    Label done;
    Label negate;

    e.MovImm(RAX, 0);
    e.Test(w, m, m);
    e.Jcc(CC_E, done);
    e.Mov(w, RAX, n);
    if (i.op == Op::Udiv)
    {
        e.MovImm(RDX, 0);
        e.DivRax(w, m);
    }
    else
    {
        e.AluRI(CMP, w, m, -1); // INT_MIN / -1 traps
        e.Jcc(CC_E, negate);
        e.SignExtendRax(w);
        e.IdivRax(w, m);
        e.Jmp(done);
        e.Bind(negate);
        e.Neg(w, RAX);
    }
    e.Bind(done);
    e.Mov(w, d, RAX);
}

void Translator::Select(const Decoder::Instruction& i)
{
    const bool w = i.is64Bit;
    const Reg n = i.rn == ZR ? NO_REG : UseSp(i.rn);
    const Reg m = i.rm == ZR ? NO_REG : UseSp(i.rm);
    const Reg d = Def(i.rd, RAX);

    const auto alternative = [&](Reg out)
    {
        if (m == NO_REG) e.MovImm(out, 0); else e.Mov(w, out, m);
        if (i.op == Op::Csinc) e.Lea(w, out, { out, 1 });
        if (i.op == Op::Csinv) e.Not(w, out);
        if (i.op == Op::Csneg) { e.Not(w, out); e.Lea(w, out, { out, 1 }); }
    };

    if (i.condition >= 14)
    {
        if (n == NO_REG) e.MovImm(d, 0); else e.Mov(w, d, n);
        return;
    }

    if (n == NO_REG && m == NO_REG && i.op == Op::Csinc) // cset
    {
        const Cond c = Condition(i.condition);
        e.SetReg(static_cast<Cond>(c ^ 1), RAX);
        e.MovZxReg(d, RAX, 1);
        return;
    }

    alternative(RCX);
    if (n == NO_REG) e.MovImm(RAX, 0); else e.Mov(w, RAX, n);
    const Cond c = Condition(i.condition);
    e.Cmov(static_cast<Cond>(c ^ 1), w, RAX, RCX);
    e.Mov(w, d, RAX);
}

void Translator::ConditionalCompare(const Decoder::Instruction& i)
{
    const bool w = i.is64Bit;
    const bool isRegister = i.op == Op::CcmnReg || i.op == Op::CcmpReg;
    const bool subtract = i.op == Op::CcmpImm || i.op == Op::CcmpReg;
    const Reg n = Use(i.rn, RAX);
    const Reg m = isRegister ? Use(i.rm, RCX) : NO_REG;
    const U32 packed = ((i.nzcv >> 3) & 1) | (((i.nzcv >> 2) & 1) << 8) | (((i.nzcv >> 1) & 1) << 16) | ((i.nzcv & 1u) << 24);

    Label no;
    Label done;
    if (i.condition < 14)
    {
        const Cond c = Condition(i.condition);
        e.Jcc(static_cast<Cond>(c ^ 1), no);
    }

    if (subtract)
    {
        if (isRegister) e.AluRR(CMP, w, n, m); else e.AluRI(CMP, w, n, static_cast<I32>(i.immediate));
    }
    else
    {
        if (n != RAX) e.Mov(w, RAX, n);
        if (isRegister) e.AluRR(ADD, w, RAX, m); else e.AluRI(ADD, w, RAX, static_cast<I32>(i.immediate));
    }
    e.SetMem(CC_S, FlagN());
    e.SetMem(CC_E, FlagZ());
    e.SetMem(subtract ? CC_AE : CC_B, FlagC());
    e.SetMem(CC_O, FlagV());
    e.Jmp(done);
    e.Bind(no);
    e.StoreImm(FlagN(), static_cast<I32>(packed), 4);
    e.Bind(done);
}

void Translator::Carry(const Decoder::Instruction& i)
{
    const bool w = i.is64Bit;
    const bool subtract = i.op == Op::Sbc || i.op == Op::Sbcs;
    const Reg n = Use(i.rn, RAX);
    const Reg m = Use(i.rm, RDX);
    const Reg d = Def(i.rd, RCX);

    if (n != RAX) e.Mov(w, RAX, n);
    e.AluMI8(CMP, FlagC(), 1); // CF = !C
    if (!subtract) e.Cmc();
    e.AluRR(subtract ? SBB : ADC, w, RAX, m);
    if (i.op == Op::Adcs || i.op == Op::Sbcs) StoreFlags(subtract ? FlagKind::Sub : FlagKind::Add);
    e.Mov(w, d, RAX);
}

void Translator::ReverseBits(const Decoder::Instruction& i)
{
    const bool w = i.is64Bit;
    const Reg n = Use(i.rn, RAX);
    const Reg d = Def(i.rd, RAX);
    static constexpr U64 MASKS[3] = { 0x0F0F0F0F0F0F0F0Full, 0x3333333333333333ull, 0x5555555555555555ull };
    static constexpr U8 STEPS[3] = { 4, 2, 1 };

    if (n != RAX) e.Mov(w, RAX, n);
    e.Bswap(w, RAX);
    for (U32 step = 0; step < 3; ++step)
    {
        e.MovImm(RDX, w ? MASKS[step] : MASKS[step] & 0xFFFFFFFFull);
        e.Mov(w, RCX, RAX);
        e.ShiftImm(SHR, w, RCX, STEPS[step]);
        e.AluRR(AND, w, RCX, RDX);
        e.AluRR(AND, w, RAX, RDX);
        e.ShiftImm(SHL, w, RAX, STEPS[step]);
        e.AluRR(OR, w, RAX, RCX);
    }
    if (d != RAX) e.Mov(w, d, RAX);
}

void Translator::LoadStore(const Decoder::Instruction& i, bool store, bool isSigned, bool unprivileged)
{
    const U32 bytes = i.accessSize;
    const bool atEl0 = unprivileged && el != 0;

    if ((HasWriteback(i) && i.rn != SP && i.rd == i.rn) || (atEl0 && (mode & MODE_UAO) != 0))
    {
        CallOut(i, HelperExecute, false);
        return;
    }

    const Address a = PrepareAddress(i);
    const Reg value = store && i.rd != ZR ? UseSp(i.rd) : NO_REG;
    Cold& path = BeginCold(i, HelperMemory, atEl0);
    const Reg d = store ? NO_REG : Def(i.rd, RDX);

    EmitAddress(i, a, NeedsStrip(atEl0));
    Lookup(path, bytes, store, atEl0);

    if (store)
    {
        if (i.release)
        {
            if (value == NO_REG) e.MovImm(RCX, 0); else e.Mov(true, RCX, value);
            e.Xchg(bytes, { RAX, 0 }, RCX);
        }
        else if (value == NO_REG) e.StoreImm({ RAX, 0 }, 0, bytes);
        else e.Store({ RAX, 0 }, value, bytes);
    }
    else if (isSigned)
    {
        const bool wide = i.is64Bit || i.op == Op::Ldursw || i.op == Op::LdrswLiteral || i.op == Op::Ldtrsw;
        e.LoadSx(wide, d, { RAX, 0 }, bytes);
    }
    else e.LoadZx(d, { RAX, 0 }, bytes);

    Writeback(i, a);
    EndCold(path);
}

void Translator::LoadStorePair(const Decoder::Instruction& i, bool store)
{
    const U32 bytes = i.accessSize;

    if ((HasWriteback(i) && i.rn != SP && (i.rd == i.rn || i.rt2 == i.rn)) || (!store && i.rd == i.rt2))
    {
        CallOut(i, HelperExecute, false);
        return;
    }

    const Address a = PrepareAddress(i);
    const Reg first = store && i.rd != ZR ? UseSp(i.rd) : NO_REG;
    const Reg second = store && i.rt2 != ZR ? UseSp(i.rt2) : NO_REG;
    Cold& path = BeginCold(i, HelperMemory);
    const Reg d1 = store ? NO_REG : Def(i.rd, RDX);
    const Reg d2 = store ? NO_REG : Def(i.rt2, RDX);

    EmitAddress(i, a, NeedsStrip(false));
    Lookup(path, bytes * 2, store, false);

    const Mem low = { RAX, 0 };
    const Mem high = { RAX, static_cast<I32>(bytes) };
    if (store)
    {
        if (first == NO_REG) e.StoreImm(low, 0, bytes); else e.Store(low, first, bytes);
        if (second == NO_REG) e.StoreImm(high, 0, bytes); else e.Store(high, second, bytes);
    }
    else if (i.op == Op::Ldpsw)
    {
        e.LoadSx(true, d1, low, 4);
        e.LoadSx(true, d2, high, 4);
    }
    else
    {
        e.LoadZx(d1, low, bytes);
        e.LoadZx(d2, high, bytes);
    }

    Writeback(i, a);
    EndCold(path);
}

void Translator::VectorLoadStore(const Decoder::Instruction& i, bool store, bool pair)
{
    const U32 bytes = i.accessSize;
    const Address a = PrepareAddress(i);
    Cold& path = BeginCold(i, HelperMemory);

    EmitAddress(i, a, NeedsStrip(false));
    Lookup(path, pair ? bytes * 2 : bytes, store, false);

    const auto move = [&](U32 n, I32 offset, Reg x)
    {
        const Mem m = { RAX, offset };
        if (store)
        {
            if (bytes == 16) { e.LoadU(x, Vec(n)); e.StoreU(m, x); }
            else { e.LoadZx(RDX, Vec(n), bytes); e.Store(m, RDX, bytes); }
            return;
        }
        if (bytes >= 4) e.LoadXmm(x, m, bytes);
        else { e.LoadZx(RDX, m, bytes); e.MovdToXmm(false, x, RDX); }
    };

    move(i.rd, 0, 0);
    if (pair) move(i.rt2, static_cast<I32>(bytes), 1);
    if (!store)
    {
        e.StoreU(Vec(i.rd), 0);
        if (pair) e.StoreU(Vec(i.rt2), 1);
    }

    Writeback(i, a);
    EndCold(path);
}

// LD1/ST1 of one to four whole registers is a plain copy.
void Translator::VectorMultiple(const Decoder::Instruction& i, bool store)
{
    const U32 registers = i.elementCount;
    const U32 bytes = i.is64Bit ? 16 : 8;
    const bool post = i.indexMode == Decoder::IndexMode::PostIndex;
    const Reg base = UseSp(i.rn);
    const Reg step = post && i.rm != 31 ? UseSp(i.rm) : NO_REG;
    Cold& path = BeginCold(i, HelperMemory);

    e.Mov(true, RAX, base);
    if (NeedsStrip(false)) Strip();
    Lookup(path, registers * bytes, store, false);

    for (U32 r = 0; r < registers; ++r)
    {
        const Mem m = { RAX, static_cast<I32>(r * bytes) };
        const Mem v = Vec((i.rd + r) % 32);
        if (store)
        {
            if (bytes == 16) { e.LoadU(0, v); e.StoreU(m, 0); }
            else { e.Load64(RDX, v); e.Store64(m, RDX); }
        }
        else { e.LoadXmm(0, m, bytes); e.StoreU(v, 0); }
    }

    if (post)
    {
        if (step != NO_REG) e.Lea(true, base, { base, 0, step, 0 });
        else e.Lea(true, base, { base, static_cast<I32>(i.immediate) });
        regs.dirty[regs.where[i.rn]] = true;
        regs.known &= ~(1u << i.rn);
    }
    EndCold(path);
}

void Translator::ExclusiveLoad(const Decoder::Instruction& i)
{
    const U32 bytes = i.accessSize;
    const Reg base = UseSp(i.rn);
    Cold& path = BeginCold(i, HelperMemory);
    const Reg d = Def(i.rd, RDX);

    e.Mov(true, RAX, base);
    Strip(); // the helper compares the untagged address
    if (bytes > 1)
    {
        e.TestImm8(RAX, static_cast<U8>(bytes - 1));
        e.Jcc(CC_NE, path.from);
    }
    e.Store64(CpuMem(offsetof(Cpu, exclusive.address)), RAX);
    Lookup(path, bytes, false, false);
    e.LoadZx(d, { RAX, 0 }, bytes);
    e.Store64(CpuMem(offsetof(Cpu, exclusive.lo)), d);
    e.StoreImm(CpuMem(offsetof(Cpu, exclusive.size)), static_cast<I32>(bytes), 8);
    EndCold(path);
}

void Translator::ExclusiveStore(const Decoder::Instruction& i)
{
    const U32 bytes = i.accessSize;
    const Reg base = UseSp(i.rn);
    const Reg value = i.rd == ZR ? NO_REG : UseSp(i.rd);
    Cold& path = BeginCold(i, HelperMemory);
    const Reg status = Def(i.rm, RDX);
    Label fail;
    Label done;

    e.Mov(true, RAX, base);
    Strip(); // the helper compares the untagged address
    if (bytes > 1)
    {
        e.TestImm8(RAX, static_cast<U8>(bytes - 1));
        e.Jcc(CC_NE, path.from);
    }
    e.AluRM(CMP, true, RAX, CpuMem(offsetof(Cpu, exclusive.address)));
    e.Jcc(CC_NE, fail);
    e.AluMI(CMP, true, CpuMem(offsetof(Cpu, exclusive.size)), static_cast<I32>(bytes));
    e.Jcc(CC_NE, fail);
    Lookup(path, bytes, true, false);
    e.Mov(true, RCX, RAX);
    e.Load64(RAX, CpuMem(offsetof(Cpu, exclusive.lo)));
    if (value == NO_REG) e.MovImm(RDX, 0); else e.Mov(true, RDX, value);
    e.LockCmpxchg(bytes, { RCX, 0 }, RDX);
    e.SetReg(CC_NE, RDX);
    e.MovZxReg(status, RDX, 1);
    e.Jmp(done);
    e.Bind(fail);
    e.MovImm(status, 1);
    e.Bind(done);
    e.StoreImm(CpuMem(offsetof(Cpu, exclusive.size)), 0, 8);
    EndCold(path);
}

void Translator::AtomicModify(const Decoder::Instruction& i)
{
    const U32 bytes = i.accessSize;
    const Reg base = UseSp(i.rn);
    const Reg operand = i.rm == ZR ? NO_REG : UseSp(i.rm);
    Cold& path = BeginCold(i, HelperMemory);
    const Reg d = Def(i.rd, RDX);

    e.Mov(true, RAX, base);
    if (NeedsStrip(false)) Strip();
    if (bytes > 1)
    {
        e.TestImm8(RAX, static_cast<U8>(bytes - 1));
        e.Jcc(CC_NE, path.from);
    }
    Lookup(path, bytes, true, false);

    if (i.op == Op::Swp || i.op == Op::LdAdd)
    {
        if (operand == NO_REG) e.MovImm(RDX, 0); else e.Mov(true, RDX, operand);
        if (i.op == Op::Swp) e.Xchg(bytes, { RAX, 0 }, RDX); else e.LockXadd(bytes, { RAX, 0 }, RDX);
        e.MovZxReg(d, RDX, bytes);
    }
    else
    {
        // RAX old value, RCX host address, RDX new value. The cell is read once and the compare-exchange reloads RAX.
        Label again;
        e.Mov(true, RCX, RAX);
        e.LoadZx(RAX, { RCX, 0 }, bytes);
        e.Bind(again);
        if (operand == NO_REG) e.MovImm(RDX, 0); else e.Mov(true, RDX, operand);
        if (i.op == Op::LdClr) { e.Not(true, RDX); e.AluRR(AND, true, RDX, RAX); }
        else e.AluRR(i.op == Op::LdSet ? OR : XOR, true, RDX, RAX);
        e.LockCmpxchg(bytes, { RCX, 0 }, RDX);
        e.Jcc(CC_NE, again);
        e.MovZxReg(d, RAX, bytes);
    }
    EndCold(path);
}

void Translator::CompareAndSwap(const Decoder::Instruction& i)
{
    const U32 bytes = i.accessSize;
    const Reg base = UseSp(i.rn);
    const Reg replacement = i.rd == ZR ? NO_REG : UseSp(i.rd);
    const Reg compare = i.rm == ZR ? NO_REG : UseSp(i.rm);
    Cold& path = BeginCold(i, HelperMemory);

    e.Mov(true, RAX, base);
    if (NeedsStrip(false)) Strip();
    if (bytes > 1)
    {
        e.TestImm8(RAX, static_cast<U8>(bytes - 1));
        e.Jcc(CC_NE, path.from);
    }
    Lookup(path, bytes, true, false);
    e.Mov(true, RCX, RAX);
    if (compare == NO_REG) e.MovImm(RAX, 0); else e.Mov(true, RAX, compare);
    if (replacement == NO_REG) e.MovImm(RDX, 0); else e.Mov(true, RDX, replacement);
    e.LockCmpxchg(bytes, { RCX, 0 }, RDX);
    if (compare != NO_REG) e.MovZxReg(DefSp(i.rm), RAX, bytes);
    EndCold(path);
}

void Translator::ZeroCacheLine(const Decoder::Instruction& i)
{
    const Reg base = UseSp(i.rd);
    Cold& path = BeginCold(i, HelperMemory);
    e.Mov(true, RAX, base);
    if (NeedsStrip(false)) Strip();
    e.AluRI(AND, true, RAX, -64);
    Lookup(path, 64, true, false);
    e.Sse(0, M0F, 0x57, 0, 0);
    for (I32 offset = 0; offset < 64; offset += 16) e.StoreU({ RAX, offset }, 0);
    EndCold(path);
}

bool Translator::Vector(const Decoder::Instruction& i)
{
    const U32 size = i.elementSize;
    const bool wideArrangement = static_cast<U32>(i.elementSize) * i.elementCount == 16;
    const U32 log2 = size == 0 ? 0 : static_cast<U32>(std::countr_zero(size));

    // Finish with xmm0 as the result; `full` false clears the upper half.
    const auto finish = [&](bool full)
    {
        if (!full) e.Sse(0xF3, M0F, 0x7E, 0, 0);
        e.StoreU(Vec(i.rd), 0);
    };
    const auto lowMask = [&](Reg x, U8 shift) // every 16-bit lane & (0xFFFF >> shift)
    {
        e.Sse(0x66, M0F, 0x75, x, x);
        e.SseI(0x66, M0F, 0x71, 2, x, shift);
    };
    const auto ones = [&](Reg x) { e.Sse(0x66, M0F, 0x76, x, x); };

    switch (i.op)
    {
        case Op::AndVec: case Op::BicVec: case Op::OrrVec: case Op::OrnVec: case Op::EorVec:
        case Op::BslVec: case Op::BitVec: case Op::BifVec:
        {
            if (i.op == Op::OrrVec && i.rn == i.rm) { e.LoadU(0, Vec(i.rn)); finish(i.is64Bit); return true; }
            if (i.op == Op::EorVec && i.rn == i.rm) { e.Sse(0, M0F, 0x57, 0, 0); finish(true); return true; }
            e.LoadU(0, Vec(i.rn));
            e.LoadU(1, Vec(i.rm));
            if (i.op == Op::AndVec) e.Sse(0x66, M0F, 0xDB, 0, 1);
            if (i.op == Op::OrrVec) e.Sse(0x66, M0F, 0xEB, 0, 1);
            if (i.op == Op::EorVec) e.Sse(0x66, M0F, 0xEF, 0, 1);
            if (i.op == Op::BicVec) { e.Sse(0x66, M0F, 0xDF, 1, 0); e.Sse(0, M0F, 0x28, 0, 1); }
            if (i.op == Op::OrnVec) { ones(2); e.Sse(0x66, M0F, 0xEF, 1, 2); e.Sse(0x66, M0F, 0xEB, 0, 1); }
            if (i.op == Op::BslVec) // m ^ ((n ^ m) & d)
            {
                e.LoadU(2, Vec(i.rd));
                e.Sse(0x66, M0F, 0xEF, 0, 1);
                e.Sse(0x66, M0F, 0xDB, 0, 2);
                e.Sse(0x66, M0F, 0xEF, 0, 1);
            }
            if (i.op == Op::BitVec) // d ^ ((d ^ n) & m)
            {
                e.LoadU(2, Vec(i.rd));
                e.Sse(0x66, M0F, 0xEF, 0, 2);
                e.Sse(0x66, M0F, 0xDB, 0, 1);
                e.Sse(0x66, M0F, 0xEF, 0, 2);
            }
            if (i.op == Op::BifVec) // d ^ ((d ^ n) & ~m)
            {
                e.LoadU(2, Vec(i.rd));
                e.Sse(0x66, M0F, 0xEF, 0, 2);
                e.Sse(0x66, M0F, 0xDF, 1, 0);
                e.Sse(0, M0F, 0x28, 0, 1);
                e.Sse(0x66, M0F, 0xEF, 0, 2);
            }
            finish(i.is64Bit);
            return true;
        }
        case Op::AddVec: case Op::SubVec: case Op::CmeqVec: case Op::CmgtVec: case Op::CmgeVec: case Op::CmhiVec: case Op::CmhsVec:
        case Op::CmtstVec: case Op::SmaxVec: case Op::SminVec: case Op::UmaxVec: case Op::UminVec: case Op::MulVec:
        {
            static constexpr U8 ADD_OP[4] = { 0xFC, 0xFD, 0xFE, 0xD4 };
            static constexpr U8 SUB_OP[4] = { 0xF8, 0xF9, 0xFA, 0xFB };
            const auto equal = [&](Reg d, Reg s) { size == 8 ? e.Sse(0x66, M38, 0x29, d, s) : e.Sse(0x66, M0F, static_cast<U8>(0x74 + log2), d, s); };
            const auto greater = [&](Reg d, Reg s) { size == 8 ? e.Sse(0x66, M38, 0x37, d, s) : e.Sse(0x66, M0F, static_cast<U8>(0x64 + log2), d, s); };
            const auto extreme = [&](bool isSigned, bool maximum, Reg d, Reg s)
            {
                // PMINSB 38/38 SD 39 UW 3A UD 3B, PMAXSB 3C SD 3D UW 3E UD 3F; UB and SW are the MMX-era ones.
                if (size == 1 && !isSigned) { e.Sse(0x66, M0F, maximum ? 0xDE : 0xDA, d, s); return; }
                if (size == 2 && isSigned) { e.Sse(0x66, M0F, maximum ? 0xEE : 0xEA, d, s); return; }
                U8 op = static_cast<U8>(size == 1 ? 0x38 : size == 2 ? 0x3A : isSigned ? 0x39 : 0x3B);
                if (maximum) op = static_cast<U8>(op + 4);
                e.Sse(0x66, M38, op, d, s);
            };
            const bool unsignedCompare = i.op == Op::CmhiVec || i.op == Op::CmhsVec;
            const bool minMax = i.op == Op::SmaxVec || i.op == Op::SminVec || i.op == Op::UmaxVec || i.op == Op::UminVec;
            if (size == 8 && (unsignedCompare || minMax || i.op == Op::MulVec)) return false;
            if (i.op == Op::MulVec && size == 1) return false;

            e.LoadU(0, Vec(i.rn));
            e.LoadU(1, Vec(i.rm));
            switch (i.op)
            {
                case Op::AddVec: e.Sse(0x66, M0F, ADD_OP[log2], 0, 1); break;
                case Op::SubVec: e.Sse(0x66, M0F, SUB_OP[log2], 0, 1); break;
                case Op::MulVec: size == 2 ? e.Sse(0x66, M0F, 0xD5, 0, 1) : e.Sse(0x66, M38, 0x40, 0, 1); break;
                case Op::CmeqVec: equal(0, 1); break;
                case Op::CmgtVec: greater(0, 1); break;
                case Op::CmgeVec: greater(1, 0); ones(0); e.Sse(0x66, M0F, 0xEF, 0, 1); break; // !(m > n)
                case Op::CmhsVec: e.Sse(0, M0F, 0x28, 2, 0); extreme(false, true, 0, 1); equal(0, 2); break; // max(n, m) == n
                case Op::CmhiVec: extreme(false, true, 0, 1); equal(0, 1); ones(1); e.Sse(0x66, M0F, 0xEF, 0, 1); break; // max(n, m) != m
                case Op::CmtstVec: e.Sse(0x66, M0F, 0xDB, 0, 1); e.Sse(0x66, M0F, 0xEF, 1, 1); equal(0, 1); ones(1); e.Sse(0x66, M0F, 0xEF, 0, 1); break;
                case Op::SmaxVec: extreme(true, true, 0, 1); break;
                case Op::SminVec: extreme(true, false, 0, 1); break;
                case Op::UmaxVec: extreme(false, true, 0, 1); break;
                default: extreme(false, false, 0, 1); break;
            }
            finish(wideArrangement);
            return true;
        }
        case Op::UmaxpVec: case Op::AddpVec: case Op::UminpVec:
        {
            if (size != 1 || !wideArrangement) return false;
            lowMask(4, 8);
            const auto pairwise = [&](Reg x, Reg t) // each word of x: op(low byte, high byte), as a word
            {
                e.Sse(0, M0F, 0x28, t, x);
                e.SseI(0x66, M0F, 0x71, 2, t, 8);
                if (i.op == Op::AddpVec) e.Sse(0x66, M0F, 0xFC, x, t);
                if (i.op != Op::UminpVec) { if (i.op == Op::UmaxpVec) e.Sse(0x66, M0F, 0xDE, x, t); }
                else e.Sse(0x66, M0F, 0xDA, x, t);
                e.Sse(0x66, M0F, 0xDB, x, 4);
            };
            e.LoadU(0, Vec(i.rn));
            e.LoadU(1, Vec(i.rm));
            pairwise(0, 2);
            pairwise(1, 3);
            e.Sse(0x66, M0F, 0x67, 0, 1);
            finish(true);
            return true;
        }
        case Op::ShrnVec:
        {
            if (size != 1 || i.is64Bit) return false;
            lowMask(1, 8);
            e.LoadU(0, Vec(i.rn));
            e.SseI(0x66, M0F, 0x71, 2, 0, static_cast<U8>(i.immediate));
            e.Sse(0x66, M0F, 0xDB, 0, 1);
            e.Sse(0x66, M0F, 0x67, 0, 0);
            finish(false);
            return true;
        }
        case Op::XtnVec:
        {
            if (size == 1) { lowMask(1, 8); e.LoadU(0, Vec(i.rn)); e.Sse(0x66, M0F, 0xDB, 0, 1); e.Sse(0x66, M0F, 0x67, 0, 0); }
            else if (size == 2) { e.LoadU(0, Vec(i.rn)); e.SseI(0x66, M0F, 0x72, 6, 0, 16); e.SseI(0x66, M0F, 0x72, 4, 0, 16); e.Sse(0x66, M0F, 0x6B, 0, 0); }
            else { e.LoadU(0, Vec(i.rn)); e.SseI(0x66, M0F, 0x70, 0, 0, 0x08); }
            if (!i.is64Bit) { finish(false); return true; }
            e.SseM(0x66, M0F, 0xD6, 0, Vec(i.rd, 8)); // movq to the upper half, the lower stays
            return true;
        }
        case Op::UshllVec: case Op::SshllVec:
        {
            const U8 op = static_cast<U8>((i.op == Op::UshllVec ? 0x30 : 0x20) + (size == 1 ? 0 : size == 2 ? 3 : 5));
            e.LoadXmm(1, Vec(i.rn, i.is64Bit ? 8 : 0), 8);
            e.Sse(0x66, M38, op, 0, 1);
            if (i.immediate != 0) e.SseI(0x66, M0F, static_cast<U8>(0x71 + log2), 6, 0, static_cast<U8>(i.immediate));
            finish(true);
            return true;
        }
        case Op::ShlVec: case Op::UshrVec: case Op::SshrVec: case Op::UsraVec: case Op::ShlScalar: case Op::UshrScalar:
        {
            if (size == 1) return false;
            const bool scalar = i.op == Op::ShlScalar || i.op == Op::UshrScalar;
            if (i.op == Op::SshrVec && size == 8) return false;
            const U8 digit = (i.op == Op::ShlVec || i.op == Op::ShlScalar) ? 6 : i.op == Op::SshrVec ? 4 : 2;
            e.LoadU(0, Vec(i.rn));
            e.SseI(0x66, M0F, static_cast<U8>(0x70 + log2), digit, 0, static_cast<U8>(i.immediate));
            if (i.op == Op::UsraVec)
            {
                static constexpr U8 ADD_OP[4] = { 0xFC, 0xFD, 0xFE, 0xD4 };
                e.LoadU(1, Vec(i.rd));
                e.Sse(0x66, M0F, ADD_OP[log2], 0, 1);
            }
            finish(!scalar && wideArrangement);
            return true;
        }
        case Op::NotVec:
            e.LoadU(0, Vec(i.rn));
            ones(1);
            e.Sse(0x66, M0F, 0xEF, 0, 1);
            finish(wideArrangement);
            return true;
        case Op::NegVec:
        {
            static constexpr U8 SUB_OP[4] = { 0xF8, 0xF9, 0xFA, 0xFB };
            e.Sse(0x66, M0F, 0xEF, 0, 0);
            e.LoadU(1, Vec(i.rn));
            e.Sse(0x66, M0F, SUB_OP[log2], 0, 1);
            finish(wideArrangement);
            return true;
        }
        case Op::CmeqZeroVec: case Op::CmgtZeroVec: case Op::CmltZeroVec:
        {
            e.Sse(0x66, M0F, 0xEF, 0, 0);
            e.LoadU(1, Vec(i.rn));
            if (i.op == Op::CmgtZeroVec) { e.Sse(0, M0F, 0x28, 2, 0); e.Sse(0, M0F, 0x28, 0, 1); e.Sse(0, M0F, 0x28, 1, 2); }
            if (i.op == Op::CmeqZeroVec) size == 8 ? e.Sse(0x66, M38, 0x29, 0, 1) : e.Sse(0x66, M0F, static_cast<U8>(0x74 + log2), 0, 1);
            else size == 8 ? e.Sse(0x66, M38, 0x37, 0, 1) : e.Sse(0x66, M0F, static_cast<U8>(0x64 + log2), 0, 1);
            finish(wideArrangement);
            return true;
        }
        case Op::MoviVec: case Op::MvniVec: case Op::FmovVecImm:
        {
            const U64 value = i.op == Op::MvniVec ? ~static_cast<U64>(i.immediate) : static_cast<U64>(i.immediate);
            if (value == 0) { e.Sse(0, M0F, 0x57, 0, 0); e.StoreU(Vec(i.rd), 0); return true; }
            e.MovImm(RAX, value);
            e.Store64(Vec(i.rd), RAX);
            if (i.is64Bit) e.Store64(Vec(i.rd, 8), RAX); else e.StoreImm(Vec(i.rd, 8), 0, 8);
            return true;
        }
        case Op::DupGeneral: case Op::DupElement:
        {
            if (i.op == Op::DupGeneral) { const Reg n = Use(i.rn, RAX); e.MovZxReg(RAX, n, size); }
            else e.LoadZx(RAX, Vec(i.rn, i.index * size), size);
            if (size < 8)
            {
                e.MovImm(RCX, size == 1 ? 0x0101010101010101ull : size == 2 ? 0x0001000100010001ull : 0x0000000100000001ull);
                e.Imul(true, RAX, RCX);
            }
            if (i.elementCount * size < 8) return false;
            e.Store64(Vec(i.rd), RAX);
            if (wideArrangement) e.Store64(Vec(i.rd, 8), RAX); else e.StoreImm(Vec(i.rd, 8), 0, 8);
            return true;
        }
        case Op::InsGeneral:
            e.Store(Vec(i.rd, i.index * size), Use(i.rn, RAX), size);
            return true;
        case Op::InsElement:
            e.LoadZx(RAX, Vec(i.rn, i.index2 * size), size);
            e.Store(Vec(i.rd, i.index * size), RAX, size);
            return true;
        case Op::Umov:
            e.LoadZx(Def(i.rd, RAX), Vec(i.rn, i.index * size), size);
            return true;
        case Op::Smov:
            e.LoadSx(i.is64Bit, Def(i.rd, RAX), Vec(i.rn, i.index * size), size);
            return size != 4 || i.is64Bit;
        case Op::Zip1Vec: case Op::Zip2Vec:
        {
            if (!wideArrangement) return false;
            static constexpr U8 LOW[4] = { 0x60, 0x61, 0x62, 0x6C };
            static constexpr U8 HIGH[4] = { 0x68, 0x69, 0x6A, 0x6D };
            e.LoadU(0, Vec(i.rn));
            e.LoadU(1, Vec(i.rm));
            e.Sse(0x66, M0F, (i.op == Op::Zip1Vec ? LOW : HIGH)[log2], 0, 1);
            finish(true);
            return true;
        }
        case Op::ExtVec:
        {
            if (!i.is64Bit) return false;
            e.LoadU(0, Vec(i.rm));
            e.LoadU(1, Vec(i.rn));
            e.SseI(0x66, M3A, 0x0F, 0, 1, i.index);
            finish(true);
            return true;
        }
        case Op::Rev64Vec: case Op::Rev32Vec: case Op::Rev16Vec:
        {
            const U32 container = i.op == Op::Rev64Vec ? 8 : i.op == Op::Rev32Vec ? 4 : 2;
            U8 shuffle[16];
            for (U32 b = 0; b < 16; ++b)
            {
                const U32 lane = (b % container) / size;
                shuffle[b] = static_cast<U8>((b / container) * container + (container / size - 1 - lane) * size + b % size);
            }
            U64 lo = 0;
            U64 hi = 0;
            std::memcpy(&lo, shuffle, 8);
            std::memcpy(&hi, shuffle + 8, 8);
            e.MovImm(RAX, lo);
            e.MovdToXmm(true, 1, RAX);
            e.MovImm(RAX, hi);
            e.RR(0x66, true, M3A, 0x22, 1, RAX); // pinsrq
            e.B(1);
            e.LoadU(0, Vec(i.rn));
            e.Sse(0x66, M38, 0x00, 0, 1);
            finish(wideArrangement);
            return true;
        }
        case Op::TblVec:
        {
            if (i.elementCount != 1) return false;
            e.MovImm(RAX, 0x7070707070707070ull); // indexes of 16 and up get their top bit set
            e.MovdToXmm(true, 1, RAX);
            e.Sse(0x66, M0F, 0x6C, 1, 1);
            e.LoadU(2, Vec(i.rm));
            e.Sse(0x66, M0F, 0xDC, 1, 2);
            e.LoadU(0, Vec(i.rn));
            e.Sse(0x66, M38, 0x00, 0, 1);
            finish(i.is64Bit);
            return true;
        }
        default: return false;
    }
}

bool Translator::Floating(const Decoder::Instruction& i)
{
    const U32 size = i.elementSize;
    const U8 prefix = size == 8 ? 0xF2 : 0xF3;
    const U8 comparePrefix = size == 8 ? 0x66 : 0;
    if (size != 4 && size != 8) return false;

    switch (i.op)
    {
        case Op::FmovToGeneral:
            if (i.index != 0) e.Load64(Def(i.rd, RAX), Vec(i.rn, 8));
            else e.LoadZx(Def(i.rd, RAX), Vec(i.rn), i.is64Bit ? size : 4);
            return true;
        case Op::FmovFromGeneral:
        {
            const Reg n = Use(i.rn, RAX);
            if (i.index != 0) { e.Store64(Vec(i.rd, 8), n); return true; }
            e.MovdToXmm(size == 8, 0, n);
            e.StoreU(Vec(i.rd), 0);
            return true;
        }
        case Op::FmovScalarReg:
            e.LoadXmm(0, Vec(i.rn), size);
            e.StoreU(Vec(i.rd), 0);
            return true;
        case Op::FmovScalarImm:
            e.MovImm(RAX, size == 8 ? static_cast<U64>(i.immediate) : static_cast<U64>(i.immediate) & 0xFFFFFFFFull);
            e.Store64(Vec(i.rd), RAX);
            e.StoreImm(Vec(i.rd, 8), 0, 8);
            return true;
        case Op::FabsScalar: case Op::FnegScalar:
            e.LoadZx(RAX, Vec(i.rn), size);
            e.MovImm(RDX, size == 8 ? 0x8000000000000000ull : 0x80000000ull);
            if (i.op == Op::FabsScalar) { e.Not(true, RDX); e.AluRR(AND, true, RAX, RDX); }
            else e.AluRR(XOR, true, RAX, RDX);
            e.Store64(Vec(i.rd), RAX);
            e.StoreImm(Vec(i.rd, 8), 0, 8);
            return true;
        case Op::FcselScalar:
        {
            if (i.condition >= 14) return false;
            e.LoadZx(RAX, Vec(i.rn), size);
            e.LoadZx(RCX, Vec(i.rm), size);
            const Cond c = Condition(i.condition);
            e.Cmov(static_cast<Cond>(c ^ 1), true, RAX, RCX);
            e.Store64(Vec(i.rd), RAX);
            e.StoreImm(Vec(i.rd, 8), 0, 8);
            return true;
        }
        case Op::FaddScalar: case Op::FsubScalar: case Op::FmulScalar: case Op::FdivScalar: case Op::FsqrtScalar: case Op::FnmulScalar:
        {
            // NaN results differ in sign and choice of payload, so the interpreter makes those.
            Cold& path = BeginCold(i, HelperExecute);
            const U8 op = i.op == Op::FaddScalar ? 0x58 : i.op == Op::FsubScalar ? 0x5C : i.op == Op::FdivScalar ? 0x5E : i.op == Op::FsqrtScalar ? 0x51 : 0x59;
            e.LoadXmm(0, Vec(i.rn), size);
            if (op == 0x51) e.Sse(prefix, M0F, op, 0, 0);
            else { e.LoadXmm(1, Vec(i.rm), size); e.Sse(prefix, M0F, op, 0, 1); }
            e.Sse(comparePrefix, M0F, 0x2E, 0, 0);
            e.Jcc(CC_P, path.from);
            if (i.op == Op::FnmulScalar)
            {
                e.MovImm(RAX, size == 8 ? 0x8000000000000000ull : 0x80000000ull);
                e.MovdToXmm(true, 1, RAX);
                e.Sse(0x66, M0F, 0xEF, 0, 1);
            }
            e.StoreU(Vec(i.rd), 0);
            EndCold(path);
            return true;
        }
        case Op::FcvtScalar:
        {
            if (i.index != 4 && i.index != 8) return false;
            Cold& path = BeginCold(i, HelperExecute);
            e.LoadXmm(0, Vec(i.rn), size);
            e.Sse(comparePrefix, M0F, 0x2E, 0, 0);
            e.Jcc(CC_P, path.from);
            if (size != i.index)
            {
                e.Sse(0, M0F, 0x57, 1, 1); // the conversion keeps the upper bits of its destination
                e.Sse(prefix, M0F, 0x5A, 1, 0);
            }
            e.StoreU(Vec(i.rd), size != i.index ? 1 : 0);
            EndCold(path);
            return true;
        }
        case Op::FcmpScalar: case Op::FcmpeScalar:
        {
            Cold& path = BeginCold(i, HelperExecute);
            e.LoadXmm(0, Vec(i.rn), size);
            if (i.index != 0) e.Sse(0, M0F, 0x57, 1, 1); else e.LoadXmm(1, Vec(i.rm), size);
            e.Sse(comparePrefix, M0F, 0x2E, 0, 1);
            e.Jcc(CC_P, path.from);
            e.SetMem(CC_B, FlagN());
            e.SetMem(CC_E, FlagZ());
            e.SetMem(CC_AE, FlagC());
            e.StoreImm(FlagV(), 0, 1);
            EndCold(path);
            return true;
        }
        case Op::ScvtfScalar:
        {
            if (i.immediate != 0) return false;
            const Reg n = Use(i.rn, RAX);
            e.Sse(0, M0F, 0x57, 0, 0);
            e.RR(prefix, i.is64Bit, M0F, 0x2A, 0, n);
            if (size == 4 && i.is64Bit) return false; // the interpreter rounds through a double; keep one answer
            e.StoreU(Vec(i.rd), 0);
            return true;
        }
        case Op::FcvtzsScalar:
        {
            if (i.immediate != 0) return false;
            // Out of range and NaN give the "indefinite" value: the smallest integer.
            Cold& path = BeginCold(i, HelperExecute);
            const Reg d = Def(i.rd, RDX);
            e.LoadXmm(0, Vec(i.rn), size);
            e.RR(prefix, i.is64Bit, M0F, 0x2C, RAX, 0);
            e.MovImm(RCX, i.is64Bit ? 0x8000000000000000ull : 0x80000000ull);
            e.AluRR(CMP, i.is64Bit, RAX, RCX);
            e.Jcc(CC_E, path.from);
            e.Mov(i.is64Bit, d, RAX);
            EndCold(path);
            return true;
        }
        default: return false;
    }
}

void Translator::ExitDirect(U64 target)
{
    SpillAll();

    if ((target & ~Types::PAGE_MASK) == (pc & ~Types::PAGE_MASK))
    {
        e.B(0xE9);
        e.D(0);
        stubs.push_back({ e.p, target });
        return;
    }

    e.MovImm(RAX, target);
    ExitIndirect();
}

void Translator::ExitIndirect()
{
    e.Mov(false, RCX, RAX);
    e.ShiftImm(SHL, false, RCX, 3); // (pc >> 2) * sizeof(JumpLine)
    e.AluRI(AND, false, RCX, static_cast<I32>((JUMP_LINES - 1) * sizeof(JumpLine)));
    e.Store64(PcMem(), RAX);
    const I32 lines = static_cast<I32>(offsetof(Cpu, jumps));
    e.AluRM(CMP, true, RAX, { R14, lines + static_cast<I32>(offsetof(JumpLine, pc)), RCX, 0 });
    e.JccTo(CC_NE, cpu.exitStub);
    e.Load64(RDX, CpuMem(offsetof(Cpu, jumpKey)));
    e.AluRM(CMP, true, RDX, { R14, lines + static_cast<I32>(offsetof(JumpLine, key)), RCX, 0 });
    e.JccTo(CC_NE, cpu.exitStub);
    e.JmpMem({ R14, lines + static_cast<I32>(offsetof(JumpLine, code)), RCX, 0 });
}

void Translator::ExitConditional(Cond c, U64 target)
{
    SpillAll(); // keeps the flags
    Label taken;
    e.Jcc(c, taken);
    ExitDirect(at + 4);
    e.Bind(taken);
    ExitDirect(target);
    ended = true;
}

void Translator::InterruptCheck(const Decoder::Instruction& i)
{
    Cold& path = BeginCold(i, HelperInterrupts);
    e.MovImm(RAX, reinterpret_cast<U64>(Exception::PendingIrqFlag(cpu.index)));
    e.AluMI8(CMP, { RAX, 0 }, 0);
    e.Jcc(CC_NE, path.from);
    EndCold(path);
}

bool Translator::System(const Decoder::Instruction& i)
{
    const U32 op1 = (i.raw >> 16) & 7;
    const U32 crn = (i.raw >> 12) & 15;
    const U32 crm = (i.raw >> 8) & 15;
    const U32 op2 = (i.raw >> 5) & 7;
    const Mem daif = CoreMem(offsetof(CpuState::Core, daif));

    switch (i.op)
    {
        case Op::Pacia: case Op::Pacib: case Op::Pacda: case Op::Pacdb: case Op::Autia: case Op::Autib: case Op::Autda: case Op::Autdb:
        {
            const Pac::Key key = i.op == Op::Pacia || i.op == Op::Autia   ? Pac::Key::Ia
                                 : i.op == Op::Pacib || i.op == Op::Autib ? Pac::Key::Ib
                                 : i.op == Op::Pacda || i.op == Op::Autda ? Pac::Key::Da
                                                                          : Pac::Key::Db;
            return (cpu.context.sctlr & Pac::EnableBit(key)) == 0;
        }
        case Op::Nop: case Op::Yield: case Op::BtiHint: case Op::Sev: case Op::Sevl: case Op::Prfm: return true;
        case Op::Dmb:
            // x86 only reorders a store with a later load, which needs a full barrier.
            if ((crm & 3) == 3) { e.B(0xF0); e.AluMI(OR, false, { RSP, 0 }, 0); }
            return true;
        case Op::Dsb:
        {
            Cold& path = BeginCold(i, HelperBarrier);
            e.AluMI(CMP, false, CpuMem(offsetof(Cpu, pendingShootdown)), 0);
            e.Jcc(CC_NE, path.from);
            if ((crm & 3) != 1) { e.B(0xF0); e.AluMI(OR, false, { RSP, 0 }, 0); }
            EndCold(path);
            return true;
        }
        case Op::Isb: case Op::Sb:
            ExitDirect(at + 4); // what follows must be fetched again
            ended = true;
            return true;
        case Op::MsrImm:
        {
            if (op1 == 3 && op2 == 6 && el != 0) { e.AluMI8(OR, daif, static_cast<U8>(crm)); return true; }
            if (op1 == 3 && op2 == 7 && el != 0)
            {
                e.AluMI8(AND, daif, static_cast<U8>(~crm & 15));
                if (crm & 3) InterruptCheck(i);
                return true;
            }
            CallOut(i, HelperExecute, (op1 == 0 && op2 >= 3)); // SPSel, PAN and UAO change what a block means
            return true;
        }
        case Op::Mrs:
        {
            if (el != 0 && op1 == 3 && crn == 4 && crm == 2 && op2 == 1) // DAIF
            {
                const Reg d = Def(i.rd, RAX);
                e.LoadZx(d, daif, 1);
                e.ShiftImm(SHL, false, d, 6);
                return true;
            }
            if (el == 1 && (mode & MODE_SPSEL) && i.sysRegEncoding == SysReg::PackEncoding(3, 0, 4, 1, 0)) // SP_EL0, where Linux keeps `current`
            {
                e.Load64(Def(i.rd, RAX), CoreMem(offsetof(CpuState::Core, sp)));
                return true;
            }
            if (const U64* storage = SysReg::StorageAddress(*cpu.core, i.sysRegEncoding))
            {
                e.MovImm(RAX, reinterpret_cast<U64>(storage));
                e.Load64(Def(i.rd, RCX), { RAX, 0 });
                return true;
            }
            CallOut(i, HelperExecute, false);
            return true;
        }
        case Op::Msr:
        {
            if (el != 0 && op1 == 3 && crn == 4 && crm == 2 && op2 == 1)
            {
                const Reg n = Use(i.rd, RAX);
                e.Mov(false, RCX, n);
                e.ShiftImm(SHR, false, RCX, 6);
                e.AluRI(AND, false, RCX, 15);
                e.Store8(daif, RCX);
                InterruptCheck(i);
                return true;
            }
            if (el == 1 && (mode & MODE_SPSEL) && i.sysRegEncoding == SysReg::PackEncoding(3, 0, 4, 1, 0))
            {
                e.Store64(CoreMem(offsetof(CpuState::Core, sp)), Use(i.rd, RAX));
                return true;
            }
            const bool context = crn == 1 || crn == 2 || crn == 10;
            const bool state = crn == 4 && ((i.raw >> 19) & 3) == 3 && !(op1 == 0 && crm <= 1);
            if (!context && !state)
            {
                if (U64* storage = SysReg::StorageAddress(*cpu.core, i.sysRegEncoding))
                {
                    const Reg n = Use(i.rd, RCX);
                    e.MovImm(RAX, reinterpret_cast<U64>(storage));
                    e.Store64({ RAX, 0 }, n);
                    return true;
                }
            }
            CallOut(i, HelperSystem, context || state);
            return true;
        }
        case Op::Sys:
        {
            if (crn == 7 && op1 == 3 && crm == 4 && op2 == 1 && i.rd != ZR) { ZeroCacheLine(i); return true; }
            const bool instructionCache = crn == 7 && ((op1 == 0 && (crm == 1 || crm == 5)) || (op1 == 3 && crm == 5));
            const bool translation = crn == 7 && (crm == 8 || crm == 9);
            const bool zero = crn == 7 && op1 == 3 && crm == 4;
            if (crn == 7 && !instructionCache && !translation && !zero) return true; // data cache maintenance
            CallOut(i, HelperSystem, instructionCache && op1 == 0);
            return true;
        }
        case Op::Svc: case Op::Hvc: case Op::Smc: case Op::Brk: case Op::Hlt: case Op::Eret: case Op::Eretaa: case Op::Eretab:
        case Op::Wfi: case Op::Wfe:
            CallOut(i, HelperSystem, true);
            return true;
        case Op::Clrex:
            e.StoreImm(CpuMem(offsetof(Cpu, exclusive.size)), 0, 8);
            return true;
        case Op::Udf: case Op::Unknown:
        case Op::Braa: case Op::Brab: case Op::Blraa: case Op::Blrab: case Op::Retaa: case Op::Retab:
            CallOut(i, HelperExecute, true);
            return true;
        default: return false;
    }
}

void Translator::One(const Decoder::Instruction& i)
{
    const bool w = i.is64Bit;

    switch (i.op)
    {
        case Op::Adr: DefConstant(i.rd, at + static_cast<U64>(i.immediate)); return;
        case Op::Adrp: DefConstant(i.rd, (at & ~Types::PAGE_MASK) + static_cast<U64>(i.immediate)); return;
        case Op::AddImm: AddSubImm(i, false, false); return;
        case Op::AddsImm: AddSubImm(i, false, true); return;
        case Op::SubImm: AddSubImm(i, true, false); return;
        case Op::SubsImm: AddSubImm(i, true, true); return;
        case Op::AndImm: case Op::OrrImm: case Op::EorImm: case Op::AndsImm: LogicalImm(i); return;
        case Op::Movz: DefConstant(i.rd, static_cast<U64>(i.immediate) << i.shiftAmount); return;
        case Op::Movn:
        {
            const U64 value = ~(static_cast<U64>(i.immediate) << i.shiftAmount);
            DefConstant(i.rd, w ? value : value & 0xFFFFFFFFull);
            return;
        }
        case Op::Movk:
        {
            if (i.rd == ZR) return;
            const U64 field = U64(0xFFFF) << i.shiftAmount;
            const U64 bits = static_cast<U64>(i.immediate) << i.shiftAmount;
            if (Known(i.rd))
            {
                const U64 value = (regs.constant[i.rd] & ~field) | bits;
                DefConstant(i.rd, w ? value : value & 0xFFFFFFFFull);
                return;
            }
            const Reg d = UseSp(i.rd);
            regs.dirty[regs.where[i.rd]] = true;
            CombineImm(AND, w, d, d, w ? ~field : ~field & 0xFFFFFFFFull);
            if (bits != 0) CombineImm(OR, w, d, d, bits);
            return;
        }
        case Op::Sbfm: case Op::Bfm: case Op::Ubfm: Bitfield(i); return;
        case Op::Extr:
        {
            const Reg n = Use(i.rn, RCX);
            const Reg m = Use(i.rm, RAX);
            const Reg d = Def(i.rd, RAX);
            if (m != RAX) e.Mov(w, RAX, m);
            if (i.shiftAmount != 0) e.Shrd(w, RAX, n, i.shiftAmount);
            if (d != RAX) e.Mov(w, d, RAX);
            return;
        }
        case Op::AddShifted: case Op::AddExtended: AddSub(i, false, false); return;
        case Op::AddsShifted: case Op::AddsExtended: AddSub(i, false, true); return;
        case Op::SubShifted: case Op::SubExtended: AddSub(i, true, false); return;
        case Op::SubsShifted: case Op::SubsExtended: AddSub(i, true, true); return;
        case Op::AndShifted: case Op::BicShifted: case Op::OrrShifted: case Op::OrnShifted: case Op::EorShifted: case Op::EonShifted:
        case Op::AndsShifted: case Op::BicsShifted: Logical(i); return;
        case Op::Adc: case Op::Adcs: case Op::Sbc: case Op::Sbcs: Carry(i); return;
        case Op::CcmnImm: case Op::CcmpImm: case Op::CcmnReg: case Op::CcmpReg: ConditionalCompare(i); return;
        case Op::Csel: case Op::Csinc: case Op::Csinv: case Op::Csneg: Select(i); return;
        case Op::Madd: case Op::Msub: case Op::Smaddl: case Op::Smsubl: case Op::Umaddl: case Op::Umsubl: case Op::Smulh: case Op::Umulh:
            Multiply(i);
            return;
        case Op::Udiv: case Op::Sdiv: Divide(i); return;
        case Op::Lslv: case Op::Lsrv: case Op::Asrv: case Op::Rorv:
        {
            const Reg n = Use(i.rn, RAX);
            const Reg m = Use(i.rm, RCX);
            const Reg d = Def(i.rd, RAX);
            if (n != RAX) e.Mov(w, RAX, n);
            if (m != RCX) e.Mov(false, RCX, m);
            e.ShiftCl(i.op == Op::Lslv ? SHL : i.op == Op::Lsrv ? SHR : i.op == Op::Asrv ? SAR : ROR, w, RAX);
            if (d != RAX) e.Mov(w, d, RAX);
            return;
        }
        case Op::Rbit: ReverseBits(i); return;
        case Op::Rev:
        {
            const Reg n = Use(i.rn, RAX);
            const Reg d = Def(i.rd, RAX);
            if (d != n) e.Mov(w, d, n);
            e.Bswap(w, d);
            return;
        }
        case Op::Rev32:
        {
            const Reg n = Use(i.rn, RAX);
            const Reg d = Def(i.rd, RAX);
            if (d != n) e.Mov(true, d, n);
            e.Bswap(true, d);
            e.ShiftImm(ROR, true, d, 32);
            return;
        }
        case Op::Clz:
        {
            const Reg n = Use(i.rn, RAX);
            const Reg d = Def(i.rd, RAX);
            e.Bsr(w, RAX, n);
            e.MovImm(RDX, w ? 127 : 63);
            e.Cmov(CC_E, true, RAX, RDX);
            e.AluRI(XOR, false, RAX, w ? 63 : 31);
            e.Mov(false, d, RAX);
            return;
        }

        case Op::B: ExitDirect(at + static_cast<U64>(i.immediate)); ended = true; return;
        case Op::Bl:
            DefConstant(LR, at + 4);
            ExitDirect(at + static_cast<U64>(i.immediate));
            ended = true;
            return;
        case Op::BCond:
        {
            if (i.condition >= 14) { ExitDirect(at + static_cast<U64>(i.immediate)); ended = true; return; }
            const Cond c = Condition(i.condition);
            ExitConditional(c, at + static_cast<U64>(i.immediate));
            return;
        }
        case Op::Cbz: case Op::Cbnz:
        {
            const Reg n = Use(i.rd, RAX);
            e.Test(w, n, n);
            ExitConditional(i.op == Op::Cbz ? CC_E : CC_NE, at + static_cast<U64>(i.immediate));
            return;
        }
        case Op::Tbz: case Op::Tbnz:
        {
            const Reg n = Use(i.rd, RAX);
            e.BtImm(true, n, i.shiftAmount);
            ExitConditional(i.op == Op::Tbz ? CC_AE : CC_B, at + static_cast<U64>(i.immediate));
            return;
        }
        case Op::Br: case Op::Blr: case Op::Ret:
        {
            const Reg n = Use(i.rn, RCX);
            if (i.op == Op::Blr) // the target may be x30 itself
            {
                e.Mov(true, RCX, n);
                DefConstant(LR, at + 4);
                SpillAll();
                e.Mov(true, RAX, RCX);
            }
            else
            {
                e.Mov(true, RCX, n);
                SpillAll();
                e.Mov(true, RAX, RCX);
            }
            ExitIndirect();
            ended = true;
            return;
        }

        case Op::StrImm: case Op::StrReg: case Op::Stur: case Op::Sturb: case Op::Stlr: LoadStore(i, true, false, false); return;
        case Op::LdrImm: case Op::LdrReg: case Op::Ldur: case Op::Ldurb: case Op::LdrLiteral: case Op::Ldar: case Op::Ldapr:
            LoadStore(i, false, false, false);
            return;
        case Op::LdrsImm: case Op::LdrsReg: case Op::Ldursw: case Op::LdrswLiteral: LoadStore(i, false, true, false); return;
        case Op::Sttr: case Op::Sttrb: case Op::Sttrh: LoadStore(i, true, false, true); return;
        case Op::Ldtr: case Op::Ldtrb: case Op::Ldtrh: LoadStore(i, false, false, true); return;
        case Op::Ldtrsb: case Op::Ldtrsh: case Op::Ldtrsw: LoadStore(i, false, true, true); return;
        case Op::Stp: LoadStorePair(i, true); return;
        case Op::Ldp: case Op::Ldpsw: LoadStorePair(i, false); return;
        case Op::Ldxr: case Op::Ldaxr: ExclusiveLoad(i); return;
        case Op::Stxr: case Op::Stlxr:
            if (i.rm != ZR && (i.rm == i.rd || (i.rm == i.rn && i.rn != SP))) break;
            ExclusiveStore(i);
            return;
        case Op::Swp: case Op::LdAdd: case Op::LdClr: case Op::LdEor: case Op::LdSet: AtomicModify(i); return;
        case Op::Cas: CompareAndSwap(i); return;

        case Op::FpStr: VectorLoadStore(i, true, false); return;
        case Op::FpLdr: case Op::FpLdrLiteral: VectorLoadStore(i, false, false); return;
        case Op::FpStp: VectorLoadStore(i, true, true); return;
        case Op::FpLdp:
            if (i.rd == i.rt2) break;
            VectorLoadStore(i, false, true);
            return;
        case Op::Ld1Multiple: case Op::St1Multiple:
            if (i.index2 != 1 && i.elementCount != 1) break;
            VectorMultiple(i, i.op == Op::St1Multiple);
            return;
        default: break;
    }

    if (System(i)) return;

    if (i.op >= Op::SimdFpStart && i.op < Op::SveStart)
    {
        // The vector paths may give up half way: roll back what they emitted.
        U8* const mark = e.p;
        const RegState state = regs;
        const size_t paths = cold.size();
        if (i.op >= Op::FaddScalar && i.op <= Op::FcvtpuScalar ? Floating(i) : Vector(i)) return;
        e.p = mark;
        regs = state;
        cold.resize(paths);
    }

    CallOut(i, HelperExecute, i.op >= Op::SveStart);
}

static bool EndsBlock(Op op)
{
    switch (op)
    {
        case Op::B: case Op::Bl: case Op::BCond: case Op::Cbz: case Op::Cbnz: case Op::Tbz: case Op::Tbnz: case Op::Br: case Op::Blr: case Op::Ret:
        case Op::Braa: case Op::Brab: case Op::Blraa: case Op::Blrab: case Op::Retaa: case Op::Retab: case Op::Eret: case Op::Eretaa: case Op::Eretab:
        case Op::Svc: case Op::Hvc: case Op::Smc: case Op::Brk: case Op::Hlt: case Op::Wfi: case Op::Wfe: case Op::Isb: case Op::Sb: case Op::Udf:
        case Op::Unknown: return true;
        default: return op >= Op::SveStart;
    }
}

U8* Translator::Translate(const U32* words, U32& count)
{
    U32 limit = count;
    total = 0;
    while (total < limit)
    {
        Decoder::Decode(words[total], insns[total]);
        total += 1;
        if (EndsBlock(insns[total - 1].op)) break;
    }

    // Instructions that end a block only for some operands end it for all of the scan too, so `total` is exact.
    for (U32 k = 0; k < total; ++k)
    {
        const Decoder::Instruction& i = insns[k];
        const U32 op1 = (i.raw >> 16) & 7;
        const U32 crn = (i.raw >> 12) & 15;
        const U32 crm = (i.raw >> 8) & 15;
        const U32 op2 = (i.raw >> 5) & 7;
        const bool daif = (mode & MODE_EL_MASK) != 0 && op1 == 3 && crn == 4 && crm == 2 && op2 == 1;
        bool last = false;
        if (i.op == Op::Msr && !daif) last = crn == 1 || crn == 2 || crn == 10 || (crn == 4 && ((i.raw >> 19) & 3) == 3 && !(op1 == 0 && crm <= 1));
        if (i.op == Op::MsrImm) last = op1 == 0 && op2 >= 3;
        if (i.op == Op::Sys) last = crn == 7 && op1 == 0 && (crm == 1 || crm == 5);
        if (last) { total = k + 1; break; }
    }
    count = total;

    e.p = reinterpret_cast<U8*>((reinterpret_cast<U64>(cpu.cursor) + 15) & ~U64(15));
    U8* const entry = e.p;

    ForgetAll();
    cold.reserve(total);

    // A request arrived: leave before the first instruction.
    const Mem request = CoreMem(offsetof(CpuState::Core, exitRequest));
    Label leave;
    e.AluMI(CMP, false, request, 0);
    e.Jcc(CC_NE, leave);
    e.AluMI(ADD, true, CoreMem(offsetof(CpuState::Core, instructionsRetired)), static_cast<I32>(total));
    e.B(0x0F); e.B(0x1F); e.B(0x40); e.B(0x00); // room for the jump that replaces a dead entry

    for (position = 0; position < total && !ended; ++position)
    {
        at = pc + position * 4ull;
        pinned = 0;
        fused = nextFused;
        nextFused = FlagKind::None;
        One(insns[position]);
    }

    if (!ended) ExitDirect(pc + total * 4ull);

    e.Bind(leave);
    e.MovImm(RAX, pc);
    e.Store64(PcMem(), RAX);
    e.JmpTo(cpu.exitStub);

    EmitColdPaths();

    cpu.stats.codeBytes += static_cast<U64>(e.p - entry);
    cpu.cursor = e.p;
    return entry;
}

// --------------------------------------------------------------------------------------------------------- dispatcher

static void EmitStubs(Cpu& cpu)
{
    Emitter e;
    e.p = cpu.region.base;

    cpu.enter = reinterpret_cast<void (*)(Cpu*, const U8*)>(e.p);
    for (const Reg r : { RBX, RBP, R12, R13, R14, R15 }) { if (r >= 8) e.B(0x41); e.B(static_cast<U8>(0x50 | (r & 7))); }
    e.AluRI(SUB, true, RSP, 24); // 6 pushes + return address + 24 keeps calls aligned
    e.Mov(true, R14, RDI);
    e.Load64(R15, CpuMem(offsetof(Cpu, core)));
    e.AluRI(SUB, true, R15, -128);
    e.Load64(R13, CpuMem(offsetof(Cpu, table)));
    e.RR(0, false, M0, 0xFF, 4, RSI);

    cpu.exitStub = e.p;
    e.AluRI(ADD, true, RSP, 24);
    for (const Reg r : { R15, R14, R13, R12, RBP, RBX }) { if (r >= 8) e.B(0x41); e.B(static_cast<U8>(0x58 | (r & 7))); }
    e.B(0xC3);

    cpu.codeStart = e.p + 64;
    cpu.cursor = cpu.codeStart;
}

static bool AtBreakpoint(const Cpu& cpu, U64 pc)
{
    return std::find(cpu.breakpoints, cpu.breakpoints + cpu.breakpointCount, pc) != cpu.breakpoints + cpu.breakpointCount;
}

// The block for pc, translated if need be. Null: the fetch faulted and the exception is taken.
static Block* FindBlock(Cpu& cpu, U8 mode)
{
    CpuState::Core& core = *cpu.core;
    const U64 pc = core.pc;

    if ((pc & 3) != 0)
    {
        Exception::Raise(core, Exception::Kind::Synchronous, Exception::SyndromeClass::PcAlignment, 0, pc);
        return nullptr;
    }

    Mmu::TranslationResult where = {};
    Mmu::FaultInfo fault = {};
    const Types::Status status = Mmu::Translate(core, pc, Types::AccessType::Execute, where, fault);

    if (!Types::IsOk(status) || where.host == nullptr)
    {
        Exception::RaiseInstructionAbort(core, pc, Types::IsOk(status) ? 0x10 : fault.faultStatusCode);
        return nullptr;
    }

    const U64 phys = where.physicalAddress;
    Block** bucket = &cpu.buckets[BlockBucket(pc, phys, mode)];

    for (Block* block = *bucket; block; block = block->nextInBucket)
    {
        if (block->pc == pc && block->phys == phys && block->mode == mode && !block->dead) return block;
    }

    if (cpu.cursor + BLOCK_RESERVE > cpu.codeEnd || cpu.metaCursor + META_RESERVE > cpu.meta + META_BYTES) FlushCode(cpu);

    // Say so before reading: an IC IVAU that does not see the mark happened before, and its new code is what we read.
    gCodePages[CodePageSlot(phys)].store(1, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_seq_cst);

    U32 count = static_cast<U32>(std::min<U64>(MAX_BLOCK, (Types::PAGE_SIZE - (pc & Types::PAGE_MASK)) / 4));
    for (U32 i = 0; i < cpu.breakpointCount; ++i) // a block ends in front of a breakpoint
    {
        const U64 distance = cpu.breakpoints[i] - pc;
        if (distance != 0 && distance < count * 4ull) count = static_cast<U32>(distance / 4);
    }
    U32* words = static_cast<U32*>(AllocateMeta(cpu, count * 4));
    std::memcpy(words, where.host, count * 4);

    Block* block = static_cast<Block*>(AllocateMeta(cpu, sizeof(Block)));
    Translator translator(cpu, pc, phys, mode);

    block->entry = translator.Translate(words, count);
    block->pc = pc;
    block->phys = phys;
    block->words = words;
    block->count = static_cast<U16>(count);
    block->mode = mode;
    block->dead = false;

    bucket = &cpu.buckets[BlockBucket(pc, phys, mode)];
    block->nextInBucket = *bucket;
    *bucket = block;
    Block** page = &cpu.pages[PageBucket(phys)];
    block->nextInPage = *page;
    *page = block;

    cpu.stats.blocks += 1;
    return block;
}

X86Jit::Exit X86Jit::Run(Cpu& cpu, U64 instructionBudget)
{
    CpuState::Core& core = *cpu.core;
    const U64 limit = core.instructionsRetired + instructionBudget < core.instructionsRetired ? ~U64(0) : core.instructionsRetired + instructionBudget;

    EndIdle(cpu);

    while (true)
    {
        const U32 requests = ExitWord(cpu).exchange(0, std::memory_order_seq_cst);

        if ((requests & EXIT_MAINTENANCE) != 0) ServiceMail(cpu);

        if ((requests & EXIT_STOP) != 0 || core.instructionsRetired >= limit)
        {
            BeginIdle(cpu);
            return Exit::Stop;
        }

        const U64 wanted = core.pc;

        if (Exception::HasPendingInterrupt(core)) Exception::DeliverPending(core);
        if (cpu.contextDirty) SyncContext(cpu);

        const U8 mode = ModeOf(core);
        U8* const site = cpu.linkSite;
        const bool linkable = site != nullptr && mode == cpu.lastMode && core.pc == wanted;
        const U64 flushes = cpu.stats.fullFlushes;
        cpu.linkSite = nullptr;

        if (cpu.breakpointCount != 0 && AtBreakpoint(cpu, core.pc))
        {
            BeginIdle(cpu);
            return Exit::Breakpoint;
        }

        const Block* block = FindBlock(cpu, mode);
        if (!block) continue;

        // The source jumps within one virtual page; it stays right for as long as that page maps where it does now.
        if (linkable && cpu.stats.fullFlushes == flushes && cpu.linkPhys == (block->phys & ~Types::PAGE_MASK)) Emitter::Patch(site, block->entry);

        cpu.table = mode == 0 ? cpu.user->table.lines : cpu.kernel[core.pan ? 1 : 0].lines;
        cpu.lastMode = mode;

        const bool high = (block->pc >> 63) != 0;
        if (high == (mode != 0))
        {
            cpu.jumpKey = (mode == 0 ? cpu.user->key : cpu.kernelKey) | mode;
            JumpLine& line = cpu.jumps[(block->pc >> 2) & (JUMP_LINES - 1)];
            line = { block->pc, cpu.jumpKey, block->entry, 0 };
            const U32 bit = PageFilterBit(block->pc >> Types::PAGE_SHIFT);
            cpu.pageFilter[bit / 64] |= U64(1) << (bit % 64);
        }
        else cpu.jumpKey = ~U64(0);

        cpu.stats.dispatches += 1;
        cpu.enter(&cpu, block->entry);

        if (cpu.exitReason != 0)
        {
            const Exit reason = static_cast<Exit>(cpu.exitReason - 1);
            cpu.exitReason = 0;
            BeginIdle(cpu);
            return reason;
        }
    }
}

void X86Jit::BeginIdle(Cpu& cpu)
{
    cpu.running.store(0, std::memory_order_seq_cst);
}

void X86Jit::EndIdle(Cpu& cpu)
{
    cpu.running.store(1, std::memory_order_seq_cst);

    if (cpu.mailDone.load(std::memory_order_relaxed) < cpu.mailPosted.load(std::memory_order_seq_cst)) ServiceMail(cpu);
}

bool X86Jit::Poll(Cpu& cpu, bool& flushed)
{
    const U32 requests = ExitWord(cpu).exchange(0, std::memory_order_seq_cst);

    flushed = (requests & EXIT_MAINTENANCE) != 0;
    if (flushed) ServiceMail(cpu);

    return (requests & EXIT_STOP) != 0 || *Exception::PendingIrqFlag(cpu.index) != 0;
}

void X86Jit::Synchronise(Cpu& cpu)
{
    if (cpu.contextDirty) SyncContext(cpu);
}

void X86Jit::RequestStop(U32 index)
{
    if (index < gCpuCount) ExitWord(*gCpus[index]).fetch_or(EXIT_STOP, std::memory_order_seq_cst);
}

void X86Jit::PrepareThread(Cpu& cpu)
{
    Mmu::PrepareThread();
    cpu.contextDirty = true;
    cpu.contextKnown = false;
}

void X86Jit::ContextChanged(Cpu& cpu)
{
    cpu.contextDirty = true;
    cpu.contextKnown = false;
    cpu.exclusive.size = 0;
}

void X86Jit::DropEverything(Cpu& cpu)
{
    FlushTranslations(cpu);
    FlushCode(cpu);
    ContextChanged(cpu);
}

void X86Jit::SetBreakpoints(Cpu& cpu, const U64* addresses, U32 count)
{
    count = std::min(count, MAX_BREAKPOINTS);

    // Only a new address makes translations wrong: they may cover it, or jump to a block that starts there.
    const bool added = std::any_of(addresses, addresses + count, [&](U64 address) { return !AtBreakpoint(cpu, address); });

    std::copy_n(addresses, count, cpu.breakpoints);
    cpu.breakpointCount = count;
    if (added) FlushCode(cpu);
}

bool X86Jit::Initialise(CpuState::Core* cores, U32 count, U64 codeBytesPerCpu)
{
    Shutdown();

    if (count == 0 || count > Types::NUM_CORES || codeBytesPerCpu < 4 * BLOCK_RESERVE) return false;

    void* pages = mmap(nullptr, CODE_PAGES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (pages == MAP_FAILED) return false;
    gCodePages = static_cast<std::atomic<U8>*>(pages);

    Mmu::SetExactInvalidation(true);

    for (U32 i = 0; i < count; ++i)
    {
        gCpus[i] = std::make_unique<Cpu>();
        Cpu& cpu = *gCpus[i];
        cpu.core = &cores[i];
        cpu.index = i;
        gCpuCount = i + 1;

        void* meta = mmap(nullptr, META_BYTES, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        cpu.meta = meta == MAP_FAILED ? nullptr : static_cast<U8*>(meta);
        if (!cpu.meta || !JitMemory::Create(cpu.region, codeBytesPerCpu))
        {
            Shutdown();
            return false;
        }

        cpu.codeEnd = cpu.region.base + cpu.region.bytes;
        cpu.exclusive.size = 0;
        for (Table& table : cpu.kernel) { table.used = true; table.Flush(); }
        for (UserSpace& space : cpu.users) { space.table.used = true; space.table.Flush(); }
        cpu.contextDirty = true;
        EmitStubs(cpu);
        FlushCode(cpu);
        cpu.stats = {};
    }

    return true;
}

void X86Jit::Shutdown()
{
    for (U32 i = 0; i < gCpuCount; ++i)
    {
        Cpu& cpu = *gCpus[i];
        if (cpu.meta) munmap(cpu.meta, META_BYTES);
        JitMemory::Destroy(cpu.region);
        gCpus[i].reset();
    }
    gCpuCount = 0;
    if (gCodePages) munmap(gCodePages, CODE_PAGES);
    gCodePages = nullptr;
    Mmu::SetExactInvalidation(false);
}

Cpu* X86Jit::CpuAt(U32 index)
{
    return index < gCpuCount ? gCpus[index].get() : nullptr;
}

X86Jit::Stats X86Jit::StatsOf(U32 index)
{
    return index < gCpuCount ? gCpus[index]->stats : Stats{};
}

void X86Jit::SetProfile(bool enabled)
{
    gProfile = enabled;
}

void X86Jit::ProfileReport(std::string& out)
{
    std::vector<std::pair<U64, U32>> counts;
    for (U32 op = 0; op < std::size(gProfileCounts); ++op)
    {
        if (const U64 n = gProfileCounts[op].exchange(0, std::memory_order_relaxed)) counts.emplace_back(n, op);
    }
    std::sort(counts.rbegin(), counts.rend());

    for (size_t i = 0; i < counts.size() && i < 25; ++i)
    {
        char line[96];
        std::snprintf(line, sizeof(line), "%s=%llu ", Decoder::OpName(static_cast<Op>(counts[i].second)), static_cast<unsigned long long>(counts[i].first));
        out += line;
    }
}
