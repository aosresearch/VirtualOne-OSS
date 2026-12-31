#pragma once

#include "CpuState.hpp"
#include "Types.hpp"

#include <string>

// AArch64 to x86-64 basic-block translator for the Linux x86_64 backend.
//
// Every virtual CPU owns its translations, its software TLB and its jump cache, and only its own thread touches them.
// Whatever one CPU must tell the others (TLBI, IC IVAU) goes through a small mailbox that the target empties between
// two blocks. The initiator waits for that in its DSB, as the architecture asks for.
//
// The interpreter stays the reference: every instruction without a direct translation runs through Interpreter::Execute.
namespace X86Jit
{
    enum class Exit : Types::U8
    {
        Stop,   // somebody asked with RequestStop, or the instruction budget ran out
        Hvc,    // pc is the instruction after the HVC
        Smc,    // pc is the SMC itself
        Wfi,    // pc is past the WFI
        Halt,   // HLT, or something no backend can run; pc is the instruction
        Aarch32, // ERET to AArch32 EL0; pc is the ERET
        Breakpoint // pc is an address given to SetBreakpoints(), not executed yet
    };

    struct Cpu;

    struct Stats
    {
        Types::U64 blocks;       // translated
        Types::U64 codeBytes;
        Types::U64 fullFlushes;  // of the code region
        Types::U64 guestFlushes; // those that an IC IALLU or IC IALLUIS asked for
        Types::U64 overflows;    // mailboxes that filled up
        Types::U64 dispatches;
        Types::U64 helperCalls;
        Types::U64 tlbFills;
        Types::U64 shootdowns;
        Types::U64 killedBlocks;
    };

    // `cores` must stay in place. All CPUs of one guest are created together and see each other's maintenance.
    bool Initialise(CpuState::Core* cores, Types::U32 count, Types::U64 codeBytesPerCpu);
    void Shutdown();

    Cpu* CpuAt(Types::U32 index);

    // On the vCPU's own thread. PrepareThread() first, once.
    void PrepareThread(Cpu& cpu);
    Exit Run(Cpu& cpu, Types::U64 instructionBudget);
    // The guest state was changed from outside: system registers, or memory (a restored snapshot).
    void ContextChanged(Cpu& cpu);
    void DropEverything(Cpu& cpu);
    // Run() returns Exit::Breakpoint whenever the CPU is about to execute one of these addresses. The dispatcher looks for them, and no
    // translation covers or enters one, so a CPU without breakpoints pays nothing. On the vCPU's own thread; replaces the earlier list.
    static constexpr Types::U32 MAX_BREAKPOINTS = 16;
    void SetBreakpoints(Cpu& cpu, const Types::U64* addresses, Types::U32 count);
    // Around anything that may take long and touches no guest memory through a cached translation.
    void BeginIdle(Cpu& cpu);
    void EndIdle(Cpu& cpu);

    // For a loop on the vCPU's thread that runs guest code by itself: does what other CPUs asked for. True when that loop has to end, because of
    // RequestStop() or an interrupt. `flushed` tells whether translations became stale.
    bool Poll(Cpu& cpu, bool& flushed);
    // Brings Mmu's context of this CPU up to date with its system registers.
    void Synchronise(Cpu& cpu);

    // From any thread. The CPU leaves Run() at the end of the current block.
    void RequestStop(Types::U32 index);

    Stats StatsOf(Types::U32 index);

    // Counts how often each instruction kind went through the interpreter. For tuning; off by default.
    void SetProfile(bool enabled);
    void ProfileReport(std::string& out);
}
