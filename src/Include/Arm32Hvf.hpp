#pragma once

#include "Arm32.hpp"
#include "CpuState.hpp"

#include <cstdint>

// hv_vcpu_t, without pulling Hypervisor.framework into this header.
using VcpuHandle = uint64_t;

namespace Arm32Hvf
{
    // One static BRP slot (ret_to_user eret) is sufficient: the saved pstate is
    // read from the kernel stack's pt_regs at the breakpoint, and the same slot
    // is borrowed transiently for the exception-entry SPSR read. The remaining
    // hardware breakpoints stay unused.
    static constexpr Types::U32 RESERVED_BREAKPOINTS = 1u;
    static constexpr Types::U32 RETURN_SLOT = 0u;
    static constexpr Types::U32 ENTRY_SLOT = 0u;

    struct ThreadState
    {
        Types::U64 returnAddresses[4];
        Types::U64 stateAddresses[4];
        Types::U64 savedState;
        Types::U64 entryState;
        Types::U64 entryAddress;
        Types::U64 guestDebugControl;
        Types::U64 guestBreakpoints[16][2];
        Types::U32 returnCount;
        bool savedStateValid;
        Arm32::State arm;
    };

    void CaptureThread(ThreadState& destination);
    void RestoreThread(const ThreadState& source);
    bool Enable(VcpuHandle cpu);
    bool ConfigureReturns(VcpuHandle cpu, Types::U64 kernelOffset);
    bool WillInterpret(VcpuHandle cpu);
    bool HandleReturn(VcpuHandle cpu, CpuState::Core& core);
    bool IsReturnAddress(Types::U64 address);
    bool DebugRegister(VcpuHandle cpu, Types::U32 encoding, bool read, Types::U64& value);

    const char* LastError();
    void Report(Types::U32 coreIndex);
}
