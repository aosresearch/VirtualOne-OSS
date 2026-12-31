#pragma once

#include "Types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

// Opaque vCPU handle: hv_vcpu_t on macOS (uint64_t), or backend-defined id on other platforms.
using VcpuHandle = uint64_t;

namespace DebugBridge
{
    // Portable general-register ids mapped by the active execution backend.
    enum Reg : uint32_t
    {
        X0 = 0, X1, X2, X3, X4, X5, X6, X7, X8, X9, X10, X11, X12, X13, X14, X15,
        X16, X17, X18, X19, X20, X21, X22, X23, X24, X25, X26, X27, X28, X29, X30,
        PC = 31,
        CPSR = 32,
        FPCR = 33,
        FPSR = 34
    };

    // ARM64 MRS/MSR encoding matching Hypervisor.framework's HV_SYS_REG_* values.
    constexpr uint32_t SysRegEncoding(uint32_t op0, uint32_t op1, uint32_t crn, uint32_t crm, uint32_t op2)
    {
        return ((op0 & 3u) << 14) | ((op1 & 7u) << 11) | ((crn & 15u) << 7) | ((crm & 15u) << 3) | (op2 & 7u);
    }

    // Debug registers: slot n is at base + n * 8.
    static constexpr uint32_t SYS_REG_DBGBVR0_EL1 = SysRegEncoding(2, 0, 0, 0, 4);
    static constexpr uint32_t SYS_REG_DBGBCR0_EL1 = SysRegEncoding(2, 0, 0, 0, 5);
    static constexpr uint32_t SYS_REG_DBGWVR0_EL1 = SysRegEncoding(2, 0, 0, 0, 6);
    static constexpr uint32_t SYS_REG_DBGWCR0_EL1 = SysRegEncoding(2, 0, 0, 0, 7);
    static constexpr uint32_t SYS_REG_MDSCR_EL1 = SysRegEncoding(2, 0, 0, 2, 2);
    static constexpr uint32_t SYS_REG_MPIDR_EL1 = SysRegEncoding(3, 0, 0, 0, 5);
    static constexpr uint32_t SYS_REG_ID_AA64DFR0_EL1 = SysRegEncoding(3, 0, 0, 5, 0);
    static constexpr uint32_t SYS_REG_SCTLR_EL1 = SysRegEncoding(3, 0, 1, 0, 0);
    static constexpr uint32_t SYS_REG_CPACR_EL1 = SysRegEncoding(3, 0, 1, 0, 2);
    static constexpr uint32_t SYS_REG_TTBR0_EL1 = SysRegEncoding(3, 0, 2, 0, 0);
    static constexpr uint32_t SYS_REG_TTBR1_EL1 = SysRegEncoding(3, 0, 2, 0, 1);
    static constexpr uint32_t SYS_REG_TCR_EL1 = SysRegEncoding(3, 0, 2, 0, 2);
    static constexpr uint32_t SYS_REG_SPSR_EL1 = SysRegEncoding(3, 0, 4, 0, 0);
    static constexpr uint32_t SYS_REG_ELR_EL1 = SysRegEncoding(3, 0, 4, 0, 1);
    static constexpr uint32_t SYS_REG_SP_EL0 = SysRegEncoding(3, 0, 4, 1, 0);
    static constexpr uint32_t SYS_REG_ESR_EL1 = SysRegEncoding(3, 0, 5, 2, 0);
    static constexpr uint32_t SYS_REG_FAR_EL1 = SysRegEncoding(3, 0, 6, 0, 0);
    static constexpr uint32_t SYS_REG_MAIR_EL1 = SysRegEncoding(3, 0, 10, 2, 0);
    static constexpr uint32_t SYS_REG_VBAR_EL1 = SysRegEncoding(3, 0, 12, 0, 0);
    static constexpr uint32_t SYS_REG_CONTEXTIDR_EL1 = SysRegEncoding(3, 0, 13, 0, 1);
    static constexpr uint32_t SYS_REG_TPIDR_EL1 = SysRegEncoding(3, 0, 13, 0, 4);
    static constexpr uint32_t SYS_REG_TPIDR_EL0 = SysRegEncoding(3, 3, 13, 0, 2);
    static constexpr uint32_t SYS_REG_TPIDRRO_EL0 = SysRegEncoding(3, 3, 13, 0, 3);
    static constexpr uint32_t SYS_REG_SP_EL1 = SysRegEncoding(3, 4, 4, 1, 0);

    static constexpr uint32_t MAX_CORES = Types::NUM_CORES;
    static constexpr uint32_t MAX_HW_BPS = 16;

    // Register snapshot captured on the owning vCPU thread while parked.
    struct CoreState
    {
        uint64_t x[31];
        uint64_t sp;
        uint64_t pc;
        uint64_t cpsr;
        uint64_t spEl0;
        uint64_t spEl1;
        uint64_t ttbr0El1;
        uint64_t ttbr1El1;
        uint64_t tcrEl1;
        uint64_t sctlrEl1;
        uint64_t contextidrEl1;
        uint64_t tpidrEl0;
        uint64_t tpidrEl1;
        uint64_t elrEl1;
        uint64_t spsrEl1;
        uint64_t mdscrEl1;
        uint64_t dfr0El1;
        bool valid;
        bool dirty;
    };

    struct DebugHandler
    {
        const char* name;
        int priority;
        bool (*onBreakpoint)(uint32_t coreIndex, VcpuHandle vcpu, uint64_t pc, uint64_t syndrome);
        bool (*onSingleStep)(uint32_t coreIndex, VcpuHandle vcpu, uint64_t pc, uint64_t syndrome);
        bool (*onBrk)(uint32_t coreIndex, VcpuHandle vcpu, uint64_t pc, uint64_t syndrome);
        void (*onSyncDebug)(uint32_t coreIndex, VcpuHandle vcpu);
        void (*onVcpuStart)(uint32_t coreIndex, VcpuHandle vcpu);
        void (*onShutdown)();
    };

    using ControlHandlerFn = bool (*)(const char* line, std::string& output, std::string& error);
    using CliHandlerFn = bool (*)(int& index, int argc, char** argv);
    using LifecycleFn = bool (*)();
    using ShutdownFn = void (*)();

    struct BackendOps
    {
        uint32_t (*coreCount)();
        uint64_t (*kernelOffset)();
        uint32_t (*arm32ReservedBps)(uint32_t coreIndex);
        bool (*pauseAll)(uint32_t timeoutMs);
        void (*resumeAll)();
        bool (*isPaused)();
        bool (*readParkedCore)(uint32_t coreIndex, CoreState& out);
        bool (*writeParkedCore)(uint32_t coreIndex, const CoreState& state);
        void (*kickAllCores)();
        void (*kickCore)(uint32_t coreIndex);

        bool (*getReg)(VcpuHandle vcpu, uint32_t regId, uint64_t& val);
        bool (*setReg)(VcpuHandle vcpu, uint32_t regId, uint64_t val);
        bool (*getSysReg)(VcpuHandle vcpu, uint32_t sysRegEncoding, uint64_t& val);
        bool (*setSysReg)(VcpuHandle vcpu, uint32_t sysRegEncoding, uint64_t val);
        bool (*setTrapDebugExceptions)(VcpuHandle vcpu, bool enable);
        bool (*setTrapDebugRegAccesses)(VcpuHandle vcpu, bool enable);
    };

    void BindBackend(const BackendOps& ops);
    void UnbindBackend();

    void RegisterDebugHandler(const DebugHandler& handler);
    void RegisterControlHandler(const char* prefix, ControlHandlerFn fn);
    void RegisterCliHandler(CliHandlerFn fn);
    void RegisterStartupHandler(LifecycleFn fn);
    void RegisterShutdownHandler(ShutdownFn fn);

    bool DispatchCliArg(int& index, int argc, char** argv);
    bool DispatchStartup();
    void DispatchShutdown();
    bool DispatchControlCommand(const char* line, std::string& output, std::string& error);

    bool HasActiveDebugHandlers();
    void SetDebugActive(bool active);
    bool IsDebugActive();

    void SetSnapshotRestored(bool restored);
    bool IsSnapshotRestored();

    uint64_t DebugGeneration();
    void RequestDebugSync();
    void NotifyVcpuStart(uint32_t coreIndex, VcpuHandle vcpu);
    void SyncCoreDebug(uint32_t coreIndex, VcpuHandle vcpu);
    bool DispatchBreakpoint(uint32_t coreIndex, VcpuHandle vcpu, uint64_t pc, uint64_t syndrome);
    bool DispatchSingleStep(uint32_t coreIndex, VcpuHandle vcpu, uint64_t pc, uint64_t syndrome);
    bool DispatchBrk(uint32_t coreIndex, VcpuHandle vcpu, uint64_t pc, uint64_t syndrome);

    bool VirtualizeGuestDebugSysReg(uint32_t coreIndex, uint32_t encoding, bool read, uint64_t& value);

    uint32_t CoreCount();
    uint64_t KernelOffset();
    uint32_t HwBreakpointCount();
    void NoteHwBreakpointCount(uint32_t count);
    uint32_t Arm32ReservedBreakpoints(uint32_t coreIndex);

    bool PauseAll(uint32_t timeoutMs = 5000);
    void ResumeAll();
    bool IsPaused();
    bool ReadParkedCore(uint32_t coreIndex, CoreState& out);
    bool WriteParkedCore(uint32_t coreIndex, const CoreState& state);
    void KickAllCores();
    void KickCore(uint32_t coreIndex);

    bool GetReg(VcpuHandle vcpu, uint32_t regId, uint64_t& val);
    bool SetReg(VcpuHandle vcpu, uint32_t regId, uint64_t val);
    bool GetSysReg(VcpuHandle vcpu, uint32_t sysRegEncoding, uint64_t& val);
    bool SetSysReg(VcpuHandle vcpu, uint32_t sysRegEncoding, uint64_t val);
    bool SetTrapDebugExceptions(VcpuHandle vcpu, bool enable);
    bool SetTrapDebugRegAccesses(VcpuHandle vcpu, bool enable);

    void CaptureCoreStateOnVcpu(VcpuHandle vcpu, CoreState& out);
    void ApplyCoreStateOnVcpu(VcpuHandle vcpu, const CoreState& state);
    bool EnableDebugTrapsOnVcpu(VcpuHandle vcpu, bool enable);
    bool SetHwBreakpointOnVcpu(VcpuHandle vcpu, uint32_t slot, uint64_t addr, bool enable,
                               bool el0Only = false, bool el1Only = false);
    bool SetSingleStepOnVcpu(VcpuHandle vcpu, bool enable, bool maskIrq = false);
    bool ClearSingleStepOnVcpu(VcpuHandle vcpu, bool restoreIrq = false, uint64_t savedDaif = 0);

    bool ReadPhysical(uint64_t pa, void* out, size_t len);
    bool WritePhysical(uint64_t pa, const void* in, size_t len);
    bool TranslateVa(uint64_t ttbr, uint64_t tcr, bool isTtbr1, uint64_t va, uint64_t& paOut);
    bool ReadVa(uint64_t ttbr, uint64_t tcr, bool isTtbr1, uint64_t va, void* out, size_t len);
    bool WriteVa(uint64_t ttbr, uint64_t tcr, bool isTtbr1, uint64_t va, const void* in, size_t len);
    bool ReadKernelVa(uint64_t ttbr1, uint64_t tcr, uint64_t va, void* out, size_t len);
}
