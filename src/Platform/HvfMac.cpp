#include "Hvf.hpp"
#include "Arm32Hvf.hpp"

#include "AdbPipe.hpp"
#include "Camera.hpp"
#include "Clock.hpp"
#include "Gic.hpp"
#include "Glink.hpp"
#include "Gpu.hpp"
#include "Irq.hpp"
#include "Log.hpp"
#include "Mdss.hpp"
#include "Memory.hpp"
#include "Mmio.hpp"
#include "Mmu.hpp"
#include "Psci.hpp"
#include "Rkp.hpp"
#include "Kdp.hpp"
#include "Scm.hpp"
#include "Snapshot.hpp"
#include "SysReg.hpp"
#include "Touchscreen.hpp"
#include "Ufs.hpp"
#include "GpuMetal.hpp"
#include "IrisCodec.hpp"
#include "Video.hpp"
#include "WorldSwitch.hpp"
#include "Wlan.hpp"
#include "Qca6490.hpp"
#include "UsbHost.hpp"
#include "Devices.hpp"
#include "EfsOverlay.hpp"
#include "ExitStats.hpp"
#include "HwVault.hpp"
#include "K250a.hpp"
#include "PropArea.hpp"
#include "ResetGate.hpp"
#include "DebugBridge.hpp"

#include <Hypervisor/Hypervisor.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <pthread.h>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <unordered_set>
#include <vector>

static constexpr Types::U64 REDISTRIBUTOR_BASE = 0x30000000ULL;
static constexpr Types::U32 SAFETY_KICK_TICKS = 128;
static constexpr Types::U32 SECURE_MONITOR_STEP_BUDGET = 8000000u;
static constexpr Types::U32 SERVICE_INTERVAL_MS = 2;
static constexpr Types::U64 STATS_INTERVAL_NANOS = 30000000000ull;
static constexpr unsigned MONITOR_ARGUMENT_REGISTERS = 8;
static constexpr Types::U32 LITTLE_CORE_COUNT = 3;
static std::mutex gDeviceMutex;
static std::condition_variable gWake;
static std::mutex gServiceMutex;
static std::condition_variable gServiceWake;
static bool gServicePending;
static std::atomic<bool> gStop{false};
static std::atomic<bool> gFailed{false};
static bool gVm;
static bool gRamMapped;
static Types::U32 gCount;
static Types::U64 gCounterOrigin;
static Types::U64 gKernelOffset;
static bool gReturnsReady;
static bool gInterpreting;
static bool gArm32StopTheWorld;
static Types::U32 gArm32CoreMask = 1u;
static constexpr Types::U32 ARM32_DEFAULT_CORE_MASK = 0x1u;
static constexpr const char* ARM32_STOP_THE_WORLD_ENV = "DM2Q_ARM32_STOP_THE_WORLD";
static constexpr const char* ARM32_CORE_MASK_ENV = "DM2Q_ARM32_CORE_MASK";
static char gError[512];
static std::atomic<Types::U64> gExits;
static std::atomic<Types::U64> gMmioExits;
static Types::U64 gSysExits;
static Types::U64 gWaitExits;
static Types::U64 gCanceledExits;
static Types::U64 gMonitorExits;
static Types::U64 gBreakpointExits;
static Types::U64 gFastReturnExits;
static Types::U64 gLockWaitNanos;
static Types::U64 gPauseWaitNanos;
static Types::U64 gInterpretNanos;
static Types::U32 gUnsupportedMonitorCalls;
static Types::U32 gFailedMonitorCalls;
static mach_timebase_info_data_t gTimebase = { 125, 3 };
static Types::U64 gRunStartTicks;

static Types::U64 TicksToNanos(Types::U64 ticks)
{
    return ticks * gTimebase.numer / gTimebase.denom;
}

static bool ConcurrentRegion(Types::U32 index)
{
    const Mmio::Region* region = Mmio::RegionAtIndex(index);
    return region && region->concurrent;
}

static ExitStats::Kind ClassifyExit(const hv_vcpu_exit_t* exit, Types::U32& region)
{
    region = Mmio::NO_INDEX;
    if (exit->reason == HV_EXIT_REASON_CANCELED) return ExitStats::Kind::Canceled;
    if (exit->reason != HV_EXIT_REASON_EXCEPTION) return ExitStats::Kind::Other;
    const Types::U64 syndrome = exit->exception.syndrome;
    switch (syndrome >> 26)
    {
        case 0x24:
            if ((syndrome & (1ULL << 24)) == 0) return ExitStats::Kind::Other;
            if (!Memory::IsRam(exit->exception.physical_address))
                region = Mmio::IndexOf(Mmio::Find(exit->exception.physical_address));
            return ExitStats::Kind::Mmio;
        case 0x16:
        case 0x17: return ExitStats::Kind::Monitor;
        case 0x18: return ExitStats::Kind::SysReg;
        case 0x01: return ExitStats::Kind::Wait;
        case 0x30:
        case 0x32:
        case 0x3C: return ExitStats::Kind::Breakpoint;
        default: return ExitStats::Kind::Other;
    }
}

struct MonitorUsage
{
    Types::U64 function;
    Types::U64 command;
    Types::U64 calls;
};

static constexpr Types::U32 MONITOR_USAGE_CAPACITY = 64;
static constexpr Types::U32 MONITOR_USAGE_REPORTED = 16;
static MonitorUsage gMonitorUsage[MONITOR_USAGE_CAPACITY];
static Types::U32 gMonitorUsageCount;

static void RecordMonitorCall(Types::U64 function, Types::U64 command)
{
    for (Types::U32 index = 0; index < gMonitorUsageCount; ++index)
    {
        if (gMonitorUsage[index].function != function || gMonitorUsage[index].command != command) continue;
        ++gMonitorUsage[index].calls;
        return;
    }
    if (gMonitorUsageCount == MONITOR_USAGE_CAPACITY) return;
    gMonitorUsage[gMonitorUsageCount++] = { function, command, 1 };
}

static void ReportMonitorCalls()
{
    bool reported[MONITOR_USAGE_CAPACITY] = {};
    for (Types::U32 rank = 0; rank < MONITOR_USAGE_REPORTED && rank < gMonitorUsageCount; ++rank)
    {
        Types::U32 best = gMonitorUsageCount;
        for (Types::U32 index = 0; index < gMonitorUsageCount; ++index)
            if (!reported[index] && (best == gMonitorUsageCount || gMonitorUsage[index].calls > gMonitorUsage[best].calls)) best = index;
        reported[best] = true;
        LOG_INFO(Log::Category::Machine, "hvf: monitor function=0x%llx command=0x%llx calls=%llu",
                 static_cast<unsigned long long>(gMonitorUsage[best].function),
                 static_cast<unsigned long long>(gMonitorUsage[best].command),
                 static_cast<unsigned long long>(gMonitorUsage[best].calls));
    }
}

struct NativeCore
{
    hv_vcpu_t id;
    hv_vcpu_exit_t* exit;
    bool created;
    bool started;
    bool running;
    bool restored;
    Types::U64 debugGen;
    std::thread thread;
};
static NativeCore gCores[Types::NUM_CORES];

static constexpr hv_reg_t SNAPSHOT_REGS[] =
{
    HV_REG_X0, HV_REG_X1, HV_REG_X2, HV_REG_X3, HV_REG_X4, HV_REG_X5, HV_REG_X6, HV_REG_X7, HV_REG_X8, HV_REG_X9, HV_REG_X10,
    HV_REG_X11, HV_REG_X12, HV_REG_X13, HV_REG_X14, HV_REG_X15, HV_REG_X16, HV_REG_X17, HV_REG_X18, HV_REG_X19, HV_REG_X20,
    HV_REG_X21, HV_REG_X22, HV_REG_X23, HV_REG_X24, HV_REG_X25, HV_REG_X26, HV_REG_X27, HV_REG_X28, HV_REG_X29, HV_REG_X30,
    HV_REG_PC, HV_REG_FPCR, HV_REG_FPSR, HV_REG_CPSR
};

static constexpr hv_sys_reg_t SNAPSHOT_SYS_REGS[] =
{
    HV_SYS_REG_DBGBVR0_EL1, HV_SYS_REG_DBGBCR0_EL1, HV_SYS_REG_DBGWVR0_EL1, HV_SYS_REG_DBGWCR0_EL1,
    HV_SYS_REG_DBGBVR1_EL1, HV_SYS_REG_DBGBCR1_EL1, HV_SYS_REG_DBGWVR1_EL1, HV_SYS_REG_DBGWCR1_EL1,
    HV_SYS_REG_DBGBVR2_EL1, HV_SYS_REG_DBGBCR2_EL1, HV_SYS_REG_DBGWVR2_EL1, HV_SYS_REG_DBGWCR2_EL1,
    HV_SYS_REG_DBGBVR3_EL1, HV_SYS_REG_DBGBCR3_EL1, HV_SYS_REG_DBGWVR3_EL1, HV_SYS_REG_DBGWCR3_EL1,
    HV_SYS_REG_DBGBVR4_EL1, HV_SYS_REG_DBGBCR4_EL1, HV_SYS_REG_DBGWVR4_EL1, HV_SYS_REG_DBGWCR4_EL1,
    HV_SYS_REG_DBGBVR5_EL1, HV_SYS_REG_DBGBCR5_EL1, HV_SYS_REG_DBGWVR5_EL1, HV_SYS_REG_DBGWCR5_EL1,
    HV_SYS_REG_DBGBVR6_EL1, HV_SYS_REG_DBGBCR6_EL1, HV_SYS_REG_DBGWVR6_EL1, HV_SYS_REG_DBGWCR6_EL1,
    HV_SYS_REG_DBGBVR7_EL1, HV_SYS_REG_DBGBCR7_EL1, HV_SYS_REG_DBGWVR7_EL1, HV_SYS_REG_DBGWCR7_EL1,
    HV_SYS_REG_DBGBVR8_EL1, HV_SYS_REG_DBGBCR8_EL1, HV_SYS_REG_DBGWVR8_EL1, HV_SYS_REG_DBGWCR8_EL1,
    HV_SYS_REG_DBGBVR9_EL1, HV_SYS_REG_DBGBCR9_EL1, HV_SYS_REG_DBGWVR9_EL1, HV_SYS_REG_DBGWCR9_EL1,
    HV_SYS_REG_DBGBVR10_EL1, HV_SYS_REG_DBGBCR10_EL1, HV_SYS_REG_DBGWVR10_EL1, HV_SYS_REG_DBGWCR10_EL1,
    HV_SYS_REG_DBGBVR11_EL1, HV_SYS_REG_DBGBCR11_EL1, HV_SYS_REG_DBGWVR11_EL1, HV_SYS_REG_DBGWCR11_EL1,
    HV_SYS_REG_DBGBVR12_EL1, HV_SYS_REG_DBGBCR12_EL1, HV_SYS_REG_DBGWVR12_EL1, HV_SYS_REG_DBGWCR12_EL1,
    HV_SYS_REG_DBGBVR13_EL1, HV_SYS_REG_DBGBCR13_EL1, HV_SYS_REG_DBGWVR13_EL1, HV_SYS_REG_DBGWCR13_EL1,
    HV_SYS_REG_DBGBVR14_EL1, HV_SYS_REG_DBGBCR14_EL1, HV_SYS_REG_DBGWVR14_EL1, HV_SYS_REG_DBGWCR14_EL1,
    HV_SYS_REG_DBGBVR15_EL1, HV_SYS_REG_DBGBCR15_EL1, HV_SYS_REG_DBGWVR15_EL1, HV_SYS_REG_DBGWCR15_EL1,
    HV_SYS_REG_MDCCINT_EL1, HV_SYS_REG_MDSCR_EL1, HV_SYS_REG_MPIDR_EL1, HV_SYS_REG_SCTLR_EL1, HV_SYS_REG_ACTLR_EL1,
    HV_SYS_REG_CPACR_EL1, HV_SYS_REG_TTBR0_EL1, HV_SYS_REG_TTBR1_EL1, HV_SYS_REG_TCR_EL1,
    HV_SYS_REG_APIAKEYLO_EL1, HV_SYS_REG_APIAKEYHI_EL1, HV_SYS_REG_APIBKEYLO_EL1, HV_SYS_REG_APIBKEYHI_EL1,
    HV_SYS_REG_APDAKEYLO_EL1, HV_SYS_REG_APDAKEYHI_EL1, HV_SYS_REG_APDBKEYLO_EL1, HV_SYS_REG_APDBKEYHI_EL1,
    HV_SYS_REG_APGAKEYLO_EL1, HV_SYS_REG_APGAKEYHI_EL1, HV_SYS_REG_SPSR_EL1, HV_SYS_REG_ELR_EL1, HV_SYS_REG_SP_EL0,
    HV_SYS_REG_AFSR0_EL1, HV_SYS_REG_AFSR1_EL1, HV_SYS_REG_ESR_EL1, HV_SYS_REG_FAR_EL1, HV_SYS_REG_PAR_EL1,
    HV_SYS_REG_MAIR_EL1, HV_SYS_REG_AMAIR_EL1, HV_SYS_REG_VBAR_EL1, HV_SYS_REG_CONTEXTIDR_EL1, HV_SYS_REG_TPIDR_EL1,
    HV_SYS_REG_SCXTNUM_EL1, HV_SYS_REG_CNTKCTL_EL1, HV_SYS_REG_CSSELR_EL1, HV_SYS_REG_TPIDR_EL0, HV_SYS_REG_TPIDRRO_EL0,
    HV_SYS_REG_TPIDR2_EL0, HV_SYS_REG_SCXTNUM_EL0, HV_SYS_REG_CNTV_CTL_EL0, HV_SYS_REG_CNTV_CVAL_EL0,
    HV_SYS_REG_CNTP_CTL_EL0, HV_SYS_REG_CNTP_CVAL_EL0, HV_SYS_REG_SP_EL1
};

static constexpr hv_gic_icc_reg_t SNAPSHOT_ICC_REGS[] =
{
    HV_GIC_ICC_REG_PMR_EL1, HV_GIC_ICC_REG_BPR0_EL1, HV_GIC_ICC_REG_AP0R0_EL1, HV_GIC_ICC_REG_AP1R0_EL1,
    HV_GIC_ICC_REG_BPR1_EL1, HV_GIC_ICC_REG_CTLR_EL1, HV_GIC_ICC_REG_SRE_EL1, HV_GIC_ICC_REG_IGRPEN0_EL1,
    HV_GIC_ICC_REG_IGRPEN1_EL1
};

static constexpr Types::U32 SNAPSHOT_REG_COUNT = sizeof(SNAPSHOT_REGS) / sizeof(SNAPSHOT_REGS[0]);
static constexpr Types::U32 SNAPSHOT_SYS_REG_COUNT = sizeof(SNAPSHOT_SYS_REGS) / sizeof(SNAPSHOT_SYS_REGS[0]);
static constexpr Types::U32 SNAPSHOT_ICC_REG_COUNT = sizeof(SNAPSHOT_ICC_REGS) / sizeof(SNAPSHOT_ICC_REGS[0]);
static constexpr Types::U32 SIMD_REG_COUNT = 32;
static constexpr Types::U32 SNAPSHOT_VERSION = 1;
static constexpr Types::U32 SNAPSHOT_PATH_CAPACITY = 1024;
static constexpr Types::U64 SNAPSHOT_MAGIC = 0x3150414E53465648ULL;
static constexpr Types::U64 GUEST_PAGE_BYTES = 4096ULL;

struct CoreImage
{
    Types::U64 regs[SNAPSHOT_REG_COUNT];
    Types::U8 simd[SIMD_REG_COUNT][16];
    Types::U64 sysRegs[SNAPSHOT_SYS_REG_COUNT];
    Types::U8 sysValid[SNAPSHOT_SYS_REG_COUNT];
    Types::U64 icc[SNAPSHOT_ICC_REG_COUNT];
    Types::U8 iccValid[SNAPSHOT_ICC_REG_COUNT];
    bool vtimerMasked;
    bool started;
    bool captured;
    Arm32Hvf::ThreadState arm32;
};

static CoreImage gImages[Types::NUM_CORES];
static std::vector<Types::U8> gGicImage;
static std::unordered_set<Types::U64> gReadOnlyPages;
static Types::U64 gSavedCounter;
static bool gRestorePending;
static bool gGicRestored;
static std::atomic<bool> gPauseRequested{false};
static std::atomic<Types::U32> gDebugPauseCount{0};
static Types::U32 gParkedCores;
static DebugBridge::CoreState gParkedDebugState[Types::NUM_CORES];

static_assert(sizeof(hv_vcpu_t) == sizeof(VcpuHandle) &&
              DebugBridge::SYS_REG_MDSCR_EL1 == HV_SYS_REG_MDSCR_EL1 &&
              DebugBridge::SYS_REG_DBGBVR0_EL1 == HV_SYS_REG_DBGBVR0_EL1 &&
              DebugBridge::SYS_REG_DBGBCR0_EL1 == HV_SYS_REG_DBGBCR0_EL1 &&
              DebugBridge::SYS_REG_DBGWVR0_EL1 == HV_SYS_REG_DBGWVR0_EL1 &&
              DebugBridge::SYS_REG_DBGWCR0_EL1 == HV_SYS_REG_DBGWCR0_EL1 &&
              DebugBridge::SYS_REG_MPIDR_EL1 == HV_SYS_REG_MPIDR_EL1 &&
              DebugBridge::SYS_REG_ID_AA64DFR0_EL1 == HV_SYS_REG_ID_AA64DFR0_EL1 &&
              DebugBridge::SYS_REG_SCTLR_EL1 == HV_SYS_REG_SCTLR_EL1 &&
              DebugBridge::SYS_REG_CPACR_EL1 == HV_SYS_REG_CPACR_EL1 &&
              DebugBridge::SYS_REG_TTBR0_EL1 == HV_SYS_REG_TTBR0_EL1 &&
              DebugBridge::SYS_REG_TTBR1_EL1 == HV_SYS_REG_TTBR1_EL1 &&
              DebugBridge::SYS_REG_TCR_EL1 == HV_SYS_REG_TCR_EL1 &&
              DebugBridge::SYS_REG_SPSR_EL1 == HV_SYS_REG_SPSR_EL1 &&
              DebugBridge::SYS_REG_ELR_EL1 == HV_SYS_REG_ELR_EL1 &&
              DebugBridge::SYS_REG_SP_EL0 == HV_SYS_REG_SP_EL0 &&
              DebugBridge::SYS_REG_ESR_EL1 == HV_SYS_REG_ESR_EL1 &&
              DebugBridge::SYS_REG_FAR_EL1 == HV_SYS_REG_FAR_EL1 &&
              DebugBridge::SYS_REG_MAIR_EL1 == HV_SYS_REG_MAIR_EL1 &&
              DebugBridge::SYS_REG_VBAR_EL1 == HV_SYS_REG_VBAR_EL1 &&
              DebugBridge::SYS_REG_CONTEXTIDR_EL1 == HV_SYS_REG_CONTEXTIDR_EL1 &&
              DebugBridge::SYS_REG_TPIDR_EL1 == HV_SYS_REG_TPIDR_EL1 &&
              DebugBridge::SYS_REG_TPIDR_EL0 == HV_SYS_REG_TPIDR_EL0 &&
              DebugBridge::SYS_REG_TPIDRRO_EL0 == HV_SYS_REG_TPIDRRO_EL0 &&
              DebugBridge::SYS_REG_SP_EL1 == HV_SYS_REG_SP_EL1,
              "portable SYS_REG_* encodings must match Hypervisor.framework");

static bool DebugRegToHv(uint32_t regId, hv_reg_t& out)
{
    if (regId <= DebugBridge::X30) out = static_cast<hv_reg_t>(HV_REG_X0 + regId);
    else if (regId == DebugBridge::PC) out = HV_REG_PC;
    else if (regId == DebugBridge::CPSR) out = HV_REG_CPSR;
    else if (regId == DebugBridge::FPCR) out = HV_REG_FPCR;
    else if (regId == DebugBridge::FPSR) out = HV_REG_FPSR;
    else return false;
    return true;
}
static std::mutex gRequestMutex;
static char gSnapshotRequestPath[SNAPSHOT_PATH_CAPACITY];
static std::atomic<bool> gSnapshotRequested{false};
static char gRewindRequestPath[SNAPSHOT_PATH_CAPACITY];
static std::atomic<bool> gRewindRequested{false};
static char gLastSnapshotPath[SNAPSHOT_PATH_CAPACITY];
static std::atomic<Types::U64> gLastRewindMs{0};
static std::mutex gRewindDoneMutex;
static std::condition_variable gRewindDoneWake;
static Types::U64 gRewindGeneration = 0;
static bool gRewindLastOk = false;
static char gRewindLastError[256];
static Types::U32 gSpiBase;
static Types::U32 gSpiCount;
static std::atomic<Types::U64> gSpiRecoveries{0};

Types::U64 Hvf::VirtualCounter()
{
    return mach_absolute_time() - gCounterOrigin;
}

static bool Check(hv_return_t status, const char* operation)
{
    if (status == HV_SUCCESS) return true;
    if (!gFailed.exchange(true))
    {
        std::snprintf(gError, sizeof(gError), "%s failed: 0x%x", operation, status);
        std::fprintf(stderr, "hvf: %s\n", gError);
    }
    gStop.store(true);
    gWake.notify_all();
    return false;
}

static bool FailExit(NativeCore& native, const char* message)
{
    uint64_t pc = 0;
    hv_vcpu_get_reg(native.id, HV_REG_PC, &pc);
    if (!gFailed.exchange(true))
    {
        std::snprintf(gError, sizeof(gError), "%s: pc=0x%llx esr=0x%llx va=0x%llx pa=0x%llx", message,
            pc, native.exit->exception.syndrome, native.exit->exception.virtual_address, native.exit->exception.physical_address);
        std::fprintf(stderr, "hvf: %s\n", gError);
    }
    gStop.store(true);
    return false;
}

static void Interrupt(void*, Types::U32 core, Types::U32 interrupt, bool level)
{
    if (!gVm) return;
    if (core != Irq::SHARED_CORE || interrupt < 32)
    {
        if (level)
        {
            std::snprintf(gError, sizeof(gError), "unexpected software PPI %u for core %u", interrupt, core);
            gFailed.store(true);
            gStop.store(true);
        }
        return;
    }
    Check(hv_gic_set_spi(interrupt, level), "inject device SPI");
}

static bool ReadGicDistributorRegister(Types::U32 offset, Types::U64& value)
{
    return hv_gic_get_distributor_reg(static_cast<hv_gic_distributor_reg_t>(offset), &value) == HV_SUCCESS;
}

// The in-kernel GIC can drop a level-SPI assertion that races with the guest
// acknowledging, handling or EOImode-0 deactivating that interrupt. The level
// cache in Irq::SetLevel then keeps suppressing retries because the device
// status register still reads asserted. Re-drive any asserted, guest-enabled
// level SPI that is neither pending nor active in the distributor.
static void ReconcileSpi(void*, Types::U32 interruptId)
{
    if (!gVm || interruptId < gSpiBase || interruptId >= gSpiBase + gSpiCount) return;

    const Types::U32 bank = interruptId >> 5;
    const Types::U64 bit = 1ULL << (interruptId & 31u);
    Types::U64 enabled = 0, pending = 0, active = 0, config = 0;

    if (!ReadGicDistributorRegister(HV_GIC_DISTRIBUTOR_REG_GICD_ISENABLER0 + bank * 4u, enabled)) return;
    if ((enabled & bit) == 0) return;
    if (!ReadGicDistributorRegister(HV_GIC_DISTRIBUTOR_REG_GICD_ISPENDR0 + bank * 4u, pending)) return;
    if ((pending & bit) != 0) return;
    if (!ReadGicDistributorRegister(HV_GIC_DISTRIBUTOR_REG_GICD_ISACTIVER0 + bank * 4u, active)) return;
    if ((active & bit) != 0) return;

    const Types::U32 configBank = interruptId >> 4;
    const Types::U32 configShift = (interruptId & 15u) * 2u + 1u;
    if (!ReadGicDistributorRegister(HV_GIC_DISTRIBUTOR_REG_GICD_ICFGR0 + configBank * 4u, config)) return;
    if ((config & (1ULL << configShift)) != 0) return;

    if (!Check(hv_gic_set_spi(interruptId, false), "re-arm lost level SPI low")) return;
    if (!Check(hv_gic_set_spi(interruptId, true), "re-arm lost level SPI high")) return;

    const Types::U64 count = gSpiRecoveries.fetch_add(1, std::memory_order_relaxed) + 1;
    if (count <= 8 || (count & 1023u) == 0)
        LOG_WARN(Log::Category::Machine, "hvf: re-armed level SPI %u lost by the GIC (%llu total)", interruptId,
                 static_cast<unsigned long long>(count));
}

bool Hvf::Available() { return true; }
const char* Hvf::LastError() { return gError; }
Types::U64 Hvf::DistributorBase() { return Gic::SM8550_GICD_BASE; }
Types::U64 Hvf::RedistributorBase() { return REDISTRIBUTOR_BASE; }

static bool ProtectMemory(Types::U64 address, Types::U64 size, bool writable)
{
    const hv_memory_flags_t flags = HV_MEMORY_READ | HV_MEMORY_EXEC | (writable ? HV_MEMORY_WRITE : 0);
    if (!Check(hv_vm_protect(address, size, flags), "RKP memory protection")) return false;
    for (Types::U64 page = address & ~(GUEST_PAGE_BYTES - 1); page < address + size; page += GUEST_PAGE_BYTES)
    {
        if (writable) gReadOnlyPages.erase(page);
        else gReadOnlyPages.insert(page);
    }
    return true;
}

Types::Status Hvf::Initialise(Types::U32 coreCount)
{
    gStop.store(false);
    gFailed.store(false);
    gError[0] = 0;
    gCount = coreCount;
    gExits = gMmioExits = gSysExits = 0;
    gWaitExits = gCanceledExits = gMonitorExits = gBreakpointExits = gFastReturnExits = 0;
    gMonitorUsageCount = 0;
    gLockWaitNanos = gPauseWaitNanos = gInterpretNanos = 0;
    gUnsupportedMonitorCalls = 0;
    gFailedMonitorCalls = 0;
    gReturnsReady = false;
    gInterpreting = false;
    gKernelOffset = 0;
    gRestorePending = false;
    gGicRestored = false;
    gParkedCores = 0;
    gReadOnlyPages.clear();
    hv_vm_config_t config = hv_vm_config_create();
    uint32_t maxIpa = 0;
    bool ok = Check(hv_vm_config_get_max_ipa_size(&maxIpa), "query IPA size");
    if (ok && maxIpa < 36) ok = Check(HV_UNSUPPORTED, "36-bit guest physical addresses");
    if (ok) ok = Check(hv_vm_config_set_ipa_size(config, 36), "configure IPA size");
    // RKP protects single 4 KB guest pages, so the 16 KB granule of older systems does not do.
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
    if (__builtin_available(macOS 26.0, *))
    {
        if (ok) ok = Check(hv_vm_config_set_ipa_granule(config, HV_IPA_GRANULE_4KB), "configure 4K IPA granule");
    }
    else
#endif
    {
        LOG_ERROR(Log::Category::Machine, "the 4 KB guest page granule needs macOS 26 and a build made with the macOS 26 SDK");
        if (ok) ok = Check(HV_UNSUPPORTED, "configure 4K IPA granule");
    }
    if (ok && Machine::ActiveConfig().bootChain)
    {
        bool el2 = false;
        if (ok) ok = Check(hv_vm_config_get_el2_supported(&el2), "query nested EL2 support");
        if (ok && !el2) ok = Check(HV_UNSUPPORTED, "nested EL2 for the boot chain");
        if (ok) ok = Check(hv_vm_config_set_el2_enabled(config, true), "enable nested EL2");
    }
    if (ok) ok = Check(hv_vm_create(config), "create VM");
    os_release(config);
    if (!ok) return Types::Status::Unsupported;
    gVm = true;

    for (Types::U32 bank = 0; bank < Memory::BankCount(); ++bank)
    {
        Types::U64 base = 0, size = 0;
        Memory::BankAt(bank, base, size);
        if (!Check(hv_vm_map(Memory::HostPointer(base), base, size, HV_MEMORY_READ | HV_MEMORY_WRITE | HV_MEMORY_EXEC), "map RAM"))
            return Types::Status::Fault;
    }
    gRamMapped = true;
    hv_gic_config_t gic = hv_gic_config_create();
    ok = Check(hv_gic_config_set_distributor_base(gic, Gic::SM8550_GICD_BASE), "configure GICD");
    if (ok) ok = Check(hv_gic_config_set_redistributor_base(gic, REDISTRIBUTOR_BASE), "configure GICR");
    if (ok) ok = Check(hv_gic_create(gic), "create GIC");
    os_release(gic);
    if (!ok) return Types::Status::Fault;
    uint32_t spiBase = 0, spiCount = 0;
    if (!Check(hv_gic_get_spi_interrupt_range(&spiBase, &spiCount), "query SPI range")) return Types::Status::Fault;
    if (spiBase > 32 || spiBase + spiCount <= 871)
    {
        Check(HV_UNSUPPORTED, "board interrupt range through INTID 871");
        return Types::Status::Unsupported;
    }
    gSpiBase = spiBase;
    gSpiCount = spiCount;
    gSpiRecoveries.store(0, std::memory_order_relaxed);
    Irq::SetSink(Interrupt, nullptr);
    Rkp::SetProtectionHandler(ProtectMemory);
    std::memset(gParkedDebugState, 0, sizeof(gParkedDebugState));
    gDebugPauseCount.store(0);
    DebugBridge::BackendOps debugOps = {};
    debugOps.coreCount = []() -> uint32_t { return gCount; };
    debugOps.kernelOffset = []() -> uint64_t { return gKernelOffset; };
    debugOps.arm32ReservedBps = [](uint32_t coreIndex) -> uint32_t {
        return (Machine::ActiveConfig().interpretArm32 && ((gArm32CoreMask >> coreIndex) & 1u) != 0)
                   ? Arm32Hvf::RESERVED_BREAKPOINTS
                   : 0u;
    };
    debugOps.pauseAll = [](uint32_t timeoutMs) -> bool {
        std::unique_lock<std::mutex> lock(gDeviceMutex);
        gDebugPauseCount.fetch_add(1u, std::memory_order_acq_rel);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        while (!gStop.load())
        {
            Types::U32 created = 0;
            for (Types::U32 i = 0; i < gCount; ++i) created += gCores[i].created ? 1u : 0u;
            if (created > 0 && gParkedCores >= created) return true;
            for (Types::U32 i = 0; i < gCount; ++i)
            {
                if (gCores[i].created && gCores[i].running) hv_vcpus_exit(&gCores[i].id, 1);
            }
            if (std::chrono::steady_clock::now() >= deadline)
            {
                gDebugPauseCount.fetch_sub(1u, std::memory_order_acq_rel);
                gWake.notify_all();
                return false;
            }
            gWake.wait_for(lock, std::chrono::milliseconds(2));
        }
        gDebugPauseCount.fetch_sub(1u, std::memory_order_acq_rel);
        gWake.notify_all();
        return false;
    };
    debugOps.resumeAll = []() {
        std::lock_guard<std::mutex> lock(gDeviceMutex);
        Types::U32 cur = gDebugPauseCount.load(std::memory_order_acquire);
        while (cur > 0 && !gDebugPauseCount.compare_exchange_weak(cur, cur - 1u, std::memory_order_acq_rel)) {}
        gWake.notify_all();
    };
    debugOps.isPaused = []() -> bool {
        return gDebugPauseCount.load(std::memory_order_acquire) > 0u || gPauseRequested.load(std::memory_order_acquire);
    };
    debugOps.readParkedCore = [](uint32_t coreIndex, DebugBridge::CoreState& out) -> bool {
        if (coreIndex >= gCount) return false;
        std::lock_guard<std::mutex> lock(gDeviceMutex);
        if (!gParkedDebugState[coreIndex].valid) return false;
        out = gParkedDebugState[coreIndex];
        return true;
    };
    debugOps.writeParkedCore = [](uint32_t coreIndex, const DebugBridge::CoreState& st) -> bool {
        if (coreIndex >= gCount) return false;
        std::lock_guard<std::mutex> lock(gDeviceMutex);
        gParkedDebugState[coreIndex] = st;
        gParkedDebugState[coreIndex].valid = true;
        gParkedDebugState[coreIndex].dirty = true;
        return true;
    };
    debugOps.kickAllCores = []() {
        for (Types::U32 i = 0; i < gCount; ++i)
        {
            if (gCores[i].created && gCores[i].running) hv_vcpus_exit(&gCores[i].id, 1);
        }
        gWake.notify_all();
    };
    debugOps.kickCore = [](uint32_t coreIndex) {
        if (coreIndex < gCount && gCores[coreIndex].created && gCores[coreIndex].running)
        {
            hv_vcpus_exit(&gCores[coreIndex].id, 1);
        }
        gWake.notify_all();
    };
    debugOps.getReg = [](VcpuHandle vcpu, uint32_t regId, uint64_t& val) -> bool {
        hv_reg_t reg = HV_REG_X0;
        return DebugRegToHv(regId, reg) && hv_vcpu_get_reg(vcpu, reg, &val) == HV_SUCCESS;
    };
    debugOps.setReg = [](VcpuHandle vcpu, uint32_t regId, uint64_t val) -> bool {
        hv_reg_t reg = HV_REG_X0;
        return DebugRegToHv(regId, reg) && hv_vcpu_set_reg(vcpu, reg, val) == HV_SUCCESS;
    };
    debugOps.getSysReg = [](VcpuHandle vcpu, uint32_t encoding, uint64_t& val) -> bool {
        return hv_vcpu_get_sys_reg(vcpu, static_cast<hv_sys_reg_t>(encoding), &val) == HV_SUCCESS;
    };
    debugOps.setSysReg = [](VcpuHandle vcpu, uint32_t encoding, uint64_t val) -> bool {
        return hv_vcpu_set_sys_reg(vcpu, static_cast<hv_sys_reg_t>(encoding), val) == HV_SUCCESS;
    };
    debugOps.setTrapDebugExceptions = [](VcpuHandle vcpu, bool enable) -> bool {
        return hv_vcpu_set_trap_debug_exceptions(vcpu, enable) == HV_SUCCESS;
    };
    debugOps.setTrapDebugRegAccesses = [](VcpuHandle vcpu, bool enable) -> bool {
        return hv_vcpu_set_trap_debug_reg_accesses(vcpu, enable) == HV_SUCCESS;
    };
    DebugBridge::BindBackend(debugOps);
    LOG_INFO(Log::Category::Machine, "hvf: native ARM64, 4K stage-2, 36-bit IPA, GICR 0x%llx, SPIs %u..%u",
        static_cast<unsigned long long>(REDISTRIBUTOR_BASE), spiBase, spiBase + spiCount - 1);
    return Types::Status::Ok;
}

void Hvf::RequestStop()
{
    gStop.store(true);
    gWake.notify_all();
}

void Hvf::Shutdown()
{
    RequestStop();
    DebugBridge::UnbindBackend();
    for (Types::U32 i = 0; i < gCount; ++i)
    {
        if (gCores[i].thread.joinable()) gCores[i].thread.join();
    }
    if (gVm) Check(hv_vm_destroy(), "destroy VM");
    gVm = false;
    gRamMapped = false;
    Clock::SetCounterSource(nullptr);
}

static bool AdvancePc(NativeCore& native)
{
    uint64_t pc = 0;
    return Check(hv_vcpu_get_reg(native.id, HV_REG_PC, &pc), "read PC") &&
           Check(hv_vcpu_set_reg(native.id, HV_REG_PC, pc + 4), "advance PC");
}

static bool SyncServiceRegisters(NativeCore& native, CpuState::Core& core, bool toGuest, unsigned count = 31)
{
    for (unsigned i = 0; i < count; ++i)
    {
        uint64_t value = core.x[i];
        const auto reg = static_cast<hv_reg_t>(HV_REG_X0 + i);
        if (!Check(toGuest ? hv_vcpu_set_reg(native.id, reg, value) : hv_vcpu_get_reg(native.id, reg, &value), "service GPR")) return false;
        if (!toGuest) core.x[i] = value;
    }
    if (!toGuest)
    {
        uint64_t pc = 0, pstate = 0;
        if (!Check(hv_vcpu_get_reg(native.id, HV_REG_PC, &pc), "service PC")) return false;
        if (!Check(hv_vcpu_get_reg(native.id, HV_REG_CPSR, &pstate), "service PSTATE")) return false;
        core.pc = pc;
        core.currentEl = (pstate >> 2) & 3;
    }
    return true;
}

static bool UsesArm32(Types::U32 index)
{
    return Machine::ActiveConfig().interpretArm32 && ((gArm32CoreMask >> index) & 1u) != 0;
}

static bool HandleArm32Slice(NativeCore& native, Types::U32 index)
{
    Types::U64 pc = 0;
    if (!Check(hv_vcpu_get_reg(native.id, HV_REG_PC, &pc), "return breakpoint PC")) return false;
    if (!Arm32Hvf::IsReturnAddress(pc)) return FailExit(native, "unexpected interpreter breakpoint");
    if (!Arm32Hvf::HandleReturn(native.id, Machine::CoreAt(index))) return FailExit(native, Arm32Hvf::LastError());
    return true;
}

static bool HandleExit(NativeCore& native, Types::U32 index, Types::U32 region, bool locked)
{
    ++gExits;
    if (native.exit->reason == HV_EXIT_REASON_CANCELED)
    {
        ++gCanceledExits;
        return true;
    }
    if (native.exit->reason != HV_EXIT_REASON_EXCEPTION) return FailExit(native, "unexpected VM exit");
    const uint64_t syndrome = native.exit->exception.syndrome;
    const unsigned ec = syndrome >> 26;
    if (ec == 0x30 || ec == 0x32 || ec == 0x3C)
    {
        Types::U64 dbgPc = 0;
        if (hv_vcpu_get_reg(native.id, HV_REG_PC, &dbgPc) == HV_SUCCESS)
        {
            if (ec == 0x30 && DebugBridge::DispatchBreakpoint(index, native.id, dbgPc, syndrome)) return true;
            if (ec == 0x32 && DebugBridge::DispatchSingleStep(index, native.id, dbgPc, syndrome)) return true;
            if (ec == 0x3C && DebugBridge::DispatchBrk(index, native.id, dbgPc, syndrome)) return true;
        }
    }
    if (ec == 0x30 && UsesArm32(index))
    {
        ++gBreakpointExits;
        Types::U64 pc = 0;
        if (!Check(hv_vcpu_get_reg(native.id, HV_REG_PC, &pc), "return breakpoint PC")) return false;
        if (!Arm32Hvf::IsReturnAddress(pc)) return FailExit(native, "unexpected interpreter breakpoint");
        if (!Arm32Hvf::HandleReturn(native.id, Machine::CoreAt(index))) return FailExit(native, Arm32Hvf::LastError());
        return true;
    }
    if (ec == 0x3C)
    {
        Types::U64 pc = 0, state = 0, vector = 0;
        if (!Check(hv_vcpu_get_reg(native.id, HV_REG_PC, &pc), "guest debug PC") ||
            !Check(hv_vcpu_get_reg(native.id, HV_REG_CPSR, &state), "guest debug state") ||
            !Check(hv_vcpu_get_sys_reg(native.id, HV_SYS_REG_VBAR_EL1, &vector), "guest debug vector")) return false;
        const Types::U64 offset = (state & 15) == 0 ? 0x400 : (state & 1) ? 0x200 : 0;
        return Check(hv_vcpu_set_sys_reg(native.id, HV_SYS_REG_ELR_EL1, pc), "guest debug return") &&
               Check(hv_vcpu_set_sys_reg(native.id, HV_SYS_REG_SPSR_EL1, state), "guest debug saved state") &&
               Check(hv_vcpu_set_sys_reg(native.id, HV_SYS_REG_ESR_EL1, syndrome), "guest debug syndrome") &&
               Check(hv_vcpu_set_reg(native.id, HV_REG_CPSR, 0x3C5), "guest debug entry state") &&
               Check(hv_vcpu_set_reg(native.id, HV_REG_PC, vector + offset), "guest debug entry");
    }
    if (ec == 0x24 && (syndrome & (1ULL << 24)))
    {
        ++gMmioExits;
        const unsigned width = 1u << ((syndrome >> 22) & 3);
        const unsigned reg = (syndrome >> 16) & 31;
        const bool write = (syndrome & 64) != 0;
        uint64_t value = 0;
        Types::Status status = Types::Status::Ok;
        const auto size = static_cast<Types::AccessSize>(width);
        const auto pa = native.exit->exception.physical_address;
        if (Memory::IsRam(pa))
        {
            uint64_t pstate = 0;
            if (!Check(hv_vcpu_get_reg(native.id, HV_REG_CPSR, &pstate), "protected write PSTATE")) return false;
            if (write && ((pstate >> 2) & 3) == 1)
            {
                if (reg != 31 && !Check(hv_vcpu_get_reg(native.id, static_cast<hv_reg_t>(reg), &value), "protected write source"))
                    return false;
                if (Rkp::WritePageDirectory(pa, value, size) || Rkp::WriteInstruction(pa, value, size)) return AdvancePc(native);
            }
            uint64_t caller = 0;
            hv_vcpu_get_reg(native.id, HV_REG_LR, &caller);
            LOG_WARN(Log::Category::Machine, "hvf: protected RAM access caller=0x%llx value=0x%llx", caller, value);
            return FailExit(native, "guest access violates RAM permissions");
        }
        if (write)
        {
            if (reg != 31 && !Check(hv_vcpu_get_reg(native.id, static_cast<hv_reg_t>(reg), &value), "MMIO source")) return false;
            const Types::U64 started = mach_absolute_time();
            Mmio::Write(pa, value, size, status);
            ExitStats::RecordRegion(region, TicksToNanos(mach_absolute_time() - started), locked);
        }
        else
        {
            const Types::U64 started = mach_absolute_time();
            value = Mmio::Read(pa, size, status);
            ExitStats::RecordRegion(region, TicksToNanos(mach_absolute_time() - started), locked);
            if ((syndrome & (1ULL << 21)) && width < 8)
                value = static_cast<uint64_t>(static_cast<int64_t>(value << (64 - width * 8)) >> (64 - width * 8));
            if (!(syndrome & (1ULL << 15))) value &= 0xffffffffULL;
            if (reg != 31 && !Check(hv_vcpu_set_reg(native.id, static_cast<hv_reg_t>(reg), value), "MMIO result")) return false;
        }
        if (!Types::IsOk(status)) return FailExit(native, "unhandled MMIO");
        return AdvancePc(native);
    }
    if (ec == 0x17 || ec == 0x16)
    {
        ++gMonitorExits;
        auto& core = Machine::CoreAt(index);
        const bool secureWorld = ec == 0x17 && Machine::ActiveConfig().bootChain && WorldSwitch::WorldOf(index) != WorldSwitch::World::Off;
        uint64_t requested = 0;
        if (!Check(hv_vcpu_get_reg(native.id, HV_REG_X0, &requested), "monitor function")) return false;
        const unsigned synced = !secureWorld && (requested == Rkp::FUNCTION_ID || requested == Kdp::FUNCTION_ID) ? MONITOR_ARGUMENT_REGISTERS : 31;
        if (!SyncServiceRegisters(native, core, false, synced)) return false;
        if (secureWorld)
        {
            uint64_t pstate = 0;
            if (!Check(hv_vcpu_get_reg(native.id, HV_REG_CPSR, &pstate), "non-secure pstate")) return false;
            WorldSwitch::NonSecureRegs regs = {};
            for (unsigned i = 0; i < 31; ++i) regs.x[i] = core.x[i];
            regs.pc = core.pc;
            regs.cpsr = pstate;
            const Types::Status serviced = WorldSwitch::ServiceSmc(index, regs, syndrome, SECURE_MONITOR_STEP_BUDGET);
            if (!Types::IsOk(serviced))
            {
                LOG_ERROR(Log::Category::Machine, "hvf: secure monitor did not return for SMC 0x%08x pc=0x%llx (%s)",
                          static_cast<Types::U32>(core.x[0]), static_cast<unsigned long long>(core.pc), Types::StatusName(serviced));
                return false;
            }
            for (unsigned i = 0; i < 31; ++i) core.x[i] = regs.x[i];
            if (!SyncServiceRegisters(native, core, true)) return false;
            if (!Check(hv_vcpu_set_reg(native.id, HV_REG_PC, regs.pc), "non-secure return pc") ||
                !Check(hv_vcpu_set_reg(native.id, HV_REG_CPSR, regs.cpsr), "non-secure return pstate")) return false;
            gWake.notify_all();
            return true;
        }
        const auto function = static_cast<Types::U32>(core.x[0]);
        const bool commanded = function == Rkp::FUNCTION_ID || function == Kdp::FUNCTION_ID;
        RecordMonitorCall(function, commanded ? core.x[1] : 0);
        if (function == Rkp::FUNCTION_ID || function == Kdp::FUNCTION_ID)
        {
            Mmu::Context context = {};
            if (!Check(hv_vcpu_get_sys_reg(native.id, HV_SYS_REG_TTBR0_EL1, &context.ttbr0), "monitor TTBR0") ||
                !Check(hv_vcpu_get_sys_reg(native.id, HV_SYS_REG_TTBR1_EL1, &context.ttbr1), "monitor TTBR1") ||
                !Check(hv_vcpu_get_sys_reg(native.id, HV_SYS_REG_TCR_EL1, &context.tcr), "monitor TCR") ||
                !Check(hv_vcpu_get_sys_reg(native.id, HV_SYS_REG_MAIR_EL1, &context.mair), "monitor MAIR") ||
                !Check(hv_vcpu_get_sys_reg(native.id, HV_SYS_REG_SCTLR_EL1, &context.sctlr), "monitor SCTLR")) return false;
            context.enabled = (context.sctlr & 1) != 0;
            context.asid = static_cast<Types::U16>(((context.tcr & (1ULL << 22)) ? context.ttbr1 : context.ttbr0) >> 48);
            Mmu::SetMonitorContext(index, context);
        }
        if (!Psci::Service(core) && !Scm::Service(core))
        {
            if (gUnsupportedMonitorCalls < 16)
            {
                ++gUnsupportedMonitorCalls;
                LOG_WARN(Log::Category::Machine, "hvf: unsupported monitor call 0x%08x pc=0x%llx args=0x%llx,0x%llx,0x%llx",
                         function, static_cast<unsigned long long>(core.pc), static_cast<unsigned long long>(core.x[1]),
                         static_cast<unsigned long long>(core.x[2]), static_cast<unsigned long long>(core.x[3]));
            }
            core.x[0] = ~Types::U64(0);
        }
        if ((function == Rkp::FUNCTION_ID || function == Kdp::FUNCTION_ID) && core.x[0] && gFailedMonitorCalls < 16)
        {
            ++gFailedMonitorCalls;
            LOG_WARN(Log::Category::Machine, "hvf: monitor failure function=0x%x result=0x%llx command=0x%llx args=0x%llx,0x%llx,0x%llx",
                     function, core.x[0], core.x[1], core.x[2], core.x[3], core.x[4]);
        }
        if (Machine::ActiveConfig().interpretArm32 && function == Rkp::FUNCTION_ID && core.x[1] == Rkp::START && !core.x[0])
        {
            gKernelOffset = core.x[3];
            gReturnsReady = true;
            if (UsesArm32(index) && !Arm32Hvf::ConfigureReturns(native.id, gKernelOffset)) return FailExit(native, Arm32Hvf::LastError());
        }
        if (!SyncServiceRegisters(native, core, true, synced)) return false;
        if (function == Psci::FN_SYSTEM_OFF || function == Psci::FN_SYSTEM_RESET) Hvf::RequestStop();
        gWake.notify_all();
        // SMC traps at the instruction; HVC reports the address following it.
        return ec == 0x16 || AdvancePc(native);
    }
    if (ec == 0x18)
    {
        ++gSysExits;
        const auto encoding = SysReg::PackEncoding((syndrome >> 20) & 3, (syndrome >> 14) & 7,
                                                   (syndrome >> 10) & 15, (syndrome >> 1) & 15, (syndrome >> 17) & 7);
        const unsigned reg = (syndrome >> 5) & 31;
        const bool read = (syndrome & 1) != 0;
        uint64_t value = 0;
        auto& core = Machine::CoreAt(index);
        if (!SyncServiceRegisters(native, core, false)) return false;
        Types::Status status = Types::Status::Ok;
        if (UsesArm32(index))
        {
            value = read || reg == 31 ? 0 : core.x[reg];
            if (Arm32Hvf::DebugRegister(native.id, encoding, read, value))
            {
                if (Arm32Hvf::LastError()[0]) return FailExit(native, Arm32Hvf::LastError());
                if (read && reg != 31 && !Check(hv_vcpu_set_reg(native.id, static_cast<hv_reg_t>(reg), value), "guest debug read"))
                    return false;
                return AdvancePc(native);
            }
        }
        else if (DebugBridge::IsDebugActive())
        {
            value = read || reg == 31 ? 0 : core.x[reg];
            if (DebugBridge::VirtualizeGuestDebugSysReg(index, encoding, read, value))
            {
                if (read && reg != 31 && !Check(hv_vcpu_set_reg(native.id, static_cast<hv_reg_t>(reg), value), "guest debug shadow read"))
                    return false;
                return AdvancePc(native);
            }
        }
        // Architectural registers that HVF exposes are authoritative. The software register file
        // is used only for trapped board-specific registers, never to shadow active MMU state.
        if (read)
        {
            if (hv_vcpu_get_sys_reg(native.id, static_cast<hv_sys_reg_t>(encoding), &value) != HV_SUCCESS)
                value = SysReg::Read(core, encoding, status);
            if (reg != 31 && !Check(hv_vcpu_set_reg(native.id, static_cast<hv_reg_t>(reg), value), "MRS result")) return false;
        }
        else
        {
            value = reg == 31 ? 0 : core.x[reg];
            if (hv_vcpu_set_sys_reg(native.id, static_cast<hv_sys_reg_t>(encoding), value) != HV_SUCCESS)
                SysReg::Write(core, encoding, value, status);
        }
        if (!Types::IsOk(status)) return FailExit(native, "unsupported trapped system register");
        return AdvancePc(native);
    }
    if (ec == 1)
    {
        ++gWaitExits;
        return AdvancePc(native);
    }
    return FailExit(native, "unsupported guest exception");
}

static bool IsNativeReturn(NativeCore& native, Types::U32 index)
{
    if (!UsesArm32(index) || native.exit->reason != HV_EXIT_REASON_EXCEPTION) return false;
    if ((native.exit->exception.syndrome >> 26) != 0x30) return false;
    Types::U64 pc = 0;
    if (hv_vcpu_get_reg(native.id, HV_REG_PC, &pc) != HV_SUCCESS) return false;
    return Arm32Hvf::IsReturnAddress(pc) && !Arm32Hvf::WillInterpret(native.id);
}

static bool StartCore(NativeCore& native, Types::U32 index)
{
    auto& core = Machine::CoreAt(index);
    const bool el2Launch = Machine::ActiveConfig().bootChain;
    if (!SyncServiceRegisters(native, core, true)) return false;
    if (!Check(hv_vcpu_set_reg(native.id, HV_REG_PC, core.pc), "boot PC")) return false;
    if (!Check(hv_vcpu_set_reg(native.id, HV_REG_CPSR, el2Launch ? 0x3c9 : 0x3c5), el2Launch ? "boot EL2h" : "boot EL1h")) return false;
    if (!el2Launch && !Check(hv_vcpu_set_sys_reg(native.id, HV_SYS_REG_SCTLR_EL1, 0x30d00800), "boot SCTLR")) return false;
    if (!el2Launch && !Check(hv_vcpu_set_sys_reg(native.id, HV_SYS_REG_CPACR_EL1, 0x300000), "boot FP enable")) return false;
    if (!Check(hv_vcpu_set_vtimer_offset(native.id, gCounterOrigin), "virtual counter origin")) return false;
    core.exitRequest = 0;
    native.started = true;
    return true;
}

static void CaptureCore(NativeCore& native, Types::U32 index)
{
    CoreImage& image = gImages[index];
    image = {};
    if (!native.created) return;
    for (Types::U32 reg = 0; reg < SNAPSHOT_REG_COUNT; ++reg) hv_vcpu_get_reg(native.id, SNAPSHOT_REGS[reg], &image.regs[reg]);
    for (Types::U32 reg = 0; reg < SIMD_REG_COUNT; ++reg)
    {
        hv_simd_fp_uchar16_t value = {};
        hv_vcpu_get_simd_fp_reg(native.id, static_cast<hv_simd_fp_reg_t>(HV_SIMD_FP_REG_Q0 + reg), &value);
        std::memcpy(image.simd[reg], &value, sizeof(image.simd[reg]));
    }
    for (Types::U32 reg = 0; reg < SNAPSHOT_SYS_REG_COUNT; ++reg)
        image.sysValid[reg] = hv_vcpu_get_sys_reg(native.id, SNAPSHOT_SYS_REGS[reg], &image.sysRegs[reg]) == HV_SUCCESS;
    for (Types::U32 reg = 0; reg < SNAPSHOT_ICC_REG_COUNT; ++reg)
        image.iccValid[reg] = hv_gic_get_icc_reg(native.id, SNAPSHOT_ICC_REGS[reg], &image.icc[reg]) == HV_SUCCESS;
    hv_vcpu_get_vtimer_mask(native.id, &image.vtimerMasked);
    image.started = native.started;
    if (UsesArm32(index)) Arm32Hvf::CaptureThread(image.arm32);
    image.captured = true;
}

static bool ApplyCore(NativeCore& native, Types::U32 index)
{
    const CoreImage& image = gImages[index];
    Types::U32 refused = 0;
    if (!image.captured) return true;
    for (Types::U32 reg = 0; reg < SNAPSHOT_SYS_REG_COUNT; ++reg)
        if (image.sysValid[reg] && hv_vcpu_set_sys_reg(native.id, SNAPSHOT_SYS_REGS[reg], image.sysRegs[reg]) != HV_SUCCESS) ++refused;
    for (Types::U32 reg = 0; reg < SNAPSHOT_REG_COUNT; ++reg)
        if (!Check(hv_vcpu_set_reg(native.id, SNAPSHOT_REGS[reg], image.regs[reg]), "restore register")) return false;
    for (Types::U32 reg = 0; reg < SIMD_REG_COUNT; ++reg)
    {
        hv_simd_fp_uchar16_t value = {};
        std::memcpy(&value, image.simd[reg], sizeof(image.simd[reg]));
        if (!Check(hv_vcpu_set_simd_fp_reg(native.id, static_cast<hv_simd_fp_reg_t>(HV_SIMD_FP_REG_Q0 + reg), value), "restore SIMD register"))
            return false;
    }
    for (Types::U32 reg = 0; reg < SNAPSHOT_ICC_REG_COUNT; ++reg)
        if (image.iccValid[reg] && hv_gic_set_icc_reg(native.id, SNAPSHOT_ICC_REGS[reg], image.icc[reg]) != HV_SUCCESS) ++refused;
    if (!Check(hv_vcpu_set_vtimer_offset(native.id, gCounterOrigin), "restore virtual counter origin") ||
        !Check(hv_vcpu_set_vtimer_mask(native.id, image.vtimerMasked), "restore virtual timer mask")) return false;
    if (UsesArm32(index)) Arm32Hvf::RestoreThread(image.arm32);
    native.started = image.started;
    if (refused) LOG_INFO(Log::Category::Machine, "hvf: core %u kept %u registers the host refused to restore", index, refused);
    return true;
}

static bool RestoreCore(NativeCore& native, Types::U32 index)
{
    if (!gGicRestored)
    {
        if (!gGicImage.empty() && !Check(hv_gic_set_state(gGicImage.data(), gGicImage.size()), "restore GIC state")) return false;
        // Sync every shared SPI line level (both HIGH and LOW) so hv_gic input levels
        // match Irq's edge-dedup cache before workers resume (handles cold load and live rewind).
        const Types::U32 lineCount = Irq::LineCount();
        for (Types::U32 line = 1; line <= lineCount; ++line)
        {
            if (Irq::CoreIndexOf(line) != Irq::SHARED_CORE) continue;
            const Types::U32 intid = Irq::InterruptIdOf(line);
            if (intid < 32) continue;
            if (!Check(hv_gic_set_spi(intid, Irq::CurrentLevel(line)), "sync restored device SPI")) return false;
        }
        gGicRestored = true;
        AdbPipe::PauseWorker(false);
    }
    native.restored = true;
    return ApplyCore(native, index);
}

static void ParkCore(NativeCore& native, Types::U32 index, std::unique_lock<std::mutex>& lock)
{
    CaptureCore(native, index);
    DebugBridge::CaptureCoreStateOnVcpu(native.id, gParkedDebugState[index]);
    ++gParkedCores;
    gWake.notify_all();
    gWake.wait(lock, []() { return (!gPauseRequested.load() && gDebugPauseCount.load() == 0u) || gStop.load(); });
    if (gParkedDebugState[index].dirty)
    {
        DebugBridge::ApplyCoreStateOnVcpu(native.id, gParkedDebugState[index]);
        gParkedDebugState[index].dirty = false;
    }
    --gParkedCores;
}

static bool SaveBackend(Snapshot::Writer& writer)
{
    if (!writer.WriteU64(SNAPSHOT_MAGIC) || !writer.WriteU32(SNAPSHOT_VERSION) || !writer.WriteU32(gCount) ||
        !writer.WriteU64(sizeof(CoreImage)) || !writer.WriteU64(gSavedCounter) || !writer.WriteU64(gKernelOffset) ||
        !writer.WriteU32(gReturnsReady ? 1u : 0u))
        return false;
    for (Types::U32 index = 0; index < gCount; ++index)
        if (!writer.WriteBytes(&gImages[index], sizeof(CoreImage))) return false;
    if (!writer.WriteU64(gGicImage.size()) || !writer.WriteBytes(gGicImage.data(), gGicImage.size())) return false;
    if (!writer.WriteU64(gReadOnlyPages.size())) return false;
    for (const Types::U64 page : gReadOnlyPages)
        if (!writer.WriteU64(page)) return false;
    return true;
}

static bool LoadBackend(Snapshot::Reader& reader)
{
    Types::U64 magic = 0, imageBytes = 0, gicBytes = 0, pages = 0;
    Types::U32 version = 0, count = 0, returnsReady = 0;
    if (!reader.ReadU64(magic) || !reader.ReadU32(version) || !reader.ReadU32(count) || !reader.ReadU64(imageBytes) ||
        !reader.ReadU64(gSavedCounter) || !reader.ReadU64(gKernelOffset) || !reader.ReadU32(returnsReady))
        return false;
    if (magic != SNAPSHOT_MAGIC || version != SNAPSHOT_VERSION || count != gCount || imageBytes != sizeof(CoreImage)) return false;
    for (Types::U32 index = 0; index < gCount; ++index)
        if (!reader.ReadBytes(&gImages[index], sizeof(CoreImage))) return false;
    if (!reader.ReadU64(gicBytes)) return false;
    gGicImage.resize(gicBytes);
    if (!reader.ReadBytes(gGicImage.data(), gicBytes) || !reader.ReadU64(pages)) return false;
    gReadOnlyPages.clear();
    for (Types::U64 index = 0; index < pages; ++index)
    {
        Types::U64 page = 0;
        if (!reader.ReadU64(page) || !Memory::IsRam(page)) return false;
        if (gRamMapped && !Check(hv_vm_protect(page, GUEST_PAGE_BYTES, HV_MEMORY_READ | HV_MEMORY_EXEC), "restore RKP protection"))
            return false;
        gReadOnlyPages.insert(page);
    }
    gReturnsReady = returnsReady != 0;
    gRestorePending = true;
    gGicRestored = false;
    return true;
}

static bool CaptureGic()
{
    gGicImage.clear();
    hv_gic_state_t state = hv_gic_state_create();
    if (!state)
    {
        LOG_ERROR(Log::Category::Machine, "hvf: the GIC state could not be captured");
        return false;
    }
    size_t bytes = 0;
    bool ok = hv_gic_state_get_size(state, &bytes) == HV_SUCCESS;
    if (ok)
    {
        gGicImage.resize(bytes);
        ok = hv_gic_state_get_data(state, gGicImage.data()) == HV_SUCCESS;
    }
    os_release(state);
    if (!ok) LOG_ERROR(Log::Category::Machine, "hvf: the GIC state could not be serialised");
    return ok;
}

static void WakeDeviceLoop()
{
    {
        std::lock_guard<std::mutex> lock(gServiceMutex);
        gServicePending = true;
    }
    gServiceWake.notify_one();
}

static void WaitForService()
{
    std::unique_lock<std::mutex> lock(gServiceMutex);
    gServiceWake.wait_for(lock, std::chrono::milliseconds(SERVICE_INTERVAL_MS), []() { return gServicePending; });
    gServicePending = false;
}

static Types::U32 CreatedCores()
{
    Types::U32 created = 0;
    for (Types::U32 i = 0; i < gCount; ++i) created += gCores[i].created ? 1u : 0u;
    return created;
}

static bool AnyCoreHasActiveVirtualInterrupt()
{
    for (Types::U32 i = 0; i < gCount; ++i)
    {
        if (!gImages[i].captured) continue;
        // SNAPSHOT_ICC_REGS[2] = AP0R0_EL1, SNAPSHOT_ICC_REGS[3] = AP1R0_EL1
        if ((gImages[i].iccValid[2] && gImages[i].icc[2] != 0) ||
            (gImages[i].iccValid[3] && gImages[i].icc[3] != 0))
            return true;
    }
    return false;
}

static void TakeSnapshot(std::unique_lock<std::mutex>& lock)
{
    char path[SNAPSHOT_PATH_CAPACITY];
    {
        std::lock_guard<std::mutex> request(gRequestMutex);
        std::memcpy(path, gSnapshotRequestPath, sizeof(path));
        gSnapshotRequested.store(false);
    }
    const Types::U64 started = Clock::HostNanos();
    // Apple HVF's hv_gic_set_state() does not restore EmulatedVgic's per-vCPU active-IRQ stack,
    // so parking a vCPU mid-ISR (ICC_AP{0,1}R0_EL1 != 0) traps on ICC_EOIR1_EL1 after restore.
    // Retry parking after a brief 1 ms release whenever any core happened to pause mid-ISR.
    for (Types::U32 attempt = 0; attempt < 24 && !gStop.load(); ++attempt)
    {
        gPauseRequested.store(true);
        while (!gStop.load() && gParkedCores < CreatedCores())
        {
            for (Types::U32 i = 0; i < gCount; ++i)
                if (gCores[i].running) hv_vcpus_exit(&gCores[i].id, 1);
            gWake.wait_for(lock, std::chrono::milliseconds(5));
        }
        if (gStop.load() || !AnyCoreHasActiveVirtualInterrupt()) break;
        if (attempt == 0)
            LOG_INFO(Log::Category::Machine, "hvf: snapshot waiting for active virtual IRQ to finish EOIR before capture");
        gPauseRequested.store(false);
        gWake.notify_all();
        gWake.wait_for(lock, std::chrono::milliseconds(1));
    }
    const Types::U64 paused = Clock::HostNanos();
    // Quiesce all async device workers after vCPUs park and BEFORE capturing GIC/IRQ/RAM/disk
    // so in-flight UFS/GPU/video/AdbPipe completions cannot mutate RAM or assert IRQs mid-snapshot.
    AdbPipe::PauseWorker(true);
    Ufs::Drain();
    Gpu::Drain();
    IrisCodec::Drain();
    Video::Poll(); // posts the replies that are ready to guest RAM and raises the line, before either is saved
    gSavedCounter = Hvf::VirtualCounter();
    if (!gStop.load() && CaptureGic())
    {
        Snapshot::SaveOptions options = {};
        options.path = path;
        options.bindDisk = true;
        const Types::Status status = Snapshot::Save(options);
        if (Types::IsOk(status))
        {
            Hvf::SetLastSnapshotPath(path);
            LOG_INFO(Log::Category::Machine, "hvf: snapshot %s written: pause %llu ms, save %llu ms, %llu bytes, %llu RAM pages", path,
                     static_cast<unsigned long long>((paused - started) / 1000000), static_cast<unsigned long long>(Snapshot::LastSaveNanos() / 1000000),
                     static_cast<unsigned long long>(Snapshot::LastInfo().fileBytes),
                     static_cast<unsigned long long>(Snapshot::LastInfo().ramPagesStored));
            Log::Flush(); // The launcher waits for this line, and Info lines otherwise stay in this thread's buffer.
        }
        else
            LOG_ERROR(Log::Category::Machine, "hvf: snapshot %s refused: %s", path, Snapshot::LastError());
    }
    AdbPipe::PauseWorker(false);
    gPauseRequested.store(false);
    gWake.notify_all();
}

static bool RestoreClonedFile(const char* sourcePath, const char* destinationPath)
{
    if (!sourcePath || !destinationPath || access(sourcePath, F_OK) != 0) return true;
    char tmpPath[SNAPSHOT_PATH_CAPACITY + 96];
    std::snprintf(tmpPath, sizeof(tmpPath), "%s.rewind.tmp", destinationPath);
    if (!Types::IsOk(Snapshot::CloneFile(sourcePath, tmpPath, Snapshot::CloneFor::Slot)))
    {
        unlink(tmpPath);
        return false;
    }
    if (std::rename(tmpPath, destinationPath) != 0)
    {
        unlink(tmpPath);
        return false;
    }
    return true;
}

static bool RestoreSidecar(const char* rewindPath, const char* diskPath, const char* suffix)
{
    char srcPrimary[SNAPSHOT_PATH_CAPACITY + 64];
    char srcAlt[SNAPSHOT_PATH_CAPACITY + 64];
    char dst[SNAPSHOT_PATH_CAPACITY + 64];
    std::snprintf(srcPrimary, sizeof(srcPrimary), "%s.disk%s", rewindPath, suffix);
    std::snprintf(srcAlt, sizeof(srcAlt), "%s%s", rewindPath, suffix);
    std::snprintf(dst, sizeof(dst), "%s%s", diskPath, suffix);

    if (access(srcPrimary, F_OK) == 0) return RestoreClonedFile(srcPrimary, dst);
    if (access(srcAlt, F_OK) == 0) return RestoreClonedFile(srcAlt, dst);
    return true;
}

bool Hvf::UnmapRam()
{
    if (!gVm || !gRamMapped) return true;
    bool ok = true;
    for (Types::U32 bank = 0; bank < Memory::BankCount(); ++bank)
    {
        Types::U64 base = 0, size = 0;
        Memory::BankAt(bank, base, size);
        if (hv_vm_unmap(base, size) != HV_SUCCESS)
        {
            LOG_ERROR(Log::Category::Machine, "hvf: failed to unmap RAM bank %u (0x%llx, %llu bytes)",
                      bank, static_cast<unsigned long long>(base), static_cast<unsigned long long>(size));
            ok = false;
        }
    }
    gRamMapped = false;
    return ok;
}

bool Hvf::RemapRam()
{
    if (!gVm) return false;
    if (gRamMapped) return true;
    for (Types::U32 bank = 0; bank < Memory::BankCount(); ++bank)
    {
        Types::U64 base = 0, size = 0;
        Memory::BankAt(bank, base, size);
        if (!Check(hv_vm_map(Memory::HostPointer(base), base, size, HV_MEMORY_READ | HV_MEMORY_WRITE | HV_MEMORY_EXEC), "remap RAM"))
            return false;
    }
    gRamMapped = true;
    for (const Types::U64 page : gReadOnlyPages)
    {
        if (!Check(hv_vm_protect(page, GUEST_PAGE_BYTES, HV_MEMORY_READ | HV_MEMORY_EXEC), "re-apply RKP protection"))
            return false;
    }
    return true;
}

static void PerformRewind(std::unique_lock<std::mutex>& lock)
{
    char path[SNAPSHOT_PATH_CAPACITY];
    {
        std::lock_guard<std::mutex> request(gRequestMutex);
        std::memcpy(path, gRewindRequestPath, sizeof(path));
        gRewindRequested.store(false, std::memory_order_release);
    }

    const Types::U64 started = Clock::HostNanos();

    // 1. Park all vCPUs.
    gPauseRequested.store(true);
    while (!gStop.load() && gParkedCores < CreatedCores())
    {
        for (Types::U32 i = 0; i < gCount; ++i)
            if (gCores[i].running) hv_vcpus_exit(&gCores[i].id, 1);
        gWake.wait_for(lock, std::chrono::milliseconds(5));
    }

    if (gStop.load())
    {
        gPauseRequested.store(false);
        gWake.notify_all();
        return;
    }

    // 2. Stop/drain all async device workers. Release gDeviceMutex while joining workers
    //    (e.g. Mdss::EngineLoop acquires gDeviceMutex); gPauseRequested keeps vCPUs parked.
    lock.unlock();
    AdbPipe::PauseWorker(true);
    Ufs::Drain();
    Ufs::StopWorker();
    Video::StopWorker();
    Mdss::StopEngine();
    Gpu::StopWorker();
    // Release all Metal buffers/textures (newBufferWithBytesNoCopy pins the pre-rewind Mach VM
    // object; MAP_FIXED below replaces bank.host with new pages, which would otherwise alias
    // stale pre-rewind physical pages and corrupt rendering).
    GpuMetal::ReleaseGuestResources();
    // Pause HostDisplay compositor & luminance polling while guest RAM and MDSS state are swapped.
    ResetGate::Close();
    lock.lock();

    bool ok = true;
    std::string failReason;

    // 3. Unmap guest RAM from HVF stage-2 before MAP_FIXED file remapping.
    if (!Hvf::UnmapRam())
    {
        ok = false;
        failReason = "failed to unmap guest RAM from HVF";
    }

    // 4. Restore disk & sidecars via APFS clone + atomic rename, then reopen.
    bool clonedDisk = false;
    if (ok && Ufs::BackingAttached())
    {
        const std::string diskPath = Ufs::BackingPath() ? std::string(Ufs::BackingPath()) : std::string();
        char diskCloneSrc[SNAPSHOT_PATH_CAPACITY + 32];
        std::snprintf(diskCloneSrc, sizeof(diskCloneSrc), "%s.disk", path);

        if (!diskPath.empty() && access(diskCloneSrc, F_OK) == 0)
        {
            if (!RestoreClonedFile(diskCloneSrc, diskPath.c_str()))
            {
                ok = false;
                failReason = "failed to clone snapshot disk over backing image";
            }
            if (ok && !RestoreSidecar(path, diskPath.c_str(), ".k250a"))
            {
                ok = false;
                failReason = "failed to clone .k250a sidecar";
            }
            if (ok && !RestoreSidecar(path, diskPath.c_str(), ".hwvault"))
            {
                ok = false;
                failReason = "failed to clone .hwvault sidecar";
            }
            if (ok && !RestoreSidecar(path, diskPath.c_str(), EfsOverlay::SUFFIX))
            {
                ok = false;
                failReason = "failed to clone .efs-overlay sidecar";
            }
            if (ok)
            {
                EfsOverlay::SetProvisioning(false);
                if (!Types::IsOk(Ufs::ReopenBackingDisk()))
                {
                    ok = false;
                    failReason = "failed to reopen UFS backing disk";
                }
            }
            if (ok)
            {
                const bool diskReadOnly = Machine::ActiveConfig().diskReadOnly;
                if (!K250a::Attach(diskPath.c_str(), diskReadOnly))
                {
                    ok = false;
                    failReason = "failed to reload k250a sidecar";
                }
                else if (!HwVault::Attach(diskPath.c_str(), diskReadOnly))
                {
                    ok = false;
                    failReason = "failed to reload hwvault sidecar";
                }
            }
            if (ok) clonedDisk = true;
        }
    }

    // 5. Load snapshot (maps <path>.ram via MAP_PRIVATE|MAP_FIXED and restores all device/vCPU/GIC state).
    //    When we just APFS-cloned <path>.disk over diskPath, skip redundant HashDisk() sampling (~1 s on USB SSD).
    if (ok)
    {
        Snapshot::LoadOptions options = {};
        options.path = path;
        options.diskPath = Ufs::BackingAttached() ? Ufs::BackingPath() : nullptr;
        options.allowIncomplete = true;
        options.ignoreDisk = clonedDisk;

        const Types::Status loaded = Snapshot::Load(options);
        if (!Types::IsOk(loaded))
        {
            ok = false;
            failReason = Snapshot::LastError() && Snapshot::LastError()[0] ? Snapshot::LastError() : Types::StatusName(loaded);
        }
    }

    // 6. Remap guest RAM into HVF and re-apply RKP read-only page protections.
    if (!Hvf::RemapRam())
    {
        ok = false;
        if (failReason.empty()) failReason = gError[0] ? gError : "failed to remap guest RAM into HVF";
    }

    // 7. Reset restore markers & virtual counter origin.
    if (ok)
    {
        gRestorePending = true;
        gGicRestored = false;
        for (Types::U32 i = 0; i < gCount; ++i)
        {
            gCores[i].restored = false;
            gParkedDebugState[i].dirty = false;
        }
        gCounterOrigin = mach_absolute_time() - gSavedCounter;
        PropArea::InvalidateCache();
        Hvf::SetLastSnapshotPath(path);
    }

    // 8. Re-open display reset gate, restart device workers, and unpark vCPUs.
    ResetGate::Open();
    Gpu::StartWorker(gDeviceMutex, WakeDeviceLoop);
    Mdss::StartEngine(gDeviceMutex);
    Ufs::StartWorker();
    Video::StartWorker(WakeDeviceLoop);
    if (!ok || CreatedCores() == 0) AdbPipe::PauseWorker(false);

    const Types::U64 elapsedMs = (Clock::HostNanos() - started) / 1000000ULL;
    if (ok)
    {
        gLastRewindMs.store(elapsedMs, std::memory_order_release);
        LOG_INFO(Log::Category::Machine, "hvf: rewind %s ok (%llu ms)", path,
                 static_cast<unsigned long long>(elapsedMs));
    }
    else
    {
        LOG_ERROR(Log::Category::Machine, "hvf: rewind %s refused: %s", path,
                  !failReason.empty() ? failReason.c_str() : "unknown error");
    }

    gPauseRequested.store(false);
    gWake.notify_all();

    {
        std::lock_guard<std::mutex> done(gRewindDoneMutex);
        gRewindLastOk = ok;
        std::snprintf(gRewindLastError, sizeof(gRewindLastError), "%s",
                      ok ? "" : (!failReason.empty() ? failReason.c_str() : "unknown error"));
        ++gRewindGeneration;
    }
    gRewindDoneWake.notify_all();
}

void Hvf::RegisterSnapshot()
{
    Snapshot::RegisterModule(Snapshot::Module::Hvf, SNAPSHOT_VERSION, Snapshot::VARIABLE_SIZE, SaveBackend, LoadBackend);
}

bool Hvf::RequestSnapshot(const char* path, bool)
{
    if (!path || !path[0] || std::strlen(path) >= SNAPSHOT_PATH_CAPACITY) return false;
    std::lock_guard<std::mutex> request(gRequestMutex);
    std::snprintf(gSnapshotRequestPath, sizeof(gSnapshotRequestPath), "%s", path);
    gSnapshotRequested.store(true);
    WakeDeviceLoop();
    return true;
}

bool Hvf::RequestRewind(const char* path)
{
    if (!gVm) return false;
    std::lock_guard<std::mutex> request(gRequestMutex);
    const char* target = (path && path[0]) ? path : gLastSnapshotPath;
    if (!target || !target[0] || std::strlen(target) >= SNAPSHOT_PATH_CAPACITY) return false;
    std::snprintf(gRewindRequestPath, sizeof(gRewindRequestPath), "%s", target);
    gRewindRequested.store(true, std::memory_order_release);
    WakeDeviceLoop();
    return true;
}

bool Hvf::RewindAndWait(const char* path, Types::U64& elapsedMs, char* errorOut, Types::U64 errorCap)
{
    elapsedMs = 0;
    if (errorOut && errorCap > 0) errorOut[0] = 0;

    Types::U64 before = 0;
    {
        std::lock_guard<std::mutex> done(gRewindDoneMutex);
        before = gRewindGeneration;
    }

    if (!RequestRewind(path))
    {
        if (errorOut && errorCap > 0)
            std::snprintf(errorOut, static_cast<size_t>(errorCap), "%s",
                          (path && path[0]) ? "rewind needs the hvf backend and a shorter path"
                                            : "rewind needs the hvf backend and a previously loaded or saved snapshot");
        return false;
    }

    std::unique_lock<std::mutex> done(gRewindDoneMutex);
    const bool finished = gRewindDoneWake.wait_for(done, std::chrono::seconds(30),
                                                   [&]() { return gRewindGeneration != before || gStop.load(); });
    if (!finished || gRewindGeneration == before)
    {
        if (errorOut && errorCap > 0)
            std::snprintf(errorOut, static_cast<size_t>(errorCap), "%s", "rewind timed out or vm stopped");
        return false;
    }

    elapsedMs = gLastRewindMs.load(std::memory_order_acquire);
    if (!gRewindLastOk)
    {
        if (errorOut && errorCap > 0)
            std::snprintf(errorOut, static_cast<size_t>(errorCap), "%s",
                          gRewindLastError[0] ? gRewindLastError : "rewind failed");
        return false;
    }
    return true;
}

void Hvf::SetLastSnapshotPath(const char* path)
{
    std::lock_guard<std::mutex> request(gRequestMutex);
    if (!path || !path[0] || std::strlen(path) >= SNAPSHOT_PATH_CAPACITY)
    {
        gLastSnapshotPath[0] = 0;
        return;
    }
    std::snprintf(gLastSnapshotPath, sizeof(gLastSnapshotPath), "%s", path);
}

const char* Hvf::LastSnapshotPath()
{
    return gLastSnapshotPath;
}

Types::U64 Hvf::LastRewindMs()
{
    return gLastRewindMs.load(std::memory_order_acquire);
}

static constexpr Types::U64 SM8550_MIDR_A510_R1P1 = 0x411FD461ULL;
static constexpr Types::U64 SM8550_MIDR_A715_R1P0 = 0x411FD4D0ULL;
static constexpr Types::U64 SM8550_MIDR_A710_R2P0 = 0x412FD470ULL;
static constexpr Types::U64 SM8550_MIDR_X3_R1P0 = 0x411FD4E0ULL;
static constexpr Types::U64 SM8550_REVIDR = 1ULL << 25;

static constexpr Types::U32 SM8550_CORE_COUNT = 8;
// SM8550 (Kalama) core topology: cpu0-2 Cortex-A510, cpu3-4 Cortex-A715,
// cpu5-6 Cortex-A710, cpu7 Cortex-X3.
static constexpr Types::U64 SM8550_MIDR[SM8550_CORE_COUNT] =
{
    SM8550_MIDR_A510_R1P1, SM8550_MIDR_A510_R1P1, SM8550_MIDR_A510_R1P1,
    SM8550_MIDR_A715_R1P0, SM8550_MIDR_A715_R1P0,
    SM8550_MIDR_A710_R2P0, SM8550_MIDR_A710_R2P0,
    SM8550_MIDR_X3_R1P0
};

static constexpr Types::U64 ID_AA64MMFR1_AFP_MASK = Types::U64(0xF) << 44;
static constexpr Types::U64 ID_AA64PFR1_MTE_MASK = Types::U64(0xF) << 8;
static constexpr Types::U64 ID_AA64PFR1_SME_MASK = Types::U64(0xF) << 24;
static constexpr Types::U64 ID_AA64PFR1_MTE_FRAC_MASK = Types::U64(0xF) << 40;
static constexpr Types::U64 ID_AA64PFR1_MASK = ID_AA64PFR1_MTE_MASK | ID_AA64PFR1_SME_MASK | ID_AA64PFR1_MTE_FRAC_MASK;
static constexpr Types::U64 ID_AA64PFR0_SVE_MASK = Types::U64(0xF) << 32;
// HVF numbers system registers with their architectural encoding. REVIDR_EL1
// (S3_0_C0_C0_6) has no hv_vcpu_types.h enum and may be unavailable.
static constexpr hv_sys_reg_t HV_SYS_REG_REVIDR_EL1_RAW = static_cast<hv_sys_reg_t>(0xC006u);

static std::atomic<bool> gIdentityWarningLogged{false};
static std::atomic<bool> gIdentitySummaryLogged{false};

static void WarnIdentityOnce(Types::U32 coreIndex, const char* operation, const char* name, hv_return_t status)
{
    if (gIdentityWarningLogged.exchange(true)) return;
    LOG_WARN(Log::Category::Machine, "hvf: core %u could not %s %s for SM8550 identity (status=0x%x); keeping host value",
             coreIndex, operation, name, static_cast<unsigned>(status));
}

static bool SetIdentitySysReg(hv_vcpu_t vcpu, Types::U32 coreIndex, hv_sys_reg_t reg, const char* name, Types::U64 value)
{
    const hv_return_t status = hv_vcpu_set_sys_reg(vcpu, reg, value);
    if (status == HV_SUCCESS) return true;
    WarnIdentityOnce(coreIndex, "write", name, status);
    return false;
}

static bool MaskIdentitySysReg(hv_vcpu_t vcpu, Types::U32 coreIndex, hv_sys_reg_t reg, const char* name,
                               Types::U64 clearBits, Types::U64& before, Types::U64& after)
{
    before = 0;
    after = 0;
    hv_return_t status = hv_vcpu_get_sys_reg(vcpu, reg, &before);
    if (status != HV_SUCCESS)
    {
        WarnIdentityOnce(coreIndex, "read", name, status);
        return false;
    }
    after = before & ~clearBits;
    if (after == before) return true;
    status = hv_vcpu_set_sys_reg(vcpu, reg, after);
    if (status != HV_SUCCESS)
    {
        WarnIdentityOnce(coreIndex, "write", name, status);
        after = before;
        return false;
    }
    return true;
}

static void ApplySm8550CpuIdentity(hv_vcpu_t vcpu, Types::U32 coreIndex)
{
    const Types::U64 midr = SM8550_MIDR[coreIndex < SM8550_CORE_COUNT ? coreIndex : 0];
    (void)SetIdentitySysReg(vcpu, coreIndex, HV_SYS_REG_MIDR_EL1, "MIDR_EL1", midr);

    Types::U64 mmfr1Before = 0, mmfr1After = 0;
    Types::U64 pfr1Before = 0, pfr1After = 0;
    Types::U64 zfr0Before = 0, zfr0After = 0;
    Types::U64 pfr0Before = 0, pfr0After = 0;
    MaskIdentitySysReg(vcpu, coreIndex, HV_SYS_REG_ID_AA64MMFR1_EL1, "ID_AA64MMFR1_EL1.AFP",
                       ID_AA64MMFR1_AFP_MASK, mmfr1Before, mmfr1After);
    // Apple M5+ HVF advertises FEAT_MTE in ID_AA64PFR1_EL1 without enabling stage-2 tag memory,
    // causing Linux 5.15 to execute `irg` at boot and panic with Oops - Undefined instruction.
    if (!MaskIdentitySysReg(vcpu, coreIndex, HV_SYS_REG_ID_AA64PFR1_EL1, "ID_AA64PFR1_EL1.{MTE,SME,MTE_frac}",
                            ID_AA64PFR1_MASK, pfr1Before, pfr1After))
    {
        Types::U64 stepBefore = 0, stepAfter = 0;
        MaskIdentitySysReg(vcpu, coreIndex, HV_SYS_REG_ID_AA64PFR1_EL1, "ID_AA64PFR1_EL1.MTE",
                           ID_AA64PFR1_MTE_MASK, stepBefore, stepAfter);
        MaskIdentitySysReg(vcpu, coreIndex, HV_SYS_REG_ID_AA64PFR1_EL1, "ID_AA64PFR1_EL1.SME",
                           ID_AA64PFR1_SME_MASK, stepBefore, pfr1After);
    }
    MaskIdentitySysReg(vcpu, coreIndex, HV_SYS_REG_ID_AA64ZFR0_EL1, "ID_AA64ZFR0_EL1",
                       ~Types::U64(0), zfr0Before, zfr0After);
    MaskIdentitySysReg(vcpu, coreIndex, HV_SYS_REG_ID_AA64PFR0_EL1, "ID_AA64PFR0_EL1.SVE",
                       ID_AA64PFR0_SVE_MASK, pfr0Before, pfr0After);

    Types::U64 revidrBefore = 0, revidrAfter = 0;
    const hv_return_t revidrStatus = hv_vcpu_get_sys_reg(vcpu, HV_SYS_REG_REVIDR_EL1_RAW, &revidrBefore);
    if (revidrStatus == HV_SUCCESS)
    {
        revidrAfter = revidrBefore;
        if (revidrBefore != SM8550_REVIDR)
        {
            const hv_return_t writeStatus = hv_vcpu_set_sys_reg(vcpu, HV_SYS_REG_REVIDR_EL1_RAW, SM8550_REVIDR);
            if (writeStatus == HV_SUCCESS) revidrAfter = SM8550_REVIDR;
            else WarnIdentityOnce(coreIndex, "write", "REVIDR_EL1", writeStatus);
        }
    }

    if (coreIndex == 0 && !gIdentitySummaryLogged.exchange(true))
    {
        char revidrText[96];
        if (revidrStatus == HV_SUCCESS)
            std::snprintf(revidrText, sizeof(revidrText), "REVIDR_EL1 0x%016llx->0x%016llx",
                          static_cast<unsigned long long>(revidrBefore), static_cast<unsigned long long>(revidrAfter));
        else
            std::snprintf(revidrText, sizeof(revidrText), "REVIDR_EL1 unavailable (status=0x%x)",
                          static_cast<unsigned>(revidrStatus));
        LOG_INFO(Log::Category::Machine,
                 "hvf: SM8550 CPU identity core 0 MIDR_EL1=0x%08llx (cpus 0-2 A510 r1p1, 3-4 A715 r1p0, 5-6 A710 r2p0, 7 X3 r1p0); "
                 "masked ID_AA64MMFR1_EL1 0x%016llx->0x%016llx AFP[47:44], ID_AA64PFR1_EL1 0x%016llx->0x%016llx MTE[11:8]/SME[27:24]/MTE_frac[43:40], "
                 "ID_AA64ZFR0_EL1 0x%016llx->0x%016llx, ID_AA64PFR0_EL1 0x%016llx->0x%016llx SVE[35:32], %s",
                 static_cast<unsigned long long>(midr),
                 static_cast<unsigned long long>(mmfr1Before), static_cast<unsigned long long>(mmfr1After),
                 static_cast<unsigned long long>(pfr1Before), static_cast<unsigned long long>(pfr1After),
                 static_cast<unsigned long long>(zfr0Before), static_cast<unsigned long long>(zfr0After),
                 static_cast<unsigned long long>(pfr0Before), static_cast<unsigned long long>(pfr0After),
                 revidrText);
    }
}

static void RunCore(Types::U32 index)
{
    NativeCore& native = gCores[index];
    pthread_set_qos_class_self_np(index < LITTLE_CORE_COUNT ? QOS_CLASS_USER_INITIATED : QOS_CLASS_USER_INTERACTIVE, 0);
    char threadName[16];
    std::snprintf(threadName, sizeof(threadName), "vcpu-%u", index);
    pthread_setname_np(threadName);
    Mmu::PrepareThread();
    {
        std::lock_guard<std::mutex> lock(gDeviceMutex);
        if (!Check(hv_vcpu_create(&native.id, &native.exit, nullptr), "create vCPU")) return;
        native.created = true;
        native.restored = false;
        if (UsesArm32(index) && !Arm32Hvf::Enable(native.id))
        {
            FailExit(native, Arm32Hvf::LastError());
            hv_vcpu_destroy(native.id);
            native.created = false;
            return;
        }
        if (!Check(hv_vcpu_set_sys_reg(native.id, HV_SYS_REG_MPIDR_EL1, Types::U64(index) << 8), "set MPIDR"))
        {
            hv_vcpu_destroy(native.id);
            native.created = false;
            return;
        }
        ApplySm8550CpuIdentity(native.id, index);
        native.debugGen = 0;
        DebugBridge::NotifyVcpuStart(index, native.id);
    }
    std::unique_lock<std::mutex> lock(gDeviceMutex);
    while (!gStop.load())
    {
        gWake.wait(lock, []() { return !gInterpreting || gStop.load(); });
        if (gStop.load()) break;
        if (gPauseRequested.load() || gDebugPauseCount.load() > 0u)
        {
            ParkCore(native, index, lock);
            continue;
        }
        if (gRestorePending && !native.restored)
        {
            if (CreatedCores() < gCount) { gWake.wait_for(lock, std::chrono::milliseconds(1)); continue; }
            if (!RestoreCore(native, index)) break;
        }
        if (!Machine::CorePowered(index))
        {
            native.started = false;
            gWake.wait_for(lock, std::chrono::milliseconds(2));
            continue;
        }
        bool allCreated = true;
        for (Types::U32 i = 0; i < gCount; ++i) allCreated &= gCores[i].created;
        if (!allCreated) { gWake.wait_for(lock, std::chrono::milliseconds(1)); continue; }
        if (!native.started && !StartCore(native, index)) break;
        if (UsesArm32(index) && gReturnsReady &&
            !Arm32Hvf::ConfigureReturns(native.id, gKernelOffset))
        {
            FailExit(native, Arm32Hvf::LastError());
            break;
        }
        const Types::U64 wantGen = DebugBridge::DebugGeneration();
        if (native.debugGen != wantGen)
        {
            DebugBridge::SyncCoreDebug(index, native.id);
            native.debugGen = wantGen;
        }
        native.running = true;
        lock.unlock();
        bool ran = false;
        Types::U32 region = Mmio::NO_INDEX;
        ExitStats::Kind kind = ExitStats::Kind::Other;
        while (true)
        {
            ran = Check(hv_vcpu_run(native.id), "run vCPU");
            while (ran && !gStop.load() && native.exit->reason == HV_EXIT_REASON_EXCEPTION)
            {
                const Types::U64 dbgSyn = native.exit->exception.syndrome;
                const unsigned dbgEc = static_cast<unsigned>(dbgSyn >> 26);
                if (dbgEc != 0x30 && dbgEc != 0x32 && dbgEc != 0x3C) break;
                Types::U64 dbgPc = 0;
                if (hv_vcpu_get_reg(native.id, HV_REG_PC, &dbgPc) != HV_SUCCESS) break;
                bool dbgHandled = false;
                if (dbgEc == 0x30) dbgHandled = DebugBridge::DispatchBreakpoint(index, native.id, dbgPc, dbgSyn);
                else if (dbgEc == 0x32) dbgHandled = DebugBridge::DispatchSingleStep(index, native.id, dbgPc, dbgSyn);
                else if (dbgEc == 0x3C) dbgHandled = DebugBridge::DispatchBrk(index, native.id, dbgPc, dbgSyn);
                if (!dbgHandled) break;
                ++gBreakpointExits;
                if (gPauseRequested.load() || gDebugPauseCount.load() > 0u || native.debugGen != DebugBridge::DebugGeneration())
                {
                    native.exit->reason = HV_EXIT_REASON_CANCELED;
                    break;
                }
                ran = Check(hv_vcpu_run(native.id), "run vCPU");
            }
            while (ran && !gStop.load() && IsNativeReturn(native, index))
            {
                ++gFastReturnExits;
                if (!Arm32Hvf::HandleReturn(native.id, Machine::CoreAt(index)))
                {
                    FailExit(native, Arm32Hvf::LastError());
                    ran = false;
                    break;
                }
                ran = Check(hv_vcpu_run(native.id), "run vCPU");
            }
            region = Mmio::NO_INDEX;
            kind = ran ? ClassifyExit(native.exit, region) : ExitStats::Kind::Other;
            if (!ran || gStop.load() || kind != ExitStats::Kind::Mmio || !ConcurrentRegion(region)) break;
            ExitStats::RecordUnlocked(kind);
            if (!HandleExit(native, index, region, false))
            {
                ran = false;
                break;
            }
        }
        const Types::U64 lockStart = mach_absolute_time();
        lock.lock();
        const Types::U64 heldSince = mach_absolute_time();
        const Types::U64 waited = TicksToNanos(heldSince - lockStart);
        gLockWaitNanos += waited;
        ExitStats::RecordWait(kind, waited);
        native.running = false;
        gWake.notify_all();
        gWake.wait(lock, []() { return !gInterpreting || gStop.load(); });
        if (!ran || gStop.load()) break;
        const bool interpreting = UsesArm32(index) && native.exit->reason == HV_EXIT_REASON_EXCEPTION &&
                                  (native.exit->exception.syndrome >> 26) == 0x30 && Arm32Hvf::WillInterpret(native.id);
        if (interpreting && !gArm32StopTheWorld)
        {
            ++gExits;
            ++gBreakpointExits;
            lock.unlock();
            Mmu::SetThreadDeviceLock(&gDeviceMutex);
            const Types::U64 sliceStart = Clock::HostNanos();
            const bool sliceHandled = HandleArm32Slice(native, index);
            const Types::U64 sliceNanos = Clock::HostNanos() - sliceStart;
            Mmu::SetThreadDeviceLock(nullptr);
            lock.lock();
            gInterpretNanos += sliceNanos;
            if (!sliceHandled) break;
            continue;
        }
        const Types::U64 pauseStart = interpreting ? Clock::HostNanos() : 0;
        if (interpreting)
        {
            gInterpreting = true;
            for (Types::U32 other = 0; other < gCount; ++other)
                if (gCores[other].running) Check(hv_vcpus_exit(&gCores[other].id, 1), "pause native CPU for ARM32");
            gWake.wait(lock, []()
            {
                for (Types::U32 other = 0; other < gCount; ++other) if (gCores[other].running) return false;
                return true;
            });
        }
        const Types::U64 handleStart = interpreting ? Clock::HostNanos() : 0;
        if (interpreting) gPauseWaitNanos += handleStart - pauseStart;
        const bool handled = HandleExit(native, index, region, true);
        if (interpreting)
        {
            gInterpretNanos += Clock::HostNanos() - handleStart;
            gInterpreting = false;
            gWake.notify_all();
        }
        ExitStats::RecordHold(kind, TicksToNanos(mach_absolute_time() - heldSince));
        if (!handled) break;
    }
    // Remain alive until every running vCPU has been interrupted by the coordinator.
    if (!lock.owns_lock()) lock.lock();
    SyncServiceRegisters(native, Machine::CoreAt(index), false);
    uint64_t pc = 0, esr = 0, elr = 0, far = 0, spsr = 0, stack = 0;
    hv_vcpu_get_reg(native.id, HV_REG_PC, &pc);
    hv_vcpu_get_sys_reg(native.id, HV_SYS_REG_ESR_EL1, &esr);
    hv_vcpu_get_sys_reg(native.id, HV_SYS_REG_ELR_EL1, &elr);
    hv_vcpu_get_sys_reg(native.id, HV_SYS_REG_FAR_EL1, &far);
    hv_vcpu_get_sys_reg(native.id, HV_SYS_REG_SPSR_EL1, &spsr);
    hv_vcpu_get_sys_reg(native.id, HV_SYS_REG_SP_EL1, &stack);
    LOG_INFO(Log::Category::Machine, "hvf: core %u stopped pc=0x%llx esr=0x%llx elr=0x%llx far=0x%llx spsr=0x%llx sp_el1=0x%llx", index,
             pc, esr, elr, far, spsr, stack);
    if (UsesArm32(index)) Arm32Hvf::Report(index);
    Check(hv_vcpu_destroy(native.id), "destroy vCPU");
    native.created = false;
}

Machine::RunResult Hvf::Run(Types::U64 instructionBudget, Machine::SliceHook hook, void* context)
{
    Machine::RunResult result = {};
    if (instructionBudget != 0 || !gVm)
    {
        result.status = Types::Status::Unsupported;
        result.stopReason = "HVF requires a VM and an unlimited instruction budget; use --run-seconds";
        return result;
    }
    gStop.store(false);
    mach_timebase_info(&gTimebase);
    ExitStats::Reset();
    gRunStartTicks = mach_absolute_time();
    gCounterOrigin = gRestorePending ? mach_absolute_time() - gSavedCounter : mach_absolute_time();
    Clock::SetCounterSource(Hvf::VirtualCounter);
    // Initialise topology before any worker can inspect its peers.
    for (Types::U32 i = 0; i < gCount; ++i)
    {
        gCores[i].started = false;
        gCores[i].running = false;
        gCores[i].created = false;
    }
    gArm32StopTheWorld = std::getenv(ARM32_STOP_THE_WORLD_ENV) != nullptr;
    const char* maskText = std::getenv(ARM32_CORE_MASK_ENV);
    gArm32CoreMask = maskText != nullptr ? static_cast<Types::U32>(std::strtoul(maskText, nullptr, 16)) : ARM32_DEFAULT_CORE_MASK;
    if (gArm32StopTheWorld || (gArm32CoreMask & ((1u << gCount) - 1u)) == 0) gArm32CoreMask = 1u;
    Mmu::SetValidatedCaching(Machine::ActiveConfig().interpretArm32 && !gArm32StopTheWorld);
    if (Machine::ActiveConfig().interpretArm32)
        LOG_INFO(Log::Category::Machine, "hvf: ARM32 interpreter runs %s on core mask 0x%x",
                 gArm32StopTheWorld ? "stop-the-world" : "concurrently with validated translations", gArm32CoreMask);
    Gpu::StartWorker(gDeviceMutex, WakeDeviceLoop);
    Touchscreen::SetWakeHandler(WakeDeviceLoop);
    Mdss::StartEngine(gDeviceMutex);
    Ufs::StartWorker();
    Video::StartWorker(WakeDeviceLoop);
    for (Types::U32 i = 0; i < gCount; ++i) gCores[i].thread = std::thread(RunCore, i);
    Types::U32 tick = 0;
    Types::U64 statsTicks = mach_absolute_time();
    while (!gStop.load())
    {
        {
            const Types::U64 serviceStart = mach_absolute_time();
            std::unique_lock<std::mutex> lock(gDeviceMutex);
            const Types::U64 serviceHeld = mach_absolute_time();
            if (CreatedCores() > 0 && (!gRestorePending || gGicRestored))
                Irq::ReconcileLevels(ReconcileSpi, nullptr);
            if (gSnapshotRequested.load()) TakeSnapshot(lock);
            if (gRewindRequested.load(std::memory_order_acquire)) PerformRewind(lock);
            Mdss::ServiceVsync();
            Gpu::ServiceCompletions();
            Video::Poll();
            Camera::Poll();
            Wlan::Poll();
            Qca6490::Poll();
            UsbHost::Poll();
            Glink::Service();
            // GLINK receive queues are serviced by their device doorbells.
            if (hook && !hook(context, 0)) { result.hookStopped = true; RequestStop(); }
            // Bound the time inside HVF so termination cannot hang in WFI or a guest loop.
            if ((++tick % SAFETY_KICK_TICKS) == 0 || gStop.load())
                for (Types::U32 i = 0; i < gCount; ++i)
                    if (gCores[i].created) Check(hv_vcpus_exit(&gCores[i].id, 1), "interrupt vCPU");
            ExitStats::RecordService(TicksToNanos(serviceHeld - serviceStart), TicksToNanos(mach_absolute_time() - serviceHeld));
        }
        if (TicksToNanos(mach_absolute_time() - statsTicks) >= STATS_INTERVAL_NANOS)
        {
            statsTicks = mach_absolute_time();
            std::string line;
            Hvf::StatsLine(line);
            LOG_INFO(Log::Category::Machine, "hvf: stats %s", line.c_str());
        }
        WaitForService();
    }
    {
        std::lock_guard<std::mutex> lock(gDeviceMutex);
        for (Types::U32 i = 0; i < gCount; ++i)
            if (gCores[i].created) Check(hv_vcpus_exit(&gCores[i].id, 1), "stop vCPU");
    }
    gWake.notify_all();
    for (Types::U32 i = 0; i < gCount; ++i) if (gCores[i].thread.joinable()) gCores[i].thread.join();
    Ufs::StopWorker();
    Video::StopWorker();
    Touchscreen::SetWakeHandler(nullptr);
    Mdss::StopEngine();
    Gpu::StopWorker();
    Mmu::SetValidatedCaching(false);
    result.status = gFailed.load() ? Types::Status::Fault : Types::Status::Ok;
    result.stopReason = gFailed.load() ? gError : "native execution stopped";
    result.guestNanos = Clock::GuestNanos();
    result.lastPc = Machine::CoreAt(0).pc;
    result.poweredCores = Machine::PoweredCoreCount();
    LOG_INFO(Log::Category::Machine, "hvf: exits=%llu mmio=%llu sysreg=%llu guest_ns=%llu",
        static_cast<unsigned long long>(gExits), static_cast<unsigned long long>(gMmioExits),
        static_cast<unsigned long long>(gSysExits), static_cast<unsigned long long>(result.guestNanos));
    LOG_INFO(Log::Category::Machine,
        "hvf: wfx=%llu canceled=%llu monitor=%llu breakpoint=%llu fast_return=%llu lock_wait_ms=%llu arm32_pause_ms=%llu arm32_run_ms=%llu",
        static_cast<unsigned long long>(gWaitExits), static_cast<unsigned long long>(gCanceledExits),
        static_cast<unsigned long long>(gMonitorExits), static_cast<unsigned long long>(gBreakpointExits),
        static_cast<unsigned long long>(gFastReturnExits),
        static_cast<unsigned long long>(gLockWaitNanos / 1000000), static_cast<unsigned long long>(gPauseWaitNanos / 1000000),
        static_cast<unsigned long long>(gInterpretNanos / 1000000));
    ReportMonitorCalls();
    ExitStats::Report();
    return result;
}

void Hvf::StatsLine(std::string& out)
{
    task_vm_info_data_t info = {};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    const bool known = task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS;
    char text[512];
    std::snprintf(text, sizeof(text),
                  "uptime_s=%llu footprint_mb=%llu footprint_peak_mb=%llu resident_mb=%llu internal_mb=%llu compressed_mb=%llu "
                  "graphics_mb=%llu guest_ram_mb=%llu ",
                  static_cast<unsigned long long>(gRunStartTicks ? TicksToNanos(mach_absolute_time() - gRunStartTicks) / 1000000000ull : 0),
                  static_cast<unsigned long long>(known ? info.phys_footprint >> 20 : 0),
                  static_cast<unsigned long long>(known ? static_cast<Types::U64>(info.ledger_phys_footprint_peak) >> 20 : 0),
                  static_cast<unsigned long long>(known ? info.resident_size >> 20 : 0),
                  static_cast<unsigned long long>(known ? info.internal >> 20 : 0),
                  static_cast<unsigned long long>(known ? info.compressed >> 20 : 0),
                  static_cast<unsigned long long>(known ? static_cast<Types::U64>(info.ledger_tag_graphics_footprint) >> 20 : 0),
                  static_cast<unsigned long long>(Machine::ActiveConfig().ramSize >> 20));
    out += text;
    std::snprintf(text, sizeof(text), "gpu_native_mb=%llu gpu_decoded_mb=%llu gpu_geometry_mb=%llu ",
                  static_cast<unsigned long long>(GpuMetal::NativeTextureBytes() >> 20),
                  static_cast<unsigned long long>(GpuMetal::DecodedTextureBytes() >> 20),
                  static_cast<unsigned long long>(GpuMetal::GeometryBytes() >> 20));
    out += text;
    const Ufs::WorkerStats ufs = Ufs::Stats();
    std::snprintf(text, sizeof(text),
                  "ufs_transfers=%llu ufs_async=%llu ufs_busy_ms=%llu ufs_queue_peak=%u ufs_read_mb=%llu ufs_written_mb=%llu "
                  "ufs_discarded_mb=%llu ufs_zero_punched_mb=%llu ufs_unmaps=%llu ufs_unsupported=%llu ufs_uic=%llu ufs_pwrmode=%llu ufs_parts=",
                  static_cast<unsigned long long>(ufs.transfersCompleted), static_cast<unsigned long long>(ufs.asyncTransfers),
                  static_cast<unsigned long long>(ufs.workerNanos / 1000000), ufs.queuePeak,
                  static_cast<unsigned long long>(ufs.bytesRead >> 20), static_cast<unsigned long long>(ufs.bytesWritten >> 20),
                  static_cast<unsigned long long>(ufs.discardedBytes >> 20), static_cast<unsigned long long>(ufs.punchedBytes >> 20),
                  static_cast<unsigned long long>(ufs.unmapCommands),
                  static_cast<unsigned long long>(ufs.unsupportedCommands), static_cast<unsigned long long>(ufs.uicCommands),
                  static_cast<unsigned long long>(ufs.powerModeChanges));
    out += text;
    Ufs::UsageLine(out);
    out += ' ';
    ExitStats::Line(out);
}

static Types::U32 ReadBe32(const Types::U8* bytes)
{
    return (Types::U32(bytes[0]) << 24) | (Types::U32(bytes[1]) << 16) | (Types::U32(bytes[2]) << 8) | bytes[3];
}

bool Hvf::PatchDeviceTree(void* bytes, Types::U64 length)
{
    if (length < 40) return false;
    auto* data = static_cast<Types::U8*>(bytes);
    Types::U64 offset = ReadBe32(data + 8);
    const Types::U64 strings = ReadBe32(data + 12);
    bool timer[64] = {};
    unsigned depth = 0;
    bool found = false;
    uint64_t frequency = 0;
    asm volatile("mrs %0, cntfrq_el0" : "=r"(frequency));
    while (offset + 4 <= length)
    {
        const auto token = ReadBe32(data + offset);
        offset += 4;
        if (token == 1)
        {
            if (depth >= 64) return false;
            const auto* end = static_cast<const Types::U8*>(std::memchr(data + offset, 0, length - offset));
            if (!end) return false;
            timer[depth++] = std::strcmp(reinterpret_cast<char*>(data + offset), "timer") == 0;
            offset = (end - data + 4) & ~Types::U64(3);
        }
        else if (token == 2) { if (!depth) return false; --depth; }
        else if (token == 3)
        {
            if (!depth || offset + 8 > length) return false;
            const auto size = ReadBe32(data + offset);
            const Types::U64 name = strings + ReadBe32(data + offset + 4);
            offset += 8;
            if (offset + size > length || name >= length || !std::memchr(data + name, 0, length - name)) return false;
            if (timer[depth - 1] && size == 4 && std::strcmp(reinterpret_cast<char*>(data + name), "clock-frequency") == 0)
            {
                for (unsigned i = 0; i < 4; ++i) data[offset + i] = frequency >> ((3 - i) * 8);
                found = true;
                LOG_INFO(Log::Category::Machine, "hvf: architectural timer frequency %llu Hz", frequency);
            }
            offset = (offset + size + 3) & ~Types::U64(3);
        }
        else if (token == 9) return found;
        else if (token != 4) return false;
    }
    return false;
}
