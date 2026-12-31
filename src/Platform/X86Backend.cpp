#include "Hvf.hpp"

#include "AdbPipe.hpp"
#include "Arm32.hpp"
#include "Camera.hpp"
#include "Clock.hpp"
#include "CpuState.hpp"
#include "DebugBridge.hpp"
#include "Devices.hpp"
#include "EfsOverlay.hpp"
#include "Exception.hpp"
#include "ExitStats.hpp"
#include "Gic.hpp"
#include "Glink.hpp"
#include "Gpu.hpp"
#include "GpuMetal.hpp"
#include "HwVault.hpp"
#include "IrisCodec.hpp"
#include "K250a.hpp"
#include "Kdp.hpp"
#include "Log.hpp"
#include "Mdss.hpp"
#include "Memory.hpp"
#include "Mmio.hpp"
#include "Mmu.hpp"
#include "NetStack.hpp"
#include "Psci.hpp"
#include "Qca6490.hpp"
#include "ResetGate.hpp"
#include "Rkp.hpp"
#include "Scm.hpp"
#include "Snapshot.hpp"
#include "SnapshotRequests.hpp"
#include "SysReg.hpp"
#include "Timer.hpp"
#include "Touchscreen.hpp"
#include "Ufs.hpp"
#include "UsbHost.hpp"
#include "Video.hpp"
#include "Wlan.hpp"
#include "X86Jit.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <string>
#include <thread>

#include <pthread.h>
#ifdef __linux__
#include <sys/prctl.h>
#endif

// The Hvf interface for hosts that cannot run ARM64 code: one thread per virtual CPU runs X86Jit, and the interrupt controller and the
// generic timers are the emulator's own (Gic.cpp, Timer.cpp).
//
// Locks, outermost first: gDeviceMutex (all device models), the locks inside of Irq, Gic and Timer, a core's sleep lock.
// No thread waits for a vCPU while it holds a lock that this vCPU may want: gWake releases gDeviceMutex during the wait.

using namespace Types;

static constexpr U64 CODE_BYTES_DEFAULT_MB = 128; // per vCPU, committed as it fills
static constexpr U64 NANOS_PER_SECOND = 1000000000ull;
static constexpr U64 STATS_INTERVAL_NANOS = 10 * NANOS_PER_SECOND;
static constexpr U32 SERVICE_INTERVAL_MS = 2;
static constexpr U32 SERVICE_BACKSTOP_MS = 16;
static constexpr U32 SERVICE_NETWORK_MS = 8;
static constexpr U32 SERVICE_QUIET_TICKS = 8;
static constexpr U32 FROZEN_SERVICE_MS = 100;
static constexpr U32 IDLE_BACKSTOP_MS = 100;
static constexpr U32 REPORT_LIMIT = 16;
static constexpr U64 GUEST_PAGE_BYTES = 4096;
static constexpr U32 SNAPSHOT_VERSION = 1;
static constexpr U32 SNAPSHOT_PATH_CAPACITY = 1024;
static constexpr U64 SNAPSHOT_MAGIC = 0x3150414E53363858ull; // "X86SNAP1"; the native backends' images are not interchangeable with this one

static constexpr U64 BOOT_SCTLR = 0x30D00800;
static constexpr U64 BOOT_CPACR = 0x300000;
static constexpr U64 HCR_RW = U64(1) << 31;
static constexpr U64 CNTHCTL_EL1_ACCESS = 3;
static constexpr U64 ICC_SRE_EL2_ENABLE = 0xF;

// cpu0-2 Cortex-A510, cpu3-4 Cortex-A715, cpu5-6 Cortex-A710 (r2p0), cpu7 Cortex-X3.
static constexpr U64 SM8550_MIDR[8] = { 0x411FD461, 0x411FD461, 0x411FD461, 0x411FD4D0, 0x411FD4D0, 0x412FD470, 0x412FD470, 0x411FD4E0 };
static constexpr U64 SM8550_REVIDR = U64(1) << 25;
// ID_AA64ISAR1_EL1.{GPI,GPA,API,APA}. In software a PAC costs hundreds of host instructions, and the kernel wants two per function.
static constexpr U64 ISAR1_PAC_MASK = 0xFF000FF0ull;

struct Vcpu
{
    std::thread thread;
    std::mutex sleepMutex;
    std::condition_variable sleep;
    std::atomic<bool> kicked{false}; // the coordinator wants this thread out of the guest
    bool created = false;
    bool started = false;
    U64 restoreEpoch = 0;
    U64 debugGeneration = 0; // the DebugBridge request that this core has followed
    // What DebugBridge handlers write to the debug registers. The guest has its own copies in SysReg.
    U64 breakpointValue[DebugBridge::MAX_HW_BPS] = {};
    U64 breakpointControl[DebugBridge::MAX_HW_BPS] = {};
    U64 debugControl = 0; // MDSCR_EL1
    Arm32::State arm = {};
    U64 idles = 0;
    U64 monitorCalls = 0;
    U64 arm32Entries = 0;
    U64 arm32Retired = 0;
};

static Vcpu gCores[NUM_CORES];
static U32 gCount = 0;
static bool gVm = false;
static std::mutex gDeviceMutex;
static std::condition_variable gWake;
static std::atomic<bool> gStop{false};
static std::atomic<bool> gFailed{false};
static char gError[256];
static std::atomic<bool> gPauseRequested{false};
static std::atomic<bool> gFreezeRequested{false};
static std::atomic<U32> gDebugPauses{0}; // changes with gDeviceMutex held
static U32 gParkedCores = 0;
static bool gRestored = false; // a snapshot gave the cores their state
static U64 gRestoreEpoch = 0;
static U64 gSavedCounter = 0;
static std::set<U64> gReadOnlyPages; // what the guest's RKP asked for; kept, not enforced
static U32 gUnsupportedMonitorCalls = 0;
static U32 gFailedMonitorCalls = 0;
static U64 gRunStartNanos = 0;

static std::mutex gRequestMutex;
static SnapshotRequests gRequests;
static char gLastSnapshotPath[SNAPSHOT_PATH_CAPACITY];
static std::atomic<U64> gLastRewindMs{0};

static std::mutex gServiceMutex;
static std::condition_variable gServiceWake;
static bool gServicePending = false;
static std::atomic<bool> gGuestActive{false};
static std::atomic<bool> gServiceResting{false};

static bool Fail(const char* message)
{
    if (!gFailed.exchange(true))
    {
        std::snprintf(gError, sizeof(gError), "%s", message);
        std::fprintf(stderr, "x86-jit: %s\n", gError);
    }
    gStop.store(true);
    gWake.notify_all();
    return false;
}

// ---------------------------------------------------------------------------------------------------------------
// The guest's counter: 19.2 MHz of host time, which can be stopped. DM2Q_TIME_SCALE=n lets it run n times slower, for guests whose watchdogs
// expect a faster CPU.

class GuestCounter
{
public:
    void Configure(U32 slowdown)
    {
        slowdown_ = std::max<U32>(slowdown, 1);
        // Ticks per nanosecond as a 0.64 fixed-point number.
        factor_ = static_cast<U64>((static_cast<unsigned __int128>(12) << 64) / (625ull * slowdown_));
    }

    U32 Slowdown() const { return slowdown_; }

    U64 Read() const
    {
        const U64 frozen = frozen_.load(std::memory_order_acquire);
        return frozen != RUNNING ? frozen : Ticks() + origin_.load(std::memory_order_relaxed);
    }

    // Makes the counter go on from `value` now.
    void Set(U64 value)
    {
        origin_.store(value - Ticks(), std::memory_order_relaxed);
        frozen_.store(RUNNING, std::memory_order_release);
    }

    void Freeze() { frozen_.store(Read(), std::memory_order_release); }
    void Thaw() { Set(Read()); }
    bool Frozen() const { return frozen_.load(std::memory_order_acquire) != RUNNING; }

    U64 HostNanosFor(U64 ticks) const { return static_cast<U64>(static_cast<unsigned __int128>(ticks) * (625ull * slowdown_) / 12); }

private:
    static constexpr U64 RUNNING = ~U64(0);

    U64 Ticks() const { return static_cast<U64>((static_cast<unsigned __int128>(Clock::HostNanos()) * factor_) >> 64); }

    U32 slowdown_ = 1;
    U64 factor_ = 0;
    std::atomic<U64> origin_{0};
    std::atomic<U64> frozen_{RUNNING};
};

static GuestCounter gCounter;

U64 Hvf::VirtualCounter() { return gCounter.Read(); }

// Raises the timer interrupts. It sleeps until the next one is due; a guest that sets an earlier one wakes it.
class TimerThread
{
public:
    void Start()
    {
        stop_ = false;
        thread_ = std::thread([this] { Loop(); });
        instance_ = this;
        Timer::SetDeadlineHandler([](U64 counter) { instance_->Announce(counter); });
    }

    void Stop()
    {
        if (!thread_.joinable()) return;
        Timer::SetDeadlineHandler(nullptr);
        Poke();
        thread_.join();
    }

    // After the counter jumped.
    void Restart()
    {
        { std::lock_guard<std::mutex> lock(mutex_); changed_ = true; }
        wake_.notify_one();
    }

private:
    void Poke()
    {
        { std::lock_guard<std::mutex> lock(mutex_); stop_ = true; }
        wake_.notify_one();
    }

    void Announce(U64 counter)
    {
        if (counter < armed_.load()) Restart();
    }

    void Loop()
    {
        pthread_setname_np(
#ifdef __linux__
            pthread_self(),
#endif
            "guest-timers");
#ifdef __linux__
        prctl(PR_SET_TIMERSLACK, 1000UL);
#endif
        std::unique_lock<std::mutex> lock(mutex_);
        while (!stop_)
        {
            // Every timer set from here on announces itself, so none falls between the look at the timers and the wait.
            armed_.store(Timer::NO_DEADLINE);
            changed_ = false;
            lock.unlock();
            Timer::Update();
            const U64 next = Timer::NextCompare();
            lock.lock();
            if (stop_ || changed_) continue;
            armed_.store(next);
            const U64 now = gCounter.Read();
            const auto due = [this] { return stop_ || changed_; };
            const U64 nanos = next == Timer::NO_DEADLINE ? NANOS_PER_SECOND : next <= now ? 0 : gCounter.HostNanosFor(next - now) + 1;
            wake_.wait_for(lock, std::chrono::nanoseconds(std::min(nanos, NANOS_PER_SECOND)), due);
            // A frozen counter never reaches the deadline.
            if (gCounter.Frozen()) wake_.wait_for(lock, std::chrono::milliseconds(1), due);
        }
    }

    static inline TimerThread* instance_ = nullptr;
    std::thread thread_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::atomic<U64> armed_{0};
    bool stop_ = false;
    bool changed_ = false;
};

static TimerThread gTimers;

// ---------------------------------------------------------------------------------------------------------------
// Waking and stopping vCPUs

static void WakeCore(U32 index)
{
    Vcpu& cpu = gCores[index % NUM_CORES];
    { std::lock_guard<std::mutex> lock(cpu.sleepMutex); }
    cpu.sleep.notify_one();
}

static void KickCore(U32 index)
{
    gCores[index].kicked.store(true);
    X86Jit::RequestStop(index);
    WakeCore(index);
}

static void KickCreatedCores()
{
    for (U32 i = 0; i < gCount; ++i) if (gCores[i].created) KickCore(i);
}

static bool ParkRequested() { return gPauseRequested.load() || gFreezeRequested.load() || gDebugPauses.load() != 0; }

// WFI, or a CPU_SUSPEND: until an interrupt is pending, masked or not.
static void Sleep(U32 index)
{
    Vcpu& cpu = gCores[index];
    const U8* pending = Exception::PendingIrqFlag(index);
    const auto awake = [&] { return __atomic_load_n(pending, __ATOMIC_ACQUIRE) != 0 || cpu.kicked.load() || gStop.load(); };

    cpu.idles += 1;
    if (awake()) return;
    std::unique_lock<std::mutex> lock(cpu.sleepMutex);
    cpu.sleep.wait_for(lock, std::chrono::milliseconds(IDLE_BACKSTOP_MS), awake);
}

// ---------------------------------------------------------------------------------------------------------------
// The service loop's rhythm: every 2 ms while the guest is busy, less often when it idles

static void WakeDeviceLoop()
{
    {
        std::lock_guard<std::mutex> lock(gServiceMutex);
        gServicePending = true;
    }
    gServiceWake.notify_one();
}

static void NoteGuestActivity()
{
    gGuestActive.store(true);
    if (!gServiceResting.load()) return;
    { std::lock_guard<std::mutex> lock(gServiceMutex); }
    gServiceWake.notify_one();
}

static void WaitForService()
{
    static U32 quietTicks = 0;
    static U32 interval = SERVICE_INTERVAL_MS;

    std::unique_lock<std::mutex> lock(gServiceMutex);
    const bool pending = gServiceWake.wait_for(lock, std::chrono::milliseconds(SERVICE_INTERVAL_MS), [] { return gServicePending; });
    if (pending || gGuestActive.load() || NetStack::Pending())
    {
        quietTicks = 0;
        interval = SERVICE_INTERVAL_MS;
    }
    else if (++quietTicks > SERVICE_QUIET_TICKS)
    {
        interval = std::min(interval * 2, NetStack::Running() ? SERVICE_NETWORK_MS : SERVICE_BACKSTOP_MS);
        // Set before the predicate looks at gGuestActive, and NoteGuestActivity() does it the other way round: one of the two sees the other.
        gServiceResting.store(true);
        gServiceWake.wait_for(lock, std::chrono::milliseconds(interval - SERVICE_INTERVAL_MS), [] { return gServicePending || gGuestActive.load() || gStop.load(); });
        gServiceResting.store(false);
    }
    gGuestActive.store(false);
    gServicePending = false;
}

static void WaitWhileFrozen()
{
    std::unique_lock<std::mutex> lock(gServiceMutex);
    gServiceWake.wait_for(lock, std::chrono::milliseconds(FROZEN_SERVICE_MS), [] { return gServicePending || gStop.load(); });
    gServicePending = false;
}

// ---------------------------------------------------------------------------------------------------------------
// What the guest asks its firmware for

// Rkp's protection handler. The guest's own page tables already keep the kernel away from these pages; what a hypervisor adds is that they hold
// against a kernel that was taken over, and this backend does not provide that.
static bool ProtectMemory(U64 address, U64 size, bool writable)
{
    if (!size || !Memory::ResolveHost(address, size)) return Fail("RKP memory protection outside guest RAM");
    for (U64 page = address & ~(GUEST_PAGE_BYTES - 1); page < address + size; page += GUEST_PAGE_BYTES)
    {
        if (writable) gReadOnlyPages.erase(page); else gReadOnlyPages.insert(page);
    }
    return true;
}

static void LoadMonitorContext(U32 index)
{
    const auto stored = [index](U8 crn, U8 crm, U8 op2) { return SysReg::ReadStored(index, SysReg::PackEncoding(3, 0, crn, crm, op2)); };
    Mmu::Context context = {};
    context.ttbr0 = stored(2, 0, 0);
    context.ttbr1 = stored(2, 0, 1);
    context.tcr = stored(2, 0, 2);
    context.mair = stored(10, 2, 0);
    context.sctlr = stored(1, 0, 0);
    context.enabled = (context.sctlr & 1) != 0;
    context.asid = static_cast<U16>(((context.tcr & (1ull << 22)) != 0 ? context.ttbr1 : context.ttbr0) >> 48);
    Mmu::SetMonitorContext(index, context);
}

// gDeviceMutex is held.
static void HandleMonitorCall(U32 index)
{
    CpuState::Core& core = Machine::CoreAt(index);
    const U32 function = static_cast<U32>(core.x[0]);
    const U64 command = core.x[1];
    const bool commanded = function == Rkp::FUNCTION_ID || function == Kdp::FUNCTION_ID;

    if (commanded) LoadMonitorContext(index);
    if (!Psci::Service(core) && !Scm::Service(core))
    {
        if (gUnsupportedMonitorCalls++ < REPORT_LIMIT)
            LOG_WARN(Log::Category::Machine, "x86-jit: unsupported monitor call 0x%08x pc=0x%llx args=0x%llx,0x%llx,0x%llx", function,
                     static_cast<unsigned long long>(core.pc), static_cast<unsigned long long>(core.x[1]),
                     static_cast<unsigned long long>(core.x[2]), static_cast<unsigned long long>(core.x[3]));
        core.x[0] = ~U64(0);
    }
    if (commanded && core.x[0] != 0 && gFailedMonitorCalls++ < REPORT_LIMIT)
        LOG_WARN(Log::Category::Machine, "x86-jit: monitor failure function=0x%x command=0x%llx result=0x%llx args=0x%llx,0x%llx", function,
                 static_cast<unsigned long long>(command), static_cast<unsigned long long>(core.x[0]),
                 static_cast<unsigned long long>(core.x[2]), static_cast<unsigned long long>(core.x[3]));

    if (function == Psci::FN_SYSTEM_OFF || function == Psci::FN_SYSTEM_RESET) Hvf::RequestStop();
    if (function == Psci::FN_CPU_ON_32 || function == Psci::FN_CPU_ON_64 || function == Psci::FN_CPU_OFF) gWake.notify_all();
}

// Idle CPUs call this thousands of times a second, so it does without the device lock.
static bool HandleSuspend(U32 index)
{
    CpuState::Core& core = Machine::CoreAt(index);
    const U32 function = static_cast<U32>(core.x[0]);
    if ((function != Psci::FN_CPU_SUSPEND_32 && function != Psci::FN_CPU_SUSPEND_64) || (core.x[1] & ~U64(Psci::EXT_POWER_STATE_VALID)) != 0) return false;

    core.x[0] = Psci::RET_SUCCESS; // as if a wake-up came before the CPU was off, which PSCI allows
    Sleep(index);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// AArch32 user space, by interpretation

static void EnterArm32(U32 index)
{
    Vcpu& cpu = gCores[index];
    CpuState::Core& core = Machine::CoreAt(index);
    Arm32::State& arm = cpu.arm;
    const U32 saved = static_cast<U32>(core.spsr[1]);
    Status status = Status::Ok;

    for (U32 r = 0; r < 15; ++r) arm.r[r] = static_cast<U32>(core.x[r]);
    arm.r[15] = static_cast<U32>(core.elr[1]) & ((saved & 0x20) != 0 ? ~1u : ~3u);
    arm.cpsr = saved;
    arm.floatingEnabled = ((SysReg::Read(core, SysReg::PackEncoding(3, 0, 1, 0, 2), status) >> 20) & 3) == 3;
    arm.tls = static_cast<U32>(SysReg::ReadStored(index, SysReg::PackEncoding(3, 3, 13, 0, 3)));
    std::memcpy(arm.d, core.v, sizeof(arm.d));
    arm.fpscr = core.fpcr | core.fpsr;
    arm.exclusiveBytes = 0;
    arm.fetchWindow.valid = false;

    core.currentEl = 0;
    core.spSel = 0;
    core.pan = 0;
    core.exitRequest &= ~U32(EXIT_ERET);
    cpu.arm32Entries += 1;
}

static void LeaveArm32(U32 index, Arm32::Result result)
{
    CpuState::Core& core = Machine::CoreAt(index);
    const Arm32::State& arm = gCores[index].arm;

    for (U32 r = 0; r < 15; ++r) core.x[r] = arm.r[r];
    std::memcpy(core.v, arm.d, sizeof(arm.d));
    core.fpcr = arm.fpscr & 0x07F79F00;
    core.fpsr = arm.fpscr & 0xF800009F;

    const U64 length = arm.instructionBytes == 4 ? 1ull << 25 : 0;
    U64 syndrome = 0;
    U64 address = 0;
    switch (result)
    {
        case Arm32::Result::SupervisorCall: syndrome = (0x11ull << 26) | length | arm.immediate; break;
        case Arm32::Result::Undefined: syndrome = 1ull << 25; break;
        case Arm32::Result::FloatingTrap: syndrome = (7ull << 26) | (1ull << 25) | (0xEull << 20) | (1ull << 24) | 10; break;
        case Arm32::Result::MemoryFault:
            syndrome = (U64(arm.fault.accessType == AccessType::Execute ? 0x20 : 0x24) << 26) | length | arm.fault.faultStatusCode |
                       (arm.fault.accessType == AccessType::Write ? 64 : 0);
            address = arm.fault.address;
            break;
        case Arm32::Result::Continue: break;
    }
    Exception::RaiseFromAarch32(core, result == Arm32::Result::Continue ? Exception::Kind::Irq : Exception::Kind::Synchronous, syndrome, address, arm.r[15], arm.cpsr);
}

// From the ERET that enters AArch32 until the kernel gets the CPU back. False: the guest cannot have this.
static bool RunArm32(U32 index)
{
    Vcpu& cpu = gCores[index];
    CpuState::Core& core = Machine::CoreAt(index);
    X86Jit::Cpu& jit = *X86Jit::CpuAt(index);

    if ((core.spsr[1] & 31) != 0x10 || core.elr[1] > 0xFFFFFFFFull) return false;

    X86Jit::EndIdle(jit);
    X86Jit::Synchronise(jit);
    EnterArm32(index);

    const U64 before = cpu.arm.retired;
    Arm32::Result result = Arm32::Result::Continue;
    while (result == Arm32::Result::Continue)
    {
        if (__atomic_load_n(&core.exitRequest, __ATOMIC_RELAXED) != 0 || __atomic_load_n(Exception::PendingIrqFlag(index), __ATOMIC_RELAXED) != 0)
        {
            bool flushed = false;
            const bool leave = X86Jit::Poll(jit, flushed);
            if (flushed) cpu.arm.fetchWindow.valid = false;
            if (leave)
            {
                // A stop without an interrupt also leaves through the interrupt vector: the kernel finds none and comes back.
                break;
            }
        }
        result = Arm32::Step(cpu.arm, core, Hvf::VirtualCounter);
    }
    cpu.arm32Retired += cpu.arm.retired - before;
    core.instructionsRetired += cpu.arm.retired - before;

    if (result == Arm32::Result::Undefined)
        LOG_WARN(Log::Category::Machine, "x86-jit: undefined ARM32 instruction 0x%08x at 0x%08x cpsr=0x%08x", cpu.arm.instruction, cpu.arm.r[15], cpu.arm.cpsr);
    LeaveArm32(index, result);
    X86Jit::ContextChanged(jit);
    X86Jit::BeginIdle(jit);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// vCPU threads

static void StartCore(U32 index)
{
    CpuState::Core& core = Machine::CoreAt(index);
    Status status = Status::Ok;

    // What the phone's hypervisor leaves behind: a 64-bit EL1 that may use the counters and the GIC system registers.
    core.currentEl = 2;
    SysReg::Write(core, SysReg::PackEncoding(3, 4, 1, 1, 0), HCR_RW, status);
    SysReg::Write(core, SysReg::PackEncoding(3, 4, 14, 1, 0), CNTHCTL_EL1_ACCESS, status);
    SysReg::Write(core, SysReg::PackEncoding(3, 4, 12, 9, 5), ICC_SRE_EL2_ENABLE, status);

    core.currentEl = 1;
    core.spSel = 1;
    core.daif = 0xF;
    core.exitRequest = 0;
    SysReg::Write(core, SysReg::PackEncoding(3, 0, 1, 0, 0), BOOT_SCTLR, status);
    SysReg::Write(core, SysReg::PackEncoding(3, 0, 1, 0, 2), BOOT_CPACR, status);
    X86Jit::ContextChanged(*X86Jit::CpuAt(index));
    gCores[index].started = true;
}

static bool AllCoresCreated()
{
    for (U32 i = 0; i < gCount; ++i) if (!gCores[i].created) return false;
    return true;
}

static U32 CreatedCores()
{
    U32 created = 0;
    for (U32 i = 0; i < gCount; ++i) created += gCores[i].created ? 1 : 0;
    return created;
}

static void ReportHalt(U32 index)
{
    const CpuState::Core& core = Machine::CoreAt(index);
    char message[200];
    std::snprintf(message, sizeof(message), "core %u cannot go on: pc=0x%llx el%u spsr=0x%llx elr=0x%llx esr=0x%llx", index,
                  static_cast<unsigned long long>(core.pc), core.currentEl, static_cast<unsigned long long>(core.spsr[1]),
                  static_cast<unsigned long long>(core.elr[1]), static_cast<unsigned long long>(core.esr[1]));
    Fail(message);
}

// ---------------------------------------------------------------------------------------------------------------
// DebugBridge: breakpoints for the handlers in the emulator (SePolicyRam), and guest registers while every core is parked.
// A VcpuHandle is the core's index. The debug registers written here drive X86Jit's breakpoints; the guest never sees them.

static constexpr U64 MDSCR_SINGLE_STEP = 1;
static constexpr U64 BCR_ENABLE = 1;
static constexpr U32 CPSR_DAIF_SHIFT = 6;

static void ApplyBreakpoints(U32 index)
{
    const Vcpu& cpu = gCores[index];
    U64 addresses[DebugBridge::MAX_HW_BPS];
    U32 count = 0;
    for (U32 slot = 0; slot < DebugBridge::MAX_HW_BPS; ++slot)
        if ((cpu.breakpointControl[slot] & BCR_ENABLE) != 0) addresses[count++] = cpu.breakpointValue[slot];
    X86Jit::SetBreakpoints(*X86Jit::CpuAt(index), addresses, count);
}

static bool DebugGetReg(VcpuHandle vcpu, uint32_t reg, uint64_t& value)
{
    if (vcpu >= gCount) return false;
    const CpuState::Core& core = Machine::CoreAt(static_cast<U32>(vcpu));
    if (reg <= DebugBridge::X30) value = core.x[reg];
    else if (reg == DebugBridge::PC) value = core.pc;
    else if (reg == DebugBridge::CPSR)
        value = U64(CpuState::PackNzcv(core)) | (U64(core.daif & 0xF) << CPSR_DAIF_SHIFT) | (U64(core.currentEl) << 2) | (core.spSel & 1);
    else if (reg == DebugBridge::FPCR) value = core.fpcr;
    else if (reg == DebugBridge::FPSR) value = core.fpsr;
    else return false;
    return true;
}

static bool DebugSetReg(VcpuHandle vcpu, uint32_t reg, uint64_t value)
{
    if (vcpu >= gCount) return false;
    CpuState::Core& core = Machine::CoreAt(static_cast<U32>(vcpu));
    if (reg <= DebugBridge::X30) core.x[reg] = value;
    else if (reg == DebugBridge::PC) core.pc = value;
    else if (reg == DebugBridge::CPSR) // the flags and the interrupt masks; the exception level stays
    {
        CpuState::UnpackNzcv(core, static_cast<U32>(value));
        core.daif = static_cast<U8>((value >> CPSR_DAIF_SHIFT) & 0xF);
    }
    else if (reg == DebugBridge::FPCR) core.fpcr = static_cast<U32>(value);
    else if (reg == DebugBridge::FPSR) core.fpsr = static_cast<U32>(value);
    else return false;
    return true;
}

// DBGBVR<n>_EL1 and DBGBCR<n>_EL1. Null: another register.
static U64* DebugBreakpointRegister(Vcpu& cpu, uint32_t encoding)
{
    const U32 slot = (encoding >> 3) & 15;
    if ((encoding & ~0x78u) == DebugBridge::SYS_REG_DBGBVR0_EL1) return &cpu.breakpointValue[slot];
    if ((encoding & ~0x78u) == DebugBridge::SYS_REG_DBGBCR0_EL1) return &cpu.breakpointControl[slot];
    return nullptr;
}

static bool DebugGetSysReg(VcpuHandle vcpu, uint32_t encoding, uint64_t& value)
{
    if (vcpu >= gCount) return false;
    const U32 index = static_cast<U32>(vcpu);
    const CpuState::Core& core = Machine::CoreAt(index);
    if (const U64* held = DebugBreakpointRegister(gCores[index], encoding)) { value = *held; return true; }
    switch (encoding)
    {
        case DebugBridge::SYS_REG_MDSCR_EL1: value = gCores[index].debugControl; return true;
        case DebugBridge::SYS_REG_SP_EL0: value = core.sp[0]; return true;
        case DebugBridge::SYS_REG_SP_EL1: value = core.sp[1]; return true;
        case DebugBridge::SYS_REG_ELR_EL1: value = core.elr[1]; return true;
        case DebugBridge::SYS_REG_SPSR_EL1: value = core.spsr[1]; return true;
        case DebugBridge::SYS_REG_ESR_EL1: value = core.esr[1]; return true;
        case DebugBridge::SYS_REG_FAR_EL1: value = core.far[1]; return true;
        case DebugBridge::SYS_REG_VBAR_EL1: value = core.vbar[1]; return true;
        default: break;
    }
    value = SysReg::ReadStored(index, SysReg::PackEncoding((encoding >> 14) & 3, (encoding >> 11) & 7, (encoding >> 7) & 15, (encoding >> 3) & 15, encoding & 7));
    return true;
}

// Only what a breakpoint handler needs. Anything else would have to go through SysReg::Write and its side effects.
static bool DebugSetSysReg(VcpuHandle vcpu, uint32_t encoding, uint64_t value)
{
    if (vcpu >= gCount) return false;
    const U32 index = static_cast<U32>(vcpu);
    CpuState::Core& core = Machine::CoreAt(index);
    if (U64* held = DebugBreakpointRegister(gCores[index], encoding))
    {
        if (*held == value) return true;
        *held = value;
        ApplyBreakpoints(index);
        return true;
    }
    switch (encoding)
    {
        case DebugBridge::SYS_REG_MDSCR_EL1: gCores[index].debugControl = value; return true;
        case DebugBridge::SYS_REG_SP_EL0: core.sp[0] = value; return true;
        case DebugBridge::SYS_REG_SP_EL1: core.sp[1] = value; return true;
        default: return false;
    }
}

static void DebugResumeAll()
{
    std::lock_guard<std::mutex> lock(gDeviceMutex);
    if (gDebugPauses.load() != 0) gDebugPauses.fetch_sub(1);
    gWake.notify_all();
}

static bool DebugPauseAll(uint32_t timeoutMs)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    std::unique_lock<std::mutex> lock(gDeviceMutex);
    gDebugPauses.fetch_add(1);
    while (!gStop.load() && std::chrono::steady_clock::now() < deadline)
    {
        if (CreatedCores() != 0 && gParkedCores >= CreatedCores()) return true;
        KickCreatedCores();
        gWake.wait_for(lock, std::chrono::milliseconds(2));
    }
    lock.unlock();
    DebugResumeAll();
    return false;
}

static bool DebugReadParkedCore(uint32_t index, DebugBridge::CoreState& out)
{
    std::lock_guard<std::mutex> lock(gDeviceMutex);
    if (index >= gCount || !gCores[index].created || gParkedCores < CreatedCores()) return false;
    DebugBridge::CaptureCoreStateOnVcpu(index, out);
    return true;
}

static bool DebugWriteParkedCore(uint32_t index, const DebugBridge::CoreState& state)
{
    std::lock_guard<std::mutex> lock(gDeviceMutex);
    if (index >= gCount || !gCores[index].created || gParkedCores < CreatedCores()) return false;
    DebugBridge::CoreState changed = state;
    changed.valid = changed.dirty = true;
    DebugBridge::ApplyCoreStateOnVcpu(index, changed);
    return true;
}

static void BindDebugBridge()
{
    DebugBridge::BackendOps ops = {};
    ops.coreCount = []() -> uint32_t { return gCount; };
    ops.pauseAll = DebugPauseAll;
    ops.resumeAll = DebugResumeAll;
    ops.isPaused = [] { return gDebugPauses.load() != 0 || gPauseRequested.load(); };
    ops.readParkedCore = DebugReadParkedCore;
    ops.writeParkedCore = DebugWriteParkedCore;
    ops.kickAllCores = KickCreatedCores;
    ops.kickCore = [](uint32_t index) { if (index < gCount && gCores[index].created) KickCore(index); };
    ops.getReg = DebugGetReg;
    ops.setReg = DebugSetReg;
    ops.getSysReg = DebugGetSysReg;
    ops.setSysReg = DebugSetSysReg;
    ops.setTrapDebugExceptions = [](VcpuHandle, bool) { return true; };
    ops.setTrapDebugRegAccesses = [](VcpuHandle, bool) { return true; };
    DebugBridge::BindBackend(ops);
}

// The core stands at a breakpoint. The handlers look at it, and then it executes the instruction, unless they removed the breakpoint.
static void HandleBreakpoint(U32 index)
{
    Vcpu& cpu = gCores[index];
    const CpuState::Core& core = Machine::CoreAt(index);
    X86Jit::Cpu& jit = *X86Jit::CpuAt(index);
    const U64 at = core.pc;

    DebugBridge::DispatchBreakpoint(index, index, at, 0);

    const bool step = (cpu.debugControl & MDSCR_SINGLE_STEP) != 0;
    bool armed = false;
    for (U32 slot = 0; slot < DebugBridge::MAX_HW_BPS; ++slot)
        armed |= (cpu.breakpointControl[slot] & BCR_ENABLE) != 0 && cpu.breakpointValue[slot] == at;
    if (!step && !armed) return;

    // A budget of one runs one block. The breakpoints of the handlers are at a BL and at a function's entry, which never leave for the
    // coordinator, so only a stop request can end this early.
    if (armed) X86Jit::SetBreakpoints(jit, nullptr, 0);
    while (X86Jit::Run(jit, 1) == X86Jit::Exit::Stop && core.pc == at && !gStop.load()) {}
    if (armed) ApplyBreakpoints(index);
    if (step) DebugBridge::DispatchSingleStep(index, index, core.pc, 0);
}

// Runs the guest until something needs the coordinator.
static void RunGuest(U32 index)
{
    Vcpu& cpu = gCores[index];
    CpuState::Core& core = Machine::CoreAt(index);
    X86Jit::Cpu& jit = *X86Jit::CpuAt(index);

    while (!cpu.kicked.load() && !gStop.load())
    {
        const X86Jit::Exit reason = X86Jit::Run(jit, ~U64(0));

        switch (reason)
        {
            case X86Jit::Exit::Stop: return;
            case X86Jit::Exit::Wfi: Sleep(index); break;
            case X86Jit::Exit::Hvc:
            case X86Jit::Exit::Smc:
            {
                const U64 next = reason == X86Jit::Exit::Smc ? core.pc + 4 : core.pc;
                cpu.monitorCalls += 1;
                if (!HandleSuspend(index))
                {
                    const U64 asked = Clock::HostNanos();
                    std::lock_guard<std::mutex> lock(gDeviceMutex);
                    const U64 held = Clock::HostNanos();
                    ExitStats::RecordWait(ExitStats::Kind::Monitor, held - asked);
                    HandleMonitorCall(index);
                    ExitStats::RecordHold(ExitStats::Kind::Monitor, Clock::HostNanos() - held);
                    NoteGuestActivity();
                    core.pc = next;
                    if (!Machine::CorePowered(index)) return;
                    break;
                }
                core.pc = next;
                break;
            }
            case X86Jit::Exit::Aarch32:
                if (!RunArm32(index)) { ReportHalt(index); return; }
                break;
            case X86Jit::Exit::Breakpoint: HandleBreakpoint(index); break;
            case X86Jit::Exit::Halt: ReportHalt(index); return;
        }
    }
}

static void RunCore(U32 index)
{
    Vcpu& cpu = gCores[index];
    CpuState::Core& core = Machine::CoreAt(index);
    X86Jit::Cpu& jit = *X86Jit::CpuAt(index);
    char name[16];
    std::snprintf(name, sizeof(name), "vcpu-%u", index);
    pthread_setname_np(
#ifdef __linux__
        pthread_self(),
#endif
        name);

    Mmu::SetThreadDeviceLock(&gDeviceMutex);
    X86Jit::PrepareThread(jit);
    cpu.debugGeneration = 0;
    DebugBridge::NotifyVcpuStart(index, index);

    std::unique_lock<std::mutex> lock(gDeviceMutex);
    cpu.created = true;
    cpu.restoreEpoch = gRestoreEpoch;
    cpu.started = gRestored && Machine::CorePowered(index);
    gWake.notify_all();

    while (!gStop.load())
    {
        // Consume earlier kicks before looking at the conditions they announce; later ones stay pending.
        cpu.kicked.store(false);
        if (ParkRequested())
        {
            ++gParkedCores;
            gWake.notify_all();
            gWake.wait(lock, [] { return !ParkRequested() || gStop.load(); });
            --gParkedCores;
            continue;
        }
        if (cpu.restoreEpoch != gRestoreEpoch)
        {
            cpu.restoreEpoch = gRestoreEpoch;
            cpu.started = Machine::CorePowered(index);
            X86Jit::PrepareThread(jit);
            X86Jit::DropEverything(jit);
        }
        if (!Machine::CorePowered(index))
        {
            cpu.started = false;
            gWake.wait_for(lock, std::chrono::milliseconds(20));
            continue;
        }
        if (!AllCoresCreated())
        {
            gWake.wait_for(lock, std::chrono::milliseconds(1));
            continue;
        }
        if (!cpu.started) StartCore(index);
        if (const U64 wanted = DebugBridge::DebugGeneration(); cpu.debugGeneration != wanted)
        {
            cpu.debugGeneration = wanted;
            DebugBridge::SyncCoreDebug(index, index);
        }

        lock.unlock();
        RunGuest(index);
        lock.lock();
    }

    LOG_INFO(Log::Category::Machine, "x86-jit: core %u stopped pc=0x%llx el%u esr=0x%llx elr=0x%llx far=0x%llx retired=%llu idles=%llu monitor=%llu arm32=%llu/%llu", index,
             static_cast<unsigned long long>(core.pc), core.currentEl, static_cast<unsigned long long>(core.esr[1]),
             static_cast<unsigned long long>(core.elr[1]), static_cast<unsigned long long>(core.far[1]),
             static_cast<unsigned long long>(core.instructionsRetired), static_cast<unsigned long long>(cpu.idles),
             static_cast<unsigned long long>(cpu.monitorCalls), static_cast<unsigned long long>(cpu.arm32Entries),
             static_cast<unsigned long long>(cpu.arm32Retired));
    cpu.created = false;
    Mmu::SetThreadDeviceLock(nullptr);
}

// ---------------------------------------------------------------------------------------------------------------
// Snapshots. The cores, the interrupt controller and the timers have their own modules; this one has the counter.

static bool SaveBackend(Snapshot::Writer& writer)
{
    if (!writer.WriteU64(SNAPSHOT_MAGIC) || !writer.WriteU32(SNAPSHOT_VERSION) || !writer.WriteU32(gCount) || !writer.WriteU64(gSavedCounter) ||
        !writer.WriteU64(gReadOnlyPages.size())) return false;
    for (const U64 page : gReadOnlyPages) if (!writer.WriteU64(page)) return false;
    return true;
}

static bool LoadBackend(Snapshot::Reader& reader)
{
    U64 magic = 0, pages = 0;
    U32 version = 0, count = 0;
    if (!reader.ReadU64(magic) || !reader.ReadU32(version) || !reader.ReadU32(count)) return false;
    if (magic != SNAPSHOT_MAGIC || version != SNAPSHOT_VERSION || count != gCount) return false;
    if (!reader.ReadU64(gSavedCounter) || !reader.ReadU64(pages)) return false;
    // The timers are restored and compared with the counter while the rest of the file loads.
    gCounter.Set(gSavedCounter);
    gCounter.Freeze();
    gReadOnlyPages.clear();
    for (U64 i = 0; i < pages; ++i)
    {
        U64 page = 0;
        if (!reader.ReadU64(page) || (page & (GUEST_PAGE_BYTES - 1)) != 0 || !Memory::IsRam(page)) return false;
        gReadOnlyPages.insert(page);
    }
    gRestored = true;
    return true;
}

// Called with gDeviceMutex held; returns with every vCPU in its park, or false when the machine stops.
static bool ParkCores(std::unique_lock<std::mutex>& lock)
{
    gPauseRequested.store(true);
    while (!gStop.load() && gParkedCores < CreatedCores())
    {
        KickCreatedCores();
        gWake.wait_for(lock, std::chrono::milliseconds(5));
    }
    return !gStop.load();
}

static void UnparkCores()
{
    gPauseRequested.store(false);
    gWake.notify_all();
}

static void TakeSnapshot(std::unique_lock<std::mutex>& lock, const SnapshotRequests::Token& request)
{
    const char* path = request->path.c_str();
    const U64 started = Clock::HostNanos();
    const bool parked = ParkCores(lock);
    const U64 paused = Clock::HostNanos();
    bool saved = false;
    std::string refusal;

    if (parked) gCounter.Freeze(); // the guest must not see its timeouts expire during the pause
    AdbPipe::PauseWorker(true);
    Ufs::Drain();
    Gpu::Drain();
    IrisCodec::Drain();
    Video::Poll(); // posts the replies that are ready to guest RAM and raises the line, before either is saved
    gSavedCounter = gCounter.Read();
    if (parked && SnapshotRequests::Clock::now() >= request->deadline) refusal = "request expired";
    else if (parked)
    {
        Snapshot::SaveOptions options = {};
        options.path = path;
        options.bindDisk = true;
        options.reservedFd = request->output;
        options.pagesOnly = request->pagesOnly;
        saved = IsOk(Snapshot::Save(options));
        if (!saved) refusal = Snapshot::LastError();
    }
    if (saved)
    {
        Hvf::SetLastSnapshotPath(path);
        LOG_INFO(Log::Category::Machine, "x86-jit: snapshot %s written: pause %llu ms, save %llu ms, %llu bytes", path,
                 static_cast<unsigned long long>((paused - started) / 1000000), static_cast<unsigned long long>(Snapshot::LastSaveNanos() / 1000000),
                 static_cast<unsigned long long>(Snapshot::LastInfo().fileBytes));
        Log::Flush();
    }
    else if (parked) LOG_ERROR(Log::Category::Machine, "x86-jit: snapshot %s refused: %s", path, refusal.c_str());

    AdbPipe::PauseWorker(false);
    if (parked)
    {
        gCounter.Thaw();
        gTimers.Restart();
    }
    UnparkCores();
    gRequests.Complete(request, saved, refusal);
}

static void PerformRewind(std::unique_lock<std::mutex>& lock, const SnapshotRequests::Token& request)
{
    const char* path = request->path.c_str();
    const U64 started = Clock::HostNanos();
    if (!ParkCores(lock))
    {
        UnparkCores();
        gRequests.Complete(request, false, "VM stopped while parking for rewind");
        return;
    }
    gCounter.Freeze();

    const std::string diskPath = Ufs::BackingAttached() && Ufs::BackingPath() ? Ufs::BackingPath() : "";
    bool gateClosed = false;
    Snapshot::RewindHooks rewind;
    rewind.begin = [&]
    {
        // Snapshot::Load has validated the state and staged every file. Only now discard live device work.
        lock.unlock(); // Display and device workers may need gDeviceMutex while joining.
        AdbPipe::PauseWorker(true);
        Ufs::Drain();
        Ufs::StopWorker();
        Video::StopWorker();
        Mdss::StopEngine();
        Gpu::AbandonWorker();
        GpuMetal::ReleaseGuestResources();
        ResetGate::Close();
        gateClosed = true;
        lock.lock();
        return !gStop.load();
    };
    rewind.reopenDisk = [&]
    {
        EfsOverlay::SetProvisioning(false);
        const bool readOnly = Machine::ActiveConfig().diskReadOnly;
        return IsOk(Ufs::ReopenBackingDisk()) && K250a::Attach(diskPath.c_str(), readOnly) && HwVault::Attach(diskPath.c_str(), readOnly) && !gStop.load();
    };
    rewind.failStop = [](const char* reason) { Fail(reason); };

    const Snapshot::LoadOptions options = { path, diskPath.c_str(), false, false, &rewind };
    const bool ok = IsOk(Snapshot::Load(options)) && !gStop.load();
    std::string reason;
    if (!ok) reason = Snapshot::LastError()[0] ? Snapshot::LastError() : "VM stopped during rewind";

    if (ok)
    {
        ++gRestoreEpoch; // the cores drop their translations
        gCounter.Set(gSavedCounter);
        gTimers.Restart();
        Hvf::SetLastSnapshotPath(path);
    }
    else if (!gateClosed) gCounter.Thaw(); // refused before anything changed

    if (gateClosed)
    {
        if (!ok && !gFailed.load()) Fail(reason.c_str());
        ResetGate::Open();
    }
    if (ok)
    {
        Gpu::StartWorker(gDeviceMutex, WakeDeviceLoop);
        Mdss::StartEngine(gDeviceMutex);
        Ufs::StartWorker();
        Video::StartWorker(WakeDeviceLoop);
        AdbPipe::PauseWorker(false);
    }

    const U64 elapsedMs = (Clock::HostNanos() - started) / 1000000;
    if (ok)
    {
        gLastRewindMs.store(elapsedMs, std::memory_order_release);
        LOG_INFO(Log::Category::Machine, "x86-jit: rewind %s ok (%llu ms)", path, static_cast<unsigned long long>(elapsedMs));
    }
    else LOG_ERROR(Log::Category::Machine, "x86-jit: rewind %s refused: %s", path, reason.c_str());

    UnparkCores();
    gRequests.Complete(request, ok, reason, elapsedMs);
}

// ---------------------------------------------------------------------------------------------------------------
// The Hvf interface

bool Hvf::Available()
{
#if defined(__x86_64__)
    return true;
#else
    return false;
#endif
}

const char* Hvf::LastError() { return gError; }
U64 Hvf::DistributorBase() { return Gic::SM8550_GICD_BASE; }
U64 Hvf::RedistributorBase() { return Gic::SM8550_GICR_BASE; }

// The guest's counter has the phone's rate here, so the devicetree is right as it is.
bool Hvf::PatchDeviceTree(void* bytes, U64 length)
{
    static constexpr U8 MAGIC[4] = { 0xD0, 0x0D, 0xFE, 0xED };
    return bytes != nullptr && length >= 40 && std::memcmp(bytes, MAGIC, sizeof(MAGIC)) == 0;
}

static U64 EnvironmentNumber(const char* name, U64 fallback, U64 low, U64 high)
{
    const char* text = std::getenv(name);
    return text ? std::clamp<U64>(std::strtoull(text, nullptr, 0), low, high) : fallback;
}

Status Hvf::Initialise(U32 coreCount)
{
    if (coreCount == 0 || coreCount > NUM_CORES) return Status::InvalidArgument;

    gError[0] = 0;
    gFailed.store(false);
    gStop.store(false);
    gPauseRequested.store(false);
    gFreezeRequested.store(false);
    gRestored = false;
    gReadOnlyPages.clear();
    gCount = coreCount;
    gCounter.Configure(static_cast<U32>(EnvironmentNumber("DM2Q_TIME_SCALE", 1, 1, 1000)));
    gCounter.Set(0);
    if (gCounter.Slowdown() != 1) LOG_WARN(Log::Category::Machine, "x86-jit: guest time runs %u times slower than real time (DM2Q_TIME_SCALE)", gCounter.Slowdown());

    // A native backend brings its own interrupt controller and timers; this one uses the emulator's.
    Gic::Config gic = Gic::DefaultConfig();
    gic.coreCount = coreCount;
    gic.distributorBase = DistributorBase();
    gic.redistributorBase = RedistributorBase();
    Status status = Gic::Initialise(gic);
    if (IsOk(status)) status = Timer::Initialise();
    if (!IsOk(status)) return status;

    const bool guestPac = std::getenv("DM2Q_GUEST_PAC") != nullptr;
    const U32 isar1 = SysReg::PackEncoding(3, 0, 0, 6, 1);
    for (U32 i = 0; i < coreCount; ++i)
    {
        SysReg::OverrideConstant(i, SysReg::PackEncoding(3, 0, 0, 0, 0), SM8550_MIDR[i < 8 ? i : 0]);
        SysReg::OverrideConstant(i, SysReg::PackEncoding(3, 0, 0, 0, 6), SM8550_REVIDR);
        if (!guestPac) SysReg::OverrideConstant(i, isar1, SysReg::ReadStored(i, isar1) & ~ISAR1_PAC_MASK);
    }

    const U64 codeBytes = EnvironmentNumber("DM2Q_JIT_CACHE_MB", CODE_BYTES_DEFAULT_MB, 8, 1024) << 20;
    if (!X86Jit::Initialise(&Machine::CoreAt(0), coreCount, codeBytes))
    {
        Fail("no memory for translated code");
        return Status::OutOfMemory;
    }
    X86Jit::SetProfile(std::getenv("DM2Q_JIT_PROFILE") != nullptr);
    Exception::SetWakeHandler(WakeCore);
    Rkp::SetProtectionHandler(ProtectMemory);
    gDebugPauses.store(0);
    BindDebugBridge();
    gVm = true;
    LOG_INFO(Log::Category::Machine, "x86-jit: %u vCPUs, %llu MB of code cache each, pointer authentication %s", coreCount,
             static_cast<unsigned long long>(codeBytes >> 20), guestPac ? "on" : "hidden from the guest");
    return Status::Ok;
}

void Hvf::RequestStop()
{
    gStop.store(true);
    gRequests.CancelQueued();
    gWake.notify_all();
    WakeDeviceLoop();
}

void Hvf::Shutdown()
{
    RequestStop();
    for (U32 i = 0; i < gCount; ++i)
    {
        KickCore(i);
        if (gCores[i].thread.joinable()) gCores[i].thread.join();
    }
    gTimers.Stop();
    DebugBridge::UnbindBackend();
    Exception::SetWakeHandler(nullptr);
    Clock::SetCounterSource(nullptr);
    X86Jit::Shutdown();
    gVm = false;
    gCount = 0;
}

void Hvf::RegisterSnapshot() { Snapshot::RegisterModule(Snapshot::Module::Hvf, SNAPSHOT_VERSION, Snapshot::VARIABLE_SIZE, SaveBackend, LoadBackend); }

// Translations refer to host addresses of guest RAM, which stay the same, and a load drops them anyway.
bool Hvf::UnmapRam() { return true; }
bool Hvf::RemapRam() { return gVm; }

Machine::RunResult Hvf::Run(U64 instructionBudget, Machine::SliceHook hook, void* context)
{
    Machine::RunResult result = {};
    if (gFailed.load())
    {
        result.status = Status::Fault;
        result.stopReason = gError;
        return result;
    }
    if (instructionBudget != 0 || !gVm)
    {
        result.status = Status::Unsupported;
        result.stopReason = "x86-jit has no instruction budget; use --run-seconds";
        return result;
    }

    gStop.store(false);
    ExitStats::Reset();
    gRunStartNanos = Clock::HostNanos();
    gFreezeRequested.store(false);
    gCounter.Set(gRestored ? gSavedCounter : 0);
    Clock::SetCounterSource(Hvf::VirtualCounter);
    for (U32 i = 0; i < gCount; ++i) gCores[i].created = false;

    gTimers.Start();
    Gpu::StartWorker(gDeviceMutex, WakeDeviceLoop);
    Touchscreen::SetWakeHandler(WakeDeviceLoop);
    Mdss::StartEngine(gDeviceMutex);
    Ufs::StartWorker();
    Video::StartWorker(WakeDeviceLoop);
    for (U32 i = 0; i < gCount; ++i) gCores[i].thread = std::thread(RunCore, i);
    if (gRestored) AdbPipe::PauseWorker(false); // Main paused it for the load, and nothing else resumes it

    U64 statsNanos = Clock::HostNanos();
    while (!gStop.load())
    {
        {
            const U64 asked = Clock::HostNanos();
            std::unique_lock<std::mutex> lock(gDeviceMutex);
            const U64 held = Clock::HostNanos();
            if (const auto request = gRequests.Start())
            {
                if (gFreezeRequested.exchange(false) && gCounter.Frozen()) gCounter.Thaw();
                if (request->kind == SnapshotRequests::Kind::Save) TakeSnapshot(lock, request);
                else PerformRewind(lock, request);
                if (gStop.load()) break;
            }
            if (!gCounter.Frozen())
            {
                Mdss::ServiceVsync();
                Gpu::ServiceCompletions();
                Video::Poll();
                Camera::Poll();
                Wlan::Poll();
                Qca6490::Poll();
                UsbHost::Poll();
                Glink::Service();
            }
            if (hook && !hook(context, 0)) { result.hookStopped = true; RequestStop(); }
            ExitStats::RecordService(held - asked, Clock::HostNanos() - held);
        }
        if (Clock::HostNanos() - statsNanos >= STATS_INTERVAL_NANOS)
        {
            statsNanos = Clock::HostNanos();
            std::string line;
            Hvf::StatsLine(line);
            LOG_INFO(Log::Category::Machine, "x86-jit: stats %s", line.c_str());
        }
        if (gCounter.Frozen()) WaitWhileFrozen();
        else WaitForService();
    }

    gRequests.CancelQueued();
    for (U32 i = 0; i < gCount; ++i) KickCore(i);
    { std::lock_guard<std::mutex> lock(gDeviceMutex); }
    gWake.notify_all();
    for (U32 i = 0; i < gCount; ++i) if (gCores[i].thread.joinable()) gCores[i].thread.join();
    gTimers.Stop();
    Ufs::StopWorker();
    Video::StopWorker();
    Touchscreen::SetWakeHandler(nullptr);
    Mdss::StopEngine();
    Gpu::StopWorker();

    result.status = gFailed.load() ? Status::Fault : Status::Ok;
    result.stopReason = gFailed.load() ? gError : "x86-jit execution stopped";
    result.guestNanos = Clock::GuestNanos();
    result.lastPc = Machine::CoreAt(0).pc;
    result.poweredCores = Machine::PoweredCoreCount();
    for (U32 i = 0; i < gCount; ++i) result.instructionsRetired += Machine::CoreAt(i).instructionsRetired;
    std::string profile;
    X86Jit::ProfileReport(profile);
    if (!profile.empty()) LOG_INFO(Log::Category::Machine, "x86-jit: profile\n%s", profile.c_str());
    ExitStats::Report();
    return result;
}

bool Hvf::RequestSnapshot(const char* path, bool pagesOnly)
{
    if (!gVm || !path || !path[0] || std::strlen(path) >= SNAPSHOT_PATH_CAPACITY) return false;
    const bool workingSet = Snapshot::IsWorkingSetPath(path);
    const auto request = gRequests.Submit(workingSet ? SnapshotRequests::Kind::WorkingSet : SnapshotRequests::Kind::Save, path, gStop, std::chrono::seconds(30), pagesOnly);
    if (!request) return false;
    if (workingSet)
    {
        const bool written = IsOk(Snapshot::WriteWorkingSet(path));
        gRequests.Complete(request, written);
        return written;
    }
    WakeDeviceLoop();
    return true;
}

static SnapshotRequests::Token QueueRewind(const char* path)
{
    if (!gVm) return {};
    std::lock_guard<std::mutex> lock(gRequestMutex);
    const char* target = path && path[0] ? path : gLastSnapshotPath;
    if (!target[0] || std::strlen(target) >= SNAPSHOT_PATH_CAPACITY) return {};
    auto request = gRequests.Submit(SnapshotRequests::Kind::Rewind, target, gStop);
    if (request) WakeDeviceLoop();
    return request;
}

bool Hvf::RequestRewind(const char* path) { return QueueRewind(path) != nullptr; }

bool Hvf::RewindAndWait(const char* path, U64& elapsedMs, char* errorOut, U64 errorCap)
{
    const auto request = QueueRewind(path);
    if (request) gRequests.Wait(request);
    elapsedMs = request ? request->elapsedMs : 0;
    if (errorOut && errorCap > 0)
        std::snprintf(errorOut, static_cast<size_t>(errorCap), "%s", request ? request->error.c_str() : "rewind unavailable: busy, stopped or invalid snapshot path");
    return request && request->ok;
}

void Hvf::SetLastSnapshotPath(const char* path)
{
    std::lock_guard<std::mutex> lock(gRequestMutex);
    const bool usable = path && path[0] && std::strlen(path) < SNAPSHOT_PATH_CAPACITY;
    std::snprintf(gLastSnapshotPath, sizeof(gLastSnapshotPath), "%s", usable ? path : "");
}

const char* Hvf::LastSnapshotPath() { return gLastSnapshotPath; }
U64 Hvf::LastRewindMs() { return gLastRewindMs.load(std::memory_order_acquire); }

#ifdef __linux__
// The caller holds gDeviceMutex.
static bool Thaw()
{
    gFreezeRequested.store(false);
    if (gCounter.Frozen())
    {
        gCounter.Thaw();
        gTimers.Restart();
    }
    gWake.notify_all();
    WakeDeviceLoop();
    return gVm && !gStop.load();
}

bool Hvf::FreezeGuest(U32 timeoutMs)
{
    const U64 deadline = Clock::HostNanos() + U64(timeoutMs) * 1000000ull;
    std::unique_lock<std::mutex> lock(gDeviceMutex);
    if (gCounter.Frozen()) return true;
    if (!gVm || gStop.load() || gCount == 0 || !AllCoresCreated()) return false;
    gFreezeRequested.store(true);
    // A snapshot or a rewind parks the cores too, and sets the counter: wait until it is over.
    while (gPauseRequested.load() || gParkedCores < CreatedCores())
    {
        if (gStop.load() || !gFreezeRequested.load()) return false; // ThawGuest() may have come in between
        if (Clock::HostNanos() >= deadline) { Thaw(); return false; }
        if (!gPauseRequested.load()) KickCreatedCores();
        gWake.wait_for(lock, std::chrono::milliseconds(1));
    }
    if (gStop.load() || !gFreezeRequested.load()) return false;
    gCounter.Freeze();
    return true;
}

bool Hvf::ThawGuest()
{
    std::lock_guard<std::mutex> lock(gDeviceMutex);
    return Thaw();
}

bool Hvf::GuestFrozen() { return gCounter.Frozen(); }
#endif

struct HostMemory
{
    unsigned long long peakKb;
    unsigned long long residentKb;
    unsigned long long anonymousKb;
    unsigned long long swapKb;
};

static HostMemory ReadHostMemory()
{
    HostMemory memory = {};
    std::FILE* file = std::fopen("/proc/self/status", "re");
    if (!file) return memory;
    char line[160];
    while (std::fgets(line, sizeof(line), file))
    {
        if (std::sscanf(line, "VmHWM: %llu", &memory.peakKb) == 1) continue;
        if (std::sscanf(line, "VmRSS: %llu", &memory.residentKb) == 1) continue;
        if (std::sscanf(line, "RssAnon: %llu", &memory.anonymousKb) == 1) continue;
        if (std::sscanf(line, "VmSwap: %llu", &memory.swapKb) == 1) continue;
    }
    std::fclose(file);
    return memory;
}

void Hvf::StatsLine(std::string& out)
{
    static std::mutex mutex;
    static U64 lastNanos = 0;
    static U64 lastRetired = 0;
    const HostMemory memory = ReadHostMemory();
    const U64 now = Clock::HostNanos();
    U64 retired = 0;
    X86Jit::Stats jit = {};
    for (U32 i = 0; i < gCount; ++i)
    {
        retired += __atomic_load_n(&Machine::CoreAt(i).instructionsRetired, __ATOMIC_RELAXED);
        const X86Jit::Stats one = X86Jit::StatsOf(i);
        jit.blocks += one.blocks;
        jit.fullFlushes += one.fullFlushes;
        jit.guestFlushes += one.guestFlushes;
        jit.overflows += one.overflows;
        jit.dispatches += one.dispatches;
        jit.helperCalls += one.helperCalls;
        jit.tlbFills += one.tlbFills;
        jit.shootdowns += one.shootdowns;
        jit.killedBlocks += one.killedBlocks;
    }
    double mips = 0;
    {
        std::lock_guard<std::mutex> lock(mutex);
        if (lastNanos != 0 && now > lastNanos && retired >= lastRetired) mips = static_cast<double>(retired - lastRetired) * 1000.0 / static_cast<double>(now - lastNanos);
        lastNanos = now;
        lastRetired = retired;
    }

    char text[768];
    std::snprintf(text, sizeof(text),
                  "uptime_s=%llu footprint_mb=%llu footprint_peak_mb=%llu resident_mb=%llu internal_mb=%llu compressed_mb=%llu graphics_mb=0 guest_ram_mb=%llu ",
                  static_cast<unsigned long long>(gRunStartNanos ? (now - gRunStartNanos) / NANOS_PER_SECOND : 0),
                  static_cast<unsigned long long>((memory.anonymousKb + memory.swapKb) >> 10), static_cast<unsigned long long>(memory.peakKb >> 10),
                  static_cast<unsigned long long>(memory.residentKb >> 10), static_cast<unsigned long long>(memory.anonymousKb >> 10),
                  static_cast<unsigned long long>(memory.swapKb >> 10), static_cast<unsigned long long>(Machine::ActiveConfig().ramSize >> 20));
    out += text;
    std::snprintf(text, sizeof(text), "mips=%.1f retired=%llu jit_blocks=%llu jit_flushes=%llu jit_guest_flushes=%llu jit_overflows=%llu jit_dispatches=%llu jit_helpers=%llu jit_tlb_fills=%llu jit_shootdowns=%llu jit_killed=%llu ",
                  mips, static_cast<unsigned long long>(retired), static_cast<unsigned long long>(jit.blocks), static_cast<unsigned long long>(jit.fullFlushes),
                  static_cast<unsigned long long>(jit.guestFlushes), static_cast<unsigned long long>(jit.overflows),
                  static_cast<unsigned long long>(jit.dispatches), static_cast<unsigned long long>(jit.helperCalls), static_cast<unsigned long long>(jit.tlbFills),
                  static_cast<unsigned long long>(jit.shootdowns), static_cast<unsigned long long>(jit.killedBlocks));
    out += text;
    Ufs::UsageLine(out);
    out += ' ';
    ExitStats::Line(out);
}
