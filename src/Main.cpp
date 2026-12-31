#include "Machine.hpp"
#include "Memory.hpp"
#include "Touchscreen.hpp"
#include "HostDisplay.hpp"
#include "HostKeyboard.hpp"
#include "Hvf.hpp"
#include <csignal>

#include "AdbPipe.hpp"
#include "Clock.hpp"
#include "ConsoleInput.hpp"
#include "ControlInput.hpp"
#include "DebugBridge.hpp"
#include "DiskLayers.hpp"
#include "Devices.hpp"
#include "DisplayOut.hpp"
#include "EfsOverlay.hpp"
#include "FactoryKeys.hpp"
#include "PropArea.hpp"
#include "RamDump.hpp"
#include "Scm.hpp"
#include "SePolicyRam.hpp"
#include "Snapshot.hpp"
#include "Spmi.hpp"
#include "Types.hpp"
#include "Uart.hpp"
#include "UsbHost.hpp"
#include "WallClock.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static const char* gProvisionPath = nullptr;

struct SnapshotSettings
{
    const char* loadPath;
    const char* infoPath;
    bool allowIncomplete;
    bool ignoreDisk;
};

struct DisplaySettings
{
    const char* directory;
    Types::U64 intervalNanos;
};

static SnapshotSettings gSnapshot = {};
static DisplaySettings gDisplay = {};
static Types::U64 gRunNanos = 0;
static Types::U64 gRunStart = 0;
static volatile std::sig_atomic_t gInterrupted = 0;
static const char* gConsoleInputPath = nullptr;
static const char* gControlInputPath = nullptr;
static const char* gControlSocketPath = nullptr;
static const char* gPifPropPath = nullptr;
static PropArea::PifMode gPifMode = PropArea::PifMode::Full;
static bool gSecurityPatchExplicit = false;
static std::vector<PropArea::Override> gPropOverrides;
static void InterruptRun(int) { gInterrupted = 1; }

static void RequestWindowSnapshot(int) { HostDisplay::RequestSnapshot(); }

static constexpr Types::U64 POWER_TAP_NANOS = 150000000ull;
static volatile std::sig_atomic_t gPowerTapRequested = 0;
static Types::U64 gPowerTapStart = 0;

static void RequestPowerTap(int) { gPowerTapRequested = 1; }

static void ServicePowerTap()
{
    if (gPowerTapStart == 0 && gPowerTapRequested)
    {
        gPowerTapRequested = 0;
        Spmi::SetPowerKey(true);
        gPowerTapStart = Clock::HostNanos();
        return;
    }
    if (gPowerTapStart == 0 || Clock::HostNanos() - gPowerTapStart < POWER_TAP_NANOS) return;
    Spmi::SetPowerKey(false);
    gPowerTapStart = 0;
}

static bool MainSliceHook(void* context, Types::U32 coreIndex)
{
    if (gInterrupted || (gRunNanos && Clock::HostNanos() - gRunStart >= gRunNanos)) return false;
    Touchscreen::Poll();
    ServicePowerTap();
    if (!HostDisplay::Capture()) return false;
    DisplayOut::Poll();

    return true;
}

static std::atomic<bool> gAutoPropStop{false};
static std::thread gAutoPropThread;

static void SleepAutoProp(unsigned milliseconds)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(milliseconds);
    while (!gAutoPropStop.load())
    {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) return;
        const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        std::this_thread::sleep_for(std::chrono::milliseconds(remaining < 50 ? (remaining > 0 ? remaining : 1) : 50));
    }
}

static void AutoPropWorker()
{
    if (gPropOverrides.empty()) return;

    // Poll early so /dev/__properties__ is patched right after init loads
    // build.prop (~1.5s) and strictly before zygote64 preloads android.os.Build (~4-5s).
    SleepAutoProp(800);

    unsigned attempts = 0;
    unsigned lastLogged = ~0u;
    unsigned stableAppliedPasses = 0;
    bool invalidateBeforeFirstApply = gSnapshot.loadPath != nullptr;

    while (!gAutoPropStop.load() && attempts < 60)
    {
        if (!Machine::IsReady())
        {
            SleepAutoProp(100);
            continue;
        }

        if (invalidateBeforeFirstApply)
        {
            PropArea::InvalidateCache();
            invalidateBeforeFirstApply = false;
        }

        const PropArea::GuestPatchResult result = PropArea::PatchGuestRam(gPropOverrides);
        if (result.areasScanned == 0)
        {
            ++attempts;
            SleepAutoProp(150);
            continue;
        }

        const unsigned applied = static_cast<unsigned>(result.patched.size());
        const unsigned total = static_cast<unsigned>(gPropOverrides.size());

        if (applied != 0 && applied != lastLogged)
        {
            LOG_INFO(Log::Category::General, "prop-area: applied %u/%u overrides (areas_scanned=%u)", applied, total,
                     result.areasScanned);
            lastLogged = applied;
            stableAppliedPasses = 0;
        }
        else if (applied != 0 && applied == lastLogged)
        {
            ++stableAppliedPasses;
        }

        if ((result.notFound.empty() && result.failed.empty()) ||
            (stableAppliedPasses >= 3 && result.areasScanned >= 100u))
        {
            if (lastLogged != applied)
            {
                LOG_INFO(Log::Category::General, "prop-area: applied %u/%u overrides (areas_scanned=%u)", applied, total,
                         result.areasScanned);
            }
            if (!result.notFound.empty())
            {
                LOG_INFO(Log::Category::General, "prop-area: settled with %u/%u applied (%zu optional/absent prop(s))",
                         applied, total, result.notFound.size());
            }
            return;
        }

        ++attempts;
        SleepAutoProp(attempts < 15 ? 250 : 1000);
    }
}

// Config::useHvf selects this one: the backend that runs guest code at full speed on this kind of host.
#ifdef __linux__
static constexpr const char* NATIVE_BACKEND = "x86-jit";
static constexpr const char* NATIVE_BACKEND_DETAIL = "x86-jit (AArch64 -> x86-64 translation)";
#else
static constexpr const char* NATIVE_BACKEND = "hvf";
static constexpr const char* NATIVE_BACKEND_DETAIL = "hvf (native ARM64)";
#endif

static const char* USAGE =
    "usage: dm2q-emu [options]\n"
#ifdef __linux__
    "  --backend NAME     auto, x86-jit (AArch64 -> x86-64 translation), or interpreter\n"
    "  --display MODE     window (default) publishes frames to /dev/shm/dm2q-<slot>-fb; headless does the same when\n"
    "                     DM2Q_FB_SHM, DM2Q_SHM_FB_NAME or DM2Q_SLOT is set, and is off otherwise\n"
    "  --shm-fb NAME      publish frames to /dev/shm/NAME, the same as DM2Q_FB_SHM=NAME\n"
#else
    "  --backend NAME     auto, hvf, or interpreter\n"
    "  --display MODE     window (macOS default) or headless\n"
#endif
    "  --gpu-backend NAME vulkan (Linux), metal (macOS), or cpu; overrides DM2Q_GPU_BACKEND\n"
    "  --gpu-index N      Vulkan GPU to render on, 0 to 9; overrides DM2Q_GPU_INDEX\n"
    "  --run-seconds N    stop after N wall-clock seconds, 0 means unlimited\n"
    "  --arm32            interpret ARM32 userspace on CPU 0 (native backends; on macOS with Samsung RKP)\n"
    "  --samsung-rkp      enable the experimental Samsung RKP firmware model, which the stock kernel needs (native backends)\n"
    "  --boot-tz          cold-boot the real TrustZone image directly on the interpreter, bypassing XBL (implies --boot-chain);\n"
    "  --boot-chain       boot the real firmware from --disk, starting after the boot rom, instead of loading a kernel;\n"
    "                     uses the SM8550 DDR map at 0x80000000 and the interpreter backend\n"
    "  --break-pc ADDR    DIAGNOSTIC: stop a software-backend core when it reaches ADDR; add --dump for its registers\n"
    "  --break-dump xN    DIAGNOSTIC: at the --break-pc stop, print memory at the address held in register xN, or at a literal ADDR\n"
    "  --break-dump-bytes N  DIAGNOSTIC: how many bytes --break-dump prints (default 128)\n"
    "  --watch ADDR       DIAGNOSTIC: log every software-backend store that touches the word at ADDR\n"
    "  --trace-from ADDR  DIAGNOSTIC: start logging every instruction when a software-backend core first reaches ADDR\n"
    "  --break-hit N      DIAGNOSTIC: stop on the Nth arrival at --break-pc instead of the first\n"
    "  --break-reg xN=V   DIAGNOSTIC: only count --break-pc arrivals where register xN holds V\n"
    "  --kernel PATH      arm64 Image to boot\n"
    "  --dtb PATH         flattened devicetree blob\n"
    "  --initrd PATH      initramfs image loaded into guest RAM and announced in /chosen\n"
    "  --disk PATH        raw image backing the ufs device\n"
    "  --disk-base PATH   an image below --disk that is only read; --disk then holds just the changed blocks and may be missing\n"
    "                     or empty. Repeat it for more layers, lowest first\n"
    "  --disk-read-only   open the ufs backing image without write access\n"
    "  --adb              bring the adb debug transport up: two geni serial engines are added to the\n"
    "                     devicetree, a generated initramfs segment carries the debug properties, and\n"
    "                     adb reaches the guest at 127.0.0.1:5663. The guest relay itself comes from\n"
    "                     tools/adb-relay-inject.py, run once against your own disk clone. A debug\n"
    "                     instrument, off by default.\n"
    "  --hostlinkd        enable non-USB hostlinkd GENI serial transport (DTB serial engines only;\n"
    "                     NO ro.debuggable=1, NO adb_debug.prop, NO adb_keys, NO force_debuggable)\n"
    "  --hostlinkd-socket PATH  bind a private 0700 AF_UNIX stream socket at PATH for AdbPipe port 1\n"
    "                     (/dev/ttyHS2); implies --hostlinkd (env DM2Q_HOSTLINKD_SOCKET)\n"
    "  --sepolicy-ram PATH  load an augmented binary SELinux policy in RAM (hvf and x86-jit; leaves disk unmodified)\n"
    "  --sepolicy-meta PATH optional JSON metadata sidecar for --sepolicy-ram (default PATH.json)\n"
    "  --sepolicy-profile PATH  kernel offsets JSON from tools/extract-kernel-offsets.py for --sepolicy-ram\n"
    "  --sepolicy-dump PATH dump the live binary SELinux policy loaded by init to PATH and disarm\n"
    "  --no-emulator-announce  disable host:emulator:<port> registration with the global host ADB server\n"
    "                     (env DM2Q_NO_EMULATOR_ANNOUNCE=1)\n"
    "  --append TEXT      kernel command line written to /chosen/bootargs in the dtb\n"
    "  --lock-state S     bootloader lock state the emulated ABL reports, locked (default) or unlocked. The ABL\n"
    "                     owns verifiedbootstate, vbmeta.* and veritymode and replaces any copies in --append;\n"
    "                     it measures the vbmeta chain on --disk for the vbmeta digest and the KeyMint root of trust\n"
    "  --ram SIZE         guest ram size, suffix K/M/G accepted\n"
    "  --ram-base ADDR    guest ram base address\n"
    "  --dtb-addr ADDR    guest physical address for the devicetree\n"
    "  --cores N          number of guest cores, default 1. the native backend runs each core on a host thread;\n"
    "                     the software backends time-slice cores on one host thread\n"
    "  --max N            instruction budget, 0 means unlimited\n"
    "  --exception-limit N  stop after N exceptions, 0 disables the fault loop guard\n"
    "  --log LEVEL        error, warn, info, debug or trace\n"
    "  --trace            log every instruction as it executes\n"
    "  --dump             dump core state and the trace ring on an unexpected stop\n"
    "  --ram-dump PATH    write raw main RAM after the run stops; refuses existing files\n"
    "  --survey-cpu-gaps  DIAGNOSTIC, off by default, and it makes the guest execute wrongly. An instruction the\n"
    "                     interpreter refuses no longer stops the machine: the guest is given an undefined\n"
    "                     instruction exception instead, so that one guest process dies on SIGILL and the boot\n"
    "                     carries on. Every refused and every undecodable encoding is counted and printed as a\n"
    "                     table at the end of the run, so one run enumerates the remaining cpu gaps. Never use\n"
    "                     this mode to judge whether the guest works\n"
    "  --snapshot-load PATH        restore a snapshot before the run starts\n"
    "  --snapshot-info PATH        print a snapshot header and exit\n"
    "  --snapshot-ignore-disk      restore even though the backing image has diverged\n"
    "  --snapshot-allow-incomplete restore although a live module has no handler\n"
    "  --provision-attestation DIR write the factory attestation keys for efs/DAK into DIR and exit\n"
    "  --keybox PATH               attestation keybox XML (<AndroidAttestation> with ecdsa and rsa <Key> entries, PEM\n"
    "                              private keys and certificate chains). The disk's efs partition is served from the\n"
    "                              copy-on-write sidecar DISK.efs-overlay, never from the image file, and its /DAK\n"
    "                              is provisioned from this keybox whenever the keybox changes. Without it the\n"
    "                              public AOSP soft attestation keys are used (tools/macos/aosp-keybox.xml); their\n"
    "                              certificates chain to the AOSP test root, not to Google's attestation root\n"
    "  --security-patch YYYY-MM-DD optional KeyMint/StrongBox attestation security patch override (os/vendor/boot)\n"
    "  --prop KEY=VALUE           override a guest Android system property out-of-guest in the live\n"
    "                              /dev/__properties__ prop_area (repeatable, e.g. ro.product.model=SM-S916B)\n"
    "  --pif-prop PATH            load a pif.prop / custom.pif.prop and override its mapped guest properties\n"
    "                              out-of-guest; SECURITY_PATCH also drives KeyMint when --security-patch is unset\n"
    "  --pif-mode MODE            pif.prop override mode: full (default), minimal, samsung-safe, or numeric-pif\n"
    "  --display-out DIR           write the frame the display controller scans out to DIR as numbered PNG files,\n"
    "                              composed from the SSPP pipes and layer mixers the guest latched at its last\n"
    "                              commit, plus DIR/frames.tsv describing every capture. No host window is opened\n"
    "  --display-out-interval MS   capture at most once per MS milliseconds of guest time, default 1000. The last\n"
    "                              commit before the run ends is always captured\n"
    "  --window-snapshot PATH      with --display window, write what the window shows to PATH as a PNG each time\n"
    "                              the process receives SIGUSR1\n"
    "  --console-input FIFO        feed bytes written to the named pipe FIFO into the console uart receive fifo.\n"
    "                              With --adb the ROM's own debug console shell runs there; its output is the console log\n"
    "  --control FIFO              read input commands from the named pipe FIFO, one per line, in panel pixels:\n"
    "                              tap X Y, hold X Y MS, swipe X1 Y1 X2 Y2 [MS], down X Y, up X Y, power [MS], sleep MS,\n"
    "                              snapshot PATH (native backend: pause, write PATH, clone the disk to PATH.disk, resume),\n"
    "                              snapshot PATH.ram.ws (Linux: list the guest RAM used since the restore; see Snapshot.cpp),\n"
    "                              rewind [PATH] (native backend: in-process rewind to PATH or last snapshot),\n"
    "                              volup [MS], voldown [MS], ram-dump PATH, screenshot PATH, ping\n"
    "  --control-socket PATH       accept the --control commands on a unix socket at PATH, answering each line with\n"
    "                              ok or error: REASON; tools/dm2q-ctl.py drives it\n"
    "  window shortcuts            Ctrl+Option+P power (hold for long press; wakes a sleeping screen),\n"
    "                              Ctrl+Option+Up/Down volume, Ctrl+Option+H home, Ctrl+Option+B back,\n"
    "                              keyboard typing + Cmd+V paste passthrough; SIGUSR2 taps power\n"
    "  --clock MODE       what the phone's real-time clock shows. live (default): the host's time, also after a restore.\n"
    "                     frozen: the snapshot's time plus the time run since, for a deterministic replay\n"
    "  --help             print this text\n";

static Types::U64 ParseNumber(const char* text, bool& valid)
{
    valid = false;

    if (!text || text[0] == 0) return 0;

    char* end = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 0);

    if (end == text) return 0;

    Types::U64 scale = 1;

    if (*end == 'k' || *end == 'K') scale = 1024ULL;
    else if (*end == 'm' || *end == 'M') scale = 1024ULL * 1024ULL;
    else if (*end == 'g' || *end == 'G') scale = 1024ULL * 1024ULL * 1024ULL;
    else if (*end != 0) return 0;

    valid = true;

    return static_cast<Types::U64>(value) * scale;
}

static bool ParseLevel(const char* text, Log::Level& level)
{
    if (!text) return false;

    static const char* NAMES[] = { "error", "warn", "info", "debug", "trace" };
    static const Log::Level LEVELS[] = { Log::Level::Error, Log::Level::Warn, Log::Level::Info, Log::Level::Debug, Log::Level::Trace };

    for (Types::U32 index = 0; index < 5; ++index)
    {
        if (std::strcmp(text, NAMES[index]) != 0) continue;

        level = LEVELS[index];

        return true;
    }

    std::fprintf(stderr, "dm2q-emu: unknown log level %s\n", text);

    return false;
}

static bool NeedsValue(const char* name, int index, int count)
{
    if (index + 1 < count) return true;

    std::fprintf(stderr, "dm2q-emu: %s needs a value\n", name);

    return false;
}

static bool WriteRamDump(const char* path, const Machine::Config& config)
{
    const bool ok = RamDump::Write(path, config.ramBase, config.ramSize);
    if (ok) std::printf("ram-dump  %s base=0x%llx bytes=0x%llx\n", path,
                        static_cast<unsigned long long>(config.ramBase), static_cast<unsigned long long>(config.ramSize));
    return ok;
}

#ifdef __linux__
static bool FramebufferRequested()
{
    for (const char* name : { "DM2Q_FB_SHM", "DM2Q_SHM_FB_NAME", "DM2Q_SLOT" })
    {
        const char* value = std::getenv(name);
        if (value && value[0] != '\0') return true;
    }
    return false;
}
#endif

int main(int argc, char** argv)
{
#ifdef __linux__
    // macOS sets SO_NOSIGPIPE per socket. Linux has no such option, and not every send passes MSG_NOSIGNAL.
    std::signal(SIGPIPE, SIG_IGN);
#endif

    Machine::Config config = Machine::DefaultConfig();
    config.useHvf = Hvf::Available();
    bool window = HostDisplay::Available();
    Types::U64 budget = 0;
    bool valid = false;
    const char* ramDumpPath = nullptr;

    gSnapshot = {};
    gDisplay = {};
    gDisplay.intervalNanos = DisplayOut::DEFAULT_INTERVAL_NANOS;
    SePolicyRam::Register();

    for (int index = 1; index < argc; ++index)
    {
        const char* argument = argv[index];

        if (std::strcmp(argument, "--ram-dump") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            ramDumpPath = argv[++index];
            continue;
        }
        if (std::strcmp(argument, "--backend") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            const char* backend = argv[++index];
            config.useHvf = false;
            if (std::strcmp(backend, NATIVE_BACKEND) == 0) config.useHvf = true;
            else if (std::strcmp(backend, "auto") == 0) config.useHvf = Hvf::Available();
            else if (std::strcmp(backend, "interpreter") != 0)
            {
                std::fprintf(stderr, "dm2q-emu: --backend %s must be auto, %s, or interpreter\n", backend, NATIVE_BACKEND);
                return 2;
            }
            continue;
        }
        // The GPU backends read these variables when they start, after argument parsing.
        if (std::strcmp(argument, "--gpu-backend") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            const char* backend = argv[++index];
            if (std::strcmp(backend, "vulkan") != 0 && std::strcmp(backend, "cpu") != 0 && std::strcmp(backend, "metal") != 0)
            {
                std::fprintf(stderr, "dm2q-emu: --gpu-backend %s must be vulkan, cpu, or metal\n", backend);
                return 2;
            }
#ifdef __APPLE__
            const char* foreign = "vulkan";
#else
            const char* foreign = "metal";
#endif
            if (std::strcmp(backend, foreign) == 0)
                std::fprintf(stderr, "dm2q-emu: --gpu-backend %s is not available on this platform, rendering on the CPU\n", backend);
            setenv("DM2Q_GPU_BACKEND", backend, 1);
            continue;
        }
        if (std::strcmp(argument, "--gpu-index") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            const char* gpu = argv[++index];
            if (gpu[0] < '0' || gpu[0] > '9' || gpu[1] != '\0')
            {
                std::fprintf(stderr, "dm2q-emu: --gpu-index %s must be a single digit\n", gpu);
                return 2;
            }
            setenv("DM2Q_GPU_INDEX", gpu, 1);
            continue;
        }
        if (std::strcmp(argument, "--display") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            const char* display = argv[++index];
            if (std::strcmp(display, "window") == 0) window = true;
            else if (std::strcmp(display, "headless") == 0) window = false;
            else return 2;
            continue;
        }
#ifdef __linux__
        if (std::strcmp(argument, "--shm-fb") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            setenv("DM2Q_FB_SHM", argv[++index], 1);
            continue;
        }
#endif
        if (std::strcmp(argument, "--arm32") == 0)
        {
            config.interpretArm32 = true;
            continue;
        }
        if (std::strcmp(argument, "--samsung-rkp") == 0)
        {
            config.samsungRkp = true;
            continue;
        }
        if (std::strcmp(argument, "--boot-chain") == 0)
        {
            config.bootChain = true;
            continue;
        }
        if (std::strcmp(argument, "--boot-tz") == 0)
        {
            config.bootChain = true;
            config.bootTz = true;
            continue;
        }
        if (std::strcmp(argument, "--break-pc") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            config.breakPc = ParseNumber(argv[++index], valid);
            if (!valid) return 2;
            continue;
        }
        if (std::strcmp(argument, "--break-dump") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            const char* name = argv[++index];
            if (name[0] == 'x') config.breakDumpRegister = static_cast<Types::I32>(ParseNumber(name + 1, valid));
            else config.breakDumpAddress = ParseNumber(name, valid);
            if (!valid) return 2;
            continue;
        }
        if (std::strcmp(argument, "--break-dump-bytes") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            config.breakDumpBytes = ParseNumber(argv[++index], valid);
            if (!valid) return 2;
            continue;
        }
        if (std::strcmp(argument, "--watch") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            config.watchAddress = ParseNumber(argv[++index], valid);
            if (!valid) return 2;
            continue;
        }
        if (std::strcmp(argument, "--trace-from") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            config.traceFromPc = ParseNumber(argv[++index], valid);
            if (!valid) return 2;
            continue;
        }
        if (std::strcmp(argument, "--break-hit") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            config.breakHit = ParseNumber(argv[++index], valid);
            if (!valid || config.breakHit == 0) return 2;
            continue;
        }
        if (std::strcmp(argument, "--break-reg") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            const char* name = argv[++index];
            const char* equals = std::strchr(name, '=');
            if (name[0] != 'x' || equals == nullptr || equals == name + 1) return 2;
            config.breakRegister = static_cast<Types::I32>(std::atoi(name + 1));
            config.breakRegisterValue = ParseNumber(equals + 1, valid);
            if (!valid) return 2;
            continue;
        }
        if (std::strcmp(argument, "--run-seconds") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            gRunNanos = ParseNumber(argv[++index], valid) * 1000000000ULL;
            if (!valid) return 2;
            continue;
        }
        if (std::strcmp(argument, "--help") == 0)
        {
            std::fputs(USAGE, stdout);
            return 0;
        }

        if (std::strcmp(argument, "--trace") == 0)
        {
            config.traceInstructions = true;
            config.traceRing = true;
            continue;
        }

        if (std::strcmp(argument, "--dump") == 0)
        {
            config.dumpOnStop = true;
            config.traceRing = true;
            continue;
        }

        if (std::strcmp(argument, "--survey-cpu-gaps") == 0)
        {
            config.surveyCpuGaps = true;
            continue;
        }

        if (std::strcmp(argument, "--kernel") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            config.kernelPath = argv[++index];
            continue;
        }

        if (std::strcmp(argument, "--dtb") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            config.dtbPath = argv[++index];
            continue;
        }

        if (std::strcmp(argument, "--initrd") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            config.initrdPath = argv[++index];
            continue;
        }

        if (std::strcmp(argument, "--disk") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            config.diskPath = argv[++index];
            continue;
        }

        if (std::strcmp(argument, "--disk-base") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            DiskLayers::AddBase(argv[++index]);
            continue;
        }

        if (std::strcmp(argument, "--disk-read-only") == 0)
        {
            config.diskReadOnly = true;
            continue;
        }

        if (std::strcmp(argument, "--adb") == 0)
        {
            config.adbTransport = true;
            continue;
        }

        if (std::strcmp(argument, "--hostlinkd") == 0)
        {
            config.hostlinkdTransport = true;
            continue;
        }

        if (std::strcmp(argument, "--hostlinkd-socket") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            config.hostlinkdTransport = true;
            config.hostlinkdSocketPath = argv[++index];
            continue;
        }

        if (std::strcmp(argument, "--no-emulator-announce") == 0)
        {
            UsbHost::SetNoEmulatorAnnounce(true);
            continue;
        }

        if (std::strcmp(argument, "--lock-state") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;

            const char* value = argv[++index];

            if (std::strcmp(value, "locked") == 0)
            {
                config.bootloaderUnlocked = false;
            }
            else if (std::strcmp(value, "unlocked") == 0)
            {
                config.bootloaderUnlocked = true;
            }
            else
            {
                std::fprintf(stderr, "--lock-state takes locked or unlocked, not %s\n", value);
                return 2;
            }

            continue;
        }

        if (std::strcmp(argument, "--append") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            config.commandLine = argv[++index];
            continue;
        }

        if (std::strcmp(argument, "--ram") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            config.ramSize = ParseNumber(argv[++index], valid);
            if (!valid) return 2;
            continue;
        }

        if (std::strcmp(argument, "--ram-base") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            config.ramBase = ParseNumber(argv[++index], valid);
            if (!valid) return 2;
            continue;
        }

        if (std::strcmp(argument, "--dtb-addr") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            config.dtbAddress = ParseNumber(argv[++index], valid);
            if (!valid) return 2;
            continue;
        }

        if (std::strcmp(argument, "--cores") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            config.coreCount = static_cast<Types::U32>(ParseNumber(argv[++index], valid));
            if (!valid) return 2;
            continue;
        }

        if (std::strcmp(argument, "--max") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            budget = ParseNumber(argv[++index], valid);
            if (!valid) return 2;
            continue;
        }

        if (std::strcmp(argument, "--exception-limit") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            config.exceptionLimit = static_cast<Types::U32>(ParseNumber(argv[++index], valid));
            if (!valid) return 2;
            continue;
        }

        const bool clockWithValue = std::strncmp(argument, "--clock=", 8) == 0;
        if (clockWithValue || std::strcmp(argument, "--clock") == 0)
        {
            if (!clockWithValue && !NeedsValue(argument, index, argc)) return 2;
            const char* mode = clockWithValue ? argument + 8 : argv[++index];
            if (std::strcmp(mode, "live") == 0) WallClock::SetMode(WallClock::Mode::Live);
            else if (std::strcmp(mode, "frozen") == 0) WallClock::SetMode(WallClock::Mode::Frozen);
            else
            {
                std::fprintf(stderr, "--clock takes live or frozen, not %s\n", mode);
                return 2;
            }
            continue;
        }

        if (std::strcmp(argument, "--log") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            if (!ParseLevel(argv[++index], config.logLevel)) return 2;
            continue;
        }

        if (std::strcmp(argument, "--snapshot-load") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            gSnapshot.loadPath = argv[++index];
            continue;
        }

        if (std::strcmp(argument, "--snapshot-info") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            gSnapshot.infoPath = argv[++index];
            continue;
        }

        if (std::strcmp(argument, "--provision-attestation") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            gProvisionPath = argv[++index];
            continue;
        }

        if (std::strcmp(argument, "--keybox") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;

            const char* keybox = argv[++index];

            if (!EfsOverlay::SetKeybox(keybox))
            {
                std::fprintf(stderr, "dm2q-emu: --keybox %s is not a readable keybox XML with an ecdsa or rsa key\n", keybox);
                return 2;
            }

            continue;
        }

        if (std::strcmp(argument, "--security-patch") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;

            const char* patch = argv[++index];
            unsigned int year = 0, month = 0, day = 0;
            if (std::strlen(patch) != 10 || patch[4] != '-' || patch[7] != '-' ||
                std::sscanf(patch, "%4u-%2u-%2u", &year, &month, &day) != 3 ||
                year < 2015 || year > 2099 || month < 1 || month > 12 || day < 1 || day > 31)
            {
                std::fprintf(stderr, "dm2q-emu: --security-patch %s must be YYYY-MM-DD\n", patch);
                return 2;
            }

            const Types::U32 osPatch = static_cast<Types::U32>(year * 100u + month);
            const Types::U32 fullPatch = static_cast<Types::U32>(year * 10000u + month * 100u + day);
            gSecurityPatchExplicit = true;
            Scm::SetSecurityPatchOverride(osPatch, fullPatch);
            LOG_INFO(Log::Category::General, "keymint: security patch override active os=%u full=%u", osPatch, fullPatch);
            continue;
        }

        if (std::strcmp(argument, "--prop") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;

            const char* spec = argv[++index];
            const char* equals = std::strchr(spec, '=');
            if (equals == nullptr || equals == spec)
            {
                std::fprintf(stderr, "dm2q-emu: --prop expects KEY=VALUE, not %s\n", spec);
                return 2;
            }

            std::string name(spec, static_cast<size_t>(equals - spec));
            std::string value(equals + 1);
            bool updated = false;
            for (PropArea::Override& entry : gPropOverrides)
            {
                if (entry.name != name) continue;
                entry.value = value;
                updated = true;
                break;
            }
            if (!updated)
            {
                PropArea::Override entry;
                entry.name = name;
                entry.value = value;
                gPropOverrides.push_back(entry);
            }
            continue;
        }

        if (std::strcmp(argument, "--pif-prop") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            gPifPropPath = argv[++index];
            continue;
        }

        if (std::strcmp(argument, "--pif-mode") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            const char* mode = argv[++index];
            if (!PropArea::ParsePifMode(mode, gPifMode))
            {
                std::fprintf(stderr,
                             "dm2q-emu: --pif-mode %s must be full, minimal, samsung-safe, or numeric-pif\n", mode);
                return 2;
            }
            continue;
        }

        if (std::strcmp(argument, "--display-out") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            gDisplay.directory = argv[++index];
            continue;
        }

        if (std::strcmp(argument, "--console-input") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            gConsoleInputPath = argv[++index];
            continue;
        }

        if (std::strcmp(argument, "--control") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            gControlInputPath = argv[++index];
            continue;
        }

        if (std::strcmp(argument, "--control-socket") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            gControlSocketPath = argv[++index];
            continue;
        }

        if (std::strcmp(argument, "--window-snapshot") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            HostDisplay::SetSnapshotPath(argv[++index]);
            continue;
        }

        if (std::strcmp(argument, "--display-out-interval") == 0)
        {
            if (!NeedsValue(argument, index, argc)) return 2;
            gDisplay.intervalNanos = ParseNumber(argv[++index], valid) * 1000000ULL;
            if (!valid) return 2;
            continue;
        }

        if (std::strcmp(argument, "--snapshot-ignore-disk") == 0)
        {
            gSnapshot.ignoreDisk = true;
            continue;
        }

        if (std::strcmp(argument, "--snapshot-allow-incomplete") == 0)
        {
            gSnapshot.allowIncomplete = true;
            continue;
        }

        if (DebugBridge::DispatchCliArg(index, argc, argv))
        {
            continue;
        }

        std::fprintf(stderr, "dm2q-emu: unknown argument %s\n", argument);
        std::fputs(USAGE, stderr);

        return 2;
    }

    if (gPifPropPath != nullptr)
    {
        std::vector<PropArea::Override> pifOverrides;
        std::string pifSecurityPatch;

        if (!PropArea::ParsePifPropFile(gPifPropPath, pifOverrides, &pifSecurityPatch, gPifMode))
        {
            std::fprintf(stderr, "dm2q-emu: --pif-prop %s could not be read as a pif.prop file\n", gPifPropPath);
            return 2;
        }
        LOG_INFO(Log::Category::General, "prop-area: pif profile %s parsed with mode=%s (%zu override(s))",
                 gPifPropPath, PropArea::PifModeName(gPifMode), pifOverrides.size());

        if (!gSecurityPatchExplicit && !pifSecurityPatch.empty())
        {
            Types::U32 osPatch = 0;
            Types::U32 fullPatch = 0;
            if (!PropArea::ParseSecurityPatch(pifSecurityPatch.c_str(), osPatch, fullPatch))
            {
                std::fprintf(stderr, "dm2q-emu: --pif-prop SECURITY_PATCH %s must be YYYY-MM-DD\n",
                             pifSecurityPatch.c_str());
                return 2;
            }
            Scm::SetSecurityPatchOverride(osPatch, fullPatch);
            LOG_INFO(Log::Category::General,
                     "keymint: security patch override active os=%u full=%u (from --pif-prop %s)", osPatch, fullPatch,
                     gPifPropPath);
        }

        for (const PropArea::Override& entry : pifOverrides)
        {
            bool overriddenByCli = false;
            for (const PropArea::Override& existing : gPropOverrides)
            {
                if (existing.name != entry.name) continue;
                overriddenByCli = true;
                break;
            }
            if (!overriddenByCli) gPropOverrides.push_back(entry);
        }
    }

    if (gProvisionPath != nullptr)
    {
        if (!Types::IsOk(Scm::Initialise()) || !FactoryKeys::WriteAttestationFiles(gProvisionPath))
        {
            std::fprintf(stderr, "dm2q-emu: cannot write the attestation keys into %s\n", gProvisionPath);
            return 1;
        }

        std::printf("attestation keys written to %s\n", gProvisionPath);

        return 0;
    }

    if (gSnapshot.infoPath != nullptr)
    {
        Snapshot::Info info = {};

        if (!Types::IsOk(Snapshot::Describe(gSnapshot.infoPath, info)))
        {
            std::fprintf(stderr, "dm2q-emu: %s is not a readable snapshot\n", gSnapshot.infoPath);
            return 1;
        }

        std::printf("snapshot  %s\n", gSnapshot.infoPath);
        std::printf("format    %u\n", info.formatVersion);
        std::printf("modules   %u stored, %u live modules had no handler\n", info.moduleCount, info.missingCount);
        std::printf("ram       %llu pages stored\n", static_cast<unsigned long long>(info.ramPagesStored));
        std::printf("guest     %llu ns, %llu instructions retired\n", static_cast<unsigned long long>(info.guestNanos),
                    static_cast<unsigned long long>(info.instructionsRetired));
        std::printf("bytes     %llu\n", static_cast<unsigned long long>(info.fileBytes));
        std::printf("flags     %s%s%s\n", (info.flags & Snapshot::FLAG_INCOMPLETE) != 0 ? "incomplete " : "",
                    (info.flags & Snapshot::FLAG_DISK_BOUND) != 0 ? "disk-bound " : "",
                    (info.flags & Snapshot::FLAG_EXTERNAL_RAM) != 0 ? "external-ram" : "");

        return (info.flags & Snapshot::FLAG_INCOMPLETE) != 0 ? 3 : 0;
    }

    if (DiskLayers::Configured() && (!config.diskPath || config.bootChain))
    {
        std::fprintf(stderr, "dm2q-emu: --disk-base needs --disk and does not work with --boot-chain\n");
        return 2;
    }
    if (config.adbTransport && config.hostlinkdTransport)
    {
        std::fprintf(stderr, "dm2q-emu: --hostlinkd cannot be combined with --adb\n");
        return 2;
    }
    if (config.hostlinkdTransport)
    {
        const char* hlEnv = std::getenv("DM2Q_HOSTLINKD_SOCKET");
        if ((!config.hostlinkdSocketPath || config.hostlinkdSocketPath[0] == '\0') &&
            (!hlEnv || hlEnv[0] == '\0'))
        {
            std::fprintf(stderr, "dm2q-emu: --hostlinkd requires --hostlinkd-socket PATH (or DM2Q_HOSTLINKD_SOCKET)\n");
            return 2;
        }
    }
    if (config.useHvf && (budget || config.traceInstructions || config.traceRing || config.surveyCpuGaps))
    {
        std::fprintf(stderr, "dm2q-emu: instruction budgets/tracing/surveys require --backend interpreter; use --run-seconds with %s\n", NATIVE_BACKEND);
        return 2;
    }
#ifdef __linux__
    // The Linux display opens no window; it feeds the framebuffer ring and ctl.sock screenshots.
    if (!window) window = FramebufferRequested();
#endif
    if (window && !HostDisplay::Available())
    {
        std::fprintf(stderr, "dm2q-emu: window display requires macOS\n");
        return 2;
    }
    EfsOverlay::SetProvisioning(gSnapshot.loadPath == nullptr);
    if (gSnapshot.loadPath != nullptr && config.useHvf) AdbPipe::PauseWorker(true);
    config.restoring = gSnapshot.loadPath != nullptr;
    const Types::Status status = Machine::Initialise(config);

    if (!Types::IsOk(status))
    {
        std::fprintf(stderr, "dm2q-emu: bring-up failed at stage %s: %s (%s)\n", Machine::StageName(Machine::FailedStage()),
                     Machine::FailureReason(), Types::StatusName(status));
        Machine::Shutdown();

        return 1;
    }

    const Machine::BootInfo& boot = Machine::Boot();

    std::printf("entry     0x%016llx\n", static_cast<unsigned long long>(boot.entryPoint));
    std::printf("dtb       0x%016llx (%llu bytes)\n", static_cast<unsigned long long>(boot.dtbAddress),
                static_cast<unsigned long long>(boot.dtbBytes));
    std::printf("cmdline   %s\n", config.commandLine ? config.commandLine : "");

    if (Devices::DiskAttached()) std::printf("disk      %s\n", Devices::DiskPath());

    if (boot.initrdBytes != 0)
    {
        std::printf("initrd    0x%016llx-0x%016llx (%llu bytes)\n", static_cast<unsigned long long>(boot.initrdAddress),
                    static_cast<unsigned long long>(boot.initrdAddress + boot.initrdBytes),
                    static_cast<unsigned long long>(boot.initrdBytes));
    }

    if (gSnapshot.loadPath != nullptr)
    {
        Snapshot::LoadOptions loadOptions = {};

        loadOptions.path = gSnapshot.loadPath;
        loadOptions.diskPath = nullptr;
        loadOptions.allowIncomplete = gSnapshot.allowIncomplete;
        loadOptions.ignoreDisk = gSnapshot.ignoreDisk;

        if (config.useHvf) Hvf::UnmapRam();
        const Types::Status loaded = Snapshot::Load(loadOptions);
        const bool remapped = !Types::IsOk(loaded) || !config.useHvf || Hvf::RemapRam();

        if (!Types::IsOk(loaded) || !remapped)
        {
            std::fprintf(stderr, "dm2q-emu: snapshot %s refused: %s (%s)\n", gSnapshot.loadPath,
                         !Types::IsOk(loaded) ? Snapshot::LastError() : Hvf::LastError(),
                         Types::StatusName(!Types::IsOk(loaded) ? loaded : Types::Status::Fault));
            Machine::Shutdown();

            return 1;
        }

        if (config.useHvf) Hvf::SetLastSnapshotPath(gSnapshot.loadPath);

        std::printf("restored  %s in %llu ms, %llu pages of guest RAM, %llu ns of guest time\n", gSnapshot.loadPath,
                    static_cast<unsigned long long>(Snapshot::LastLoadNanos() / 1000000ULL),
                    static_cast<unsigned long long>(Snapshot::LastInfo().ramPagesStored),
                    static_cast<unsigned long long>(Snapshot::LastInfo().guestNanos));
        PropArea::InvalidateCache();
        DebugBridge::SetSnapshotRestored(true);
    }

    if (gDisplay.directory != nullptr && !Types::IsOk(DisplayOut::Start(gDisplay.directory, gDisplay.intervalNanos)))
    {
        std::fprintf(stderr, "dm2q-emu: --display-out %s could not be opened for writing\n", gDisplay.directory);
        Machine::Shutdown();

        return 1;
    }

    Machine::SetSliceHook(MainSliceHook, nullptr);

    std::signal(SIGINT, InterruptRun);
    std::signal(SIGTERM, InterruptRun);
    std::signal(SIGUSR1, RequestWindowSnapshot);
    std::signal(SIGUSR2, RequestPowerTap);
    gRunStart = Clock::HostNanos();
    if (window && !HostDisplay::Start())
    {
#ifdef __linux__
        std::fprintf(stderr, "dm2q-emu: cannot allocate the headless framebuffer\n");
#else
        std::fprintf(stderr, "dm2q-emu: cannot open desktop window; use --display headless over SSH\n");
#endif
        Machine::Shutdown();
        return 1;
    }
    std::printf("backend   %s\n", config.useHvf ? NATIVE_BACKEND_DETAIL : "interpreter");
    if (gConsoleInputPath && !ConsoleInput::Start(gConsoleInputPath))
        std::fprintf(stderr, "dm2q-emu: --console-input %s could not be opened\n", gConsoleInputPath);
    if ((gControlInputPath || gControlSocketPath) &&
        !ControlInput::Start(gControlInputPath, gControlSocketPath, config.ramBase, config.ramSize))
        std::fprintf(stderr, "dm2q-emu: the control fifo or socket could not be opened\n");
    if (!DebugBridge::DispatchStartup())
    {
        std::fprintf(stderr, "dm2q-emu: debug bridge startup failed\n");
        ControlInput::Stop();
        ConsoleInput::Stop();
        HostDisplay::Stop();
        Machine::Shutdown();
        return 1;
    }
    if (!gPropOverrides.empty())
    {
        Scm::SetAllowOverriddenDeviceIds(true);
        gAutoPropStop.store(false);
        gAutoPropThread = std::thread(AutoPropWorker);
    }
    const Machine::RunResult result = HostDisplay::Run(budget);
    gAutoPropStop.store(true);
    if (gAutoPropThread.joinable()) gAutoPropThread.join();
    DebugBridge::DispatchShutdown();
    ControlInput::Stop();
    HostKeyboard::Shutdown();
    ConsoleInput::Stop();

    Machine::ClearSliceHook();
    DisplayOut::Stop();
    HostDisplay::Stop();

    const Types::U32 ratio = Clock::AchievedRatioPerMille();

    std::printf("\n");
    std::printf("retired   %llu instructions\n", static_cast<unsigned long long>(result.instructionsRetired));
    std::printf("guest     %llu ns\n", static_cast<unsigned long long>(result.guestNanos));
    std::printf("ratio     %u.%03u x real time\n", ratio / 1000, ratio % 1000);
    std::printf("exception %llu taken\n", static_cast<unsigned long long>(result.exceptionsTaken));
    std::printf("idle      %llu waits, %llu ns skipped\n", static_cast<unsigned long long>(result.idleEvents),
                static_cast<unsigned long long>(result.idleNanos));
    std::printf("schedule  %llu rounds, %llu core slices, %u cores powered, stopped on core %u\n",
                static_cast<unsigned long long>(result.schedulerRounds), static_cast<unsigned long long>(result.coreSlices),
                result.poweredCores, result.stoppedCore);
    std::printf("furthest  0x%016llx\n", static_cast<unsigned long long>(result.furthestPc));
    std::printf("stopped   0x%016llx raw=0x%08x exit=%s status=%s\n", static_cast<unsigned long long>(result.lastPc),
                result.lastEncoding, Machine::ExitReasonName(result.exitReason), Types::StatusName(result.status));
    std::printf("reason    %s\n", result.stopReason);
    const Types::U64 transmitted = Uart::BytesTransmitted();
    std::printf("console   %llu bytes transmitted\n", static_cast<unsigned long long>(transmitted));

    if (config.surveyCpuGaps)
    {
        const Types::U32 gaps = Machine::CpuGapCount();

        std::printf("\n");
        std::printf("cpu-gaps  %u distinct encodings, %llu executions, %llu encodings dropped past the %u entry table\n", gaps,
                    static_cast<unsigned long long>(Machine::CpuGapEvents()),
                    static_cast<unsigned long long>(Machine::CpuGapsDropped()), Machine::CPU_GAP_CAPACITY);
        std::printf("cpu-gaps  survey mode was on: every line below became a guest SIGILL, so this run is not a\n");
        std::printf("cpu-gaps  statement about whether the guest boots\n");

        if (gaps == 0)
        {
            std::printf("cpu-gaps  none reached\n");
        }
        else
        {
            std::printf("%-11s %-10s %-20s %10s %4s %-18s %-18s %14s %s\n", "gap", "encoding", "mnemonic", "count", "el", "first pc",
                        "first ttbr0", "first guest ns", "first retired");
        }

        for (Types::U32 index = 0; index < gaps; ++index)
        {
            const Machine::CpuGap& gap = Machine::CpuGapAt(index);

            std::printf("%-11s 0x%08x %-20s %10llu  el%u 0x%016llx 0x%016llx %14llu %llu\n", gap.refused ? "refused" : "undecodable",
                        gap.encoding, Machine::CpuGapMnemonic(gap.encoding), static_cast<unsigned long long>(gap.count),
                        gap.exceptionLevel, static_cast<unsigned long long>(gap.firstPc),
                        static_cast<unsigned long long>(gap.firstTtbr0), static_cast<unsigned long long>(gap.firstGuestNanos),
                        static_cast<unsigned long long>(gap.firstRetired));
        }
    }

    const bool dumped = !ramDumpPath || WriteRamDump(ramDumpPath, config);
    if (!dumped) std::fprintf(stderr, "dm2q-emu: could not write RAM dump %s\n", ramDumpPath);
    Machine::Shutdown();

    return Types::IsOk(result.status) && dumped ? 0 : 1;
}
