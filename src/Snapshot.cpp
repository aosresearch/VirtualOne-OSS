#include "Snapshot.hpp"

#include "Clock.hpp"
#include "ClockController.hpp"
#include "CpuState.hpp"
#include "Devices.hpp"
#include "EfsOverlay.hpp"
#include "Exception.hpp"
#include "GeniI2c.hpp"
#include "Touchscreen.hpp"
#include "Pdc.hpp"
#include "Refgen.hpp"
#include "Qtimer.hpp"
#include "Ddrss.hpp"
#include "Qca6490.hpp"
#include "UsbHost.hpp"
#include "Shrm.hpp"
#include "Tme.hpp"
#include "Xpu.hpp"
#include "Gic.hpp"
#include "Glink.hpp"
#include "Gpu.hpp"
#include "I2c.hpp"
#include "KgslSmmu.hpp"
#include "AdbPipe.hpp"
#include "Interpreter.hpp"
#include "Irq.hpp"
#include "Kdp.hpp"
#include "Rkp.hpp"
#include "Log.hpp"
#include "Machine.hpp"
#include "Mdss.hpp"
#include "Memory.hpp"
#include "Mmu.hpp"
#include "Peripherals.hpp"
#include "Gpr.hpp"
#include "Psci.hpp"
#include "Scm.hpp"
#include "Smem.hpp"
#include "Smmu.hpp"
#include "Spmi.hpp"
#include "Spss.hpp"
#include "Ssc.hpp"
#include "StubRegions.hpp"
#include "SysReg.hpp"
#include "Timer.hpp"
#include "Tlmm.hpp"
#include "Uart.hpp"
#include "Ufs.hpp"
#include "Video.hpp"
#include "WallClock.hpp"
#include "Camera.hpp"
#include "Wlan.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>

#ifdef __APPLE__
#include <compression.h>
#include <sys/clonefile.h>
#else
#include <linux/fs.h>
#include <lz4.h>
#include <pthread.h>
#include <sys/ioctl.h>
#include <sys/uio.h>
#endif

static constexpr Types::U64 HASH_OFFSET_BASIS = 1469598103934665603ULL;
static constexpr Types::U64 HASH_PRIME = 1099511628211ULL;
static constexpr Types::U64 HEADER_BYTES = 128;
static constexpr Types::U64 HEADER_EPOCH = 88; // nanoseconds since 1970; 0 in files of older builds
static constexpr Types::U64 DIRECTORY_ENTRY_BYTES = 40;
static constexpr Types::U32 ERROR_CAPACITY = 512;
// Older snapshots have no sidecar manifest; for those, a live sidecar requires a saved counterpart.
static constexpr Types::U32 FLAG_SIDECAR_MANIFEST = 1u << 3;
struct Sidecar
{
    const char* suffix;
    Types::U32 flag;
};
static constexpr Sidecar SIDECARS[] = { { ".k250a", 1u << 4 }, { ".hwvault", 1u << 5 }, { EfsOverlay::SUFFIX, 1u << 6 } };
static constexpr Types::U64 RAM_SCAN_BYTES = static_cast<Types::U64>(Snapshot::RAM_CHUNK_PAGES) * Types::PAGE_SIZE;
static constexpr Types::U32 TIMER_CHANNEL_COUNT = static_cast<Types::U32>(Timer::Id::Count);
static constexpr Types::U64 RAM_PAGE_TERMINATOR = ~Types::U64(0);
static constexpr Types::U64 RAM_PAGE_COMPRESSED = 1ULL << 63;
static Types::U32 gCoreSlots = Snapshot::COMPACT_CORE_SLOTS;

static constexpr Types::U32 MEMORY_LEGACY_V1_VERSION = 1;
static constexpr Types::U32 MEMORY_LEGACY_LZ4_VERSION = 2;
static constexpr Types::U32 MEMORY_EXTERNAL_RAM_VERSION = 3;
static constexpr Types::U32 MEMORY_FORMAT_VERSION = MEMORY_EXTERNAL_RAM_VERSION;
static constexpr Types::U64 EXTERNAL_RAM_ALIGN = 16384ULL;
static constexpr Types::U64 EXTERNAL_RAM_CHUNK_BYTES = 4ULL << 20;
// The .ram file is read back page fault by page fault, so it has to stay in few extents. A save on top of an older .ram replaces
// whole blocks of this size, and a hole is only left for a longer run of zero pages than the gap.
static constexpr Types::U64 EXTERNAL_RAM_BLOCK_BYTES = 1ULL << 20;
static constexpr Types::U64 EXTERNAL_RAM_GAP_BYTES = 64ULL << 10;
// With SaveOptions::pagesOnly it writes the pages that the guest changed instead, and also the unchanged pages in short gaps between
// them: fewer writes for few bytes. In each chunk these extra bytes stay below the changed bytes divided by the divisor.
static constexpr Types::U64 EXTERNAL_RAM_BRIDGE_BYTES = 16ULL << 10;
static constexpr Types::U64 EXTERNAL_RAM_BRIDGE_DIVISOR = 4;
static constexpr const char* LEGACY_LZ4_ENV = "DM2Q_SNAPSHOT_LEGACY_LZ4";

static constexpr Types::U64 CORE_STATE_BYTES = 1080;

static_assert(sizeof(CpuState::Core) == CORE_STATE_BYTES,
    "CpuState::Core changed size: a snapshot written by an older build can no longer be trusted, so bump the Cpu module "
    "version in Machine.cpp and update CORE_STATE_BYTES here in the same change");

struct Registration
{
    Types::U32 version;
    Types::U64 declaredBytes;
    Snapshot::SaveFunction save;
    Snapshot::LoadFunction load;
    bool present;
};

struct DirectoryEntry
{
    Types::U32 moduleId;
    Types::U32 version;
    Types::U64 offset;
    Types::U64 payloadBytes;
    Types::U64 declaredBytes;
    Types::U64 digest;
};

struct DiskMarker
{
    Types::U64 sizeBytes;
    Types::U64 deviceId;
    Types::U64 inode;
    Types::U64 modifiedNanos;
    Types::U64 sampleDigest;
    Types::U64 sampleCount;
    Types::U64 pathDigest;
    Types::U64 attached;
    Types::U64 cloneDeviceId;
    Types::U64 cloneInode;
    Types::U64 cloneModifiedNanos;
    Types::U64 birthNanos; // 0 in older snapshots
};

using LivenessFunction = bool (*)();

struct ModuleRow
{
    const char* name;
    LivenessFunction live;
};

static bool LiveMemory()
{
    return Memory::BankCount() != 0;
}

static bool LiveAlways()
{
    return true;
}

static bool LiveInterruptFabric()
{
    return Gic::CoreCount() != 0;
}

static bool LiveIrq()
{
    return Irq::LineCount() != 0;
}

static bool LiveUart()
{
    return Uart::InterruptLine() != Irq::INVALID_LINE;
}

static bool LiveDeviceModule(Devices::Module module)
{
    if (!Devices::IsInitialised()) return false;

    return Devices::ModuleIsPresent(module);
}

static bool LiveClockController()
{
    return LiveDeviceModule(Devices::Module::ClockController);
}

static bool LiveStubRegions()
{
    return LiveDeviceModule(Devices::Module::StubRegions);
}

static bool LiveTlmm()
{
    return LiveDeviceModule(Devices::Module::Tlmm);
}

static bool LiveSpmi()
{
    return LiveDeviceModule(Devices::Module::Spmi);
}

static bool LivePeripherals()
{
    return LiveDeviceModule(Devices::Module::Peripherals);
}

static bool LiveUfs()
{
    return LiveDeviceModule(Devices::Module::Ufs);
}

// Numbers that older snapshot files used for boards this emulator does not have.
static bool LiveNever()
{
    return false;
}

static bool LiveMdss()
{
    return LiveDeviceModule(Devices::Module::Mdss);
}

static bool LiveSmem()
{
    return LiveDeviceModule(Devices::Module::Smem);
}

static bool LiveGlink()
{
    return LiveDeviceModule(Devices::Module::Glink);
}

static bool LiveSpss()
{
    return LiveDeviceModule(Devices::Module::Spss);
}

static bool LiveScm()
{
    return true;
}

static bool LiveVideo()
{
    return LiveDeviceModule(Devices::Module::Video);
}

static bool LiveGpr()
{
    return Gpr::IsInitialised();
}

static bool LiveSmmu()
{
    return LiveDeviceModule(Devices::Module::Smmu);
}

static bool LiveI2c()
{
    return LiveDeviceModule(Devices::Module::I2c);
}

static bool LiveAdbPipe()
{
    return LiveDeviceModule(Devices::Module::AdbPipe);
}

static bool LiveKgslSmmu()
{
    return LiveDeviceModule(Devices::Module::KgslSmmu);
}

static bool LiveGpu()
{
    return LiveDeviceModule(Devices::Module::Gpu);
}

static bool LivePdc()
{
    return LiveDeviceModule(Devices::Module::Pdc);
}

static bool LiveTouchscreen()
{
    return LiveDeviceModule(Devices::Module::Touchscreen);
}

static bool HvfLive()
{
    return Snapshot::ModuleRegistered(Snapshot::Module::Hvf);
}

static bool LiveGeniI2c()
{
    return LiveDeviceModule(Devices::Module::GeniI2c);
}

static bool LiveWlan()
{
    return LiveDeviceModule(Devices::Module::Wlan);
}

static bool LiveCamera()
{
    return LiveDeviceModule(Devices::Module::Camera);
}

static bool LiveRefgen()
{
    return LiveDeviceModule(Devices::Module::Refgen);
}

static bool LiveXpu()
{
    return LiveDeviceModule(Devices::Module::Xpu);
}

static bool LiveTme()
{
    return LiveDeviceModule(Devices::Module::Tme);
}

static bool LiveQtimer()
{
    return LiveDeviceModule(Devices::Module::Qtimer);
}

static bool LiveShrm()
{
    return LiveDeviceModule(Devices::Module::Shrm);
}

static bool LiveDdrss()
{
    return LiveDeviceModule(Devices::Module::Ddrss);
}

static bool LiveBluetooth()
{
    return LiveDeviceModule(Devices::Module::Bluetooth);
}

static bool LiveUsb()
{
    return LiveDeviceModule(Devices::Module::Usb);
}

static bool MpssLive()
{
    return Snapshot::ModuleRegistered(Snapshot::Module::Mpss);
}

// Only guests whose UART driver uses DMA have this state, so that other snapshots stay as they were.
static bool LiveAdbDma()
{
    return LiveAdbPipe() && AdbPipe::UsesDma();
}

// Modules that snapshots in use were saved without. When one is absent the device keeps the state it has.
static bool IsOptional(Snapshot::Module module)
{
    return module == Snapshot::Module::Mpss || module == Snapshot::Module::UfsHwkm ||
           module == Snapshot::Module::AdbDma;
}

static constexpr Snapshot::Module DEVICE_BACKED_MODULES[] =
{
    Snapshot::Module::StubRegions,
    Snapshot::Module::ClockController,
    Snapshot::Module::Tlmm,
    Snapshot::Module::Spmi,
    Snapshot::Module::Peripherals,
    Snapshot::Module::Ufs,
    Snapshot::Module::Mdss,
    Snapshot::Module::Smem,
    Snapshot::Module::Glink,
    Snapshot::Module::Spss,
    Snapshot::Module::Video,
    Snapshot::Module::Smmu,
    Snapshot::Module::I2c,
    Snapshot::Module::AdbPipe,
    Snapshot::Module::KgslSmmu,
    Snapshot::Module::Gpu,
    Snapshot::Module::GeniI2c,
    Snapshot::Module::Touchscreen,
    Snapshot::Module::Pdc,
    Snapshot::Module::Wlan,
    Snapshot::Module::Camera,
    Snapshot::Module::Refgen,
    Snapshot::Module::Xpu,
    Snapshot::Module::Tme,
    Snapshot::Module::Qtimer,
    Snapshot::Module::Shrm,
    Snapshot::Module::Ddrss,
    Snapshot::Module::Bluetooth,
    Snapshot::Module::Usb
};

static_assert(sizeof(DEVICE_BACKED_MODULES) / sizeof(DEVICE_BACKED_MODULES[0]) == Devices::MODULE_COUNT,
    "every Devices::Module needs a Snapshot::Module of its own, listed here in the same order. A device that owns "
    "guest-visible state and has no enumerator is invisible to Snapshot::Save, so the 'complete or refused' rule cannot "
    "see it and the machine silently restores that device at power-on values. Three modules reached the tree that way "
    "before this assertion existed");

static const ModuleRow MODULE_ROWS[Snapshot::MODULE_COUNT] =
{
    { "Memory", LiveMemory },
    { "Cpu", LiveAlways },
    { "Clock", LiveAlways },
    { "SysReg", LiveAlways },
    { "Mmu", LiveAlways },
    { "Exception", LiveAlways },
    { "Interpreter", LiveAlways },
    { "Psci", LiveAlways },
    { "Timer", LiveInterruptFabric },
    { "Irq", LiveIrq },
    { "Gic", LiveInterruptFabric },
    { "Uart", LiveUart },
    { "ClockController", LiveClockController },
    { "StubRegions", LiveStubRegions },
    { "Tlmm", LiveTlmm },
    { "Spmi", LiveSpmi },
    { "Peripherals", LivePeripherals },
    { "Ufs", LiveUfs },
    { "Mdss", LiveMdss },
    { "Smem", LiveSmem },
    { "Glink", LiveGlink },
    { "Spss", LiveSpss },
    { "Scm", LiveScm },
    { "Video", LiveVideo },
    { "Gpr", LiveGpr },
    { "Smmu", LiveSmmu },
    { "I2c", LiveI2c },
    { "AdbPipe", LiveAdbPipe },
    { "KgslSmmu", LiveKgslSmmu },
    { "Gpu", LiveGpu },
    { "GeniI2c", LiveGeniI2c },
    { "Touchscreen", LiveTouchscreen },
    { "Pdc", LivePdc },
    { "Rkp", LiveAlways },
    { "Kdp", LiveAlways },
    { "Hvf", HvfLive },
    { "Wlan", LiveWlan },
    { "Camera", LiveCamera },
    { "Refgen", LiveRefgen },
    { "Xpu", LiveXpu },
    { "Tme", LiveTme },
    { "Qtimer", LiveQtimer },
    { "Shrm", LiveShrm },
    { "Ddrss", LiveDdrss },
    { "Bluetooth", LiveBluetooth },
    { "Usb", LiveUsb },
    { "mpss", MpssLive },
    { "Reserved47", LiveNever },
    { "Reserved48", LiveNever },
    { "UfsHwkm", LiveUfs },
    { "Reserved50", LiveNever },
    { "AdbDma", LiveAdbDma },
    { "Reserved52", LiveNever },
    { "Reserved53", LiveNever }
};

static_assert(sizeof(MODULE_ROWS) / sizeof(MODULE_ROWS[0]) == Snapshot::MODULE_COUNT,
    "every Snapshot::Module needs a name and a liveness test, otherwise a live module with no handler would be skipped "
    "in silence and the restored machine would be subtly wrong");

static Registration gRegistrations[Snapshot::MODULE_COUNT];
static bool gInitialised = false;

static Snapshot::Info gLastInfo = {};
static Types::U64 gLastSaveNanos = 0;
static Types::U64 gLastLoadNanos = 0;
static char gLastError[ERROR_CAPACITY] = {};

static Snapshot::Module gMissing[Snapshot::MODULE_COUNT];
static Types::U32 gMissingCount = 0;

static Types::U64 gRamPagesStored = 0;

static const char* gCurrentSavePath = nullptr;
static bool gCurrentSaveExternalRam = false;
static bool gCurrentSavePagesOnly = false;
static std::string gCurrentSaveRamTmpPath;
static std::string gCurrentSaveRamFinalPath;

static const char* gCurrentLoadPath = nullptr;
static Types::U32 gCurrentLoadFlags = 0;
static Types::U32 gCurrentLoadMemoryVersion = 0;
static int gCurrentLoadRamFd = -1; // Pin the validated RAM inode through the module load.

static void SetError(const char* text)
{
    if (!text)
    {
        gLastError[0] = 0;
        return;
    }

    std::snprintf(gLastError, ERROR_CAPACITY, "%s", text);
}

static void SetErrorModule(const char* prefix, Snapshot::Module module)
{
    std::snprintf(gLastError, ERROR_CAPACITY, "%s: %s", prefix, Snapshot::ModuleName(module));
}

static Types::U64 MonotonicNanos()
{
    struct timespec now;

    if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) return 0;

    return static_cast<Types::U64>(now.tv_sec) * 1000000000ULL + static_cast<Types::U64>(now.tv_nsec);
}

static Types::U64 ModifiedNanos(const struct stat& info)
{
#ifdef __APPLE__
    const struct timespec& modified = info.st_mtimespec;
#else
    const struct timespec& modified = info.st_mtim;
#endif

    return static_cast<Types::U64>(modified.tv_sec) * 1000000000ULL + static_cast<Types::U64>(modified.tv_nsec);
}

// When the file was created, or 0 if the file system does not say.
static Types::U64 BirthNanos(int descriptor)
{
#ifdef __APPLE__
    struct stat info;

    if (fstat(descriptor, &info) != 0) return 0;

    return static_cast<Types::U64>(info.st_birthtimespec.tv_sec) * 1000000000ULL + static_cast<Types::U64>(info.st_birthtimespec.tv_nsec);
#else
    struct statx info = {};

    if (statx(descriptor, "", AT_EMPTY_PATH, STATX_BTIME, &info) != 0 || (info.stx_mask & STATX_BTIME) == 0) return 0;

    return static_cast<Types::U64>(info.stx_btime.tv_sec) * 1000000000ULL + info.stx_btime.tv_nsec;
#endif
}

static bool IsValidModule(Snapshot::Module module)
{
    return static_cast<Types::U32>(module) < Snapshot::MODULE_COUNT;
}

static void StoreLittle64(Types::U8* destination, Types::U64 value)
{
    for (Types::U32 index = 0; index < 8; ++index)
    {
        destination[index] = static_cast<Types::U8>((value >> (index * 8)) & 0xFF);
    }
}

static Types::U64 LoadLittle64(const Types::U8* source)
{
    Types::U64 value = 0;

    for (Types::U32 index = 0; index < 8; ++index)
    {
        value |= static_cast<Types::U64>(source[index]) << (index * 8);
    }

    return value;
}

static void StoreLittle32(Types::U8* destination, Types::U32 value)
{
    for (Types::U32 index = 0; index < 4; ++index)
    {
        destination[index] = static_cast<Types::U8>((value >> (index * 8)) & 0xFF);
    }
}

static Types::U32 LoadLittle32(const Types::U8* source)
{
    Types::U32 value = 0;

    for (Types::U32 index = 0; index < 4; ++index)
    {
        value |= static_cast<Types::U32>(source[index]) << (index * 8);
    }

    return value;
}

Types::U64 Snapshot::HashBytes(Types::U64 seed, const void* bytes, Types::U64 length)
{
    const Types::U8* raw = static_cast<const Types::U8*>(bytes);
    Types::U64 hash = seed;

    for (Types::U64 index = 0; index < length; ++index)
    {
        hash ^= raw[index];
        hash *= HASH_PRIME;
    }

    return hash;
}

static Types::U64 HashWord(Types::U64 seed, Types::U64 value)
{
    Types::U8 bytes[8];

    StoreLittle64(bytes, value);

    return Snapshot::HashBytes(seed, bytes, 8);
}

static bool PageIsZero(const Types::U8* page, Types::U64 length)
{
    const Types::U64* words = reinterpret_cast<const Types::U64*>(page);
    const Types::U64 count = length / 8;

    for (Types::U64 index = 0; index < count; ++index)
    {
        if (words[index] != 0) return false;
    }

    return true;
}

bool Snapshot::Writer::WriteBytes(const void* source, Types::U64 length)
{
    if (failed) return false;
    if (length == 0) return true;

    digest = Snapshot::HashBytes(digest, source, length);

    const Types::U8* raw = static_cast<const Types::U8*>(source);

    if (used + length <= Snapshot::STREAM_BUFFER_BYTES)
    {
        std::memcpy(buffer + used, raw, length);
        used = used + length;
        position = position + length;

        return true;
    }

    Types::U64 flushed = 0;

    while (flushed < used)
    {
        const ssize_t written = write(descriptor, buffer + flushed, static_cast<size_t>(used - flushed));

        if (written <= 0)
        {
            failed = true;
            return false;
        }

        flushed = flushed + static_cast<Types::U64>(written);
    }

    used = 0;

    Types::U64 sent = 0;

    while (sent < length)
    {
        const ssize_t written = write(descriptor, raw + sent, static_cast<size_t>(length - sent));

        if (written <= 0)
        {
            failed = true;
            return false;
        }

        sent = sent + static_cast<Types::U64>(written);
    }

    position = position + length;

    return true;
}

bool Snapshot::Writer::WriteU64(Types::U64 value)
{
    Types::U8 bytes[8];

    StoreLittle64(bytes, value);

    return WriteBytes(bytes, 8);
}

bool Snapshot::Writer::WriteU32(Types::U32 value)
{
    Types::U8 bytes[4];

    StoreLittle32(bytes, value);

    return WriteBytes(bytes, 4);
}

bool Snapshot::Writer::Failed() const
{
    return failed;
}

bool Snapshot::Reader::ReadBytes(void* destination, Types::U64 length)
{
    const Types::U8* taken = Take(length);

    if (!taken) return false;

    std::memcpy(destination, taken, length);

    return true;
}

bool Snapshot::Reader::ReadU64(Types::U64& value)
{
    const Types::U8* taken = Take(8);

    if (!taken) return false;

    value = LoadLittle64(taken);

    return true;
}

bool Snapshot::Reader::ReadU32(Types::U32& value)
{
    const Types::U8* taken = Take(4);

    if (!taken) return false;

    value = LoadLittle32(taken);

    return true;
}

const Types::U8* Snapshot::Reader::Take(Types::U64 length)
{
    if (failed) return nullptr;

    if (position > limit || length > limit - position)
    {
        failed = true;
        return nullptr;
    }

    const Types::U8* result = base + position;

    position = position + length;

    return result;
}

Types::U64 Snapshot::Reader::Remaining() const
{
    if (position > limit) return 0;

    return limit - position;
}

bool Snapshot::Reader::Failed() const
{
    return failed;
}

static Types::U64 HostPageBytes()
{
    static const Types::U64 bytes = static_cast<Types::U64>(getpagesize());

    return bytes;
}

// Raw LZ4 blocks, no framing: Apple's COMPRESSION_LZ4_RAW and liblz4 blocks are the same wire format.
static size_t EncodeLz4(void* destination, size_t capacity, const void* source, size_t length)
{
#ifdef __APPLE__
    return compression_encode_buffer(static_cast<uint8_t*>(destination), capacity, static_cast<const uint8_t*>(source), length, nullptr,
                                     COMPRESSION_LZ4_RAW);
#else
    const int packed = LZ4_compress_default(static_cast<const char*>(source), static_cast<char*>(destination), static_cast<int>(length),
                                            static_cast<int>(capacity));

    return packed > 0 ? static_cast<size_t>(packed) : 0;
#endif
}

static size_t DecodeLz4(void* destination, size_t capacity, const void* source, size_t length)
{
#ifdef __APPLE__
    return compression_decode_buffer(static_cast<uint8_t*>(destination), capacity, static_cast<const uint8_t*>(source), length, nullptr,
                                     COMPRESSION_LZ4_RAW);
#else
    if (length > static_cast<size_t>(LZ4_MAX_INPUT_SIZE)) return 0;

    const int produced = LZ4_decompress_safe(static_cast<const char*>(source), static_cast<char*>(destination), static_cast<int>(length),
                                             static_cast<int>(capacity));

    return produced > 0 ? static_cast<size_t>(produced) : 0;
#endif
}

#ifdef __APPLE__
static bool ResidentPages(Types::U8* host, Types::U64 length, std::vector<char>& resident)
{
    resident.resize(static_cast<size_t>((length + HostPageBytes() - 1) / HostPageBytes()));

    return mincore(reinterpret_cast<caddr_t>(host), static_cast<size_t>(length), resident.data()) == 0;
}
#else
static constexpr char PAGE_RESIDENT = 1;
static constexpr char PAGE_PRIVATE = 2; // copied away from the backing file, or anonymous

// Linux mincore() reports neither CoW-dirty nor swapped-out pages, and a snapshot that misses either
// loses guest RAM. /proc/self/pagemap has both. If it cannot be read, every page is reported as
// resident and private, which is slower but still saves everything.
static bool ResidentPages(Types::U8* host, Types::U64 length, std::vector<char>& resident)
{
    static constexpr Types::U64 PAGEMAP_PRESENT = 1ULL << 63;
    static constexpr Types::U64 PAGEMAP_SWAPPED = 1ULL << 62;
    static constexpr Types::U64 PAGEMAP_FILE = 1ULL << 61;
    static const int pagemap = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);

    const size_t count = static_cast<size_t>((length + HostPageBytes() - 1) / HostPageBytes());

    resident.assign(count, static_cast<char>(PAGE_RESIDENT | PAGE_PRIVATE));

    if (pagemap < 0) return true;

    Types::U64 entries[1024];
    const Types::U64 firstPage = reinterpret_cast<uintptr_t>(host) / HostPageBytes();

    for (size_t done = 0; done < count;)
    {
        const size_t want = std::min<size_t>(count - done, sizeof(entries) / sizeof(entries[0]));
        const ssize_t got = pread(pagemap, entries, want * sizeof(entries[0]), static_cast<off_t>((firstPage + done) * sizeof(entries[0])));

        if (got < 0 && errno == EINTR) continue;
        if (got < static_cast<ssize_t>(sizeof(entries[0]))) return true;

        const size_t read = static_cast<size_t>(got) / sizeof(entries[0]);

        for (size_t index = 0; index < read; ++index)
        {
            const Types::U64 entry = entries[index];
            char flags = 0;

            if ((entry & PAGEMAP_SWAPPED) != 0) flags = PAGE_RESIDENT | PAGE_PRIVATE;
            else if ((entry & PAGEMAP_PRESENT) != 0) flags = (entry & PAGEMAP_FILE) != 0 ? PAGE_RESIDENT : (PAGE_RESIDENT | PAGE_PRIVATE);

            resident[done + index] = flags;
        }

        done += read;
    }

    return true;
}
#endif

static Types::U64 AlignUp(Types::U64 value, Types::U64 alignment)
{
    if (alignment == 0) return value;

    return (value + alignment - 1) & ~(alignment - 1);
}

static bool UseLegacyLz4()
{
    const char* env = std::getenv(LEGACY_LZ4_ENV);

    return env != nullptr && std::strcmp(env, "1") == 0;
}

static bool PwriteAll(int descriptor, const void* source, Types::U64 length, Types::U64 offset)
{
    const Types::U8* cursor = static_cast<const Types::U8*>(source);
    Types::U64 done = 0;

    while (done < length)
    {
        const ssize_t written = pwrite(descriptor, cursor + done, static_cast<size_t>(length - done),
                                       static_cast<off_t>(offset + done));

        if (written < 0)
        {
            if (errno == EINTR) continue;
            return false;
        }

        if (written == 0) return false;

        done += static_cast<Types::U64>(written);
    }

    return true;
}

static void CollectFileDataExtents(int descriptor, Types::U64 fileOffset, Types::U64 size,
                                   std::vector<std::pair<Types::U64, Types::U64>>& extents)
{
    extents.clear();
    if (descriptor < 0 || size == 0) return;

    const Types::U64 end = fileOffset + size;
    Types::U64 cursor = fileOffset;

    while (cursor < end)
    {
        errno = 0;
        const off_t dataPos = lseek(descriptor, static_cast<off_t>(cursor), SEEK_DATA);

        if (dataPos < 0)
        {
            if (errno == ENXIO) break;
            extents.clear();
            extents.push_back({ 0, size });
            return;
        }

        const Types::U64 dataStart = static_cast<Types::U64>(dataPos);
        if (dataStart >= end) break;

        errno = 0;
        const off_t holePos = lseek(descriptor, static_cast<off_t>(dataStart), SEEK_HOLE);
        Types::U64 dataEnd = end;

        if (holePos >= 0)
        {
            dataEnd = std::min<Types::U64>(end, static_cast<Types::U64>(holePos));
        }
        else if (errno != ENXIO)
        {
            extents.clear();
            extents.push_back({ 0, size });
            return;
        }

        if (dataEnd <= dataStart)
        {
            extents.clear();
            extents.push_back({ 0, size });
            return;
        }

        extents.push_back({ dataStart - fileOffset, dataEnd - fileOffset });
        cursor = dataEnd;
    }
}

static bool RangeHasFileData(const std::vector<std::pair<Types::U64, Types::U64>>& extents, Types::U64 start, Types::U64 length)
{
    if (extents.empty() || length == 0) return false;

    const Types::U64 end = start + length;
    auto it = std::lower_bound(extents.begin(), extents.end(), start,
                               [](const std::pair<Types::U64, Types::U64>& extent, Types::U64 key) {
                                   return extent.second <= key;
                               });

    return it != extents.end() && it->first < end;
}

static bool CloneOpenFile(int sourceFd, const char* destinationPath, Snapshot::CloneFor use);

static bool SaveMemoryLegacy(Snapshot::Writer& writer)
{
    const Types::U32 bankCount = Memory::BankCount();
    std::vector<char> resident;
    std::vector<std::pair<Types::U64, Types::U64>> dataExtents;
    Types::U8 compressed[Types::PAGE_SIZE];
    bool ok = writer.WriteU64(bankCount);

    gRamPagesStored = 0;

    for (Types::U32 bank = 0; bank < bankCount && ok; ++bank)
    {
        Types::U64 base = 0;
        Types::U64 size = 0;

        Memory::BankAt(bank, base, size);

        Types::U8* host = static_cast<Types::U8*>(Memory::HostPointer(base));

        if (!host || (size & Types::PAGE_MASK) != 0)
        {
            SetError("a guest RAM bank has no host mapping or is not a whole number of pages");
            return false;
        }

        int backingFd = -1;
        Types::U64 backingOffset = 0;
        const bool fileBacked = Memory::BankBacking(bank, backingFd, backingOffset);
        dataExtents.clear();
        if (fileBacked) CollectFileDataExtents(backingFd, backingOffset, size, dataExtents);

        ok = writer.WriteU64(base) && writer.WriteU64(size) && writer.WriteU64(Types::PAGE_SIZE);

        for (Types::U64 chunk = 0; chunk < size && ok; chunk += RAM_SCAN_BYTES)
        {
            const Types::U64 span = std::min<Types::U64>(RAM_SCAN_BYTES, size - chunk);

            if (!ResidentPages(host + chunk, span, resident))
            {
                SetError("guest RAM residency could not be queried");
                return false;
            }

            for (Types::U64 page = 0; page < span && ok; page += Types::PAGE_SIZE)
            {
                const Types::U64 guestOffset = chunk + page;
                const bool isResident = resident[page / HostPageBytes()] != 0;
                if (!isResident && (!fileBacked || !RangeHasFileData(dataExtents, guestOffset, Types::PAGE_SIZE))) continue;
                if (PageIsZero(host + guestOffset, Types::PAGE_SIZE)) continue;

                const Types::U8* source = host + guestOffset;
                const size_t packed = EncodeLz4(compressed, sizeof(compressed), source, Types::PAGE_SIZE);
                const Types::U64 number = guestOffset >> Types::PAGE_SHIFT;

                if (packed != 0 && packed < Types::PAGE_SIZE)
                {
                    ok = writer.WriteU64(number | RAM_PAGE_COMPRESSED) && writer.WriteU32(static_cast<Types::U32>(packed)) &&
                         writer.WriteBytes(compressed, packed);
                }
                else
                {
                    ok = writer.WriteU64(number) && writer.WriteBytes(source, Types::PAGE_SIZE);
                }

                ++gRamPagesStored;
            }
        }

        if (ok) ok = writer.WriteU64(RAM_PAGE_TERMINATOR);
    }

    return ok && !writer.Failed();
}

// Frees a range, which then reads as zeros.
static bool PunchHole(int descriptor, Types::U64 offset, Types::U64 length)
{
#ifdef __APPLE__
    fpunchhole_t hole = {};
    hole.fp_offset = static_cast<off_t>(offset);
    hole.fp_length = static_cast<off_t>(length);
    return fcntl(descriptor, F_PUNCHHOLE, &hole) == 0;
#else
    return fallocate(descriptor, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, static_cast<off_t>(offset),
                     static_cast<off_t>(length)) == 0;
#endif
}

// Writes the non-zero pages of host[0, length) into a hole of the .ram file, and counts them. mayHoldData(page offset)
// is false for pages known to be zero without reading them.
template <typename MayHoldData>
static bool WriteRamRange(int descriptor, const Types::U8* host, Types::U64 length, Types::U64 fileOffset,
                          const MayHoldData& mayHoldData, Types::U64& pages)
{
    Types::U64 runStart = 0;
    Types::U64 runEnd = 0;

    for (Types::U64 page = 0; page < length; page += Types::PAGE_SIZE)
    {
        if (!mayHoldData(page) || PageIsZero(host + page, Types::PAGE_SIZE)) continue;

        ++pages;
        if (runEnd != 0 && page - runEnd > EXTERNAL_RAM_GAP_BYTES)
        {
            if (!PwriteAll(descriptor, host + runStart, runEnd - runStart, fileOffset + runStart)) return false;
            runEnd = 0;
        }
        if (runEnd == 0) runStart = page;
        runEnd = page + Types::PAGE_SIZE;
    }

    return runEnd == 0 || PwriteAll(descriptor, host + runStart, runEnd - runStart, fileOffset + runStart);
}

// Writes changed pages over a clone of the older .ram file. Zeros replace older data, so they are written too, or punched out where
// there are more of them than the gap.
static bool WriteChangedRun(int descriptor, const Types::U8* host, Types::U64 length, Types::U64 fileOffset, Types::U64& bytes)
{
    Types::U64 pending = 0; // where the bytes start that are still to be written
    Types::U64 zeros = 0;   // where the zeros in front of the current page start
    const auto write = [&](Types::U64 end) {
        bytes += end - pending;
        return PwriteAll(descriptor, host + pending, end - pending, fileOffset + pending);
    };

    for (Types::U64 page = 0; page <= length; page += Types::PAGE_SIZE)
    {
        if (page < length && PageIsZero(host + page, Types::PAGE_SIZE)) continue;

        if (page - zeros > EXTERNAL_RAM_GAP_BYTES)
        {
            if (!write(zeros)) return false;
            // Without a hole they are written with what follows.
            pending = PunchHole(descriptor, fileOffset + zeros, page - zeros) ? page : zeros;
        }
        zeros = page + Types::PAGE_SIZE;
    }

    return write(length);
}

struct RamRun
{
    Types::U64 start;
    Types::U64 end;
};

// Joins neighbouring runs of one chunk, the shortest gaps first. inMemory(start, end) is false for a gap that would first be read from the
// disk: thousands of such reads, one after the other, took most of a save.
template <typename InMemory>
static void BridgeRamRuns(std::vector<RamRun>& runs, Types::U64 changedBytes, Types::U64 hostPage, const InMemory& inMemory)
{
    Types::U64 budget = changedBytes / EXTERNAL_RAM_BRIDGE_DIVISOR;

    for (Types::U64 gap = hostPage; gap <= EXTERNAL_RAM_BRIDGE_BYTES && gap <= budget && runs.size() > 1; gap += hostPage)
    {
        size_t kept = 0;

        for (size_t index = 1; index < runs.size(); ++index)
        {
            if (runs[index].start - runs[kept].end == gap && gap <= budget && inMemory(runs[kept].end, runs[index].start))
            {
                budget -= gap;
                runs[kept].end = runs[index].end;
            }
            else runs[++kept] = runs[index];
        }
        runs.resize(kept + 1);
    }
}

// Where a .ram file came from that was saved with pagesOnly: a clean base, and the pages in which it differs. The next save clones that
// base again and writes the pages of both. A clone of the file itself would take longer with each of its many pieces, and the kernel
// would first write all of it to the disk.
struct RamLineage
{
    struct stat file = {};
    int baseFd = -1; // also keeps a base that was deleted
    std::vector<Types::U64> changed[Memory::MAX_BANKS]; // a bit for each host page

    RamLineage() = default;
    RamLineage(const RamLineage&) = delete;
    RamLineage& operator=(const RamLineage&) = delete;
    ~RamLineage() { if (baseFd >= 0) close(baseFd); }
};

// A manager process may put a file with the same bytes in few pieces beside one that was saved with pagesOnly.
static constexpr const char* JOINED_RAM_SUFFIX = ".joined";

// The file that the guest runs from, and two that a manager process may still be storing. Without an entry a save clones the file itself.
static constexpr size_t RAM_LINEAGES = 3;
static std::vector<std::unique_ptr<RamLineage>> gRamLineages; // the newest is last

// The time of the last write tells a file from a later one that got the same inode.
static bool SameContents(const struct stat& one, const struct stat& other)
{
#ifdef __APPLE__
    const struct timespec &first = one.st_mtimespec, &second = other.st_mtimespec;
#else
    const struct timespec &first = one.st_mtim, &second = other.st_mtim;
#endif
    return one.st_dev == other.st_dev && one.st_ino == other.st_ino && one.st_size == other.st_size &&
           first.tv_sec == second.tv_sec && first.tv_nsec == second.tv_nsec;
}

static RamLineage* FindRamLineage(const struct stat& file)
{
    for (const auto& lineage : gRamLineages)
        if (SameContents(lineage->file, file)) return lineage.get();
    return nullptr;
}

static bool HasBit(const std::vector<Types::U64>& bits, Types::U64 index)
{
    return index / 64 < bits.size() && ((bits[index / 64] >> (index % 64)) & 1) != 0;
}

static bool SaveMemoryExternal(Snapshot::Writer& writer)
{
    if (!gCurrentSavePath || gCurrentSavePath[0] == 0)
    {
        SetError("external RAM snapshot requires an output path");
        return false;
    }

    const Types::U32 bankCount = Memory::BankCount();
    const Types::U64 hostPage = HostPageBytes();
    const Types::U64 bankAlign = std::max<Types::U64>(EXTERNAL_RAM_ALIGN, hostPage);
    const Types::U64 chunkBytes = AlignUp(EXTERNAL_RAM_CHUNK_BYTES, bankAlign);

    struct BankPlan
    {
        Types::U64 base;
        Types::U64 size;
        Types::U64 fileOffset;
        Types::U64 residentPages;
        Types::U8* host;
    };

    BankPlan plans[Memory::MAX_BANKS] = {};
    Types::U64 ramFileBytes = 0;

    for (Types::U32 bank = 0; bank < bankCount; ++bank)
    {
        Types::U64 base = 0;
        Types::U64 size = 0;

        Memory::BankAt(bank, base, size);

        Types::U8* host = static_cast<Types::U8*>(Memory::HostPointer(base));

        if (!host || (size & Types::PAGE_MASK) != 0)
        {
            SetError("a guest RAM bank has no host mapping or is not a whole number of pages");
            return false;
        }

        plans[bank].base = base;
        plans[bank].size = size;
        plans[bank].fileOffset = ramFileBytes;
        plans[bank].residentPages = 0;
        plans[bank].host = host;

        ramFileBytes += AlignUp(size, bankAlign);
    }

    const std::string ramFinalPath = std::string(gCurrentSavePath) + ".ram";
    const std::string ramTmpPath = ramFinalPath + ".tmp";

    // Fast CoW-dirty path: when every guest RAM bank is already mmap(MAP_PRIVATE)-backed
    // by the same external .ram file at the exact target offsets, clone that file, or the base that it was saved on, and only
    // rewrite what the guest changed since. The open file counts and not its path: a manager may delete a file that the guest still
    // runs from, and another file could have that name by now.
    std::string cowBasePath;
    int mappedFd = -1;
    struct stat mapped = {};
    bool useCowDirtySave = (bankCount > 0 && ramFileBytes > 0);
    for (Types::U32 bank = 0; bank < bankCount && useCowDirtySave; ++bank)
    {
        int backingFd = -1;
        Types::U64 backingOffset = 0;
        struct stat backing = {};
        useCowDirtySave = Memory::BankBacking(bank, backingFd, backingOffset) && backingOffset == plans[bank].fileOffset &&
                          fstat(backingFd, &backing) == 0 && static_cast<Types::U64>(backing.st_size) >= ramFileBytes;
        if (!useCowDirtySave) break;
        if (bank == 0)
        {
            const char* backingPath = Memory::BankBackingPath(bank);
            cowBasePath = backingPath ? backingPath : "";
            mappedFd = backingFd;
            mapped = backing;
        }
        else useCowDirtySave = SameContents(mapped, backing);
    }

    RamLineage* const parent = useCowDirtySave ? FindRamLineage(mapped) : nullptr;
    if (parent && !cowBasePath.empty())
    {
        const int joinedFd = open((cowBasePath + JOINED_RAM_SUFFIX).c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
        struct stat joined = {};
        if (joinedFd >= 0 && fstat(joinedFd, &joined) == 0 && S_ISREG(joined.st_mode) && joined.st_size == mapped.st_size)
        {
            // A clean base that has all pages already. It stays open, as a manager deletes it with the file that the guest runs from.
            close(parent->baseFd);
            parent->baseFd = joinedFd;
            for (auto& bits : parent->changed) bits.clear();
        }
        else if (joinedFd >= 0) close(joinedFd);
    }
    const int baseFd = parent ? parent->baseFd : mappedFd;
    int ramFd = -1;
    if (useCowDirtySave)
    {
        struct stat baseStat = {};
        useCowDirtySave = fstat(baseFd, &baseStat) == 0 && static_cast<Types::U64>(baseStat.st_size) >= ramFileBytes &&
                          CloneOpenFile(baseFd, ramTmpPath.c_str(), Snapshot::CloneFor::Snapshot);
        if (useCowDirtySave)
        {
            ramFd = open(ramTmpPath.c_str(), O_RDWR | O_CLOEXEC);
            if (ramFd < 0 || (static_cast<Types::U64>(baseStat.st_size) != ramFileBytes && ftruncate(ramFd, static_cast<off_t>(ramFileBytes)) != 0))
            {
                if (ramFd >= 0) close(ramFd);
                ramFd = -1;
                unlink(ramTmpPath.c_str());
                useCowDirtySave = false;
            }
        }
    }

    if (!useCowDirtySave)
    {
        ramFd = open(ramTmpPath.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (ramFd < 0)
        {
            SetError("the external RAM snapshot file could not be created");
            return false;
        }

        if (ramFileBytes > 0 && ftruncate(ramFd, static_cast<off_t>(ramFileBytes)) != 0)
        {
            close(ramFd);
            unlink(ramTmpPath.c_str());
            SetError("the external RAM snapshot file could not be sized");
            return false;
        }
    }

    gRamPagesStored = 0;
    std::atomic<bool> failed{false};
    std::atomic<int> failKind{0};

    const unsigned hwThreads = std::thread::hardware_concurrency();
    const unsigned maxWorkers = hwThreads >= 6u ? 6u : (hwThreads >= 4u ? hwThreads : 4u);

    std::unique_ptr<RamLineage> lineage;

    if (useCowDirtySave)
    {
        const bool pagesOnly = gCurrentSavePagesOnly;
        if (pagesOnly)
        {
            // The copy-on-write extent size of the staging directory is the caller's to set; the emulator does not touch it.
            lineage = std::make_unique<RamLineage>();
            lineage->baseFd = fcntl(baseFd, F_DUPFD_CLOEXEC, 0);
        }

        unsigned char dirtyMask = 0;
#ifndef __APPLE__
        dirtyMask |= static_cast<unsigned char>(PAGE_PRIVATE);
#endif
#ifdef MINCORE_MODIFIED
        dirtyMask |= static_cast<unsigned char>(MINCORE_MODIFIED);
#endif
#ifdef MINCORE_COPIED
        dirtyMask |= static_cast<unsigned char>(MINCORE_COPIED);
#endif
#ifdef MINCORE_ANONYMOUS
        dirtyMask |= static_cast<unsigned char>(MINCORE_ANONYMOUS);
#endif
        if (dirtyMask == 0) dirtyMask = 0xFF;

        Types::U64 totalDirtyHostPages = 0;
        std::atomic<Types::U64> writtenBytes{0};

        for (Types::U32 bank = 0; bank < bankCount && !failed.load(std::memory_order_acquire); ++bank)
        {
            const BankPlan& plan = plans[bank];
            if (plan.size == 0) continue;

            // Of the clone, to tell which pages were zero there.
            std::vector<std::pair<Types::U64, Types::U64>> dataExtents;
            CollectFileDataExtents(ramFd, plan.fileOffset, plan.size, dataExtents);
            // And of the file that the guest runs from: its other pages are zero, and nobody has to read them.
            std::vector<std::pair<Types::U64, Types::U64>> mappedExtents;
            if (!pagesOnly) CollectFileDataExtents(mappedFd, plan.fileOffset, plan.size, mappedExtents);

            // Changed before the guest started from this file. Each chunk has its own words of the new bits, so the workers need no lock.
            static const std::vector<Types::U64> none;
            const std::vector<Types::U64>& before = parent ? parent->changed[bank] : none;
            std::vector<Types::U64> now((plan.size + hostPage - 1) / hostPage / 64 + 1);

            const Types::U64 totalChunks = (plan.size + chunkBytes - 1) / chunkBytes;
            const unsigned workerCount = static_cast<unsigned>(std::min<Types::U64>(maxWorkers, std::max<Types::U64>(1, totalChunks)));

            std::atomic<Types::U64> nextChunk{0};
            std::atomic<Types::U64> bankDirtyHostPages{0};

            auto worker = [&]() {
                std::vector<char> resident;
                std::vector<RamRun> runs;
                Types::U64 localDirtyHost = 0;
                Types::U64 localWritten = 0;

                while (!failed.load(std::memory_order_acquire))
                {
                    const Types::U64 chunkIndex = nextChunk.fetch_add(1, std::memory_order_relaxed);
                    if (chunkIndex >= totalChunks) break;

                    const Types::U64 chunkStart = chunkIndex * chunkBytes;
                    const Types::U64 chunkLen = std::min<Types::U64>(chunkBytes, plan.size - chunkStart);

                    if (!ResidentPages(plan.host + chunkStart, chunkLen, resident))
                    {
                        int expected = 0;
                        failKind.compare_exchange_strong(expected, 1);
                        failed.store(true, std::memory_order_release);
                        return;
                    }

                    Types::U64 changedBytes = 0;
                    runs.clear();

                    for (Types::U64 off = 0; off < chunkLen; off += hostPage)
                    {
                        const Types::U64 start = chunkStart + off;
                        const Types::U64 index = start / hostPage;
                        const bool dirty = (static_cast<unsigned char>(resident[off / hostPage]) & dirtyMask) != 0;
                        if (!dirty && !HasBit(before, index)) continue;

                        if (dirty) ++localDirtyHost;
                        now[index / 64] |= 1ULL << (index % 64);
                        const Types::U64 length = std::min<Types::U64>(hostPage, chunkLen - off);
                        if (!pagesOnly)
                        {
                            const Types::U64 block = start & ~(EXTERNAL_RAM_BLOCK_BYTES - 1);
                            const Types::U64 blockEnd = std::min<Types::U64>(block + EXTERNAL_RAM_BLOCK_BYTES, plan.size);
                            // Neighbouring blocks are replaced in one go.
                            if (!runs.empty() && runs.back().end >= block) runs.back().end = blockEnd;
                            else runs.push_back({ block, blockEnd });
                            continue;
                        }

                        // Still zero, as in the older file.
                        if (!RangeHasFileData(dataExtents, start, length) && PageIsZero(plan.host + start, length)) continue;

                        changedBytes += length;
                        if (!runs.empty() && runs.back().end == start) runs.back().end += length;
                        else runs.push_back({ start, start + length });
                    }

                    const auto inMemory = [&](Types::U64 start, Types::U64 end) {
                        for (; start < end; start += hostPage)
                            if (resident[(start - chunkStart) / hostPage] == 0) return false;
                        return true;
                    };
                    if (pagesOnly) BridgeRamRuns(runs, changedBytes, hostPage, inMemory);
                    bool written = true;

                    for (const RamRun& run : runs)
                    {
                        const Types::U64 length = run.end - run.start;
                        const Types::U64 at = plan.fileOffset + run.start;
                        if (pagesOnly) written = WriteChangedRun(ramFd, plan.host + run.start, length, at, localWritten);
                        else
                        {
                            // Into a hole, so that a block gets new, contiguous space instead of patches.
                            Types::U64 pages = 0;
                            const auto mayHoldData = [&](Types::U64 page) {
                                return resident[(run.start + page - chunkStart) / hostPage] != 0 ||
                                       RangeHasFileData(mappedExtents, run.start + page, Types::PAGE_SIZE);
                            };
                            localWritten += length;
                            written = PunchHole(ramFd, at, length)
                                          ? WriteRamRange(ramFd, plan.host + run.start, length, at, mayHoldData, pages)
                                          : PwriteAll(ramFd, plan.host + run.start, length, at);
                        }
                        if (!written) break;
                    }

                    if (!written)
                    {
                        int expected = 0;
                        failKind.compare_exchange_strong(expected, 2);
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                }

                bankDirtyHostPages.fetch_add(localDirtyHost, std::memory_order_relaxed);
                writtenBytes.fetch_add(localWritten, std::memory_order_relaxed);
            };

            if (workerCount <= 1u)
            {
                worker();
            }
            else
            {
                std::vector<std::thread> threads;
                threads.reserve(workerCount);
                for (unsigned t = 0; t < workerCount; ++t) threads.emplace_back(worker);
                for (std::thread& thread : threads) thread.join();
            }

            if (lineage) lineage->changed[bank] = std::move(now);
            const Types::U64 dirtyHost = bankDirtyHostPages.load(std::memory_order_relaxed);
            totalDirtyHostPages += dirtyHost;
            plans[bank].residentPages = dirtyHost * (hostPage / Types::PAGE_SIZE);
            gRamPagesStored += plans[bank].residentPages;
        }

        if (!failed.load(std::memory_order_acquire))
        {
            LOG_INFO(Log::Category::Machine, "snapshot: fast cow-dirty external RAM save from %s%s (%llu dirty host pages, %.1f MB written)",
                     parent ? "the base of " : "", cowBasePath.c_str(), static_cast<unsigned long long>(totalDirtyHostPages),
                     static_cast<double>(writtenBytes.load(std::memory_order_relaxed)) / (1024.0 * 1024.0));
        }
    }
    else
    {
        for (Types::U32 bank = 0; bank < bankCount && !failed.load(std::memory_order_acquire); ++bank)
        {
            const BankPlan& plan = plans[bank];
            if (plan.size == 0) continue;

            int backingFd = -1;
            Types::U64 backingOffset = 0;
            const bool fileBacked = Memory::BankBacking(bank, backingFd, backingOffset);
            std::vector<std::pair<Types::U64, Types::U64>> dataExtents;
            if (fileBacked) CollectFileDataExtents(backingFd, backingOffset, plan.size, dataExtents);

            const Types::U64 totalChunks = (plan.size + chunkBytes - 1) / chunkBytes;
            const unsigned workerCount = static_cast<unsigned>(std::min<Types::U64>(maxWorkers, std::max<Types::U64>(1, totalChunks)));

            std::atomic<Types::U64> nextChunk{0};
            std::atomic<Types::U64> bankResidentPages{0};

            auto worker = [&]() {
                std::vector<char> resident;
                Types::U64 localPages = 0;

                while (!failed.load(std::memory_order_acquire))
                {
                    const Types::U64 chunkIndex = nextChunk.fetch_add(1, std::memory_order_relaxed);
                    if (chunkIndex >= totalChunks) break;

                    const Types::U64 chunkStart = chunkIndex * chunkBytes;
                    const Types::U64 chunkLen = std::min<Types::U64>(chunkBytes, plan.size - chunkStart);

                    if (!ResidentPages(plan.host + chunkStart, chunkLen, resident))
                    {
                        int expected = 0;
                        failKind.compare_exchange_strong(expected, 1);
                        failed.store(true, std::memory_order_release);
                        return;
                    }

                    const bool chunkHasFileData = fileBacked && RangeHasFileData(dataExtents, chunkStart, chunkLen);

                    const auto mayHoldData = [&](Types::U64 page) {
                        return resident[page / hostPage] != 0 ||
                               (chunkHasFileData && RangeHasFileData(dataExtents, chunkStart + page, Types::PAGE_SIZE));
                    };

                    if (!WriteRamRange(ramFd, plan.host + chunkStart, chunkLen, plan.fileOffset + chunkStart, mayHoldData, localPages))
                    {
                        int expected = 0;
                        failKind.compare_exchange_strong(expected, 2);
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                }

                bankResidentPages.fetch_add(localPages, std::memory_order_relaxed);
            };

            if (workerCount <= 1u)
            {
                worker();
            }
            else
            {
                std::vector<std::thread> threads;
                threads.reserve(workerCount);
                for (unsigned t = 0; t < workerCount; ++t) threads.emplace_back(worker);
                for (std::thread& thread : threads) thread.join();
            }

            plans[bank].residentPages = bankResidentPages.load(std::memory_order_relaxed);
            gRamPagesStored += plans[bank].residentPages;
        }
    }

    if (lineage && (lineage->baseFd < 0 || fstat(ramFd, &lineage->file) != 0)) lineage.reset();
    if (close(ramFd) != 0) failed.store(true, std::memory_order_release);

    if (failed.load(std::memory_order_acquire))
    {
        unlink(ramTmpPath.c_str());
        SetError(failKind.load() == 1 ? "guest RAM residency could not be queried"
                                      : "failed while writing sparse external RAM snapshot");
        return false;
    }

    bool ok = writer.WriteU64(bankCount);
    for (Types::U32 bank = 0; bank < bankCount && ok; ++bank)
    {
        ok = writer.WriteU64(plans[bank].base) &&
             writer.WriteU64(plans[bank].size) &&
             writer.WriteU64(Types::PAGE_SIZE) &&
             writer.WriteU64(plans[bank].fileOffset) &&
             writer.WriteU64(plans[bank].residentPages);
    }
    if (ok) ok = writer.WriteU64(ramFileBytes);

    if (!ok || writer.Failed())
    {
        unlink(ramTmpPath.c_str());
        return false;
    }

    gCurrentSaveRamTmpPath = ramTmpPath;
    gCurrentSaveRamFinalPath = ramFinalPath;

    if (lineage)
    {
        // The guest still runs from the older file, so that one stays.
        const auto oldest = std::find_if(gRamLineages.begin(), gRamLineages.end(), [&](const auto& entry) { return entry.get() != parent; });
        if (gRamLineages.size() >= RAM_LINEAGES) gRamLineages.erase(oldest);
        gRamLineages.push_back(std::move(lineage));
    }

    return true;
}

static bool SaveMemory(Snapshot::Writer& writer)
{
    if (gCurrentSaveExternalRam) return SaveMemoryExternal(writer);

    return SaveMemoryLegacy(writer);
}

static bool LoadMemoryLegacy(Snapshot::Reader& reader, bool validateOnly)
{
    Types::U64 bankCount = 0;
    std::vector<char> resident;

    if (!reader.ReadU64(bankCount)) return false;
    if (bankCount != Memory::BankCount())
    {
        SetError("the snapshot was taken with a different number of guest RAM banks");
        return false;
    }

    for (Types::U64 bank = 0; bank < bankCount; ++bank)
    {
        Types::U64 base = 0;
        Types::U64 size = 0;
        Types::U64 pageSize = 0;
        Types::U64 liveBase = 0;
        Types::U64 liveSize = 0;

        if (!reader.ReadU64(base) || !reader.ReadU64(size) || !reader.ReadU64(pageSize)) return false;

        Memory::BankAt(static_cast<Types::U32>(bank), liveBase, liveSize);

        Types::U8* host = static_cast<Types::U8*>(Memory::HostPointer(liveBase));

        if (!host || liveBase != base || liveSize != size || pageSize != Types::PAGE_SIZE)
        {
            SetError("the snapshot was taken with a different guest RAM layout");
            return false;
        }

        if (!validateOnly)
        {
            int existingFd = -1;
            Types::U64 existingOffset = 0;
            if (Memory::BankBacking(static_cast<Types::U32>(bank), existingFd, existingOffset))
            {
                if (!Types::IsOk(Memory::DiscardBank(liveBase)))
                {
                    SetError("guest RAM bank could not be reset to anonymous backing");
                    return false;
                }
                host = static_cast<Types::U8*>(Memory::HostPointer(liveBase));
            }
            else
            {
                for (Types::U64 chunk = 0; chunk < size; chunk += RAM_SCAN_BYTES)
                {
                    const Types::U64 span = std::min<Types::U64>(RAM_SCAN_BYTES, size - chunk);

                    if (!ResidentPages(host + chunk, span, resident))
                    {
                        SetError("guest RAM residency could not be queried");
                        return false;
                    }

                    for (Types::U64 page = 0; page < span; page += Types::PAGE_SIZE)
                    {
                        if (resident[page / HostPageBytes()] != 0) std::memset(host + chunk + page, 0, Types::PAGE_SIZE);
                    }
                }
            }
        }

        while (true)
        {
            Types::U64 pageNumber = 0;

            if (!reader.ReadU64(pageNumber)) return false;
            if (pageNumber == RAM_PAGE_TERMINATOR) break;

            const bool packed = (pageNumber & RAM_PAGE_COMPRESSED) != 0;
            Types::U32 packedBytes = Types::PAGE_SIZE;

            pageNumber &= ~RAM_PAGE_COMPRESSED;

            if (packed && !reader.ReadU32(packedBytes)) return false;

            const Types::U8* payload = reader.Take(packedBytes);

            if (!payload) return false;

            if (pageNumber >= size / Types::PAGE_SIZE)
            {
                SetError("the snapshot holds a guest RAM page outside the bank");
                return false;
            }

            if (validateOnly && !packed) continue;
            Types::U8 scratch[Types::PAGE_SIZE];
            Types::U8* target = validateOnly ? scratch : host + (pageNumber << Types::PAGE_SHIFT);

            if (!packed)
            {
                std::memcpy(target, payload, Types::PAGE_SIZE);
                continue;
            }

            if (DecodeLz4(target, Types::PAGE_SIZE, payload, packedBytes) != Types::PAGE_SIZE)
            {
                SetError("a compressed guest RAM page could not be expanded");
                return false;
            }
        }
    }

    return !reader.Failed();
}

#ifdef __linux__
// Best-effort paging hints for a bank just mapped MAP_PRIVATE from the .ram file. Clean pages are already
// shared between instances through the page cache; KSM also merges identical pages after they are copied.
//   DM2Q_SNAPSHOT_KSM=1       explicitly allow merging private guest pages
//   DM2Q_SNAPSHOT_WILLNEED=1  start reading the stored (non-hole) pages in now
static void AdviseRestoredBank(Types::U8* host, int ramFd, Types::U64 fileOffset, Types::U64 size)
{
    const char* ksm = std::getenv("DM2Q_SNAPSHOT_KSM");
    const char* willNeed = std::getenv("DM2Q_SNAPSHOT_WILLNEED");

    if (!host) return;
    if (ksm && std::strcmp(ksm, "1") == 0) (void)madvise(host, static_cast<size_t>(size), MADV_MERGEABLE);
    if (!willNeed || std::strcmp(willNeed, "1") != 0) return;

    std::vector<std::pair<Types::U64, Types::U64>> extents;

    CollectFileDataExtents(ramFd, fileOffset, size, extents);

    for (const std::pair<Types::U64, Types::U64>& extent : extents)
    {
        const Types::U64 start = extent.first & ~(HostPageBytes() - 1);

        (void)madvise(host + start, static_cast<size_t>(extent.second - start), MADV_WILLNEED);
    }
}
#endif

// <snapshot>.ram.ws lists the parts of the .ram file that a phone needs first: what it touches until the first shell, then what it has
// written soon after, whose originals the first rewind reads. A tool outside the emulator makes the file. Little-endian: this header, then
// firstCount + rewindCount extents, sorted within each of the two sets. It is a hint, so a file that does not fit is ignored.
struct WorkingSetHeader
{
    char magic[8];
    Types::U32 headerBytes;
    Types::U32 pageSize;
    Types::U64 ramBytes; // size of the .ram file
    Types::U32 firstCount;
    Types::U32 rewindCount;
    Types::U8 ramDigest[32];   // SHA-256 for the tools; zeros when nobody computed it
    Types::U8 stateDigest[32];
    Types::U8 reserved[32];
};

struct WorkingSetExtent
{
    Types::U64 offset; // in the .ram file
    Types::U64 length;
};

static_assert(sizeof(WorkingSetHeader) == 128 && sizeof(WorkingSetExtent) == 16);
static constexpr char WORKING_SET_MAGIC[8] = { 'V', 'E', 'R', 'A', 'M', 'W', 'S', '1' };
static constexpr const char* WORKING_SET_SUFFIX = ".ram.ws";
static constexpr Types::U64 WORKING_SET_MAX_EXTENTS = 4ULL << 20;

bool Snapshot::IsWorkingSetPath(const char* path)
{
    const size_t length = path != nullptr ? std::strlen(path) : 0;
    const size_t suffix = std::strlen(WORKING_SET_SUFFIX);

    return length > suffix && std::strcmp(path + length - suffix, WORKING_SET_SUFFIX) == 0;
}

bool Snapshot::ReadWorkingSet(const char* path, Types::U64 ramBytes, std::vector<std::pair<Types::U64, Types::U64>>& extents)
{
    extents.clear();
    const int descriptor = open(path, O_RDONLY | O_CLOEXEC);
    if (descriptor < 0) return false;

    WorkingSetHeader header = {};
    std::vector<WorkingSetExtent> stored;
    struct stat info = {};
    bool ok = fstat(descriptor, &info) == 0 && pread(descriptor, &header, sizeof(header), 0) == static_cast<ssize_t>(sizeof(header));
    ok = ok && std::memcmp(header.magic, WORKING_SET_MAGIC, sizeof(header.magic)) == 0 && header.headerBytes == sizeof(header) &&
         header.pageSize == Types::PAGE_SIZE && header.ramBytes == ramBytes;
    const Types::U64 count = Types::U64(header.firstCount) + header.rewindCount;
    const Types::U64 bytes = count * sizeof(WorkingSetExtent);
    ok = ok && count <= WORKING_SET_MAX_EXTENTS && static_cast<Types::U64>(info.st_size) == sizeof(header) + bytes;
    if (ok && count != 0)
    {
        stored.resize(static_cast<size_t>(count));
        ok = pread(descriptor, stored.data(), static_cast<size_t>(bytes), sizeof(header)) == static_cast<ssize_t>(bytes);
    }
    close(descriptor);
    for (const WorkingSetExtent& extent : stored)
        if (extent.offset > ramBytes || extent.length > ramBytes - extent.offset) ok = false;
    if (!ok) return false;

    for (const WorkingSetExtent& extent : stored)
        if (extent.length != 0) extents.push_back({ extent.offset, extent.length });
    return true;
}

#ifdef __linux__
static constexpr Types::U64 PREFETCH_BYTES = 2ULL << 20;
static constexpr unsigned PREFETCH_THREADS = 4;
// A list has many extents of a few pages. Reading across a small gap costs less than one more request to the disk.
static constexpr Types::U64 PREFETCH_GAP_BYTES = 16ULL << 10;

// Reads the working set into the page cache while the phone already runs. The order of the list is kept. The blocking reads keep a few
// large requests at the disk; an madvise() of everything would queue the pages that the guest waits for behind the others.
static void PrefetchWorkingSet(const std::string& ramPath, int ramFd, Types::U64 ramBytes)
{
    struct Work
    {
        std::vector<std::pair<Types::U64, Types::U64>> pieces;
        std::atomic<size_t> next{0};
        std::atomic<unsigned> running{PREFETCH_THREADS};
        std::atomic<Types::U64> bytesRead{0};
        Types::U64 started = MonotonicNanos();
        int file = -1;
        ~Work() { if (file >= 0) close(file); }
    };

    const std::string path = ramPath + ".ws";
    if (access(path.c_str(), F_OK) != 0) return;
    std::vector<std::pair<Types::U64, Types::U64>> extents;
    if (!Snapshot::ReadWorkingSet(path.c_str(), ramBytes, extents))
    {
        LOG_WARN(Log::Category::Machine, "snapshot: %s does not belong to this snapshot; ignored", path.c_str());
        return;
    }
    std::vector<std::pair<Types::U64, Types::U64>> merged;
    for (const auto& [offset, length] : extents)
    {
        const Types::U64 end = merged.empty() ? 0 : merged.back().first + merged.back().second;
        if (!merged.empty() && offset >= end && offset - end <= PREFETCH_GAP_BYTES) merged.back().second = offset + length - merged.back().first;
        else merged.push_back({ offset, length });
    }
    const auto work = std::make_shared<Work>();
    for (const auto& [offset, length] : merged)
        for (Types::U64 done = 0; done < length; done += PREFETCH_BYTES)
            work->pieces.push_back({ offset + done, std::min(PREFETCH_BYTES, length - done) });
    work->file = fcntl(ramFd, F_DUPFD_CLOEXEC, 0);
    if (work->file < 0 || work->pieces.empty()) return;

    for (unsigned thread = 0; thread < PREFETCH_THREADS; ++thread)
    {
        std::thread([work]
        {
            pthread_setname_np(pthread_self(), "ram-prefetch");
            const std::unique_ptr<Types::U8[]> buffer(new Types::U8[PREFETCH_BYTES]);
            for (size_t index = work->next++; index < work->pieces.size(); index = work->next++)
            {
                const auto [offset, length] = work->pieces[index];
                struct iovec into = { buffer.get(), static_cast<size_t>(length) };
                const ssize_t cached = preadv2(work->file, &into, 1, static_cast<off_t>(offset), RWF_NOWAIT);
                for (Types::U64 done = cached > 0 ? static_cast<Types::U64>(cached) : 0; done < length;)
                {
                    const ssize_t got = pread(work->file, buffer.get(), static_cast<size_t>(length - done), static_cast<off_t>(offset + done));
                    if (got < 0 && errno == EINTR) continue;
                    if (got <= 0) break;
                    done += static_cast<Types::U64>(got);
                    work->bytesRead += static_cast<Types::U64>(got);
                }
            }
            if (--work->running != 0) return;
            LOG_INFO(Log::Category::Machine, "snapshot: working set of %zu pieces in the page cache after %llu ms, %llu bytes read",
                     work->pieces.size(), static_cast<unsigned long long>((MonotonicNanos() - work->started) / 1000000ULL),
                     static_cast<unsigned long long>(work->bytesRead.load()));
            Log::Flush();
        }).detach();
    }
}
#endif

Types::Status Snapshot::WriteWorkingSet(const char* path)
{
    WorkingSetHeader header = {};
    std::vector<WorkingSetExtent> touched, written;
    std::vector<char> resident;

#ifdef __linux__
    for (Types::U32 bank = 0; bank < Memory::BankCount(); ++bank)
    {
        Types::U64 base = 0, size = 0, fileOffset = 0;
        int backing = -1;
        struct stat info = {};
        Memory::BankAt(bank, base, size);
        Types::U8* const host = static_cast<Types::U8*>(Memory::HostPointer(base));
        if (host == nullptr || !Memory::BankBacking(bank, backing, fileOffset) || fstat(backing, &info) != 0)
        {
            SetError("a working set needs a machine that runs from an external .ram file");
            return Types::Status::Unsupported;
        }
        header.ramBytes = static_cast<Types::U64>(info.st_size);
        if (!ResidentPages(host, size, resident)) return Types::Status::Fault;
        for (size_t index = 0; index < resident.size(); ++index)
        {
            if (resident[index] == 0) continue;
            std::vector<WorkingSetExtent>& list = (resident[index] & PAGE_PRIVATE) != 0 ? written : touched;
            const Types::U64 offset = fileOffset + index * HostPageBytes();
            if (!list.empty() && list.back().offset + list.back().length == offset) list.back().length += HostPageBytes();
            else list.push_back({ offset, HostPageBytes() });
        }
    }
#endif
    if (touched.empty() && written.empty())
    {
        SetError("a working set needs a machine that runs from an external .ram file");
        return Types::Status::Unsupported;
    }
    const auto byOffset = [](const WorkingSetExtent& left, const WorkingSetExtent& right) { return left.offset < right.offset; };
    std::sort(touched.begin(), touched.end(), byOffset);
    std::sort(written.begin(), written.end(), byOffset);

    std::memcpy(header.magic, WORKING_SET_MAGIC, sizeof(header.magic));
    header.headerBytes = sizeof(header);
    header.pageSize = Types::PAGE_SIZE;
    header.firstCount = static_cast<Types::U32>(touched.size());
    header.rewindCount = static_cast<Types::U32>(written.size());

    const std::string temporary = std::string(path) + ".tmp";
    const int descriptor = open(temporary.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (descriptor < 0)
    {
        SetError("the working set file could not be created");
        return Types::Status::Fault;
    }
    const Types::U64 firstBytes = touched.size() * sizeof(WorkingSetExtent);
    bool ok = PwriteAll(descriptor, &header, sizeof(header), 0) && PwriteAll(descriptor, touched.data(), firstBytes, sizeof(header)) &&
              PwriteAll(descriptor, written.data(), written.size() * sizeof(WorkingSetExtent), sizeof(header) + firstBytes);
    ok = close(descriptor) == 0 && ok && std::rename(temporary.c_str(), path) == 0;
    if (!ok)
    {
        unlink(temporary.c_str());
        SetError("the working set file could not be written");
        return Types::Status::Fault;
    }
    return Types::Status::Ok;
}

static bool LoadMemoryExternal(Snapshot::Reader& reader, bool validateOnly)
{
    if (!gCurrentLoadPath || gCurrentLoadPath[0] == 0)
    {
        SetError("external RAM snapshot load requires a snapshot path");
        return false;
    }

    Types::U64 bankCount = 0;
    if (!reader.ReadU64(bankCount)) return false;
    if (bankCount != Memory::BankCount() || bankCount > Memory::MAX_BANKS)
    {
        SetError("the snapshot was taken with a different number of guest RAM banks");
        return false;
    }

    struct BankDescriptor
    {
        Types::U64 base;
        Types::U64 size;
        Types::U64 pageSize;
        Types::U64 fileOffset;
        Types::U64 residentPages;
    };

    BankDescriptor descriptors[Memory::MAX_BANKS] = {};

    for (Types::U64 bank = 0; bank < bankCount; ++bank)
    {
        BankDescriptor& desc = descriptors[bank];
        if (!reader.ReadU64(desc.base) || !reader.ReadU64(desc.size) || !reader.ReadU64(desc.pageSize) ||
            !reader.ReadU64(desc.fileOffset) || !reader.ReadU64(desc.residentPages))
        {
            return false;
        }

        Types::U64 liveBase = 0;
        Types::U64 liveSize = 0;
        Memory::BankAt(static_cast<Types::U32>(bank), liveBase, liveSize);

        if (liveBase != desc.base || liveSize != desc.size || desc.pageSize != Types::PAGE_SIZE)
        {
            SetError("the snapshot was taken with a different guest RAM layout");
            return false;
        }
    }

    Types::U64 ramFileBytes = 0;
    if (!reader.ReadU64(ramFileBytes)) return false;

    const std::string ramPath = std::string(gCurrentLoadPath) + ".ram";
    if (validateOnly) gCurrentLoadRamFd = open(ramPath.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    const int ramFd = gCurrentLoadRamFd;
    if (ramFd < 0)
    {
        SetError("the external RAM snapshot file (.ram) could not be opened");
        return false;
    }

    struct stat info = {};
    if (fstat(ramFd, &info) != 0 || !S_ISREG(info.st_mode) || static_cast<Types::U64>(info.st_size) < ramFileBytes)
    {
        SetError("the external RAM snapshot file (.ram) is truncated");
        return false;
    }

    const Types::U64 mapStarted = MonotonicNanos();
    if (!validateOnly) Memory::BeginRestore();

    for (Types::U64 bank = 0; bank < bankCount; ++bank)
    {
        const BankDescriptor& desc = descriptors[bank];
        if (desc.fileOffset > ramFileBytes || desc.size > ramFileBytes - desc.fileOffset ||
            desc.fileOffset % HostPageBytes() != 0)
        {
            SetError("an external RAM bank descriptor extends past the end of the .ram file");
            return false;
        }

        if (validateOnly) continue;
        if (!Types::IsOk(Memory::MapBankFromFile(static_cast<Types::U32>(bank), ramFd, desc.fileOffset, desc.size, ramPath.c_str())))
        {
            SetError("failed to map guest RAM bank from external .ram file");
            return false;
        }

#ifdef __linux__
        AdviseRestoredBank(static_cast<Types::U8*>(Memory::HostPointer(desc.base)), ramFd, desc.fileOffset, desc.size);
#endif
    }

    const Memory::RestoreReport& report = Memory::LastRestore();
#ifdef __linux__
    if (!validateOnly && report.banksMapped != 0) PrefetchWorkingSet(ramPath, ramFd, static_cast<Types::U64>(info.st_size));
#endif
    if (validateOnly) return true;
    const auto milliseconds = [](Types::U64 nanos) { return static_cast<double>(nanos) / 1e6; };
    LOG_INFO(Log::Category::Machine,
             "snapshot: ram path=%s pages_private=%llu pages_copied=%llu pages_unchanged=%llu pages_dropped=%llu bytes_read=%llu "
             "scan_ms=%.1f copy_ms=%.1f read_ms=%.1f drop_ms=%.1f",
             report.Path(), static_cast<unsigned long long>(report.pagesPrivate), static_cast<unsigned long long>(report.pagesCopied),
             static_cast<unsigned long long>(report.pagesUnchanged), static_cast<unsigned long long>(report.pagesDropped),
             static_cast<unsigned long long>(report.bytesRead), milliseconds(report.scanNanos), milliseconds(report.copyNanos),
             milliseconds(report.readNanos), milliseconds(report.dropNanos));
    // On a rewind this includes freeing the old guest pages.
    LOG_INFO(Log::Category::Machine, "snapshot: mapped %llu RAM bank(s) from %s in %llu ms", static_cast<unsigned long long>(bankCount),
             ramPath.c_str(), static_cast<unsigned long long>((MonotonicNanos() - mapStarted) / 1000000ULL));
    return !reader.Failed();
}

static bool ReadMemoryRecords(Snapshot::Reader& reader, bool validateOnly)
{
    const bool useExternal = (gCurrentLoadMemoryVersion == MEMORY_EXTERNAL_RAM_VERSION) ||
                             ((gCurrentLoadFlags & Snapshot::FLAG_EXTERNAL_RAM) != 0);

    if (useExternal) return LoadMemoryExternal(reader, validateOnly);

    return LoadMemoryLegacy(reader, validateOnly);
}

static bool LoadMemory(Snapshot::Reader& reader)
{
    return ReadMemoryRecords(reader, false);
}

static bool SaveClock(Snapshot::Writer& writer)
{
    Clock::SavedState state = {};

    if (!Clock::SaveState(state))
    {
        SetError("the clock refused to report its state, snapshots need Clock::Mode::InstructionDriven");
        return false;
    }

    return writer.WriteBytes(&state, sizeof(state));
}

static bool LoadClock(Snapshot::Reader& reader)
{
    Clock::SavedState state = {};

    if (!reader.ReadBytes(&state, sizeof(state))) return false;

    if (!Clock::RestoreState(state))
    {
        SetError("the clock refused the saved state, the guest time base does not match this machine");
        return false;
    }

    return true;
}

static bool SaveSysReg(Snapshot::Writer& writer)
{
    const Types::U64 bytes = SysReg::StateBytes() / Types::NUM_CORES * gCoreSlots;
    Types::U8* scratch = static_cast<Types::U8*>(std::malloc(static_cast<size_t>(bytes)));

    if (!scratch) return false;

    bool ok = SysReg::SaveState(scratch, bytes);

    if (ok) ok = writer.WriteU64(bytes);
    if (ok) ok = writer.WriteBytes(scratch, bytes);

    std::free(scratch);

    return ok;
}

static bool LoadSysReg(Snapshot::Reader& reader)
{
    Types::U64 bytes = 0;

    if (!reader.ReadU64(bytes)) return false;

    if (bytes != SysReg::StateBytes() / Types::NUM_CORES * gCoreSlots)
    {
        SetError("the system register file changed size since the snapshot was taken");
        return false;
    }

    const Types::U8* payload = reader.Take(bytes);

    if (!payload) return false;

    return SysReg::RestoreState(payload, bytes);
}

static bool SaveMmu(Snapshot::Writer& writer)
{
    if (!writer.WriteU64(gCoreSlots)) return false;

    for (Types::U32 index = 0; index < gCoreSlots; ++index)
    {
        const Mmu::Context& context = Mmu::GetContext(index);

        if (!writer.WriteBytes(&context, sizeof(context))) return false;
    }

    return true;
}

static bool LoadMmu(Snapshot::Reader& reader)
{
    Types::U64 count = 0;

    if (!reader.ReadU64(count)) return false;

    if (count != gCoreSlots)
    {
        SetError("the snapshot was taken with a different core count");
        return false;
    }

    for (Types::U32 index = 0; index < gCoreSlots; ++index)
    {
        Mmu::Context context = {};

        if (!reader.ReadBytes(&context, sizeof(context))) return false;

        Mmu::SetContext(index, context);
    }

    Mmu::InvalidateAll();

    return true;
}

static bool SaveException(Snapshot::Writer& writer)
{
    Exception::SavedState state = {};

    Exception::SaveState(state);

    return writer.WriteBytes(state.pendingIrq, gCoreSlots) && writer.WriteBytes(state.pendingFiq, gCoreSlots) &&
           writer.WriteBytes(state.dit, gCoreSlots) && writer.WriteBytes(state.il, gCoreSlots) &&
           writer.WriteBytes(state.pendingExit, gCoreSlots * sizeof(Types::U32));
}

static bool LoadException(Snapshot::Reader& reader)
{
    Exception::SavedState state = {};

    if (!reader.ReadBytes(state.pendingIrq, gCoreSlots) || !reader.ReadBytes(state.pendingFiq, gCoreSlots) ||
        !reader.ReadBytes(state.dit, gCoreSlots) || !reader.ReadBytes(state.il, gCoreSlots) ||
        !reader.ReadBytes(state.pendingExit, gCoreSlots * sizeof(Types::U32)))
        return false;

    Exception::RestoreState(state);

    return true;
}

static bool SaveInterpreter(Snapshot::Writer& writer)
{
    Interpreter::SavedState state = {};

    Interpreter::SaveState(state);

    return writer.WriteBytes(state.exclusiveAddress, gCoreSlots * sizeof(Types::U64)) &&
           writer.WriteBytes(state.exclusiveSize, gCoreSlots * sizeof(Types::U64)) &&
           writer.WriteBytes(state.exclusiveValid, gCoreSlots) && writer.WriteU64(state.systemSequence) &&
           writer.WriteU64(state.tagSeed);
}

static bool LoadInterpreter(Snapshot::Reader& reader)
{
    Interpreter::SavedState state = {};

    if (!reader.ReadBytes(state.exclusiveAddress, gCoreSlots * sizeof(Types::U64)) ||
        !reader.ReadBytes(state.exclusiveSize, gCoreSlots * sizeof(Types::U64)) ||
        !reader.ReadBytes(state.exclusiveValid, gCoreSlots) || !reader.ReadU64(state.systemSequence) ||
        !reader.ReadU64(state.tagSeed))
        return false;

    Interpreter::RestoreState(state);

    return true;
}

static bool SavePsci(Snapshot::Writer& writer)
{
    Psci::SavedState state = {};

    Psci::SaveState(state);

    return writer.WriteBytes(&state, sizeof(state));
}

static bool LoadPsci(Snapshot::Reader& reader)
{
    Psci::SavedState state = {};

    if (!reader.ReadBytes(&state, sizeof(state))) return false;

    Psci::RestoreState(state);

    return true;
}

static bool SaveTimer(Snapshot::Writer& writer)
{
    if (!writer.WriteU64(gCoreSlots)) return false;
    if (!writer.WriteU64(TIMER_CHANNEL_COUNT)) return false;

    for (Types::U32 core = 0; core < gCoreSlots; ++core)
    {
        if (!writer.WriteU64(Timer::VirtualOffset(core))) return false;

        for (Types::U32 channel = 0; channel < TIMER_CHANNEL_COUNT; ++channel)
        {
            const Timer::Id id = static_cast<Timer::Id>(channel);

            if (!writer.WriteU64(Timer::ReadControl(core, id))) return false;
            if (!writer.WriteU64(Timer::ReadCompare(core, id))) return false;
        }
    }

    return true;
}

static bool RestoreVirtualOffset(Types::U32 coreIndex, Types::U64 value)
{
    if (Timer::VirtualOffset(coreIndex) == value) return true;

    if (Timer::SetVirtualOffset(coreIndex, value) && Timer::VirtualOffset(coreIndex) == value) return true;

    SetError("CNTVOFF_EL2 could not be restored, Timer::SetVirtualOffset refused the saved value");

    return false;
}

static bool LoadTimer(Snapshot::Reader& reader)
{
    Types::U64 coreCount = 0;
    Types::U64 channelCount = 0;

    if (!reader.ReadU64(coreCount) || !reader.ReadU64(channelCount)) return false;

    if (coreCount != gCoreSlots || channelCount != TIMER_CHANNEL_COUNT)
    {
        SetError("the snapshot was taken with a different timer geometry");
        return false;
    }

    for (Types::U32 core = 0; core < gCoreSlots; ++core)
    {
        Types::U64 offset = 0;

        if (!reader.ReadU64(offset)) return false;
        if (!RestoreVirtualOffset(core, offset)) return false;

        for (Types::U32 channel = 0; channel < TIMER_CHANNEL_COUNT; ++channel)
        {
            const Timer::Id id = static_cast<Timer::Id>(channel);
            Types::U64 control = 0;
            Types::U64 compare = 0;

            if (!reader.ReadU64(control) || !reader.ReadU64(compare)) return false;

            Timer::WriteCompare(core, id, compare);
            Timer::WriteControl(core, id, control);

            if (Timer::ReadCompare(core, id) != compare)
            {
                SetError("the generic timer refused a restored compare value");
                return false;
            }
        }
    }

    Timer::Update();

    return true;
}

static bool SaveIrq(Snapshot::Writer& writer)
{
    const Types::U32 count = Irq::LineCount();

    if (!writer.WriteU64(sizeof(Irq::SavedLine))) return false;
    if (!writer.WriteU64(count)) return false;

    if (count == 0) return true;

    Irq::SavedLine* lines = static_cast<Irq::SavedLine*>(std::calloc(count, sizeof(Irq::SavedLine)));

    if (!lines) return false;

    bool ok = Irq::SaveState(lines, count);

    if (!ok) SetError("the interrupt line table refused to report its state");
    if (ok) ok = writer.WriteBytes(lines, static_cast<Types::U64>(count) * sizeof(Irq::SavedLine));

    std::free(lines);

    return ok;
}

static bool LoadIrq(Snapshot::Reader& reader)
{
    Types::U64 recordBytes = 0;
    Types::U64 count = 0;

    if (!reader.ReadU64(recordBytes) || !reader.ReadU64(count)) return false;

    if (recordBytes != sizeof(Irq::SavedLine))
    {
        SetError("the interrupt line record changed size since the snapshot was taken");
        return false;
    }

    // Fewer can be right: Irq::RestoreState knows which lines an older snapshot lacks.
    if (count > Irq::LineCount() || (count == 0 && Irq::LineCount() != 0))
    {
        SetError("this build allocates a different number of interrupt lines than the snapshot was taken with");
        return false;
    }

    if (count == 0) return true;

    const Types::U8* payload = reader.Take(count * recordBytes);

    if (!payload) return false;

    Irq::SavedLine* lines = static_cast<Irq::SavedLine*>(std::calloc(static_cast<size_t>(count), sizeof(Irq::SavedLine)));

    if (!lines) return false;

    std::memcpy(lines, payload, static_cast<size_t>(count * recordBytes));

    const bool ok = Irq::RestoreState(lines, static_cast<Types::U32>(count));

    std::free(lines);

    if (!ok) SetError("the interrupt line table does not match the one the snapshot was taken with");

    return ok;
}

static constexpr Types::U64 GIC_CORES_OFFSET = offsetof(Gic::SavedState, cores);
static constexpr Types::U64 GIC_CORES_END = GIC_CORES_OFFSET + sizeof(Gic::SavedState::cores);

static bool SaveGic(Snapshot::Writer& writer)
{
    Gic::SavedState* state = static_cast<Gic::SavedState*>(std::calloc(1, sizeof(Gic::SavedState)));

    if (!state) return false;

    bool ok = Gic::SaveState(*state);

    if (!ok) SetError("the interrupt controller refused to report its state");
    if (ok) ok = writer.WriteBytes(state, GIC_CORES_OFFSET + gCoreSlots * sizeof(Gic::SavedCore));
    if (ok) ok = writer.WriteBytes(reinterpret_cast<const Types::U8*>(state) + GIC_CORES_END, sizeof(Gic::SavedState) - GIC_CORES_END);

    std::free(state);

    return ok;
}

static bool LoadGic(Snapshot::Reader& reader)
{
    Gic::SavedState* state = static_cast<Gic::SavedState*>(std::calloc(1, sizeof(Gic::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, GIC_CORES_OFFSET + gCoreSlots * sizeof(Gic::SavedCore));
    if (ok) ok = reader.ReadBytes(reinterpret_cast<Types::U8*>(state) + GIC_CORES_END, sizeof(Gic::SavedState) - GIC_CORES_END);

    if (ok) ok = Gic::RestoreState(*state);
    if (!ok) SetError("the interrupt controller refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveUart(Snapshot::Writer& writer)
{
    Uart::SavedState state = {};

    Uart::SaveState(state);

    return writer.WriteBytes(&state, sizeof(state));
}

static bool LoadUart(Snapshot::Reader& reader)
{
    Uart::SavedState state = {};

    if (!reader.ReadBytes(&state, sizeof(state))) return false;

    if (!Uart::RestoreState(state))
    {
        SetError("the console uart refused the saved state, its latched interrupt disagrees with the restored line");
        return false;
    }

    return true;
}

static bool SaveClockController(Snapshot::Writer& writer)
{
    const Types::U64 bytes = ClockController::StateBytes();
    Types::U8* scratch = static_cast<Types::U8*>(std::malloc(static_cast<size_t>(bytes)));

    if (!scratch) return false;

    bool ok = ClockController::SaveState(scratch, bytes);

    if (ok) ok = writer.WriteU64(bytes);
    if (ok) ok = writer.WriteBytes(scratch, bytes);

    std::free(scratch);

    return ok;
}

static bool LoadClockController(Snapshot::Reader& reader)
{
    Types::U64 bytes = 0;

    if (!reader.ReadU64(bytes)) return false;

    if (bytes != ClockController::StateBytes())
    {
        SetError("the clock controller register file changed size since the snapshot was taken");
        return false;
    }

    const Types::U8* payload = reader.Take(bytes);

    if (!payload) return false;

    if (!ClockController::RestoreState(payload, bytes))
    {
        SetError("the clock controller refused the saved state");
        return false;
    }

    return true;
}

static bool SaveStubRegions(Snapshot::Writer& writer)
{
    const Types::U64 bytes = StubRegions::StateBytes();
    Types::U8* scratch = static_cast<Types::U8*>(std::malloc(static_cast<size_t>(bytes)));

    if (!scratch) return false;

    bool ok = StubRegions::SaveState(scratch, bytes);

    if (ok) ok = writer.WriteU64(bytes);
    if (ok) ok = writer.WriteBytes(scratch, bytes);

    std::free(scratch);

    return ok;
}

static bool LoadStubRegions(Snapshot::Reader& reader)
{
    Types::U64 bytes = 0;

    if (!reader.ReadU64(bytes)) return false;

    if (bytes != StubRegions::StateBytes())
    {
        SetError("the stub region storage changed size since the snapshot was taken");
        return false;
    }

    const Types::U8* payload = reader.Take(bytes);

    if (!payload) return false;

    if (!StubRegions::RestoreState(payload, bytes))
    {
        SetError("the stub regions refused the saved state");
        return false;
    }

    return true;
}

static bool SaveTlmm(Snapshot::Writer& writer)
{
    Tlmm::SavedState* state = static_cast<Tlmm::SavedState*>(std::calloc(1, sizeof(Tlmm::SavedState)));

    if (!state) return false;

    Tlmm::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Tlmm::SavedState));

    std::free(state);

    return ok;
}

static bool LoadTlmm(Snapshot::Reader& reader)
{
    Tlmm::SavedState* state = static_cast<Tlmm::SavedState*>(std::calloc(1, sizeof(Tlmm::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(Tlmm::SavedState));

    if (ok) ok = Tlmm::RestoreState(*state);
    if (!ok) SetError("the pin controller refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveSpmi(Snapshot::Writer& writer)
{
    Spmi::SavedState* state = static_cast<Spmi::SavedState*>(std::calloc(1, sizeof(Spmi::SavedState)));

    if (!state) return false;

    Spmi::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Spmi::SavedState));

    std::free(state);

    return ok;
}

static bool LoadSpmi(Snapshot::Reader& reader)
{
    Spmi::SavedState* state = static_cast<Spmi::SavedState*>(std::calloc(1, sizeof(Spmi::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(Spmi::SavedState));

    if (ok) ok = Spmi::RestoreState(*state);
    if (!ok) SetError("the pmic bus refused the saved state");

    std::free(state);

    return ok;
}

static bool SavePeripherals(Snapshot::Writer& writer)
{
    Peripherals::SavedState* state = static_cast<Peripherals::SavedState*>(std::calloc(1, sizeof(Peripherals::SavedState)));

    if (!state) return false;

    Peripherals::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Peripherals::SavedState));

    std::free(state);

    return ok;
}

static bool LoadPeripherals(Snapshot::Reader& reader)
{
    Peripherals::SavedState* state = static_cast<Peripherals::SavedState*>(std::calloc(1, sizeof(Peripherals::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(Peripherals::SavedState));

    if (ok) ok = Peripherals::RestoreState(*state);
    if (!ok) SetError("the peripheral block refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveUfs(Snapshot::Writer& writer)
{
    Ufs::SavedState state = {};

    Ufs::SaveState(state);

    return writer.WriteBytes(&state, sizeof(state));
}

static bool LoadUfs(Snapshot::Reader& reader)
{
    Ufs::SavedState state = {};

    if (!reader.ReadBytes(&state, sizeof(state))) return false;

    if (!Ufs::RestoreState(state))
    {
        SetError("the ufs controller refused the saved state, its logical unit geometry or latched interrupt disagrees");
        return false;
    }

    return true;
}

static bool SaveMdss(Snapshot::Writer& writer)
{
    Mdss::SavedState* state = static_cast<Mdss::SavedState*>(std::calloc(1, sizeof(Mdss::SavedState)));

    if (!state) return false;

    std::vector<Types::U8> pixels(Mdss::PanelBytes());

    Mdss::SaveState(*state, pixels.data(), pixels.size());

    const bool ok = writer.WriteBytes(pixels.data(), pixels.size()) && writer.WriteBytes(state, sizeof(Mdss::SavedState));

    std::free(state);

    return ok;
}

static bool ReadMdss(Snapshot::Reader& reader, bool validateOnly)
{
    Mdss::SavedState* state = static_cast<Mdss::SavedState*>(std::calloc(1, sizeof(Mdss::SavedState)));

    if (!state) return false;

    const Types::U64 pixelBytes = Mdss::PanelBytes();
    const Types::U8* pixels = reader.Take(pixelBytes);
    bool ok = pixels && reader.ReadBytes(state, sizeof(Mdss::SavedState));

    if (!ok) SetError("the snapshot ends within the state of the display subsystem");

    if (ok)
    {
        const std::string refusal = Mdss::StateRefusal(*state, pixels, pixelBytes);

        ok = refusal.empty() && (validateOnly || Mdss::RestoreState(*state, pixels, pixelBytes));
        if (!ok) SetError(("the display subsystem refused the saved state: " + refusal).c_str());
    }

    std::free(state);

    return ok;
}

static bool LoadMdss(Snapshot::Reader& reader)
{
    return ReadMdss(reader, false);
}

static bool SaveSmem(Snapshot::Writer& writer)
{
    Smem::SavedState state = {};

    Smem::SaveState(state);

    return writer.WriteBytes(&state, sizeof(state));
}

static bool LoadSmem(Snapshot::Reader& reader)
{
    Smem::SavedState state = {};

    if (!reader.ReadBytes(&state, sizeof(state))) return false;

    if (!Smem::RestoreState(state))
    {
        SetError("the shared memory region refused the saved state, its base or size does not match this machine");
        return false;
    }

    return true;
}

static bool SaveGlink(Snapshot::Writer& writer)
{
    Glink::SavedState* state = static_cast<Glink::SavedState*>(std::calloc(1, sizeof(Glink::SavedState)));

    if (!state) return false;

    Glink::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Glink::SavedState));

    std::free(state);

    return ok;
}

static bool LoadGlink(Snapshot::Reader& reader)
{
    Glink::SavedState* state = static_cast<Glink::SavedState*>(std::calloc(1, sizeof(Glink::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(Glink::SavedState));

    if (ok) ok = Glink::RestoreState(*state);
    if (!ok) SetError("the glink edges refused the saved state, their channel layout does not match this machine");

    std::free(state);

    return ok;
}

static bool SaveSpss(Snapshot::Writer& writer)
{
    Spss::SavedState state = {};

    Spss::SaveState(state);

    return writer.WriteBytes(&state, sizeof(state));
}

static bool LoadSpss(Snapshot::Reader& reader)
{
    Spss::SavedState state = {};

    if (!reader.ReadBytes(&state, sizeof(state))) return false;

    if (!Spss::RestoreState(state))
    {
        SetError("the secure processor refused the saved state, its latched interrupt disagrees with the restored line");
        return false;
    }

    return true;
}

static bool SaveScm(Snapshot::Writer& writer)
{
    Scm::SavedState* state = static_cast<Scm::SavedState*>(std::calloc(1, sizeof(Scm::SavedState)));

    if (!state) return false;

    Scm::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Scm::SavedState));

    std::free(state);

    return ok;
}

static bool LoadScm(Snapshot::Reader& reader)
{
    Scm::SavedState* state = static_cast<Scm::SavedState*>(std::calloc(1, sizeof(Scm::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(Scm::SavedState));

    if (ok) ok = Scm::RestoreState(*state);
    if (!ok) SetError("the trustzone monitor refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveVideo(Snapshot::Writer& writer)
{
    Video::SavedState* state = static_cast<Video::SavedState*>(std::calloc(1, sizeof(Video::SavedState)));

    if (!state) return false;

    Video::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Video::SavedState));

    std::free(state);

    return ok;
}

static bool LoadVideo(Snapshot::Reader& reader)
{
    Video::SavedState* state = static_cast<Video::SavedState*>(std::calloc(1, sizeof(Video::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(Video::SavedState));

    if (ok) ok = Video::RestoreState(*state);
    if (!ok) SetError("the video accelerator refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveGpr(Snapshot::Writer& writer)
{
    Gpr::SavedState* state = static_cast<Gpr::SavedState*>(std::calloc(1, sizeof(Gpr::SavedState)));

    if (!state) return false;

    Gpr::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Gpr::SavedState));

    std::free(state);

    return ok;
}

static bool LoadGpr(Snapshot::Reader& reader)
{
    Gpr::SavedState* state = static_cast<Gpr::SavedState*>(std::calloc(1, sizeof(Gpr::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(Gpr::SavedState));

    if (ok) ok = Gpr::RestoreState(*state);
    if (!ok) SetError("the audio gpr responder refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveSmmu(Snapshot::Writer& writer)
{
    Smmu::SavedState* state = static_cast<Smmu::SavedState*>(std::calloc(1, sizeof(Smmu::SavedState)));

    if (!state) return false;

    Smmu::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Smmu::SavedState));

    std::free(state);

    return ok;
}

static bool LoadSmmu(Snapshot::Reader& reader)
{
    Smmu::SavedState* state = static_cast<Smmu::SavedState*>(std::calloc(1, sizeof(Smmu::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(Smmu::SavedState));

    if (ok) ok = Smmu::RestoreState(*state);
    if (!ok) SetError("the system mmu refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveI2c(Snapshot::Writer& writer)
{
    I2c::SavedState* state = static_cast<I2c::SavedState*>(std::calloc(1, sizeof(I2c::SavedState)));

    if (!state) return false;

    I2c::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(I2c::SavedState));

    std::free(state);

    return ok;
}

static bool LoadI2c(Snapshot::Reader& reader)
{
    I2c::SavedState* state = static_cast<I2c::SavedState*>(std::calloc(1, sizeof(I2c::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(I2c::SavedState));

    if (ok) ok = I2c::RestoreState(*state);
    if (!ok) SetError("the bit-bang i2c bus refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveGeniI2c(Snapshot::Writer& writer)
{
    GeniI2c::SavedState* state = static_cast<GeniI2c::SavedState*>(std::calloc(1, sizeof(GeniI2c::SavedState)));

    if (!state) return false;

    GeniI2c::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(GeniI2c::SavedState));

    std::free(state);

    return ok;
}

static bool LoadGeniI2c(Snapshot::Reader& reader)
{
    GeniI2c::SavedState* state = static_cast<GeniI2c::SavedState*>(std::calloc(1, sizeof(GeniI2c::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(GeniI2c::SavedState));

    if (ok) ok = GeniI2c::RestoreState(*state);
    if (!ok) SetError("the geni i2c serial engine refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveTouchscreen(Snapshot::Writer& writer)
{
    Touchscreen::SavedState* state = static_cast<Touchscreen::SavedState*>(std::calloc(1, sizeof(Touchscreen::SavedState)));

    if (!state) return false;

    Touchscreen::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Touchscreen::SavedState));

    std::free(state);

    return ok;
}

static bool LoadTouchscreen(Snapshot::Reader& reader)
{
    Touchscreen::SavedState* state = static_cast<Touchscreen::SavedState*>(std::calloc(1, sizeof(Touchscreen::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(Touchscreen::SavedState));

    if (ok) ok = Touchscreen::RestoreState(*state);
    if (!ok) SetError("the touch controller refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveUfsHwkm(Snapshot::Writer& writer)
{
    std::vector<Types::U8> registers(Ufs::HWKM_BYTES);
    Ufs::SaveHwkm(registers.data());

    return writer.WriteBytes(registers.data(), registers.size());
}

static bool LoadUfsHwkm(Snapshot::Reader& reader)
{
    std::vector<Types::U8> registers(Ufs::HWKM_BYTES);
    if (!reader.ReadBytes(registers.data(), registers.size())) return false;
    Ufs::RestoreHwkm(registers.data());

    return true;
}

static bool SaveAdbDma(Snapshot::Writer& writer)
{
    AdbPipe::SavedDmaState state = {};
    AdbPipe::SaveDmaState(state);

    return writer.WriteBytes(&state, sizeof(state));
}

static bool LoadAdbDma(Snapshot::Reader& reader)
{
    AdbPipe::SavedDmaState state = {};
    if (!reader.ReadBytes(&state, sizeof(state))) return false;
    AdbPipe::RestoreDmaState(state);

    return true;
}

static bool SavePdc(Snapshot::Writer& writer)
{
    Pdc::SavedState* state = static_cast<Pdc::SavedState*>(std::calloc(1, sizeof(Pdc::SavedState)));

    if (!state) return false;

    Pdc::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Pdc::SavedState));

    std::free(state);

    return ok;
}

static bool LoadPdc(Snapshot::Reader& reader)
{
    Pdc::SavedState* state = static_cast<Pdc::SavedState*>(std::calloc(1, sizeof(Pdc::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(Pdc::SavedState));

    if (ok) ok = Pdc::RestoreState(*state);
    if (!ok) SetError("the geni i2c serial engine refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveRefgen(Snapshot::Writer& writer)
{
    Refgen::SavedState* state = static_cast<Refgen::SavedState*>(std::calloc(1, sizeof(Refgen::SavedState)));

    if (!state) return false;

    Refgen::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Refgen::SavedState));

    std::free(state);

    return ok;
}

static bool LoadRefgen(Snapshot::Reader& reader)
{
    Refgen::SavedState* state = static_cast<Refgen::SavedState*>(std::calloc(1, sizeof(Refgen::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(Refgen::SavedState));

    if (ok) ok = Refgen::RestoreState(*state);
    if (!ok) SetError("the reference generators refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveXpu(Snapshot::Writer& writer)
{
    Xpu::SavedState* state = static_cast<Xpu::SavedState*>(std::calloc(1, sizeof(Xpu::SavedState)));

    if (!state) return false;

    Xpu::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Xpu::SavedState));

    std::free(state);

    return ok;
}

static bool LoadXpu(Snapshot::Reader& reader)
{
    Xpu::SavedState* state = static_cast<Xpu::SavedState*>(std::calloc(1, sizeof(Xpu::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(Xpu::SavedState));

    if (ok) ok = Xpu::RestoreState(*state);
    if (!ok) SetError("the access protection units refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveTme(Snapshot::Writer& writer)
{
    Tme::SavedState* state = static_cast<Tme::SavedState*>(std::calloc(1, sizeof(Tme::SavedState)));

    if (!state) return false;

    Tme::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Tme::SavedState));

    std::free(state);

    return ok;
}

static bool LoadTme(Snapshot::Reader& reader)
{
    Tme::SavedState* state = static_cast<Tme::SavedState*>(std::calloc(1, sizeof(Tme::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(Tme::SavedState));

    if (ok) ok = Tme::RestoreState(*state);
    if (!ok) SetError("the trust management engine refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveQtimer(Snapshot::Writer& writer)
{
    Qtimer::SavedState state = {};
    Qtimer::SaveState(state);

    return writer.WriteBytes(&state, sizeof(state));
}

static bool LoadQtimer(Snapshot::Reader& reader)
{
    Qtimer::SavedState state = {};

    bool ok = reader.ReadBytes(&state, sizeof(state));

    if (ok) ok = Qtimer::RestoreState(state);
    if (!ok) SetError("the memory mapped timer refused the saved state");

    return ok;
}

static bool SaveShrm(Snapshot::Writer& writer)
{
    Shrm::SavedState* state = static_cast<Shrm::SavedState*>(std::calloc(1, sizeof(Shrm::SavedState)));

    if (!state) return false;

    Shrm::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Shrm::SavedState));

    std::free(state);

    return ok;
}

static bool LoadShrm(Snapshot::Reader& reader)
{
    Shrm::SavedState* state = static_cast<Shrm::SavedState*>(std::calloc(1, sizeof(Shrm::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(Shrm::SavedState));

    if (ok) ok = Shrm::RestoreState(*state);
    if (!ok) SetError("the shared memory controller refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveDdrss(Snapshot::Writer& writer)
{
    Ddrss::SavedState* state = static_cast<Ddrss::SavedState*>(std::calloc(1, sizeof(Ddrss::SavedState)));

    if (!state) return false;

    Ddrss::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Ddrss::SavedState));

    std::free(state);

    return ok;
}

static bool LoadDdrss(Snapshot::Reader& reader)
{
    Ddrss::SavedState* state = static_cast<Ddrss::SavedState*>(std::calloc(1, sizeof(Ddrss::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(Ddrss::SavedState));

    if (ok) ok = Ddrss::RestoreState(*state);
    if (!ok) SetError("the ddr subsystem refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveBluetooth(Snapshot::Writer& writer)
{
    Qca6490::SavedState* state = static_cast<Qca6490::SavedState*>(std::calloc(1, sizeof(Qca6490::SavedState)));

    if (!state) return false;

    Qca6490::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Qca6490::SavedState));

    std::free(state);

    return ok;
}

static bool LoadBluetooth(Snapshot::Reader& reader)
{
    Qca6490::SavedState* state = static_cast<Qca6490::SavedState*>(std::calloc(1, sizeof(Qca6490::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(Qca6490::SavedState));

    if (ok) ok = Qca6490::RestoreState(*state);
    if (!ok) SetError("the bluetooth hs uart or qca6490 controller refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveUsb(Snapshot::Writer& writer)
{
    UsbHost::SavedState* state = static_cast<UsbHost::SavedState*>(std::calloc(1, sizeof(UsbHost::SavedState)));

    if (!state) return false;

    UsbHost::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(UsbHost::SavedState));

    std::free(state);

    return ok;
}

static bool LoadUsb(Snapshot::Reader& reader)
{
    UsbHost::SavedState* state = static_cast<UsbHost::SavedState*>(std::calloc(1, sizeof(UsbHost::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(UsbHost::SavedState));

    if (ok) ok = UsbHost::RestoreState(*state);
    if (!ok) SetError("the dwc3 controller or the virtual usb host refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveWlan(Snapshot::Writer& writer)
{
    std::vector<Types::U8> state;

    Wlan::SaveState(state);

    return writer.WriteU64(state.size()) && writer.WriteBytes(state.data(), state.size());
}

static bool SaveCamera(Snapshot::Writer& writer)
{
    std::vector<Types::U8> state;

    Camera::SaveState(state);

    return writer.WriteU64(state.size()) && writer.WriteBytes(state.data(), state.size());
}

static bool LoadCamera(Snapshot::Reader& reader)
{
    Types::U64 length = 0;

    if (!reader.ReadU64(length)) return false;

    const Types::U8* bytes = reader.Take(length);

    if (!bytes || !Camera::RestoreState(bytes, length))
    {
        SetError("the camera subsystem refused the saved state");
        return false;
    }

    return true;
}

static bool LoadWlan(Snapshot::Reader& reader)
{
    Types::U64 length = 0;

    if (!reader.ReadU64(length)) return false;

    const Types::U8* bytes = reader.Take(length);

    if (!bytes || !Wlan::RestoreState(bytes, length))
    {
        SetError("the wlan chip refused the saved state");
        return false;
    }

    return true;
}

static bool SaveAdbPipe(Snapshot::Writer& writer)
{
    AdbPipe::SavedState* state = static_cast<AdbPipe::SavedState*>(std::calloc(1, sizeof(AdbPipe::SavedState)));

    if (!state) return false;

    AdbPipe::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(AdbPipe::SavedState));

    std::free(state);

    return ok;
}

static bool LoadAdbPipe(Snapshot::Reader& reader)
{
    AdbPipe::SavedState* state = static_cast<AdbPipe::SavedState*>(std::calloc(1, sizeof(AdbPipe::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(AdbPipe::SavedState));

    if (ok) ok = AdbPipe::RestoreState(*state);
    if (!ok) SetError("the adb pipe serial ports refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveKgslSmmu(Snapshot::Writer& writer)
{
    KgslSmmu::SavedState* state = static_cast<KgslSmmu::SavedState*>(std::calloc(1, sizeof(KgslSmmu::SavedState)));

    if (!state) return false;

    KgslSmmu::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(KgslSmmu::SavedState));

    std::free(state);

    return ok;
}

static bool LoadKgslSmmu(Snapshot::Reader& reader)
{
    KgslSmmu::SavedState* state = static_cast<KgslSmmu::SavedState*>(std::calloc(1, sizeof(KgslSmmu::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(KgslSmmu::SavedState));

    if (ok) ok = KgslSmmu::RestoreState(*state);
    if (!ok) SetError("the adreno system mmu refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveGpu(Snapshot::Writer& writer)
{
    Gpu::SavedState* state = static_cast<Gpu::SavedState*>(std::calloc(1, sizeof(Gpu::SavedState)));

    if (!state) return false;

    Gpu::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Gpu::SavedState));

    std::free(state);

    return ok;
}

static bool LoadGpu(Snapshot::Reader& reader)
{
    Gpu::SavedState* state = static_cast<Gpu::SavedState*>(std::calloc(1, sizeof(Gpu::SavedState)));

    if (!state) return false;

    bool ok = reader.ReadBytes(state, sizeof(Gpu::SavedState));

    if (ok) ok = Gpu::RestoreState(*state);
    if (!ok) SetError("the graphics management unit refused the saved state");

    std::free(state);

    return ok;
}

static bool SaveRkp(Snapshot::Writer& writer)
{
    Rkp::SavedState* state = static_cast<Rkp::SavedState*>(std::calloc(1, sizeof(Rkp::SavedState)));

    if (!state) return false;

    Rkp::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Rkp::SavedState));

    std::free(state);

    return ok;
}

static bool LoadRkp(Snapshot::Reader& reader)
{
    Rkp::SavedState* state = static_cast<Rkp::SavedState*>(std::calloc(1, sizeof(Rkp::SavedState)));

    if (!state) return false;

    const bool ok = reader.ReadBytes(state, sizeof(Rkp::SavedState));

    if (ok) Rkp::RestoreState(*state);

    std::free(state);

    return ok;
}

static bool SaveKdp(Snapshot::Writer& writer)
{
    Kdp::SavedState* state = static_cast<Kdp::SavedState*>(std::calloc(1, sizeof(Kdp::SavedState)));

    if (!state) return false;

    Kdp::SaveState(*state);

    const bool ok = writer.WriteBytes(state, sizeof(Kdp::SavedState));

    std::free(state);

    return ok;
}

static bool LoadKdp(Snapshot::Reader& reader)
{
    Kdp::SavedState* state = static_cast<Kdp::SavedState*>(std::calloc(1, sizeof(Kdp::SavedState)));

    if (!state) return false;

    const bool ok = reader.ReadBytes(state, sizeof(Kdp::SavedState));

    if (ok) Kdp::RestoreState(*state);

    std::free(state);

    return ok;
}

static void HashDisk(const char* path, DiskMarker& marker, Types::U32 sampleCount = Snapshot::DISK_SAMPLE_COUNT)
{
    marker = {};

    if (!path || path[0] == 0) return;
    if (sampleCount == 0) sampleCount = Snapshot::DISK_SAMPLE_COUNT;

    marker.pathDigest = Snapshot::HashBytes(HASH_OFFSET_BASIS, path, std::strlen(path));

    const int descriptor = open(path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);

    if (descriptor < 0) return;

    struct stat info;

    if (fstat(descriptor, &info) == 0 && S_ISREG(info.st_mode))
    {
        marker.sizeBytes = static_cast<Types::U64>(info.st_size);
        marker.deviceId = static_cast<Types::U64>(info.st_dev);
        marker.inode = static_cast<Types::U64>(info.st_ino);
        marker.modifiedNanos = ModifiedNanos(info);
        marker.birthNanos = BirthNanos(descriptor);
        marker.attached = 1;
    }

    Types::U64 digest = HASH_OFFSET_BASIS;
    Types::U64 sampled = 0;

    if (marker.sizeBytes >= Types::PAGE_SIZE)
    {
        Types::U8 page[Types::PAGE_SIZE];
        const Types::U64 usable = marker.sizeBytes - Types::PAGE_SIZE;
        const Types::U64 stride = usable < sampleCount ? 1 : usable / sampleCount;

        const auto offsetOf = [&](Types::U32 sample) -> Types::U64
        {
            return (sample + 1 == sampleCount ? usable : static_cast<Types::U64>(sample) * stride) & ~Types::PAGE_MASK;
        };

#ifdef __linux__
        // Nothing of a fresh clone is in the page cache. One read after the other took over a second when the host disk was busy.
        for (Types::U32 sample = 0; sample < sampleCount; ++sample)
            (void)posix_fadvise(descriptor, static_cast<off_t>(offsetOf(sample)), static_cast<off_t>(Types::PAGE_SIZE), POSIX_FADV_WILLNEED);
#endif

        for (Types::U32 sample = 0; sample < sampleCount; ++sample)
        {
            const Types::U64 offset = offsetOf(sample);

            if (pread(descriptor, page, Types::PAGE_SIZE, static_cast<off_t>(offset)) != static_cast<ssize_t>(Types::PAGE_SIZE))
            {
                marker.attached = 0;
                break;
            }

            digest = HashWord(digest, offset);
            digest = Snapshot::HashBytes(digest, page, Types::PAGE_SIZE);
            sampled = sampled + 1;
        }
    }

    marker.sampleDigest = digest;
    marker.sampleCount = sampled;

    close(descriptor);
}

static bool NoteClone(const char* path, DiskMarker& marker)
{
    struct stat info;

    if (stat(path, &info) != 0) return false;

    marker.cloneDeviceId = static_cast<Types::U64>(info.st_dev);
    marker.cloneInode = static_cast<Types::U64>(info.st_ino);
    marker.cloneModifiedNanos = ModifiedNanos(info);

    return true;
}

static bool DiskMatches(const DiskMarker& saved, const DiskMarker& live)
{
    if (saved.attached != live.attached) return false;
    if (saved.attached == 0) return true;
    if (saved.sizeBytes != live.sizeBytes) return false;

    // A file system hands the inode of a deleted disk to the next file, often the very clone made to replace it.
    const bool reusedInode = saved.birthNanos != 0 && live.birthNanos != 0 && saved.birthNanos != live.birthNanos;

    if (live.deviceId == saved.deviceId && live.inode == saved.inode && !reusedInode)
    {
        return live.modifiedNanos == saved.modifiedNanos;
    }

    if (saved.cloneInode != 0 && live.deviceId == saved.cloneDeviceId && live.inode == saved.cloneInode)
    {
        return live.modifiedNanos == saved.cloneModifiedNanos;
    }

    if (saved.sampleCount != live.sampleCount) return false;

    return saved.sampleDigest == live.sampleDigest;
}

// What a saved structure takes in the file when |bytesPerCore| of it repeat for every core.
static Types::U64 SectionBytes(Types::U64 structureBytes, Types::U64 bytesPerCore)
{
    return structureBytes - (Types::NUM_CORES - gCoreSlots) * bytesPerCore;
}

Types::U32 Snapshot::CoreSlots()
{
    return gCoreSlots;
}

Types::Status Snapshot::Initialise(Types::U32 coreCount)
{
    Snapshot::Shutdown();
    gCoreSlots = coreCount <= COMPACT_CORE_SLOTS ? COMPACT_CORE_SLOTS : Types::NUM_CORES;

    SetError(nullptr);

    Snapshot::RegisterModule(Snapshot::Module::Memory, MEMORY_FORMAT_VERSION, Snapshot::VARIABLE_SIZE, SaveMemory, LoadMemory);
    Snapshot::RegisterModule(Snapshot::Module::Clock, 1, sizeof(Clock::SavedState), SaveClock, LoadClock);
    Snapshot::RegisterModule(Snapshot::Module::SysReg, 1, Snapshot::VARIABLE_SIZE, SaveSysReg, LoadSysReg);
    Snapshot::RegisterModule(Snapshot::Module::Mmu, 1, Snapshot::VARIABLE_SIZE, SaveMmu, LoadMmu);
    Snapshot::RegisterModule(Snapshot::Module::Exception, 1, SectionBytes(sizeof(Exception::SavedState), 4 + sizeof(Types::U32)), SaveException, LoadException);
    Snapshot::RegisterModule(Snapshot::Module::Interpreter, 1, SectionBytes(sizeof(Interpreter::SavedState), 2 * sizeof(Types::U64) + 1),
                             SaveInterpreter, LoadInterpreter);
    Snapshot::RegisterModule(Snapshot::Module::Psci, 1, sizeof(Psci::SavedState), SavePsci, LoadPsci);
    Snapshot::RegisterModule(Snapshot::Module::Rkp, 1, sizeof(Rkp::SavedState), SaveRkp, LoadRkp);
    Snapshot::RegisterModule(Snapshot::Module::Kdp, 1, sizeof(Kdp::SavedState), SaveKdp, LoadKdp);

    if (LiveInterruptFabric())
    {
        Snapshot::RegisterModule(Snapshot::Module::Timer, 1, Snapshot::VARIABLE_SIZE, SaveTimer, LoadTimer);
        Snapshot::RegisterModule(Snapshot::Module::Gic, 1, SectionBytes(sizeof(Gic::SavedState), sizeof(Gic::SavedCore)), SaveGic, LoadGic);
    }

    if (LiveIrq())
    {
        Snapshot::RegisterModule(Snapshot::Module::Irq, 1, Snapshot::VARIABLE_SIZE, SaveIrq, LoadIrq);
    }

    if (LiveUart())
    {
        Snapshot::RegisterModule(Snapshot::Module::Uart, 1, sizeof(Uart::SavedState), SaveUart, LoadUart);
    }

    if (LiveClockController())
    {
        Snapshot::RegisterModule(Snapshot::Module::ClockController, 1, Snapshot::VARIABLE_SIZE, SaveClockController,
                                 LoadClockController);
    }

    if (LiveStubRegions())
    {
        Snapshot::RegisterModule(Snapshot::Module::StubRegions, 1, Snapshot::VARIABLE_SIZE, SaveStubRegions, LoadStubRegions);
    }

    if (LiveTlmm())
    {
        Snapshot::RegisterModule(Snapshot::Module::Tlmm, 1, sizeof(Tlmm::SavedState), SaveTlmm, LoadTlmm);
    }

    if (LiveSpmi())
    {
        Snapshot::RegisterModule(Snapshot::Module::Spmi, 2, sizeof(Spmi::SavedState), SaveSpmi, LoadSpmi);
    }

    if (LivePeripherals())
    {
        Snapshot::RegisterModule(Snapshot::Module::Peripherals, 2, sizeof(Peripherals::SavedState), SavePeripherals,
                                 LoadPeripherals);
    }

    if (LiveUfs())
    {
        Snapshot::RegisterModule(Snapshot::Module::Ufs, 4, sizeof(Ufs::SavedState), SaveUfs, LoadUfs);
    }

    if (LiveMdss())
    {
        Snapshot::RegisterModule(Snapshot::Module::Mdss, 5, Mdss::PanelBytes() + sizeof(Mdss::SavedState), SaveMdss, LoadMdss);
    }

    if (LiveSmem())
    {
        Snapshot::RegisterModule(Snapshot::Module::Smem, 1, sizeof(Smem::SavedState), SaveSmem, LoadSmem);
    }

    if (LiveGlink())
    {
        Snapshot::RegisterModule(Snapshot::Module::Glink, 4, sizeof(Glink::SavedState), SaveGlink, LoadGlink);
    }

    if (LiveSpss())
    {
        Snapshot::RegisterModule(Snapshot::Module::Spss, 2, sizeof(Spss::SavedState), SaveSpss, LoadSpss);
    }

    Snapshot::RegisterModule(Snapshot::Module::Scm, 4, sizeof(Scm::SavedState), SaveScm, LoadScm);

    if (LiveVideo())
    {
        Snapshot::RegisterModule(Snapshot::Module::Video, 2, sizeof(Video::SavedState), SaveVideo, LoadVideo);
    }

    if (LiveGpr())
    {
        Snapshot::RegisterModule(Snapshot::Module::Gpr, 1, sizeof(Gpr::SavedState), SaveGpr, LoadGpr);
    }

    if (LiveSmmu())
    {
        Snapshot::RegisterModule(Snapshot::Module::Smmu, 1, sizeof(Smmu::SavedState), SaveSmmu, LoadSmmu);
    }

    if (LiveI2c())
    {
        Snapshot::RegisterModule(Snapshot::Module::I2c, 1, sizeof(I2c::SavedState), SaveI2c, LoadI2c);
    }

    if (LiveAdbPipe())
    {
        Snapshot::RegisterModule(Snapshot::Module::AdbPipe, 1, sizeof(AdbPipe::SavedState), SaveAdbPipe, LoadAdbPipe);
        Snapshot::RegisterModule(Snapshot::Module::AdbDma, 1, sizeof(AdbPipe::SavedDmaState), SaveAdbDma, LoadAdbDma);
    }

    if (LiveKgslSmmu())
    {
        Snapshot::RegisterModule(Snapshot::Module::KgslSmmu, 1, sizeof(KgslSmmu::SavedState), SaveKgslSmmu,
                                 LoadKgslSmmu);
    }

    if (LiveGpu())
    {
        Snapshot::RegisterModule(Snapshot::Module::Gpu, 1, sizeof(Gpu::SavedState), SaveGpu, LoadGpu);
    }

    if (LiveGeniI2c())
    {
        Snapshot::RegisterModule(Snapshot::Module::GeniI2c, 6, sizeof(GeniI2c::SavedState), SaveGeniI2c,
                                 LoadGeniI2c);
    }
    if (LiveTouchscreen())
    {
        Snapshot::RegisterModule(Snapshot::Module::Touchscreen, 1, sizeof(Touchscreen::SavedState), SaveTouchscreen,
                                 LoadTouchscreen);
    }
    if (LiveUfs())
    {
        Snapshot::RegisterModule(Snapshot::Module::UfsHwkm, 1, Ufs::HWKM_BYTES, SaveUfsHwkm, LoadUfsHwkm);
    }
    if (LivePdc())
    {
        Snapshot::RegisterModule(Snapshot::Module::Pdc, 1, sizeof(Pdc::SavedState), SavePdc,
                                 LoadPdc);
    }
    if (LiveWlan())
    {
        Snapshot::RegisterModule(Snapshot::Module::Wlan, 1, Snapshot::VARIABLE_SIZE, SaveWlan, LoadWlan);
    }
    if (LiveCamera())
    {
        Snapshot::RegisterModule(Snapshot::Module::Camera, 1, Snapshot::VARIABLE_SIZE, SaveCamera, LoadCamera);
    }
    if (LiveRefgen())
    {
        Snapshot::RegisterModule(Snapshot::Module::Refgen, 1, sizeof(Refgen::SavedState), SaveRefgen, LoadRefgen);
    }
    if (LiveXpu())
    {
        Snapshot::RegisterModule(Snapshot::Module::Xpu, 1, sizeof(Xpu::SavedState), SaveXpu, LoadXpu);
    }
    if (LiveTme())
    {
        Snapshot::RegisterModule(Snapshot::Module::Tme, 1, sizeof(Tme::SavedState), SaveTme, LoadTme);
    }
    if (LiveQtimer())
    {
        Snapshot::RegisterModule(Snapshot::Module::Qtimer, 1, sizeof(Qtimer::SavedState), SaveQtimer, LoadQtimer);
    }
    if (LiveShrm())
    {
        Snapshot::RegisterModule(Snapshot::Module::Shrm, 1, sizeof(Shrm::SavedState), SaveShrm, LoadShrm);
    }
    if (LiveDdrss())
    {
        Snapshot::RegisterModule(Snapshot::Module::Ddrss, 2, sizeof(Ddrss::SavedState), SaveDdrss, LoadDdrss);
    }
    if (LiveBluetooth())
    {
        Snapshot::RegisterModule(Snapshot::Module::Bluetooth, 1, sizeof(Qca6490::SavedState), SaveBluetooth, LoadBluetooth);
    }
    if (LiveUsb())
    {
        Snapshot::RegisterModule(Snapshot::Module::Usb, 1, sizeof(UsbHost::SavedState), SaveUsb, LoadUsb);
    }

    gInitialised = true;

    return Types::Status::Ok;
}

void Snapshot::Shutdown()
{
    for (Types::U32 index = 0; index < Snapshot::MODULE_COUNT; ++index)
    {
        gRegistrations[index] = {};
    }

    gMissingCount = 0;
    gRamPagesStored = 0;
    gRamLineages.clear();
    gInitialised = false;
}

bool Snapshot::IsInitialised()
{
    return gInitialised;
}

Types::Status Snapshot::RegisterModule(Snapshot::Module module, Types::U32 version, Types::U64 declaredBytes,
                                       Snapshot::SaveFunction save, Snapshot::LoadFunction load)
{
    if (!IsValidModule(module)) return Types::Status::InvalidArgument;
    if (!save || !load) return Types::Status::InvalidArgument;

    Registration& entry = gRegistrations[static_cast<Types::U32>(module)];

    entry.version = version;
    entry.declaredBytes = declaredBytes;
    entry.save = save;
    entry.load = load;
    entry.present = true;

    return Types::Status::Ok;
}

void Snapshot::UnregisterModule(Snapshot::Module module)
{
    if (!IsValidModule(module)) return;

    gRegistrations[static_cast<Types::U32>(module)] = {};
}

bool Snapshot::ModuleRegistered(Snapshot::Module module)
{
    if (!IsValidModule(module)) return false;

    return gRegistrations[static_cast<Types::U32>(module)].present;
}

bool Snapshot::ModuleIsLive(Snapshot::Module module)
{
    if (!IsValidModule(module)) return false;

    return MODULE_ROWS[static_cast<Types::U32>(module)].live();
}

const char* Snapshot::ModuleName(Snapshot::Module module)
{
    if (!IsValidModule(module)) return "unknown";

    return MODULE_ROWS[static_cast<Types::U32>(module)].name;
}

Types::U32 Snapshot::MissingModuleCount()
{
    return gMissingCount;
}

Snapshot::Module Snapshot::MissingModuleAt(Types::U32 index)
{
    if (index >= gMissingCount) return Snapshot::Module::Count;

    return gMissing[index];
}

static void CollectMissing()
{
    gMissingCount = 0;

    for (Types::U32 index = 0; index < Snapshot::MODULE_COUNT; ++index)
    {
        const Snapshot::Module module = static_cast<Snapshot::Module>(index);

        if (Snapshot::ModuleRegistered(module)) continue;
        if (!Snapshot::ModuleIsLive(module)) continue;

        gMissing[gMissingCount] = module;
        gMissingCount = gMissingCount + 1;
    }
}

static void ReportMissing(const char* verb)
{
    for (Types::U32 index = 0; index < gMissingCount; ++index)
    {
        LOG_ERROR(Log::Category::Machine, "snapshot: %s without %s state, every experiment run on this image inherits that gap",
                  verb, Snapshot::ModuleName(gMissing[index]));
    }
}

bool Snapshot::ReservationMatches(const char* path, int fd)
{
    struct stat held = {}, current = {};
    return fstat(fd, &held) == 0 && lstat(path, &current) == 0 && S_ISREG(held.st_mode) &&
           held.st_dev == current.st_dev && held.st_ino == current.st_ino;
}

// An inaccessible file or broken link must not silently become an absent sidecar.
static bool MissingFile(const std::string& path)
{
    struct stat info = {};
    return lstat(path.c_str(), &info) != 0 && errno == ENOENT;
}

static bool CloneRegular(const std::string& source, const std::string& destination, Snapshot::CloneFor use)
{
    struct stat info = {};
    return source != destination && stat(source.c_str(), &info) == 0 && S_ISREG(info.st_mode) &&
           Types::IsOk(Snapshot::CloneFile(source.c_str(), destination.c_str(), use));
}

Types::Status Snapshot::Save(const Snapshot::SaveOptions& options)
{
    SetError(nullptr);

    if (!options.path || options.path[0] == 0) return Types::Status::InvalidArgument;

    const Types::U64 started = MonotonicNanos();

    CollectMissing();

    if (gMissingCount != 0 && !options.allowIncomplete)
    {
        SetErrorModule("no save handler is registered for a live module", gMissing[0]);
        ReportMissing("refusing to save");

        return Types::Status::Unsupported;
    }

    const auto cancelled = [&]() {
        return options.reservedFd >= 0 && !ReservationMatches(options.path, options.reservedFd);
    };
    if (cancelled() || (options.reservedFd >= 0 && (!MissingFile(std::string(options.path) + ".ram") ||
                                                    !MissingFile(std::string(options.path) + ".ram.tmp"))))
    {
        SetError("snapshot output reservation was cancelled or RAM output already exists");
        return Types::Status::Fault;
    }
    const int descriptor = options.reservedFd >= 0 ? dup(options.reservedFd) :
                           open(options.path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);

    if (descriptor < 0)
    {
        SetError("the snapshot file could not be created");
        return Types::Status::NotFound;
    }

    Types::U8* buffer = static_cast<Types::U8*>(std::malloc(Snapshot::STREAM_BUFFER_BYTES));

    if (!buffer)
    {
        if (ReservationMatches(options.path, descriptor)) unlink(options.path);
        close(descriptor);
        return Types::Status::OutOfMemory;
    }

    Types::U8 header[HEADER_BYTES] = {};

    if (write(descriptor, header, HEADER_BYTES) != static_cast<ssize_t>(HEADER_BYTES))
    {
        std::free(buffer);
        if (ReservationMatches(options.path, descriptor)) unlink(options.path);
        close(descriptor);
        SetError("the snapshot header could not be written");

        return Types::Status::Fault;
    }

    Snapshot::Writer writer = {};

    writer.descriptor = descriptor;
    writer.buffer = buffer;
    writer.used = 0;
    writer.position = HEADER_BYTES;
    writer.digest = HASH_OFFSET_BASIS;
    writer.failed = false;

    DirectoryEntry directory[Snapshot::MODULE_COUNT + 1];
    Types::U32 directoryCount = 0;
    bool ok = true;

    gCurrentSavePath = options.path;
    gCurrentSaveExternalRam = !UseLegacyLz4();
    gCurrentSavePagesOnly = options.pagesOnly;
    gCurrentSaveRamTmpPath.clear();
    gCurrentSaveRamFinalPath.clear();

    for (Types::U32 index = 0; index < Snapshot::MODULE_COUNT && ok; ++index)
    {
        const Snapshot::Module module = static_cast<Snapshot::Module>(index);

        if (!Snapshot::ModuleRegistered(module)) continue;
        if (!Snapshot::ModuleIsLive(module)) continue;

        const Registration& entry = gRegistrations[index];
        const Types::U64 payloadStart = writer.position;
        const Types::U64 digestBefore = writer.digest;

        if (!entry.save(writer))
        {
            if (gLastError[0] == 0) SetErrorModule("a module refused to save its state", module);
            ok = false;
            break;
        }

        const Types::U64 payloadBytes = writer.position - payloadStart;

        if (entry.declaredBytes != Snapshot::VARIABLE_SIZE && payloadBytes != entry.declaredBytes)
        {
            SetErrorModule("a module wrote a different number of bytes than it declared", module);
            ok = false;
            break;
        }

        Types::U32 storedVersion = entry.version;
        if (module == Snapshot::Module::Memory)
        {
            storedVersion = gCurrentSaveExternalRam ? MEMORY_EXTERNAL_RAM_VERSION : MEMORY_LEGACY_LZ4_VERSION;
        }

        directory[directoryCount].moduleId = index;
        directory[directoryCount].version = storedVersion;
        directory[directoryCount].offset = payloadStart;
        directory[directoryCount].payloadBytes = payloadBytes;
        directory[directoryCount].declaredBytes = entry.declaredBytes;
        directory[directoryCount].digest = writer.digest ^ digestBefore;
        directoryCount = directoryCount + 1;
    }

    DiskMarker marker = {};
    Types::U32 sidecarFlags = 0;
    std::vector<std::string> outputs;

    if (ok && cancelled()) ok = false;
    if (ok)
    {
        const char* diskPath = options.diskPath;

        if (!diskPath || diskPath[0] == 0) diskPath = Devices::DiskAttached() ? Devices::DiskPath() : nullptr;

        HashDisk(diskPath, marker);

        if (options.bindDisk && (Devices::DiskAttached() || (diskPath && diskPath[0])))
        {
            const std::string clone = std::string(options.path) + ".disk";
            const auto saveFile = [&](const std::string& source, const std::string& dest)
            {
                if (cancelled() || (options.reservedFd >= 0 && !MissingFile(dest)) || !CloneRegular(source, dest, Snapshot::CloneFor::Snapshot)) return false;
                outputs.push_back(dest);
                return true;
            };
            if (!marker.attached || !saveFile(diskPath, clone) || !NoteClone(clone.c_str(), marker))
            {
                SetError("the backing disk could not be read or cloned");
                ok = false;
            }
            sidecarFlags = FLAG_SIDECAR_MANIFEST;
            for (const auto& sidecar : SIDECARS)
            {
                if (!ok) break;
                const std::string source = std::string(diskPath) + sidecar.suffix;
                if (MissingFile(source)) continue;
                if (!saveFile(source, clone + sidecar.suffix))
                {
                    std::snprintf(gLastError, ERROR_CAPACITY, "could not clone the %s sidecar", sidecar.suffix);
                    ok = false;
                    break;
                }
                sidecarFlags |= sidecar.flag;
            }
        }

        if (ok && !writer.WriteBytes(&marker, sizeof(marker))) ok = false;
    }

    const Types::U64 markerOffset = writer.position - sizeof(marker);
    const Types::U64 directoryOffset = writer.position;

    for (Types::U32 index = 0; index < directoryCount && ok; ++index)
    {
        Types::U8 encoded[DIRECTORY_ENTRY_BYTES];

        StoreLittle32(encoded + 0, directory[index].moduleId);
        StoreLittle32(encoded + 4, directory[index].version);
        StoreLittle64(encoded + 8, directory[index].offset);
        StoreLittle64(encoded + 16, directory[index].payloadBytes);
        StoreLittle64(encoded + 24, directory[index].declaredBytes);
        StoreLittle64(encoded + 32, directory[index].digest);

        if (!writer.WriteBytes(encoded, DIRECTORY_ENTRY_BYTES)) ok = false;
    }

    Types::U64 flushed = 0;

    while (ok && flushed < writer.used)
    {
        const ssize_t written = write(descriptor, buffer + flushed, static_cast<size_t>(writer.used - flushed));

        if (written <= 0)
        {
            ok = false;
            break;
        }

        flushed = flushed + static_cast<Types::U64>(written);
    }

    writer.used = 0;

    // The control client polls the header for completion. Publish it only after all companion files are in place.
    if (ok && cancelled()) ok = false;
    if (ok && !gCurrentSaveRamTmpPath.empty())
    {
        if (std::rename(gCurrentSaveRamTmpPath.c_str(), gCurrentSaveRamFinalPath.c_str()) != 0)
        {
            SetError("the external RAM snapshot file could not be moved into place");
            ok = false;
        }
        else outputs.push_back(gCurrentSaveRamFinalPath);
    }

    if (ok && cancelled()) ok = false;
    if (ok)
    {
        Types::U32 flags = sidecarFlags;

        if (gMissingCount != 0) flags |= Snapshot::FLAG_INCOMPLETE;
        if (marker.attached != 0) flags |= Snapshot::FLAG_DISK_BOUND;
        if (gCurrentSaveExternalRam && !gCurrentSaveRamTmpPath.empty()) flags |= Snapshot::FLAG_EXTERNAL_RAM;

        StoreLittle64(header + 0, Snapshot::FILE_MAGIC);
        StoreLittle32(header + 8, Snapshot::FORMAT_VERSION);
        StoreLittle32(header + 12, flags);
        StoreLittle64(header + 16, directoryOffset);
        StoreLittle64(header + 24, directoryCount);
        StoreLittle64(header + 32, Clock::GuestNanos());
        StoreLittle64(header + 40, *Clock::RetiredCounterStorage());
        StoreLittle64(header + 48, writer.digest);
        StoreLittle64(header + 56, writer.position);
        StoreLittle64(header + 64, gRamPagesStored);
        StoreLittle64(header + 72, markerOffset);
        StoreLittle64(header + 80, gMissingCount);
        StoreLittle64(header + HEADER_EPOCH, WallClock::GuestEpochNanos());

        if (pwrite(descriptor, header, HEADER_BYTES, 0) != static_cast<ssize_t>(HEADER_BYTES))
        {
            SetError("the snapshot header could not be finalised");
            ok = false;
        }

        gLastInfo.formatVersion = Snapshot::FORMAT_VERSION;
        gLastInfo.flags = flags;
        gLastInfo.fileBytes = writer.position;
        gLastInfo.guestNanos = Clock::GuestNanos();
        gLastInfo.instructionsRetired = *Clock::RetiredCounterStorage();
        gLastInfo.ramPagesStored = gRamPagesStored;
        gLastInfo.moduleCount = directoryCount;
        gLastInfo.missingCount = gMissingCount;
    }

    if (cancelled())
    {
        SetError("snapshot output reservation was cancelled");
        ok = false;
    }
    std::free(buffer);
    if (close(descriptor) != 0) ok = false;

    if (!ok)
    {
        if (!gLastError[0]) SetError("failed to write the snapshot");
        if (options.reservedFd < 0 || !cancelled()) unlink(options.path);
        for (const auto& output : outputs) unlink(output.c_str());
        if (!gCurrentSaveRamTmpPath.empty()) unlink(gCurrentSaveRamTmpPath.c_str());
    }

    gCurrentSavePath = nullptr;
    gCurrentSaveExternalRam = false;
    gCurrentSavePagesOnly = false;
    gCurrentSaveRamTmpPath.clear();
    gCurrentSaveRamFinalPath.clear();

    if (!ok) return Types::Status::Fault;

    gLastSaveNanos = MonotonicNanos() - started;

    if (gMissingCount != 0) ReportMissing("saved");

    return Types::Status::Ok;
}

static bool ValidSnapshotLayout(Types::U64 fileBytes, Types::U64 directoryOffset, Types::U64 directoryCount, Types::U64 markerOffset)
{
    return markerOffset >= HEADER_BYTES && markerOffset <= fileBytes && sizeof(DiskMarker) <= fileBytes - markerOffset &&
           directoryOffset >= markerOffset + sizeof(DiskMarker) && directoryOffset <= fileBytes &&
           directoryCount <= Snapshot::MODULE_COUNT + 1 && directoryCount <= (fileBytes - directoryOffset) / DIRECTORY_ENTRY_BYTES;
}

// Clone beside the live files before touching the VM. This also pins every input even if the caller removes its staging directory.
static bool BeginRewind(const Snapshot::LoadOptions& options, const DiskMarker& saved, Types::U32 flags, bool& started)
{
    const bool attached = options.diskPath && options.diskPath[0];
    if (attached != (saved.attached != 0) || attached != ((flags & Snapshot::FLAG_DISK_BOUND) != 0))
    {
        SetError("snapshot disk attachment does not match the live machine");
        return false;
    }

    struct Staging
    {
        std::vector<std::pair<std::string, std::string>> files;
        ~Staging()
        {
            for (const auto& file : files)
                if (!file.first.empty()) unlink(file.first.c_str());
        }
        bool Add(const std::string& source, const std::string& destination)
        {
            const std::string temp = destination + ".rewind.tmp";
            // These become the live files of the phone, some of which hold its secrets.
            if (!CloneRegular(source, temp, Snapshot::CloneFor::Slot)) return false;
            files.emplace_back(temp, destination);
            return true;
        }
    } staged;

    if (attached)
    {
        const std::string disk = std::string(options.path) + ".disk";
        if (!staged.Add(disk, options.diskPath))
        {
            SetError("snapshot disk is missing or could not be staged");
            return false;
        }
        DiskMarker clone = {};
        const Types::U32 samples = saved.sampleCount > 0 && saved.sampleCount <= 4096
            ? static_cast<Types::U32>(saved.sampleCount) : Snapshot::DISK_SAMPLE_COUNT;
        HashDisk(staged.files.front().first.c_str(), clone, samples);
        if (!DiskMatches(saved, clone))
        {
            SetError("snapshot disk does not match its recorded marker");
            return false;
        }

        for (const auto& sidecar : SIDECARS)
        {
            const std::string destination = std::string(options.diskPath) + sidecar.suffix;
            std::string source = disk + sidecar.suffix;
            const bool legacy = !(flags & FLAG_SIDECAR_MANIFEST);
            if (legacy && MissingFile(source)) source = std::string(options.path) + sidecar.suffix;
            const bool present = legacy ? !MissingFile(source) : (flags & sidecar.flag) != 0;
            if (!present && MissingFile(destination)) continue;
            if (!present || !staged.Add(source, destination))
            {
                std::snprintf(gLastError, ERROR_CAPACITY, "missing or unreadable snapshot sidecar: %s", sidecar.suffix);
                return false;
            }
        }
    }

    // Even resetting the GPU discards live state. No failure from here on can resume the old machine.
    started = true;
    if (!options.rewind->begin())
    {
        SetError("failed to quiesce the machine for rewind");
        return false;
    }
    for (auto& file : staged.files)
    {
        if (std::rename(file.first.c_str(), file.second.c_str()) != 0)
        {
            SetError("failed to replace backing disk or sidecar");
            return false;
        }
        file.first.clear();
    }
    if (attached && !options.rewind->reopenDisk())
    {
        SetError("failed to reopen backing disk or reload sidecar");
        return false;
    }
    return true;
}

Types::Status Snapshot::Load(const Snapshot::LoadOptions& options)
{
    SetError(nullptr);

    if (!options.path || options.path[0] == 0) return Types::Status::InvalidArgument;
    if (options.rewind && (!options.rewind->begin || !options.rewind->reopenDisk || !options.rewind->failStop))
    {
        SetError("live rewind requires quiesce, reopen and fail-stop handlers");
        return Types::Status::InvalidArgument;
    }

    const Types::U64 started = MonotonicNanos();
    const int descriptor = open(options.path, O_RDONLY | O_CLOEXEC | O_NONBLOCK);

    if (descriptor < 0)
    {
        SetError("the snapshot file could not be opened");
        return Types::Status::NotFound;
    }

    struct stat info;

    if (fstat(descriptor, &info) != 0 || !S_ISREG(info.st_mode) || static_cast<Types::U64>(info.st_size) < HEADER_BYTES)
    {
        close(descriptor);
        SetError("the snapshot file is too short to hold a header");

        return Types::Status::InvalidArgument;
    }

    const Types::U64 fileBytes = static_cast<Types::U64>(info.st_size);
    void* mapping = mmap(nullptr, static_cast<size_t>(fileBytes), PROT_READ, MAP_PRIVATE, descriptor, 0);

    close(descriptor);

    if (mapping == MAP_FAILED)
    {
        SetError("the snapshot file could not be mapped");

        return Types::Status::Fault;
    }

    Types::U8* image = static_cast<Types::U8*>(mapping);

    if (LoadLittle64(image + 0) != Snapshot::FILE_MAGIC)
    {
        munmap(image, static_cast<size_t>(fileBytes));
        SetError("this file is not a dm2q snapshot");

        return Types::Status::InvalidArgument;
    }

    const Types::U32 formatVersion = LoadLittle32(image + 8);
    if (formatVersion != Snapshot::FORMAT_VERSION && formatVersion != 2u)
    {
        munmap(image, static_cast<size_t>(fileBytes));
        SetError("the snapshot format version does not match this build");

        return Types::Status::Unsupported;
    }

    const Types::U32 flags = LoadLittle32(image + 12);
    const Types::U64 directoryOffset = LoadLittle64(image + 16);
    const Types::U64 directoryCount = LoadLittle64(image + 24);
    const Types::U64 storedDigest = LoadLittle64(image + 48);
    const Types::U64 storedBytes = LoadLittle64(image + 56);
    const Types::U64 markerOffset = LoadLittle64(image + 72);

    if (storedBytes != fileBytes)
    {
        munmap(image, static_cast<size_t>(fileBytes));
        SetError("the snapshot is truncated");

        return Types::Status::InvalidArgument;
    }

    if (!ValidSnapshotLayout(fileBytes, directoryOffset, directoryCount, markerOffset))
    {
        munmap(image, static_cast<size_t>(fileBytes));
        SetError("the snapshot directory or disk marker is out of range");

        return Types::Status::InvalidArgument;
    }

    if ((flags & Snapshot::FLAG_INCOMPLETE) != 0 && !options.allowIncomplete)
    {
        munmap(image, static_cast<size_t>(fileBytes));
        SetError("this snapshot was saved without every live module, restoring it would produce a machine that runs and is "
                 "subtly wrong");

        return Types::Status::Unsupported;
    }

    if (!options.rewind && !options.ignoreDisk)
    {
        DiskMarker saved = {};
        DiskMarker live = {};

        std::memcpy(&saved, image + markerOffset, sizeof(saved));

        const char* diskPath = options.diskPath;

        if (!diskPath || diskPath[0] == 0) diskPath = Devices::DiskAttached() ? Devices::DiskPath() : nullptr;

        const Types::U32 sampleCount = (saved.sampleCount > 0 && saved.sampleCount <= 4096)
            ? static_cast<Types::U32>(saved.sampleCount)
            : Snapshot::DISK_SAMPLE_COUNT;
        HashDisk(diskPath, live, sampleCount);

        if (!DiskMatches(saved, live))
        {
            munmap(image, static_cast<size_t>(fileBytes));
            SetError("the backing disk has diverged from the one this snapshot was taken with");

            return Types::Status::Unsupported;
        }
    }

    // Hashing 39 MB takes tens of milliseconds, and a caller may rewind to one file over and over. Any write to the file changes its ctime.
    static struct stat verified = {};
#ifdef __APPLE__
    const auto sameTime = [](const struct stat& a, const struct stat& b)
    {
        return a.st_ctimespec.tv_sec == b.st_ctimespec.tv_sec && a.st_ctimespec.tv_nsec == b.st_ctimespec.tv_nsec;
    };
#else
    const auto sameTime = [](const struct stat& a, const struct stat& b)
    {
        return a.st_ctim.tv_sec == b.st_ctim.tv_sec && a.st_ctim.tv_nsec == b.st_ctim.tv_nsec;
    };
#endif
    const bool known = verified.st_ino == info.st_ino && verified.st_dev == info.st_dev && verified.st_size == info.st_size && sameTime(verified, info);

    if ((options.rewind || !known) && Snapshot::HashBytes(HASH_OFFSET_BASIS, image + HEADER_BYTES, fileBytes - HEADER_BYTES) != storedDigest)
    {
        munmap(image, static_cast<size_t>(fileBytes));
        SetError("the snapshot body does not match its recorded digest");

        return Types::Status::Fault;
    }

    verified = info;

    gCurrentLoadPath = options.path;
    gCurrentLoadFlags = flags;
    gCurrentLoadMemoryVersion = 0;

    bool ok = true;
    Types::U32 restored = 0;
    // Freeze validated ranges before any handler can change the live machine.
    DirectoryEntry records[Snapshot::MODULE_COUNT] = {};
    Types::U32 recordCount = 0;
    bool seen[Snapshot::MODULE_COUNT] = {};
    Types::U64 previousEnd = HEADER_BYTES;

    for (Types::U64 index = 0; index < directoryCount && ok; ++index)
    {
        const Types::U8* row = image + directoryOffset + index * DIRECTORY_ENTRY_BYTES;
        const Types::U32 moduleId = LoadLittle32(row + 0);
        const Types::U32 version = LoadLittle32(row + 4);
        const Types::U64 offset = LoadLittle64(row + 8);
        const Types::U64 payloadBytes = LoadLittle64(row + 16);
        const Types::U64 declaredBytes = LoadLittle64(row + 24);

        if (moduleId >= Snapshot::MODULE_COUNT)
        {
            SetError("the snapshot names a module this build does not know");
            ok = false;
            break;
        }

        const Snapshot::Module module = static_cast<Snapshot::Module>(moduleId);

        if (seen[moduleId] || offset < previousEnd || offset > markerOffset || payloadBytes > markerOffset - offset)
        {
            SetErrorModule("duplicate or out-of-range snapshot module", module);
            ok = false;
            break;
        }
        seen[moduleId] = true;
        previousEnd = offset + payloadBytes;

        if (!Snapshot::ModuleRegistered(module))
        {
            if (module == Snapshot::Module::Mpss) continue;
            SetErrorModule("the snapshot holds state for a module with no load handler", module);
            ok = false;
            break;
        }

        const Registration& entry = gRegistrations[moduleId];

        bool versionOk = (entry.version == version);
        if (module == Snapshot::Module::Memory &&
            (version == MEMORY_LEGACY_V1_VERSION || version == MEMORY_LEGACY_LZ4_VERSION || version == MEMORY_EXTERNAL_RAM_VERSION))
        {
            versionOk = true;
        }

        if (!versionOk)
        {
            SetErrorModule("the snapshot holds a different state version for a module", module);
            ok = false;
            break;
        }

        if (entry.declaredBytes != declaredBytes || (declaredBytes != Snapshot::VARIABLE_SIZE && payloadBytes != declaredBytes))
        {
            SetErrorModule("the snapshot holds a different state size for a module", module);
            ok = false;
            break;
        }

        records[recordCount++] = { moduleId, version, offset, payloadBytes, declaredBytes, 0 };
        if (module == Snapshot::Module::Memory)
        {
            Snapshot::Reader reader = { image, offset, previousEnd, false };
            gCurrentLoadMemoryVersion = version;
            if (!ReadMemoryRecords(reader, true) || reader.Failed() || reader.Remaining() != 0)
            {
                if (gLastError[0] == 0) SetError("invalid snapshot RAM records");
                ok = false;
            }
        }
        if (module == Snapshot::Module::Mdss)
        {
            Snapshot::Reader reader = { image, offset, previousEnd, false };
            ok = ReadMdss(reader, true);
        }
    }

    for (Types::U32 index = 0; index < Snapshot::MODULE_COUNT && ok; ++index)
    {
        const Snapshot::Module module = static_cast<Snapshot::Module>(index);
        if (seen[index] || IsOptional(module)) continue;
        if (!Snapshot::ModuleRegistered(module) || !Snapshot::ModuleIsLive(module)) continue;

        SetErrorModule("a live module has no state in this snapshot, its current state would survive the restore", module);
        ok = false;
    }

    bool rewindStarted = false;
    if (ok && options.rewind)
    {
        DiskMarker saved = {};
        std::memcpy(&saved, image + markerOffset, sizeof(saved));
        ok = BeginRewind(options, saved, flags, rewindStarted);
    }
    if (ok) Mmu::InvalidateAll();

    // Before the real-time clocks load. A file without the time was written when its .dm2q was last changed, as far as anyone knows.
    const Types::U64 savedEpoch = LoadLittle64(image + HEADER_EPOCH);
    if (ok) WallClock::Resume(savedEpoch != 0 ? savedEpoch : static_cast<Types::U64>(info.st_mtime) * WallClock::NANOS_PER_SECOND);

    for (Types::U32 index = 0; index < recordCount && ok; ++index)
    {
        const DirectoryEntry& record = records[index];
        const Snapshot::Module module = static_cast<Snapshot::Module>(record.moduleId);
        const Registration& entry = gRegistrations[record.moduleId];
        Snapshot::Reader reader = { image, record.offset, record.offset + record.payloadBytes, false };
        gCurrentLoadMemoryVersion = record.version;

        if (!entry.load(reader) || reader.Failed())
        {
            if (gLastError[0] == 0) SetErrorModule("a module refused the saved state", module);
            ok = false;
            break;
        }

        if (reader.position != reader.limit)
        {
            SetErrorModule("a module consumed a different number of bytes than the snapshot holds", module);
            ok = false;
            break;
        }

        restored = restored + 1;
    }

    if (gCurrentLoadRamFd >= 0) close(gCurrentLoadRamFd);
    gCurrentLoadRamFd = -1;
    gCurrentLoadPath = nullptr;
    gCurrentLoadFlags = 0;
    gCurrentLoadMemoryVersion = 0;

    gLastInfo.formatVersion = formatVersion;
    gLastInfo.flags = flags;
    gLastInfo.fileBytes = fileBytes;
    gLastInfo.guestNanos = LoadLittle64(image + 32);
    gLastInfo.instructionsRetired = LoadLittle64(image + 40);
    gLastInfo.ramPagesStored = LoadLittle64(image + 64);
    gLastInfo.moduleCount = restored;
    gLastInfo.missingCount = static_cast<Types::U32>(LoadLittle64(image + 80));

    munmap(image, static_cast<size_t>(fileBytes));

    if (!ok)
    {
        if (rewindStarted) options.rewind->failStop(gLastError);
        return Types::Status::Fault;
    }

    gLastLoadNanos = MonotonicNanos() - started;

    return Types::Status::Ok;
}

Types::Status Snapshot::Describe(const char* path, Snapshot::Info& info)
{
    info = {};

    if (!path || path[0] == 0) return Types::Status::InvalidArgument;

    const int descriptor = open(path, O_RDONLY | O_CLOEXEC);

    if (descriptor < 0) return Types::Status::NotFound;

    Types::U8 header[HEADER_BYTES] = {};
    const ssize_t got = pread(descriptor, header, HEADER_BYTES, 0);

    close(descriptor);

    if (got != static_cast<ssize_t>(HEADER_BYTES)) return Types::Status::InvalidArgument;
    if (LoadLittle64(header + 0) != Snapshot::FILE_MAGIC) return Types::Status::InvalidArgument;

    info.formatVersion = LoadLittle32(header + 8);
    info.flags = LoadLittle32(header + 12);
    info.moduleCount = static_cast<Types::U32>(LoadLittle64(header + 24));
    info.guestNanos = LoadLittle64(header + 32);
    info.instructionsRetired = LoadLittle64(header + 40);
    info.fileBytes = LoadLittle64(header + 56);
    info.ramPagesStored = LoadLittle64(header + 64);
    info.missingCount = static_cast<Types::U32>(LoadLittle64(header + 80));

    return Types::Status::Ok;
}

const Snapshot::Info& Snapshot::LastInfo()
{
    return gLastInfo;
}

Types::U64 Snapshot::LastSaveNanos()
{
    return gLastSaveNanos;
}

Types::U64 Snapshot::LastLoadNanos()
{
    return gLastLoadNanos;
}

Types::U64 Snapshot::LastFileBytes()
{
    return gLastInfo.fileBytes;
}

const char* Snapshot::LastError()
{
    return gLastError;
}

Types::Status Snapshot::ConvertToExternalRam(const char* inPath, const char* outPath)
{
    SetError(nullptr);

    if (!inPath || inPath[0] == 0 || !outPath || outPath[0] == 0) return Types::Status::InvalidArgument;

    const Types::U64 started = MonotonicNanos();
    const int inFd = open(inPath, O_RDONLY | O_CLOEXEC);
    if (inFd < 0)
    {
        SetError("the input snapshot file could not be opened");
        return Types::Status::NotFound;
    }

    struct stat inStat = {};
    if (fstat(inFd, &inStat) != 0 || static_cast<Types::U64>(inStat.st_size) < HEADER_BYTES)
    {
        close(inFd);
        SetError("the input snapshot file is too short to hold a header");
        return Types::Status::InvalidArgument;
    }

    const Types::U64 inBytes = static_cast<Types::U64>(inStat.st_size);
    void* mapping = mmap(nullptr, static_cast<size_t>(inBytes), PROT_READ, MAP_PRIVATE, inFd, 0);
    close(inFd);

    if (mapping == MAP_FAILED)
    {
        SetError("the input snapshot file could not be mapped");
        return Types::Status::Fault;
    }

    const Types::U8* image = static_cast<const Types::U8*>(mapping);

    if (LoadLittle64(image + 0) != Snapshot::FILE_MAGIC)
    {
        munmap(mapping, static_cast<size_t>(inBytes));
        SetError("the input file is not a dm2q snapshot");
        return Types::Status::InvalidArgument;
    }

    const Types::U32 inFormatVersion = LoadLittle32(image + 8);
    if (inFormatVersion != Snapshot::FORMAT_VERSION && inFormatVersion != 2u)
    {
        munmap(mapping, static_cast<size_t>(inBytes));
        SetError("the input snapshot format version is unsupported");
        return Types::Status::Unsupported;
    }

    const Types::U32 inFlags = LoadLittle32(image + 12);
    const Types::U64 inDirOffset = LoadLittle64(image + 16);
    const Types::U64 inDirCount = LoadLittle64(image + 24);
    const Types::U64 inGuestNanos = LoadLittle64(image + 32);
    const Types::U64 inRetired = LoadLittle64(image + 40);
    const Types::U64 inStoredDigest = LoadLittle64(image + 48);
    const Types::U64 inStoredBytes = LoadLittle64(image + 56);
    const Types::U64 inMarkerOffset = LoadLittle64(image + 72);
    const Types::U64 inMissingCount = LoadLittle64(image + 80);

    if ((inFlags & Snapshot::FLAG_EXTERNAL_RAM) != 0)
    {
        munmap(mapping, static_cast<size_t>(inBytes));
        SetError("the input snapshot already uses external RAM");
        return Types::Status::InvalidArgument;
    }

    if (inStoredBytes != inBytes)
    {
        munmap(mapping, static_cast<size_t>(inBytes));
        SetError("the input snapshot is truncated");
        return Types::Status::InvalidArgument;
    }

    if (!ValidSnapshotLayout(inBytes, inDirOffset, inDirCount, inMarkerOffset))
    {
        munmap(mapping, static_cast<size_t>(inBytes));
        SetError("the input snapshot directory or disk marker is out of range");
        return Types::Status::InvalidArgument;
    }

    const Types::U64 inDigest = Snapshot::HashBytes(HASH_OFFSET_BASIS, image + HEADER_BYTES, inBytes - HEADER_BYTES);
    if (inDigest != inStoredDigest)
    {
        munmap(mapping, static_cast<size_t>(inBytes));
        SetError("the input snapshot body does not match its recorded digest");
        return Types::Status::Fault;
    }

    const std::string outTmpPath = std::string(outPath) + ".tmp";
    const std::string ramFinalPath = std::string(outPath) + ".ram";
    const std::string ramTmpPath = ramFinalPath + ".tmp";

    const int outFd = open(outTmpPath.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (outFd < 0)
    {
        munmap(mapping, static_cast<size_t>(inBytes));
        SetError("the output snapshot file could not be created");
        return Types::Status::NotFound;
    }

    Types::U8* streamBuffer = static_cast<Types::U8*>(std::malloc(Snapshot::STREAM_BUFFER_BYTES));
    if (!streamBuffer)
    {
        close(outFd);
        unlink(outTmpPath.c_str());
        munmap(mapping, static_cast<size_t>(inBytes));
        return Types::Status::OutOfMemory;
    }

    Types::U8 header[HEADER_BYTES] = {};
    if (write(outFd, header, HEADER_BYTES) != static_cast<ssize_t>(HEADER_BYTES))
    {
        std::free(streamBuffer);
        close(outFd);
        unlink(outTmpPath.c_str());
        munmap(mapping, static_cast<size_t>(inBytes));
        SetError("the output snapshot header could not be written");
        return Types::Status::Fault;
    }

    Snapshot::Writer writer = {};
    writer.descriptor = outFd;
    writer.buffer = streamBuffer;
    writer.used = 0;
    writer.position = HEADER_BYTES;
    writer.digest = HASH_OFFSET_BASIS;
    writer.failed = false;

    std::vector<DirectoryEntry> outDir;
    outDir.reserve(static_cast<size_t>(inDirCount));

    bool ok = true;
    bool convertedMemory = false;
    Types::U64 totalRamPages = 0;
    const Types::U64 bankAlign = std::max<Types::U64>(EXTERNAL_RAM_ALIGN, HostPageBytes());

    for (Types::U64 index = 0; index < inDirCount && ok; ++index)
    {
        const Types::U8* row = image + inDirOffset + index * DIRECTORY_ENTRY_BYTES;
        const Types::U32 moduleId = LoadLittle32(row + 0);
        const Types::U32 version = LoadLittle32(row + 4);
        const Types::U64 offset = LoadLittle64(row + 8);
        const Types::U64 payloadBytes = LoadLittle64(row + 16);
        const Types::U64 declaredBytes = LoadLittle64(row + 24);

        if (offset < HEADER_BYTES || offset > inMarkerOffset || payloadBytes > inMarkerOffset - offset)
        {
            SetError("an input snapshot module chunk runs past the end of the file");
            ok = false;
            break;
        }

        const Types::U64 payloadStart = writer.position;
        const Types::U64 digestBefore = writer.digest;

        if (moduleId == static_cast<Types::U32>(Snapshot::Module::Memory))
        {
            if (version != MEMORY_LEGACY_V1_VERSION && version != MEMORY_LEGACY_LZ4_VERSION)
            {
                SetError("the input snapshot Memory module version cannot be converted");
                ok = false;
                break;
            }

            Snapshot::Reader memReader = {};
            memReader.base = image;
            memReader.position = offset;
            memReader.limit = offset + payloadBytes;
            memReader.failed = false;

            Types::U64 bankCount = 0;
            if (!memReader.ReadU64(bankCount) || bankCount == 0 || bankCount > Memory::MAX_BANKS)
            {
                SetError("the input snapshot has an invalid guest RAM bank count");
                ok = false;
                break;
            }

            const int ramFd = open(ramTmpPath.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
            if (ramFd < 0)
            {
                SetError("the converted .ram file could not be created");
                ok = false;
                break;
            }

            struct ConvertedBank
            {
                Types::U64 base;
                Types::U64 size;
                Types::U64 pageSize;
                Types::U64 fileOffset;
                Types::U64 residentPages;
            };

            ConvertedBank banks[Memory::MAX_BANKS] = {};
            Types::U64 nextFileOffset = 0;
            std::vector<Types::U8> stage(static_cast<size_t>(EXTERNAL_RAM_CHUNK_BYTES));
            Types::U8 decodedPage[Types::PAGE_SIZE];

            for (Types::U64 bank = 0; bank < bankCount && ok; ++bank)
            {
                Types::U64 base = 0;
                Types::U64 size = 0;
                Types::U64 pageSize = 0;

                if (!memReader.ReadU64(base) || !memReader.ReadU64(size) || !memReader.ReadU64(pageSize))
                {
                    SetError("the input snapshot Memory bank header is truncated");
                    ok = false;
                    break;
                }

                if (pageSize != Types::PAGE_SIZE || (size & Types::PAGE_MASK) != 0)
                {
                    SetError("the input snapshot has an unsupported guest RAM page size or bank size");
                    ok = false;
                    break;
                }

                banks[bank].base = base;
                banks[bank].size = size;
                banks[bank].pageSize = pageSize;
                banks[bank].fileOffset = nextFileOffset;
                banks[bank].residentPages = 0;

                Types::U64 stageStartOffset = 0;
                Types::U64 stageBytes = 0;

                auto flushStage = [&]() -> bool {
                    if (stageBytes == 0) return true;
                    const bool wrote = PwriteAll(ramFd, stage.data(), stageBytes, banks[bank].fileOffset + stageStartOffset);
                    stageBytes = 0;
                    return wrote;
                };

                while (ok)
                {
                    Types::U64 pageNumber = 0;
                    if (!memReader.ReadU64(pageNumber))
                    {
                        SetError("the input snapshot Memory stream is truncated");
                        ok = false;
                        break;
                    }
                    if (pageNumber == RAM_PAGE_TERMINATOR) break;

                    const bool packed = (pageNumber & RAM_PAGE_COMPRESSED) != 0;
                    Types::U32 packedBytes = Types::PAGE_SIZE;
                    pageNumber &= ~RAM_PAGE_COMPRESSED;

                    if (packed && !memReader.ReadU32(packedBytes))
                    {
                        SetError("the input snapshot compressed page header is truncated");
                        ok = false;
                        break;
                    }

                    const Types::U8* payload = memReader.Take(packedBytes);
                    if (!payload)
                    {
                        SetError("the input snapshot page payload is truncated");
                        ok = false;
                        break;
                    }

                    if (pageNumber >= size / Types::PAGE_SIZE)
                    {
                        SetError("the input snapshot holds a guest RAM page outside the bank");
                        ok = false;
                        break;
                    }

                    const Types::U64 guestOffset = pageNumber << Types::PAGE_SHIFT;
                    const Types::U8* pageData = payload;
                    if (packed)
                    {
                        if (DecodeLz4(decodedPage, Types::PAGE_SIZE, payload, packedBytes) != Types::PAGE_SIZE)
                        {
                            SetError("a compressed guest RAM page could not be expanded during conversion");
                            ok = false;
                            break;
                        }
                        pageData = decodedPage;
                    }

                    if (PageIsZero(pageData, Types::PAGE_SIZE)) continue;

                    if (stageBytes != 0 && (stageStartOffset + stageBytes != guestOffset || stageBytes + Types::PAGE_SIZE > stage.size()))
                    {
                        if (!flushStage())
                        {
                            SetError("failed while writing converted sparse .ram file");
                            ok = false;
                            break;
                        }
                    }

                    if (stageBytes == 0) stageStartOffset = guestOffset;
                    std::memcpy(stage.data() + stageBytes, pageData, Types::PAGE_SIZE);
                    stageBytes += Types::PAGE_SIZE;
                    ++banks[bank].residentPages;
                    ++totalRamPages;
                }

                if (ok && !flushStage())
                {
                    SetError("failed while flushing converted sparse .ram file");
                    ok = false;
                }

                nextFileOffset += AlignUp(size, bankAlign);
            }

            if (ok && (memReader.Failed() || memReader.position != offset + payloadBytes))
            {
                SetError("the input snapshot Memory module had trailing bytes");
                ok = false;
            }

            if (ok && nextFileOffset > 0 && ftruncate(ramFd, static_cast<off_t>(nextFileOffset)) != 0)
            {
                SetError("the converted .ram file could not be sized");
                ok = false;
            }

            if (close(ramFd) != 0) ok = false;

            if (ok)
            {
                ok = writer.WriteU64(bankCount);
                for (Types::U64 bank = 0; bank < bankCount && ok; ++bank)
                {
                    ok = writer.WriteU64(banks[bank].base) &&
                         writer.WriteU64(banks[bank].size) &&
                         writer.WriteU64(banks[bank].pageSize) &&
                         writer.WriteU64(banks[bank].fileOffset) &&
                         writer.WriteU64(banks[bank].residentPages);
                }
                if (ok) ok = writer.WriteU64(nextFileOffset);
            }

            if (ok)
            {
                DirectoryEntry entry = {};
                entry.moduleId = moduleId;
                entry.version = MEMORY_EXTERNAL_RAM_VERSION;
                entry.offset = payloadStart;
                entry.payloadBytes = writer.position - payloadStart;
                entry.declaredBytes = Snapshot::VARIABLE_SIZE;
                entry.digest = writer.digest ^ digestBefore;
                outDir.push_back(entry);
                convertedMemory = true;
            }
        }
        else
        {
            if (!writer.WriteBytes(image + offset, payloadBytes))
            {
                SetError("failed while copying module payload during conversion");
                ok = false;
                break;
            }

            DirectoryEntry entry = {};
            entry.moduleId = moduleId;
            entry.version = version;
            entry.offset = payloadStart;
            entry.payloadBytes = payloadBytes;
            entry.declaredBytes = declaredBytes;
            entry.digest = writer.digest ^ digestBefore;
            outDir.push_back(entry);
        }
    }

    if (ok && !convertedMemory)
    {
        SetError("the input snapshot has no Memory module to convert");
        ok = false;
    }

    Types::U64 outMarkerOffset = writer.position;
    if (ok && !writer.WriteBytes(image + inMarkerOffset, sizeof(DiskMarker))) ok = false;

    const Types::U64 outDirOffset = writer.position;
    for (size_t index = 0; index < outDir.size() && ok; ++index)
    {
        Types::U8 encoded[DIRECTORY_ENTRY_BYTES];
        StoreLittle32(encoded + 0, outDir[index].moduleId);
        StoreLittle32(encoded + 4, outDir[index].version);
        StoreLittle64(encoded + 8, outDir[index].offset);
        StoreLittle64(encoded + 16, outDir[index].payloadBytes);
        StoreLittle64(encoded + 24, outDir[index].declaredBytes);
        StoreLittle64(encoded + 32, outDir[index].digest);

        if (!writer.WriteBytes(encoded, DIRECTORY_ENTRY_BYTES)) ok = false;
    }

    Types::U64 flushed = 0;
    while (ok && flushed < writer.used)
    {
        const ssize_t written = write(outFd, streamBuffer + flushed, static_cast<size_t>(writer.used - flushed));
        if (written <= 0)
        {
            if (written < 0 && errno == EINTR) continue;
            ok = false;
            break;
        }
        flushed += static_cast<Types::U64>(written);
    }
    writer.used = 0;

    const Types::U32 outFlags = inFlags | Snapshot::FLAG_EXTERNAL_RAM;
    if (ok)
    {
        StoreLittle64(header + 0, Snapshot::FILE_MAGIC);
        StoreLittle32(header + 8, Snapshot::FORMAT_VERSION);
        StoreLittle32(header + 12, outFlags);
        StoreLittle64(header + 16, outDirOffset);
        StoreLittle64(header + 24, outDir.size());
        StoreLittle64(header + 32, inGuestNanos);
        StoreLittle64(header + 40, inRetired);
        StoreLittle64(header + 48, writer.digest);
        StoreLittle64(header + 56, writer.position);
        StoreLittle64(header + 64, totalRamPages);
        StoreLittle64(header + 72, outMarkerOffset);
        StoreLittle64(header + 80, inMissingCount);

        if (pwrite(outFd, header, HEADER_BYTES, 0) != static_cast<ssize_t>(HEADER_BYTES))
        {
            SetError("the converted snapshot header could not be finalised");
            ok = false;
        }
    }

    std::free(streamBuffer);
    if (close(outFd) != 0) ok = false;
    munmap(mapping, static_cast<size_t>(inBytes));

    if (ok)
    {
        if (std::rename(ramTmpPath.c_str(), ramFinalPath.c_str()) != 0)
        {
            SetError("the converted .ram file could not be moved into place");
            ok = false;
        }
        else if (std::rename(outTmpPath.c_str(), outPath) != 0)
        {
            SetError("the converted snapshot file could not be moved into place");
            unlink(ramFinalPath.c_str());
            ok = false;
        }
    }

    if (!ok)
    {
        unlink(outTmpPath.c_str());
        unlink(ramTmpPath.c_str());
        return Types::Status::Fault;
    }

    gLastInfo.formatVersion = Snapshot::FORMAT_VERSION;
    gLastInfo.flags = outFlags;
    gLastInfo.fileBytes = writer.position;
    gLastInfo.guestNanos = inGuestNanos;
    gLastInfo.instructionsRetired = inRetired;
    gLastInfo.ramPagesStored = totalRamPages;
    gLastInfo.moduleCount = static_cast<Types::U32>(outDir.size());
    gLastInfo.missingCount = static_cast<Types::U32>(inMissingCount);
    gLastSaveNanos = MonotonicNanos() - started;

    return Types::Status::Ok;
}

// In a snapshot, the group bits are also the mask of the ACL that lets a manager process into its staging directory: without S_IRGRP, a clone of
// a private (0600) sidecar shuts it out. A rewind clones that file back, and the phone's copy must not keep the wider mode.
static mode_t CloneMode(mode_t source, Snapshot::CloneFor use)
{
    if (use == Snapshot::CloneFor::Slot) return S_IRUSR | S_IWUSR;
    return (source & 07777) | S_IRUSR | S_IWUSR | S_IRGRP;
}

#ifndef __APPLE__
static bool CopyRange(int sourceFd, int destinationFd, Types::U64 start, Types::U64 end)
{
    Types::U64 cursor = start;

    while (cursor < end)
    {
        off_t in = static_cast<off_t>(cursor);
        off_t out = in;
        const ssize_t copied = copy_file_range(sourceFd, &in, destinationFd, &out, static_cast<size_t>(end - cursor), 0);

        if (copied < 0 && errno == EINTR) continue;
        if (copied <= 0) break;

        cursor += static_cast<Types::U64>(copied);
    }

    if (cursor >= end) return true;

    // copy_file_range is refused across some filesystems and kernels; finish by hand.
    std::vector<Types::U8> buffer(static_cast<size_t>(Snapshot::STREAM_BUFFER_BYTES));

    while (cursor < end)
    {
        const size_t want = static_cast<size_t>(std::min<Types::U64>(buffer.size(), end - cursor));
        const ssize_t got = pread(sourceFd, buffer.data(), want, static_cast<off_t>(cursor));

        if (got < 0 && errno == EINTR) continue;
        if (got <= 0 || !PwriteAll(destinationFd, buffer.data(), static_cast<Types::U64>(got), cursor)) return false;

        cursor += static_cast<Types::U64>(got);
    }

    return true;
}

// Reflink on XFS/btrfs, otherwise a copy that keeps holes sparse.
static bool CloneOrCopy(int sourceFd, const char* destinationPath, Snapshot::CloneFor use)
{
    struct stat info = {};
    const bool regular = fstat(sourceFd, &info) == 0 && S_ISREG(info.st_mode);
    const int destinationFd = regular ? open(destinationPath, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600) : -1;

    if (destinationFd < 0) return false;

    bool ok = ioctl(destinationFd, FICLONE, sourceFd) == 0;

    if (!ok)
    {
        const Types::U64 size = static_cast<Types::U64>(info.st_size);
        std::vector<std::pair<Types::U64, Types::U64>> extents;

        LOG_INFO(Log::Category::Machine, "snapshot: %s has no reflink support (%s), copying instead", destinationPath, std::strerror(errno));

        ok = ftruncate(destinationFd, info.st_size) == 0;
        CollectFileDataExtents(sourceFd, 0, size, extents);

        for (size_t index = 0; index < extents.size() && ok; ++index)
            ok = CopyRange(sourceFd, destinationFd, extents[index].first, extents[index].second);
    }

    if (ok) ok = fchmod(destinationFd, CloneMode(info.st_mode, use)) == 0;
    if (close(destinationFd) != 0) ok = false;

    if (!ok) unlink(destinationPath);

    return ok;
}
#endif

static bool CloneOpenFile(int sourceFd, const char* destinationPath, Snapshot::CloneFor use)
{
    unlink(destinationPath);
#ifdef __APPLE__
    struct stat info = {};
    if (fclonefileat(sourceFd, AT_FDCWD, destinationPath, 0) != 0) return false;
    // It copies the mode too.
    if (stat(destinationPath, &info) == 0 && chmod(destinationPath, CloneMode(info.st_mode, use)) == 0) return true;
    unlink(destinationPath);
    return false;
#else
    return CloneOrCopy(sourceFd, destinationPath, use);
#endif
}

Types::Status Snapshot::CloneFile(const char* sourcePath, const char* destinationPath, CloneFor use)
{
    if (!sourcePath || !destinationPath) return Types::Status::InvalidArgument;

    const int sourceFd = open(sourcePath, O_RDONLY | O_CLOEXEC);
    const bool cloned = sourceFd >= 0 && CloneOpenFile(sourceFd, destinationPath, use);

    if (sourceFd >= 0) close(sourceFd);
    if (cloned) return Types::Status::Ok;

    LOG_ERROR(Log::Category::Machine, "snapshot: %s could not be cloned or copied to %s", sourcePath, destinationPath);

    return Types::Status::Unsupported;
}
