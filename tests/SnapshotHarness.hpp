#pragma once

// Snapshots of a machine whose devices are stand-ins, against the real Snapshot.cpp and Memory.cpp. SnapshotTest runs RunSnapshotTests; the
// other snapshot tests start from it or only use the stand-ins.
#include "Memory.hpp"
#include "Snapshot.hpp"

#include "AdbPipe.hpp"
#include "Camera.hpp"
#include "Clock.hpp"
#include "ClockController.hpp"
#include "Ddrss.hpp"
#include "Devices.hpp"
#include "Exception.hpp"
#include "GeniI2c.hpp"
#include "Gic.hpp"
#include "Glink.hpp"
#include "Gpr.hpp"
#include "Gpu.hpp"
#include "I2c.hpp"
#include "Interpreter.hpp"
#include "Irq.hpp"
#include "Kdp.hpp"
#include "KgslSmmu.hpp"
#include "Log.hpp"
#include "Mdss.hpp"
#include "Mmu.hpp"
#include "Pdc.hpp"
#include "Peripherals.hpp"
#include "Psci.hpp"
#include "Qca6490.hpp"
#include "Qtimer.hpp"
#include "Refgen.hpp"
#include "Rkp.hpp"
#include "Scm.hpp"
#include "Shrm.hpp"
#include "Smem.hpp"
#include "Smmu.hpp"
#include "Spmi.hpp"
#include "Spss.hpp"
#include "Ssc.hpp"
#include "StubRegions.hpp"
#include "SysReg.hpp"
#include "Timer.hpp"
#include "Tlmm.hpp"
#include "Tme.hpp"
#include "Touchscreen.hpp"
#include "Uart.hpp"
#include "Ufs.hpp"
#include "UsbHost.hpp"
#include "Video.hpp"
#include "Wlan.hpp"
#include "Xpu.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <filesystem>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#ifdef __linux__
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <sys/ioctl.h>
#endif
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

// --- Minimal stubs for symbols referenced by Snapshot.cpp & Memory.cpp ---
namespace Log
{
    bool IsEnabled(Category, Level) { return false; }
    void Emit(Category, Level, const char*, ...) {}
    void Flush() {}
}

namespace Clock
{
    static Types::U64 gRetired = 123456;
    static Types::U64 gGuestNs = 987654321;
    Types::U64 GuestNanos() { return gGuestNs; }
    Types::U64* RetiredCounterStorage() { return &gRetired; }
    bool SaveState(SavedState& state) { state = {}; return true; }
    bool RestoreState(const SavedState&) { return true; }
}

namespace SysReg
{
    Types::U64 StateBytes() { return 16; }
    bool SaveState(void* dst, Types::U64 n) { std::memset(dst, 0x42, static_cast<size_t>(n)); return true; }
    bool RestoreState(const void*, Types::U64) { return true; }
}

namespace Mmu
{
    static Context gCtx = {};
    const Context& GetContext(Types::U32) { return gCtx; }
    void SetContext(Types::U32, const Context& c) { gCtx = c; }
    void InvalidateAll() {}
}

static Exception::SavedState gException;
namespace Exception { void SaveState(SavedState& s) { s = gException; } void RestoreState(const SavedState& s) { gException = s; } }
static Interpreter::SavedState gInterpreter;
namespace Interpreter { void SaveState(SavedState& s) { s = gInterpreter; } void RestoreState(const SavedState& s) { gInterpreter = s; } }
namespace Psci { void SaveState(SavedState& s) { s = {}; } void RestoreState(const SavedState&) {} }
namespace Rkp { void SaveState(SavedState& s) { s = {}; } void RestoreState(const SavedState&) {} }
namespace Kdp { void SaveState(SavedState& s) { s = {}; } void RestoreState(const SavedState&) {} }
namespace Scm { void SaveState(SavedState& s) { s = {}; } bool RestoreState(const SavedState&) { return true; } }

static Gic::SavedState gGic;
static Types::U32 gGicCores = 0;
namespace Gic { Types::U32 CoreCount() { return gGicCores; } bool SaveState(SavedState& s) { s = gGic; return true; } bool RestoreState(const SavedState& s) { gGic = s; return true; } }
namespace Irq { Types::U32 LineCount() { return 0; } bool SaveState(SavedLine*, Types::U32) { return true; } bool RestoreState(const SavedLine*, Types::U32) { return true; } }
namespace Uart { Irq::Line InterruptLine() { return Irq::INVALID_LINE; } void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace Timer {
    Types::U64 VirtualOffset(Types::U32) { return 0; }
    bool SetVirtualOffset(Types::U32, Types::U64) { return true; }
    Types::U64 ReadControl(Types::U32, Id) { return 0; }
    Types::U64 ReadCompare(Types::U32, Id) { return 0; }
    void WriteCompare(Types::U32, Id, Types::U64) {}
    void WriteControl(Types::U32, Id, Types::U64) {}
    void Update() {}
}
static bool gMdssLive = false; // set before Snapshot::Initialise
namespace Devices {
    bool IsInitialised() { return gMdssLive; }
    bool ModuleIsPresent(Module module) { return gMdssLive && module == Module::Mdss; }
    bool DiskAttached() { return false; }
    const char* DiskPath() { return nullptr; }
}
namespace Gpr { bool IsInitialised() { return false; } void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace ClockController { Types::U64 StateBytes() { return 0; } bool SaveState(Types::U8*, Types::U64) { return true; } bool RestoreState(const Types::U8*, Types::U64) { return true; } }
namespace StubRegions { Types::U64 StateBytes() { return 0; } bool SaveState(Types::U8*, Types::U64) { return true; } bool RestoreState(const Types::U8*, Types::U64) { return true; } }
namespace Tlmm { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace Spmi { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace Peripherals { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace Ufs
{
    void SaveState(SavedState&) {}
    bool RestoreState(const SavedState&) { return true; }
    void SaveHwkm(Types::U8*) {}
    void RestoreHwkm(const Types::U8*) {}
}
namespace Mdss
{
    Types::U64 PanelBytes() { return 4096; }
    void SaveState(SavedState&, Types::U8*, Types::U64) {}
    int gRestores = 0;
    bool RestoreState(const SavedState&, const Types::U8*, Types::U64) { ++gRestores; return true; }
    std::string gRefusal;
    std::string StateRefusal(const SavedState&, const Types::U8*, Types::U64) { return gRefusal; }
}
namespace Smem { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace Glink { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace Spss { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace Video { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace Smmu { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace I2c { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace GeniI2c { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace Touchscreen
{
    void SaveState(SavedState&) {}
    bool RestoreState(const SavedState&) { return true; }
}
namespace Pdc { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace Refgen { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace Xpu { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace Tme { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace Qtimer { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace Shrm { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace Ddrss { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace Qca6490 { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace UsbHost { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace Wlan { void SaveState(std::vector<Types::U8>&) {} bool RestoreState(const Types::U8*, Types::U64) { return true; } }
namespace Camera { void SaveState(std::vector<Types::U8>&) {} bool RestoreState(const Types::U8*, Types::U64) { return true; } }
static Ssc::Environment gEnvironment = {};
static Types::U32 gEnvironmentChanges = 0;
namespace Ssc
{
    Environment CurrentEnvironment() { return gEnvironment; }
    void SetEnvironment(const Environment& environment) { gEnvironment = environment; ++gEnvironmentChanges; }
}
namespace AdbPipe
{
    void SaveState(SavedState&) {}
    bool RestoreState(const SavedState&) { return true; }
    bool UsesDma() { return false; }
    void SaveDmaState(SavedDmaState&) {}
    void RestoreDmaState(const SavedDmaState&) {}
}
namespace KgslSmmu { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }
namespace Gpu { void SaveState(SavedState&) {} bool RestoreState(const SavedState&) { return true; } }

// --- Test state for Cpu and optional Mpss modules ---
static Types::U64 gCpuMagic = 0xCAFEBABE11223344ULL;
static Types::U64 gMpssMagic = 0x55AA66BB77CC88DDULL;
static bool gMpssLoaded = false;

static bool SaveCpu(Snapshot::Writer& w) { return w.WriteU64(gCpuMagic); }
static bool LoadCpu(Snapshot::Reader& r) { return r.ReadU64(gCpuMagic); }
static bool StoreMpss(Snapshot::Writer& w) { return w.WriteU64(gMpssMagic); }
static bool LoadMpss(Snapshot::Reader& r) { gMpssLoaded = true; return r.ReadU64(gMpssMagic); }

static int CountOpenFds()
{
    DIR* dir = opendir("/dev/fd");
    if (!dir) return -1;
    int count = 0;
    while (readdir(dir) != nullptr) ++count;
    closedir(dir);
    return count;
}

static void Check(bool cond, const char* msg)
{
    if (!cond)
    {
        std::fprintf(stderr, "FAIL: %s (lastError=%s)\n", msg, Snapshot::LastError());
        std::exit(1);
    }
}

// A directory of this process's own, which goes away when it exits.
static const std::string& TestDirectory()
{
    static const std::string directory = []
    {
        const char* const base = std::getenv("TMPDIR");
        std::string path = std::string(base != nullptr && base[0] != 0 ? base : "/tmp") + "/dm2q-snapshot-XXXXXX";
        Check(mkdtemp(path.data()) != nullptr, "create a temporary directory");
        return path;
    }();
    static const int registered = std::atexit([]
    {
        std::error_code ignored;
        std::filesystem::remove_all(TestDirectory(), ignored);
    });
    static_cast<void>(registered);

    return directory;
}

static void FillCores(Types::U32 cores)
{
    gException = {};
    gInterpreter = {};
    std::memset(&gGic, 0, sizeof(gGic));
    for (Types::U32 core = 0; core < cores; ++core)
    {
        gException.pendingIrq[core] = static_cast<Types::U8>(core + 1);
        gException.il[core] = static_cast<Types::U8>(core + 0x40);
        gException.pendingExit[core] = 0xE0000000u + core;
        gInterpreter.exclusiveAddress[core] = 0xA000 + core;
        gInterpreter.exclusiveSize[core] = 0xB000 + core;
        gInterpreter.exclusiveValid[core] = 1;
        gGic.cores[core].mpidr = Types::U64(core) << 8;
        gGic.cores[core].priority[Gic::PRIVATE_LIMIT - 1] = static_cast<Types::U8>(core + 0x80);
    }
    gInterpreter.systemSequence = 0x1111;
    gInterpreter.tagSeed = 0x2222;
    gGic.coreCount = cores;
    gGic.sharedRouter[0] = 0x3333;
    gGic.itsDevices[0].deviceId = 0x4444;
    gGic.lpiTarget[Gic::LPI_COUNT - 1] = 0x55;
}

static Types::U64 DeclaredBytes(const char* path, Snapshot::Module module)
{
    // The header holds the directory offset at 16 and its row count at 24; a 40-byte row holds the module and, at 24, the size.
    std::FILE* file = std::fopen(path, "rb");
    Check(file != nullptr, "open snapshot");
    Types::U64 header[4] = {};
    Check(std::fread(header, sizeof(header), 1, file) == 1, "read the snapshot header");
    Check(std::fseek(file, static_cast<long>(header[2]), SEEK_SET) == 0, "seek to the directory");
    Types::U64 found = 0;
    for (Types::U64 index = 0; index < header[3]; ++index)
    {
        Types::U64 row[5] = {};
        Check(std::fread(row, sizeof(row), 1, file) == 1, "read a directory row");
        if (static_cast<Types::U32>(row[0]) == static_cast<Types::U32>(module)) found = row[3];
    }
    std::fclose(file);
    return found;
}

static void CheckCoreSlots(const std::string& dir)
{
    // 8 per-core records of 8, 17 and sizeof(SavedCore) bytes: the layout from when Types::NUM_CORES was 8.
    static constexpr Types::U64 EXCEPTION_8 = 8 * 8, INTERPRETER_8 = 8 * 17 + 16;
    static constexpr Types::U64 GIC_8 = sizeof(Gic::SavedState) - (Types::NUM_CORES - 8) * sizeof(Gic::SavedCore);
    const std::string eight = dir + "/cores8.dm2q", nine = dir + "/cores9.dm2q";

    for (const Types::U32 cores : { 8u, 9u })
    {
        gGicCores = cores;
        Check(Types::IsOk(Snapshot::Initialise(cores)), "Initialise with a core count");
        Check(Snapshot::CoreSlots() == (cores == 8 ? 8u : Types::NUM_CORES), "slot count follows the core count");
        Snapshot::RegisterModule(Snapshot::Module::Cpu, 1, 8, SaveCpu, LoadCpu);
        const std::string& path = cores == 8 ? eight : nine;
        FillCores(cores);
        const Snapshot::SaveOptions save = { path.c_str(), nullptr, true, false };
        Check(Types::IsOk(Snapshot::Save(save)), "save with a core count");
        const Exception::SavedState exception = gException;
        const Interpreter::SavedState interpreter = gInterpreter;
        const std::vector<Types::U8> gic(reinterpret_cast<Types::U8*>(&gGic), reinterpret_cast<Types::U8*>(&gGic + 1));
        FillCores(0);
        const Snapshot::LoadOptions load = { path.c_str(), nullptr, false, true };
        Check(Types::IsOk(Snapshot::Load(load)), "load with the same core count");
        Check(std::memcmp(&exception, &gException, sizeof(exception)) == 0, "exception state survives");
        Check(std::memcmp(interpreter.exclusiveAddress, gInterpreter.exclusiveAddress, sizeof(interpreter.exclusiveAddress)) == 0 &&
              std::memcmp(interpreter.exclusiveSize, gInterpreter.exclusiveSize, sizeof(interpreter.exclusiveSize)) == 0 &&
              std::memcmp(interpreter.exclusiveValid, gInterpreter.exclusiveValid, sizeof(interpreter.exclusiveValid)) == 0 &&
              gInterpreter.systemSequence == 0x1111 && gInterpreter.tagSeed == 0x2222, "interpreter state survives");
        Check(std::memcmp(gic.data(), &gGic, gic.size()) == 0, "interrupt controller state survives");
    }

    Check(DeclaredBytes(eight.c_str(), Snapshot::Module::Exception) == EXCEPTION_8, "8-core exception layout");
    Check(DeclaredBytes(eight.c_str(), Snapshot::Module::Interpreter) == INTERPRETER_8, "8-core interpreter layout");
    Check(DeclaredBytes(eight.c_str(), Snapshot::Module::Gic) == GIC_8, "8-core interrupt controller layout");
    const Snapshot::LoadOptions wrong = { eight.c_str(), nullptr, false, true };
    Check(!Types::IsOk(Snapshot::Load(wrong)), "a 9-core machine refuses an 8-core snapshot");
    gGicCores = 0;
    std::printf("PASS test5: per-core sections for 8 and 9 cores\n");
}

static void FillPage(Types::GuestPhys addr, Types::U8 seed)
{
    Types::U8 page[Types::PAGE_SIZE];
    for (Types::U32 i = 0; i < Types::PAGE_SIZE; ++i)
        page[i] = static_cast<Types::U8>((seed + i * 31u) ^ 0xA5u);
    Check(Types::IsOk(Memory::WriteBlock(addr, page, sizeof(page))), "WriteBlock FillPage");
}

static void VerifyPage(Types::GuestPhys addr, Types::U8 seed, const char* label)
{
    Types::U8 page[Types::PAGE_SIZE];
    Check(Types::IsOk(Memory::ReadBlock(addr, page, sizeof(page))), "ReadBlock VerifyPage");
    for (Types::U32 i = 0; i < Types::PAGE_SIZE; ++i)
    {
        const Types::U8 expected = static_cast<Types::U8>((seed + i * 31u) ^ 0xA5u);
        if (page[i] != expected)
        {
            std::fprintf(stderr, "FAIL: %s mismatch at byte %u (got 0x%02x want 0x%02x)\n", label, i, page[i], expected);
            std::exit(1);
        }
    }
}

static void VerifyZeroPage(Types::GuestPhys addr, const char* label)
{
    Types::U8 page[Types::PAGE_SIZE];
    Check(Types::IsOk(Memory::ReadBlock(addr, page, sizeof(page))), "ReadBlock VerifyZeroPage");
    for (Types::U32 i = 0; i < Types::PAGE_SIZE; ++i)
    {
        if (page[i] != 0)
        {
            std::fprintf(stderr, "FAIL: %s expected zero at byte %u (got 0x%02x)\n", label, i, page[i]);
            std::exit(1);
        }
    }
}

// Contiguous pieces of the file on disk. 0 when the filesystem cannot tell.
static Types::U64 CountExtents(const std::string& path)
{
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    Check(fd >= 0, "open for extents");
    Check(fsync(fd) == 0, "fsync for extents");
    Types::U64 count = 0;
#ifdef __APPLE__
    off_t next = -1;
    for (off_t at = 0; (at = lseek(fd, at, SEEK_DATA)) >= 0;)
    {
        const off_t end = lseek(fd, at, SEEK_HOLE);
        while (at < end)
        {
            struct log2phys where = {};
            where.l2p_contigbytes = end - at;
            where.l2p_devoffset = at;
            if (fcntl(fd, F_LOG2PHYS_EXT, &where) != 0 || where.l2p_contigbytes <= 0) { close(fd); return 0; }
            if (where.l2p_devoffset != next) ++count;
            next = where.l2p_devoffset + where.l2p_contigbytes;
            at += where.l2p_contigbytes;
        }
    }
#else
    struct fiemap map = {};
    map.fm_length = ~0ull;
    map.fm_flags = FIEMAP_FLAG_SYNC;
    if (ioctl(fd, FS_IOC_FIEMAP, &map) == 0) count = map.fm_mapped_extents;
#endif
    close(fd);
    return count;
}

// A guest dirties single pages all over its RAM, and zeroes others. Every generation of saves has to keep the .ram file
// in few pieces, or a cold restore turns into random reads.
static void CheckGenerationsStayContiguous(const std::string& dir, Types::GuestPhys bank)
{
    constexpr Types::U64 FIRST = 512, PAGES = 2048; // 2 MB to 10 MB of bank 0
    const auto page = [bank](Types::U64 index) { return bank + (FIRST + index) * Types::PAGE_SIZE; };
    const Types::U8 zeros[Types::PAGE_SIZE] = {};
    const auto value = [](Types::U64 index, int generation) -> Types::U8
    {
        for (int g = generation; g > 0; --g)
        {
            if (index % 8 == static_cast<Types::U64>(g)) return 0;                              // zeroed in g
            if (index % 8 == static_cast<Types::U64>(g) + 4) return static_cast<Types::U8>(0xC0 + g); // rewritten in g
        }
        return static_cast<Types::U8>(1 + index % 100);
    };
    for (Types::U64 index = 0; index < PAGES; ++index) FillPage(page(index), value(index, 0));

    std::string path;
    Types::U64 extents[4] = {};
    for (int generation = 0; generation < 4; ++generation)
    {
        for (Types::U64 index = 0; index < PAGES && generation != 0; ++index)
        {
            // The odd megabytes stay untouched, so they have to come from the older file.
            if ((index / 256) % 2 != 0) continue;
            if (index % 8 == static_cast<Types::U64>(generation)) Check(Types::IsOk(Memory::WriteBlock(page(index), zeros, sizeof(zeros))), "zero a page");
            if (index % 8 == static_cast<Types::U64>(generation) + 4) FillPage(page(index), value(index, generation));
        }
        path = dir + "/generation" + std::to_string(generation) + ".dm2q";
        Check(Types::IsOk(Snapshot::Save({ path.c_str(), nullptr, false, false })), "Save a generation");
        extents[generation] = CountExtents(path + ".ram");
        for (Types::U64 index = 0; index < PAGES; ++index) FillPage(page(index), 0xEE);
        Check(Types::IsOk(Snapshot::Load({ path.c_str(), nullptr, false, true })), "Load a generation");
        for (Types::U64 index = 0; index < PAGES; ++index)
        {
            const Types::U8 want = value(index, (index / 256) % 2 != 0 ? 0 : generation);
            if (want == 0) VerifyZeroPage(page(index), "zeroed page of a generation");
            else VerifyPage(page(index), want, "page of a generation");
        }
        // 8 blocks of 1 MiB plus the few pages the other tests left. Page-sized patches fail this on XFS.
        // APFS merges them itself and spreads a file over whatever space is free, so there only the contents are checked.
#if !defined(__APPLE__)
        Check(extents[generation] <= 40, "a generation's .ram stays in few extents");
#endif
    }
    std::printf("PASS generations: .ram extents %llu, %llu, %llu, %llu\n", static_cast<unsigned long long>(extents[0]),
                static_cast<unsigned long long>(extents[1]), static_cast<unsigned long long>(extents[2]),
                static_cast<unsigned long long>(extents[3]));
}

// A published golden is 0400 or 0444; the disk a rewind clones from it is the phone's own and has to take writes.
static void TestReadOnlyClone(const std::string& dir)
{
    const std::string golden = dir + "/golden.disk";
    const std::string slot = dir + "/slot.disk";
    const mode_t modes[][2] = { { 0400, 0600 }, { 0444, 0600 }, { 0640, 0600 }, { 0600, 0600 } };

    for (const auto& mode : modes)
    {
        unlink(golden.c_str());
        int fd = open(golden.c_str(), O_WRONLY | O_CREAT | O_EXCL, 0600);
        Check(fd >= 0 && write(fd, "golden", 6) == 6 && fchmod(fd, mode[0]) == 0 && close(fd) == 0, "write golden disk");

        for (int rewind = 0; rewind < 2; ++rewind) // the second one replaces the disk of the first
        {
            Check(Types::IsOk(Snapshot::CloneFile(golden.c_str(), slot.c_str(), Snapshot::CloneFor::Slot)), "clone golden disk");
            struct stat info = {};
            Check(stat(slot.c_str(), &info) == 0 && (info.st_mode & 07777) == mode[1], "the clone is for its owner only, who can write it");
            fd = open(slot.c_str(), O_RDWR);
            char text[7] = {};
            Check(fd >= 0 && pread(fd, text, 6, 0) == 6 && std::strcmp(text, "golden") == 0, "the clone has the golden's data");
            Check(pwrite(fd, "phone!", 6, 0) == 6 && close(fd) == 0, "write to the clone");
        }

        struct stat info = {};
        Check(stat(golden.c_str(), &info) == 0 && (info.st_mode & 07777) == mode[0], "the golden keeps its mode");
    }

    // A manager process reads the parts of a snapshot as a member of their group.
    const mode_t saved[][2] = { { 0600, 0640 }, { 0400, 0640 }, { 0640, 0640 }, { 0644, 0644 }, { 0660, 0660 } };
    for (const auto& mode : saved)
    {
        struct stat info = {};
        Check(chmod(golden.c_str(), mode[0]) == 0, "set the live file's mode");
        Check(Types::IsOk(Snapshot::CloneFile(golden.c_str(), slot.c_str(), Snapshot::CloneFor::Snapshot)), "clone into a snapshot");
        Check(stat(slot.c_str(), &info) == 0 && (info.st_mode & 07777) == mode[1], "a snapshot's file is readable by its group");
    }

    std::printf("PASS clone: a read-only golden disk gives a writable slot disk\n");
}

[[maybe_unused]] static void RunSnapshotTests(const std::string& dir)
{
    TestReadOnlyClone(dir);

    // 3 banks: 64 MB primary (exceeds macOS boot-volume APFS sparse threshold), 256 KB secondary, 4 KB tiny bank
    constexpr Types::U64 BANK0_BASE = 0x80000000ULL;
    constexpr Types::U64 BANK0_SIZE = 64ULL << 20;
    constexpr Types::U64 BANK1_BASE = 0x90000000ULL;
    constexpr Types::U64 BANK1_SIZE = 256ULL << 10;
    constexpr Types::U64 BANK2_BASE = 0x91000000ULL;
    constexpr Types::U64 BANK2_SIZE = Types::PAGE_SIZE;

    Memory::Config mcfg = { BANK0_BASE, BANK0_SIZE };
    Check(Types::IsOk(Memory::Initialise(mcfg)), "Memory::Initialise");
    Check(Types::IsOk(Memory::AddBank(BANK1_BASE, BANK1_SIZE)), "Memory::AddBank 1");
    Check(Types::IsOk(Memory::AddBank(BANK2_BASE, BANK2_SIZE)), "Memory::AddBank 2");
    Check(Types::IsOk(Snapshot::Initialise()), "Snapshot::Initialise");
    Check(Types::IsOk(Snapshot::RegisterModule(Snapshot::Module::Cpu, 1, 8, SaveCpu, LoadCpu)), "Register Cpu");

    // Verify Module::Mpss name & optionality when unregistered
    Check(std::strcmp(Snapshot::ModuleName(Snapshot::Module::Mpss), "mpss") == 0, "Module::Mpss name is 'mpss'");
    Check(!Snapshot::ModuleIsLive(Snapshot::Module::Mpss), "unregistered Mpss is not live");

    void* origHost0 = Memory::HostPointer(BANK0_BASE);
    void* origHost1 = Memory::HostPointer(BANK1_BASE);
    void* origHost2 = Memory::HostPointer(BANK2_BASE);

    // Populate sparse non-zero pages across multiple 4 MB chunks + an explicitly zeroed resident page
    FillPage(BANK0_BASE + 0 * Types::PAGE_SIZE, 0x11);
    FillPage(BANK0_BASE + 1 * Types::PAGE_SIZE, 0x22); // contiguous run with page 0
    FillPage(BANK0_BASE + 1025 * Types::PAGE_SIZE, 0x33); // chunk 1 (past 4 MB)
    FillPage(BANK0_BASE + 2500 * Types::PAGE_SIZE, 0x44); // chunk 2 (past 8 MB)
    FillPage(BANK0_BASE + 500 * Types::PAGE_SIZE, 0x99);
    {
        Types::U8 zeros[Types::PAGE_SIZE] = {};
        Check(Types::IsOk(Memory::WriteBlock(BANK0_BASE + 500 * Types::PAGE_SIZE, zeros, sizeof(zeros))), "zero page 500");
    }
    FillPage(BANK1_BASE + 7 * Types::PAGE_SIZE, 0x55);
    FillPage(BANK2_BASE + 0 * Types::PAGE_SIZE, 0x66);

    // === TEST 1: Fast Snapshot v2 save & sparse .ram verification ===
    unsetenv("DM2Q_SNAPSHOT_LEGACY_LZ4");
    const std::string snapV2 = dir + "/fast_v2.dm2q";
    const std::string snapV2Ram = snapV2 + ".ram";
    gCpuMagic = 0x1122334455667788ULL;
    {
        Snapshot::SaveOptions opt = { snapV2.c_str(), nullptr, false, false };
        Check(Types::IsOk(Snapshot::Save(opt)), "Save v2 snapshot (complete without Mpss)");
    }

    Snapshot::Info infoV2 = {};
    Check(Types::IsOk(Snapshot::Describe(snapV2.c_str(), infoV2)), "Describe v2");
    Check((infoV2.flags & Snapshot::FLAG_EXTERNAL_RAM) != 0, "v2 sets FLAG_EXTERNAL_RAM");
    Check((infoV2.flags & Snapshot::FLAG_INCOMPLETE) == 0, "v2 not marked incomplete without Mpss");
    Check(infoV2.ramPagesStored == 6, "exact 6 non-zero pages stored (zeroed page 500 skipped)");
    Check(infoV2.fileBytes < (16ULL << 20), "v2 .dm2q excludes RAM payload");

    struct stat ramStat = {};
    Check(stat(snapV2Ram.c_str(), &ramStat) == 0, ".ram file exists");
    const Types::U64 expectedLogical = BANK0_SIZE + BANK1_SIZE + 16384ULL;
    Check(static_cast<Types::U64>(ramStat.st_size) == expectedLogical, ".ram logical size matches 16KB-aligned banks");
    const Types::U64 allocatedBytes = static_cast<Types::U64>(ramStat.st_blocks) * 512ULL;
    Check(allocatedBytes < expectedLogical / 4, ".ram file preserves sparse holes on filesystem");
    std::printf("PASS test1: v2 .dm2q=%llu bytes, .ram logical=%llu bytes, allocated=%llu bytes\n",
                static_cast<unsigned long long>(infoV2.fileBytes),
                static_cast<unsigned long long>(ramStat.st_size),
                static_cast<unsigned long long>(allocatedBytes));

    // === TEST 2: Load v2 + VA preservation + CoW isolation + no FD leak ===
    // Corrupt live RAM before load
    FillPage(BANK0_BASE + 0 * Types::PAGE_SIZE, 0xEE);
    FillPage(BANK0_BASE + 200 * Types::PAGE_SIZE, 0xEE);
    gCpuMagic = 0;

    {
        Snapshot::LoadOptions opt = { snapV2.c_str(), nullptr, false, true };
        Check(Types::IsOk(Snapshot::Load(opt)), "Load v2 snapshot");
    }
    Check(Memory::HostPointer(BANK0_BASE) == origHost0, "Bank 0 host VA preserved after MAP_FIXED");
    Check(Memory::HostPointer(BANK1_BASE) == origHost1, "Bank 1 host VA preserved after MAP_FIXED");
    Check(Memory::HostPointer(BANK2_BASE) == origHost2, "Bank 2 host VA preserved after MAP_FIXED");
    Check(gCpuMagic == 0x1122334455667788ULL, "Cpu state restored");
    VerifyPage(BANK0_BASE + 0 * Types::PAGE_SIZE, 0x11, "v2 bank0 p0");
    VerifyPage(BANK0_BASE + 1 * Types::PAGE_SIZE, 0x22, "v2 bank0 p1");
    VerifyPage(BANK0_BASE + 1025 * Types::PAGE_SIZE, 0x33, "v2 bank0 p1025");
    VerifyPage(BANK0_BASE + 2500 * Types::PAGE_SIZE, 0x44, "v2 bank0 p2500");
    VerifyZeroPage(BANK0_BASE + 200 * Types::PAGE_SIZE, "v2 bank0 p200 zeroed");
    VerifyZeroPage(BANK0_BASE + 500 * Types::PAGE_SIZE, "v2 bank0 p500 zeroed");
    VerifyPage(BANK1_BASE + 7 * Types::PAGE_SIZE, 0x55, "v2 bank1 p7");
    VerifyPage(BANK2_BASE + 0 * Types::PAGE_SIZE, 0x66, "v2 bank2 p0");

    // CoW isolation between live Bank 0 and an independent MAP_PRIVATE mapping + on-disk .ram
    const int checkFd = open(snapV2Ram.c_str(), O_RDONLY | O_CLOEXEC);
    Check(checkFd >= 0, "open .ram for CoW check");
    Types::U8* peerMap = static_cast<Types::U8*>(mmap(nullptr, BANK0_SIZE, PROT_READ | PROT_WRITE, MAP_PRIVATE, checkFd, 0));
    Check(peerMap != MAP_FAILED, "peer MAP_PRIVATE mapping");
    const Types::U8 origByte0 = peerMap[0];

    // Mutate live Bank 0 page 0
    Types::U8* liveHost0 = static_cast<Types::U8*>(Memory::HostPointer(BANK0_BASE));
    liveHost0[0] = static_cast<Types::U8>(origByte0 ^ 0xFFu);
    Check(peerMap[0] == origByte0, "CoW isolation: peer mapping unaffected by live Bank 0 write");

    Types::U8 diskByte0 = 0;
    Check(pread(checkFd, &diskByte0, 1, 0) == 1 && diskByte0 == origByte0, "CoW isolation: .ram file on disk unmodified");
    munmap(peerMap, BANK0_SIZE);
    close(checkFd);

    // Repeated in-process reload: reverts CoW mutation and leaks 0 FDs
    const int fdsBefore = CountOpenFds();
    for (int iter = 0; iter < 10; ++iter)
    {
        liveHost0[0] = static_cast<Types::U8>(origByte0 ^ 0x5Au);
        Snapshot::LoadOptions opt = { snapV2.c_str(), nullptr, false, true };
        Check(Types::IsOk(Snapshot::Load(opt)), "Repeated rewind Load v2");
        Check(liveHost0[0] == origByte0, "Repeated rewind restores CoW-mutated byte");
    }
    const int fdsAfter = CountOpenFds();
    Check(fdsBefore == fdsAfter, "Zero FD leaks across 10 MapBankFromFile remaps");
    std::printf("PASS test2: CoW isolation + 10x rewind FD stability (fds=%d)\n", fdsAfter);

    // === TEST 3: Save v2 FROM a restored file-backed v2 snapshot (untouched non-zero pages preserved) ===
    {
        Snapshot::LoadOptions opt = { snapV2.c_str(), nullptr, false, true };
        Check(Types::IsOk(Snapshot::Load(opt)), "Fresh reload v2 before chained save");
    }
    // Mutate only bank0 page 10; do NOT touch page 2500 or bank1 page 7!
    FillPage(BANK0_BASE + 10 * Types::PAGE_SIZE, 0x77);
    const std::string snapV2Chain = dir + "/fast_v2_chain.dm2q";
    {
        Snapshot::SaveOptions opt = { snapV2Chain.c_str(), nullptr, false, false };
        Check(Types::IsOk(Snapshot::Save(opt)), "Chained Save v2 from file-backed RAM");
    }
    {
        Snapshot::LoadOptions opt = { snapV2Chain.c_str(), nullptr, false, true };
        Check(Types::IsOk(Snapshot::Load(opt)), "Load chained v2 snapshot");
    }
    VerifyPage(BANK0_BASE + 0 * Types::PAGE_SIZE, 0x11, "chained bank0 p0");
    VerifyPage(BANK0_BASE + 10 * Types::PAGE_SIZE, 0x77, "chained bank0 p10 new");
    VerifyPage(BANK0_BASE + 2500 * Types::PAGE_SIZE, 0x44, "chained bank0 p2500 untouched");
    VerifyPage(BANK1_BASE + 7 * Types::PAGE_SIZE, 0x55, "chained bank1 p7 untouched");
    VerifyPage(BANK2_BASE + 0 * Types::PAGE_SIZE, 0x66, "chained bank2 p0 untouched");
    VerifyZeroPage(BANK0_BASE + 500 * Types::PAGE_SIZE, "chained bank0 p500 zero");
    std::printf("PASS test3: Chained v2 save from file-backed RAM preserves untouched pages\n");

    CheckGenerationsStayContiguous(dir, BANK0_BASE);
    Check(Types::IsOk(Snapshot::Load({ snapV2Chain.c_str(), nullptr, false, true })), "Back to the chained snapshot");

    // === TEST 4: Legacy inline LZ4 save/load + offline v1 -> v2 ConvertToExternalRam ===
    Check(Types::IsOk(Snapshot::RegisterModule(Snapshot::Module::Mpss, 1, 8, StoreMpss, LoadMpss)), "Register Mpss");
    Check(Snapshot::ModuleIsLive(Snapshot::Module::Mpss), "registered Mpss is live");

    // Verify old snapshot WITHOUT Mpss still loads cleanly when Mpss IS registered!
    gMpssLoaded = false;
    {
        Snapshot::LoadOptions opt = { snapV2.c_str(), nullptr, false, true };
        Check(Types::IsOk(Snapshot::Load(opt)), "Old snapshot lacking Mpss loads cleanly when Mpss registered");
    }
    Check(!gMpssLoaded, "Mpss load hook not called when absent from snapshot");


    // Save legacy inline LZ4 WITH Mpss registered
    setenv("DM2Q_SNAPSHOT_LEGACY_LZ4", "1", 1);
    gCpuMagic = 0xDEADBEEFCAFE0001ULL;
    gMpssMagic = 0x9988776655443322ULL;
    FillPage(BANK0_BASE + 12 * Types::PAGE_SIZE, 0xAB);
    const std::string snapLegacy = dir + "/legacy_v1.dm2q";
    {
        Snapshot::SaveOptions opt = { snapLegacy.c_str(), nullptr, false, false };
        Check(Types::IsOk(Snapshot::Save(opt)), "Save legacy LZ4 snapshot");
    }
    unsetenv("DM2Q_SNAPSHOT_LEGACY_LZ4");

    Snapshot::Info infoLegacy = {};
    Check(Types::IsOk(Snapshot::Describe(snapLegacy.c_str(), infoLegacy)), "Describe legacy");
    Check((infoLegacy.flags & Snapshot::FLAG_EXTERNAL_RAM) == 0, "legacy does NOT set FLAG_EXTERNAL_RAM");
    Check(access((snapLegacy + ".ram").c_str(), F_OK) != 0, "legacy has no .ram sidecar");

    // Load legacy snapshot (verifies switching file-backed -> anonymous works cleanly)
    gCpuMagic = 0;
    gMpssMagic = 0;
    gMpssLoaded = false;
    {
        Snapshot::LoadOptions opt = { snapLegacy.c_str(), nullptr, false, true };
        Check(Types::IsOk(Snapshot::Load(opt)), "Load legacy LZ4 snapshot");
    }
    int dummyFd = -1;
    Types::U64 dummyOff = 0;
    Check(!Memory::BankBacking(0, dummyFd, dummyOff), "Legacy load resets bank 0 to anonymous");
    Check(gCpuMagic == 0xDEADBEEFCAFE0001ULL, "Legacy Cpu restored");
    Check(gMpssLoaded && gMpssMagic == 0x9988776655443322ULL, "Legacy Mpss restored");
    VerifyPage(BANK0_BASE + 12 * Types::PAGE_SIZE, 0xAB, "legacy bank0 p12");

    // Offline convert legacy -> external RAM (out-of-place)
    const std::string snapConverted = dir + "/converted_v2.dm2q";
    Check(Types::IsOk(Snapshot::ConvertToExternalRam(snapLegacy.c_str(), snapConverted.c_str())), "ConvertToExternalRam out-of-place");
    Snapshot::Info infoConv = {};
    Check(Types::IsOk(Snapshot::Describe(snapConverted.c_str(), infoConv)), "Describe converted");
    Check((infoConv.flags & Snapshot::FLAG_EXTERNAL_RAM) != 0, "converted sets FLAG_EXTERNAL_RAM");
    Check(infoConv.ramPagesStored == infoLegacy.ramPagesStored, "converted page count matches legacy");
    Check(infoConv.fileBytes < infoLegacy.fileBytes, "converted .dm2q is smaller than legacy LZ4");

    gCpuMagic = 0;
    gMpssMagic = 0;
    FillPage(BANK0_BASE + 12 * Types::PAGE_SIZE, 0x01);
    {
        Snapshot::LoadOptions opt = { snapConverted.c_str(), nullptr, false, true };
        Check(Types::IsOk(Snapshot::Load(opt)), "Load converted v2 snapshot");
    }
    Check(gCpuMagic == 0xDEADBEEFCAFE0001ULL, "Converted Cpu preserved verbatim");
    Check(gMpssMagic == 0x9988776655443322ULL, "Converted Mpss preserved verbatim");
    VerifyPage(BANK0_BASE + 0 * Types::PAGE_SIZE, 0x11, "converted bank0 p0");
    VerifyPage(BANK0_BASE + 12 * Types::PAGE_SIZE, 0xAB, "converted bank0 p12");
    VerifyPage(BANK0_BASE + 2500 * Types::PAGE_SIZE, 0x44, "converted bank0 p2500");
    VerifyPage(BANK1_BASE + 7 * Types::PAGE_SIZE, 0x55, "converted bank1 p7");
    VerifyPage(BANK2_BASE + 0 * Types::PAGE_SIZE, 0x66, "converted bank2 p0");
    VerifyZeroPage(BANK0_BASE + 500 * Types::PAGE_SIZE, "converted bank0 p500 zero");

    // In-place conversion (inPath == outPath)
    Check(Types::IsOk(Snapshot::ConvertToExternalRam(snapLegacy.c_str(), snapLegacy.c_str())), "ConvertToExternalRam in-place");
    Snapshot::Info infoInPlace = {};
    Check(Types::IsOk(Snapshot::Describe(snapLegacy.c_str(), infoInPlace)), "Describe in-place converted");
    Check((infoInPlace.flags & Snapshot::FLAG_EXTERNAL_RAM) != 0, "in-place converted sets FLAG_EXTERNAL_RAM");
    Check(access((snapLegacy + ".ram").c_str(), F_OK) == 0, "in-place converted creates .ram");

    // Verify snapshot WITH Mpss loads cleanly even if Mpss is unregistered
    Snapshot::UnregisterModule(Snapshot::Module::Mpss);
    {
        Snapshot::LoadOptions opt = { snapLegacy.c_str(), nullptr, false, true };
        Check(Types::IsOk(Snapshot::Load(opt)), "Snapshot containing Mpss loads cleanly when Mpss unregistered");
    }
    VerifyPage(BANK0_BASE + 12 * Types::PAGE_SIZE, 0xAB, "in-place converted bank0 p12");
    std::printf("PASS test4: legacy LZ4 + ConvertToExternalRam (out-of-place & in-place) + Mpss optionality\n");

    // === TEST 5: The backing disk check survives inode reuse, and still catches a changed disk ===
    unsetenv("DM2Q_SNAPSHOT_LEGACY_LZ4");
    {
        const std::string disk = dir + "/disk.img", snapDisk = dir + "/disk.dm2q";
        const auto writeDisk = [](const std::string& path, char fill)
        {
            const std::vector<char> bytes(1u << 20, fill);
            std::FILE* file = std::fopen(path.c_str(), "wb");
            Check(file && std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size(), "write disk");
            std::fclose(file);
            struct stat info = {};
            Check(stat(path.c_str(), &info) == 0, "stat disk");
            return info.st_ino;
        };
        const auto original = writeDisk(disk, 7);
        Check(Types::IsOk(Snapshot::Save({ snapDisk.c_str(), disk.c_str(), false, false })), "Save bound to a disk");
        const auto loads = [&]() { return Types::IsOk(Snapshot::Load({ snapDisk.c_str(), disk.c_str(), false, false })); };
        Check(loads(), "Load with the same disk");

        bool reused = false;
        for (int attempt = 0; attempt < 20 && !reused; ++attempt)
        {
            unlink(disk.c_str());
            usleep(20000);
            reused = writeDisk(disk, 7) == original;
            Check(loads(), "Load with an identical copy of the disk");
        }
        writeDisk(disk, 8);
        Check(!loads(), "Load with a different disk refused");
        std::printf("PASS test5: disk identity (inode reused: %s)\n", reused ? "yes" : "no");
    }

    unsetenv("DM2Q_SNAPSHOT_LEGACY_LZ4");
    CheckCoreSlots(dir);

    Memory::Shutdown();
    Snapshot::Shutdown();
    std::printf("ALL HOST FAST SNAPSHOT TESTS PASSED!\n");
}
