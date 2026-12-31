#pragma once

#include "Types.hpp"

#include <functional>
#include <utility>
#include <vector>

namespace Snapshot
{
    static constexpr Types::U64 FILE_MAGIC = 0x50414E5351324D44ULL;
    static constexpr Types::U32 FORMAT_VERSION = 1;
    static constexpr Types::U32 RAM_CHUNK_PAGES = 512;
    static constexpr Types::U64 STREAM_BUFFER_BYTES = 1ULL << 20;
    static constexpr Types::U32 DISK_SAMPLE_COUNT = 128;
    static constexpr Types::U32 VARIABLE_SIZE = 0;

    // Per-core sections store 8 cores, or Types::NUM_CORES on a machine with more. Files from boards with up to 8 cores
    // therefore keep the layout they had when 8 was the limit.
    static constexpr Types::U32 COMPACT_CORE_SLOTS = 8;

    static constexpr Types::U32 FLAG_INCOMPLETE = 1u << 0;
    static constexpr Types::U32 FLAG_DISK_BOUND = 1u << 1;
    static constexpr Types::U32 FLAG_EXTERNAL_RAM = 1u << 2;

    enum class Module : Types::U32
    {
        Memory = 0,
        Cpu,
        Clock,
        SysReg,
        Mmu,
        Exception,
        Interpreter,
        Psci,
        Timer,
        Irq,
        Gic,
        Uart,
        ClockController,
        StubRegions,
        Tlmm,
        Spmi,
        Peripherals,
        Ufs,
        Mdss,
        Smem,
        Glink,
        Spss,
        Scm,
        Video,
        Gpr,
        Smmu,
        I2c,
        AdbPipe,
        KgslSmmu,
        Gpu,
        GeniI2c,
        Touchscreen,
        Pdc,
        Rkp,
        Kdp,
        Hvf,
        Wlan,
        Camera,
        Refgen,
        Xpu,
        Tme,
        Qtimer,
        Shrm,
        Ddrss,
        Bluetooth,
        Usb,
        Mpss,
        Reserved47, // module numbers are part of the file format, so unused ones keep their place
        Reserved48,
        UfsHwkm,
        Reserved50,
        AdbDma,
        Reserved52,
        Reserved53,
        Count
    };

    static constexpr Types::U32 MODULE_COUNT = static_cast<Types::U32>(Module::Count);

    struct Writer;
    struct Reader;

    using SaveFunction = bool (*)(Writer& writer);
    using LoadFunction = bool (*)(Reader& reader);

    struct Writer
    {
        int descriptor;
        Types::U8* buffer;
        Types::U64 used;
        Types::U64 position;
        Types::U64 digest;
        bool failed;

        bool WriteBytes(const void* source, Types::U64 length);
        bool WriteU64(Types::U64 value);
        bool WriteU32(Types::U32 value);
        bool Failed() const;
    };

    struct Reader
    {
        const Types::U8* base;
        Types::U64 position;
        Types::U64 limit;
        bool failed;

        bool ReadBytes(void* destination, Types::U64 length);
        bool ReadU64(Types::U64& value);
        bool ReadU32(Types::U32& value);
        const Types::U8* Take(Types::U64 length);
        Types::U64 Remaining() const;
        bool Failed() const;
    };

    struct SaveOptions
    {
        const char* path;
        const char* diskPath;
        bool allowIncomplete;
        bool bindDisk;
        // Borrowed, exclusive output reservation for asynchronous saves. Unlink cancels the request.
        int reservedFd = -1;
        // Write only the RAM pages that changed, so that the phone stands still for less time. The .ram file is then in very many pieces,
        // so the caller has to join them before it keeps the file. Otherwise whole blocks are written.
        bool pagesOnly = false;
    };

    // Live rewind only. All validation and staging precedes begin(); after it, any failure is terminal.
    struct RewindHooks
    {
        std::function<bool()> begin;
        std::function<bool()> reopenDisk;
        std::function<void(const char*)> failStop;
    };

    struct LoadOptions
    {
        const char* path;
        const char* diskPath;
        bool allowIncomplete;
        bool ignoreDisk;
        const RewindHooks* rewind = nullptr;
    };

    struct Info
    {
        Types::U32 formatVersion;
        Types::U32 flags;
        Types::U64 fileBytes;
        Types::U64 guestNanos;
        Types::U64 instructionsRetired;
        Types::U64 ramPagesStored;
        Types::U32 moduleCount;
        Types::U32 missingCount;
    };

    Types::Status Initialise(Types::U32 coreCount = COMPACT_CORE_SLOTS);
    Types::U32 CoreSlots();
    void Shutdown();
    bool IsInitialised();

    Types::Status RegisterModule(Module module, Types::U32 version, Types::U64 declaredBytes, SaveFunction save, LoadFunction load);
    void UnregisterModule(Module module);
    bool ModuleRegistered(Module module);
    bool ModuleIsLive(Module module);
    const char* ModuleName(Module module);

    Types::U32 MissingModuleCount();
    Module MissingModuleAt(Types::U32 index);

    Types::Status Save(const SaveOptions& options);
    bool ReservationMatches(const char* path, int fd);
    Types::Status Load(const LoadOptions& options);
    Types::Status Describe(const char* path, Info& info);

    // The <snapshot>.ram.ws file: which parts of the .ram file to read first after a restore. Snapshot.cpp describes the format.
    bool IsWorkingSetPath(const char* path);
    bool ReadWorkingSet(const char* path, Types::U64 ramBytes, std::vector<std::pair<Types::U64, Types::U64>>& extents);
    // Writes what this machine has touched, and written, since its restore.
    Types::Status WriteWorkingSet(const char* path);

    Types::Status ConvertToExternalRam(const char* inPath, const char* outPath);

    const Info& LastInfo();
    Types::U64 LastSaveNanos();
    Types::U64 LastLoadNanos();
    Types::U64 LastFileBytes();
    const char* LastError();

    Types::U64 HashBytes(Types::U64 seed, const void* bytes, Types::U64 length);

    // Who may read a clone. The owner can always read and write it.
    enum class CloneFor
    {
        Slot,     // the phone's own working files: the owner only (0600), however readable the snapshot is that they come from
        Snapshot, // part of a saved snapshot: the source's mode, and the group can read it, because a manager process may run as another user
    };
    Types::Status CloneFile(const char* sourcePath, const char* destinationPath, CloneFor use);
}
