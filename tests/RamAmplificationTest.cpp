// A guest changes single pages all over its RAM. With pagesOnly, saving that over a clone of the older .ram must write little more than
// those pages, and the result has to hold exactly the guest's RAM. The next save does not build on the pieces of the last one. The only
// ioctl on a file is FICLONE, so that a seccomp policy can be narrow.
#include "SnapshotHarness.hpp"

#include <atomic>
#include <fstream>
#include <iterator>
#include <set>
#ifndef __APPLE__
#include <linux/fs.h>
#include <sys/ioctl.h>
#endif

static std::atomic<Types::U64> gWritten{0};
static std::atomic<Types::U64> gPunches{0};
static std::atomic<bool> gRefusePunch{false};

static ssize_t CountedPwrite(int descriptor, const void* data, size_t length, off_t offset)
{
    const ssize_t done = pwrite(descriptor, data, length, offset);
    if (done > 0) gWritten += static_cast<Types::U64>(done);
    return done;
}

static bool RefusePunch()
{
    ++gPunches;
    errno = EOPNOTSUPP;
    return gRefusePunch;
}

#ifndef __APPLE__
template <typename Argument>
static int CheckedIoctl(int descriptor, unsigned long request, Argument argument)
{
    Check(request == FICLONE, "a snapshot makes no ioctl but FICLONE");
    return ioctl(descriptor, request, argument);
}
#endif

// Snapshot.cpp is compiled into this file, so that its writes, holes and ioctls can be counted.
#define pwrite CountedPwrite
#ifdef __APPLE__
#define fcntl(descriptor, command, ...) ((command) == F_PUNCHHOLE && RefusePunch() ? -1 : fcntl(descriptor, command, ##__VA_ARGS__))
#else
#define fallocate(...) (RefusePunch() ? -1 : fallocate(__VA_ARGS__))
#define ioctl CheckedIoctl
#endif
#include "Snapshot.cpp"
#undef pwrite
#undef fcntl
#undef fallocate
#undef ioctl

using Bytes = std::vector<Types::U8>;

static constexpr Types::U64 BASE = 0x80000000ull;
static constexpr Types::U64 SIZE = 24ull << 20;
static constexpr Types::U64 HOLE = 20ull << 20; // the older snapshot has only zeros from here on

static Bytes ReadFile(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    return Bytes(std::istreambuf_iterator<char>(file), {});
}

struct Guest
{
    Types::U64 unit = static_cast<Types::U64>(sysconf(_SC_PAGESIZE)); // the kernel tracks changes in these
    Types::U8* ram = static_cast<Types::U8*>(Memory::HostPointer(BASE));
    Bytes want;
    std::set<Types::U64> changed; // since the file that the saves clone

    void Fill(Types::U64 index, Types::U8 seed)
    {
        for (Types::U64 at = index * unit; at < (index + 1) * unit; ++at) ram[at] = static_cast<Types::U8>((at * 31 + (at >> 12) + seed) | 1);
        changed.insert(index);
    }
    void Zero(Types::U64 index)
    {
        std::memset(ram + index * unit, 0, unit);
        changed.insert(index);
    }
};

// Saves the guest, compares the file and a restore with its RAM, and returns the bytes written per changed byte.
static double Save(Guest& guest, const std::string& path, const std::string& golden, const Bytes& goldenBytes)
{
    guest.want.assign(guest.ram, guest.ram + SIZE);
    gWritten = 0;
    gPunches = 0;
    Check(Types::IsOk(Snapshot::Save({ path.c_str(), nullptr, false, false, -1, true })), "save the changed guest");
    const double ratio = static_cast<double>(gWritten) / static_cast<double>(guest.changed.size() * guest.unit);

    Check(ReadFile(path + ".ram") == guest.want, "the .ram file is the guest's RAM, byte for byte");
    Check(ReadFile(golden + ".ram") == goldenBytes, "the older .ram is untouched");
    std::memset(guest.ram, 0xEE, SIZE);
    Check(Types::IsOk(Snapshot::Load({ path.c_str(), nullptr, false, true })), "restore the saved guest");
    Check(std::memcmp(guest.ram, guest.want.data(), SIZE) == 0, "the restored RAM is the guest's RAM, byte for byte");
    return ratio;
}

int main()
{
    const std::string dir = TestDirectory(), golden = dir + "/golden.dm2q";
    unsetenv("DM2Q_SNAPSHOT_LEGACY_LZ4");
    Check(Types::IsOk(Memory::Initialise({ BASE, SIZE })), "initialise RAM");
    Check(Types::IsOk(Snapshot::Initialise()), "initialise snapshots");
    Check(Types::IsOk(Snapshot::RegisterModule(Snapshot::Module::Cpu, 1, 8, SaveCpu, LoadCpu)), "register CPU");

    Guest guest;
    const Types::U64 units = SIZE / guest.unit, holeUnit = HOLE / guest.unit;
    for (Types::U64 index = 0; index < holeUnit; ++index) guest.Fill(index, 7);
    Check(Types::IsOk(Snapshot::Save({ golden.c_str(), nullptr, false, false })), "save the older snapshot");
    const Bytes goldenBytes = ReadFile(golden + ".ram");
    const auto restart = [&] {
        Check(Types::IsOk(Snapshot::Load({ golden.c_str(), nullptr, false, true })), "start from the older snapshot");
        Check(std::memcmp(guest.ram, goldenBytes.data(), SIZE) == 0, "the guest starts with the older RAM");
        guest.changed.clear();
    };

    // One page in every four, and in every sixteen: neither a larger block nor filling every gap stays below the limit.
    for (const Types::U64 step : { 4, 16 })
    {
        restart();
        for (Types::U64 index = 0; index < holeUnit; index += step) guest.Fill(index + (index / step * 7) % step, 99);
        const double ratio = Save(guest, dir + "/scattered" + std::to_string(step) + ".dm2q", golden, goldenBytes);
        std::printf("1 page in %llu changed: %.2f bytes written per changed byte\n", static_cast<unsigned long long>(step), ratio);
        Check(ratio >= 1 && ratio < 1.5, "scattered pages are written with little around them");
    }

    // Everything at once. The kinds are next to each other, so that runs mix them.
    for (const bool refuse : { false, true })
    {
        restart();
        guest.Zero(1);
        guest.Fill(2, 50);
        for (Types::U64 index = 8; index + 8 < holeUnit; index += 24)
        {
            guest.Fill(index, 51);
            guest.Zero(index + 1);
            guest.Fill(index + 3, 52); // a one-page gap
            guest.Zero(index + 7);
        }
        const Types::U64 longZero = (8ull << 20) / guest.unit;
        for (Types::U64 index = 0; index < (1ull << 20) / guest.unit; ++index) guest.Zero(longZero + index); // longer than a kept gap
        const Types::U64 firstHoleUnit = holeUnit + 4;
        guest.Zero(firstHoleUnit); // was a hole and stays one
        guest.Fill(firstHoleUnit + 20, 53);
        guest.Fill(units - 1, 54);

        gRefusePunch = refuse;
        const std::string path = dir + (refuse ? "/refused.dm2q" : "/mixed.dm2q");
        const double ratio = Save(guest, path, golden, goldenBytes);
        gRefusePunch = false;
        Check(gPunches > 0, "newly zeroed pages are given back to the file system");
        Check(ratio < 1.5, "a mix of changed and zeroed pages is written with little around it");

        // The next one starts from this result instead of from a file without holes in its data.
        const Bytes parent = ReadFile(path + ".ram");
        for (Types::U64 index = 0; index < units; index += 5) index % 2 ? guest.Zero(index) : guest.Fill(index, 60);
        Check(Save(guest, path + ".next", path, parent) < 1.5, "a save on top of that one");
    }

    // A manager process deletes files that the guest still runs from, and another file may get the name. The pages of all generations count, for more
    // of them than the emulator remembers, and also when the guest did not start from the last one.
    restart();
    Bytes other(SIZE, 0x5A);
    for (int generation = 0; generation < 6; ++generation)
    {
        const std::string path = dir + "/deleted" + std::to_string(generation) + ".dm2q";
        for (Types::U64 index = static_cast<Types::U64>(generation); index < units; index += 32) generation % 3 == 2 ? guest.Zero(index) : guest.Fill(index, static_cast<Types::U8>(70 + generation));
        Check(Save(guest, path, golden, goldenBytes) < 1.5, "a save after the file of the guest was deleted");
        for (int again = 0; again < 4; ++again) // no rewind in between
        {
            guest.Fill(units / 2 + static_cast<Types::U64>(again), static_cast<Types::U8>(80 + generation));
            const Bytes want(guest.ram, guest.ram + SIZE);
            const std::string next = path + std::to_string(again);
            Check(Types::IsOk(Snapshot::Save({ next.c_str(), nullptr, false, false, -1, again != 2 })), "save again without a rewind");
            Check(ReadFile(next + ".ram") == want, "what the guest changed before the rewind is in there too");
        }
        Check(unlink((path + ".ram").c_str()) == 0, "delete the RAM that the guest runs from");
        std::ofstream(path + ".ram", std::ios::binary).write(reinterpret_cast<const char*>(other.data()), static_cast<std::streamsize>(other.size()));
    }

    // With the joined file beside it, a save writes only what changed since the rewind, also after both are deleted.
    restart();
    for (Types::U64 index = 0; index < holeUnit; index += 8) guest.Fill(index, 90);
    const std::string pieces = dir + "/pieces.dm2q";
    Save(guest, pieces, golden, goldenBytes);
    const Bytes whole = ReadFile(pieces + ".ram");
    std::ofstream(pieces + ".ram.joined", std::ios::binary).write(reinterpret_cast<const char*>(whole.data()), static_cast<std::streamsize>(whole.size()));
    for (int again = 0; again < 3; ++again)
    {
        if (again == 0) guest.changed.clear();
        for (Types::U64 index = 3; index < units; index += 64) guest.Fill(index + static_cast<Types::U64>(again), static_cast<Types::U8>(100 + again));
        const Bytes want(guest.ram, guest.ram + SIZE);
        gWritten = 0;
        Check(Types::IsOk(Snapshot::Save({ (pieces + std::to_string(again)).c_str(), nullptr, false, false, -1, true })), "save on the joined file");
        Check(static_cast<double>(gWritten) < 1.5 * static_cast<double>(guest.changed.size() * guest.unit), "only what changed since is written");
        Check(ReadFile(pieces + std::to_string(again) + ".ram") == want, "the joined file and the new pages are the guest's RAM");
        unlink((pieces + ".ram").c_str());
        unlink((pieces + ".ram.joined").c_str());
    }

    Memory::Shutdown();
    Snapshot::Shutdown();
    std::puts("PASS RAM amplification");
}
