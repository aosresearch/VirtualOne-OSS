// A rewind of guest RAM: which pages it copies, drops or leaves, and the list of the working set. Linux only: elsewhere RAM is mapped again.
#include "SnapshotHarness.hpp"

#include <cstdint>
#include <fstream>

#include <cstdio>
#include <cstdlib>
#define CHECK(condition) do { if (!(condition)) { std::printf("FAILED line %d: %s\n", __LINE__, #condition); std::exit(1); } } while (0)

static constexpr Types::U64 BASE = 0x80000000ull, PAGE = 4096, PAGES = 16384;
static Types::U8* Ram() { return static_cast<Types::U8*>(Memory::HostPointer(BASE)); }
static Types::U64 PrivatePages()
{
    std::vector<Types::U64> entries(PAGES);
    const int file = open("/proc/self/pagemap", O_RDONLY);
    CHECK(pread(file, entries.data(), PAGES * 8, static_cast<off_t>(reinterpret_cast<uintptr_t>(Ram()) / PAGE * 8)) == static_cast<ssize_t>(PAGES * 8));
    close(file);
    Types::U64 count = 0;
    for (const Types::U64 entry : entries) count += (entry >> 63 & 1) != 0 && (entry >> 61 & 1) == 0;
    return count;
}
static void Write(Types::U64 first, Types::U64 count, int value)
{
    for (Types::U64 page = first; page < first + count; ++page) std::memset(Ram() + page * PAGE, value, 64);
}
// Page n holds n + 1, except the last quarter, which is a hole in the file.
static void CheckOriginal()
{
    for (Types::U64 page = 0; page < PAGES; ++page)
    {
        Types::U64 words[PAGE / 8];
        std::memcpy(words, Ram() + page * PAGE, PAGE);
        for (const Types::U64 word : words) CHECK(word == (page < PAGES * 3 / 4 ? page + 1 : 0));
    }
}
static const Memory::RestoreReport& Load(const std::string& path)
{
    CHECK(Types::IsOk(Snapshot::Load({ path.c_str(), nullptr, true, true })));
    return Memory::LastRestore();
}

int main()
{
    const std::string path = TestDirectory() + "/rewind.dm2q";
    CHECK(Types::IsOk(Memory::Initialise({ BASE, PAGES * PAGE })) && Types::IsOk(Snapshot::Initialise()));
    CHECK(Types::IsOk(Snapshot::RegisterModule(Snapshot::Module::Cpu, 1, 8, SaveCpu, LoadCpu)));
    for (Types::U64 page = 0; page < PAGES * 3 / 4; ++page)
        for (Types::U64 word = 0; word < PAGE / 8; ++word) reinterpret_cast<Types::U64*>(Ram() + page * PAGE)[word] = page + 1;
    CHECK(Types::IsOk(Snapshot::Save({ path.c_str(), nullptr, true, false })));

    setenv("DM2Q_REWIND_PATH", "copy", 1);
    setenv("DM2Q_REWIND_DROP_PAGES", "1000", 1);
    CHECK(std::strcmp(Load(path).Path(), "map") == 0);
    CheckOriginal();
    CHECK(PrivatePages() == 0);

    // 2500 pages change in the data and 500 in the hole.
    Write(10, 2500, 0xEE);
    Write(PAGES - 600, 500, 0xEE);
    auto report = Load(path);
    CHECK(std::strcmp(report.Path(), "copy") == 0 && report.pagesPrivate == 3000 && report.pagesCopied == 3000 && report.pagesDropped == 0);
    CheckOriginal();
    CHECK(PrivatePages() == 3000);

    // Of those, 100 change again. A thousand of the others go back to the file each time.
    Write(200, 100, 0xDD);
    report = Load(path);
    CHECK(report.pagesPrivate == 3000 && report.pagesCopied == 100 && report.pagesUnchanged == 2900 && report.pagesDropped == 1000);
    CheckOriginal();
    CHECK(PrivatePages() == 2000);
    for (int round = 0; round < 3; ++round) Load(path);
    CHECK(PrivatePages() == 0);
    CheckOriginal();

    // Originals that are no longer in the page cache.
    const std::string ram = path + ".ram";
    Write(0, 4000, 0xAA);
    const int file = open(ram.c_str(), O_RDONLY);
    CHECK(fsync(file) == 0 && posix_fadvise(file, 0, 0, POSIX_FADV_DONTNEED) == 0);
    close(file);
    report = Load(path);
    CHECK(report.pagesCopied == 4000);
    std::printf("uncached: %llu bytes read\n", static_cast<unsigned long long>(report.bytesRead));
    CheckOriginal();

    setenv("DM2Q_REWIND_PATH", "remap", 1);
    Write(0, 300, 0xBB);
    report = Load(path);
    CHECK(std::strcmp(report.Path(), "remap") == 0);
    CheckOriginal();
    unsetenv("DM2Q_REWIND_PATH");

    // The working set.
    Load(path);
    Write(3, 5, 0xCC);
    const std::string list = ram + ".ws";
    CHECK(Snapshot::IsWorkingSetPath(list.c_str()) && !Snapshot::IsWorkingSetPath(path.c_str()) && !Snapshot::IsWorkingSetPath(".ram.ws"));
    CHECK(Types::IsOk(Snapshot::WriteWorkingSet(list.c_str())));
    struct stat info = {};
    CHECK(stat(ram.c_str(), &info) == 0);
    std::vector<std::pair<Types::U64, Types::U64>> extents;
    CHECK(Snapshot::ReadWorkingSet(list.c_str(), info.st_size, extents) && !extents.empty());
    int backing = -1;
    Types::U64 offset = 0;
    CHECK(Memory::BankBacking(0, backing, offset));
    CHECK(extents.back().first == offset + 3 * PAGE && extents.back().second == 5 * PAGE);
    CHECK(!Snapshot::ReadWorkingSet(list.c_str(), info.st_size + 1, extents) && extents.empty()); // another image
    std::ifstream input(list, std::ios::binary);
    const std::string good((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    const auto store = [&](const std::string& bytes) { std::ofstream(list, std::ios::binary).write(bytes.data(), bytes.size()); };
    store(good.substr(0, good.size() - 8));
    CHECK(!Snapshot::ReadWorkingSet(list.c_str(), info.st_size, extents));
    std::string bad = good;
    bad.replace(128 + 8, 8, 8, '\xff'); // a length past the end
    store(bad);
    CHECK(!Snapshot::ReadWorkingSet(list.c_str(), info.st_size, extents));
    Load(path); // a bad list does not stop a restore
    store(good);
    Memory::Shutdown();
    CHECK(Types::IsOk(Memory::Initialise({ BASE, PAGES * PAGE })));
    CHECK(std::strcmp(Load(path).Path(), "map") == 0);
    CheckOriginal();
    usleep(200000); // the readers of the working set
    std::puts("PASS rewind");
}
