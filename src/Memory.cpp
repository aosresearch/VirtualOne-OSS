#include "Memory.hpp"

#include "Log.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <cerrno>
#include <memory>
#include <string>
#ifdef __linux__
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>
#include <sys/uio.h>
#endif
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>

static constexpr Types::U64 DEFAULT_RAM_BASE = 0x80000000ULL;
static constexpr Types::U64 DEFAULT_RAM_SIZE = 8ULL * 1024ULL * 1024ULL * 1024ULL;
static Types::GuestPhys watchAddress = 0;
static constexpr Types::U64 LOAD_CHUNK_SIZE = 8ULL * 1024ULL * 1024ULL;

struct RamBank
{
    Types::U64 base;
    Types::U64 size;
    Types::U8* host;
    int backingFd = -1;
    Types::U64 backingOffset = 0;
    std::string backingPath;
    std::unique_ptr<std::atomic<Types::U64>[]> prefaulted; // one bit per page, only for a bank with a file
};

static Memory::Config activeConfig = {};
static RamBank banks[Memory::MAX_BANKS] = {};
static Types::U32 bankCount = 0;
static Memory::RestoreReport restoreReport = {};
#ifdef __linux__
static constexpr size_t DEFAULT_DROP_PAGES = 8192;
static size_t dropBudget = DEFAULT_DROP_PAGES;
#endif

static bool IsValidAccessSize(Types::AccessSize size)
{
    return size == Types::AccessSize::Byte || size == Types::AccessSize::Half || size == Types::AccessSize::Word
        || size == Types::AccessSize::Doubleword;
}

static Types::U64 primaryBase = 0;
static Types::U64 primarySize = 0;
static RamBank* primaryBank = nullptr;

static RamBank* FindBankBeyondPrimary(Types::GuestPhys address, Types::U64 length)
{
    for (Types::U32 index = 1; index < bankCount; ++index)
    {
        RamBank& bank = banks[index];

        if (!bank.host) continue;

        const Types::U64 offset = address - bank.base;

        if (offset >= bank.size) continue;
        if (length > bank.size - offset) continue;

        return &bank;
    }

    return nullptr;
}

__attribute__((always_inline)) static inline RamBank* FindBank(Types::GuestPhys address, Types::U64 length)
{
    const Types::U64 offset = address - primaryBase;

    if (offset < primarySize && length <= primarySize - offset) return primaryBank;
    if (bankCount < 2) return nullptr;

    return FindBankBeyondPrimary(address, length);
}

static void RefreshPrimaryBank()
{
    if (bankCount == 0 || banks[0].host == nullptr)
    {
        primaryBase = 0;
        primarySize = 0;
        primaryBank = nullptr;
        return;
    }

    primaryBase = banks[0].base;
    primarySize = banks[0].size;
    primaryBank = &banks[0];
}

static bool RangeInRam(Types::GuestPhys address, Types::U64 length)
{
    if (length == 0) return bankCount != 0;

    return FindBank(address, length) != nullptr;
}

static Types::U8* HostFor(Types::GuestPhys address, Types::U64 length)
{
    RamBank* bank = FindBank(address, length);

    if (!bank) return nullptr;

    return bank->host + (address - bank->base);
}

#ifdef __linux__
static constexpr size_t HUGE_PAGE_BYTES = 2u << 20;

// Backs a bank with 2 MB pages where the host allows it. The guest touches nearly all of its RAM, and freeing it 4 KB at a time
// is slow.
static void AdviseHugePages(void* host, size_t size)
{
    (void)madvise(host, size, MADV_HUGEPAGE);
}
#endif

static bool AllocateBank(Types::U64 base, Types::U64 size, RamBank& bank)
{
    bank.base = base;
    bank.size = size;
    bank.host = nullptr;
    bank.backingFd = -1;
    bank.backingOffset = 0;
    bank.backingPath.clear();
    bank.prefaulted.reset();

#ifdef __linux__
    // Older kernels do not align the mapping.
    const size_t room = static_cast<size_t>(size) + HUGE_PAGE_BYTES;
    void* mapped = mmap(nullptr, room, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);

    if (mapped == MAP_FAILED) return false;

    const size_t lead = (static_cast<size_t>(base) - reinterpret_cast<uintptr_t>(mapped)) & (HUGE_PAGE_BYTES - 1);
    Types::U8* const start = static_cast<Types::U8*>(mapped) + lead;

    if (lead != 0) munmap(mapped, lead);
    munmap(start + size, HUGE_PAGE_BYTES - lead);
    mapped = start;
    AdviseHugePages(mapped, static_cast<size_t>(size));
#else
    void* mapped = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);

    if (mapped == MAP_FAILED) return false;
#endif

    bank.host = static_cast<Types::U8*>(mapped);

    return true;
}

static bool BankOverlaps(Types::U64 base, Types::U64 size)
{
    for (Types::U32 index = 0; index < bankCount; ++index)
    {
        const RamBank& bank = banks[index];

        if (base + size <= bank.base) continue;
        if (bank.base + bank.size <= base) continue;

        return true;
    }

    return false;
}

Memory::Config Memory::DefaultConfig()
{
    Memory::Config config = {};

    config.ramBase = DEFAULT_RAM_BASE;
    config.ramSize = DEFAULT_RAM_SIZE;

    return config;
}

Types::Status Memory::Initialise(const Memory::Config& config)
{
    if (config.ramSize == 0) return Types::Status::InvalidArgument;
    if ((config.ramSize & Types::PAGE_MASK) != 0) return Types::Status::InvalidArgument;
    if ((config.ramBase & Types::PAGE_MASK) != 0) return Types::Status::InvalidArgument;
    if (config.ramSize > ~config.ramBase) return Types::Status::InvalidArgument;

    Memory::Shutdown();

    if (!AllocateBank(config.ramBase, config.ramSize, banks[0]))
    {
        banks[0] = {};
        return Types::Status::OutOfMemory;
    }

    bankCount = 1;
    activeConfig = config;

    RefreshPrimaryBank();

    return Types::Status::Ok;
}

void Memory::Shutdown()
{
    for (Types::U32 index = 0; index < bankCount; ++index)
    {
        RamBank& bank = banks[index];

        if (bank.host) munmap(bank.host, bank.size);
        if (bank.backingFd >= 0) close(bank.backingFd);

        bank = {};
        bank.backingFd = -1;
    }

    bankCount = 0;
    activeConfig = {};

    RefreshPrimaryBank();
}

Types::Status Memory::AddBank(Types::U64 base, Types::U64 size)
{
    if (bankCount == 0) return Types::Status::Unsupported;
    if (bankCount >= Memory::MAX_BANKS) return Types::Status::OutOfMemory;
    if (size == 0) return Types::Status::InvalidArgument;
    if ((size & Types::PAGE_MASK) != 0) return Types::Status::InvalidArgument;
    if ((base & Types::PAGE_MASK) != 0) return Types::Status::InvalidArgument;
    if (size > ~base) return Types::Status::InvalidArgument;
    if (BankOverlaps(base, size)) return Types::Status::InvalidArgument;

    if (!AllocateBank(base, size, banks[bankCount]))
    {
        banks[bankCount] = {};
        return Types::Status::OutOfMemory;
    }

    bankCount = bankCount + 1;

    RefreshPrimaryBank();

    return Types::Status::Ok;
}

Types::Status Memory::DiscardBank(Types::U64 base)
{
    for (Types::U32 index = 0; index < bankCount; ++index)
    {
        RamBank& bank = banks[index];
        if (bank.base != base) continue;

        void* mapped = mmap(bank.host, bank.size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED, -1, 0);

        if (mapped != bank.host) return Types::Status::OutOfMemory;

#ifdef __linux__
        AdviseHugePages(mapped, static_cast<size_t>(bank.size));
#endif

        if (bank.backingFd >= 0)
        {
            close(bank.backingFd);
            bank.backingFd = -1;
            bank.backingOffset = 0;
            bank.backingPath.clear();
            bank.prefaulted.reset();
        }

        return Types::Status::Ok;
    }

    return Types::Status::NotFound;
}

#ifdef __linux__
// Calls work(offset, length) for the whole range, from several threads.
template <typename Work> static void ForChunks(size_t size, Work&& work, const size_t chunk = 64ull << 20)
{
    const size_t count = std::clamp<size_t>(std::thread::hardware_concurrency() / 2, 1, 16);
    std::atomic<size_t> next { 0 };
    const auto run = [&]
    {
        for (size_t at = next.fetch_add(chunk); at < size; at = next.fetch_add(chunk)) work(at, std::min(chunk, size - at));
    };
    std::vector<std::thread> threads;
    for (size_t index = 1; index < count; ++index) threads.emplace_back(run);
    run();
    for (std::thread& thread : threads) thread.join();
}

// Frees the pages the guest has written since the bank was mapped, which is most of a rewind. One thread does it much slower.
static void DropPages(Types::U8* host, size_t size)
{
    ForChunks(size, [host](size_t at, size_t length) { (void)madvise(host + at, length, MADV_DONTNEED); });
}

// What a page costs either way, in nanoseconds of a rewind. The guest has to fault a dropped page in again; copying keeps the
// mapping. These are first estimates; later values are measured on this host.
static constexpr double REFAULT_NANOS = 1500;
static constexpr size_t FEWEST_MEASURED = 1024;
static double copyNanosPerPage = 400;
static double dropNanosPerPage = 2500;

static void Learn(double& estimate, Types::U64 nanos, size_t pages)
{
    if (pages < FEWEST_MEASURED) return;
    estimate = (estimate + std::clamp(static_cast<double>(nanos) / static_cast<double>(pages), 50.0, 100000.0)) / 2;
}

static bool CopyIsCheaper()
{
    const char* path = std::getenv("DM2Q_REWIND_PATH");
    if (path != nullptr && std::strcmp(path, "copy") == 0) return true;
    if (path != nullptr && std::strcmp(path, "remap") == 0) return false;
    return copyNanosPerPage <= dropNanosPerPage + REFAULT_NANOS;
}

static Types::U64 Nanos()
{
    return static_cast<Types::U64>(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count());
}

struct Run
{
    size_t offset, length;
};

static constexpr size_t COPY_BYTES = 128u << 10; // also what one POSIX_FADV_WILLNEED surely reads

// Finds the pages of a bank that are no longer the file's, as runs of at most COPY_BYTES. Swapped pages come separately.
static bool FindPrivateRuns(const Types::U8* host, size_t size, std::vector<Run>& runs, std::vector<Run>& swapped)
{
    constexpr Types::U64 PRESENT = 1ull << 63, SWAPPED = 1ull << 62, FROM_FILE = 1ull << 61;
    const size_t page = static_cast<size_t>(getpagesize());
    const int pagemap = open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
    if (pagemap < 0) return false;

    std::atomic<bool> complete { true };
    std::mutex lock;
    ForChunks(size, [&](size_t at, size_t length)
    {
        std::vector<Types::U64> entries(length / page);
        const size_t bytes = entries.size() * sizeof(Types::U64);
        const off_t offset = static_cast<off_t>((reinterpret_cast<uintptr_t>(host) + at) / page * sizeof(Types::U64));
        if (pread(pagemap, entries.data(), bytes, offset) != static_cast<ssize_t>(bytes))
        {
            complete = false;
            return;
        }
        std::vector<Run> found, away;
        for (size_t index = 0; index < entries.size(); ++index)
        {
            const bool isSwapped = (entries[index] & SWAPPED) != 0;
            if (!isSwapped && ((entries[index] & PRESENT) == 0 || (entries[index] & FROM_FILE) != 0)) continue;
            std::vector<Run>& list = isSwapped ? away : found;
            const size_t start = at + index * page;
            if (!list.empty() && list.back().offset + list.back().length == start && list.back().length < COPY_BYTES) list.back().length += page;
            else list.push_back({ start, page });
        }
        std::lock_guard<std::mutex> guard(lock);
        runs.insert(runs.end(), found.begin(), found.end());
        swapped.insert(swapped.end(), away.begin(), away.end());
    });
    close(pagemap);
    return complete;
}

// Gives the pages of these runs back to the file. Returns how many. Only while nothing can write to them.
static size_t DropRuns(Types::U8* host, const std::vector<Run>& runs, size_t budget)
{
    const size_t page = static_cast<size_t>(getpagesize());
    size_t dropped = 0;
    for (const Run& run : runs)
    {
        const size_t pages = std::min(run.length / page, budget - dropped);
        if (pages == 0) break;
        if (madvise(host + run.offset, pages * page, MADV_DONTNEED) == 0) dropped += pages;
    }
    return dropped;
}

// In a private mapping of the snapshot, a page that nobody wrote still is the file's. Only the written ones get the file's contents
// back, in place: a dropped page would have to be faulted in again. A page that
// has not changed since the last rewind is given back after all, a few thousand each time, so that the phone's memory shrinks.
// Returns false when that is not possible, or when mapping the file again is cheaper.
static bool RefreshCopies(Types::U8* host, size_t size, int file, Types::U64 fileOffset)
{
    if (!CopyIsCheaper()) return false;
    const size_t page = static_cast<size_t>(getpagesize());
    const Types::U64 started = Nanos();
    std::vector<Run> runs, swapped;
    if (!FindPrivateRuns(host, size, runs, swapped)) return false;
    const Types::U64 scanned = Nanos();

    std::atomic<bool> complete { true };
    std::atomic<size_t> changedPages { 0 }, bytesRead { 0 };
    std::mutex lock;
    std::vector<Run> missing, unchanged;

    // Compares a piece with its original, and copies the pages that differ.
    const auto refresh = [&](const Run& run, const Types::U8* original, std::vector<Run>& same)
    {
        size_t changed = 0;
        for (size_t at = 0; at < run.length;)
        {
            const bool equal = std::memcmp(host + run.offset + at, original + at, page) == 0;
            size_t end = at + page;
            while (end < run.length && (std::memcmp(host + run.offset + end, original + end, page) == 0) == equal) end += page;
            if (equal)
            {
                if (!same.empty() && same.back().offset + same.back().length == run.offset + at) same.back().length += end - at;
                else same.push_back({ run.offset + at, end - at });
            }
            else
            {
                std::memcpy(host + run.offset + at, original + at, end - at);
                // The page may hold code that the guest has mapped as executable, and the caches are only cleaned when a page is mapped.
                char* const start = reinterpret_cast<char*>(host + run.offset + at);
                __builtin___clear_cache(start, start + (end - at));
                changed += (end - at) / page;
            }
            at = end;
        }
        changedPages += changed;
    };

    constexpr size_t BATCH = 64;
    // First what the page cache still has. The disk starts on all the rest meanwhile, instead of one page after the other.
    ForChunks(runs.size(), [&](size_t first, size_t count)
    {
        const std::unique_ptr<Types::U8[]> original(new Types::U8[COPY_BYTES]);
        std::vector<Run> same, absent;
        for (size_t index = first; index < first + count; ++index)
        {
            const Run run = runs[index];
            struct iovec into = { original.get(), run.length };
            const off_t from = static_cast<off_t>(fileOffset + run.offset);
            const ssize_t got = preadv2(file, &into, 1, from, RWF_NOWAIT);
            const size_t cached = got > 0 ? static_cast<size_t>(got) / page * page : 0;
            if (cached != 0) refresh({ run.offset, cached }, original.get(), same);
            if (cached == run.length) continue;
            absent.push_back({ run.offset + cached, run.length - cached });
            (void)posix_fadvise(file, from + static_cast<off_t>(cached), static_cast<off_t>(run.length - cached), POSIX_FADV_WILLNEED);
        }
        std::lock_guard<std::mutex> guard(lock);
        unchanged.insert(unchanged.end(), same.begin(), same.end());
        missing.insert(missing.end(), absent.begin(), absent.end());
    }, BATCH);
    const Types::U64 copied = Nanos();

    ForChunks(missing.size(), [&](size_t first, size_t count)
    {
        const std::unique_ptr<Types::U8[]> original(new Types::U8[COPY_BYTES]);
        std::vector<Run> same;
        for (size_t index = first; index < first + count && complete; ++index)
        {
            const Run run = missing[index];
            for (size_t done = 0; done < run.length;)
            {
                const ssize_t got = pread(file, original.get() + done, run.length - done, static_cast<off_t>(fileOffset + run.offset + done));
                if (got < 0 && errno == EINTR) continue;
                if (got <= 0)
                {
                    complete = false;
                    return;
                }
                done += static_cast<size_t>(got);
            }
            bytesRead += run.length;
            refresh(run, original.get(), same);
        }
        std::lock_guard<std::mutex> guard(lock);
        unchanged.insert(unchanged.end(), same.begin(), same.end());
    }, BATCH);
    if (!complete) return false;
    const Types::U64 finished = Nanos();

    size_t privatePages = 0, missingPages = 0, unchangedPages = 0, swappedPages = 0;
    for (const Run& run : runs) privatePages += run.length / page;
    for (const Run& run : missing) missingPages += run.length / page;
    for (const Run& run : unchanged) unchangedPages += run.length / page;
    for (const Run& run : swapped) swappedPages += run.length / page;

    // Long runs first: they cost the fewest calls.
    std::sort(unchanged.begin(), unchanged.end(), [](const Run& left, const Run& right) { return left.length > right.length; });
    const size_t dropped = DropRuns(host, unchanged, dropBudget);
    dropBudget -= dropped;
    const Types::U64 trimmed = Nanos();
    // Reading a swapped page it back only to overwrite it would be a waste.
    const size_t released = DropRuns(host, swapped, swappedPages);
    if (released != swappedPages) return false;

    Learn(copyNanosPerPage, copied - scanned, privatePages - missingPages);
    Learn(dropNanosPerPage, trimmed - finished, dropped);
    restoreReport.pagesPrivate += privatePages + swappedPages;
    restoreReport.pagesCopied += changedPages;
    restoreReport.pagesUnchanged += unchangedPages;
    restoreReport.pagesDropped += dropped + released;
    restoreReport.bytesRead += bytesRead;
    restoreReport.scanNanos += scanned - started;
    restoreReport.copyNanos += copied - scanned;
    restoreReport.readNanos += finished - copied;
    restoreReport.dropNanos += Nanos() - finished;
    return true;
}

static bool SameFile(int one, int other)
{
    struct stat first = {}, second = {};
    return fstat(one, &first) == 0 && fstat(other, &second) == 0 && first.st_dev == second.st_dev && first.st_ino == second.st_ino;
}

// Moves the pages of a bank away, so that a rewind need not wait until several gigabytes are freed. The range itself stays reserved.
static bool DropPagesLater(Types::U8* host, size_t size)
{
#ifdef MREMAP_DONTUNMAP
    void* old = mremap(host, size, size, MREMAP_MAYMOVE | MREMAP_DONTUNMAP, nullptr);
    if (old == MAP_FAILED) return false;
    std::thread([old, size]
    {
        DropPages(static_cast<Types::U8*>(old), size); // in steps: one large munmap would hold up the page faults of the vCPUs
        munmap(old, size);
    }).detach();
    return true;
#else
    (void)host;
    (void)size;
    return false;
#endif
}
#endif

static constexpr Types::U64 PAGES_PER_WORD = 64;
static constexpr Types::U64 BULK_BYTES = 64ull << 10; // from here on one request to the disk beats a fault per page

static void ForgetPrefaultedPages(RamBank& bank)
{
    const Types::U64 words = (bank.size / Types::PAGE_SIZE + PAGES_PER_WORD - 1) / PAGES_PER_WORD;
    // Never replaced while the bank lives, because other threads may be reading it.
    if (!bank.prefaulted) bank.prefaulted.reset(new std::atomic<Types::U64>[words]());
    for (Types::U64 word = 0; word < words; ++word) bank.prefaulted[word].store(0, std::memory_order_relaxed);
}

static void FaultIn(const Types::U8* host, Types::U64 bytes)
{
#ifdef MADV_POPULATE_READ
    // One large read instead of one per page. Kernels before 5.14 refuse it.
    if (bytes > Types::PAGE_SIZE && madvise(const_cast<Types::U8*>(host), static_cast<size_t>(bytes), MADV_POPULATE_READ) == 0) return;
#endif
    for (Types::U64 at = 0; at < bytes; at += Types::PAGE_SIZE) (void)__atomic_load_n(host + at, __ATOMIC_RELAXED);
}

bool Memory::NeedsPrefault()
{
    for (Types::U32 index = 0; index < bankCount; ++index)
        if (banks[index].prefaulted) return true;
    return false;
}

void Memory::Prefault(Types::GuestPhys address, Types::U64 length)
{
    const RamBank* bank = length != 0 ? FindBank(address, 1) : nullptr;
    if (bank == nullptr || !bank->prefaulted) return;

    const Types::U64 offset = address - bank->base;
    const Types::U64 last = (offset + std::min(length, bank->size - offset) - 1) / Types::PAGE_SIZE;
    const auto seen = [bank](Types::U64 page)
    {
        return (bank->prefaulted[page / PAGES_PER_WORD].load(std::memory_order_relaxed) >> (page % PAGES_PER_WORD) & 1) != 0;
    };
    for (Types::U64 page = offset / Types::PAGE_SIZE; page <= last;)
    {
        if (seen(page))
        {
            ++page;
            continue;
        }
        Types::U64 end = page + 1;
        while (end <= last && !seen(end)) ++end;
        FaultIn(bank->host + page * Types::PAGE_SIZE, (end - page) * Types::PAGE_SIZE);
        for (; page < end; ++page)
            bank->prefaulted[page / PAGES_PER_WORD].fetch_or(1ull << (page % PAGES_PER_WORD), std::memory_order_relaxed);
    }
}

void Memory::ForgetPrefaulted()
{
    for (Types::U32 index = 0; index < bankCount; ++index)
        if (banks[index].prefaulted) ForgetPrefaultedPages(banks[index]);
}

void Memory::BeginRestore()
{
    restoreReport = {};
#ifdef __linux__
    const char* pages = std::getenv("DM2Q_REWIND_DROP_PAGES");
    dropBudget = pages != nullptr && pages[0] != 0 ? static_cast<size_t>(std::strtoull(pages, nullptr, 10)) : DEFAULT_DROP_PAGES;
#endif
}

const Memory::RestoreReport& Memory::LastRestore()
{
    return restoreReport;
}

const char* Memory::RestoreReport::Path() const
{
    if (banksRemapped != 0) return banksCopied != 0 ? "copy+remap" : "remap";
    return banksCopied != 0 ? "copy" : "map";
}

Types::Status Memory::MapBankFromFile(Types::U32 index, int fd, Types::U64 fileOffset, Types::U64 size, const char* backingPath)
{
    if (index >= bankCount || fd < 0) return Types::Status::InvalidArgument;

    RamBank& bank = banks[index];

    if (!bank.host || bank.size != size) return Types::Status::InvalidArgument;

    const Types::U64 hostPage = static_cast<Types::U64>(getpagesize());
    if (hostPage == 0 || (fileOffset % hostPage) != 0) return Types::Status::InvalidArgument;

#ifdef __linux__
    const bool rewind = bank.backingFd >= 0 && bank.backingOffset == fileOffset && SameFile(bank.backingFd, fd);
    if (rewind && RefreshCopies(static_cast<Types::U8*>(bank.host), static_cast<size_t>(size), fd, fileOffset))
    {
        ++restoreReport.banksCopied;
        ForgetPrefaultedPages(bank);
        return Types::Status::Ok;
    }
#else
    const bool rewind = false;
#endif

    const int ownedFd = fcntl(fd, F_DUPFD_CLOEXEC, 0);
    if (ownedFd < 0) return Types::Status::Fault;

#ifdef __linux__
    if (!DropPagesLater(static_cast<Types::U8*>(bank.host), static_cast<size_t>(size)))
        DropPages(static_cast<Types::U8*>(bank.host), static_cast<size_t>(size));
#endif

    void* mapped = mmap(bank.host, static_cast<size_t>(size), PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_FIXED, ownedFd, static_cast<off_t>(fileOffset));

    if (mapped != bank.host)
    {
        close(ownedFd);
        return Types::Status::Fault;
    }

    if (bank.backingFd >= 0) close(bank.backingFd);

    ++(rewind ? restoreReport.banksRemapped : restoreReport.banksMapped);
    bank.backingFd = ownedFd;
    bank.backingOffset = fileOffset;
    bank.backingPath = backingPath ? std::string(backingPath) : std::string();
    ForgetPrefaultedPages(bank);

    return Types::Status::Ok;
}

bool Memory::BankBacking(Types::U32 index, int& fd, Types::U64& fileOffset)
{
    if (index >= bankCount || banks[index].backingFd < 0) return false;

    fd = banks[index].backingFd;
    fileOffset = banks[index].backingOffset;

    return true;
}

const char* Memory::BankBackingPath(Types::U32 index)
{
    if (index >= bankCount || banks[index].backingFd < 0 || banks[index].backingPath.empty()) return nullptr;

    return banks[index].backingPath.c_str();
}

Types::U32 Memory::BankCount()
{
    return bankCount;
}

bool Memory::BankAt(Types::U32 index, Types::U64& base, Types::U64& size)
{
    if (index >= bankCount) return false;

    base = banks[index].base;
    size = banks[index].size;

    return true;
}

bool Memory::IsRam(Types::GuestPhys address)
{
    return RangeInRam(address, 1);
}

Types::HostPtr Memory::HostPointer(Types::GuestPhys address)
{
    return HostFor(address, 1);
}

Types::HostPtr Memory::ResolveHost(Types::GuestPhys address, Types::U64 length)
{
    return HostFor(address, length);
}

Types::U64 Memory::ReadPhys(Types::GuestPhys address, Types::AccessSize size, Types::Status& status)
{
    if (!IsValidAccessSize(size))
    {
        status = Types::Status::Unsupported;
        return 0;
    }

    const Types::U64 length = static_cast<Types::U64>(size);
    const Types::U8* host = HostFor(address, length);

    if (!host)
    {
        status = Types::Status::Unmapped;
        return 0;
    }

    status = Types::Status::Ok;

    if (length == 8)
    {
        Types::U64 value = 0;
        std::memcpy(&value, host, 8);
        return value;
    }

    if (length == 4)
    {
        Types::U32 value = 0;
        std::memcpy(&value, host, 4);
        return value;
    }

    if (length == 2)
    {
        Types::U16 value = 0;
        std::memcpy(&value, host, 2);
        return value;
    }

    return *host;
}

void Memory::WritePhys(Types::GuestPhys address, Types::U64 value, Types::AccessSize size, Types::Status& status)
{
    if (!IsValidAccessSize(size))
    {
        status = Types::Status::Unsupported;
        return;
    }

    const Types::U64 length = static_cast<Types::U64>(size);
    Types::U8* host = HostFor(address, length);

    if (!host)
    {
        status = Types::Status::Unmapped;
        return;
    }

    status = Types::Status::Ok;

    if (length == 8)
    {
        std::memcpy(host, &value, 8);
        return;
    }

    if (length == 4)
    {
        const Types::U32 narrow = static_cast<Types::U32>(value);
        std::memcpy(host, &narrow, 4);
        return;
    }

    if (length == 2)
    {
        const Types::U16 narrow = static_cast<Types::U16>(value);
        std::memcpy(host, &narrow, 2);
        return;
    }

    *host = static_cast<Types::U8>(value);
}

Types::Status Memory::ReadBlock(Types::GuestPhys address, void* destination, Types::U64 length)
{
    if (length == 0) return Types::Status::Ok;
    if (!destination) return Types::Status::InvalidArgument;
    if (!RangeInRam(address, length)) return Types::Status::Unmapped;

    // Devices call this with their lock held, where the read cannot move out, but it can be short.
    if (length >= BULK_BYTES) Prefault(address, length);
    std::memcpy(destination, HostFor(address, length), length);

    return Types::Status::Ok;
}

Types::Status Memory::WriteBlock(Types::GuestPhys address, const void* source, Types::U64 length)
{
    if (length == 0) return Types::Status::Ok;
    if (!source) return Types::Status::InvalidArgument;
    if (!RangeInRam(address, length)) return Types::Status::Unmapped;

    if (watchAddress != 0 && address < watchAddress + 4 && address + length > watchAddress)
    {
        LOG_INFO(Log::Category::General, "watch: block write of 0x%llx bytes at 0x%llx covers 0x%llx",
                 static_cast<unsigned long long>(length), static_cast<unsigned long long>(address),
                 static_cast<unsigned long long>(watchAddress));
    }

    if (length >= BULK_BYTES) Prefault(address, length);
    std::memcpy(HostFor(address, length), source, length);

    return Types::Status::Ok;
}

void Memory::SetWriteWatch(Types::GuestPhys address)
{
    watchAddress = address;
}

Types::Status Memory::LoadImage(const char* path, Types::GuestPhys address)
{
    if (!path) return Types::Status::InvalidArgument;
    if (bankCount == 0) return Types::Status::Unmapped;

    const int fileDescriptor = open(path, O_RDONLY | O_CLOEXEC);

    if (fileDescriptor < 0) return Types::Status::NotFound;

    struct stat information = {};

    if (fstat(fileDescriptor, &information) != 0)
    {
        close(fileDescriptor);
        return Types::Status::NotFound;
    }

    if (!S_ISREG(information.st_mode))
    {
        close(fileDescriptor);
        return Types::Status::InvalidArgument;
    }

    const Types::U64 length = static_cast<Types::U64>(information.st_size);

    if (length == 0)
    {
        close(fileDescriptor);
        return Types::Status::InvalidArgument;
    }

    Types::U8* cursor = HostFor(address, length);

    if (!cursor)
    {
        close(fileDescriptor);
        return Types::Status::Unmapped;
    }

    Types::U64 remaining = length;

    while (remaining > 0)
    {
        const Types::U64 request = remaining < LOAD_CHUNK_SIZE ? remaining : LOAD_CHUNK_SIZE;
        const ssize_t received = read(fileDescriptor, cursor, static_cast<size_t>(request));

        if (received < 0)
        {
            if (errno == EINTR) continue;

            close(fileDescriptor);
            return Types::Status::Fault;
        }

        if (received == 0) break;

        cursor += received;
        remaining -= static_cast<Types::U64>(received);
    }

    close(fileDescriptor);

    if (remaining != 0) return Types::Status::Fault;

    return Types::Status::Ok;
}
