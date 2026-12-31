// The GPU must not write to a page that the guest has unmapped, nor for work that a GPU reset cancelled. A guest driver in miniature sends
// one submission over the GMU's queues, and an observer holds it in the middle, the way a slow pipeline build does.
#include "Clock.hpp"
#include "Gpu.hpp"
#include "GpuExec.hpp"
#include "GpuMemory.hpp"
#include "GpuWriteGate.hpp"
#include "Irq.hpp"
#include "KgslSmmu.hpp"
#include "Memory.hpp"
#include "Mmio.hpp"
#include "Pm4.hpp"
#include "SocMap.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

using Types::U32;
using Types::U64;
using Types::U8;

static constexpr U64 RAM = 0x80000000ull;
static constexpr U64 PAGE = 4096ull;
static constexpr U64 GMU_TABLES = RAM + 0x10000ull;
static constexpr U64 PROCESS_TABLES = RAM + 0x20000ull;
static constexpr U64 QUEUES = RAM + 0x30000ull;
static constexpr U64 COMMANDS = RAM + 0x40000ull;
static constexpr U64 MEMSTORE = RAM + 0x41000ull;
static constexpr U64 TARGET = RAM + 0x50000ull;

static constexpr U64 QUEUES_IOVA = 0x10000000ull;
static constexpr U64 COMMANDS_IOVA = 0x20000000ull;
static constexpr U64 MEMSTORE_IOVA = 0x20001000ull;
static constexpr U64 TARGET_IOVA = 0x20002000ull;

static constexpr U32 QUEUE_DWORDS = 1024u;
static constexpr U32 CONTEXT = 5u;
static constexpr U32 PIXEL = 0xFF486290u;
static constexpr U8 REUSED = 0x5A;
static constexpr U32 RACES = 500u;

static int failures;

static void Check(bool ok, const char* what)
{
    std::printf("%s: %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++failures;
}

static void Require(bool ok, const char* what)
{
    if (ok) return;

    std::printf("FAIL: setup: %s\n", what);
    std::fflush(stdout);
    std::_Exit(2); // the worker may still be held
}

static U32* Words(U64 physical)
{
    return static_cast<U32*>(Memory::ResolveHost(physical, 4u));
}

static U64& Descriptor(U64 table, U64 index)
{
    return reinterpret_cast<U64*>(Memory::ResolveHost(table, PAGE))[index];
}

// Three levels, the 39 bit layout kgsl uses. All of a test's addresses share the tables of the first one.
static U64& Leaf(U64 tables, U64 iova)
{
    Descriptor(tables, iova >> 30) = (tables + PAGE) | 3u;
    Descriptor(tables + PAGE, (iova >> 21) & 511u) = (tables + 2u * PAGE) | 3u;

    return Descriptor(tables + 2u * PAGE, (iova >> 12) & 511u);
}

static void Map(U64 tables, U64 iova, U64 physical)
{
    Leaf(tables, iova) = physical | 3u;
}

static std::mutex device;

static void WriteRegister(U64 address, U32 value)
{
    Types::Status status = Types::Status::Ok;

    Mmio::Write(address, value, Types::AccessSize::Word, status);
    Require(Types::IsOk(status), "register write");
}

static void WriteBank(U32 bank, U64 offset, U32 value)
{
    WriteRegister(SocMap::KGSL_SMMU_BASE + (KgslSmmu::CONTEXT_BANK_PAGE + bank) * PAGE + offset, value);
}

// What io-pgtable and arm-smmu do: clear the entry, invalidate, wait for the sync. The kernel may use the page for anything afterwards.
static void UnmapTarget()
{
    std::lock_guard<std::mutex> lock(device);

    Leaf(PROCESS_TABLES, TARGET_IOVA) = 0u;
    WriteBank(0u, 0x610u, 0u); // TLBIASID
    WriteBank(0u, Smmu::CB_TLBSYNC, 0u);
    std::memset(Memory::ResolveHost(TARGET, PAGE), REUSED, PAGE);
}

static bool TargetUntouched()
{
    const U8* bytes = static_cast<const U8*>(Memory::ResolveHost(TARGET, PAGE));

    return std::all_of(bytes, bytes + PAGE, [](U8 value) { return value == REUSED; });
}

static U32* QueueHeader(U32 queue)
{
    return Words(QUEUES) + Gpu::QUEUE_TABLE_HEADER_DWORDS + queue * Gpu::QUEUE_HEADER_DWORDS;
}

static U32 QueueOffset(U32 queue)
{
    return static_cast<U32>(PAGE) * (1u + (queue == Gpu::DISPATCH_QUEUE_BASE ? 2u : queue));
}

static void StartGmu()
{
    std::lock_guard<std::mutex> lock(device);

    std::memset(Words(QUEUES), 0, PAGE);

    for (U32 queue : { Gpu::QUEUE_COMMAND, Gpu::QUEUE_MESSAGE, Gpu::DISPATCH_QUEUE_BASE })
    {
        QueueHeader(queue)[Gpu::QHDR_STATUS] = 1u;
        QueueHeader(queue)[Gpu::QHDR_START_ADDR] = static_cast<U32>(QUEUES_IOVA) + QueueOffset(queue);
        QueueHeader(queue)[Gpu::QHDR_QUEUE_SIZE] = QUEUE_DWORDS;
    }

    WriteRegister(SocMap::GMU_BASE + (Gpu::GMU_HFI_QTBL_ADDR - Gpu::GMU_REGMAP_BASE_DWORD) * 4u, static_cast<U32>(QUEUES_IOVA));
}

static void Send(U32 queue, U32 identifier, std::vector<U32> words)
{
    std::lock_guard<std::mutex> lock(device);
    U32* header = QueueHeader(queue);
    U32 cursor = header[Gpu::QHDR_WRITE_INDEX];

    words.insert(words.begin(), 0u);
    words[0] = identifier | (static_cast<U32>(words.size()) << 8);
    words.resize((words.size() + 3u) & ~static_cast<std::size_t>(3u));

    for (U32 word : words)
    {
        Words(QUEUES + QueueOffset(queue))[cursor] = word;
        cursor = (cursor + 1u) % QUEUE_DWORDS;
    }

    header[Gpu::QHDR_WRITE_INDEX] = cursor;

    const U32 bell = queue == Gpu::QUEUE_COMMAND ? Gpu::HOST2GMU_RING_HFI : 1u << Gpu::DISPATCH_IRQ_BASE;

    WriteRegister(SocMap::GMU_BASE + (Gpu::HOST2GMU_INTR_SET - Gpu::GMU_REGMAP_BASE_DWORD) * 4u, bell);
}

// The messages the GMU has sent since the queues were set up, as identifiers. An acknowledgement carries that of its request.
static std::vector<U32> Messages()
{
    std::lock_guard<std::mutex> lock(device);
    std::vector<U32> found;

    Gpu::ServiceCompletions();

    for (U32 cursor = 0; cursor < QueueHeader(Gpu::QUEUE_MESSAGE)[Gpu::QHDR_WRITE_INDEX];)
    {
        const U32 header = Words(QUEUES + QueueOffset(Gpu::QUEUE_MESSAGE))[cursor];

        found.push_back(header & 0xFFu);
        cursor += (((header >> 8) & 0xFFu) + 3u) & ~3u;
    }

    return found;
}

static bool Received(U32 identifier)
{
    const std::vector<U32> messages = Messages();

    return std::find(messages.begin(), messages.end(), identifier) != messages.end();
}

static bool WaitUntilReceived(U32 identifier)
{
    for (U32 attempt = 0; attempt < 2000u; ++attempt)
    {
        if (Received(identifier)) return true;

        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    return false;
}

// The submission stops here, after a first write to the target, until the test lets it go on to the second one.
static std::mutex holdMutex;
static std::condition_variable holdChanged;
static bool held;
static bool released;
static bool firstWrite;
static bool secondWrite;
static bool contextReused;

static void Hold(void*, GpuExec::Context& context, const GpuMemory::Space& space, const GpuExec::Event&)
{
    std::unique_lock<std::mutex> lock(holdMutex);

    firstWrite = GpuMemory::Write32(space, TARGET_IOVA, PIXEL);
    held = true;
    holdChanged.notify_all();
    holdChanged.wait(lock, [] { return released; });
    secondWrite = GpuMemory::Write32(space, TARGET_IOVA, PIXEL);
    // Had the context been freed under this submission, a new one of the same size would get its memory.
    contextReused = !context.used || GpuExec::ContextFor(CONTEXT + 1u) == &context;
    GpuExec::ResetContext(CONTEXT + 1u);
}

static void Release()
{
    std::lock_guard<std::mutex> lock(holdMutex);

    released = true;
    holdChanged.notify_all();
}

static void SubmitAndHold(U32 timestamp)
{
    Map(PROCESS_TABLES, TARGET_IOVA, TARGET);
    *Words(MEMSTORE) = 0u;
    held = false;
    released = false;
    firstWrite = false;
    secondWrite = false;
    contextReused = false;

    StartGmu();
    Send(Gpu::QUEUE_COMMAND, Gpu::MSG_REGISTER_CONTEXT, { CONTEXT, 0u, static_cast<U32>(PROCESS_TABLES), static_cast<U32>(PROCESS_TABLES >> 32), 0u });
    Send(Gpu::QUEUE_COMMAND, Gpu::MSG_CONTEXT_POINTERS, { CONTEXT, static_cast<U32>(MEMSTORE_IOVA), 0u, static_cast<U32>(MEMSTORE_IOVA), 0u, 0u });
    Send(Gpu::DISPATCH_QUEUE_BASE, Gpu::MSG_ISSUE_CMD, { CONTEXT, 0u, timestamp, 0u, 0u, 1u, 0u, static_cast<U32>(COMMANDS_IOVA), 0u, 8u });

    std::unique_lock<std::mutex> lock(holdMutex);

    Require(holdChanged.wait_for(lock, std::chrono::seconds(5), [] { return held; }), "the submission did not run");
    Require(firstWrite && *Words(TARGET) == PIXEL, "the submission cannot write to its target");
}

static void DrainGpu()
{
    std::lock_guard<std::mutex> lock(device);

    Gpu::Drain();
}

// kgsl frees the memory and page tables of a context once the GMU acknowledges that it is gone.
static void TestContextTeardown()
{
    SubmitAndHold(100u);
    Send(Gpu::QUEUE_COMMAND, Gpu::MSG_UNREGISTER_CONTEXT, { CONTEXT, 100u });
    Check(!Received(Gpu::MSG_UNREGISTER_CONTEXT), "a context with work in flight is not acknowledged as gone");
    Release();
    Check(WaitUntilReceived(Gpu::MSG_UNREGISTER_CONTEXT), "it is once the work has retired");

    const std::vector<U32> messages = Messages();

    Check(messages.size() >= 2u && messages[messages.size() - 2u] == Gpu::MSG_TS_RETIRE, "the retirement comes first");
    Check(*Words(MEMSTORE) == 100u && secondWrite, "the work was finished, not dropped");

    Send(Gpu::QUEUE_COMMAND, Gpu::MSG_UNREGISTER_CONTEXT, { CONTEXT, 100u });
    Check(Messages().size() == messages.size() + 1u, "an idle context is acknowledged at once");
}

static void TestUnmapDuringSubmission()
{
    SubmitAndHold(200u);
    UnmapTarget();
    Release();
    DrainGpu();
    Check(TargetUntouched(), "a running submission does not write to a page unmapped under it");
    Check(!secondWrite, "the write faults instead");
    Check(*Words(MEMSTORE) == 200u, "the submission still retires");
}

// Recovery: kgsl starts the GMU again and forgets what was running. The page tables may still look valid.
static void TestResetDuringSubmission()
{
    SubmitAndHold(300u);
    StartGmu();
    std::memset(Memory::ResolveHost(TARGET, PAGE), REUSED, PAGE);
    Release();
    DrainGpu();
    Check(TargetUntouched(), "a submission from before a GPU reset does not write after it");
    Check(*Words(MEMSTORE) == 0u, "its timestamp is not written");
    Check(!Received(Gpu::MSG_TS_RETIRE), "its retirement is not sent to the new queues");
}

// Recovery while an unregistered context still runs: nobody answers for it any more, but the worker has not left it yet.
static void TestResetDuringTeardown()
{
    SubmitAndHold(400u);
    Send(Gpu::QUEUE_COMMAND, Gpu::MSG_UNREGISTER_CONTEXT, { CONTEXT, 400u });
    StartGmu();
    Release();
    DrainGpu();
    Check(!contextReused, "a context is not freed under the submission that runs in it");
    Check(!Received(Gpu::MSG_UNREGISTER_CONTEXT), "its acknowledgement is not sent to the new queues");
}

// Read-backs arrive on another thread, after the submission's address space is gone, at host addresses resolved while it was recorded.
static void TestDeferredWrites()
{
    U8* const host = static_cast<U8*>(Memory::ResolveHost(TARGET, PAGE));
    const std::vector<U8> pixels(PAGE, 0xFF);
    const auto claim = [] {
        GpuMemory::BeginLive(PROCESS_TABLES, GpuWriteGate::Submissions());

        const GpuMemory::Space live = GpuMemory::LiveSpace();
        U8 gmem[PAGE] = {};
        GpuMemory::Overlay overlay = { &live, GpuExec::GMEM_IOVA, gmem, PAGE };
        const GpuMemory::Claim made = GpuMemory::ClaimPage(GpuMemory::OverlaySpace(&overlay), TARGET_IOVA);

        GpuMemory::EndLive();

        return made;
    };

    Map(PROCESS_TABLES, TARGET_IOVA, TARGET);

    GpuMemory::Claim page = claim();

    Check(GpuMemory::WriteClaimed(page, host, 0u, pixels.data(), PAGE) && host[0] == 0xFF && host[PAGE - 1u] == 0xFF,
          "a read-back reaches a page that is still mapped");
    UnmapTarget();
    Check(!GpuMemory::WriteClaimed(page, host, 0u, pixels.data(), PAGE) && TargetUntouched(), "it is dropped once the page is unmapped");
    Map(PROCESS_TABLES, TARGET_IOVA, TARGET + PAGE);
    Check(!GpuMemory::WriteClaimed(page, host, 0u, pixels.data(), PAGE) && TargetUntouched(), "and when the address maps another page");
    Map(PROCESS_TABLES, TARGET_IOVA, TARGET);
    page = claim();
    GpuWriteGate::CancelSubmissions();
    Check(!GpuMemory::WriteClaimed(page, host, 0u, pixels.data(), PAGE) && TargetUntouched(), "and after a GPU reset");

    // The race between the check and the copy: once the invalidation returns, no copy that passed the check may still be running.
    U32 late = 0;
    std::atomic<U64> delivered{ 0u };

    for (U32 round = 0; round < RACES; ++round)
    {
        std::atomic<bool> stop{ false };

        Map(PROCESS_TABLES, TARGET_IOVA, TARGET);
        page = claim();

        const U64 before = delivered.load();
        std::thread writer([&] {
            while (!stop.load())
            {
                if (GpuMemory::WriteClaimed(page, host, 0u, pixels.data(), PAGE)) ++delivered;
            }
        });

        while (delivered.load() == before) std::this_thread::yield();

        UnmapTarget();

        for (U32 look = 0; look < 20u; ++look)
        {
            if (!TargetUntouched())
            {
                ++late;
                break;
            }
        }

        stop.store(true);
        writer.join();
    }

    std::printf("      %llu copies raced %u unmaps, %u arrived late\n", static_cast<unsigned long long>(delivered.load()), RACES, late);
    Check(late == 0u, "no copy is still running when the TLB invalidation returns");
}

// Not a check: what validating a claim adds to a page of read-back.
static void MeasureClaims()
{
    static constexpr U32 PAGES = 256u;
    static constexpr U32 ROUNDS = 400u;
    const std::vector<U8> pixels(PAGE, 0x11);
    U8* const base = static_cast<U8*>(Memory::ResolveHost(RAM + 0x100000ull, PAGES * PAGE));
    U64 nanos[2] = {};

    for (U32 page = 0; page < PAGES; ++page) Map(PROCESS_TABLES, TARGET_IOVA + (page + 1u) * PAGE, RAM + 0x100000ull + page * PAGE);

    std::memset(base, 0, PAGES * PAGE);

    for (U32 checked = 0; checked < 2u; ++checked)
    {
        const U64 start = Clock::HostNanos();

        for (U32 round = 0; round < ROUNDS; ++round)
        {
            for (U32 page = 0; page < PAGES; ++page)
            {
                const GpuMemory::Claim claim = { PROCESS_TABLES, TARGET_IOVA + (page + 1u) * PAGE, checked != 0u ? GpuWriteGate::Submissions() : 0u };

                GpuMemory::WriteClaimed(claim, base + page * PAGE, 0u, pixels.data(), PAGE);
            }
        }

        nanos[checked] = Clock::HostNanos() - start;
    }

    std::printf("      page copy %.0f ns, with its claim checked %.0f ns\n", static_cast<double>(nanos[0]) / (PAGES * ROUNDS),
                static_cast<double>(nanos[1]) / (PAGES * ROUNDS));
}

int main()
{
    Require(Types::IsOk(Memory::Initialise({ RAM, 4ull << 20 })), "guest RAM");
    Require(Types::IsOk(Mmio::Initialise()) && Types::IsOk(Irq::Initialise()), "devices");
    Require(Types::IsOk(KgslSmmu::RegisterAll()) && Types::IsOk(Gpu::RegisterAll()), "GPU");

    // Stream 0 is the GPU's on bank 0, stream 5 the GMU's on bank 1.
    for (U32 bank = 0; bank < 2u; ++bank)
    {
        const U64 tables = bank == 0u ? PROCESS_TABLES : GMU_TABLES;

        WriteRegister(SocMap::KGSL_SMMU_BASE + Smmu::GR0_SMR_BASE + bank * 4u, Smmu::SMR_VALID | (bank == 0u ? KgslSmmu::STREAM_GFX3D_USER : KgslSmmu::STREAM_GMU));
        WriteRegister(SocMap::KGSL_SMMU_BASE + Smmu::GR0_S2CR_BASE + bank * 4u, bank);
        WriteBank(bank, Smmu::CB_TTBR0, static_cast<U32>(tables));
        WriteBank(bank, Smmu::CB_TCR, KgslSmmu::DEFAULT_T0SZ);
        WriteBank(bank, Smmu::CB_SCTLR, Smmu::SCTLR_M);
    }

    for (U32 page = 0; page < 4u; ++page) Map(GMU_TABLES, QUEUES_IOVA + page * PAGE, QUEUES + page * PAGE);

    Map(PROCESS_TABLES, COMMANDS_IOVA, COMMANDS);
    Map(PROCESS_TABLES, MEMSTORE_IOVA, MEMSTORE);
    Words(COMMANDS)[0] = Pm4::MakeType7Header(Pm4::CP_EVENT_WRITE7, 1u);
    Words(COMMANDS)[1] = GpuExec::EVENT_CCU_RESOLVE;

    GpuExec::Handlers handlers = {};
    handlers.event = Hold;
    GpuExec::SetObserver(handlers);
    GpuExec::SetPipelineEnabled(false);
    Gpu::StartWorker(device, nullptr);

    TestContextTeardown();
    TestUnmapDuringSubmission();
    TestResetDuringSubmission();
    TestResetDuringTeardown();

    Gpu::Shutdown();

    TestDeferredWrites();
    MeasureClaims();

    if (failures == 0) std::printf("PASS GPU writes after unmap\n");

    return failures == 0 ? 0 : 1;
}
