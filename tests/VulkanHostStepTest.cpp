// Two tickets are in the queue, and the second waits for a host step. The completion thread, which alone can do that step, must not ask the
// driver for anything that waits for the queue. Stands in for Lavapipe, whose vkGetQueryPoolResults begins with vkDeviceWaitIdle.
// LavapipeHostStepTest.cpp does the same with the real one.
#include "../src/Platform/GpuVulkan.cpp"
#include <cassert>

static std::mutex queueState;
static std::condition_variable queueMoved;
static U64 stepsFinished;
static U32 resultCalls;

static constexpr U64 STAMPS[] = { 1000u, 9000u, 1500u, 2000u, 6000u }; // start, end, uploads done, draw, copy

bool Log::IsEnabled(Category, Level) { return false; }
void Log::Emit(Category, Level, const char*, ...) {}
U64 Clock::HostNanos() { return static_cast<U64>(std::chrono::steady_clock::now().time_since_epoch() / std::chrono::nanoseconds(1)); }
bool GpuMemory::WriteClaimed(const GpuMemory::Claim&, U8*, U64, const void*, U64) { return true; }

// The queue is idle once the second ticket has got its host step.
static bool QueueIdle(U64 nanos)
{
    std::unique_lock<std::mutex> lock(queueState);

    return queueMoved.wait_for(lock, std::chrono::nanoseconds(nanos), [] { return stepsFinished >= 1u; });
}

VkResult vkGetQueryPoolResults(VkDevice, VkQueryPool, U32, U32 count, std::size_t, void* data, VkDeviceSize, VkQueryResultFlags)
{
    ++resultCalls;

    if (vk.software && !QueueIdle(2000000000ull))
    {
        std::fprintf(stderr, "FAIL the completion thread waits for a queue that waits for it\n");
        std::_Exit(1);
    }

    std::memcpy(data, STAMPS, count * sizeof(U64));

    return VK_SUCCESS;
}

VkResult vkSignalSemaphore(VkDevice, const VkSemaphoreSignalInfo* info)
{
    std::lock_guard<std::mutex> lock(queueState);

    assert(info->semaphore == hostFinished && info->value == stepsFinished + 1u);
    stepsFinished = info->value;
    queueMoved.notify_all();

    return VK_SUCCESS;
}

VkResult vkWaitSemaphores(VkDevice, const VkSemaphoreWaitInfo* info, U64 timeout)
{
    const bool second = *info->pSemaphores == timeline && *info->pValues == 2u;

    return !second || QueueIdle(timeout) ? VK_SUCCESS : VK_TIMEOUT;
}

static void Run()
{
    static U64 copied[sizeof(STAMPS) / sizeof(STAMPS[0])];

    std::memcpy(copied, STAMPS, sizeof(STAMPS));
    stepsFinished = resultCalls = 0u;
    completedTicket = 0u;
    gpuNanos = 0u;

    for (std::atomic<U64>& nanos : workNanos) nanos = 0u;

    for (U64 ticket = 1u; ticket <= 2u; ++ticket)
    {
        Completion item = {};

        item.ticket = ticket;
        item.committedNanos = HostNanos();
        item.queries = reinterpret_cast<VkQueryPool>(static_cast<U64>(1u));
        item.marks = { Work::Draw, Work::Copy };
        if (vk.software) item.stamps.mapped = reinterpret_cast<U8*>(copied);
        if (ticket == 2u) item.hostSteps.emplace_back();
        completions.push_back(std::move(item));
    }

    completionStopping = true;
    CompletionWorker();
    assert(GpuMetal::Completed(2u) && !deviceLost && stepsFinished == 1u);
    // The times are measured either way.
    assert(gpuNanos == 2u * 8000u && workNanos[static_cast<U32>(Work::Upload)] == 2u * 500u);
    assert(workNanos[static_cast<U32>(Work::Draw)] == 2u * 4000u && workNanos[static_cast<U32>(Work::Copy)] == 2u * 3000u);
}

// ---------------------------------------------------------------------------------------------------------------------------
// Draws whose pipeline is still being built
// ---------------------------------------------------------------------------------------------------------------------------

static U64 budgetLeft = ~0ull;
static std::atomic<bool> abandoned;

U64 GpuExec::WaitLimit(U64 limit) { return abandoned ? 0u : std::min(limit, budgetLeft); }
bool GpuExec::Abandoned() { return abandoned; }

static constexpr U64 MILLI = 1000000ull;
static constexpr GpuState::Rect FULLSCREEN = { 0, 0, 1079, 2339 };
static constexpr GpuState::Rect ICON = { 10, 10, 137, 137 };

// The decision alone, without waiting for anything.
static void TestDrawWait()
{
    const U64 large = SoftwareCost(FULLSCREEN);
    const U64 small = SoftwareCost(ICON);
    Pipeline pipeline;

    assert(large > 400u * MILLI && small == 128u * 128u * SOFTWARE_PIXEL_NANOS && small < SOFTWARE_WORTH_WAITING_NANOS);
    assert(SoftwareCost({ 5, 5, 4, 4 }) == 0u);
    assert(SoftwareCost({ INT32_MIN, INT32_MIN, INT32_MAX, INT32_MAX }) < ~0ull / 2u);
    vk.software = false;
    // The first draw: a small one waits as long as it always did.
    assert(DrawWait(pipeline, small, 0u) == GpuMetal::FRAGMENT_COMPILE_WAIT_NANOS && DrawWait(pipeline, large, 0u) == EXTENDED_WAIT_NANOS);
    // With nothing left for the submission, everything is as it always was.
    assert(DrawWait(pipeline, large, EXTENDED_WAIT_NANOS) == GpuMetal::FRAGMENT_COMPILE_WAIT_NANOS);
    pipeline.waited = true;
    pipeline.waitedNanos = 250u * MILLI;
    assert(DrawWait(pipeline, small, 0u) == 0u && DrawWait(pipeline, large, 0u) == 750u * MILLI);
    assert(DrawWait(pipeline, large, 900u * MILLI) == 100u * MILLI && DrawWait(pipeline, large, 5000u * MILLI) == 0u);
    // Small draws that went to software add up.
    pipeline.softwareNanos = 3u * small;
    assert(DrawWait(pipeline, small, 0u) == 750u * MILLI);
    // Never more than the limit for one pipeline.
    pipeline.waitedNanos = 5000u * MILLI;
    assert(DrawWait(pipeline, large, 0u) == 0u);
    // Lavapipe keeps its rule.
    vk.software = true;
    pipeline.waitedNanos = 0u;
    assert(DrawWait(pipeline, large, 0u) == 0u);
    pipeline.waited = false;
    assert(DrawWait(pipeline, large, 0u) == GpuMetal::FRAGMENT_COMPILE_WAIT_NANOS);
    vk.software = false;
}

// Finishes the build of a pipeline after a while, like a compile thread.
static std::thread FinishLater(Pipeline& pipeline, U64 millis)
{
    return std::thread([&pipeline, millis] {
        std::this_thread::sleep_for(std::chrono::milliseconds(millis));

        std::lock_guard<std::mutex> lock(buildMutex);

        DeliverPipeline(pipeline, reinterpret_cast<VkPipeline>(static_cast<U64>(0x77u)), nullptr);
        buildDone.notify_all();
    });
}

static void TestAwaitForDraw()
{
    // A build that takes longer than the first wait, as the ones of the live session did: the large draw is not left to software.
    {
        Pipeline pipeline;
        std::thread build = FinishLater(pipeline, 350u);

        assert(AwaitForDraw(pipeline, FULLSCREEN, 1u) == BuildState::Ready);
        build.join();
        assert(extendedWaits == 1u && extendedWaitHits == 1u && softwareDraws == 0u && extendedNanos >= 50u * MILLI);
        // Done: no more waiting, and nothing counted.
        assert(AwaitForDraw(pipeline, FULLSCREEN, 1u) == BuildState::Ready && extendedWaits == 1u);
    }

    // One that never ends: the draws together stop at the limit, and then every draw gets its answer at once.
    {
        Pipeline pipeline;
        const U64 began = HostNanos();

        assert(AwaitForDraw(pipeline, FULLSCREEN, 2u) == BuildState::Pending);

        const U64 waited = HostNanos() - began;

        assert(waited >= EXTENDED_WAIT_NANOS && waited < 2u * EXTENDED_WAIT_NANOS && pipeline.waited && softwareDraws == 1u);
        for (U32 draw = 0; draw < 50u; ++draw) assert(AwaitForDraw(pipeline, FULLSCREEN, 3u) == BuildState::Pending);
        assert(HostNanos() - began < waited + 200u * MILLI && softwareDraws == 51u);
        assert(extendedNanos == 0u); // another submission, which has not waited
    }

    // A guest that has reset the GPU: no wait, and the next submission still gets its own.
    {
        Pipeline pipeline;

        abandoned = true;
        assert(AwaitForDraw(pipeline, FULLSCREEN, 4u) == BuildState::Pending && !pipeline.waited && pipeline.softwareNanos == 0u);
        abandoned = false;
    }

    // It does so while a draw waits.
    {
        Pipeline pipeline;
        const U64 began = HostNanos();
        std::thread reset([] {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            abandoned = true;
        });

        assert(AwaitForDraw(pipeline, FULLSCREEN, 6u) == BuildState::Pending && HostNanos() - began < 700u * MILLI && !pipeline.waited);
        reset.join();
        abandoned = false;
    }

    // With a budget for the submission nothing has changed: at most the first wait, for each draw, out of what is left.
    {
        Pipeline pipeline;
        const U64 before = extendedWaits;

        budgetLeft = 30u * MILLI;

        for (U32 draw = 0; draw < 2u; ++draw)
        {
            const U64 began = HostNanos();

            assert(AwaitForDraw(pipeline, FULLSCREEN, 5u) == BuildState::Pending);
            assert(HostNanos() - began >= 30u * MILLI && HostNanos() - began < 200u * MILLI);
        }

        assert(!pipeline.waited && extendedWaits == before);
        budgetLeft = ~0ull;
    }
}

// What a draw waits for is built next; the others keep their order.
static void TestBuildNext()
{
    Pipeline pipelines[4];

    for (Pipeline& pipeline : pipelines)
    {
        BuildJob job = {};

        job.pipeline = &pipeline;
        Enqueue(std::move(job));
    }

    assert(Await(pipelines[2], MILLI) == BuildState::Pending);
    assert(buildJobs[0].pipeline == &pipelines[2] && buildJobs[1].pipeline == &pipelines[0] && buildJobs[2].pipeline == &pipelines[1] &&
           buildJobs[3].pipeline == &pipelines[3] && buildJobs[0].queuedNanos != 0u);
    // Not waiting changes nothing, and neither does one that a thread has taken already.
    assert(Await(pipelines[3], 0u) == BuildState::Pending && buildJobs[0].pipeline == &pipelines[2]);
    buildJobs.pop_front();
    assert(Await(pipelines[2], MILLI) == BuildState::Pending && buildJobs.size() == 3u && buildJobs[0].pipeline == &pipelines[0]);
    buildJobs.clear();
}

// ---------------------------------------------------------------------------------------------------------------------------
// SPIR-V on its way to a slow disk
// ---------------------------------------------------------------------------------------------------------------------------

static std::atomic<U32> storesWritten;
static std::atomic<U32> storeMillis{ 10u };
static constexpr U32 STORE_THREADS = 4u;
static constexpr U32 STORES_EACH = 40u;

bool GpuVulkanGlsl::StoreCachedSpirv(const std::string& key, const std::vector<U32>& words)
{
    assert(key == std::to_string(words.at(0)));
    std::this_thread::sleep_for(std::chrono::milliseconds(storeMillis));
    ++storesWritten;

    return true;
}

static void TestSpirvStores()
{
    // Before the thread runs, as for the kernels that every renderer needs: written at once.
    StoreSpirv("7", { 7u });
    assert(storesWritten == 1u && DrainSpirvStores(0u));

    StartSpirvStores();

    const U64 began = HostNanos();

    for (U32 index = 0; index < 20u; ++index) StoreSpirv(std::to_string(index), { index });
    assert(HostNanos() - began < 100u * MILLI);             // the compile thread does not wait for 200 ms of disk
    assert(!DrainSpirvStores(MILLI) && storesWritten < 21u); // and a snapshot knows that not all is there
    assert(DrainSpirvStores(5000u * MILLI) && storesWritten == 21u);

    // More than the queue takes, from many threads, and a shutdown right behind: nothing is lost.
    std::vector<std::thread> threads;

    storesWritten = 0u;
    storeMillis = 1u;

    for (U32 thread = 0; thread < STORE_THREADS; ++thread)
    {
        threads.emplace_back([thread] {
            for (U32 index = 0; index < STORES_EACH; ++index) StoreSpirv(std::to_string(thread * 1000u + index), { thread * 1000u + index });
        });
    }

    for (std::thread& thread : threads) thread.join();

    StopSpirvStores();
    assert(storesWritten == STORE_THREADS * STORES_EACH && spirvStores.empty() && !storeBusy);
}

int main()
{
    TestDrawWait();
    TestAwaitForDraw();
    TestBuildNext();
    TestSpirvStores();
    timeline = reinterpret_cast<VkSemaphore>(static_cast<U64>(1u));
    hostReached = reinterpret_cast<VkSemaphore>(static_cast<U64>(2u));
    hostFinished = reinterpret_cast<VkSemaphore>(static_cast<U64>(3u));
    vk.timestampPeriod = 1.0;
    vk.timestampMask = ~0ull;

    vk.software = true;
    Run();
    assert(resultCalls == 0u);

    // Other drivers answer at once, and are still asked.
    vk.software = false;
    Run();
    assert(resultCalls == 2u);
    std::puts("PASS host step behind a finished ticket");
}
