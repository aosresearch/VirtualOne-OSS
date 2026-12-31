#include "GpuBands.hpp"

#include "Log.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <pthread.h>
#include <thread>
#include <vector>

static std::mutex poolMutex;
static std::condition_variable workReady;
static std::condition_variable workDone;
static std::vector<std::thread> helpers;
static GpuBands::Job currentJob;
static void* currentContext;
static Types::U32 bandCount;
static Types::U32 nextBand;
static Types::U32 pendingBands;
static Types::U64 generation;
static bool stopping;

// The CPUs this process's cgroup v2 quota allows, rounded down, or 0 without a quota. hardware_concurrency() ignores it.
static Types::U32 QuotaCpus()
{
#ifdef __linux__
    std::FILE* file = std::fopen("/sys/fs/cgroup/cpu.max", "re");

    if (file == nullptr) return 0u;

    unsigned long long quota = 0, period = 0;
    const int fields = std::fscanf(file, "%llu %llu", &quota, &period);

    std::fclose(file);

    // An unlimited group reads "max", which matches no number.
    if (fields != 2 || period == 0) return 0u;

    return static_cast<Types::U32>(std::clamp(quota / period, 1ull, 4096ull));
#else
    return 0u;
#endif
}

static Types::U32 ConfiguredThreads()
{
    const char* setting = std::getenv(GpuBands::THREADS_ENV);

    if (setting != nullptr) return std::clamp(static_cast<Types::U32>(std::strtoul(setting, nullptr, 0)), 1u, GpuBands::MAX_THREADS);

    const Types::U32 host = std::thread::hardware_concurrency();
    const Types::U32 available = host > GpuBands::RESERVED_HOST_THREADS ? host - GpuBands::RESERVED_HOST_THREADS : 1u;

    const Types::U32 threads = std::min(available, GpuBands::DEFAULT_THREADS);
    const Types::U32 quota = QuotaCpus();

    if (quota == 0u) return threads;

    // Going over the quota makes the kernel pause every thread, including the guest cores, so leave them their share.
    const Types::U32 share = quota > GpuBands::RESERVED_QUOTA_CPUS ? quota - GpuBands::RESERVED_QUOTA_CPUS : 1u;

    return std::min(threads, share);
}

static bool TakeBand(Types::U32& band)
{
    if (nextBand >= bandCount) return false;

    band = nextBand++;

    return true;
}

static void FinishBand()
{
    if (--pendingBands == 0u) workDone.notify_all();
}

static void HelperLoop()
{
#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    pthread_setname_np("gpu-band");
#else
    pthread_setname_np(pthread_self(), "gpu-band");
#endif

    std::unique_lock<std::mutex> lock(poolMutex);
    Types::U64 seen = generation;

    while (true)
    {
        workReady.wait(lock, [&] { return stopping || generation != seen; });

        if (stopping) return;

        seen = generation;

        Types::U32 band = 0;

        while (TakeBand(band))
        {
            const GpuBands::Job job = currentJob;
            void* context = currentContext;

            lock.unlock();
            job(context, band);
            lock.lock();
            FinishBand();
        }
    }
}

void GpuBands::Start()
{
    std::lock_guard<std::mutex> lock(poolMutex);

    if (!helpers.empty()) return;

    const Types::U32 threads = ConfiguredThreads();

    stopping = false;

    for (Types::U32 index = 1; index < threads; ++index) helpers.emplace_back(HelperLoop);

    LOG_INFO(Log::Category::Device, "gpu: fragment shading uses %u threads", threads);
}

void GpuBands::Stop()
{
    {
        std::lock_guard<std::mutex> lock(poolMutex);

        stopping = true;
    }

    workReady.notify_all();

    for (std::thread& helper : helpers)
    {
        if (helper.joinable()) helper.join();
    }

    std::lock_guard<std::mutex> lock(poolMutex);

    helpers.clear();
    stopping = false;
}

Types::U32 GpuBands::Count()
{
    std::lock_guard<std::mutex> lock(poolMutex);

    return static_cast<Types::U32>(helpers.size()) + 1u;
}

void GpuBands::Run(Types::U32 bands, GpuBands::Job job, void* context)
{
    if (bands == 0u) return;

    std::unique_lock<std::mutex> lock(poolMutex);

    currentJob = job;
    currentContext = context;
    bandCount = bands;
    nextBand = 0u;
    pendingBands = bands;
    ++generation;

    workReady.notify_all();

    Types::U32 band = 0;

    while (TakeBand(band))
    {
        lock.unlock();
        job(context, band);
        lock.lock();
        FinishBand();
    }

    workDone.wait(lock, [] { return pendingBands == 0u; });
}
