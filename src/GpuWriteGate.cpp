#include "GpuWriteGate.hpp"

#include <atomic>
#include <deque>
#include <mutex>
#include <thread>

// One per thread, so that writers do not share a cache line. The sequence is odd while the thread is inside a scope.
struct alignas(128) Writer
{
    std::atomic<Types::U64> sequence{ 0u };
    bool taken = false; // under writersMutex
};

static std::atomic<Types::U64> translations{ 1u };
static std::atomic<Types::U64> submissions{ 1u };
static std::mutex writersMutex;

static std::deque<Writer>& Writers()
{
    // Never destroyed: threads may end after the static objects do.
    static std::deque<Writer>& writers = *new std::deque<Writer>();

    return writers;
}

struct Registration
{
    Writer* writer = nullptr;

    Registration()
    {
        std::lock_guard<std::mutex> lock(writersMutex);

        for (Writer& candidate : Writers())
        {
            if (!candidate.taken) writer = &candidate;
        }

        if (writer == nullptr) writer = &Writers().emplace_back();

        writer->taken = true;
    }

    ~Registration()
    {
        std::lock_guard<std::mutex> lock(writersMutex);

        writer->taken = false;
    }
};

static Writer& ThisWriter()
{
    static thread_local Registration registration;

    return *registration.writer;
}

// The sequentially consistent order decides every race: either the caller sees the writer inside, or the writer's scope begins by reading the
// new number, and with it everything the guest wrote before, such as the cleared page table entry.
static void WaitForWriters()
{
    std::lock_guard<std::mutex> lock(writersMutex);

    for (const Writer& writer : Writers())
    {
        const Types::U64 sequence = writer.sequence.load();

        if ((sequence & 1u) == 0u) continue;

        while (writer.sequence.load() == sequence) std::this_thread::yield();
    }
}

GpuWriteGate::Scope::Scope()
{
    ThisWriter().sequence.fetch_add(1u);
    static_cast<void>(translations.load());
    static_cast<void>(submissions.load());
}

GpuWriteGate::Scope::~Scope()
{
    ThisWriter().sequence.fetch_add(1u, std::memory_order_release);
}

Types::U64 GpuWriteGate::Translations()
{
    return translations.load();
}

void GpuWriteGate::InvalidateTranslations()
{
    translations.fetch_add(1u);
    WaitForWriters();
}

Types::U64 GpuWriteGate::Submissions()
{
    return submissions.load();
}

void GpuWriteGate::CancelSubmissions()
{
    submissions.fetch_add(1u);
    WaitForWriters();
}
