// Logging must not wait for a slow output: device handlers log while they hold the device lock, and the guest's clock runs on.
// The output here is a pipe that is full and that nobody reads until later.
#include "Log.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unistd.h>

#define CHECK(condition) \
    do { \
        if (!(condition)) Fail(#condition, __LINE__); \
    } while (0)

static constexpr double PROMPT_MS = 100, FLUSH_MS = 2000; // Flush gives up after 250 ms; a busy test machine is slower
static constexpr int THREADS = 4, LINES = 50, FLOOD = 20000;
static int gConsole = -1; // the real stderr

static void Fail(const char* what, int line)
{
    dprintf(gConsole, "LogStallTest: line %d: %s\n", line, what);
    _exit(1);
}

template <typename Work> static double Millis(Work work)
{
    const auto start = std::chrono::steady_clock::now();
    work();
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

static double Warn(const char* tag, int thread, int number)
{
    return Millis([&]() { LOG_WARN(Log::Category::Device, "%s %d %d.", tag, thread, number); });
}

static size_t Count(const std::string& text, const std::string& part)
{
    size_t count = 0;
    for (size_t at = text.find(part); at != std::string::npos; at = text.find(part, at + 1)) ++count;
    return count;
}

int main()
{
    gConsole = dup(STDERR_FILENO);
    int ends[2];
    CHECK(gConsole >= 0 && pipe(ends) == 0);

    // It keeps the pipe full.
    std::thread filler([&]()
    {
        const std::string block(4096, '#');
        for (;;) if (write(ends[1], block.data(), block.size()) <= 0) return;
    });
    filler.detach();
    std::this_thread::sleep_for(std::chrono::milliseconds(300));

    CHECK(dup2(ends[1], STDERR_FILENO) >= 0);
    Log::Config config = Log::DefaultConfig();
    config.enabledCategories = ~Types::U32(0);
    CHECK(Types::IsOk(Log::Initialise(config)));

    // A caller that waits for the pipe never returns, so look from outside.
    std::atomic<bool> returned { false };
    std::thread watchdog([&]()
    {
        for (int i = 0; i < 100 && !returned; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        if (!returned) Fail("a thread that logs waits for the output", __LINE__);
    });

    double worst = Warn("first", 0, 0);
    std::thread writers[THREADS];
    std::atomic<bool> late { false };
    for (int thread = 0; thread < THREADS; ++thread)
        writers[thread] = std::thread([&late, thread]()
        {
            for (int number = 0; number < LINES; ++number) if (Warn("order", thread, number) > PROMPT_MS) late = true;
        });
    for (std::thread& writer : writers) writer.join();
    const double flush = Millis([]() { Log::Flush(); });
    // More than the queue holds.
    const std::string filling(200, '+');
    for (int number = 0; number < FLOOD; ++number)
        worst = std::max(worst, Millis([&]() { LOG_WARN(Log::Category::Device, "flood %d %s", number, filling.c_str()); }));
    returned = true;
    watchdog.join();
    CHECK(worst < PROMPT_MS && !late);
    CHECK(flush < FLUSH_MS);

    // Now somebody reads. The filler goes on, so its blocks stand between the lines.
    std::string text;
    std::thread reader([&]()
    {
        char block[65536];
        for (ssize_t got; (got = read(ends[0], block, sizeof(block))) > 0;)
            for (ssize_t i = 0; i < got; ++i) if (block[i] != '#') text += block[i];
            else if (text.size() >= 4 && text.compare(text.size() - 4, 4, "END\n") == 0) return;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(300)); // room in the queue again
    LOG_WARN(Log::Category::Device, "END");
    Log::Shutdown(); // writes everything
    reader.join();

    CHECK(Count(text, "| first 0 0.") == 1);
    for (int thread = 0; thread < THREADS; ++thread)
    {
        size_t at = 0;
        for (int number = 0; number < LINES; ++number)
        {
            at = text.find("| order " + std::to_string(thread) + ' ' + std::to_string(number) + '.', at);
            CHECK(at != std::string::npos);
        }
    }
    const size_t notice = text.find("Log: ");
    CHECK(notice != std::string::npos && Count(text, "Log: ") == 1);
    const size_t dropped = std::strtoull(text.c_str() + notice + 5, nullptr, 10), kept = Count(text, "| flood ");
    CHECK(kept > 1000 && dropped > 0 && kept + dropped == static_cast<size_t>(FLOOD));

    dprintf(gConsole, "LogStallTest: passed, slowest line %.2f ms, flush %.0f ms, %zu lines dropped\n", worst, flush, dropped);
    _exit(0); // the filler still writes
}
