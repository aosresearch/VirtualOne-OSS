// The phone's real-time clock after a restore, live and frozen.
#include "Log.hpp"
#include "Clock.hpp"
#include "Irq.hpp"
#include "Mmio.hpp"
#include "Spmi.hpp"
#include "WallClock.hpp"
#include <memory>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#define CHECK(condition) do { if (!(condition)) { std::printf("FAILED line %d: %s\n", __LINE__, #condition); std::exit(1); } } while (0)

bool Log::IsEnabled(Category, Level) { return false; }
void Log::Emit(Category, Level, const char*, ...) {}
Irq::Line Irq::Allocate(Types::U32, const char*) { return 1; }
void Irq::SetLevel(Irq::Line, bool) {}
Types::Status Mmio::Register(const Mmio::Region&) { return Types::Status::Ok; }
const char* Types::StatusName(Types::Status) { return ""; }

static Types::U64 Rtc()
{
    static Spmi::SavedState state;
    Spmi::SaveState(state);
    return state.rtcEpochSeconds + Clock::GuestNanos() / 1000000000ull + Spmi::RTC_POWER_ON_EPOCH;
}
static bool Near(Types::U64 value, Types::U64 expected) { return value + 2 >= expected && value <= expected + 2; }

int main()
{
    Clock::Config config = Clock::DefaultConfig();
    config.mode = Clock::Mode::WallClock;
    CHECK(Types::IsOk(Clock::Initialise(config)));
    Spmi::Config spmi = Spmi::DefaultConfig();
    spmi.registerMmio = false;
    CHECK(Types::IsOk(Spmi::Initialise(spmi)));
    const Types::U64 now = static_cast<Types::U64>(time(nullptr));
    CHECK(Near(Rtc(), now));

    const auto saved = std::make_unique<Spmi::SavedState>();
    Spmi::SaveState(*saved);
    for (const Types::U64 age : { 300ull, 86400ull, 30ull * 86400ull })
    {
        saved->rtcEpochSeconds = now - age - Spmi::RTC_POWER_ON_EPOCH;
        usleep(700000); // the process is not at its start any more
        CHECK(Spmi::RestoreState(*saved) && Near(Rtc(), static_cast<Types::U64>(time(nullptr))));
    }

    // Frozen: from the time in the snapshot, on every restore.
    WallClock::SetMode(WallClock::Mode::Frozen);
    CHECK(Near(WallClock::GuestEpoch(), static_cast<Types::U64>(time(nullptr))));
    for (int round = 0; round < 2; ++round)
    {
        WallClock::Resume(1700000000ull * 1000000000ull);
        CHECK(Spmi::RestoreState(*saved) && Near(Rtc(), 1700000000ull) && Near(WallClock::GuestEpoch(), 1700000000ull));
        const Types::U64 before = WallClock::GuestEpochNanos();
        usleep(20000);
        CHECK(WallClock::GuestEpochNanos() - before >= 20000000ull);
    }
    std::puts("PASS real-time clock");
}
