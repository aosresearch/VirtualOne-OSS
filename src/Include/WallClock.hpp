#pragma once

#include "Clock.hpp"
#include "Types.hpp"

#include <atomic>
#include <ctime>

// The time of day that the phone's real-time clocks show. A restored phone has to show today's time, not that of its snapshot, or TLS
// and one-time codes fail. A deterministic replay wants the opposite: the time goes on from the snapshot's (--clock=frozen).
namespace WallClock
{
    enum class Mode
    {
        Live,   // the host's time
        Frozen, // the time saved in the snapshot, plus how long the guest has run since
    };

    static constexpr Types::U64 NANOS_PER_SECOND = 1000000000ull;

    inline std::atomic<Mode> gMode{Mode::Live};
    inline std::atomic<Types::U64> gFrozenOrigin{0}; // the time at which Clock::GuestNanos() was 0

    inline Types::U64 HostEpochNanos()
    {
        struct timespec now = {};
        clock_gettime(CLOCK_REALTIME, &now);
        return static_cast<Types::U64>(now.tv_sec) * NANOS_PER_SECOND + static_cast<Types::U64>(now.tv_nsec);
    }

    inline Types::U64 GuestEpochNanos()
    {
        if (gMode.load() == Mode::Live) return HostEpochNanos();
        return gFrozenOrigin.load() + Clock::GuestNanos();
    }

    // Seconds since 1970.
    inline Types::U64 GuestEpoch()
    {
        return GuestEpochNanos() / NANOS_PER_SECOND;
    }

    // Continues from this time. Only matters when frozen. After a restore the guest nanos may go on from this process's
    // start, so they are taken off here.
    inline void Resume(Types::U64 epochNanos)
    {
        gFrozenOrigin.store(epochNanos - Clock::GuestNanos());
    }

    inline void SetMode(Mode mode)
    {
        Resume(HostEpochNanos());
        gMode.store(mode);
    }

    inline Mode CurrentMode()
    {
        return gMode.load();
    }
}
