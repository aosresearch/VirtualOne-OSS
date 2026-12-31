#pragma once
#include "Machine.hpp"

namespace HostDisplay
{
    bool Available();
    bool Start();
    bool Active();
    bool Capture();
    void Stop();
    void SetSnapshotPath(const char* path);
    void RequestSnapshot();
#ifdef __linux__
    // Whether a viewer or a video encoder holds a lease on the framebuffer (ShmFb.hpp). One-shot requests do not count.
    bool Watched();

    // Leases NV12 pictures of `height` rows, 0 for the panel's own, on behalf of an encoder that may only read the framebuffer.
    // 0 milliseconds ends the lease of that height. Returns why it was refused, or null.
    const char* LeaseNv12(Types::U32 height, Types::U32 milliseconds);
#endif
    Machine::RunResult Run(Types::U64 budget);
}
