#pragma once

#include "Mdss.hpp"
#include "Scanout.hpp"
#include "Types.hpp"

#include <vector>

namespace DisplayOut
{
    static constexpr Types::U64 DEFAULT_INTERVAL_NANOS = 1000000000ull;
    static constexpr Types::U32 PATH_CAPACITY = 1024u;
    static constexpr const char* INDEX_NAME = "frames.tsv";

    Types::Status Start(const char* directory, Types::U64 intervalNanos);
    void Stop();
    bool Active();

    void Poll();
    Types::Status Capture();

    // Frames of display controllers other than the MDSS, from their own thread. Wanted applies the capture interval, so that a
    // controller composes only what will be written. pixels are ARGB8888 words; skipped layers are missing from them.
    bool Wanted();
    void Submit(Types::U64 commit, Types::U32 width, Types::U32 height, const Types::U32* pixels, Types::U32 skipped, const char* layers);

    // Where the host display takes its picture from when the board has no MDSS. Both functions may run on any thread.
    struct Source
    {
        Types::U64 (*commits)() = nullptr;                                                              // frames shown so far
        bool (*compose)(std::vector<Types::U32>& pixels, Types::U32& width, Types::U32& height) = nullptr; // the last one, ARGB8888
    };
    void SetSource(const Source& source);
    Source CurrentSource();

    const char* PipeName(Types::U32 pipe);
    Types::U64 FrameHash(const Types::U8* rgba, Types::U64 length);

    Types::U32 CapturesTaken();
    Types::U32 FramesWritten();
    Types::U32 DuplicateCaptures();
    Types::U64 LastCapturedCommit();
    Types::Status LastStatus();
    const Scanout::Report& LastReport();
}
