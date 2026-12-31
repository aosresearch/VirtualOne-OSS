#pragma once

#include "Types.hpp"

namespace GpuMemory
{
    static constexpr Types::U32 PAGE_BYTES = 4096u;
    static constexpr Types::U64 PAGE_OFFSET_MASK = PAGE_BYTES - 1ull;
    static constexpr Types::U32 CACHE_SLOTS = 32768u; // a full-screen surface has about 3,100 pages, and a frame many of them
    static constexpr const char* RECORD_ENV = "DM2Q_GPU_RECORD";

    using PageFunction = Types::U8* (*)(void* opaque, Types::U64 page, bool write);

    struct Space
    {
        PageFunction page;
        void* opaque;
    };

    struct Overlay
    {
        const Space* base;
        Types::U64 iova;
        Types::U8* bytes;
        Types::U64 length;
    };

    struct HostRegion
    {
        Types::U8* base;
        Types::U64 length;
        Types::U64 id;
    };

    void RegisterHostRegion(Types::U8* base, Types::U64 length);
    void UnregisterHostRegion(Types::U8* base);
    bool FindHostRegion(const Types::U8* host, HostRegion& region);
    Types::U64 HostRegionGeneration();

    Space OverlaySpace(Overlay* overlay);

    bool Read(const Space& space, Types::U64 iova, void* data, Types::U64 bytes);
    bool Write(const Space& space, Types::U64 iova, const void* data, Types::U64 bytes);
    Types::U64 WriteGeneration();
    // No Write() since this value of WriteGeneration() has touched the 4 KB page at `host`. 0: none ever has. May be too new, never too old.
    // Only Write() counts: not the guest's CPUs, WriteClaimed() or a deferred write.
    Types::U64 PageWriteGeneration(const Types::U8* host);
    bool Read32(const Space& space, Types::U64 iova, Types::U32& value);
    bool Write32(const Space& space, Types::U64 iova, Types::U32 value);
    bool Write64(const Space& space, Types::U64 iova, Types::U64 value);

    // Where a page of a space was when a write to it was put off. The write goes there later only if the guest still maps the page there.
    struct Claim
    {
        Types::U64 pageTable;
        Types::U64 page;
        Types::U64 submission; // GpuWriteGate::Submissions() of the submission; 0 for memory that no guest can unmap
    };

    Claim ClaimPage(const Space& space, Types::U64 page);
    // Copies to `host`, the page's address when it was claimed. False, with nothing written, once the claim no longer holds.
    bool WriteClaimed(const Claim& claim, Types::U8* host, Types::U64 offset, const void* data, Types::U64 bytes);
    Types::U64 DroppedWrites();

    // `submission` is GpuWriteGate::Submissions() from when the guest queued the work.
    void BeginLive(Types::U64 pageTable, Types::U64 submission);
    Space LiveSpace();
    void EndLive();
    Types::U64 LiveFaults();
    Types::U64 LivePagesResolved();

    bool OpenRecording(const char* path);
    bool OpenRecordingFromEnvironment();
    void CloseRecording();
    bool IsRecording();
    void RecordSubmission(const char* text);
    void RecordStream(Types::U64 ibIova, Types::U32 ibDwords);
    Types::U64 RecordedPages();
}
