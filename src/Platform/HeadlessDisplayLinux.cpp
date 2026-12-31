// Headless HostDisplay: publishes every composed frame to the shared-memory ring described in ShmFb.hpp.
//
// shm_open name, first match wins:
//   DM2Q_FB_SHM        the whole name or path, e.g. "/dev/shm/dm2q-slot-01-fb"
//   DM2Q_SHM_FB_NAME   the same, e.g. "dm2q-s1-fb"; a leading "/" or "/dev/shm/" is accepted in both
//   DM2Q_SLOT          "/dm2q-<slot>-fb"
//   --overlay-slot     "/dm2q-<slot>-fb"; keeps parallel instances apart
//   otherwise          "/dm2q-default-fb"
//
// Lazy scanout: frames are composed only while a reader asks for them through the demand fields in the header.
// DM2Q_LAZY_SCANOUT=0 composes every commit instead.
// Pictures of the MDSS that the GPU composes arrive through PublishPicture, already in the format the viewers want: RGBA, or NV12 for
// video encoders (ShmFbExt). CompositorLoop looks after everything else: what the CPU composes, and the boards without an MDSS. It makes
// the NV12 pictures itself, only while an encoder has a lease, and publishes none that shows the same as the one before.
// Live viewers get at most DM2Q_COMPOSE_MAX_FPS frames a second (60; 0 is no limit). A one-shot request is answered at once.

#include "HostDisplay.hpp"
#include "Clock.hpp"
#include "FrameStats.hpp"
#include "Mdss.hpp"
#include "Png.hpp"
#include "ResetGate.hpp"
#include "Scanout.hpp"
#include "DisplayOut.hpp"
#include "ShmFb.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef DM2Q_HAVE_PNG
#include <png.h>
#endif

static constexpr Types::U64 CAPTURE_INTERVAL_NANOS = 16666666ull;
static constexpr Types::U64 COMPOSITOR_WAIT_NANOS = 5000000ull; // also how often reader demand is checked
static constexpr Types::U64 SOURCE_WAIT_NANOS = 1000000ull; // while a DisplayOut::Source is watched: within ComposePacer's tolerance
static constexpr auto GATE_CLOSED_WAIT = std::chrono::milliseconds(1);
static constexpr auto SNAPSHOT_POLL = std::chrono::milliseconds(10);
static constexpr mode_t SEGMENT_MODE = 0660;

struct Segment
{
    ShmFb::Header* header;
    size_t bytes;
    bool shared; // false: private memory, because the shm object could not be created
    dev_t device;
    ino_t inode;
};

static std::atomic<bool> gActive{false};
static std::string gSegmentName;

static std::mutex gFrameMutex; // guards gSegment and the pixels of its active slot
static Segment gSegment;

// Guards replacing gSegment.header, on top of gFrameMutex, and is only held briefly: the MDSS hooks run under the
// device lock and must not wait for a frame copy.
static std::mutex gHeaderMutex;
static bool gLazy;
static Mdss::ComposePacer gPacer; // guarded by gHeaderMutex
static std::atomic<Types::U64> gServedRequestSeq{0u};
static std::atomic<bool> gSkippedPixels{false}; // commits were skipped since the last ComposeNow

// Mdss's sequence numbers of the pictures in the ring; written under gFrameMutex. Behind ComposedSequence, a picture was left out
// because nobody wanted it in that format, or the CPU composed it.
static std::atomic<Types::U64> gRgbaSequence{0u};
static std::atomic<Types::U64> gNv12Sequence{0u};

// What the RGBA picture in the ring really shows, guarded by gFrameMutex. gRgbaSequence also moves on when the screen could not be read.
struct Shown
{
    Types::U64 sequence;
    Types::U64 commit;
};

static constexpr Types::U64 NO_COMMIT = ~0ull;
static Shown gRgbaShown = { 0u, NO_COMMIT };
static Types::U64 gNv12Commit = NO_COMMIT; // the last commit of a DisplayOut::Source that was converted, published or not; same mutex

static std::atomic<bool> gRgbaAsked{false}; // through the control socket, by somebody who cannot write to the header

static std::mutex gSnapshotMutex;
static std::string gSnapshotPath;
static std::atomic<bool> gSnapshotRequested{false};

static std::thread gCompositor;
static std::atomic<bool> gCompositorStop{false};
static std::mutex gJobMutex;
static Mdss::Composition gJob;
static bool gJobPending;

static Types::U64 gCommit;
static Types::U64 gLastCapture;
static Types::U64 gCaptureCount;
static Types::U64 gCaptureNanos;
static Types::U64 gCaptureMaxNanos;

static std::string SegmentName()
{
    static constexpr const char* SHM_DIRECTORY = "/dev/shm/";
    std::string name;
    const char* full = std::getenv("DM2Q_FB_SHM");

    if (!full || full[0] == '\0') full = std::getenv("DM2Q_SHM_FB_NAME");

    if (full && full[0] != '\0')
    {
        name = full;
        if (name.rfind(SHM_DIRECTORY, 0) == 0) name.erase(0, std::strlen(SHM_DIRECTORY));
        else if (name[0] == '/') name.erase(0, 1);
    }
    else
    {
        const char* environment = std::getenv("DM2Q_SLOT");
        std::string slot = environment ? environment : "";

        if (slot.empty()) slot = "default";
        name = "dm2q-" + slot + "-fb";
    }

    // shm_open allows no slash after the first character.
    for (char& character : name)
    {
        if (character == '/') character = '_';
    }

    return "/" + name;
}

// Caller holds gFrameMutex.
static void CloseSegment()
{
    if (!gSegment.header) return;

    Segment closing = {};

    {
        std::lock_guard<std::mutex> lock(gHeaderMutex);

        closing = gSegment;
        gSegment = {};
    }

    munmap(closing.header, closing.bytes);

    if (closing.shared)
    {
        // Leave the name alone if another emulator has taken it over since.
        const int descriptor = shm_open(gSegmentName.c_str(), O_RDONLY | O_CLOEXEC, 0);
        struct stat status = {};

        if (descriptor >= 0)
        {
            if (fstat(descriptor, &status) == 0 && status.st_dev == closing.device && status.st_ino == closing.inode)
                shm_unlink(gSegmentName.c_str());
            close(descriptor);
        }
    }
}

static void* MapShared(size_t bytes, struct stat& status)
{
    // A new object every time: readers detect a restart or a resolution change by its inode.
    shm_unlink(gSegmentName.c_str());

    const int descriptor = shm_open(gSegmentName.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, SEGMENT_MODE);

    if (descriptor < 0)
    {
        std::fprintf(stderr, "dm2q-emu: shm_open %s failed: %s\n", gSegmentName.c_str(), std::strerror(errno));
        return MAP_FAILED;
    }

    // shm_open applies the umask, which would keep readers in the group from writing the demand fields.
    if (fchmod(descriptor, SEGMENT_MODE) != 0)
        std::fprintf(stderr, "dm2q-emu: fchmod %s failed: %s\n", gSegmentName.c_str(), std::strerror(errno));

    void* memory = MAP_FAILED;
    // Reserve the pages now; a full /dev/shm would otherwise raise SIGBUS on the first frame.
    const int error = ftruncate(descriptor, static_cast<off_t>(bytes)) != 0 ? errno : posix_fallocate(descriptor, 0, static_cast<off_t>(bytes));

    if (error == 0 && fstat(descriptor, &status) == 0)
        memory = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, descriptor, 0);

    if (memory == MAP_FAILED)
    {
        std::fprintf(stderr, "dm2q-emu: cannot allocate %zu bytes for %s: %s\n", bytes, gSegmentName.c_str(),
                     std::strerror(error != 0 ? error : errno));
        shm_unlink(gSegmentName.c_str());
    }

    close(descriptor);

    return memory;
}

// Caller holds gFrameMutex. The pictures in the ring are of a time before a reboot or a rewind, whatever their numbers say.
static void ForgetPictures()
{
    gRgbaSequence.store(0u);
    gNv12Sequence.store(0u);
    gRgbaShown = { 0u, NO_COMMIT };
    gNv12Commit = NO_COMMIT;
}

// Caller holds gFrameMutex.
static bool EnsureSegment(Types::U32 width, Types::U32 height)
{
    if (gSegment.header && gSegment.header->width == width && gSegment.header->height == height) return true;

    // The commit counters continue across a resolution change.
    const Types::U64 commits = gSegment.header ? gSegment.header->commitSeq.load() : 0u;
    const Types::U64 skipped = gSegment.header ? gSegment.header->skippedCommits.load() : 0u;

    CloseSegment();

    const Types::U32 stride = width * SHMFB_BYTES_PER_PIXEL;
    const size_t bytes = ShmFb::TotalBytesExt(stride, width, height);
    struct stat status = {};
    void* memory = MapShared(bytes, status);
    const bool shared = memory != MAP_FAILED;

    // Screenshots still work from private memory.
    if (!shared) memory = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (memory == MAP_FAILED) return false;

    ShmFb::Header* header = static_cast<ShmFb::Header*>(memory);

    // Before Create, which makes the header valid for readers.
    header->flags.store(SHMFB_FLAG_EXT | (gLazy ? SHMFB_FLAG_LAZY_SCANOUT : 0u));
    ShmFb::CreateExt(memory, width, height, stride);
    header->commitSeq.store(commits);
    header->skippedCommits.store(skipped);
    ShmFb::Create(memory, width, height, stride, SHMFB_FORMAT_RGBA8888);

    {
        std::lock_guard<std::mutex> lock(gHeaderMutex);

        gSegment = { header, bytes, shared, status.st_dev, status.st_ino };
        gServedRequestSeq.store(0u);
    }

    ForgetPictures();

    if (shared) std::fprintf(stderr, "dm2q-emu: framebuffer /dev/shm%s %ux%u RGBA\n", gSegmentName.c_str(), width, height);

    return true;
}

static Types::U64 MonotonicNanos()
{
    struct timespec now = {};

    clock_gettime(CLOCK_MONOTONIC, &now);

    return static_cast<Types::U64>(now.tv_sec) * 1000000000ull + static_cast<Types::U64>(now.tv_nsec);
}

bool ShmFb::DemandWake(uint32_t milliseconds)
{
    std::lock_guard<std::mutex> lock(gHeaderMutex);

    if (!gSegment.header) return false;

    const Types::U64 now = MonotonicNanos();
    // During a lease every commit is composed, so the ring is up to date, and a renewal must not publish a still screen again.
    const bool live = gSegment.header->demandDeadlineNs.load(std::memory_order_relaxed) > now;

    TouchDemand(gSegment.header, now + milliseconds * 1000000ull);
    if (!live) RequestFrame(gSegment.header);
    return true;
}

bool HostDisplay::Watched()
{
    std::lock_guard<std::mutex> lock(gHeaderMutex);

    if (!gSegment.header) return false;

    const Types::U64 now = MonotonicNanos();
    const ShmFbExt* ext = ShmFb::Ext(gSegment.header);

    return gSegment.header->demandDeadlineNs.load(std::memory_order_relaxed) > now ||
           (ext && ext->nv12DeadlineNs.load(std::memory_order_relaxed) > now);
}

const char* HostDisplay::LeaseNv12(Types::U32 height, Types::U32 milliseconds)
{
    std::lock_guard<std::mutex> lock(gHeaderMutex);
    ShmFbExt* ext = gSegment.header ? ShmFb::Ext(gSegment.header) : nullptr;

    if (!ext) return "framebuffer unavailable";

    const Types::U64 now = MonotonicNanos();
    const bool same = ext->nv12WantedHeight.load(std::memory_order_relaxed) == height;
    Types::U64 deadline = ext->nv12DeadlineNs.load(std::memory_order_relaxed);

    if (milliseconds == 0u)
    {
        if (same) ext->nv12DeadlineNs.store(0u, std::memory_order_relaxed);
        return nullptr;
    }

    if (ext->available.load(std::memory_order_relaxed) == 0u) return "nv12 unavailable";
    if (!same && deadline >= now) return "another height is leased";
    if (!same) ext->nv12WantedHeight.store(height, std::memory_order_relaxed);

    // An encoder with write access may renew the same lease in the header meanwhile. The later deadline stays.
    const Types::U64 wanted = now + milliseconds * 1000000ull;

    while (deadline < wanted && !ext->nv12DeadlineNs.compare_exchange_weak(deadline, wanted, std::memory_order_release)) {}

    return nullptr;
}

// Caller holds gHeaderMutex.
static bool RgbaDemanded(Types::U64 now)
{
    return !gLazy || !gSegment.header || ShmFb::IsDemanded(gSegment.header, now, gServedRequestSeq.load());
}

// Caller holds gHeaderMutex. Leaves the NV12 fields 0 unless an encoder has a lease.
static void RequestNv12(Types::U64 now, Mdss::PictureRequest& request)
{
    ShmFbExt* ext = gSegment.header ? ShmFb::Ext(gSegment.header) : nullptr;

    if (!ShmFb::IsNv12Demanded(ext, now)) return;

    request.nv12RequestHeight = ext->nv12WantedHeight.load(std::memory_order_relaxed);
    ShmFbNv12Size(gSegment.header->width, gSegment.header->height, request.nv12RequestHeight, &request.nv12Width, &request.nv12Height);
}

static bool ScanoutDemanded()
{
    std::lock_guard<std::mutex> lock(gHeaderMutex);
    const Types::U64 now = MonotonicNanos();

    return RgbaDemanded(now) || ShmFb::IsNv12Demanded(ShmFb::Ext(gSegment.header), now);
}

// Caller holds gHeaderMutex. Someone waits for a frame, whatever the pacer says.
static bool FrameRequested()
{
    return !gSegment.header || gSegment.header->frameSeq.load(std::memory_order_relaxed) == 0u ||
           gSegment.header->demandRequestSeq.load(std::memory_order_acquire) != gServedRequestSeq.load();
}

// Asked once for every commit: whether to compose it now.
static bool CommitWanted()
{
    const Types::U64 now = MonotonicNanos();
    std::lock_guard<std::mutex> lock(gHeaderMutex);

    if (FrameRequested()) return true;
    if (!(RgbaDemanded(now) || ShmFb::IsNv12Demanded(ShmFb::Ext(gSegment.header), now)) || !gPacer.Due(now)) return false;

    gPacer.Take(now);

    return true;
}

// Whether a skipped commit should be composed after all: a viewer has appeared, or the guest has stopped drawing.
static bool SkippedCommitWanted()
{
    const Types::U64 now = MonotonicNanos();
    std::lock_guard<std::mutex> lock(gHeaderMutex);

    if (FrameRequested()) return true;
    if (!(RgbaDemanded(now) || ShmFb::IsNv12Demanded(ShmFb::Ext(gSegment.header), now)) || !gPacer.Resting(now)) return false;

    gPacer.Take(now);

    return true;
}

// For a picture of a screen that stands still, which no commit announces.
static bool TakeTurn()
{
    const Types::U64 now = MonotonicNanos();
    std::lock_guard<std::mutex> lock(gHeaderMutex);

    if (!gPacer.Due(now)) return false;

    gPacer.Take(now);

    return true;
}

static void NoteCommit(bool skipped)
{
    // Mdss has already remembered the skipped transfer, so whoever sees the flag can compose it.
    if (skipped) gSkippedPixels.store(true);

    std::lock_guard<std::mutex> lock(gHeaderMutex);

    if (gSegment.header) ShmFb::NoteCommit(gSegment.header, skipped);
}

static Types::U64 RequestedFrame()
{
    std::lock_guard<std::mutex> lock(gHeaderMutex);

    return gSegment.header ? gSegment.header->demandRequestSeq.load(std::memory_order_acquire) : gServedRequestSeq.load();
}

static void SetOpaque(Types::U8* rgba, Types::U64 bytes)
{
    for (Types::U64 offset = 3; offset < bytes; offset += SHMFB_BYTES_PER_PIXEL) rgba[offset] = 0xFFu;
}

static void CountCapture(Types::U64 start)
{
    const Types::U64 nanos = Clock::HostNanos() - start;

    ++gCaptureCount;
    gCaptureNanos += nanos;
    if (nanos > gCaptureMaxNanos) gCaptureMaxNanos = nanos;
}

// Mdss::PictureSink: what the GPU should make of the next commit.
static Mdss::PictureRequest WantedPicture()
{
    const Types::U64 now = MonotonicNanos();
    std::lock_guard<std::mutex> lock(gHeaderMutex);
    Mdss::PictureRequest request = {};

    request.rgba = RgbaDemanded(now) || FrameRequested();
    RequestNv12(now, request);

    return request;
}

// Mdss::PictureSink: copies a finished picture from the GPU's buffer into the ring.
static void PublishPicture(const Mdss::Picture& picture)
{
    const Types::U64 start = Clock::HostNanos();

    {
        std::lock_guard<std::mutex> lock(gFrameMutex);

        if (!EnsureSegment(Mdss::PanelWidth(), Mdss::PanelHeight())) return;

        ShmFb::Header* header = gSegment.header;
        ShmFbExt* ext = ShmFb::Ext(header);
        const Mdss::PictureRequest& request = picture.request;

        // The encoder's picture first: it is small, and somebody is waiting to compress it.
        if (picture.nv12 && ShmFbNv12Bytes(request.nv12Width, request.nv12Height) <= ext->nv12SlotBytes)
        {
            const Types::U32 slot = ShmFb::NextNv12Slot(ext);

            std::memcpy(ShmFb::Nv12Pixels(header, ext, slot), picture.nv12, ShmFbNv12Bytes(request.nv12Width, request.nv12Height));
            ShmFb::PublishNv12(ext, slot, request.nv12Width, request.nv12Height, request.nv12RequestHeight, MonotonicNanos(), picture.commitCount);
            gNv12Sequence.store(picture.sequence);
        }

        if (picture.rgba)
        {
            const Types::U32 slot = ShmFb::NextSlot(header);
            Types::U8* pixels = ShmFb::SlotPixels(header, slot);

            std::memcpy(pixels, picture.rgba, ShmFbSlotBytes(header->stride, header->height));
            ShmFb::Publish(header, slot, MonotonicNanos(), ShmFbSampleHash(pixels, header->width, header->height, header->stride), 0u);
            gRgbaSequence.store(picture.sequence);
            gRgbaShown = { picture.sequence, picture.commitCount };
        }

        CountCapture(start);
    }

    FrameStats::NoteCapture(false);
    FrameStats::NotePresent(picture.commitCount);
}

static constexpr Mdss::PictureSink PICTURE_SINK = { WantedPicture, PublishPicture, []() { gSkippedPixels.store(true); },
                                                    []() { gRgbaAsked.store(true); } };

// Whoever composes, there are NV12 pictures from the first picture on: what the GPU does not convert, CatchUpNv12 or PublishSource does.
static void OfferNv12(bool fromSource)
{
    std::lock_guard<std::mutex> lock(gHeaderMutex);
    ShmFbExt* ext = gSegment.header ? ShmFb::Ext(gSegment.header) : nullptr;

    if (!ext) return;

    const bool available = (fromSource ? gSegment.header->frameSeq.load(std::memory_order_relaxed) : Mdss::ComposedSequence()) != 0u;

    ext->available.store(available ? 1u : 0u);
}

// Caller holds gFrameMutex. Whether the NV12 picture in the ring has the size that `request` asks for.
static bool Nv12Answers(const ShmFbExt* ext, const Mdss::PictureRequest& request)
{
    return ext->nv12Seq.load() != 0u && ext->nv12RequestHeight.load() == request.nv12RequestHeight &&
           ext->nv12Width.load() == request.nv12Width && ext->nv12Height.load() == request.nv12Height;
}

// Caller holds gFrameMutex. Converts a picture of the ring's size on the CPU and publishes it, unless it is the one the encoder already
// has: a new nv12Seq is all an encoder goes by. The sampled hash would miss small changes, and these are a tenth of the bytes.
static void ConvertNv12(Types::U32 format, const Types::U8* pixels, Types::U32 stride, const Mdss::PictureRequest& request, Types::U64 commit)
{
    ShmFb::Header* header = gSegment.header;
    ShmFbExt* ext = ShmFb::Ext(header);
    const Types::U64 bytes = ShmFbNv12Bytes(request.nv12Width, request.nv12Height);

    if (bytes > ext->nv12SlotBytes) return;

    const Types::U32 slot = ShmFb::NextNv12Slot(ext);
    Types::U8* nv12 = ShmFb::Nv12Pixels(header, ext, slot);

    ShmFbConvertNv12From(format, pixels, stride, header->width, header->height, request.nv12Width, request.nv12Height, nv12);

    if (Nv12Answers(ext, request) && std::memcmp(nv12, ShmFb::Nv12Pixels(header, ext, ext->nv12Slot.load()), bytes) == 0) return;

    ShmFb::PublishNv12(ext, slot, request.nv12Width, request.nv12Height, request.nv12RequestHeight, MonotonicNanos(), commit);
}

// Reads what the panel shows; `composition` and `sequence` say what that is, if Mdss knows.
static bool ReadScreen(Mdss::Composition& composition, Types::U8* pixels, Types::U64 bytes, Types::U64& sequence)
{
    Mdss::Composition shown = {};
    Scanout::Report report = {};
    Types::U64 read = 0;
    Types::Status status = Mdss::ReadComposed(shown, pixels, bytes, report, read);

    if (status == Types::Status::NotFound || status == Types::Status::InvalidArgument) status = Mdss::ReadDisplay(composition, pixels, bytes, report);
    else
    {
        composition = shown;
        sequence = read;
    }

    return status == Types::Status::Ok || status == Types::Status::Unsupported || status == Types::Status::Unmapped;
}

// Caller holds gFrameMutex. Whether an encoder has no picture of `sequence` yet, and what it asks for.
static bool Nv12Missing(Types::U64 sequence, Mdss::PictureRequest& request)
{
    {
        const Types::U64 now = MonotonicNanos();
        std::lock_guard<std::mutex> lock(gHeaderMutex);

        RequestNv12(now, request);
    }

    return request.nv12Width != 0u && !(gNv12Sequence.load() >= sequence && Nv12Answers(ShmFb::Ext(gSegment.header), request));
}

// Converts what the panel shows for an encoder that has no picture of it yet: it has just arrived, or the CPU composed this commit.
static void CatchUpNv12(Types::U64 sequence)
{
    static std::vector<Types::U8> pixels;
    std::lock_guard<std::mutex> lock(gFrameMutex);
    Mdss::PictureRequest request = {};

    if (!Nv12Missing(sequence, request)) return;
    if (gSegment.header->width != Mdss::PanelWidth() || gSegment.header->height != Mdss::PanelHeight()) return;

    // The ring has this picture already, for an RGBA viewer.
    if (sequence != 0u && gRgbaShown.sequence >= sequence)
    {
        ConvertNv12(gSegment.header->format, ShmFb::SlotPixels(gSegment.header, gSegment.header->activeSlot.load()), gSegment.header->stride,
                    request, gRgbaShown.commit);
        gNv12Sequence.store(gRgbaShown.sequence);
        return;
    }

    const Types::U64 start = Clock::HostNanos();
    Mdss::Composition shown = {};
    Types::U64 read = sequence;

    gNv12Sequence.store(sequence);
    Mdss::DisplayComposition(shown);
    pixels.resize(Mdss::PanelBytes());

    if (!ReadScreen(shown, pixels.data(), pixels.size(), read)) return;

    ConvertNv12(gSegment.header->format, pixels.data(), gSegment.header->stride, request, shown.commitCount);
    // The panel keeps an older picture when a commit could not be composed. Reading it again and again would not change that.
    gNv12Sequence.store(std::max(sequence, read));
    CountCapture(start);
    FrameStats::NoteCapture(read < sequence);
    FrameStats::NotePresent(shown.commitCount);
}

static void ComposeFrame(const Mdss::Composition& composition, Types::U64 sequence)
{
    const Types::U64 bytes = Scanout::FrameBytes(composition);

    if (bytes == 0) return;

    const Types::U64 captureStart = Clock::HostNanos();
    Mdss::Composition shown = composition;

    {
        std::lock_guard<std::mutex> lock(gFrameMutex);

        if (!EnsureSegment(composition.width, composition.height)) return;

        gRgbaSequence.store(sequence);

        // Compose straight into the ring; the slot stays invisible to readers until Publish.
        const Types::U32 slot = ShmFb::NextSlot(gSegment.header);
        Types::U8* pixels = ShmFb::SlotPixels(gSegment.header, slot);
        const Types::U64 wanted = sequence;
        Mdss::PictureRequest request = {};

        if (!ReadScreen(shown, pixels, bytes, sequence)) return;

        // The encoder's picture first, as in PublishPicture.
        if (Nv12Missing(wanted, request))
        {
            ConvertNv12(gSegment.header->format, pixels, gSegment.header->stride, request, shown.commitCount);
            gNv12Sequence.store(std::max(wanted, sequence));
        }

        SetOpaque(pixels, bytes);
        ShmFb::Publish(gSegment.header, slot, MonotonicNanos(),
                       ShmFbSampleHash(pixels, composition.width, composition.height, gSegment.header->stride), 0u);
        // As in CatchUpNv12: after a commit that could not be composed, the older picture is not read and published again on every turn.
        gRgbaSequence.store(std::max(wanted, sequence));
        gRgbaShown = { sequence, shown.commitCount };
        CountCapture(captureStart);
    }

    FrameStats::NoteCapture(shown.commitCount < composition.commitCount);
    FrameStats::NotePresent(shown.commitCount);
}

// ARGB8888 words are B G R A bytes in memory.
static const Types::U8* PictureBytes(const std::vector<Types::U32>& picture)
{
    return reinterpret_cast<const Types::U8*>(picture.data());
}

static void ToRgba(const std::vector<Types::U32>& picture, Types::U8* pixels)
{
    ShmFbBgraToRgba(PictureBytes(picture), picture.size(), pixels);
}

// Caller holds gFrameMutex. What viewers want of this commit of a DisplayOut::Source and the ring does not have. The first picture is
// always wanted. Numbers are only compared for equality, because a rewind turns the counter back.
static Mdss::PictureRequest MissingPictures(Types::U64 commits)
{
    const Types::U64 now = MonotonicNanos();
    std::lock_guard<std::mutex> lock(gHeaderMutex);
    Mdss::PictureRequest missing = {};

    if (!gSegment.header) return missing;

    missing.rgba = gSegment.header->frameSeq.load(std::memory_order_relaxed) == 0u || (RgbaDemanded(now) && gRgbaShown.commit != commits);
    RequestNv12(now, missing);

    if (missing.nv12Width != 0u && gNv12Commit == commits && Nv12Answers(ShmFb::Ext(gSegment.header), missing)) missing.nv12Width = 0u;

    return missing;
}

// Whether somebody lacks a picture of a screen that stands still: an encoder has come, or an RGBA viewer after one, or the last commit
// could not be composed.
static bool ViewerBehind(Types::U64 commits)
{
    std::lock_guard<std::mutex> lock(gFrameMutex);

    if (!gSegment.header) return false;
    // The first picture is due without a viewer, but only a viewer is worth more than one attempt for each commit.
    if (gSegment.header->frameSeq.load() == 0u) return commits != 0u && HostDisplay::Watched();

    const Mdss::PictureRequest missing = MissingPictures(commits);

    return missing.rgba || missing.nv12Width != 0u;
}

// Frames of a display controller other than the MDSS, drawn on demand like the MDSS's. Nothing announces its commits, so this returns how
// long to wait before looking again.
static Types::U64 PublishSource(const DisplayOut::Source& source)
{
    static Types::U64 seen = 0;
    static std::vector<Types::U32> picture;

    // Read before composing: a request that arrives later may want a later commit.
    const Types::U64 request = RequestedFrame();
    // a reader without write access may only read the header, so they ask through the control socket (compose-now) instead.
    const bool asked = gRgbaAsked.exchange(false);
    const bool requested = asked || request != gServedRequestSeq.load();
    const Types::U64 commits = source.commits();
    const bool pending = commits != seen || gSkippedPixels.load();

    if (commits < seen) // a rewind turned the counter back; its picture is new
    {
        std::lock_guard<std::mutex> lock(gFrameMutex);

        seen = commits - std::min<Types::U64>(commits, 1u);
        ForgetPictures();
    }

    const bool wanted = requested || (pending ? !gLazy || CommitWanted() : ViewerBehind(commits) && TakeTurn());

    for (; seen != commits; ++seen) NoteCommit(!wanted);
    // An unwatched phone is not worth more wakeups.
    if (!wanted) return HostDisplay::Watched() ? SOURCE_WAIT_NANOS : COMPOSITOR_WAIT_NANOS;

    Types::U32 width = 0;
    Types::U32 height = 0;

    gSkippedPixels.store(false);
    if (!source.compose(picture, width, height))
    {
        if (asked) gRgbaAsked.store(true); // for the first picture there is
        return COMPOSITOR_WAIT_NANOS;
    }

    std::lock_guard<std::mutex> lock(gFrameMutex);

    gServedRequestSeq.store(request); // before EnsureSegment: the requests of a new segment start at 0 again
    if (!EnsureSegment(width, height)) return COMPOSITOR_WAIT_NANOS;

    // Only now: a new segment has neither pictures nor leases. A one-shot request gets a new frameSeq even if nothing has changed.
    Mdss::PictureRequest missing = MissingPictures(commits);

    missing.rgba = missing.rgba || requested;

    // The encoder's picture first, as in PublishPicture, and without a detour over RGBA.
    if (missing.nv12Width != 0u)
    {
        ConvertNv12(SHMFB_FORMAT_BGRA8888, PictureBytes(picture), width * SHMFB_BYTES_PER_PIXEL, missing, commits);
        gNv12Commit = commits;
    }

    if (missing.rgba)
    {
        const Types::U32 slot = ShmFb::NextSlot(gSegment.header);
        Types::U8* pixels = ShmFb::SlotPixels(gSegment.header, slot);

        ToRgba(picture, pixels);
        ShmFb::Publish(gSegment.header, slot, MonotonicNanos(), ShmFbSampleHash(pixels, width, height, gSegment.header->stride), 0u);
        gRgbaShown = { 0u, commits };
    }

    return 0u; // the next commit may be there already
}

static void CompositorLoop()
{
    pthread_setname_np(pthread_self(), "display-shm");

    Types::U64 seen = 0;
    Types::U64 wait = COMPOSITOR_WAIT_NANOS;

    while (!gCompositorStop.load())
    {
        Types::U64 sequence = Mdss::WaitComposed(seen, wait);

        if (!ResetGate::TryEnter())
        {
            std::this_thread::sleep_for(GATE_CLOSED_WAIT);
            continue;
        }

        if (const DisplayOut::Source source = DisplayOut::CurrentSource(); source.commits != nullptr)
        {
            wait = PublishSource(source);
            OfferNv12(true);
            seen = sequence; // else a restored composedSequence ends every wait at once
            ResetGate::Leave();
            continue;
        }

        wait = COMPOSITOR_WAIT_NANOS;

        if (sequence < seen) // the guest has rebooted, and the MDSS counts from 0 again
        {
            std::lock_guard<std::mutex> lock(gFrameMutex);

            ForgetPictures();
        }

        OfferNv12(false);

        Mdss::Composition composition = {};
        bool compose = false;
        // Read before composing: a request that arrives later may want a later commit.
        const Types::U64 request = RequestedFrame();
        const bool requested = request != gServedRequestSeq.load();

        // A reader appeared after commits were skipped. While it stays, new commits are composed as they arrive.
        if (requested || (gSkippedPixels.load() && SkippedCommitWanted()))
        {
            gSkippedPixels.store(false);
            if (!Mdss::ComposeNow(false)) gSkippedPixels.store(true);
            sequence = Mdss::ComposedSequence();
        }

        {
            std::lock_guard<std::mutex> lock(gJobMutex);

            if (gJobPending)
            {
                composition = gJob;
                gJobPending = false;
                compose = true;
            }
        }

        bool rgbaWanted = false;

        {
            std::lock_guard<std::mutex> lock(gHeaderMutex);

            rgbaWanted = RgbaDemanded(MonotonicNanos());
        }

        if (gRgbaAsked.exchange(false)) rgbaWanted = true;

        // A request is answered with a new frameSeq even when the picture has not changed.
        seen = sequence;

        if (requested || (rgbaWanted && gRgbaSequence.load() < sequence))
        {
            Mdss::DisplayComposition(composition);
            compose = true;
        }

        if (compose && !gCompositorStop.load()) ComposeFrame(composition, sequence);
        CatchUpNv12(sequence);
        if (requested) gServedRequestSeq.store(request);
        ResetGate::Leave();
    }
}

static Types::U64 ComposeInterval()
{
    const char* setting = std::getenv("DM2Q_COMPOSE_MAX_FPS");

    if (!setting || setting[0] == '\0') return Mdss::ComposePacer::DEFAULT_INTERVAL_NANOS;

    const unsigned long rate = std::strtoul(setting, nullptr, 10);

    return rate != 0u ? 1000000000ull / rate : 0u;
}

bool HostDisplay::Available() { return true; }
bool HostDisplay::Active() { return gActive.load(); }

bool HostDisplay::Start()
{
    if (Active()) return true;

    const char* lazy = std::getenv("DM2Q_LAZY_SCANOUT");

    gLazy = !lazy || std::strcmp(lazy, "0") != 0;
    gSkippedPixels.store(false);
    gPacer = { ComposeInterval(), 0u };
    gSegmentName = SegmentName();

    {
        // Create the ring up front so readers can attach before the panel lights up (frameSeq stays 0).
        std::lock_guard<std::mutex> lock(gFrameMutex);

        if (!EnsureSegment(Mdss::PanelWidth(), Mdss::PanelHeight())) return false;
    }

    gRgbaAsked.store(false);
    Mdss::SetPictureSink(&PICTURE_SINK);
    Mdss::SetScanoutDemandProbe(gLazy ? CommitWanted : nullptr, NoteCommit);
    gJobPending = false;
    gCompositorStop.store(false);
    gCompositor = std::thread(CompositorLoop);
    gActive.store(true);

    return true;
}

// Called from the vCPU slice hook. Only needed until the panel engine composes frames by itself.
bool HostDisplay::Capture()
{
    if (!Active() || Mdss::ComposedSequence() != 0u) return true;

    const Types::U64 now = Clock::GuestNanos();

    if (now - gLastCapture < CAPTURE_INTERVAL_NANOS || Mdss::CommitCount() == gCommit) return true;
    if (gLazy && !ScanoutDemanded()) return true;

    gLastCapture = now;

    Mdss::Composition composition = {};

    Mdss::DisplayComposition(composition);
    if (Scanout::FrameBytes(composition) == 0) return true;
    gCommit = composition.commitCount;

    std::lock_guard<std::mutex> lock(gJobMutex);

    gJob = composition;
    gJobPending = true;

    return true;
}

void HostDisplay::SetSnapshotPath(const char* path)
{
    std::lock_guard<std::mutex> lock(gSnapshotMutex);

    gSnapshotPath = path ? path : "";
}

// Also called from the SIGUSR1 handler, so it may only touch the atomic; Run() polls it.
void HostDisplay::RequestSnapshot()
{
    gSnapshotRequested.store(true);
}

// Writes a temporary file and renames it: clients wait for the path to appear and read it at once.
static bool WritePng(const std::string& path, const Types::U8* rgba, Types::U32 width, Types::U32 height)
{
#ifdef DM2Q_HAVE_PNG
    const std::string partial = path + ".partial";
    png_image image = {};

    image.version = PNG_IMAGE_VERSION;
    image.width = width;
    image.height = height;
    image.format = PNG_FORMAT_RGBA;
    image.flags = PNG_IMAGE_FLAG_FAST;

    if (png_image_write_to_file(&image, partial.c_str(), 0, rgba, 0, nullptr) != 0 && std::rename(partial.c_str(), path.c_str()) == 0)
        return true;

    std::remove(partial.c_str());

    return false;
#else
    // The built-in encoder stores the pixels uncompressed, and also renames into place.
    return Types::IsOk(Png::WriteRgba(path.c_str(), rgba, width, height));
#endif
}

static void SaveSnapshot()
{
    if (!gSnapshotRequested.exchange(false)) return;

    std::string path;

    {
        std::lock_guard<std::mutex> lock(gSnapshotMutex);

        path = gSnapshotPath;
    }

    if (path.empty()) return;

    std::vector<Types::U8> pixels;
    Types::U32 width = 0;
    Types::U32 height = 0;

    if (const DisplayOut::Source source = DisplayOut::CurrentSource(); source.commits != nullptr)
    {
        std::vector<Types::U32> picture;

        ResetGate::Enter();
        const bool composed = source.compose(picture, width, height);
        ResetGate::Leave();

        if (composed)
        {
            pixels.resize(picture.size() * SHMFB_BYTES_PER_PIXEL);
            ToRgba(picture, pixels.data());
        }
    }
    else
    {
        // The ring can be behind the panel, and with lazy scanout the panel can be behind the guest.
        ResetGate::Enter();
        Mdss::ComposeNow(false);

        Mdss::Composition shown = {};
        Scanout::Report report = {};
        Types::U64 sequence = 0;

        pixels.resize(Mdss::PanelBytes());

        const Types::Status status = Mdss::ReadComposed(shown, pixels.data(), pixels.size(), report, sequence);

        ResetGate::Leave();

        if (status == Types::Status::Ok || status == Types::Status::Unsupported || status == Types::Status::Unmapped)
        {
            width = Mdss::PanelWidth();
            height = Mdss::PanelHeight();
            SetOpaque(pixels.data(), pixels.size());
        }
        else pixels.clear();
    }

    if (pixels.empty())
    {
        std::lock_guard<std::mutex> lock(gFrameMutex);
        ShmFb::Frame frame = {};

        if (gSegment.header && ShmFb::ReadFrame(gSegment.header, frame))
        {
            const Types::U8* source = ShmFb::SlotPixels(gSegment.header, frame.slot);

            width = gSegment.header->width;
            height = gSegment.header->height;
            pixels.assign(source, source + ShmFbSlotBytes(gSegment.header->stride, height));
        }
    }

    if (pixels.empty())
        std::fprintf(stderr, "dm2q-emu: no frame has been displayed yet, snapshot %s skipped\n", path.c_str());
    else if (!WritePng(path, pixels.data(), width, height))
        std::fprintf(stderr, "dm2q-emu: window snapshot %s could not be written\n", path.c_str());
}

Machine::RunResult HostDisplay::Run(Types::U64 budget)
{
    if (!Active()) return Machine::RunSystem(budget);

    Machine::RunResult result = {};
    std::mutex mutex;
    std::condition_variable finished;
    bool done = false;

    // RunSystem returns once the slice hook or Hvf::RequestStop() ends the machine.
    std::thread worker([&] {
        const Machine::RunResult outcome = Machine::RunSystem(budget);
        std::lock_guard<std::mutex> lock(mutex);

        result = outcome;
        done = true;
        finished.notify_one();
    });

    {
        std::unique_lock<std::mutex> lock(mutex);

        while (!finished.wait_for(lock, SNAPSHOT_POLL, [&] { return done; }))
        {
            lock.unlock();
            SaveSnapshot();
            lock.lock();
        }
    }

    worker.join();
    SaveSnapshot();

    return result;
}

void HostDisplay::Stop()
{
    Mdss::SetScanoutDemandProbe(nullptr, nullptr);
    Mdss::SetPictureSink(nullptr);

    if (gCompositor.joinable())
    {
        gCompositorStop.store(true);
        gCompositor.join();
    }

    gActive.store(false);

    if (gCaptureCount)
        std::fprintf(stderr, "display: %llu captures, %llu ms total, %llu ms average, %llu ms max\n",
                     static_cast<unsigned long long>(gCaptureCount), static_cast<unsigned long long>(gCaptureNanos / 1000000),
                     static_cast<unsigned long long>(gCaptureNanos / gCaptureCount / 1000000),
                     static_cast<unsigned long long>(gCaptureMaxNanos / 1000000));

    std::lock_guard<std::mutex> lock(gFrameMutex);

    CloseSegment();
    gCommit = gLastCapture = 0;
}
