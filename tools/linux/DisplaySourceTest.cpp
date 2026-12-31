// The frame ring with another source than the MDSS, as a reader sees it that may not write to the header. The only way of such a reader
// to ask for a frame is `compose-now` on the control socket, which is Mdss::ComposeNow.
//
// Needs no GPU.

#include "DisplayOut.hpp"
#include "HostDisplay.hpp"
#include "Mdss.hpp"
#include "ShmFb.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static constexpr Types::U32 WIDTH = 64, HEIGHT = 32;
static std::atomic<Types::U64> commits{ 0 };
static std::atomic<Types::U32> colour{ 0 };
static std::atomic<bool> ready{ true };
static int checks = 0, failures = 0;

static void Check(bool passed, const char* what)
{
    ++checks;
    if (passed) return;
    ++failures;
    std::printf("FAILED: %s\n", what);
}

static bool Compose(std::vector<Types::U32>& pixels, Types::U32& width, Types::U32& height)
{
    if (!ready) return false;
    width = WIDTH;
    height = HEIGHT;
    pixels.assign(WIDTH * HEIGHT, 0xFF000000u | colour);
    return true;
}

static void Draw(Types::U32 rgb)
{
    colour = rgb;
    ++commits;
}

// A reader waits this long for a frame.
static bool WaitFor(const ShmFb::Header* header, Types::U64 sequence, int milliseconds = 250)
{
    const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(milliseconds);
    while (header->frameSeq.load() < sequence)
    {
        if (std::chrono::steady_clock::now() >= end) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

static bool Shows(const ShmFb::Header* header, Types::U32 rgb)
{
    const auto* pixels = reinterpret_cast<const Types::U8*>(header) + header->headerBytes +
                         ShmFbSlotBytes(header->stride, header->height) * header->activeSlot.load();
    return pixels[0] == ((rgb >> 16) & 0xFF) && pixels[1] == ((rgb >> 8) & 0xFF) && pixels[2] == (rgb & 0xFF) && pixels[3] == 0xFF;
}

static const ShmFb::Header* Attach(const std::string& name)
{
    // The ring is replaced when the first picture has another size than the MDSS's panel.
    for (int attempt = 0; attempt < 2000; ++attempt, std::this_thread::sleep_for(std::chrono::milliseconds(1)))
    {
        const int descriptor = shm_open(name.c_str(), O_RDONLY | O_CLOEXEC, 0);
        struct stat status = {};
        if (descriptor < 0) continue;
        void* memory = fstat(descriptor, &status) == 0 && status.st_size > 0
            ? mmap(nullptr, static_cast<size_t>(status.st_size), PROT_READ, MAP_SHARED, descriptor, 0) : MAP_FAILED;
        close(descriptor);
        if (memory == MAP_FAILED) continue;
        const auto* header = static_cast<const ShmFb::Header*>(memory);
        if (ShmFb::Valid(header, static_cast<Types::U64>(status.st_size)) && header->width == WIDTH && header->frameSeq.load() >= 2u) return header;
        munmap(memory, static_cast<size_t>(status.st_size));
    }
    return nullptr;
}

int main()
{
    const std::string name = "/dm2q-source-test-" + std::to_string(getpid());
    setenv("DM2Q_FB_SHM", name.c_str(), 1);
    unsetenv("DM2Q_LAZY_SCANOUT");

    commits = 5000; // as after a restore
    colour = 0x112233;
    DisplayOut::SetSource({ [] { return commits.load(); }, Compose });
    Check(HostDisplay::Start(), "the display starts");

    const ShmFb::Header* header = Attach(name);
    Check(header != nullptr, "the first frame is published without being asked for");
    if (header != nullptr)
    {
        Check(header->frameSeq.load() == 2u && Shows(header, 0x112233), "the first frame is the restored one");

        Draw(0x445566);
        Check(!WaitFor(header, 4, 100), "a frame that nobody asked for is not composed");

        Check(Mdss::ComposeNow(), "compose-now is accepted");
        Check(WaitFor(header, 4) && Shows(header, 0x445566), "compose-now publishes the current frame");

        Check(Mdss::ComposeNow() && WaitFor(header, 6), "compose-now is answered with a new sequence when nothing has changed");
        Check(!WaitFor(header, 8, 100), "one request gives one frame");

        for (Types::U32 step = 1; step <= 20; ++step)
        {
            const Types::U64 before = header->frameSeq.load();
            Draw(step);
            Check(Mdss::ComposeNow() && WaitFor(header, before + 2) && Shows(header, step), "every request shows the newest frame");
        }

        commits = 10; // a rewind turns the counter back
        colour = 0x778899;
        const Types::U64 before = header->frameSeq.load();
        Check(Mdss::ComposeNow() && WaitFor(header, before + 2) && Shows(header, 0x778899), "compose-now works after a rewind");

        const Types::U64 failed = header->frameSeq.load();
        ready = false;
        Mdss::ComposeNow();
        Check(!WaitFor(header, failed + 2, 50), "there is nothing to publish yet");
        ready = true;
        Check(WaitFor(header, failed + 2), "a request is kept until there is a picture");
    }

    HostDisplay::Stop();
    std::printf("%d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
