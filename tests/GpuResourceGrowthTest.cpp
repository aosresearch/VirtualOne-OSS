// Renders hundreds of small frames whose surfaces and textures keep moving through guest memory, as an app's do, and counts the Vulkan
// objects that stay behind. Counts are exact, so this needs no RSS and no tolerance for noise.
//
// Exit code 77: there is no Vulkan device that can run the backend.
#include "../tools/linux/VulkanCounts.hpp"
#include "../src/Platform/GpuVulkan.cpp"

static constexpr int SKIPPED = 77;
static constexpr U64 GUEST_BASE = 0x100000000ull;
// Small enough that a mirror of every page exists after the first few frames.
static constexpr U64 GUEST_BYTES = 8ull * MIB;
static constexpr U32 SIDE = 128u;
static constexpr U32 FRAMES = 200u;
static constexpr U64 SURFACE_BYTES = static_cast<U64>(SIDE) * SIDE * 4u;

static U8* guest;
static U32 failures;
static std::unordered_map<VkImage, U64> lastUse; // the last ticket that uses a texture

static U8* GuestPage(void*, U64 page, bool)
{
    return page >= GUEST_BASE && page < GUEST_BASE + GUEST_BYTES ? guest + (page - GUEST_BASE) : nullptr;
}

static void Expect(bool holds, const char* what, long long got, long long limit)
{
    std::printf("%s %s: %lld, limit %lld\n", holds ? "ok  " : "FAIL", what, got, limit);
    failures += holds ? 0u : 1u;
}

static bool OpenSurface(U64 address, Surface::View& view)
{
    Surface::Desc desc = {};

    desc.address = address;
    desc.pitch = SIDE * 4u;
    desc.width = SIDE;
    desc.height = SIDE;
    desc.format = Surface::FMT6_8_8_8_8_UNORM;
    desc.tileMode = Surface::TILE6_LINEAR;
    desc.samples = 1u;
    desc.bank = Surface::A740_BANK_CONFIG;

    return Types::IsOk(Surface::Open(desc, Surface::PhysicalAccess(), view));
}

// A fill, a copy, and a texture that no other frame uses, all at addresses of their own.
static bool Frame(const GpuMemory::Space& space, U32 number, bool wait)
{
    const U64 slots = GUEST_BYTES / SURFACE_BYTES;
    Surface::View first = {};
    Surface::View second = {};

    if (!OpenSurface(GUEST_BASE + (number * 2ull % slots) * SURFACE_BYTES, first) ||
        !OpenSurface(GUEST_BASE + ((number * 2ull + 1u) % slots) * SURFACE_BYTES, second))
    {
        return false;
    }

    if (!GpuMetal::Fill(space, first, 0u, 0u, SIDE, SIDE, reinterpret_cast<const U8*>(&number), 0xFu)) return false;
    if (!GpuMetal::Copy(space, first, 0u, 0u, second, 0u, 0u, SIDE, SIDE, 1u, 1u, GpuMetalMsl::COPY_DUPLICATE)) return false;

    const ImageShape shape = { VK_FORMAT_R8G8B8A8_UNORM, SIDE, SIDE, 1u, 1u, false, false, false };
    NativeTexture* const texture = NativeEntry(Mix(HASH_SEED, number), shape, SURFACE_BYTES, number);
    Slice staging = {};

    if (texture == nullptr || !ArenaAllocate(stagingArena, SURFACE_BYTES, NATIVE_COPY_ALIGNMENT, staging)) return false;

    std::memset(staging.mapped, static_cast<int>(number), SURFACE_BYTES);
    EncodeNativeCopies(staging.buffer, staging.offset, texture->image, { NativeCopy{ 0u, SIDE, SIDE, SIDE, 0u, 0u } });
    lastUse[texture->image.handle] = CurrentTicket();

    const U64 ticket = GpuMetal::Submit();

    if (wait) GpuMetal::WaitForTicket(ticket);

    return !deviceLost;
}

static bool RetiredInTime()
{
    return std::all_of(retired.begin(), retired.end(), [](const Retired& entry) {
        const auto used = lastUse.find(entry.image.handle);

        return used == lastUse.end() || entry.ticket >= used->second;
    });
}

static bool Draw(const GpuMemory::Space& space, U32& number, U32 count, bool wait)
{
    for (U32 end = number + count; number != end;)
    {
        if (!Frame(space, ++number, wait) || !RetiredInTime())
        {
            std::printf("FAIL frame %u was not drawn, or freed a texture too early\n", number);

            return false;
        }
    }

    GpuMetal::WaitForTicket(nextTicket);
    std::printf("     %s frame %u: %s native_mb=%llu\n", wait ? "one at a time" : "in flight", number, VulkanCounts::Line().c_str(),
                static_cast<unsigned long long>(nativeBytes / MIB));

    return true;
}

// "0" copies surfaces on the GPU, "1" on the CPU, where command buffers also wait for host steps.
int main(int argc, char** argv)
{
    setenv(CPU_COPY_ENV, argc > 1 ? argv[1] : "1", 1);

    const GpuMemory::Space space = { GuestPage, nullptr };

    guest = static_cast<U8*>(std::aligned_alloc(PAGE, GUEST_BYTES));

    if (guest == nullptr) return 1;

    std::memset(guest, 0, GUEST_BYTES);

    if (!GpuMetal::Enabled())
    {
        std::printf("SKIP resource growth: no usable Vulkan device\n");

        return SKIPPED;
    }

    // Another thread sets up the scanout meanwhile. Its objects are there once, so they have to be there before the first count.
    (void)GpuVulkan::ScanoutAvailable();
    Expect(!vk.software || idleCommits == SOFTWARE_IDLE_COMMITS, "Lavapipe drops idle textures by default", static_cast<long long>(idleCommits),
           static_cast<long long>(SOFTWARE_IDLE_COMMITS));

    U32 number = 0u;

    // With a window of 1, what goes was used by a command buffer that may still be running.
    for (const U64 window : { 32u, 1u })
    {
        idleCommits = window;

        for (const bool wait : { true, false })
        {
            long long before[VulkanCounts::KIND_COUNT];

            if (!Draw(space, number, FRAMES, wait)) return 1;

            for (int kind = 0; kind < VulkanCounts::KIND_COUNT; ++kind) before[kind] = VulkanCounts::Live(static_cast<VulkanCounts::Kind>(kind));

            if (!Draw(space, number, FRAMES, wait)) return 1;

            // A scan every eighth of the window, and what the frames in flight and the next one still hold.
            const long long bound = static_cast<long long>(window + window / 8u + maxInFlight + 2u);

            Expect(VulkanCounts::Live(VulkanCounts::Images) <= bound, "live images", VulkanCounts::Live(VulkanCounts::Images), bound);
            Expect(VulkanCounts::Live(VulkanCounts::ImageViews) <= bound, "live image views", VulkanCounts::Live(VulkanCounts::ImageViews), bound);

            // Everything else is a pool that fills once. The mirrors have their own budget, in chunks that are buffers.
            for (const VulkanCounts::Kind kind : { VulkanCounts::Samplers, VulkanCounts::ShaderModules, VulkanCounts::Pipelines,
                                                   VulkanCounts::DescriptorPools, VulkanCounts::DescriptorSets, VulkanCounts::CommandBuffers,
                                                   VulkanCounts::QueryPools, VulkanCounts::MemoryBlocks, VulkanCounts::Buffers })
            {
                // Each of the three arenas takes another chunk the first time that frames overlap, which is up to the scheduler.
                // A leak would add one for each of the FRAMES frames.
                const long long most = before[kind] + (kind == VulkanCounts::Buffers ? 3ll * (maxInFlight + 1u) : 0ll);

                Expect(VulkanCounts::Live(kind) <= most, VulkanCounts::Name(kind), VulkanCounts::Live(kind), most);
            }
        }
    }

    std::printf("%s\n", failures == 0u ? "PASS resource growth" : "FAIL resource growth");

    return failures == 0u ? 0 : 1;
}
