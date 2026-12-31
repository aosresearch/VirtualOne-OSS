// The CPU's copy and fill against the formulas they stand in for: offsets and whole surfaces against Surface.cpp, which was written
// separately, and the fast paths against the texel-by-texel port of the kernels, over random layouts with holes in them.
// CopyKernelTest.cpp runs the kernels themselves.
// Also the CPU's NV12 pictures and channel swap in ShmFb.hpp: the NEON code against the scalar code, byte for byte.
#include "../src/Platform/GpuCpuCopy.cpp"
#include "Log.hpp"
#include "Memory.hpp"
#include "ShmFb.hpp"
#include "Surface.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

using Types::I16;
using Types::I32;

// Surface.cpp only needs these for guest RAM, which this test does not use.
bool Log::IsEnabled(Category, Level) { return false; }
void Log::Emit(Category, Level, const char*, ...) {}
Types::Status Memory::ReadBlock(U64, void*, U64) { std::abort(); }
Types::Status Memory::WriteBlock(U64, const void*, U64) { std::abort(); }

static std::mt19937 dice(740u);
static U64 checks;

static U32 Roll(U32 limit)
{
    return static_cast<U32>(dice() % limit);
}

static void Require(bool condition, const char* what, U32 a = 0u, U32 b = 0u, U32 c = 0u)
{
    ++checks;

    if (condition) return;

    std::fprintf(stderr, "FAIL %s (%u, %u, %u)\n", what, a, b, c);
    std::exit(1);
}

static const U32 FORMATS[5] = { Surface::FMT6_8_UNORM, Surface::FMT6_5_6_5_UNORM, Surface::FMT6_8_8_8_8_UNORM, Surface::FMT6_16_16_16_16_FLOAT,
                                Surface::FMT6_32_32_32_32_FLOAT };

// Guest memory whose pages lie anywhere in `bytes`.
struct GuestPages
{
    std::vector<U8> bytes;
    std::vector<U64> pages;
    std::vector<U32> order;

    explicit GuestPages(U32 count, U32 holes)
        : bytes((count + 1ull) * PAGE), pages(count), order(count)
    {
        U8* const base = reinterpret_cast<U8*>((reinterpret_cast<U64>(bytes.data()) + PAGE - 1u) & ~(PAGE - 1u));

        for (U32 index = 0; index < count; ++index) order[index] = index;

        std::shuffle(order.begin(), order.end(), dice);

        for (U32 index = 0; index < count; ++index)
            pages[index] = holes != 0u && Roll(holes) == 0u ? 0u : reinterpret_cast<U64>(base + order[index] * PAGE);

        for (U8& byte : bytes) byte = static_cast<U8>(dice());
    }
};

static SurfaceLayout Tiled(U32 bytes, U32 macrotiles, U32 pageIndex, U32 pageCount)
{
    SurfaceLayout layout = {};

    layout.pageIndex = pageIndex;
    layout.pageCount = pageCount;
    layout.bytesPerPixel = bytes;
    layout.tiled = 1u;
    layout.blockHeight = bytes == 1u ? 8u : 4u;
    layout.blockWidth = BLOCK_BYTES / layout.blockHeight / bytes;
    layout.macrotileStride = macrotiles;
    layout.pitch = macrotiles * 4u * layout.blockWidth * bytes;
    layout.eightChannel = Roll(4u) != 0u ? 1u : 0u;
    layout.bankMask = Roll(2u) != 0u ? 4u * Roll(4u) : 0u;
    layout.bankShift = 13u;

    return layout;
}

static SurfaceLayout Linear(U32 bytes, U32 pitch, U32 pageIndex, U32 pageCount)
{
    SurfaceLayout layout = {};

    layout.pageIndex = pageIndex;
    layout.pageCount = pageCount;
    layout.bytesPerPixel = bytes;
    layout.pitch = pitch;
    layout.blockWidth = layout.blockHeight = 1u;

    return layout;
}

static void Offsets()
{
    for (const U32 format : FORMATS)
    {
        for (const U32 mode : { Surface::TILE6_LINEAR, Surface::TILE6_3 })
        {
            for (const U32 width : { 64u, 1088u, 1440u })
            {
                Surface::Desc desc = {};
                Surface::View view = {};
                Surface::HostWindow window = {};
                U32 alignment = 64u;

                if (mode != Surface::TILE6_LINEAR) Require(Types::IsOk(Surface::MinimumTiledPitchAlignment(format, alignment)), "pitch alignment");

                const U32 bytes = Surface::BytesPerPixel(format);

                desc.format = format;
                desc.tileMode = mode;
                desc.width = width;
                desc.height = 150u;
                desc.samples = 1u;
                desc.pitch = (width * bytes + alignment - 1u) / alignment * alignment;
                desc.bank = Surface::A740_BANK_CONFIG;
                desc.address = PAGE;

                const U64 size = static_cast<U64>(desc.pitch) * ((desc.height + 31u) & ~31u);
                std::vector<U8> storage(size + PAGE);

                for (U8& byte : storage) byte = static_cast<U8>(dice());

                U8* const base = reinterpret_cast<U8*>((reinterpret_cast<U64>(storage.data()) + PAGE - 1u) & ~(PAGE - 1u));

                window = { desc.address, base, size };
                Require(Types::IsOk(Surface::Open(desc, Surface::HostWindowAccess(&window), view)), "open", format, mode, width);

                SurfaceLayout layout = {};

                layout.address = desc.address;
                layout.pageBase = desc.address;
                layout.pageCount = static_cast<U32>((size + PAGE - 1u) / PAGE);
                layout.pitch = desc.pitch;
                layout.bytesPerPixel = view.bytesPerPixel;
                layout.tiled = mode != Surface::TILE6_LINEAR ? 1u : 0u;
                layout.blockWidth = view.blockWidth;
                layout.blockHeight = view.blockHeight;
                layout.macrotileStride = view.macrotileStride;
                layout.bankMask = view.bankMask;
                layout.bankShift = view.bankShift;
                layout.eightChannel = desc.bank.macrotile8Channel ? 1u : 0u;
                Require(Regular(layout), "a real surface takes the fast path", format, mode, width);

                for (U32 y = 0; y < desc.height; ++y)
                {
                    for (U32 x = 0; x < desc.width; ++x)
                    {
                        U64 offset = 0u;

                        Require(Types::IsOk(Surface::PixelOffset(desc, x, y, offset)) && offset == GpuCpuCopy::OffsetOf(layout, x, y), "offset", bytes, x, y);
                    }
                }

                // The whole surface to linear rows, and back into an empty one.
                const U32 row = desc.width * bytes;
                std::vector<U8> expected(static_cast<std::size_t>(row) * desc.height);
                std::vector<U8> rows(expected.size() + PAGE);
                std::vector<U64> pages;
                U8* const out = reinterpret_cast<U8*>((reinterpret_cast<U64>(rows.data()) + PAGE - 1u) & ~(PAGE - 1u));

                Require(Types::IsOk(Surface::ReadPixels(view, 0u, 0u, desc.width, desc.height, expected.data(), row)), "read", format, mode, width);

                for (U32 page = 0; page < layout.pageCount; ++page) pages.push_back(reinterpret_cast<U64>(base + page * PAGE));

                CopyParams params = {};

                params.source = layout;
                params.destination = Linear(bytes, row, layout.pageCount, static_cast<U32>((expected.size() + PAGE - 1u) / PAGE));
                params.width = desc.width;
                params.height = desc.height;
                params.sourceSamples = params.destinationSamples = 1u;

                for (U32 page = 0; page < params.destination.pageCount; ++page) pages.push_back(reinterpret_cast<U64>(out + page * PAGE));

                GpuCpuCopy::Copy(params, pages.data());
                Require(std::memcmp(out, expected.data(), expected.size()) == 0, "tiled to linear", format, mode, width);

                std::memset(base, 0, size);
                std::swap(params.source, params.destination);
                GpuCpuCopy::Copy(params, pages.data());

                std::vector<U8> again(expected.size());

                Require(Types::IsOk(Surface::ReadPixels(view, 0u, 0u, desc.width, desc.height, again.data(), row)), "read back", format, mode, width);
                Require(again == expected, "linear to tiled", format, mode, width);
            }
        }
    }
}

template <U32 BYTES>
static void Block()
{
    constexpr U32 HEIGHT = BYTES == 1u ? 8u : 4u;
    U8 block[BLOCK_BYTES];
    U8 linear[2][BLOCK_BYTES];
    U8 tiled[2][BLOCK_BYTES];
    U8* rows[2][8];

    for (U8& byte : block) byte = static_cast<U8>(dice());
    for (U32 side = 0; side < 2u; ++side)
    {
        for (U32 y = 0; y < HEIGHT; ++y) rows[side][y] = linear[side] + y * BLOCK_BYTES / HEIGHT;
    }

    MoveBlock<BYTES, false>(block, rows[0]);
    MoveBlockPortable<BYTES, false>(block, rows[1]);
    Require(std::memcmp(linear[0], linear[1], BLOCK_BYTES) == 0, "block to rows", BYTES);
    MoveBlock<BYTES, true>(tiled[0], rows[0]);
    MoveBlockPortable<BYTES, true>(tiled[1], rows[0]);
    Require(std::memcmp(tiled[0], block, BLOCK_BYTES) == 0 && std::memcmp(tiled[1], block, BLOCK_BYTES) == 0, "rows to block", BYTES);
}

// `columns` is how far the operation reaches. A destination shows no texel twice, because which write would win is undefined.
static SurfaceLayout RandomLayout(U32 bytes, U32 columns, U32 pageIndex, U32 pageCount, bool odd, bool destination)
{
    SurfaceLayout layout = Linear(bytes, columns * bytes + 16u * Roll(8u), pageIndex, pageCount);

    if (Roll(2u) != 0u)
    {
        const U32 column = 4u * (BLOCK_BYTES / (bytes == 1u ? 8u : 4u) / bytes);

        layout = Tiled(bytes, column == 0u ? 1u : (columns + column - 1u) / column + Roll(2u), pageIndex, pageCount);

        // Real surfaces have banks only where the macrotile rows are a multiple of them. Offsets() covers those.
        if (destination) layout.bankMask = 0u;
    }

    layout.pageBase = 0x40000000ull + PAGE * Roll(8u);
    layout.address = layout.pageBase;

    if (!odd) return layout;

    // What no real surface has, but the kernel answers for.
    if (Roll(3u) == 0u) layout.address += Roll(PAGE);
    if (Roll(8u) == 0u) layout.address -= PAGE;
    if (layout.tiled == 0u && Roll(3u) == 0u) layout.pitch = columns * bytes + Roll(50u);
    if (layout.tiled != 0u && !destination && Roll(6u) == 0u) layout.blockHeight = 8u;

    return layout;
}

static void Same(const GuestPages& fast, const GuestPages& slow, const SurfaceLayout& source, const SurfaceLayout& destination, U32 round)
{
    // The two memories have the same page order, so equal bytes everywhere mean equal writes and no stray ones.
    const std::size_t lead = static_cast<std::size_t>(-reinterpret_cast<U64>(fast.bytes.data()) & (PAGE - 1u));
    const std::size_t other = static_cast<std::size_t>(-reinterpret_cast<U64>(slow.bytes.data()) & (PAGE - 1u));

    Require(std::memcmp(fast.bytes.data() + lead, slow.bytes.data() + other, fast.pages.size() * PAGE) == 0, "random operation", round,
            source.bytesPerPixel | (source.tiled << 8), destination.bytesPerPixel | (destination.tiled << 8));
}

static GuestPages Twin(const GuestPages& from)
{
    GuestPages twin = from;
    U8* const base = reinterpret_cast<U8*>((reinterpret_cast<U64>(twin.bytes.data()) + PAGE - 1u) & ~(PAGE - 1u));
    const U8* const old = reinterpret_cast<const U8*>((reinterpret_cast<U64>(from.bytes.data()) + PAGE - 1u) & ~(PAGE - 1u));

    std::memmove(base, old, from.pages.size() * PAGE);

    for (std::size_t index = 0; index < from.pages.size(); ++index)
        twin.pages[index] = from.pages[index] == 0u ? 0u : reinterpret_cast<U64>(base + from.order[index] * PAGE);

    return twin;
}

static void RandomCopies(U32 rounds)
{
    static const U32 SIZES[5] = { 1u, 2u, 4u, 8u, 16u };
    constexpr U32 PAGES = 24u;

    for (U32 round = 0; round < rounds; ++round)
    {
        const bool odd = round % 3u == 0u;
        const GuestPages start(PAGES * 2u, Roll(2u) != 0u ? 6u : 0u);
        GuestPages fast = Twin(start);
        GuestPages slow = Twin(start);
        CopyParams params = {};
        U32 bytes = SIZES[Roll(5u)];

        if (odd && Roll(8u) == 0u) bytes = 3u;

        params.width = 1u + Roll(150u);
        params.height = 1u + Roll(40u);
        params.sourceSamples = params.destinationSamples = 1u;
        params.mode = Roll(3u) | (Roll(3u) == 0u ? GpuMetalMsl::COPY_FLIP_Y : 0u);

        // Half of the copies between tiled surfaces keep the blocks in step.
        params.sourceX = Roll(4u) == 0u ? 0u : Roll(80u);
        params.sourceY = Roll(4u) == 0u ? 0u : Roll(20u);
        params.destinationX = Roll(2u) != 0u ? params.sourceX : Roll(80u);
        params.destinationY = Roll(2u) != 0u ? params.sourceY : Roll(20u);

        const bool samples = Roll(4u) == 0u;
        const bool wide = samples && Roll(2u) != 0u;

        if (samples) params.sourceSamples = 1u << Roll(3u);
        if (samples && !wide) params.destinationSamples = 1u << Roll(3u);

        // A wide pixel holds all its samples.
        params.source = wide ? Linear(bytes * params.sourceSamples, 1024u * bytes, 0u, PAGES)
                             : RandomLayout(bytes, (params.sourceX + params.width) * params.sourceSamples, 0u, PAGES, odd, false);
        params.destination = RandomLayout(bytes, (params.destinationX + params.width) * params.destinationSamples, PAGES, PAGES, odd, true);

        GpuCpuCopy::Copy(params, fast.pages.data());
        GpuCpuCopy::CopyTexels(params, slow.pages.data());
        Same(fast, slow, params.source, params.destination, round);

        // A flip is each row by itself, from the other end of the source.
        if ((params.mode & GpuMetalMsl::COPY_FLIP_Y) != 0u)
        {
            GuestPages rows = Twin(start);

            for (U32 y = 0; y < params.height; ++y)
            {
                CopyParams row = params;

                row.mode &= ~GpuMetalMsl::COPY_FLIP_Y;
                row.sourceY = params.sourceY + params.height - 1u - y;
                row.destinationY = params.destinationY + y;
                row.height = 1u;
                GpuCpuCopy::CopyTexels(row, rows.pages.data());
            }

            Same(rows, slow, params.source, params.destination, round);
        }

        FillParams fill = {};

        fill.destination = params.destination;
        fill.x = params.destinationX;
        fill.y = params.destinationY;
        fill.width = params.width;
        fill.height = params.height;
        fill.byteMask = Roll(2u) != 0u ? 0xFFFFu : Roll(0x10000u);
        for (U8& byte : fill.packed) byte = static_cast<U8>(dice());

        GpuCpuCopy::Fill(fill, fast.pages.data());
        GpuCpuCopy::FillTexels(fill, slow.pages.data());
        Same(fast, slow, params.source, params.destination, round);
    }
}

// Memory that ends at a page which cannot be touched, or starts after one.
struct Fenced
{
    U8* mapping;
    U64 page = static_cast<U64>(sysconf(_SC_PAGESIZE));
    U64 room;

    explicit Fenced(U64 bytes)
        : room((bytes + 256u + page - 1u) / page * page)
    {
        void* const memory = mmap(nullptr, room + 2u * page, PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);

        Require(memory != MAP_FAILED, "mmap");
        mapping = static_cast<U8*>(memory) + page;
        Require(mprotect(mapping, room, PROT_READ | PROT_WRITE) == 0, "mprotect");
    }

    Fenced(const Fenced&) = delete;
    Fenced& operator=(const Fenced&) = delete;
    ~Fenced() { munmap(mapping - page, room + 2u * page); }

    // `slack` bytes from the end, or from the start.
    U8* Place(U64 bytes, bool end, U32 slack) const { return end ? mapping + room - bytes - slack : mapping + slack; }
};

enum class Picture : U32 { Random, Corners, Primaries, Grays, Gradient, White, Black, Count };

static void Paint(U8* pixels, U32 stride, U32 width, U32 height, Picture picture)
{
    for (U32 y = 0; y < height; ++y)
    {
        for (U32 x = 0; x < width; ++x)
        {
            U8* const pixel = pixels + static_cast<U64>(y) * stride + x * 4ull;
            const U32 roll = dice();
            U32 colour = roll;

            if (picture == Picture::Corners)
                colour = (roll & 1u) * 0xFFu | (roll >> 1 & 1u) * 0xFF00u | (roll >> 2 & 1u) * 0xFF0000u | (roll & 0xFF000000u);
            if (picture == Picture::Primaries) colour = 0xFFu << (x / 3u + y / 5u) % 4u * 8u;
            if (picture == Picture::Grays) colour = (x + y) % 256u * 0x010101u;
            if (picture == Picture::Gradient) colour = x * 255u / width | y * 255u / height << 8 | (x + y) * 255u / (width + height) << 16;
            if (picture == Picture::White) colour = 0xFFFFFFFFu;
            if (picture == Picture::Black) colour = 0xFF000000u;

            for (U32 byte = 0; byte < 4u; ++byte) pixel[byte] = static_cast<U8>(colour >> byte * 8u);
        }
    }
}

// Converts one picture both ways, in either byte order. `padding` is what a row has beyond its pixels; the last row has none.
static void ConvertBoth(U32 width, U32 height, U32 outWidth, U32 outHeight, U32 padding, Picture picture)
{
    static const Fenced sources(4096ull * 4097u * 4u), results(4096ull * 4096u * 3u / 2u);
    static std::vector<U8> expected;
    const U32 stride = width * 4u + padding;
    const U64 sourceBytes = static_cast<U64>(stride) * (height - 1u) + width * 4u, bytes = ShmFbNv12Bytes(outWidth, outHeight);
    const bool end = Roll(4u) != 0u;
    U8* const source = sources.Place(sourceBytes, end, Roll(2u) != 0u ? 0u : Roll(16u));

    Paint(source, stride, width, height, picture);
    expected.resize(bytes);

    for (const U32 format : { SHMFB_FORMAT_RGBA8888, SHMFB_FORMAT_BGRA8888 })
    {
        const U32 slack = Roll(2u) != 0u ? 0u : 1u + Roll(63u);
        U8* const result = results.Place(bytes, end, slack);
        U8* const before = end ? result - 64u : result - slack;
        U8* const after = result + bytes;
        const U32 beforeBytes = end ? 64u : slack, afterBytes = end ? slack : 64u;

        std::memset(before, 0xA5, beforeBytes);
        std::memset(after, 0xA5, afterBytes);
        std::memset(result, 0x5A, bytes);
        ShmFbConvertNv12Scalar(format, source, stride, width, height, outWidth, outHeight, expected.data());

        if (format == SHMFB_FORMAT_RGBA8888 && Roll(2u) != 0u)
            ShmFbConvertNv12(source, stride, width, height, outWidth, outHeight, result);
        else
            ShmFbConvertNv12From(format, source, stride, width, height, outWidth, outHeight, result);

        if (std::memcmp(result, expected.data(), bytes) != 0)
        {
            std::fprintf(stderr, "%ux%u -> %ux%u, padding %u, picture %u\n", width, height, outWidth, outHeight, padding, static_cast<U32>(picture));

            for (U64 index = 0; index < bytes; ++index)
                Require(result[index] == expected[index], "NV12 byte (byte, is, should be)", static_cast<U32>(index), result[index], expected[index]);
        }

        for (U32 index = 0; index < beforeBytes; ++index) Require(before[index] == 0xA5u, "write before the picture", width, height, index);
        for (U32 index = 0; index < afterBytes; ++index) Require(after[index] == 0xA5u, "write after the picture", width, height, index);
        ++checks;
    }
}

static void ConvertRows(U32 width, U32 height, U32 wanted, U32 padding, Picture picture)
{
    U32 outWidth = 0, outHeight = 0;

    ShmFbNv12Size(width, height, wanted, &outWidth, &outHeight);
    ConvertBoth(width, height, outWidth, outHeight, padding, picture);
}

static void Nv12Pictures()
{
    static const U32 PANELS[][2] = { { 1080u, 2340u }, { 1080u, 2400u }, { 1440u, 3088u }, { 720u, 1280u } };
    static const U32 WIDTHS[] = { 1082u, 1086u, 34u, 18u };
    const U32 pictures = static_cast<U32>(Picture::Count);
    U32 turn = 0;

    for (const auto& panel : PANELS)
        for (const U32 wanted : { 0u, 1280u, 720u })
            ConvertRows(panel[0], panel[1], wanted, turn % 2u * 64u, turn % 3u == 0u ? Picture::Corners : Picture::Random), ++turn;

    // The panels' ratios over fewer rows, with every picture. 2424 : 1280 needs 32-bit row sums, and 4 : 1 has too many columns for taps.
    for (U32 picture = 0; picture < pictures; ++picture)
    {
        ConvertBoth(1080u, 60u, 576u, 32u, 0u, static_cast<Picture>(picture));
        ConvertBoth(1080u, 234u, 592u, 128u, 32u, static_cast<Picture>(picture));
        ConvertBoth(1440u, 386u, 596u, 160u, 0u, static_cast<Picture>(picture));
        ConvertBoth(1080u, 606u, 572u, 320u, 4u, static_cast<Picture>(picture));
        ConvertBoth(1440u, 100u, 360u, 26u, 0u, static_cast<Picture>(picture));
        ConvertBoth(4096u, 34u, 1080u, 10u, 0u, static_cast<Picture>(picture));
        ConvertBoth(4096u, 6u, 4092u, 4u, 0u, static_cast<Picture>(picture));
        ConvertBoth(256u, 256u, 16u, 2u, 0u, static_cast<Picture>(picture));
        ConvertBoth(64u, 64u, 64u, 64u, 12u, static_cast<Picture>(picture));

        for (const U32 width : WIDTHS)
            for (const U32 wanted : { 0u, 30u, 16u }) ConvertRows(width, 46u, wanted, picture * 4u, static_cast<Picture>(picture));
    }

    // The largest sums there are, and the sizes on both sides of what the NEON code takes.
    ConvertBoth(4096u, 4096u, 16u, 2u, 0u, Picture::White);
    ConvertBoth(2047u, 2049u, 16u, 2u, 0u, Picture::White);
    ConvertBoth(2049u, 2049u, 16u, 2u, 0u, Picture::White);
    ConvertBoth(4100u, 40u, 2052u, 20u, 0u, Picture::Random);
    ConvertBoth(4098u, 4u, 4098u, 4u, 0u, Picture::Random);
    ConvertBoth(20u, 4098u, 16u, 1280u, 0u, Picture::Random);

    for (U32 width = 1; width <= 20u; ++width)
        for (U32 height = 1; height <= 9u; ++height) ConvertRows(width, height, Roll(height + 1u), Roll(9u), static_cast<Picture>(Roll(pictures)));

    for (U32 round = 0; round < 3000u; ++round)
    {
        const U32 width = 1u + Roll(round % 8u == 0u ? 1500u : 160u), height = 1u + Roll(round % 8u == 1u ? 700u : 60u);
        const U32 padding = Roll(2u) != 0u ? 0u : Roll(70u);
        const Picture picture = static_cast<Picture>(Roll(pictures));

        if (round % 2u != 0u)
            ConvertRows(width, height, Roll(height + 10u), padding, picture);
        else
            ConvertBoth(width, height, 2u + Roll(width + 4u) / 2u * 2u, 2u + Roll(height + 4u) / 2u * 2u, padding, picture);
    }
}

#if defined(__aarch64__)
// All colours, and the division where its result changes: both sides only grow with the sum, so nothing can differ in between.
static void Nv12Arithmetic()
{
    for (U32 colour = 0; colour < 1u << 24; colour += 8u)
    {
        U8 blue[8], luma[8];

        for (U32 lane = 0; lane < 8u; ++lane) blue[lane] = static_cast<U8>(colour + lane);

        const U32 red = colour >> 16, green = colour >> 8 & 0xFFu;

        vst1_u8(luma, ShmFbLuma(vdup_n_u8(static_cast<U8>(red)), vdup_n_u8(static_cast<U8>(green)), vld1_u8(blue)));

        for (U32 lane = 0; lane < 8u; ++lane)
            if (luma[lane] != (11966u * red + 40254u * green + 4064u * blue[lane] + 1081344u) >> 16) Require(false, "luma", red, green, blue[lane]);
    }

    for (U32 round = 0; round < 200000u; ++round)
    {
        I16 sums[3][8];
        U8 chroma[2][8];

        for (auto& channel : sums)
            for (I16& sum : channel) sum = static_cast<I16>(round % 2u != 0u ? Roll(2u) * 1020u : Roll(1021u));

        const int16x8_t red = vld1q_s16(sums[0]), green = vld1q_s16(sums[1]), blue = vld1q_s16(sums[2]);

        vst1_u8(chroma[0], ShmFbChroma(red, green, blue, -6596, -22188, 28784));
        vst1_u8(chroma[1], ShmFbChroma(red, green, blue, 28784, -26145, -2639));

        for (U32 lane = 0; lane < 8u; ++lane)
        {
            const I32 r = sums[0][lane], g = sums[1][lane], b = sums[2][lane];

            if (chroma[0][lane] != (-6596 * r - 22188 * g + 28784 * b + 33685504) >> 18 ||
                chroma[1][lane] != (28784 * r - 26145 * g - 2639 * b + 33685504) >> 18)
                Require(false, "chroma", static_cast<U32>(r), static_cast<U32>(g), static_cast<U32>(b));
        }
    }

    for (U32 area = 2; area <= SHMFB_NEON_MAX_AREA; area += area < 70000u || area > SHMFB_NEON_MAX_AREA - 500u ? 1u : 1u + Roll(700u))
    {
        const U32 most = 255u * area + area / 2u;
        U32 reciprocal = 0, shift = 0;
        const bool small = area <= 256u && ShmFbReciprocal(area, 16u, &reciprocal, &shift) != 0;

        for (U32 value = 0; small && value <= 255u; ++value)
            for (const U32 sum : { value * area, value * area + area - 1u })
                if (sum <= most && (sum * static_cast<U64>(reciprocal) >> 16 >> shift) != value) Require(false, "16-bit division", area, sum, value);

        Require(ShmFbReciprocal(area, 31u, &reciprocal, &shift) != 0, "no reciprocal", area);

        const int32x4_t factor = vdupq_n_s32(static_cast<I32>(reciprocal)), right = vdupq_n_s32(-static_cast<I32>(shift));

        for (U32 value = 0; value <= 255u; ++value)
        {
            const U32 first = value * area, last = value == 255u ? most : first + area - 1u;
            const U32 lanes[4] = { first, first + 1u <= last ? first + 1u : first, last, first + (last - first) / 2u };
            const uint32x4_t quotients = ShmFbDivide(vld1q_u32(lanes), factor, right);

            if (vminvq_u32(quotients) != value || vmaxvq_u32(quotients) != value) Require(false, "division", area, first, last);
        }
    }

    // What production converts must not fall back to the scalar code.
    std::vector<U8> pixels(1440ull * 3120u * 4u), nv12(ShmFbNv12Bytes(1440u, 3120u));

    for (const U32 width : { 720u, 1080u, 1082u, 1280u, 1344u, 1440u })
    {
        for (const U32 height : { 1280u, 2340u, 2400u, 2424u, 2856u, 2992u, 3088u, 3120u })
        {
            for (const U32 wanted : { 0u, 480u, 720u, 1080u, 1280u })
            {
                U32 outWidth = 0, outHeight = 0;

                ShmFbNv12Size(width, height, wanted, &outWidth, &outHeight);
                Require(ShmFbConvertNv12Neon(SHMFB_FORMAT_RGBA8888, pixels.data(), width * 4u, width, height, outWidth, outHeight, nv12.data()) != 0,
                        "not fast", width, height, wanted);
            }
        }
    }
}
#endif

static void ChannelSwap()
{
    const Fenced sources(4096u), results(4096u);

    for (U32 count = 0; count <= 70u; ++count)
    {
        for (U32 round = 0; round < 16u; ++round)
        {
            const bool end = round % 2u != 0u;
            const U32 slack = round < 4u ? 0u : 1u + Roll(17u);
            U8* const source = sources.Place(count * 4ull, end, round < 8u ? 0u : Roll(17u));
            U8* const result = results.Place(count * 4ull, end, slack);
            U8* const outside = end ? result - 32u : result + count * 4ull;

            for (U32 byte = 0; byte < count * 4u; ++byte) source[byte] = static_cast<U8>(dice());

            std::memset(outside, 0xA5, 32u);
            if (!end && slack != 0u) result[-1] = 0xA5u;
            if (end && slack != 0u) result[count * 4u] = 0xA5u;
            ShmFbBgraToRgba(source, count, result);

            for (U32 pixel = 0; pixel < count; ++pixel)
            {
                const U8* const from = source + pixel * 4u;
                const U8* const to = result + pixel * 4u;

                Require(to[0] == from[2] && to[1] == from[1] && to[2] == from[0] && to[3] == 0xFFu, "channel swap", count, pixel);
            }

            for (U32 byte = 0; byte < 32u; ++byte) Require(outside[byte] == 0xA5u, "write outside the swapped pixels", count, byte);
            if (slack != 0u) Require(result[end ? count * 4ll : -1ll] == 0xA5u, "write beside the swapped pixels", count);
        }
    }
}

template <typename Work>
static double BestMs(U32 rounds, Work work)
{
    double best = 1e9;

    for (U32 round = 0; round < rounds; ++round)
    {
        const auto start = std::chrono::steady_clock::now();

        work();
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }

    return best;
}

// Large enough for strips, each way between tiled and linear, with rows from both ends and rectangles that start and end inside blocks.
static void LargeCopies()
{
    static const U32 SIZES[5] = { 1u, 2u, 4u, 8u, 16u };
    constexpr U32 PAGES = 1100u;
    GpuCpuCopy::Pool pool(4u);
    U32 split = 0u;

    for (U32 round = 0; round < 240u; ++round)
    {
        const GuestPages start(PAGES * 2u, Roll(4u) == 0u ? 60u : 0u);
        GuestPages fast = Twin(start);
        GuestPages slow = Twin(start);
        CopyParams params = {};
        const U32 bytes = SIZES[round % 5u];
        const U32 samples = Roll(3u) == 0u ? 4u : 1u;

        params.width = std::max(1u, (900u + Roll(1100u)) / bytes / samples);
        params.height = 200u + Roll(700u);
        params.sourceSamples = samples != 1u && Roll(2u) != 0u ? samples : 1u;
        params.destinationSamples = samples != 1u && params.sourceSamples == 1u ? samples : 1u;
        params.mode = Roll(3u) | (Roll(3u) == 0u ? GpuMetalMsl::COPY_FLIP_Y : 0u);
        params.sourceX = Roll(20u);
        params.sourceY = Roll(40u);
        params.destinationX = Roll(2u) != 0u ? params.sourceX : Roll(20u);
        params.destinationY = Roll(2u) != 0u ? params.sourceY : Roll(40u);
        params.source = RandomLayout(bytes, (params.sourceX + params.width) * params.sourceSamples, 0u, PAGES, round % 6u == 0u, false);
        params.destination = RandomLayout(bytes, (params.destinationX + params.width) * params.destinationSamples, PAGES, PAGES, round % 6u == 0u, true);
        params.destination.pageBase += 0x10000000ull;
        params.destination.address += 0x10000000ull;

        const Strips strips = SplitRows(static_cast<U64>(params.width) * samples * bytes, params.destinationY, params.height, StripUnit(params.destination), 3u);

        for (U32 strip = 0; strip < strips.count; ++strip)
        {
            Require(strips.Top(strip) < strips.Bottom(strip), "empty strip", round, strip);
            Require(strips.Top(strip) == (strip == 0u ? 0u : strips.Bottom(strip - 1u)), "gap between strips", round, strip);
        }

        Require(strips.Bottom(strips.count - 1u) == params.height, "strips end elsewhere", round);
        split += strips.count > 1u ? 1u : 0u;

        GpuCpuCopy::Copy(params, fast.pages.data(), &pool);
        GpuCpuCopy::CopyTexels(params, slow.pages.data());
        Same(fast, slow, params.source, params.destination, round);

        FillParams fill = {};

        fill.destination = params.destination;
        fill.x = params.destinationX;
        fill.y = params.destinationY;
        fill.width = params.width;
        fill.height = params.height;
        fill.byteMask = Roll(2u) != 0u ? 0xFFFFu : Roll(0x10000u);
        for (U8& byte : fill.packed) byte = static_cast<U8>(dice());

        GpuCpuCopy::Fill(fill, fast.pages.data(), &pool);
        GpuCpuCopy::FillTexels(fill, slow.pages.data());
        Same(fast, slow, params.source, params.destination, round);
    }

    Require(split > 100u, "hardly anything was split", split);

    // Surfaces that share pages must not be cut: a strip could read what another one has written.
    Require(!Apart(Linear(4u, 256u, 0u, 4u), Linear(4u, 256u, 2u, 4u)), "shared pages");
}

static void Nv12Speed()
{
    static const U32 SIZES[][3] = { { 1080u, 2400u, 0u }, { 1080u, 2400u, 1280u }, { 1080u, 2340u, 1280u }, { 720u, 1280u, 0u } };
    std::vector<U8> pixels(1080ull * 2400u * 4u), nv12(ShmFbNv12Bytes(1080u, 2400u));

    for (U8& byte : pixels) byte = static_cast<U8>(dice());

    for (const auto& size : SIZES)
    {
        U32 outWidth = 0, outHeight = 0;

        ShmFbNv12Size(size[0], size[1], size[2], &outWidth, &outHeight);

        const double scalar = BestMs(3u, [&] {
            ShmFbConvertNv12Scalar(SHMFB_FORMAT_RGBA8888, pixels.data(), size[0] * 4u, size[0], size[1], outWidth, outHeight, nv12.data());
        });
        const double fast = BestMs(15u, [&] {
            ShmFbConvertNv12(pixels.data(), size[0] * 4u, size[0], size[1], outWidth, outHeight, nv12.data());
        });

        std::printf("NV12 %4ux%u -> %4ux%u: scalar %7.3f ms, now %6.3f ms, %.1fx\n", size[0], size[1], outWidth, outHeight, scalar,
                    fast, scalar / fast);
    }
}

int main(int argc, char** argv)
{
    Offsets();

    for (U32 round = 0; round < 16u; ++round)
    {
        Block<1u>();
        Block<2u>();
        Block<4u>();
        Block<8u>();
        Block<16u>();
    }

    RandomCopies(argc > 1 ? static_cast<U32>(std::strtoul(argv[1], nullptr, 10)) : 4000u);
    LargeCopies();
    Nv12Pictures();
#if defined(__aarch64__)
    Nv12Arithmetic();
#endif
    ChannelSwap();
    Nv12Speed();
    std::printf("PASS CPU copies: %llu checks\n", static_cast<unsigned long long>(checks));

    return 0;
}
