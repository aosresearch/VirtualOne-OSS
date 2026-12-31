// The code with SIMD instructions against the plain code: page hashes, the frame ring's pixel order, and the compositor's rows.
// Includes Scanout.cpp to reach its row functions.
#include "../src/Scanout.cpp"

#include "PageHash.hpp"
#include "ShmFb.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

static Types::U64 seed = 0x9E3779B97F4A7C15ull;

static Types::U32 Random()
{
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;

    return static_cast<Types::U32>(seed >> 32);
}

static void Check(bool ok, const char* what)
{
    if (ok) return;
    std::fprintf(stderr, "FAIL vector paths: %s\n", what);
    std::exit(1);
}

static constexpr Types::U32 PIXELS = 61u;

// Alpha is often 0 or 255 in what a phone draws.
static void Fill(Types::U8* bytes, Types::U32 count)
{
    for (Types::U32 index = 0; index < count; ++index)
    {
        const Types::U32 value = Random();

        bytes[index] = (value & 0x300u) == 0u ? 0xFFu : (value & 0x300u) == 0x100u ? 0u : static_cast<Types::U8>(value);
    }
}

static void TestPageHash()
{
    std::vector<Types::U8> page(4096u + 63u);

    for (Types::U32 round = 0; round < 64u; ++round)
    {
        Types::U64 fast[PageHash::LANES], plain[PageHash::LANES];
        const Types::U64 bytes = round == 0u ? 4096u : Random() % (page.size() + 1u);

        for (Types::U8& byte : page) byte = static_cast<Types::U8>(Random());
        for (Types::U32 lane = 0; lane < PageHash::LANES; ++lane) fast[lane] = plain[lane] = (Types::U64(Random()) << 32) | Random();

        Check(PageHash::AddRows(fast, page.data(), bytes) == PageHash::AddRowsPortable(plain, page.data(), bytes), "hashed length");
        Check(std::memcmp(fast, plain, sizeof(fast)) == 0, "page hash");
    }
}

static void TestRows()
{
    Types::U8 source[PIXELS * 4u], target[PIXELS * 4u], expected[PIXELS * 4u];

    for (Types::U32 round = 0; round < 20000u; ++round)
    {
        const Types::U32 count = Random() % (PIXELS + 1u);

        Fill(source, sizeof(source));
        Fill(target, sizeof(target));
        std::memcpy(expected, target, sizeof(expected));

        ShmFbBgraToRgbaScalar(source, count, expected);
        ShmFbBgraToRgba(source, count, target);
        Check(std::memcmp(target, expected, sizeof(target)) == 0, "BGRA to RGBA");

        for (Types::U32 pixel = 0; pixel < count; ++pixel) expected[pixel * 4u + 3u] = 0xFFu;
        SetOpaque(target, count);
        Check(std::memcmp(target, expected, sizeof(target)) == 0, "opaque row");

        // Every selector, inversion and modulation.
        Scanout::BlendPlan blend = {};
        Scanout::PlanBlend(Random(), Random() & 0xFFu, Random() & 0xFFu, false, blend);
        Fill(target, sizeof(target));
        std::memcpy(expected, target, sizeof(expected));

        for (Types::U32 pixel = 0; pixel < count; ++pixel)
        {
            const Types::U8* const front = source + pixel * 4u;
            Types::U8* const back = expected + pixel * 4u;
            const Types::U32 frontAlpha = SourceAlpha(blend.foreground, front[3], back[3]);
            const Types::U32 backAlpha = SourceAlpha(blend.background, front[3], back[3]);

            for (Types::U32 channel = 0; channel < 4u; ++channel)
                back[channel] = blend.opaque ? front[channel] : MixExact(front[channel], frontAlpha, back[channel], backAlpha);
        }
        Scanout::BlendRow(target, source, count, blend);
        Check(std::memcmp(target, expected, sizeof(target)) == 0, "blended row");

        // Any order of the four components, with some of them missing.
        LayerPlan plan = {};
        const Types::U32 order = Random();

        plan.byteAligned = true;
        for (Types::U32 component = 0; component < COMPONENT_COUNT; ++component)
            plan.byteOf[component] = ((order >> (component * 3u + 2u)) & 1u) != 0u ? Scanout::NO_BYTE : (order >> (component * 3u)) & 3u;
        for (Types::U32 pixel = 0; pixel < count; ++pixel) StorePixel(expected + pixel * 4u, FetchPixel(plan, source + pixel * 4u));
        SwizzleRow(plan, source, target, count);
        Check(std::memcmp(target, expected, sizeof(target)) == 0, "swizzled row");
    }
}

int main()
{
    TestPageHash();
    TestRows();
    std::puts("PASS vector paths");
}
