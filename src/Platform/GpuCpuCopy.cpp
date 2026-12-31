#include "GpuCpuCopy.hpp"
#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

using GpuMetalMsl::CopyParams;
using GpuMetalMsl::FillParams;
using GpuMetalMsl::SurfaceLayout;
using Types::U32;
using Types::U64;
using Types::U8;

static constexpr U64 PAGE = 4096u;
static constexpr U32 BLOCK_BYTES = 256u;
static constexpr U32 MAX_TEXEL = 16u;
static constexpr U32 MAX_BLOCK_ROWS = 8u;

// ---------------------------------------------------------------------------------------------------------------------------
// The kernels, ported. All arithmetic is as wide as theirs.
// ---------------------------------------------------------------------------------------------------------------------------

static U32 PixelInBlock(U32 x, U32 y)
{
    return (x & 1u) | ((y & 1u) << 1) | (((x & 2u) >> 1) << 2) | (((y & 2u) >> 1) << 3) | (((x & 0x1Cu) >> 2) << 4) | (((y & 4u) >> 2) << 7);
}

static U64 BlockOffset(const SurfaceLayout& surface, U32 blockX, U32 blockY)
{
    const bool eight = surface.eightChannel != 0u;
    const bool channels = surface.bytesPerPixel < 16u;
    const U32 bitsX = channels ? (blockX & (eight ? 0x6u : 0x2u)) : 0u;
    const U32 bitsY = eight && channels ? (blockY & 0x4u) : 0u;
    const U32 xorX = (((blockX & 1u) * 0x7u) ^ bitsX ^ ((blockX >> 1) << 3)) << 8;
    const U32 xorY = ((((blockY & 1u) * 0x6u) ^ (((blockY >> 1) & 1u) * 0x3u) ^ bitsY) << 8) | ((blockY & surface.bankMask) << surface.bankShift);

    return static_cast<U64>(blockY >> 2) * surface.macrotileStride * PAGE + (xorX ^ xorY);
}

U64 GpuCpuCopy::OffsetOf(const SurfaceLayout& surface, U32 x, U32 y)
{
    if (surface.tiled == 0u) return static_cast<U64>(y) * surface.pitch + static_cast<U64>(x) * surface.bytesPerPixel;

    return BlockOffset(surface, x / surface.blockWidth, y / surface.blockHeight) +
           static_cast<U64>(PixelInBlock(x % surface.blockWidth, y % surface.blockHeight)) * surface.bytesPerPixel;
}

static U8* HostAddress(const SurfaceLayout& surface, const U64* pages, U64 iova)
{
    if (iova < surface.pageBase) return nullptr;

    const U64 page = (iova - surface.pageBase) >> 12;

    if (page >= surface.pageCount) return nullptr;

    const U64 host = pages[surface.pageIndex + static_cast<U32>(page)];

    return host == 0u ? nullptr : reinterpret_cast<U8*>(host + (iova & (PAGE - 1u)));
}

// Where [iova, iova + bytes) is on the host, if all of it is in one page.
static U8* HostSpan(const SurfaceLayout& surface, const U64* pages, U64 iova, U64 bytes)
{
    return (iova & (PAGE - 1u)) + bytes <= PAGE ? HostAddress(surface, pages, iova) : nullptr;
}

static bool ReadTexel(const SurfaceLayout& surface, const U64* pages, U64 iova, U32 bytes, U8* data)
{
    if ((iova & (PAGE - 1u)) + bytes <= PAGE)
    {
        const U8* host = HostAddress(surface, pages, iova);

        if (host == nullptr) return bytes == 0u;

        std::memcpy(data, host, bytes);

        return true;
    }

    for (U32 byte = 0; byte < bytes; ++byte)
    {
        const U8* host = HostAddress(surface, pages, iova + byte);

        if (host == nullptr) return false;

        data[byte] = *host;
    }

    return true;
}

static void WriteTexel(const SurfaceLayout& surface, const U64* pages, U64 iova, U32 bytes, const U8* data, U32 byteMask)
{
    const bool whole = (iova & (PAGE - 1u)) + bytes <= PAGE;
    U8* host = whole ? HostAddress(surface, pages, iova) : nullptr;

    if (whole && host == nullptr) return;

    for (U32 byte = 0; byte < bytes; ++byte)
    {
        if (((byteMask >> byte) & 1u) == 0u) continue;

        U8* at = whole ? host + byte : HostAddress(surface, pages, iova + byte);

        if (at == nullptr) return;

        *at = data[byte];
    }
}

static bool Flipped(const CopyParams& params)
{
    return (params.mode & GpuMetalMsl::COPY_FLIP_Y) != 0u;
}

// The source row that goes to row `y` of the rectangle.
static U32 SourceRow(const CopyParams& params, U32 y)
{
    return params.sourceY + (Flipped(params) ? params.height - 1u - y : y);
}

// The page tables of the two sides, which differ when one is scratch memory.
struct Tables
{
    const U64* source;
    const U64* destination;
};

// Columns [left, right) of rows [top, bottom) of the destination's rectangle.
static void CopyPart(const CopyParams& params, const Tables& tables, U32 left, U32 top, U32 right, U32 bottom)
{
    const U32 bytes = std::min(params.destination.bytesPerPixel, MAX_TEXEL);
    // In system memory the samples of a pixel are one wide pixel; in GMEM they are columns.
    const bool wide = params.source.bytesPerPixel != params.destination.bytesPerPixel;

    for (U32 y = top; y < bottom; ++y)
    {
        const U32 sourceRow = SourceRow(params, y);

        for (U32 x = left; x < right; ++x)
        {
            const U32 sourceColumn = (params.sourceX + x) * (wide ? 1u : params.sourceSamples);
            const U32 destinationColumn = (params.destinationX + x) * params.destinationSamples;
            U8 value[MAX_TEXEL] = {};

            if ((params.mode & 0xFFu) != GpuMetalMsl::COPY_AVERAGE)
            {
                const U64 source = params.source.address + GpuCpuCopy::OffsetOf(params.source, sourceColumn, sourceRow);

                if (!ReadTexel(params.source, tables.source, source, bytes, value)) std::memset(value, 0, sizeof(value));
            }
            else if (params.sourceSamples != 0u)
            {
                U32 sums[MAX_TEXEL];

                std::fill(std::begin(sums), std::end(sums), params.sourceSamples / 2u);

                for (U32 index = 0; index < params.sourceSamples; ++index)
                {
                    U64 source = params.source.address + GpuCpuCopy::OffsetOf(params.source, sourceColumn + (wide ? 0u : index), sourceRow);
                    U8 texel[MAX_TEXEL] = {};

                    if (wide) source += static_cast<U64>(index * bytes);
                    if (!ReadTexel(params.source, tables.source, source, bytes, texel)) continue;

                    for (U32 byte = 0; byte < bytes; ++byte) sums[byte] += texel[byte];
                }

                for (U32 byte = 0; byte < bytes; ++byte) value[byte] = static_cast<U8>(sums[byte] / params.sourceSamples);
            }

            for (U32 index = 0; index < params.destinationSamples; ++index)
            {
                const U64 destination = params.destination.address + GpuCpuCopy::OffsetOf(params.destination, destinationColumn + index, params.destinationY + y);

                WriteTexel(params.destination, tables.destination, destination, bytes, value, 0xFFFFu);
            }
        }
    }
}

static void FillPart(const FillParams& params, const U64* pages, U32 left, U32 top, U32 right, U32 bottom)
{
    const U32 bytes = std::min(params.destination.bytesPerPixel, MAX_TEXEL);

    for (U32 y = top; y < bottom; ++y)
    {
        for (U32 x = left; x < right; ++x)
        {
            const U64 destination = params.destination.address + GpuCpuCopy::OffsetOf(params.destination, params.x + x, params.y + y);

            WriteTexel(params.destination, pages, destination, bytes, params.packed, params.byteMask);
        }
    }
}

void GpuCpuCopy::CopyTexels(const CopyParams& params, const U64* pages)
{
    CopyPart(params, Tables{ pages, pages }, 0u, 0u, params.width, params.height);
}

void GpuCpuCopy::FillTexels(const FillParams& params, const U64* pages)
{
    FillPart(params, pages, 0u, 0u, params.width, params.height);
}

// ---------------------------------------------------------------------------------------------------------------------------
// Tile blocks
// ---------------------------------------------------------------------------------------------------------------------------

// A block is 256 bytes: 32x8 texels of 1 byte, else 4 rows of 256 / 4 bytes. It is made of tiles of 4x4 texels, left to right
// and then down. In a tile, pairs of texels alternate between two rows: with `ab` the left and `cd` the right half of row 0,
// and `ef`, `gh` those of row 1, the first half of the tile is ab ef cd gh. The second half holds rows 2 and 3 the same way.

template <U32 BYTES, bool TO_BLOCK>
static void MoveBlockPortable(U8* block, U8* const* rows)
{
    constexpr U32 HEIGHT = BYTES == 1u ? 8u : 4u;
    constexpr U32 TILES = BLOCK_BYTES / HEIGHT / (4u * BYTES);

    for (U32 y = 0; y < HEIGHT; ++y)
    {
        for (U32 pair = 0; pair < TILES * 2u; ++pair)
        {
            U8* tiled = block + PixelInBlock(pair * 2u, y) * BYTES;
            U8* linear = rows[y] + pair * 2u * BYTES;

            if (TO_BLOCK) std::memcpy(tiled, linear, 2u * BYTES);
            else std::memcpy(linear, tiled, 2u * BYTES);
        }
    }
}

#if defined(__aarch64__)
// 4 rows of 16 bytes and the 64 bytes that hold them in the block.
template <U32 BYTES>
static void LoadTiles(const U8* block, U8* const* rows, U32 column)
{
    const uint8x16x4_t in = vld1q_u8_x4(block);
    uint8x16_t out[4];

    if constexpr (BYTES == 1u)
    {
        const uint16x8_t a = vreinterpretq_u16_u8(in.val[0]);
        const uint16x8_t b = vreinterpretq_u16_u8(in.val[1]);
        const uint16x8_t c = vreinterpretq_u16_u8(in.val[2]);
        const uint16x8_t d = vreinterpretq_u16_u8(in.val[3]);
        const uint32x4_t evenLow = vreinterpretq_u32_u16(vuzp1q_u16(a, b));
        const uint32x4_t evenHigh = vreinterpretq_u32_u16(vuzp1q_u16(c, d));
        const uint32x4_t oddLow = vreinterpretq_u32_u16(vuzp2q_u16(a, b));
        const uint32x4_t oddHigh = vreinterpretq_u32_u16(vuzp2q_u16(c, d));

        out[0] = vreinterpretq_u8_u32(vuzp1q_u32(evenLow, evenHigh));
        out[1] = vreinterpretq_u8_u32(vuzp1q_u32(oddLow, oddHigh));
        out[2] = vreinterpretq_u8_u32(vuzp2q_u32(evenLow, evenHigh));
        out[3] = vreinterpretq_u8_u32(vuzp2q_u32(oddLow, oddHigh));
    }
    else if constexpr (BYTES == 2u)
    {
        const uint32x4_t a = vreinterpretq_u32_u8(in.val[0]);
        const uint32x4_t b = vreinterpretq_u32_u8(in.val[1]);
        const uint32x4_t c = vreinterpretq_u32_u8(in.val[2]);
        const uint32x4_t d = vreinterpretq_u32_u8(in.val[3]);

        out[0] = vreinterpretq_u8_u32(vuzp1q_u32(a, c));
        out[1] = vreinterpretq_u8_u32(vuzp2q_u32(a, c));
        out[2] = vreinterpretq_u8_u32(vuzp1q_u32(b, d));
        out[3] = vreinterpretq_u8_u32(vuzp2q_u32(b, d));
    }
    else
    {
        const uint64x2_t a = vreinterpretq_u64_u8(in.val[0]);
        const uint64x2_t b = vreinterpretq_u64_u8(in.val[1]);
        const uint64x2_t c = vreinterpretq_u64_u8(in.val[2]);
        const uint64x2_t d = vreinterpretq_u64_u8(in.val[3]);

        out[0] = vreinterpretq_u8_u64(vzip1q_u64(a, b));
        out[1] = vreinterpretq_u8_u64(vzip2q_u64(a, b));
        out[2] = vreinterpretq_u8_u64(vzip1q_u64(c, d));
        out[3] = vreinterpretq_u8_u64(vzip2q_u64(c, d));
    }

    for (U32 row = 0; row < 4u; ++row) vst1q_u8(rows[row] + column, out[row]);
}

template <U32 BYTES>
static void StoreTiles(U8* block, U8* const* rows, U32 column)
{
    uint8x16_t in[4];
    uint8x16x4_t out;

    for (U32 row = 0; row < 4u; ++row) in[row] = vld1q_u8(rows[row] + column);

    if constexpr (BYTES == 1u)
    {
        const uint32x4_t a = vreinterpretq_u32_u8(in[0]);
        const uint32x4_t b = vreinterpretq_u32_u8(in[1]);
        const uint32x4_t c = vreinterpretq_u32_u8(in[2]);
        const uint32x4_t d = vreinterpretq_u32_u8(in[3]);
        const uint16x8_t evenLow = vreinterpretq_u16_u32(vzip1q_u32(a, c));
        const uint16x8_t evenHigh = vreinterpretq_u16_u32(vzip2q_u32(a, c));
        const uint16x8_t oddLow = vreinterpretq_u16_u32(vzip1q_u32(b, d));
        const uint16x8_t oddHigh = vreinterpretq_u16_u32(vzip2q_u32(b, d));

        out.val[0] = vreinterpretq_u8_u16(vzip1q_u16(evenLow, oddLow));
        out.val[1] = vreinterpretq_u8_u16(vzip2q_u16(evenLow, oddLow));
        out.val[2] = vreinterpretq_u8_u16(vzip1q_u16(evenHigh, oddHigh));
        out.val[3] = vreinterpretq_u8_u16(vzip2q_u16(evenHigh, oddHigh));
    }
    else if constexpr (BYTES == 2u)
    {
        const uint32x4_t a = vreinterpretq_u32_u8(in[0]);
        const uint32x4_t b = vreinterpretq_u32_u8(in[1]);
        const uint32x4_t c = vreinterpretq_u32_u8(in[2]);
        const uint32x4_t d = vreinterpretq_u32_u8(in[3]);

        out.val[0] = vreinterpretq_u8_u32(vzip1q_u32(a, b));
        out.val[1] = vreinterpretq_u8_u32(vzip1q_u32(c, d));
        out.val[2] = vreinterpretq_u8_u32(vzip2q_u32(a, b));
        out.val[3] = vreinterpretq_u8_u32(vzip2q_u32(c, d));
    }
    else
    {
        const uint64x2_t a = vreinterpretq_u64_u8(in[0]);
        const uint64x2_t b = vreinterpretq_u64_u8(in[1]);
        const uint64x2_t c = vreinterpretq_u64_u8(in[2]);
        const uint64x2_t d = vreinterpretq_u64_u8(in[3]);

        out.val[0] = vreinterpretq_u8_u64(vzip1q_u64(a, b));
        out.val[1] = vreinterpretq_u8_u64(vzip2q_u64(a, b));
        out.val[2] = vreinterpretq_u8_u64(vzip1q_u64(c, d));
        out.val[3] = vreinterpretq_u8_u64(vzip2q_u64(c, d));
    }

    vst1q_u8_x4(block, out);
}
#endif

template <U32 BYTES, bool TO_BLOCK>
static void MoveBlock(U8* block, U8* const* rows)
{
#if defined(__aarch64__)
    // Pairs of wider texels fill whole vectors already.
    if constexpr (BYTES <= 4u)
    {
        constexpr U32 HEIGHT = BYTES == 1u ? 8u : 4u;

        for (U32 y = 0; y < HEIGHT; y += 4u)
        {
            for (U32 column = 0; column < BLOCK_BYTES / HEIGHT; column += 16u, block += 64u)
            {
                if constexpr (TO_BLOCK) StoreTiles<BYTES>(block, rows + y, column);
                else LoadTiles<BYTES>(block, rows + y, column);
            }
        }

        return;
    }
#endif
    MoveBlockPortable<BYTES, TO_BLOCK>(block, rows);
}

// Columns [left, right) of rows [top, bottom) of a block. `rows` starts at the first of these rows, and each at the first column.
template <U32 BYTES, bool TO_BLOCK>
static void MoveCorner(U8* block, U8* const* rows, U32 left, U32 top, U32 right, U32 bottom)
{
    for (U32 y = top; y < bottom; ++y)
    {
        U8* const texels = block + PixelInBlock(0u, y) * BYTES;
        U8* linear = rows[y - top];

        for (U32 x = left; x < right; ++x, linear += BYTES)
        {
            U8* tiled = texels + PixelInBlock(x, 0u) * BYTES;

            if (TO_BLOCK) std::memcpy(tiled, linear, BYTES);
            else std::memcpy(linear, tiled, BYTES);
        }
    }
}

using BlockMove = void (*)(U8* block, U8* const* rows);
using CornerMove = void (*)(U8* block, U8* const* rows, U32 left, U32 top, U32 right, U32 bottom);

static CornerMove CornerFor(U32 bytes, bool toBlock)
{
    switch (bytes)
    {
        case 1u: return toBlock ? MoveCorner<1u, true> : MoveCorner<1u, false>;
        case 2u: return toBlock ? MoveCorner<2u, true> : MoveCorner<2u, false>;
        case 4u: return toBlock ? MoveCorner<4u, true> : MoveCorner<4u, false>;
        case 8u: return toBlock ? MoveCorner<8u, true> : MoveCorner<8u, false>;
        default: return toBlock ? MoveCorner<16u, true> : MoveCorner<16u, false>;
    }
}

static BlockMove MoveFor(U32 bytes, bool toBlock)
{
    switch (bytes)
    {
        case 1u: return toBlock ? MoveBlock<1u, true> : MoveBlock<1u, false>;
        case 2u: return toBlock ? MoveBlock<2u, true> : MoveBlock<2u, false>;
        case 4u: return toBlock ? MoveBlock<4u, true> : MoveBlock<4u, false>;
        case 8u: return toBlock ? MoveBlock<8u, true> : MoveBlock<8u, false>;
        default: return toBlock ? MoveBlock<16u, true> : MoveBlock<16u, false>;
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Whole rows and blocks
// ---------------------------------------------------------------------------------------------------------------------------

static constexpr U32 COORDINATE_LIMIT = 1u << 24;

// Linear, or tiled in the blocks that MoveBlock knows, each inside one page.
static bool Regular(const SurfaceLayout& surface)
{
    const U32 bytes = surface.bytesPerPixel;

    if (bytes == 0u || bytes > MAX_TEXEL || (bytes & (bytes - 1u)) != 0u) return false;
    if (surface.tiled == 0u) return true;

    const U32 height = bytes == 1u ? 8u : 4u;

    return surface.blockHeight == height && surface.blockWidth == BLOCK_BYTES / height / bytes && surface.address % BLOCK_BYTES == 0u &&
           (surface.bankMask == 0u || (surface.bankShift >= 8u && surface.bankShift < 32u));
}

static bool Fits(U32 x, U32 y, U32 width, U32 height)
{
    return x < COORDINATE_LIMIT && y < COORDINATE_LIMIT && width < COORDINATE_LIMIT && height < COORDINATE_LIMIT;
}

// The part of the rectangle that is in one block, in texels from the rectangle's corner.
struct Part
{
    U32 blockX;
    U32 blockY;
    U32 left;
    U32 top;
    U32 right;
    U32 bottom;
    bool whole;
};

// Calls `visit` for every block that a rectangle at (x, y) of a tiled surface touches.
template <typename Visit>
static void ForEachBlock(const SurfaceLayout& surface, U32 x, U32 y, U32 width, U32 height, const Visit& visit)
{
    const U32 blockWidth = surface.blockWidth;
    const U32 blockHeight = surface.blockHeight;

    for (U32 blockY = y / blockHeight; blockY * blockHeight < y + height; ++blockY)
    {
        const U32 top = std::max(blockY * blockHeight, y) - y;
        const U32 bottom = std::min((blockY + 1u) * blockHeight, y + height) - y;

        for (U32 blockX = x / blockWidth; blockX * blockWidth < x + width; ++blockX)
        {
            const U32 left = std::max(blockX * blockWidth, x) - x;
            const U32 right = std::min((blockX + 1u) * blockWidth, x + width) - x;

            visit(Part{ blockX, blockY, left, top, right, bottom, right - left == blockWidth && bottom - top == blockHeight });
        }
    }
}

static void CopyRows(const CopyParams& params, const Tables& tables)
{
    const U32 bytes = params.destination.bytesPerPixel;

    for (U32 y = 0; y < params.height; ++y)
    {
        for (U32 x = 0; x < params.width;)
        {
            const U64 source = params.source.address + GpuCpuCopy::OffsetOf(params.source, params.sourceX + x, SourceRow(params, y));
            const U64 destination = params.destination.address + GpuCpuCopy::OffsetOf(params.destination, params.destinationX + x, params.destinationY + y);
            const U64 room = PAGE - std::max(source & (PAGE - 1u), destination & (PAGE - 1u));
            const U32 texels = static_cast<U32>(std::min<U64>(room / bytes, params.width - x));

            // This texel crosses into another page.
            if (texels == 0u)
            {
                CopyPart(params, tables, x, y, x + 1u, y + 1u);
                ++x;
                continue;
            }

            const U8* from = HostAddress(params.source, tables.source, source);
            U8* to = HostAddress(params.destination, tables.destination, destination);

            if (to != nullptr && from != nullptr) std::memmove(to, from, static_cast<std::size_t>(texels) * bytes);
            else if (to != nullptr) std::memset(to, 0, static_cast<std::size_t>(texels) * bytes);

            x += texels;
        }
    }
}

static void CopyBlocks(const CopyParams& params, const Tables& tables)
{
    const bool toBlock = params.destination.tiled != 0u;
    const bool flipped = Flipped(params);
    const SurfaceLayout& tiled = toBlock ? params.destination : params.source;
    const SurfaceLayout& linear = toBlock ? params.source : params.destination;
    const U32 tiledX = toBlock ? params.destinationX : params.sourceX;
    const U32 tiledY = toBlock ? params.destinationY : params.sourceY;
    const U32 linearX = toBlock ? params.sourceX : params.destinationX;
    const U32 linearY = toBlock ? params.sourceY : params.destinationY;
    const BlockMove move = MoveFor(tiled.bytesPerPixel, toBlock);
    const CornerMove corner = CornerFor(tiled.bytesPerPixel, toBlock);

    ForEachBlock(tiled, tiledX, tiledY, params.width, params.height, [&](const Part& part) {
        U8* block = HostAddress(tiled, toBlock ? tables.destination : tables.source, tiled.address + BlockOffset(tiled, part.blockX, part.blockY));
        U8* rows[MAX_BLOCK_ROWS];
        bool ready = block != nullptr;
        // Parts are counted in the tiled rectangle. A flip only changes which linear row belongs to each of its rows.
        const auto linearRow = [&](U32 row) { return flipped ? params.height - 1u - row : row; };

        for (U32 row = 0; ready && row < part.bottom - part.top; ++row)
        {
            const U64 at = linear.address + GpuCpuCopy::OffsetOf(linear, linearX + part.left, linearY + linearRow(part.top + row));

            rows[row] = HostSpan(linear, toBlock ? tables.source : tables.destination, at, static_cast<U64>(part.right - part.left) * tiled.bytesPerPixel);
            ready = rows[row] != nullptr;
        }

        const U32 left = (tiledX + part.left) % tiled.blockWidth;
        const U32 top = (tiledY + part.top) % tiled.blockHeight;

        if (ready && part.whole) move(block, rows);
        else if (ready) corner(block, rows, left, top, left + part.right - part.left, top + part.bottom - part.top);
        else if (toBlock || !flipped) CopyPart(params, tables, part.left, part.top, part.right, part.bottom);
        else CopyPart(params, tables, part.left, params.height - part.bottom, part.right, params.height - part.top);
    });
}

// Both sides are tiled, and block borders are in the same places.
static void CopySameBlocks(const CopyParams& params, const Tables& tables)
{
    const SurfaceLayout& source = params.source;
    const SurfaceLayout& destination = params.destination;
    const U32 shiftX = params.sourceX / source.blockWidth;
    const U32 shiftY = params.sourceY / source.blockHeight;
    const U32 firstX = params.destinationX / source.blockWidth;
    const U32 firstY = params.destinationY / source.blockHeight;

    ForEachBlock(destination, params.destinationX, params.destinationY, params.width, params.height, [&](const Part& part) {
        U8* to = part.whole ? HostAddress(destination, tables.destination, destination.address + BlockOffset(destination, part.blockX, part.blockY)) : nullptr;
        const U8* from = to != nullptr ? HostAddress(source, tables.source, source.address + BlockOffset(source, part.blockX - firstX + shiftX,
                                                                                                part.blockY - firstY + shiftY))
                                       : nullptr;

        if (from != nullptr) std::memmove(to, from, BLOCK_BYTES);
        else CopyPart(params, tables, part.left, part.top, part.right, part.bottom);
    });
}

// One sample on both sides.
static void CopyPlain(const CopyParams& params, const Tables& tables)
{
    const SurfaceLayout& source = params.source;
    const SurfaceLayout& destination = params.destination;

    if (source.tiled == 0u && destination.tiled == 0u) CopyRows(params, tables);
    else if (source.tiled == 0u || destination.tiled == 0u) CopyBlocks(params, tables);
    else if (!Flipped(params) && (params.sourceX - params.destinationX) % source.blockWidth == 0u && (params.sourceY - params.destinationY) % source.blockHeight == 0u)
        CopySameBlocks(params, tables);
    else CopyPart(params, tables, 0u, 0u, params.width, params.height);
}

// ---------------------------------------------------------------------------------------------------------------------------
// Samples in columns
// ---------------------------------------------------------------------------------------------------------------------------

// One texel for each `samples` of a row: their average, or the first one.
template <U32 BYTES>
static void ReduceRow(const U8* from, U8* to, U32 texels, U32 samples, bool average)
{
    U32 x = 0u;

#if defined(__aarch64__)
    if constexpr (BYTES <= 4u)
    {
        constexpr U32 LANES = 16u / BYTES;

        for (; samples == 4u && x + LANES <= texels; x += LANES)
        {
            const U8* const at = from + x * 4u * BYTES;
            uint8x16_t in[4];

            if constexpr (BYTES == 1u)
            {
                const uint8x16x4_t split = vld4q_u8(at);

                for (U32 index = 0; index < 4u; ++index) in[index] = split.val[index];
            }
            else if constexpr (BYTES == 2u)
            {
                const uint16x8x4_t split = vld4q_u16(reinterpret_cast<const uint16_t*>(at));

                for (U32 index = 0; index < 4u; ++index) in[index] = vreinterpretq_u8_u16(split.val[index]);
            }
            else
            {
                const uint32x4x4_t split = vld4q_u32(reinterpret_cast<const uint32_t*>(at));

                for (U32 index = 0; index < 4u; ++index) in[index] = vreinterpretq_u8_u32(split.val[index]);
            }

            if (average)
            {
                const uint16x8_t low = vaddq_u16(vaddl_u8(vget_low_u8(in[0]), vget_low_u8(in[1])), vaddl_u8(vget_low_u8(in[2]), vget_low_u8(in[3])));
                const uint16x8_t high = vaddq_u16(vaddl_high_u8(in[0], in[1]), vaddl_high_u8(in[2], in[3]));

                in[0] = vcombine_u8(vrshrn_n_u16(low, 2), vrshrn_n_u16(high, 2));
            }

            vst1q_u8(to + x * BYTES, in[0]);
        }
    }
#endif

    for (; x < texels; ++x)
    {
        const U8* const at = from + static_cast<std::size_t>(x) * samples * BYTES;

        if (!average)
        {
            std::memcpy(to + x * BYTES, at, BYTES);
            continue;
        }

        for (U32 byte = 0; byte < BYTES; ++byte)
        {
            U32 sum = samples / 2u;

            for (U32 index = 0; index < samples; ++index) sum += at[index * BYTES + byte];

            to[x * BYTES + byte] = static_cast<U8>(sum / samples);
        }
    }
}

template <U32 BYTES>
static void RepeatRow(const U8* from, U8* to, U32 texels, U32 samples)
{
    U32 x = 0u;

#if defined(__aarch64__)
    if constexpr (BYTES == 4u)
    {
        for (; samples == 4u && x + 4u <= texels; x += 4u)
        {
            const uint32x4_t in = vld1q_u32(reinterpret_cast<const uint32_t*>(from + x * 4u));
            const uint32x4x4_t out = { { in, in, in, in } };

            vst4q_u32(reinterpret_cast<uint32_t*>(to + x * 16u), out);
        }
    }
#endif

    for (; x < texels; ++x)
    {
        for (U32 index = 0; index < samples; ++index) std::memcpy(to + (static_cast<std::size_t>(x) * samples + index) * BYTES, from + x * BYTES, BYTES);
    }
}

using RowReduce = void (*)(const U8* from, U8* to, U32 texels, U32 samples, bool average);
using RowRepeat = void (*)(const U8* from, U8* to, U32 texels, U32 samples);

static RowReduce ReduceFor(U32 bytes)
{
    switch (bytes)
    {
        case 1u: return ReduceRow<1u>;
        case 2u: return ReduceRow<2u>;
        case 4u: return ReduceRow<4u>;
        case 8u: return ReduceRow<8u>;
        default: return ReduceRow<16u>;
    }
}

static RowRepeat RepeatFor(U32 bytes)
{
    switch (bytes)
    {
        case 1u: return RepeatRow<1u>;
        case 2u: return RepeatRow<2u>;
        case 4u: return RepeatRow<4u>;
        case 8u: return RepeatRow<8u>;
        default: return RepeatRow<16u>;
    }
}

static constexpr U32 SCRATCH_ROWS = 8u;
static constexpr U32 MAX_SAMPLES = 8u;

// A few rows of one page each, so that no texel crosses a border.
struct Scratch
{
    alignas(16) U8 texels[SCRATCH_ROWS][PAGE];
    U64 pages[SCRATCH_ROWS];
    SurfaceLayout layout;

    explicit Scratch(U32 bytes)
        : layout{}
    {
        for (U32 row = 0; row < SCRATCH_ROWS; ++row) pages[row] = reinterpret_cast<U64>(texels[row]);

        layout.pageCount = SCRATCH_ROWS;
        layout.pitch = static_cast<U32>(PAGE);
        layout.bytesPerPixel = bytes;
        layout.blockWidth = layout.blockHeight = 1u;
    }
};

// Goes through scratch memory in pieces: all samples of the source come in like texels, unreadable ones as the zeroes that the kernel
// counts them as, and all samples of the destination go out like texels.
static void CopySamples(const CopyParams& params, const U64* pages)
{
    const U32 bytes = params.destination.bytesPerPixel;
    const U32 columns = static_cast<U32>(PAGE) / (bytes * MAX_SAMPLES);
    const bool bySource = params.destination.tiled == 0u;
    // Pieces end where blocks do, on one side at least.
    const U32 x0 = bySource ? params.sourceX : params.destinationX;
    const U32 y0 = bySource && !Flipped(params) ? params.sourceY : params.destinationY;
    const RowReduce reduce = ReduceFor(bytes);
    const RowRepeat repeat = RepeatFor(bytes);
    Scratch in(bytes);
    Scratch out(bytes);

    for (U32 top = 0u, bottom = 0u; top < params.height; top = bottom)
    {
        bottom = std::min(params.height, top + SCRATCH_ROWS - (y0 + top) % SCRATCH_ROWS);

        for (U32 left = 0u, right = 0u; left < params.width; left = right)
        {
            right = std::min(params.width, left + columns - (x0 + left) % columns);

            const U32 texels = right - left;
            CopyParams load = {};

            load.source = params.source;
            load.destination = in.layout;
            load.sourceX = (params.sourceX + left) * params.sourceSamples;
            load.sourceY = params.sourceY + (Flipped(params) ? params.height - bottom : top);
            load.width = texels * params.sourceSamples;
            load.height = bottom - top;
            load.sourceSamples = load.destinationSamples = 1u;
            load.mode = params.mode & GpuMetalMsl::COPY_FLIP_Y;
            CopyPlain(load, Tables{ pages, in.pages });

            Scratch* ready = &in;

            if (params.sourceSamples != 1u)
            {
                const bool average = (params.mode & 0xFFu) == GpuMetalMsl::COPY_AVERAGE;

                for (U32 row = 0; row < load.height; ++row) reduce(in.texels[row], out.texels[row], texels, params.sourceSamples, average);

                ready = &out;
            }

            if (params.destinationSamples != 1u)
            {
                Scratch* const wide = ready == &in ? &out : &in;

                for (U32 row = 0; row < load.height; ++row) repeat(ready->texels[row], wide->texels[row], texels, params.destinationSamples);

                ready = wide;
            }

            CopyParams store = {};

            store.source = ready->layout;
            store.destination = params.destination;
            store.destinationX = (params.destinationX + left) * params.destinationSamples;
            store.destinationY = params.destinationY + top;
            store.width = texels * params.destinationSamples;
            store.height = load.height;
            store.sourceSamples = store.destinationSamples = 1u;
            CopyPlain(store, Tables{ ready->pages, pages });
        }
    }
}

static bool KnownSamples(U32 samples)
{
    return samples != 0u && samples <= MAX_SAMPLES && (samples & (samples - 1u)) == 0u;
}

static void CopySerial(const CopyParams& params, const U64* pages)
{
    const SurfaceLayout& source = params.source;
    const SurfaceLayout& destination = params.destination;
    const bool regular = KnownSamples(params.sourceSamples) && KnownSamples(params.destinationSamples) && source.bytesPerPixel == destination.bytesPerPixel &&
                         Regular(source) && Regular(destination) && Fits(params.sourceX, params.sourceY, params.width, params.height) &&
                         Fits(params.destinationX, params.destinationY, params.width, params.height);

    if (!regular) GpuCpuCopy::CopyTexels(params, pages);
    // With one sample the average is that sample.
    else if (params.sourceSamples == 1u && params.destinationSamples == 1u) CopyPlain(params, Tables{ pages, pages });
    else CopySamples(params, pages);
}

// `bytes` is a multiple of the texel size, and a texel starts at `to`.
static void FillSpan(U8* to, U64 bytes, const U8* pattern, const U8* mask, bool all)
{
    U64 done = 0u;

#if defined(__aarch64__)
    const uint8x16_t value = vld1q_u8(pattern);
    const uint8x16_t select = vld1q_u8(mask);

    for (; done + 16u <= bytes; done += 16u) vst1q_u8(to + done, all ? value : vbslq_u8(select, value, vld1q_u8(to + done)));
#endif

    for (; done < bytes; ++done)
    {
        if (mask[done % 16u] != 0u) to[done] = pattern[done % 16u];
    }
}

static void FillSerial(const FillParams& params, const U64* pages)
{
    const SurfaceLayout& surface = params.destination;
    const U32 bytes = surface.bytesPerPixel;

    if (!Regular(surface) || !Fits(params.x, params.y, params.width, params.height))
    {
        GpuCpuCopy::FillTexels(params, pages);

        return;
    }

    U8 pattern[16];
    U8 mask[16];
    bool all = true;

    for (U32 byte = 0; byte < 16u; ++byte)
    {
        pattern[byte] = params.packed[byte % bytes];
        mask[byte] = ((params.byteMask >> (byte % bytes)) & 1u) != 0u ? 0xFFu : 0u;
        all = all && mask[byte] != 0u;
    }

    if (surface.tiled != 0u)
    {
        ForEachBlock(surface, params.x, params.y, params.width, params.height, [&](const Part& part) {
            U8* block = part.whole ? HostAddress(surface, pages, surface.address + BlockOffset(surface, part.blockX, part.blockY)) : nullptr;

            if (block != nullptr) FillSpan(block, BLOCK_BYTES, pattern, mask, all);
            else FillPart(params, pages, part.left, part.top, part.right, part.bottom);
        });

        return;
    }

    for (U32 y = 0; y < params.height; ++y)
    {
        for (U32 x = 0; x < params.width;)
        {
            const U64 destination = surface.address + GpuCpuCopy::OffsetOf(surface, params.x + x, params.y + y);
            const U32 texels = static_cast<U32>(std::min<U64>((PAGE - (destination & (PAGE - 1u))) / bytes, params.width - x));

            if (texels == 0u)
            {
                FillPart(params, pages, x, y, x + 1u, y + 1u);
                ++x;
                continue;
            }

            U8* to = HostAddress(surface, pages, destination);

            if (to != nullptr) FillSpan(to, static_cast<U64>(texels) * bytes, pattern, mask, all);

            x += texels;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Several threads
// ---------------------------------------------------------------------------------------------------------------------------

// Waking a thread costs some 10 us, in which one alone moves about this much.
static constexpr U64 PARALLEL_BYTES = 256u * 1024u;
static constexpr U64 STRIP_BYTES = 128u * 1024u;

struct GpuCpuCopy::Pool::State
{
    std::mutex mutex;
    std::condition_variable ready;
    std::condition_variable done;
    std::vector<std::thread> helpers;
    void (*job)(const void* context, U32 strip) = nullptr;
    const void* context = nullptr;
    U32 strips = 0u;
    U32 next = 0u;
    U32 pending = 0u;
    bool stopping = false;

    // `lock` is held before and after.
    void Take(std::unique_lock<std::mutex>& lock)
    {
        while (next < strips)
        {
            const U32 strip = next++;
            const auto run = job;
            const void* const with = context;

            lock.unlock();
            run(with, strip);
            lock.lock();

            if (--pending == 0u) done.notify_one();
        }
    }

    void Help()
    {
        std::unique_lock<std::mutex> lock(mutex);

        while (true)
        {
            ready.wait(lock, [this] { return stopping || next < strips; });

            if (stopping) return;

            Take(lock);
        }
    }

    template <typename Work>
    void Run(U32 count, const Work& work)
    {
        std::unique_lock<std::mutex> lock(mutex);

        job = [](const void* with, U32 strip) { (*static_cast<const Work*>(with))(strip); };
        context = &work;
        next = 0u;
        strips = pending = count;
        ready.notify_all();
        Take(lock);
        done.wait(lock, [this] { return pending == 0u; });
        next = strips = 0u;
    }
};

GpuCpuCopy::Pool::Pool(U32 threads)
    : state(new State)
{
    for (U32 index = 1; index < threads; ++index) state->helpers.emplace_back(&State::Help, state);
}

GpuCpuCopy::Pool::~Pool()
{
    {
        std::lock_guard<std::mutex> lock(state->mutex);

        state->stopping = true;
    }

    state->ready.notify_all();

    for (std::thread& helper : state->helpers) helper.join();

    delete state;
}

// The CPUs that the cgroup allows, rounded down, or 0 without a limit. hardware_concurrency() ignores it.
static U32 QuotaCpus()
{
    unsigned long long quota = 0, period = 0;
    std::FILE* const file = std::fopen("/sys/fs/cgroup/cpu.max", "re");

    if (file == nullptr) return 0u;

    const int fields = std::fscanf(file, "%llu %llu", &quota, &period);

    std::fclose(file);

    return fields == 2 && period != 0u ? static_cast<U32>(std::clamp(quota / period, 1ull, 4096ull)) : 0u;
}

U32 GpuCpuCopy::DefaultThreads()
{
    const U32 host = std::thread::hardware_concurrency();
    const U32 quota = QuotaCpus();

    // The threads that draw have nothing to do while the queue waits for a copy, but the guest's cores do.
    return std::clamp((quota != 0u ? std::min(host, quota) : host) / 2u, 1u, MAX_THREADS);
}

// Splits `height` rows of `rowBytes` into strips. The first border and the distance between them are such that every strip after the
// first starts at a multiple of `unit`, counted from the surface's row 0. `step` is 0 if one thread should do it all.
struct Strips
{
    U32 first;
    U32 step;
    U32 count;
    U32 height;

    U32 Top(U32 strip) const { return strip == 0u ? 0u : first + (strip - 1u) * step; }
    U32 Bottom(U32 strip) const { return strip + 1u == count ? height : first + strip * step; }
};

static Strips SplitRows(U64 rowBytes, U32 y, U32 height, U32 unit, std::size_t helpers)
{
    const U64 bytes = rowBytes * height;

    if (helpers == 0u || bytes < PARALLEL_BYTES || unit == 0u) return Strips{ height, 0u, 1u, height };

    const U64 wanted = std::min<U64>(bytes / STRIP_BYTES, (helpers + 1u) * 2u);
    const U32 step = static_cast<U32>((height / wanted + unit) / unit * unit);
    const U32 first = step - y % unit;

    if (first >= height) return Strips{ height, 0u, 1u, height };

    return Strips{ first, step, 1u + (height - first + step - 1u) / step, height };
}

// A whole number of 4 KB pages has four rows of blocks, so no page is written by two threads.
static U32 StripUnit(const SurfaceLayout& surface)
{
    return surface.tiled != 0u ? 4u * surface.blockHeight : 1u;
}

static bool Apart(const SurfaceLayout& left, const SurfaceLayout& right)
{
    return left.pageBase + left.pageCount * PAGE <= right.pageBase || right.pageBase + right.pageCount * PAGE <= left.pageBase;
}

void GpuCpuCopy::Copy(const CopyParams& params, const U64* pages, Pool* pool)
{
    const std::size_t helpers = pool != nullptr && Apart(params.source, params.destination) ? pool->state->helpers.size() : 0u;
    // Borders fit the tiled side, or a tiled destination if both are.
    const bool bySource = params.destination.tiled == 0u && params.source.tiled != 0u && !Flipped(params);
    const Strips strips = SplitRows(static_cast<U64>(params.width) * std::max(params.sourceSamples, params.destinationSamples) * params.destination.bytesPerPixel,
                                    bySource ? params.sourceY : params.destinationY, params.height,
                                    StripUnit(bySource ? params.source : params.destination), helpers);

    if (strips.count == 1u)
    {
        CopySerial(params, pages);

        return;
    }

    pool->state->Run(strips.count, [&](U32 strip) {
        CopyParams part = params;
        const U32 top = strips.Top(strip);
        const U32 bottom = strips.Bottom(strip);

        part.destinationY += top;
        part.sourceY += Flipped(params) ? params.height - bottom : top;
        part.height = bottom - top;
        CopySerial(part, pages);
    });
}

void GpuCpuCopy::Fill(const FillParams& params, const U64* pages, Pool* pool)
{
    const Strips strips = SplitRows(static_cast<U64>(params.width) * params.destination.bytesPerPixel, params.y, params.height,
                                    StripUnit(params.destination), pool != nullptr ? pool->state->helpers.size() : 0u);

    if (strips.count == 1u)
    {
        FillSerial(params, pages);

        return;
    }

    pool->state->Run(strips.count, [&](U32 strip) {
        FillParams part = params;

        part.y += strips.Top(strip);
        part.height = strips.Bottom(strip) - strips.Top(strip);
        FillSerial(part, pages);
    });
}
