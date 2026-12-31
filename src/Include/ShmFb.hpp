#pragma once

// Shared framebuffer ring, POSIX shm object "/dm2q-<slot>-fb" (/dev/shm/dm2q-<slot>-fb on Linux).
//
//   [0, headerBytes)                       ShmFbHeader, zero padded
//   headerBytes + slot * stride * height   pixels of ring slot 0 .. ringSlots - 1
//
// One writer (the emulator), any number of readers, little-endian, no pointers. Usable from C11 and C++20.
//
// frameSeq is a seqlock over the metadata: 0 = no frame yet, odd = metadata is changing, even = published.
// Completed frames = frameSeq / 2. C++ code should use ShmFb::Publish / ReadFrame / StillIntact below.
//
// Writer, per frame: draw into slot (activeSlot + 1) % ringSlots, then frameSeq + 1 (odd), update
//   frameTimestampNs / frameHash64 / dirtyHint / activeSlot, then frameSeq + 1 (even).
// Reader: load frameSeq = s and retry while odd; read the metadata; retry if frameSeq moved. Then copy the
//   activeSlot pixels and reload frameSeq: the copy is intact if it is s or s + 1, because the writer only
//   returns to that slot after publishing the other one (s + 2). wait_frame_changed needs no pixels at all:
//   poll frameSeq, then compare frameHash64.
//
// Lazy scanout (SHMFB_FLAG_LAZY_SCANOUT): read-only viewers can send "fb-demand [ms]" to the Linux control socket.
//   Readers with write access can keep demandDeadlineNs about 2 s ahead of CLOCK_MONOTONIC (live viewers) or increment
//   demandRequestSeq and wait for frameSeq to advance (one-shot readers). Without the flag every commit is drawn.
//   commitSeq keeps counting either way. Bytes 68 and up were reserved, zero and ignored in older builds, so the
//   version is unchanged.
//
// Current screen (SHMFB_FLAG_CURRENT): a frame that answers demandRequestSeq is new, but not its content. It shows what the panel shows, and
//   the guest may have drawn something newer that the GPU has not finished. A reader that must not take that for the current screen
//   increments currentRequestSeq and waits until currentAnswerSeq has reached it. Then the published frame is from after the request, and
//   so is its content, unless the guest had nothing newer. A panel that is off gives a black frame. Without the flag, the writer cannot tell.
//
// Encoder pictures (SHMFB_FLAG_EXT): ShmFbExt follows the header at byte 128, and NV12 slots follow the RGBA ones. While
//   ShmFbExt.available is set, a video encoder can lease NV12 pictures of the height it wants instead of RGBA ones: they are scaled
//   and converted once, by the GPU or else the emulator's CPU, and are a tenth of the size. Such a lease alone publishes no RGBA frames,
//   so frameSeq stands still.
//   One height is served at a time; whoever finds another one leased uses RGBA. nv12Seq works like frameSeq, for the nv12* fields.
//   BT.709, limited range, `width * height` luma bytes and then the interleaved Cb and Cr, without row padding.
//
// Setup: the writer does shm_open + ftruncate(ShmFbTotalBytes) + ShmFb::Create, which stores magic last.
// Readers must check ShmFb::Valid first. For a resolution change the writer shm_unlinks and creates a new
// object; readers notice by comparing st_ino.

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#include <atomic>
typedef std::atomic<uint64_t> ShmFbAtomicU64;
typedef std::atomic<uint32_t> ShmFbAtomicU32;
#else
#include <stdatomic.h>
typedef _Atomic uint64_t ShmFbAtomicU64;
typedef _Atomic uint32_t ShmFbAtomicU32;
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSSE3__)
#include <tmmintrin.h>
#endif

#define SHMFB_MAGIC 0x444D325146423031ULL /* integer value; the bytes in memory are "10BFQ2MD" */
#define SHMFB_VERSION 1u
#define SHMFB_FORMAT_RGBA8888 1u /* bytes in memory: R G B A */
#define SHMFB_FORMAT_BGRA8888 2u /* bytes in memory: B G R A */
#define SHMFB_RING_SLOTS 2u
#define SHMFB_HEADER_BYTES 4096u
#define SHMFB_BYTES_PER_PIXEL 4u
#define SHMFB_FLAG_LAZY_SCANOUT (1u << 0) /* frames are drawn only on demand */
#define SHMFB_FLAG_EXT (1u << 1)          /* ShmFbExt is present at SHMFB_EXT_OFFSET */
#define SHMFB_FLAG_CURRENT (1u << 2)      /* currentRequestSeq is answered */
#define SHMFB_EXT_OFFSET 128u
#define SHMFB_EXT_VERSION 1u
#define SHMFB_NV12_SLOTS 2u
#define SHMFB_NAME_FORMAT "/dm2q-%s-fb" /* shm_open name; argument is the slot name */

typedef struct ShmFbHeader
{
    ShmFbAtomicU64 magic;            /*  0 SHMFB_MAGIC, stored last */
    uint32_t version;                /*  8 SHMFB_VERSION */
    uint32_t width;                  /* 12 pixels */
    uint32_t height;                 /* 16 pixels */
    uint32_t stride;                 /* 20 bytes per row, >= width * 4 */
    uint32_t format;                 /* 24 SHMFB_FORMAT_* */
    uint32_t ringSlots;              /* 28 SHMFB_RING_SLOTS */
    ShmFbAtomicU64 frameSeq;         /* 32 see the protocol above */
    ShmFbAtomicU64 frameTimestampNs; /* 40 CLOCK_MONOTONIC */
    ShmFbAtomicU64 frameHash64;      /* 48 ShmFbSampleHash() of the published slot */
    ShmFbAtomicU32 activeSlot;       /* 56 last published slot */
    ShmFbAtomicU32 dirtyHint;        /* 60 0 = unknown/full frame, else approximate changed rows */
    uint32_t headerBytes;            /* 64 offset of slot 0, multiple of 4096 */
    ShmFbAtomicU32 flags;            /* 68 SHMFB_FLAG_* */
    ShmFbAtomicU64 demandDeadlineNs; /* 72 CLOCK_MONOTONIC ns; live viewers heartbeat now + 2s */
    ShmFbAtomicU64 demandRequestSeq; /* 80 incremented by one-shot readers (a screenshot) */
    ShmFbAtomicU64 commitSeq;        /* 88 incremented by the emulator on every MDSS commit, drawn or not */
    ShmFbAtomicU64 skippedCommits;   /* 96 MDSS commits not drawn: no viewer, or more than viewers are shown */
    ShmFbAtomicU64 currentRequestSeq; /* 104 incremented by readers that need the current screen, see SHMFB_FLAG_CURRENT */
    ShmFbAtomicU64 currentAnswerSeq; /* 112 the last of these requests that has it */
    uint32_t reserved[2];            /* 120 zero; pads to 128 */
} ShmFbHeader;

typedef struct ShmFbExt
{
    uint32_t version;                  /*   0 SHMFB_EXT_VERSION */
    uint32_t nv12Slots;                /*   4 SHMFB_NV12_SLOTS */
    uint64_t nv12Offset;               /*   8 of slot 0, from the start of the object */
    uint64_t nv12SlotBytes;            /*  16 distance between slots: room for a picture of the panel's size */
    ShmFbAtomicU64 nv12Seq;            /*  24 see frameSeq */
    ShmFbAtomicU64 nv12TimestampNs;    /*  32 CLOCK_MONOTONIC */
    ShmFbAtomicU64 nv12Commit;         /*  40 the display commit it shows */
    ShmFbAtomicU32 nv12Slot;           /*  48 last published slot */
    ShmFbAtomicU32 nv12Width;          /*  52 pixels, a multiple of 4 */
    ShmFbAtomicU32 nv12Height;         /*  56 pixels, even */
    ShmFbAtomicU32 nv12RequestHeight;  /*  60 the nv12WantedHeight this picture answers */
    ShmFbAtomicU32 available;          /*  64 1 while the emulator can make NV12 pictures */
    ShmFbAtomicU32 nv12WantedHeight;   /*  68 written by the encoder; 0 is the panel's own */
    ShmFbAtomicU64 nv12DeadlineNs;     /*  72 CLOCK_MONOTONIC ns; the encoder's lease, like demandDeadlineNs */
    uint32_t reserved[12];             /*  80 zero; pads to 128 */
} ShmFbExt;

#ifdef __cplusplus
#define SHMFB_STATIC_ASSERT static_assert
#else
#define SHMFB_STATIC_ASSERT _Static_assert
#endif
SHMFB_STATIC_ASSERT(sizeof(ShmFbHeader) == 128, "ShmFbHeader layout is shared between processes");
SHMFB_STATIC_ASSERT(offsetof(ShmFbHeader, frameSeq) == 32, "ShmFbHeader layout is shared between processes");
SHMFB_STATIC_ASSERT(offsetof(ShmFbHeader, activeSlot) == 56, "ShmFbHeader layout is shared between processes");
SHMFB_STATIC_ASSERT(offsetof(ShmFbHeader, headerBytes) == 64, "ShmFbHeader layout is shared between processes");
SHMFB_STATIC_ASSERT(offsetof(ShmFbHeader, flags) == 68, "ShmFbHeader layout is shared between processes");
SHMFB_STATIC_ASSERT(offsetof(ShmFbHeader, demandDeadlineNs) == 72, "ShmFbHeader layout is shared between processes");
SHMFB_STATIC_ASSERT(offsetof(ShmFbHeader, demandRequestSeq) == 80, "ShmFbHeader layout is shared between processes");
SHMFB_STATIC_ASSERT(offsetof(ShmFbHeader, commitSeq) == 88, "ShmFbHeader layout is shared between processes");
SHMFB_STATIC_ASSERT(offsetof(ShmFbHeader, skippedCommits) == 96, "ShmFbHeader layout is shared between processes");
SHMFB_STATIC_ASSERT(offsetof(ShmFbHeader, currentRequestSeq) == 104, "ShmFbHeader layout is shared between processes");
SHMFB_STATIC_ASSERT(offsetof(ShmFbHeader, currentAnswerSeq) == 112, "ShmFbHeader layout is shared between processes");
SHMFB_STATIC_ASSERT(sizeof(ShmFbExt) == 128, "ShmFbExt layout is shared between processes");
SHMFB_STATIC_ASSERT(offsetof(ShmFbExt, nv12Seq) == 24, "ShmFbExt layout is shared between processes");
SHMFB_STATIC_ASSERT(offsetof(ShmFbExt, nv12Slot) == 48, "ShmFbExt layout is shared between processes");
SHMFB_STATIC_ASSERT(offsetof(ShmFbExt, available) == 64, "ShmFbExt layout is shared between processes");
SHMFB_STATIC_ASSERT(offsetof(ShmFbExt, nv12DeadlineNs) == 72, "ShmFbExt layout is shared between processes");
#ifdef __cplusplus
static_assert(ShmFbAtomicU64::is_always_lock_free && ShmFbAtomicU32::is_always_lock_free, "shared-memory atomics must be lock-free");
#endif

static inline uint64_t ShmFbSlotBytes(uint32_t stride, uint32_t height)
{
    return (uint64_t)stride * height;
}

static inline uint64_t ShmFbTotalBytes(uint32_t stride, uint32_t height, uint32_t ringSlots)
{
    return SHMFB_HEADER_BYTES + ShmFbSlotBytes(stride, height) * ringSlots;
}

static inline uint64_t ShmFbNv12Bytes(uint32_t width, uint32_t height)
{
    return (uint64_t)width * height * 3u / 2u;
}

/* The size of the NV12 picture for `wanted` rows: never enlarged, even, and a width that is a multiple of 4. 0 is the panel's size. */
static inline void ShmFbNv12Size(uint32_t width, uint32_t height, uint32_t wanted, uint32_t* outWidth, uint32_t* outHeight)
{
    const uint32_t rows = (wanted == 0 || wanted > height ? height : wanted) & ~1u;
    const uint32_t columns = height == 0 ? 0 : (uint32_t)(((uint64_t)width * rows / height + 2u) & ~(uint64_t)3u);

    *outWidth = columns < 4u ? 4u : columns > width ? width & ~3u : columns;
    *outHeight = rows < 2u ? 2u : rows;
}

/* Averages the source pixels under one output pixel, each weighted by how much of it is covered. Exact, because the GPU's version has to
   give the same bytes. Sums stay below 2^32 for pictures of up to 4096x4096. */
static inline void ShmFbBoxPixel(const uint8_t* rgba, uint32_t stride, uint32_t width, uint32_t height, uint32_t outWidth,
                                 uint32_t outHeight, uint32_t x, uint32_t y, uint32_t rgb[3])
{
    const uint32_t left = x * width, right = left + width, top = y * height, bottom = top + height;
    const uint32_t area = width * height;
    uint32_t sums[3] = { area / 2u, area / 2u, area / 2u };
    uint32_t row, column, channel;

    for (row = top / outHeight; row * outHeight < bottom; ++row)
    {
        const uint32_t from = row * outHeight > top ? row * outHeight : top;
        const uint32_t to = (row + 1u) * outHeight < bottom ? (row + 1u) * outHeight : bottom;

        for (column = left / outWidth; column * outWidth < right; ++column)
        {
            const uint32_t start = column * outWidth > left ? column * outWidth : left;
            const uint32_t end = (column + 1u) * outWidth < right ? (column + 1u) * outWidth : right;
            const uint8_t* pixel = rgba + (uint64_t)row * stride + (uint64_t)column * SHMFB_BYTES_PER_PIXEL;

            for (channel = 0; channel < 3u; ++channel) sums[channel] += (to - from) * (end - start) * pixel[channel];
        }
    }

    for (channel = 0; channel < 3u; ++channel) rgb[channel] = sums[channel] / area;
}

/* Scales and converts one picture to NV12: BT.709, limited range. outWidth and outHeight come from ShmFbNv12Size. This is the
   reference: the GPU's shader and the NEON code below give the same bytes. `format` is SHMFB_FORMAT_*. */
static inline void ShmFbConvertNv12Scalar(uint32_t format, const uint8_t* pixels, uint32_t stride, uint32_t width, uint32_t height,
                                          uint32_t outWidth, uint32_t outHeight, uint8_t* nv12)
{
    const uint32_t red = format == SHMFB_FORMAT_BGRA8888 ? 2u : 0u, blue = 2u - red;
    uint8_t* chroma = nv12 + (uint64_t)outWidth * outHeight;
    uint32_t x, y, corner, channel;

    for (y = 0; y < outHeight; y += 2u)
    {
        for (x = 0; x < outWidth; x += 2u)
        {
            int32_t sums[3] = { 0, 0, 0 };

            for (corner = 0; corner < 4u; ++corner)
            {
                const uint32_t column = x + (corner & 1u), row = y + (corner >> 1);
                uint32_t rgb[3];

                ShmFbBoxPixel(pixels, stride, width, height, outWidth, outHeight, column, row, rgb);
                nv12[(uint64_t)row * outWidth + column] = (uint8_t)((11966u * rgb[red] + 40254u * rgb[1] + 4064u * rgb[blue] + 1081344u) >> 16);
                for (channel = 0; channel < 3u; ++channel) sums[channel] += (int32_t)rgb[channel];
            }

            chroma[(uint64_t)(y / 2u) * outWidth + x] = (uint8_t)((-6596 * sums[red] - 22188 * sums[1] + 28784 * sums[blue] + 33685504) >> 18);
            chroma[(uint64_t)(y / 2u) * outWidth + x + 1u] = (uint8_t)((28784 * sums[red] - 26145 * sums[1] - 2639 * sums[blue] + 33685504) >> 18);
        }
    }
}

static inline void ShmFbBgraToRgbaScalar(const uint8_t* bgra, uint64_t count, uint8_t* rgba)
{
    uint64_t index;

    for (index = 0; index < count; ++index, bgra += 4, rgba += 4)
    {
        const uint8_t blue = bgra[0], green = bgra[1], red = bgra[2];

        rgba[0] = red;
        rgba[1] = green;
        rgba[2] = blue;
        rgba[3] = 0xFFu;
    }
}

#if defined(__aarch64__)
/* The NEON code below gives ShmFbConvertNv12Scalar's bytes. A picture it does not take goes to the scalar code: over 4096 pixels wide
   or high, enlarged, under 16 pixels wide in the output, odd output sizes, or a reduced area (see ShmFbScale) over 2^22. */
#define SHMFB_NEON_MAX_SIDE 4096u
#define SHMFB_NEON_MAX_AREA (1u << 22)
#define SHMFB_NEON_MAX_TAPS 5u
#define SHMFB_NEON_MAX_BLOCKS 512u
#define SHMFB_NEON_ROW (SHMFB_NEON_MAX_SIDE + 32u) /* room to load and store whole vectors at the end of a row */

/* One source column for each output pixel of a block: where its bytes are among the block's columns, and its weight. */
typedef struct ShmFbTap
{
    uint8_t bytes[16];
    uint16_t weights[8];
} ShmFbTap;

/* The box filter with both ratios in lowest terms. Dividing sums, area / 2 and area by a common factor changes no quotient:
   floor((g * s + floor(g * a / 2)) / (g * a)) = floor((s + floor(a / 2)) / a) for whole numbers. */
typedef struct ShmFbScale
{
    uint32_t width, height, outWidth, outHeight; /* the picture's */
    uint32_t acrossIn, acrossOut;                /* width : outWidth. A source column is acrossOut wide, an output pixel acrossIn */
    uint32_t downIn, downOut;                    /* height : outHeight */
    uint32_t area;                               /* acrossIn * downIn, the sum of an output pixel's weights */
    uint32_t reciprocal, shift;                  /* see ShmFbReciprocal */
    uint32_t taps, lanes, tables;                /* source columns per output pixel, output pixels per block, registers per block */
    uint16_t columns[SHMFB_NEON_MAX_BLOCKS];     /* the first source column of each block */
    ShmFbTap tap[SHMFB_NEON_MAX_BLOCKS * SHMFB_NEON_MAX_TAPS];
} ShmFbScale;

static inline uint32_t ShmFbGcd(uint32_t a, uint32_t b)
{
    while (b != 0u)
    {
        const uint32_t rest = a % b;

        a = b;
        b = rest;
    }

    return a;
}

/* Finds m and s with floor(n / area) == (n * m) >> (bits + s) for every sum n <= 255 * area + area / 2, m < 2^bits; returns 0 if there
   are none of this form. With k = bits + s and m = ceil(2^k / area) = (2^k + e) / area, 0 <= e < area:
     n * m / 2^k = n / area + n * e / (area * 2^k)
   n / area is at least 1 / area below the next whole number, so the floor is right as long as n * e < 2^k, which is checked here. For
   bits = 31, 2^k >= 2^30 * area, so it holds whenever 255.5 * area < 2^30: for every area up to 2^22. */
static inline int ShmFbReciprocal(uint32_t area, uint32_t bits, uint32_t* reciprocal, uint32_t* shift)
{
    uint32_t log = 1u;
    uint64_t power, rounded;

    while (((uint64_t)1u << log) < area) ++log;

    power = (uint64_t)1u << (bits + log - 1u);
    rounded = (power + area - 1u) / area;
    *reciprocal = (uint32_t)rounded;
    *shift = log - 1u;

    return area >= 2u && rounded < ((uint64_t)1u << bits) && (255u * (uint64_t)area + area / 2u) * (rounded * area - power) < power;
}

/* Fills in the taps for blocks of `lanes` output pixels, whose source columns are looked up in at most four registers. */
static inline int ShmFbScaleTaps(ShmFbScale* scale, uint32_t lanes)
{
    const uint32_t in = scale->acrossIn, out = scale->acrossOut, size = 16u / lanes;
    const uint32_t blocks = (scale->outWidth + lanes - 1u) / lanes;
    const uint32_t columns = (lanes * in + 2u * out - 2u) / out; /* the most that a block can touch */
    uint32_t block, tap, lane, byte;

    scale->lanes = lanes;
    scale->taps = (in + 2u * out - 2u) / out;
    scale->tables = columns * size <= 32u ? 2u : 4u;

    if (columns * size > 64u || scale->taps > SHMFB_NEON_MAX_TAPS || blocks > SHMFB_NEON_MAX_BLOCKS) return 0;

    for (block = 0; block < blocks; ++block)
    {
        const uint32_t base = block * lanes * in / out;

        scale->columns[block] = (uint16_t)base;

        for (tap = 0; tap < scale->taps; ++tap)
        {
            ShmFbTap* entry = &scale->tap[block * scale->taps + tap];

            for (lane = 0; lane < 8u; ++lane) entry->weights[lane] = 0;

            for (lane = 0; lane < lanes; ++lane)
            {
                const uint32_t left = (block * lanes + lane) * in, right = left + in, column = left / out + tap;
                const uint32_t start = column * out > left ? column * out : left;
                const uint32_t end = (column + 1u) * out < right ? (column + 1u) * out : right;
                const int used = block * lanes + lane < scale->outWidth && start < end;

                if (used) entry->weights[lane] = (uint16_t)(end - start);
                for (byte = 0; byte < size; ++byte) entry->bytes[lane * size + byte] = (uint8_t)((used ? column - base : 0u) * size + byte);
            }
        }
    }

    return 1;
}

/* The source rows under output row y: the first one, how many, and the weight of each. Returns the count. */
static inline uint32_t ShmFbScaleRows(const ShmFbScale* scale, uint32_t y, uint32_t* first)
{
    *first = y * scale->downIn / scale->downOut;

    return ((y + 1u) * scale->downIn + scale->downOut - 1u) / scale->downOut - *first;
}

static inline uint32_t ShmFbRowWeight(const ShmFbScale* scale, uint32_t y, uint32_t row)
{
    const uint32_t top = y * scale->downIn, bottom = top + scale->downIn;
    const uint32_t from = row * scale->downOut > top ? row * scale->downOut : top;
    const uint32_t to = (row + 1u) * scale->downOut < bottom ? (row + 1u) * scale->downOut : bottom;

    return to - from;
}

/* Adds up the source rows under output row y, by channel. For downIn <= 256: weights fit 8 bits and sums 16. */
static inline void ShmFbSumRows16(const ShmFbScale* scale, const uint8_t* pixels, uint32_t stride, uint32_t y,
                                  uint16_t sums[3][SHMFB_NEON_ROW])
{
    uint32_t first, column, index;
    const uint32_t rows = ShmFbScaleRows(scale, y, &first);
    const uint8_t* top = pixels + (uint64_t)first * stride;
    uint8_t weights[256];

    for (index = 0; index < rows; ++index) weights[index] = (uint8_t)ShmFbRowWeight(scale, y, first + index);

    for (column = 0; column < scale->width; column += 16u)
    {
        /* The last block ends with the row, over pixels already done. */
        const uint32_t x = column + 16u <= scale->width ? column : scale->width - 16u;
        const uint8_t* line = top + (uint64_t)x * SHMFB_BYTES_PER_PIXEL;
        uint8x16x4_t p = vld4q_u8(line);
        uint8x16_t weight = vdupq_n_u8(weights[0]);
        uint16x8_t a0 = vmull_u8(vget_low_u8(p.val[0]), vget_low_u8(weight)), a1 = vmull_high_u8(p.val[0], weight);
        uint16x8_t b0 = vmull_u8(vget_low_u8(p.val[1]), vget_low_u8(weight)), b1 = vmull_high_u8(p.val[1], weight);
        uint16x8_t c0 = vmull_u8(vget_low_u8(p.val[2]), vget_low_u8(weight)), c1 = vmull_high_u8(p.val[2], weight);

        for (index = 1; index < rows; ++index)
        {
            p = vld4q_u8(line + (uint64_t)index * stride);
            weight = vdupq_n_u8(weights[index]);
            a0 = vmlal_u8(a0, vget_low_u8(p.val[0]), vget_low_u8(weight));
            a1 = vmlal_high_u8(a1, p.val[0], weight);
            b0 = vmlal_u8(b0, vget_low_u8(p.val[1]), vget_low_u8(weight));
            b1 = vmlal_high_u8(b1, p.val[1], weight);
            c0 = vmlal_u8(c0, vget_low_u8(p.val[2]), vget_low_u8(weight));
            c1 = vmlal_high_u8(c1, p.val[2], weight);
        }

        vst1q_u16(sums[0] + x, a0);
        vst1q_u16(sums[0] + x + 8u, a1);
        vst1q_u16(sums[1] + x, b0);
        vst1q_u16(sums[1] + x + 8u, b1);
        vst1q_u16(sums[2] + x, c0);
        vst1q_u16(sums[2] + x + 8u, c1);
    }
}

/* The same with 32-bit sums, for any ratio. */
static inline void ShmFbSumRows32(const ShmFbScale* scale, const uint8_t* pixels, uint32_t stride, uint32_t y,
                                  uint32_t sums[3][SHMFB_NEON_ROW])
{
    uint32_t first, column, index, channel;
    const uint32_t rows = ShmFbScaleRows(scale, y, &first);

    for (index = 0; index < rows; ++index)
    {
        const uint16_t weight = (uint16_t)ShmFbRowWeight(scale, y, first + index);
        const uint8_t* line = pixels + (uint64_t)(first + index) * stride;

        for (column = 0; column + 8u <= scale->width; column += 8u)
        {
            const uint8x8x4_t p = vld4_u8(line + (uint64_t)column * SHMFB_BYTES_PER_PIXEL);

            for (channel = 0; channel < 3u; ++channel)
            {
                uint32_t* sum = sums[channel] + column;
                const uint16x8_t value = vmovl_u8(p.val[channel]);
                const uint32x4_t low = index == 0u ? vdupq_n_u32(0) : vld1q_u32(sum);
                const uint32x4_t high = index == 0u ? vdupq_n_u32(0) : vld1q_u32(sum + 4);

                vst1q_u32(sum, vmlal_n_u16(low, vget_low_u16(value), weight));
                vst1q_u32(sum + 4, vmlal_high_n_u16(high, value, weight));
            }
        }

        for (; column < scale->width; ++column)
        {
            for (channel = 0; channel < 3u; ++channel)
                sums[channel][column] = (index == 0u ? 0u : sums[channel][column]) +
                                        (uint32_t)weight * line[(uint64_t)column * SHMFB_BYTES_PER_PIXEL + channel];
        }
    }
}

static inline uint8x16_t ShmFbLookUp(uint8x16x4_t columns, uint32_t tables, const uint8_t* bytes)
{
    uint8x16x2_t two;

    if (tables != 2u) return vqtbl4q_u8(columns, vld1q_u8(bytes));

    two.val[0] = columns.val[0];
    two.val[1] = columns.val[1];

    return vqtbl2q_u8(two, vld1q_u8(bytes));
}

static inline uint8x16x4_t ShmFbLoadColumns(const uint8_t* columns, uint32_t tables)
{
    uint8x16x4_t loaded;

    loaded.val[0] = vld1q_u8(columns);
    loaded.val[1] = vld1q_u8(columns + 16);
    loaded.val[2] = tables == 2u ? loaded.val[0] : vld1q_u8(columns + 32);
    loaded.val[3] = tables == 2u ? loaded.val[0] : vld1q_u8(columns + 48);

    return loaded;
}

/* Turns one channel's column sums into output pixels, eight at a time, when everything fits 16 bits: area <= 256.
   `taps` and `tables` are the scale's. They are parameters so that ShmFbSumColumns can make them constants. */
static inline void ShmFbSumColumns16(const ShmFbScale* scale, uint32_t taps, uint32_t tables, const uint16_t* sums, uint8_t* out)
{
    const uint16x8_t half = vdupq_n_u16((uint16_t)(scale->area / 2u)), reciprocal = vdupq_n_u16((uint16_t)scale->reciprocal);
    const int16x8_t shift = vdupq_n_s16((int16_t)-(int32_t)scale->shift);
    const uint32_t outWidth = scale->outWidth;
    const ShmFbTap* entry = scale->tap;
    uint32_t block, tap;

    for (block = 0; block * 8u < outWidth; ++block)
    {
        const uint8x16x4_t columns = ShmFbLoadColumns((const uint8_t*)(sums + scale->columns[block]), tables);
        uint16x8_t sum = half, high;

        for (tap = 0; tap < taps; ++tap, ++entry)
            sum = vmlaq_u16(sum, vreinterpretq_u16_u8(ShmFbLookUp(columns, tables, entry->bytes)), vld1q_u16(entry->weights));

        high = vuzp2q_u16(vreinterpretq_u16_u32(vmull_u16(vget_low_u16(sum), vget_low_u16(reciprocal))),
                          vreinterpretq_u16_u32(vmull_high_u16(sum, reciprocal)));
        vst1_u8(out + block * 8u, vmovn_u16(vshlq_u16(high, shift)));
    }
}

/* floor(sum / area) by ShmFbReciprocal's 31-bit pair. */
static inline uint32x4_t ShmFbDivide(uint32x4_t sum, int32x4_t reciprocal, int32x4_t shift)
{
    return vshlq_u32(vreinterpretq_u32_s32(vqdmulhq_s32(vreinterpretq_s32_u32(sum), reciprocal)), shift);
}

/* The same with 16-bit column sums and 32-bit totals. */
static inline void ShmFbSumColumns32(const ShmFbScale* scale, uint32_t taps, uint32_t tables, const uint16_t* sums, uint8_t* out)
{
    const uint32x4_t half = vdupq_n_u32(scale->area / 2u);
    const int32x4_t reciprocal = vdupq_n_s32((int32_t)scale->reciprocal), shift = vdupq_n_s32(-(int32_t)scale->shift);
    const uint32_t outWidth = scale->outWidth;
    const ShmFbTap* entry = scale->tap;
    uint32_t block, tap;

    for (block = 0; block * 8u < outWidth; ++block)
    {
        const uint8x16x4_t columns = ShmFbLoadColumns((const uint8_t*)(sums + scale->columns[block]), tables);
        uint32x4_t low = half, high = half;

        for (tap = 0; tap < taps; ++tap, ++entry)
        {
            const uint16x8_t value = vreinterpretq_u16_u8(ShmFbLookUp(columns, tables, entry->bytes));
            const uint16x8_t weight = vld1q_u16(entry->weights);

            low = vmlal_u16(low, vget_low_u16(value), vget_low_u16(weight));
            high = vmlal_high_u16(high, value, weight);
        }

        vst1_u8(out + block * 8u, vmovn_u16(vuzp1q_u16(vreinterpretq_u16_u32(ShmFbDivide(low, reciprocal, shift)),
                                                       vreinterpretq_u16_u32(ShmFbDivide(high, reciprocal, shift)))));
    }
}

/* The same with 32-bit column sums, four at a time. */
static inline void ShmFbSumWideColumns(const ShmFbScale* scale, uint32_t taps, uint32_t tables, const uint32_t* sums, uint8_t* out)
{
    const uint32x4_t half = vdupq_n_u32(scale->area / 2u);
    const int32x4_t reciprocal = vdupq_n_s32((int32_t)scale->reciprocal), shift = vdupq_n_s32(-(int32_t)scale->shift);
    const uint32_t outWidth = scale->outWidth;
    const ShmFbTap* entry = scale->tap;
    uint32_t block, tap, lane;

    for (block = 0; block * 4u < outWidth; ++block)
    {
        const uint8x16x4_t columns = ShmFbLoadColumns((const uint8_t*)(sums + scale->columns[block]), tables);
        uint32x4_t sum = half;
        uint32_t values[4];

        for (tap = 0; tap < taps; ++tap, ++entry)
            sum = vmlaq_u32(sum, vreinterpretq_u32_u8(ShmFbLookUp(columns, tables, entry->bytes)), vmovl_u16(vld1_u16(entry->weights)));

        vst1q_u32(values, ShmFbDivide(sum, reciprocal, shift));
        for (lane = 0; lane < 4u; ++lane) out[block * 4u + lane] = (uint8_t)values[lane];
    }
}

/* One output row of 8-bit channels from the column sums. Three columns per pixel in two registers, which is what the panels scaled to
   1280 rows need, gets loops of its own. */
static inline void ShmFbSumColumns(const ShmFbScale* scale, int small, uint16_t sums[3][SHMFB_NEON_ROW], uint8_t out[3][SHMFB_NEON_ROW])
{
    const uint32_t taps = scale->taps, tables = scale->tables;
    uint32_t channel;

    for (channel = 0; channel < 3u; ++channel)
    {
        if (small && taps == 3u && tables == 2u)
            ShmFbSumColumns16(scale, 3u, 2u, sums[channel], out[channel]);
        else if (small)
            ShmFbSumColumns16(scale, taps, tables, sums[channel], out[channel]);
        else if (taps == 3u && tables == 2u)
            ShmFbSumColumns32(scale, 3u, 2u, sums[channel], out[channel]);
        else
            ShmFbSumColumns32(scale, taps, tables, sums[channel], out[channel]);
    }
}

/* The same without taps, for pictures made much smaller. There are few output pixels then. */
static inline void ShmFbSumManyColumns(const ShmFbScale* scale, uint32_t sums[3][SHMFB_NEON_ROW], uint8_t out[3][SHMFB_NEON_ROW])
{
    const uint32_t in = scale->acrossIn, wide = scale->acrossOut;
    uint32_t x, column, channel;

    for (x = 0; x < scale->outWidth; ++x)
    {
        const uint32_t left = x * in, right = left + in, first = left / wide, last = (right - 1u) / wide;

        for (channel = 0; channel < 3u; ++channel)
        {
            const uint32_t* sum = sums[channel];
            uint32_t total = 0;

            /* Whole columns, less what sticks out on either side. */
            for (column = first; column <= last; ++column) total += sum[column];

            total = total * wide - sum[first] * (left - first * wide) - sum[last] * ((last + 1u) * wide - right) + scale->area / 2u;
            out[channel][x] = (uint8_t)((uint64_t)total * scale->reciprocal >> (31u + scale->shift));
        }
    }
}

/* Eight pixels' luma. 11966 = 47 * 256 - 66, 40254 = 157 * 256 + 62 and 4064 = 16 * 256 - 32, so with
     high = 47 r + 157 g + 16 b + 4224 (at most 60324) and low = 62 g - 66 r - 32 b (from -24990 to 15810)
   the sum is 256 * high + low, and its upper 16 bits are (high + floor(low / 256)) >> 8: exact, in 16-bit lanes. */
static inline uint8x8_t ShmFbLuma(uint8x8_t red, uint8x8_t green, uint8x8_t blue)
{
    uint16x8_t high = vmlal_u8(vdupq_n_u16(4224), red, vdup_n_u8(47)), low = vmull_u8(green, vdup_n_u8(62));

    high = vmlal_u8(high, green, vdup_n_u8(157));
    high = vmlal_u8(high, blue, vdup_n_u8(16));
    low = vmlsl_u8(low, red, vdup_n_u8(66));
    low = vmlsl_u8(low, blue, vdup_n_u8(32));

    return vshrn_n_u16(vreinterpretq_u16_s16(vsraq_n_s16(vreinterpretq_s16_u16(high), vreinterpretq_s16_u16(low), 8)), 8);
}

/* (red * r + green * g + blue * b + 33685504) >> 18 for eight sums of four pixels, which are at most 1020. */
static inline uint8x8_t ShmFbChroma(int16x8_t red, int16x8_t green, int16x8_t blue, int16_t r, int16_t g, int16_t b)
{
    int32x4_t low = vmlal_n_s16(vdupq_n_s32(33685504), vget_low_s16(red), r);
    int32x4_t high = vmlal_high_n_s16(vdupq_n_s32(33685504), red, r);

    low = vmlal_n_s16(vmlal_n_s16(low, vget_low_s16(green), g), vget_low_s16(blue), b);
    high = vmlal_high_n_s16(vmlal_high_n_s16(high, green, g), blue, b);

    return vshrn_n_u16(vreinterpretq_u16_s16(vuzp2q_s16(vreinterpretq_s16_s32(low), vreinterpretq_s16_s32(high))), 2);
}

/* Converts 16x2 pixels, given by channel. */
static inline void ShmFbConvertBlock(const uint8x16_t red[2], const uint8x16_t green[2], const uint8x16_t blue[2], uint8_t* luma,
                                     uint32_t outWidth, uint8_t* chroma)
{
    const int16x8_t reds = vreinterpretq_s16_u16(vpadalq_u8(vpaddlq_u8(red[0]), red[1]));
    const int16x8_t greens = vreinterpretq_s16_u16(vpadalq_u8(vpaddlq_u8(green[0]), green[1]));
    const int16x8_t blues = vreinterpretq_s16_u16(vpadalq_u8(vpaddlq_u8(blue[0]), blue[1]));
    uint8x8x2_t pairs;
    uint32_t row;

    for (row = 0; row < 2u; ++row)
        vst1q_u8(luma + (uint64_t)row * outWidth,
                 vcombine_u8(ShmFbLuma(vget_low_u8(red[row]), vget_low_u8(green[row]), vget_low_u8(blue[row])),
                             ShmFbLuma(vget_high_u8(red[row]), vget_high_u8(green[row]), vget_high_u8(blue[row]))));

    pairs.val[0] = ShmFbChroma(reds, greens, blues, -6596, -22188, 28784);
    pairs.val[1] = ShmFbChroma(reds, greens, blues, 28784, -26145, -2639);
    vst2_u8(chroma, pairs);
}

/* Two rows of a picture that keeps its size. `red` is the red byte's place in a pixel. */
static inline void ShmFbConvertRows(const uint8_t* pixels, uint32_t stride, uint32_t width, uint32_t red, uint8_t* luma, uint8_t* chroma)
{
    uint32_t column;

    for (column = 0; column < width; column += 16u)
    {
        /* The last block ends with the row, over pixels already done. */
        const uint32_t x = column + 16u <= width ? column : width - 16u;
        const uint8_t* line = pixels + (uint64_t)x * SHMFB_BYTES_PER_PIXEL;
        const uint8x16x4_t top = vld4q_u8(line), bottom = vld4q_u8(line + stride);
        const uint8x16_t first[2] = { top.val[0], bottom.val[0] }, green[2] = { top.val[1], bottom.val[1] };
        const uint8x16_t third[2] = { top.val[2], bottom.val[2] };

        ShmFbConvertBlock(red == 0u ? first : third, green, red == 0u ? third : first, luma + x, width, chroma + x);
    }
}

/* The same for pixels already separated by row and channel. */
static inline void ShmFbConvertPlanes(uint8_t planes[2][3][SHMFB_NEON_ROW], uint32_t width, uint32_t red, uint8_t* luma, uint8_t* chroma)
{
    uint32_t column;

    for (column = 0; column < width; column += 16u)
    {
        const uint32_t x = column + 16u <= width ? column : width - 16u;
        const uint8x16_t reds[2] = { vld1q_u8(planes[0][red] + x), vld1q_u8(planes[1][red] + x) };
        const uint8x16_t greens[2] = { vld1q_u8(planes[0][1] + x), vld1q_u8(planes[1][1] + x) };
        const uint8x16_t blues[2] = { vld1q_u8(planes[0][2u - red] + x), vld1q_u8(planes[1][2u - red] + x) };

        ShmFbConvertBlock(reds, greens, blues, luma + x, width, chroma + x);
    }
}

/* Uses about 190 KiB of stack. Returns 0, with nothing written, for a picture it does not take. */
static inline int ShmFbConvertNv12Neon(uint32_t format, const uint8_t* pixels, uint32_t stride, uint32_t width, uint32_t height,
                                       uint32_t outWidth, uint32_t outHeight, uint8_t* nv12)
{
    const uint32_t red = format == SHMFB_FORMAT_BGRA8888 ? 2u : 0u;
    uint8_t* chroma = nv12 + (uint64_t)outWidth * outHeight;
    uint16_t sums[3][SHMFB_NEON_ROW];
    uint32_t wideSums[3][SHMFB_NEON_ROW];
    uint8_t planes[2][3][SHMFB_NEON_ROW];
    ShmFbScale scale;
    uint32_t y, row, channel, common;
    int narrow, tapped, small;

    if (width > SHMFB_NEON_MAX_SIDE || height > SHMFB_NEON_MAX_SIDE || outWidth > width || outHeight > height) return 0;
    if (outWidth < 16u || outHeight == 0u || ((outWidth | outHeight) & 1u) != 0u) return 0;

    if (width == outWidth && height == outHeight)
    {
        for (y = 0; y < height; y += 2u)
            ShmFbConvertRows(pixels + (uint64_t)y * stride, stride, width, red, nv12 + (uint64_t)y * width, chroma + (uint64_t)(y / 2u) * width);

        return 1;
    }

    common = ShmFbGcd(width, outWidth);
    scale.width = width;
    scale.height = height;
    scale.outWidth = outWidth;
    scale.outHeight = outHeight;
    scale.acrossIn = width / common;
    scale.acrossOut = outWidth / common;
    common = ShmFbGcd(height, outHeight);
    scale.downIn = height / common;
    scale.downOut = outHeight / common;
    scale.area = scale.acrossIn * scale.downIn;

    if (scale.area > SHMFB_NEON_MAX_AREA) return 0;

    narrow = scale.downIn <= 256u && ShmFbScaleTaps(&scale, 8u);
    tapped = narrow || ShmFbScaleTaps(&scale, 4u);
    small = narrow && scale.area <= 256u && ShmFbReciprocal(scale.area, 16u, &scale.reciprocal, &scale.shift);

    if (!small && !ShmFbReciprocal(scale.area, 31u, &scale.reciprocal, &scale.shift)) return 0;

    for (y = 0; y < outHeight; y += 2u)
    {
        for (row = 0; row < 2u; ++row)
        {
            if (narrow)
            {
                ShmFbSumRows16(&scale, pixels, stride, y + row, sums);
                ShmFbSumColumns(&scale, small, sums, planes[row]);
                continue;
            }

            ShmFbSumRows32(&scale, pixels, stride, y + row, wideSums);

            if (!tapped) ShmFbSumManyColumns(&scale, wideSums, planes[row]);

            for (channel = 0; tapped && channel < 3u; ++channel)
                ShmFbSumWideColumns(&scale, scale.taps, scale.tables, wideSums[channel], planes[row][channel]);
        }

        ShmFbConvertPlanes(planes, outWidth, red, nv12 + (uint64_t)y * outWidth, chroma + (uint64_t)(y / 2u) * outWidth);
    }

    return 1;
}
#endif

/* ShmFbConvertNv12Scalar's bytes, faster where there is NEON. */
static inline void ShmFbConvertNv12From(uint32_t format, const uint8_t* pixels, uint32_t stride, uint32_t width, uint32_t height,
                                        uint32_t outWidth, uint32_t outHeight, uint8_t* nv12)
{
#if defined(__aarch64__)
    if (ShmFbConvertNv12Neon(format, pixels, stride, width, height, outWidth, outHeight, nv12)) return;
#endif

    ShmFbConvertNv12Scalar(format, pixels, stride, width, height, outWidth, outHeight, nv12);
}

static inline void ShmFbConvertNv12(const uint8_t* rgba, uint32_t stride, uint32_t width, uint32_t height, uint32_t outWidth,
                                    uint32_t outHeight, uint8_t* nv12)
{
    ShmFbConvertNv12From(SHMFB_FORMAT_RGBA8888, rgba, stride, width, height, outWidth, outHeight, nv12);
}

/* Copies `count` pixels of B G R A bytes as R G B 0xFF bytes. */
static inline void ShmFbBgraToRgba(const uint8_t* bgra, uint64_t count, uint8_t* rgba)
{
    uint64_t done = 0;

#if defined(__aarch64__)
    static const uint8_t order[16] = { 2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15 };
    const uint8x16_t places = vld1q_u8(order), opaque = vreinterpretq_u8_u32(vdupq_n_u32(0xFF000000u));
    uint32_t vector;

    for (; done + 16u <= count; done += 16u)
    {
        for (vector = 0; vector < 4u; ++vector)
        {
            const uint8x16_t pixels = vld1q_u8(bgra + done * 4u + vector * 16u);

            vst1q_u8(rgba + done * 4u + vector * 16u, vorrq_u8(vqtbl1q_u8(pixels, places), opaque));
        }
    }
#elif defined(__SSSE3__)
    const __m128i places = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
    const __m128i opaque = _mm_set1_epi32((int)0xFF000000u);

    for (; done + 4u <= count; done += 4u)
    {
        const __m128i pixels = _mm_loadu_si128((const __m128i*)(const void*)(bgra + done * 4u));

        _mm_storeu_si128((__m128i*)(void*)(rgba + done * 4u), _mm_or_si128(_mm_shuffle_epi8(pixels, places), opaque));
    }
#endif

    ShmFbBgraToRgbaScalar(bgra + done * 4u, count - done, rgba + done * 4u);
}

static inline uint64_t ShmFbHashRow(uint64_t hash, const uint8_t* line, uint64_t rowBytes)
{
    const uint64_t step = rowBytes < 1024u ? 8u : (rowBytes / 64u) & ~(uint64_t)7u;
    uint64_t offset;

    for (offset = 0; offset + 8u <= rowBytes; offset += step)
    {
        uint64_t word = 0;
        uint32_t index;

        for (index = 0; index < 8u; ++index) word |= (uint64_t)line[offset + index] << (index * 8u);

        hash = (hash ^ word) * 1099511628211ULL;
    }

    return hash;
}

/* FNV-1a over 64-bit words: about 64 evenly spaced words from every 8th row, plus the last row. A small
   change between samples can be missed, so an equal hash means "probably unchanged". */
static inline uint64_t ShmFbSampleHash(const uint8_t* pixels, uint32_t width, uint32_t height, uint32_t stride)
{
    const uint64_t rowBytes = (uint64_t)width * SHMFB_BYTES_PER_PIXEL;
    uint64_t hash = 14695981039346656037ULL;
    uint64_t row;

    if (height == 0) return hash;

    for (row = 0; row < height; row += 8u) hash = ShmFbHashRow(hash, pixels + row * stride, rowBytes);

    return ShmFbHashRow(hash, pixels + (uint64_t)(height - 1u) * stride, rowBytes);
}

#ifdef __cplusplus
namespace ShmFb
{
    using Header = ShmFbHeader;

    struct Frame
    {
        uint64_t seq; // even, non-zero
        uint64_t timestampNs;
        uint64_t hash64;
        uint32_t slot;
        uint32_t dirtyHint;
    };

    inline uint8_t* SlotPixels(Header* header, uint32_t slot)
    {
        return reinterpret_cast<uint8_t*>(header) + header->headerBytes + ShmFbSlotBytes(header->stride, header->height) * slot;
    }

    inline const uint8_t* SlotPixels(const Header* header, uint32_t slot)
    {
        return reinterpret_cast<const uint8_t*>(header) + header->headerBytes + ShmFbSlotBytes(header->stride, header->height) * slot;
    }

    inline uint64_t Nv12SlotBytes(uint32_t width, uint32_t height)
    {
        return (ShmFbNv12Bytes((width + 3u) & ~3u, height + 1u) + 4095u) / 4096u * 4096u;
    }

    // The size of an object that also has room for NV12 pictures.
    inline uint64_t TotalBytesExt(uint32_t stride, uint32_t width, uint32_t height)
    {
        return (ShmFbTotalBytes(stride, height, SHMFB_RING_SLOTS) + 4095u) / 4096u * 4096u + Nv12SlotBytes(width, height) * SHMFB_NV12_SLOTS;
    }

    // Null when the writer has no NV12 pictures to offer.
    inline ShmFbExt* Ext(Header* header)
    {
        if ((header->flags.load(std::memory_order_relaxed) & SHMFB_FLAG_EXT) == 0u) return nullptr;

        return reinterpret_cast<ShmFbExt*>(reinterpret_cast<uint8_t*>(header) + SHMFB_EXT_OFFSET);
    }

    // Writer: before Create, in a mapping of TotalBytesExt. The caller sets SHMFB_FLAG_EXT.
    inline void CreateExt(void* memory, uint32_t width, uint32_t height, uint32_t stride)
    {
        ShmFbExt* ext = reinterpret_cast<ShmFbExt*>(static_cast<uint8_t*>(memory) + SHMFB_EXT_OFFSET);

        ext->version = SHMFB_EXT_VERSION;
        ext->nv12Slots = SHMFB_NV12_SLOTS;
        ext->nv12Offset = (ShmFbTotalBytes(stride, height, SHMFB_RING_SLOTS) + 4095u) / 4096u * 4096u;
        ext->nv12SlotBytes = Nv12SlotBytes(width, height);
    }

    // Writer: the slot to draw the next NV12 picture into, and its pixels.
    inline uint32_t NextNv12Slot(const ShmFbExt* ext)
    {
        return (ext->nv12Slot.load(std::memory_order_relaxed) + 1u) % ext->nv12Slots;
    }

    inline uint8_t* Nv12Pixels(Header* header, const ShmFbExt* ext, uint32_t slot)
    {
        return reinterpret_cast<uint8_t*>(header) + ext->nv12Offset + ext->nv12SlotBytes * slot;
    }

    inline void PublishNv12(ShmFbExt* ext, uint32_t slot, uint32_t width, uint32_t height, uint32_t requestHeight, uint64_t timestampNs,
                            uint64_t commit)
    {
        const uint64_t seq = ext->nv12Seq.load(std::memory_order_relaxed);

        ext->nv12Seq.store(seq + 1u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        ext->nv12TimestampNs.store(timestampNs, std::memory_order_relaxed);
        ext->nv12Commit.store(commit, std::memory_order_relaxed);
        ext->nv12Slot.store(slot, std::memory_order_relaxed);
        ext->nv12Width.store(width, std::memory_order_relaxed);
        ext->nv12Height.store(height, std::memory_order_relaxed);
        ext->nv12RequestHeight.store(requestHeight, std::memory_order_relaxed);
        ext->nv12Seq.store(seq + 2u, std::memory_order_release);
        std::atomic_thread_fence(std::memory_order_release);
    }

    // Writer: whether an encoder leases NV12 pictures. A lease more than 10 s ahead is shortened, as in IsDemanded.
    inline bool IsNv12Demanded(ShmFbExt* ext, uint64_t nowNs)
    {
        if (ext == nullptr || ext->available.load(std::memory_order_relaxed) == 0u) return false;

        uint64_t deadline = ext->nv12DeadlineNs.load(std::memory_order_relaxed);

        if (deadline > nowNs && deadline - nowNs > 10000000000ULL)
            ext->nv12DeadlineNs.compare_exchange_strong(deadline, nowNs + 10000000000ULL, std::memory_order_relaxed);

        return nowNs <= deadline;
    }

    // Writer: `memory` is a fresh, zero-filled mapping of at least ShmFbTotalBytes(stride, height, SHMFB_RING_SLOTS).
    inline Header* Create(void* memory, uint32_t width, uint32_t height, uint32_t stride, uint32_t format)
    {
        Header* header = static_cast<Header*>(memory);

        header->version = SHMFB_VERSION;
        header->width = width;
        header->height = height;
        header->stride = stride;
        header->format = format;
        header->ringSlots = SHMFB_RING_SLOTS;
        header->headerBytes = SHMFB_HEADER_BYTES;
        header->magic.store(SHMFB_MAGIC, std::memory_order_release);

        return header;
    }

    // Reader: `mappedBytes` is the shm object's size from fstat.
    inline bool Valid(const Header* header, uint64_t mappedBytes)
    {
        if (mappedBytes < SHMFB_HEADER_BYTES || header->magic.load(std::memory_order_acquire) != SHMFB_MAGIC) return false;
        if (header->version != SHMFB_VERSION || header->ringSlots == 0 || header->width == 0 || header->height == 0) return false;
        if (header->headerBytes < SHMFB_HEADER_BYTES || header->headerBytes % 4096u != 0) return false;
        if (header->stride < static_cast<uint64_t>(header->width) * SHMFB_BYTES_PER_PIXEL || header->headerBytes > mappedBytes) return false;

        return ShmFbSlotBytes(header->stride, header->height) <= (mappedBytes - header->headerBytes) / header->ringSlots;
    }

    // Writer: the slot to draw the next frame into.
    inline uint32_t NextSlot(const Header* header)
    {
        return (header->activeSlot.load(std::memory_order_relaxed) + 1u) % header->ringSlots;
    }

    // Writer: publish the finished pixels of `slot`, which must be the last NextSlot().
    inline void Publish(Header* header, uint32_t slot, uint64_t timestampNs, uint64_t hash64, uint32_t dirtyHint)
    {
        const uint64_t seq = header->frameSeq.load(std::memory_order_relaxed);

        header->frameSeq.store(seq + 1u, std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_release);
        header->frameTimestampNs.store(timestampNs, std::memory_order_relaxed);
        header->frameHash64.store(hash64, std::memory_order_relaxed);
        header->dirtyHint.store(dirtyHint, std::memory_order_relaxed);
        header->activeSlot.store(slot, std::memory_order_relaxed);
        header->frameSeq.store(seq + 2u, std::memory_order_release);
        // Keep the next frame's pixel writes behind this store, so StillIntact() cannot miss them.
        std::atomic_thread_fence(std::memory_order_release);
    }

    // Writer: call for every display commit; `skipped` means its pixels were not drawn.
    inline void NoteCommit(Header* header, bool skipped)
    {
        if (skipped) header->skippedCommits.fetch_add(1u, std::memory_order_relaxed);
        header->commitSeq.fetch_add(1u, std::memory_order_release);
    }

    // Writer: `servedRequestSeq` is the last demandRequestSeq answered with a frame. The first frame is always wanted.
    inline bool IsDemanded(Header* header, uint64_t nowNs, uint64_t servedRequestSeq)
    {
        // Persist the cap. A moving read-only clamp would keep demand alive forever.
        uint64_t deadline = header->demandDeadlineNs.load(std::memory_order_relaxed);
        if (deadline > nowNs && deadline - nowNs > 10000000000ULL)
        {
            const uint64_t limit = nowNs + 10000000000ULL;
            if (header->demandDeadlineNs.compare_exchange_strong(deadline, limit, std::memory_order_relaxed))
                deadline = limit;
        }
        return header->frameSeq.load(std::memory_order_relaxed) == 0u ||
               nowNs <= deadline ||
               header->demandRequestSeq.load(std::memory_order_acquire) != servedRequestSeq;
    }

    // Live viewer: keep frames coming until `deadlineNs`. Never shortens another viewer's deadline.
    inline void TouchDemand(Header* header, uint64_t deadlineNs)
    {
        uint64_t current = header->demandDeadlineNs.load(std::memory_order_relaxed);

        while (current < deadlineNs && !header->demandDeadlineNs.compare_exchange_weak(current, deadlineNs, std::memory_order_relaxed)) {}
    }

    // One-shot reader: load frameSeq first, call this, then wait for frameSeq to advance.
    inline void RequestFrame(Header* header)
    {
        header->demandRequestSeq.fetch_add(1u, std::memory_order_acq_rel);
    }

#ifdef __linux__
    // Producer: request a fresh frame and keep scanout active for the given interval.
    bool DemandWake(uint32_t milliseconds);
#endif

    // Reader: false means no frame yet, or the writer was mid-publish; try again.
    inline bool ReadFrame(const Header* header, Frame& out)
    {
        const uint64_t seq = header->frameSeq.load(std::memory_order_acquire);

        if (seq == 0 || (seq & 1u) != 0) return false;

        out.seq = seq;
        out.timestampNs = header->frameTimestampNs.load(std::memory_order_relaxed);
        out.hash64 = header->frameHash64.load(std::memory_order_relaxed);
        out.dirtyHint = header->dirtyHint.load(std::memory_order_relaxed);
        out.slot = header->activeSlot.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);

        return header->frameSeq.load(std::memory_order_relaxed) == seq && out.slot < header->ringSlots;
    }

    // Reader: call after copying SlotPixels(header, frame.slot); false means the copy may be torn.
    inline bool StillIntact(const Header* header, const Frame& frame)
    {
        std::atomic_thread_fence(std::memory_order_acquire);

        return header->frameSeq.load(std::memory_order_relaxed) - frame.seq <= 1u;
    }
}
#endif
