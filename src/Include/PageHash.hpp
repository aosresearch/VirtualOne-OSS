#pragma once

#include "Types.hpp"

#include <cstring>

#if defined(__ARM_NEON) && defined(__AARCH64EL__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

// The change check for guest pages and textures: eight independent lanes of 32x32->64 multiplies over rows of 64 bytes. All versions
// give the same lanes.
namespace PageHash
{
    static constexpr Types::U32 LANES = 8u;
    static constexpr Types::U64 ROW = 64u;
    static constexpr Types::U64 ROW_KEY = 0xC2B2AE3D27D4EB4Full; // makes the order of the rows count
    static constexpr Types::U64 LANE_KEY = 0x165667B19E3779F9ull;

    // Mixes all whole rows of `data` into `lanes` and returns how many bytes that was.
    inline Types::U64 AddRowsPortable(Types::U64 (&lanes)[LANES], const Types::U8* data, Types::U64 bytes)
    {
        Types::U64 offset = 0u;

        for (; offset + ROW <= bytes; offset += ROW)
        {
            const Types::U64 key = (offset + 1u) * ROW_KEY;
            Types::U64 words[LANES];

            std::memcpy(words, data + offset, sizeof(words));

            for (Types::U32 lane = 0; lane < LANES; ++lane)
            {
                const Types::U64 mixed = words[lane] ^ (key + lane * LANE_KEY);

                lanes[lane] += (mixed & 0xFFFFFFFFull) * (mixed >> 32);
                lanes[lane ^ 1u] += words[lane];
            }
        }

        return offset;
    }

#if defined(__ARM_NEON) && defined(__AARCH64EL__)
    inline Types::U64 AddRows(Types::U64 (&lanes)[LANES], const Types::U8* data, Types::U64 bytes)
    {
        static constexpr Types::U32 VECTORS = LANES / 2u;

        const uint64x2_t step = vdupq_n_u64(ROW * ROW_KEY);
        uint64x2_t sums[VECTORS];
        uint64x2_t keys[VECTORS];
        Types::U64 offset = 0u;

        for (Types::U32 index = 0; index < VECTORS; ++index)
        {
            sums[index] = vcombine_u64(vcreate_u64(lanes[index * 2u]), vcreate_u64(lanes[index * 2u + 1u]));
            keys[index] = vcombine_u64(vcreate_u64(ROW_KEY + index * 2u * LANE_KEY), vcreate_u64(ROW_KEY + (index * 2u + 1u) * LANE_KEY));
        }

        for (; offset + ROW <= bytes; offset += ROW)
        {
            for (Types::U32 index = 0; index < VECTORS; index += 2u)
            {
                const uint64x2_t first = vreinterpretq_u64_u8(vld1q_u8(data + offset + index * 16u));
                const uint64x2_t second = vreinterpretq_u64_u8(vld1q_u8(data + offset + index * 16u + 16u));
                const uint32x4_t firstMixed = vreinterpretq_u32_u64(veorq_u64(first, keys[index]));
                const uint32x4_t secondMixed = vreinterpretq_u32_u64(veorq_u64(second, keys[index + 1u]));
                const uint32x4_t low = vuzp1q_u32(firstMixed, secondMixed);
                const uint32x4_t high = vuzp2q_u32(firstMixed, secondMixed);

                // Each word also goes to its neighbour's lane, hence the swap.
                sums[index] = vaddq_u64(vmlal_u32(sums[index], vget_low_u32(low), vget_low_u32(high)), vextq_u64(first, first, 1));
                sums[index + 1u] = vaddq_u64(vmlal_high_u32(sums[index + 1u], low, high), vextq_u64(second, second, 1));
                keys[index] = vaddq_u64(keys[index], step);
                keys[index + 1u] = vaddq_u64(keys[index + 1u], step);
            }
        }

        for (Types::U32 index = 0; index < VECTORS; ++index)
        {
            lanes[index * 2u] = vgetq_lane_u64(sums[index], 0);
            lanes[index * 2u + 1u] = vgetq_lane_u64(sums[index], 1);
        }

        return offset;
    }
#elif defined(__SSE2__)
    inline Types::U64 AddRows(Types::U64 (&lanes)[LANES], const Types::U8* data, Types::U64 bytes)
    {
        static constexpr Types::U32 VECTORS = LANES / 2u;

        const __m128i step = _mm_set1_epi64x(static_cast<long long>(ROW * ROW_KEY));
        __m128i sums[VECTORS];
        __m128i keys[VECTORS];
        Types::U64 offset = 0u;

        for (Types::U32 index = 0; index < VECTORS; ++index)
        {
            sums[index] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(lanes + index * 2u));
            keys[index] = _mm_set_epi64x(static_cast<long long>(ROW_KEY + (index * 2u + 1u) * LANE_KEY),
                                         static_cast<long long>(ROW_KEY + index * 2u * LANE_KEY));
        }

        for (; offset + ROW <= bytes; offset += ROW)
        {
            for (Types::U32 index = 0; index < VECTORS; ++index)
            {
                const __m128i words = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data + offset + index * 16u));
                const __m128i mixed = _mm_xor_si128(words, keys[index]);

                // Each word also goes to its neighbour's lane, hence the swap.
                sums[index] = _mm_add_epi64(_mm_add_epi64(sums[index], _mm_mul_epu32(mixed, _mm_srli_epi64(mixed, 32))),
                                            _mm_shuffle_epi32(words, _MM_SHUFFLE(1, 0, 3, 2)));
                keys[index] = _mm_add_epi64(keys[index], step);
            }
        }

        for (Types::U32 index = 0; index < VECTORS; ++index)
            _mm_storeu_si128(reinterpret_cast<__m128i*>(lanes + index * 2u), sums[index]);

        return offset;
    }
#else
    inline Types::U64 AddRows(Types::U64 (&lanes)[LANES], const Types::U8* data, Types::U64 bytes)
    {
        return AddRowsPortable(lanes, data, bytes);
    }
#endif
}
