#include "Ir3Glsl.hpp"

#include "Ir3Isa.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <utility>
#include <vector>

using Types::U32;
using Types::U64;

using Ir3::Inst;
using Ir3::Operand;
using Ir3::Program;
using Ir3Isa::Form;
using Ir3Isa::Instr;
using Ir3Isa::Op;
using Ir3Isa::Src;
using Ir3Isa::SrcKind;

static constexpr U32 SHARED_FIRST = Ir3::SHARED_FIRST_COMPONENT;
static constexpr U32 HALF_LIMIT = Ir3::HALF_LIMIT;
static constexpr std::size_t ALIAS_ENTRIES = 16u;
static constexpr const char* REPEAT_HEADER = "{ const uint rr = 0u;";
static constexpr U32 ATOMIC_TYPE_U64 = 6u;
static constexpr U32 PRIVATE_SLACK = 16u;
static constexpr U32 GETLAST_CLUSTER = 8u;

static const char* const EXTENSIONS = R"GLSL(#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference_uvec2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : enable
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_vote : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : enable
#extension GL_KHR_shader_subgroup_shuffle : enable
#extension GL_KHR_shader_subgroup_quad : enable
)GLSL";

static const char* const RUNTIME = R"GLSL(
#ifndef DM2Q_FULL_COUNT
#error DM2Q_FULL_COUNT must be defined before the Ir3Glsl runtime
#endif
#ifndef DM2Q_MERGED_REGS
#error DM2Q_MERGED_REGS must be defined before the Ir3Glsl runtime
#endif
#ifndef DM2Q_BLOCK_LIMIT
#define DM2Q_BLOCK_LIMIT 1048576u
#endif

#if !defined(DM2Q_FRAGMENT) && !defined(DM2Q_VERTEX) && !defined(DM2Q_COMPUTE)
#define DM2Q_KERNEL 1
#endif

#if (defined(DM2Q_FRAGMENT) || defined(DM2Q_VERTEX)) && !defined(DM2Q_PRIVATE_SHARED)
#define DM2Q_PRIVATE_SHARED 1
#endif

#if defined(DM2Q_COMPUTE) && !defined(DM2Q_PRIVATE_SHARED)
#define DM2Q_WAVES 1
#endif

#define DM2Q_MERGED_FLAG (DM2Q_MERGED_REGS != 0)

struct Dm2qState
{
    uint a0;
    uint a1;
    uint p0[4];
    uint predMask;
    uint predMode;
    uint lane;
    uint laneCount;
    uint firstLane;
    uint status;
    uint failedPc;
    uint aliasValid;
    uint aliasValue[16];
    uint rtAliasValid;
    uint rtAliasValue[32];
#ifdef DM2Q_COMPUTE
    uint localSize;
    uint localIndex;
    uint waveBase;
    uint simdIndex;
    uint simdLane;
    uint simdCount;
    uint activeLo;
    uint activeHi;
    uint execLo;
    uint execHi;
#endif
};

Dm2qState s;

#ifdef DM2Q_DEFAULT_STORAGE
#ifdef DM2Q_CONSTS_READONLY
layout(set = 0, binding = 0, std430) readonly buffer Dm2qConstBlock { uint dm2qConsts[]; };
#else
layout(set = 0, binding = 0, std430) coherent buffer Dm2qConstBlock { uint dm2qConsts[]; };
#endif
layout(set = 0, binding = 1, std430) readonly buffer Dm2qParamBlock { uint dm2qParams[]; };
layout(set = 0, binding = 2, std430) readonly buffer Dm2qVaryingBlock { uint dm2qVaryings[]; };

uint dm2qVaryingBase;
uint dm2qFull[DM2Q_FULL_COUNT];
uint dm2qHigh[32];
uint dm2qHreg[DM2Q_MERGED_REGS != 0 ? 1 : 256];

#define DM2Q_HIGH_REGS 1
#define DM2Q_FULL(i) dm2qFull[i]
#define DM2Q_HIGH(i) dm2qHigh[i]
#define DM2Q_HREG(i) dm2qHreg[i]
#define DM2Q_CONST(i) dm2qConsts[i]
#define DM2Q_PARAM(i) dm2qParams[i]
#ifndef DM2Q_NO_VARYINGS
#define DM2Q_VARYING(i) dm2qVaryings[dm2qVaryingBase + (i)]
#endif

#ifdef DM2Q_PRIVATE_BYTES
uint dm2qPrivate[(DM2Q_PRIVATE_BYTES + 7u) / 4u];
#define DM2Q_PRIVATE(i) dm2qPrivate[i]
#endif

#ifdef DM2Q_PRIVATE_SHARED
uint dm2qSharedFull[32];
uint dm2qSharedHalf[64];
#define DM2Q_SHARED_FULL(i) dm2qSharedFull[i]
#define DM2Q_SHARED_HALF(i) dm2qSharedHalf[i]
#endif

#ifdef DM2Q_KERNEL
shared uint dm2qLanePc[64];
shared uint dm2qSharedFull[32];
shared uint dm2qSharedHalf[64];
#define DM2Q_LANE_PC(i) dm2qLanePc[i]
#define DM2Q_SHARED_FULL(i) dm2qSharedFull[i]
#define DM2Q_SHARED_HALF(i) dm2qSharedHalf[i]
#endif

#ifdef DM2Q_COMPUTE
shared uint dm2qLocal[(DM2Q_LOCAL_BYTES + 7u) / 4u];
#define DM2Q_LOCAL(i) dm2qLocal[i]
#endif

#ifdef DM2Q_WAVES
shared uint dm2qExchange[DM2Q_THREADS];
shared uint dm2qBallots[((DM2Q_THREADS + 63u) / 64u) * 4u];
shared uint dm2qSchedule[1];
shared uint dm2qFailure[1];
shared uint dm2qSharedFull[((DM2Q_THREADS + 63u) / 64u) * 32u];
shared uint dm2qSharedHalf[((DM2Q_THREADS + 63u) / 64u) * 64u];
#define DM2Q_EXCHANGE(i) dm2qExchange[i]
#define DM2Q_BALLOT(i) dm2qBallots[i]
#define DM2Q_SCHEDULE(i) dm2qSchedule[i]
#define DM2Q_FAILURE(i) dm2qFailure[i]
#define DM2Q_SHARED_FULL(i) dm2qSharedFull[(s.waveBase >> 6) * 32u + (i)]
#define DM2Q_SHARED_HALF(i) dm2qSharedHalf[(s.waveBase >> 6) * 64u + (i)]
#endif
#endif

#ifdef DM2Q_CONSTS_READONLY
#define DM2Q_CONST_STORE(index, value)
#else
#define DM2Q_CONST_STORE(index, value) DM2Q_CONST(index) = (value)
#endif

#ifdef DM2Q_SAMPLING
vec4 dm2q_sample3(uint slot, uint samplerSlot, float u, float v, float r, float a, float lod);
vec4 dm2q_gather(uint slot, uint samplerSlot, float u, float v, float r, float a, uint component);
void dm2q_fetch(uint slot, int x, int y, int z, out uvec4 raw, out vec4 value);
uint dm2q_buffer_element(uint slot, int index, uint bytes);
uint dm2q_ubo_read(uint slot, uint byteOffset);
float dm2q_quad_lod(uint slot, float u, float v);
#endif

#ifdef DM2Q_COMPUTE
uvec3 dm2q_image_info(uint slot);
uvec4 dm2q_image_load(uint slot, bool typed, uint type, uint dims, uvec4 coords, uint components);
void dm2q_image_store(uint slot, bool typed, uint type, uint dims, uvec4 coords, uint components, uvec4 values);
uint dm2q_image_atomic(uint slot, bool typed, uint type, uint dims, uvec4 coords, uint op, uint value, uint second);
#endif

#ifdef DM2Q_TEXTURE_QUERIES
uvec4 dm2q_texture_size(uint slot, uint lod);
uvec4 dm2q_texture_info(uint slot);
vec2 dm2q_texture_lod(uint slot, uint samplerSlot, float u, float v, float r);
void dm2q_fetch_level(uint slot, int x, int y, int z, int lod, int sampleIndex, out uvec4 raw, out vec4 value);
#else
uvec4 dm2q_texture_size(uint slot, uint lod) { s.status = 5u; return uvec4(0u); }
uvec4 dm2q_texture_info(uint slot) { s.status = 5u; return uvec4(0u); }
vec2 dm2q_texture_lod(uint slot, uint samplerSlot, float u, float v, float r) { s.status = 5u; return vec2(0.0f); }
void dm2q_fetch_level(uint slot, int x, int y, int z, int lod, int sampleIndex, out uvec4 raw, out vec4 value)
{
    s.status = 5u;
    raw = uvec4(0u);
    value = vec4(0.0f);
}
#endif

#ifdef DM2Q_GLOBAL_MEMORY
bool dm2q_global_load(uvec2 address, uint bytes, out uint value);
bool dm2q_global_store(uvec2 address, uint bytes, uint value);
#else
bool dm2q_global_load(uvec2 address, uint bytes, out uint value) { value = 0u; return false; }
bool dm2q_global_store(uvec2 address, uint bytes, uint value) { return false; }
#endif

void dm2q_reset(uint lane, uint laneCount)
{
    s.a0 = 0u;
    s.a1 = 0u;
    for (uint i = 0u; i < 4u; ++i) s.p0[i] = 0u;
    s.predMask = 0u;
    s.predMode = 0u;
    s.lane = lane;
    s.laneCount = laneCount;
    s.firstLane = 0u;
    s.status = 0u;
    s.failedPc = 0xffffffffu;
    s.aliasValid = 0u;
    for (uint i = 0u; i < 16u; ++i) s.aliasValue[i] = 0u;
    s.rtAliasValid = 0u;
    for (uint i = 0u; i < 32u; ++i) s.rtAliasValue[i] = 0u;
#ifdef DM2Q_COMPUTE
    s.localSize = 0u;
    s.localIndex = 0u;
    s.waveBase = 0u;
    s.simdIndex = 0u;
    s.simdLane = 0u;
    s.simdCount = 0u;
    s.activeLo = 0u;
    s.activeHi = 0u;
    s.execLo = 0u;
    s.execHi = 0u;
#endif
}

bool dm2q_shared_full(uint comp) { return comp >= 192u && comp <= 223u; }
bool dm2q_shared_half(uint h) { return h >= 192u && h < 256u; }
uint dm2q_half_to_full(uint h) { return h < 192u ? (h >> 1) : (192u + ((h - 192u) >> 1)); }

bool dm2q_full_valid(uint comp)
{
#ifdef DM2Q_HIGH_REGS
    if (comp >= 224u) return comp < 256u;
#endif
    return dm2q_shared_full(comp) || comp < DM2Q_FULL_COUNT;
}

uint dm2q_read_full(uint comp)
{
    if (dm2q_shared_full(comp)) return DM2Q_SHARED_FULL(comp - 192u);
    if (!dm2q_full_valid(comp)) { s.status = 5u; return 0u; }
#ifdef DM2Q_HIGH_REGS
    if (comp >= 224u) return DM2Q_HIGH(comp - 224u);
#endif
    return DM2Q_FULL(comp);
}

void dm2q_store_full_raw(uint comp, uint value)
{
    if (dm2q_shared_full(comp)) { DM2Q_SHARED_FULL(comp - 192u) = value; return; }
    if (!dm2q_full_valid(comp)) { s.status = 5u; return; }
#ifdef DM2Q_HIGH_REGS
    if (comp >= 224u) { DM2Q_HIGH(comp - 224u) = value; return; }
#endif
    DM2Q_FULL(comp) = value;
}

uint dm2q_read_half(uint h)
{
    if (h >= 256u) { s.status = 5u; return 0u; }
#if DM2Q_MERGED_REGS != 0
    uint word = dm2q_read_full(dm2q_half_to_full(h));
    return (h & 1u) != 0u ? (word >> 16) : (word & 0xffffu);
#else
    if (dm2q_shared_half(h)) return DM2Q_SHARED_HALF(h - 192u) & 0xffffu;
    return DM2Q_HREG(h) & 0xffffu;
#endif
}

void dm2q_store_half_raw(uint h, uint value)
{
#if DM2Q_MERGED_REGS != 0
    uint comp = dm2q_half_to_full(h);
    if (!dm2q_full_valid(comp)) { s.status = 5u; return; }
    uint word = dm2q_read_full(comp);
    if ((h & 1u) != 0u) word = (word & 0x0000ffffu) | ((value & 0xffffu) << 16);
    else word = (word & 0xffff0000u) | (value & 0xffffu);
    dm2q_store_full_raw(comp, word);
#else
    if (dm2q_shared_half(h)) DM2Q_SHARED_HALF(h - 192u) = value & 0xffffu;
    else DM2Q_HREG(h) = value & 0xffffu;
#endif
}

void dm2q_write_full(uint comp, uint value)
{
#ifndef DM2Q_PRIVATE_SHARED
    if (dm2q_shared_full(comp) && s.lane != s.firstLane) return;
#endif
    dm2q_store_full_raw(comp, value);
}

void dm2q_write_half(uint h, uint value)
{
    if (h >= 256u) { s.status = 5u; return; }
#ifndef DM2Q_PRIVATE_SHARED
    if (dm2q_shared_half(h) && s.lane != s.firstLane) return;
#endif
    dm2q_store_half_raw(h, value);
}

uint dm2q_sample_source(uint comp, bool isHalf)
{
    if (isHalf) return comp < 256u ? dm2q_read_half(comp) : 0u;
    return dm2q_full_valid(comp) ? dm2q_read_full(comp) : 0u;
}

int dm2q_sign_extend(uint value, uint width)
{
    uint shift = 32u - width;
    return int(value << shift) >> shift;
}

int dm2q_address() { return dm2q_sign_extend(s.a0, 16u); }

uint dm2q_count_leading(uint value) { return value == 0u ? 32u : uint(31 - findMSB(value)); }

uint dm2q_first_bit(uint lo, uint hi)
{
    if (lo != 0u) return uint(findLSB(lo));
    if (hi != 0u) return 32u + uint(findLSB(hi));
    return 0xffffffffu;
}

bool dm2q_mask_bit(uint lo, uint hi, uint lane)
{
    return lane < 32u ? ((lo >> lane) & 1u) != 0u : ((hi >> (lane - 32u)) & 1u) != 0u;
}

#ifdef DM2Q_KERNEL
uint dm2q_lane_min(uint value)
{
    barrier();
    DM2Q_LANE_PC(s.lane) = value;
    barrier();
    uint result = 0xffffffffu;
    for (uint i = 0u; i < s.laneCount; ++i) result = min(result, DM2Q_LANE_PC(i));
    return result;
}

bool dm2q_vote_any(bool bit) { return dm2q_lane_min(bit ? 0u : 1u) == 0u; }
bool dm2q_vote_all(bool bit) { return dm2q_lane_min(bit ? 1u : 0u) != 0u; }
#else
bool dm2q_vote_any(bool bit) { return subgroupAny(bit); }
bool dm2q_vote_all(bool bit) { return subgroupAll(bit); }
#endif

#if defined(DM2Q_KERNEL) || defined(DM2Q_WAVES)
void dm2q_shared_sync() { barrier(); }

void dm2q_const_sync()
{
    memoryBarrierBuffer();
    barrier();
}
#endif

#ifdef DM2Q_WAVES
uint dm2q_group_schedule(uint pc, bool failing, out bool failed)
{
    barrier();
    if (s.localIndex == 0u) { DM2Q_SCHEDULE(0) = 0xffffffffu; DM2Q_FAILURE(0) = 0u; }
    barrier();
    atomicMin(DM2Q_SCHEDULE(0), pc);
    if (failing) atomicOr(DM2Q_FAILURE(0), 1u);
    barrier();
    failed = DM2Q_FAILURE(0) != 0u;
    return DM2Q_SCHEDULE(0);
}

void dm2q_wave_masks(bool act, bool exec)
{
    uint first = (s.waveBase >> 6) * 4u;
    uint word = s.lane >> 5;
    uint bit = 1u << (s.lane & 31u);

    barrier();
    if (s.lane == 0u) { for (uint i = 0u; i < 4u; ++i) DM2Q_BALLOT(first + i) = 0u; }
    barrier();
    if (act) atomicOr(DM2Q_BALLOT(first + word), bit);
    if (exec) atomicOr(DM2Q_BALLOT(first + 2u + word), bit);
    barrier();
    s.activeLo = DM2Q_BALLOT(first);
    s.activeHi = DM2Q_BALLOT(first + 1u);
    s.execLo = DM2Q_BALLOT(first + 2u);
    s.execHi = DM2Q_BALLOT(first + 3u);
}

uvec2 dm2q_wave_ballot(bool bit)
{
    uint first = (s.waveBase >> 6) * 4u;

    barrier();
    if (s.lane == 0u) { DM2Q_BALLOT(first) = 0u; DM2Q_BALLOT(first + 1u) = 0u; }
    barrier();
    if (bit) atomicOr(DM2Q_BALLOT(first + (s.lane >> 5)), 1u << (s.lane & 31u));
    barrier();
    return uvec2(DM2Q_BALLOT(first), DM2Q_BALLOT(first + 1u));
}

uint dm2q_wave_exchange(uint value, uint sourceLane)
{
    barrier();
    DM2Q_EXCHANGE(s.localIndex) = value;
    barrier();
    return DM2Q_EXCHANGE(s.waveBase + sourceLane);
}
#endif

#ifdef DM2Q_COMPUTE
bool dm2q_local_valid(int address, uint bytes)
{
    if (address >= 0 && uint(address) <= s.localSize && bytes <= s.localSize - uint(address)) return true;
    s.status = 5u;
    return false;
}

uint dm2q_local_load(int address, uint bytes)
{
    if (!dm2q_local_valid(address, bytes)) return 0u;

    uint offset = uint(address);
    uint shift = (offset & 3u) * 8u;
    uint word = DM2Q_LOCAL(offset >> 2) >> shift;

    if ((offset & 3u) + bytes > 4u) word |= DM2Q_LOCAL((offset >> 2) + 1u) << (32u - shift);

    return bytes == 2u ? (word & 0xffffu) : word;
}

void dm2q_local_store(int address, uint bytes, uint value)
{
    if (!dm2q_local_valid(address, bytes)) return;

    uint offset = uint(address);

    if (bytes == 4u && (offset & 3u) == 0u)
    {
        DM2Q_LOCAL(offset >> 2) = value;
        return;
    }

    for (uint i = 0u; i < bytes; ++i)
    {
        uint at = offset + i;
        uint shift = (at & 3u) * 8u;
        uint bits = (value >> (i * 8u)) & 0xffu;

        atomicAnd(DM2Q_LOCAL(at >> 2), ~(0xffu << shift));
        atomicOr(DM2Q_LOCAL(at >> 2), bits << shift);
    }
}

uint dm2q_local_atomic(uint op, bool signedType, int address, uint value, uint compare)
{
    if (!dm2q_local_valid(address, 4u)) return 0u;

    uint at = uint(address) >> 2;

    switch (op)
    {
        case 0u: return atomicAdd(DM2Q_LOCAL(at), value);
        case 1u: return atomicAdd(DM2Q_LOCAL(at), 0u - value);
        case 2u: return atomicExchange(DM2Q_LOCAL(at), value);
        case 3u: return atomicAdd(DM2Q_LOCAL(at), 1u);
        case 4u: return atomicAdd(DM2Q_LOCAL(at), 0xffffffffu);
        case 5u: return atomicCompSwap(DM2Q_LOCAL(at), compare, value);
        case 6u:
        case 7u:
        {
            if (!signedType) return op == 6u ? atomicMin(DM2Q_LOCAL(at), value) : atomicMax(DM2Q_LOCAL(at), value);

            uint expected = atomicOr(DM2Q_LOCAL(at), 0u);

            for (;;)
            {
                uint desired = uint(op == 6u ? min(int(expected), int(value)) : max(int(expected), int(value)));
                uint seen = atomicCompSwap(DM2Q_LOCAL(at), expected, desired);

                if (seen == expected) break;

                expected = seen;
            }

            return expected;
        }
        case 8u: return atomicAnd(DM2Q_LOCAL(at), value);
        case 9u: return atomicOr(DM2Q_LOCAL(at), value);
        default: break;
    }

    return atomicXor(DM2Q_LOCAL(at), value);
}
#endif

#ifdef DM2Q_PRIVATE_BYTES
bool dm2q_private_valid(int address, uint bytes)
{
    if (address >= 0 && uint(address) <= DM2Q_PRIVATE_BYTES && bytes <= DM2Q_PRIVATE_BYTES - uint(address)) return true;
    s.status = 5u;
    return false;
}

uint dm2q_private_load(int address, uint bytes)
{
    if (!dm2q_private_valid(address, bytes)) return 0u;

    uint offset = uint(address);
    uint shift = (offset & 3u) * 8u;
    uint word = DM2Q_PRIVATE(offset >> 2) >> shift;

    if ((offset & 3u) + bytes > 4u) word |= DM2Q_PRIVATE((offset >> 2) + 1u) << (32u - shift);

    return bytes == 2u ? (word & 0xffffu) : word;
}

void dm2q_private_store(int address, uint bytes, uint value)
{
    if (!dm2q_private_valid(address, bytes)) return;

    for (uint i = 0u; i < bytes; ++i)
    {
        uint at = uint(address) + i;
        uint shift = (at & 3u) * 8u;
        uint bits = (value >> (i * 8u)) & 0xffu;

        DM2Q_PRIVATE(at >> 2) = (DM2Q_PRIVATE(at >> 2) & ~(0xffu << shift)) | (bits << shift);
    }
}
#else
uint dm2q_private_load(int address, uint bytes) { s.status = 5u; return 0u; }
void dm2q_private_store(int address, uint bytes, uint value) { s.status = 5u; }
#endif

uvec2 dm2q_global_address(uint lo, uint hi, int offset)
{
    uint sum = lo + uint(offset);
    uint carry = sum < lo ? 1u : 0u;
    return uvec2(sum, hi + (offset < 0 ? 0xffffffffu : 0u) + carry);
}

uint dm2q_read_const(int index)
{
    return uint(index) < DM2Q_PARAM(0) ? DM2Q_CONST(index) : 0u;  // a negative index is a huge unsigned one
}

bool dm2q_varying_valid(uint inloc)
{
#ifdef DM2Q_VARYING
    if (inloc < DM2Q_PARAM(1)) return true;
#endif
    s.status = 5u;
    return false;
}

uint dm2q_read_varying(uint index)
{
#ifdef DM2Q_VARYING
    return DM2Q_VARYING(index);
#else
    return 0u;
#endif
}

uint dm2q_flush32(uint bits) { return bits; }
uint dm2q_flush16(uint bits) { return (bits & 0x7c00u) == 0u ? (bits & 0x8000u) : (bits & 0xffffu); }
bool dm2q_isnan(float value) { return (floatBitsToUint(value) & 0x7fffffffu) > 0x7f800000u; }
bool dm2q_signbit(float value) { return (floatBitsToUint(value) >> 31) != 0u; }

float dm2q_h2f(uint bits)
{
#ifdef DM2Q_NATIVE_HALF
    return unpackHalf2x16(bits & 0xffffu).x;
#else
    uint sign = (bits & 0x8000u) << 16;
    uint exponent = (bits >> 10) & 0x1fu;
    uint mantissa = bits & 0x3ffu;

    if (exponent == 0x1fu) return uintBitsToFloat(sign | 0x7f800000u | (mantissa << 13));
    if (exponent != 0u) return uintBitsToFloat(sign | ((exponent + 112u) << 23) | (mantissa << 13));
    if (mantissa == 0u) return uintBitsToFloat(sign);

    uint top = uint(findMSB(mantissa));

    return uintBitsToFloat(sign | ((top + 103u) << 23) | ((mantissa << (23u - top)) & 0x7fffffu));
#endif
}

uint dm2q_round_shift(uint value, uint shift, uint mode)
{
    uint quotient = value >> shift;
    uint remainder = value & ((1u << shift) - 1u);
    uint middle = 1u << (shift - 1u);

    if (mode == 3u) return quotient + (remainder != 0u ? 1u : 0u);
    if (mode == 1u && (remainder > middle || (remainder == middle && (quotient & 1u) != 0u))) return quotient + 1u;

    return quotient;
}

uint dm2q_magnitude_mode(uint mode, bool negative)
{
    if (mode == 2u) return negative ? 0u : 3u;
    if (mode == 3u) return negative ? 3u : 0u;
    return mode;
}

uint dm2q_f2h(float value, uint mode, bool flush)
{
    uint bits = floatBitsToUint(value);
#ifdef DM2Q_NATIVE_HALF
    if (mode == 1u)
    {
        uint packed16 = packHalf2x16(vec2(value, 0.0f)) & 0xffffu;
        return flush ? dm2q_flush16(packed16) : packed16;
    }
#endif
    uint sign = (bits >> 16) & 0x8000u;
    uint magnitude = bits & 0x7fffffffu;

    if (magnitude > 0x7f800000u) return sign | 0x7e00u;
    if (magnitude == 0x7f800000u) return sign | 0x7c00u;
    if (magnitude == 0u) return sign;

    uint effective = dm2q_magnitude_mode(mode, sign != 0u);
    int unbiased = int(magnitude >> 23) - 127;
    uint mantissa = (magnitude & 0x7fffffu) | (magnitude >= 0x800000u ? 0x800000u : 0u);

    if (unbiased < -14)
    {
        uint quantum = dm2q_round_shift(mantissa, uint(min(-1 - unbiased, 31)), effective);

        if (quantum >= 1024u) return sign | 0x0400u;

        return flush ? sign : (sign | quantum);
    }

    uint rounded = dm2q_round_shift(mantissa, 13u, effective);

    if (unbiased > 15 || (uint(unbiased + 15) << 10) + (rounded - 1024u) >= 0x7c00u) return sign | (effective == 0u ? 0x7bffu : 0x7c00u);

    return sign | ((uint(unbiased + 15) << 10) + (rounded - 1024u));
}

// Branch-free forms of the conversions that most instructions need. The driver inlines every call, so these decide how
// long it takes to compile a shader. Each equals the general form it names, for every input.

// dm2q_f2h(value, 1u, true): round to nearest even, flush denormals.
uint dm2q_f2h_even(float value)
{
    uint bits = floatBitsToUint(value);
    uint magnitude = bits & 0x7fffffffu;
    uint normal = min((magnitude - 0x38000000u + 0xfffu + ((magnitude >> 13) & 1u)) >> 13, 0x7c00u);
    uint small = magnitude >= 0x387fe000u ? 0x0400u : 0u;
    uint result = magnitude < 0x38800000u ? small : normal;
    return ((bits >> 16) & 0x8000u) | (magnitude > 0x7f800000u ? 0x7e00u : result);
}

// dm2q_f2h(value, 0u, true): round toward zero, flush denormals.
uint dm2q_f2h_zero(float value)
{
    uint bits = floatBitsToUint(value);
    uint magnitude = bits & 0x7fffffffu;
    uint normal = min((magnitude - 0x38000000u) >> 13, 0x7bffu);
    uint result = magnitude < 0x38800000u ? 0u : normal;
    uint special = magnitude > 0x7f800000u ? 0x7e00u : 0x7c00u;
    return ((bits >> 16) & 0x8000u) | (magnitude >= 0x7f800000u ? special : result);
}

// dm2q_f2h(value, 0u, false): round toward zero, keep denormals.
uint dm2q_f2h_trunc(float value)
{
    uint magnitude = floatBitsToUint(value) & 0x7fffffffu;
    uint denormal = ((magnitude & 0x7fffffu) | 0x800000u) >> min(126u - min(magnitude >> 23, 113u), 31u);
    return magnitude < 0x38800000u ? (((floatBitsToUint(value) >> 16) & 0x8000u) | denormal) : dm2q_f2h_zero(value);
}

// floatBitsToUint(dm2q_h2f(dm2q_flush16(bits))).
uint dm2q_h2f_bits(uint bits)
{
    uint magnitude = bits & 0x7fffu;
    uint wide = magnitude >= 0x7c00u ? ((magnitude << 13) | 0x7f800000u) : ((magnitude << 13) + 0x38000000u);
    return ((bits & 0x8000u) << 16) | (magnitude < 0x0400u ? 0u : wide);
}

float dm2q_round_mag(float value, uint mode, bool negative)
{
    float floorValue = floor(value);
    uint effective = dm2q_magnitude_mode(mode, negative);

    if (effective == 0u) return floorValue;
    if (effective == 3u) return ceil(value);

    return roundEven(value);
}

float dm2q_round_away(float value)
{
    float magnitude = abs(value);
    float floorValue = floor(magnitude);
    float rounded = magnitude - floorValue >= 0.5f ? floorValue + 1.0f : floorValue;

    return uintBitsToFloat(floatBitsToUint(rounded) | (floatBitsToUint(value) & 0x80000000u));
}

float dm2q_saturate(float value)
{
    if (dm2q_isnan(value)) return 0.0f;
    return clamp(value, 0.0f, 1.0f);
}

float dm2q_min(float x, float y)
{
    if (dm2q_isnan(x)) return y;
    if (dm2q_isnan(y)) return x;
    if (x == 0.0f && y == 0.0f) return dm2q_signbit(x) ? x : y;
    return min(x, y);
}

float dm2q_max(float x, float y)
{
    if (dm2q_isnan(x)) return y;
    if (dm2q_isnan(y)) return x;
    if (x == 0.0f && y == 0.0f) return dm2q_signbit(x) ? y : x;
    return max(x, y);
}

float dm2q_mad(float x, float y, float z)
{
    precise float product = x * y;
    precise float sum = product + z;
    return sum;
}

float dm2q_bary(float p0, float p1, float p2, float i, float j)
{
    precise float value = p0 + i * p1 + j * p2;
    return value;
}

uint dm2q_add(uint x, uint y, bool signedType, bool full, bool halve, bool sat)
{
    uint mask = full ? 0xffffffffu : 0xffffu;
    uint a = (!full && signedType) ? uint(dm2q_sign_extend(x, 16u)) : x;
    uint b = (!full && signedType) ? uint(dm2q_sign_extend(y, 16u)) : y;
    uint sum = a + b;

    if (halve) return ((a & b) + (signedType ? uint(int(a ^ b) >> 1) : ((a ^ b) >> 1))) & mask;
    if (!sat) return sum & mask;
    if (!full) return signedType ? (uint(clamp(int(sum), -32768, 32767)) & mask) : min(sum, 0xffffu);
    if (!signedType) return sum < a ? 0xffffffffu : sum;
    if (((~(a ^ b) & (a ^ sum)) >> 31) != 0u) return (a >> 31) != 0u ? 0x80000000u : 0x7fffffffu;

    return sum;
}

uint dm2q_sub(uint x, uint y, bool signedType, bool full, bool sat)
{
    uint mask = full ? 0xffffffffu : 0xffffu;
    uint a = (!full && signedType) ? uint(dm2q_sign_extend(x, 16u)) : x;
    uint b = (!full && signedType) ? uint(dm2q_sign_extend(y, 16u)) : y;
    uint difference = a - b;

    if (!sat) return difference & mask;
    if (!signedType) return a < b ? 0u : difference;
    if (!full) return uint(clamp(int(difference), -32768, 32767)) & mask;
    if ((((a ^ b) & (a ^ difference)) >> 31) != 0u) return (a >> 31) != 0u ? 0x80000000u : 0x7fffffffu;

    return difference;
}

uint dm2q_dot_acc(uint x, uint y, uint z, uint first, uint count, bool mixedSigns, bool sat)
{
    int dot = 0;

    for (uint i = first; i < first + count; ++i)
    {
        uint byteX = (x >> (i * 8u)) & 0xffu;
        uint byteY = (y >> (i * 8u)) & 0xffu;

        dot += (mixedSigns ? dm2q_sign_extend(byteX, 8u) : int(byteX)) * int(byteY);
    }

    return sat ? dm2q_add(z, uint(dot), mixedSigns, true, false, true) : z + uint(dot);
}

void dm2q_report(uint pc)
{
    if (s.status != 0u && s.failedPc == 0xffffffffu) s.failedPc = pc;
}

bool dm2q_type_float(uint t) { return t == 0u || t == 1u; }
bool dm2q_type_signed(uint t) { return t == 4u || t == 5u; }
bool dm2q_type_half(uint t) { return t == 0u || t == 2u || t == 4u; }
uint dm2q_type_width(uint t) { return t == 6u ? 8u : (dm2q_type_half(t) ? 16u : 32u); }

uint dm2q_float_to_int(float value, uint dstType, uint round)
{
    if (dm2q_isnan(value)) return 0u;

    uint width = dm2q_type_width(dstType);
    bool negative = value < 0.0f;
    float magnitude = min(abs(value), 4294967296.0f);

    magnitude = dm2q_round_mag(magnitude, round, negative);

    uint integer = magnitude >= 4294967296.0f ? 0xffffffffu : uint(magnitude);

    if (!dm2q_type_signed(dstType))
    {
        if (negative) return 0u;
        return width == 32u ? integer : min(integer, (1u << width) - 1u);
    }

    uint limit = 1u << (width - 1u);
    uint bits = negative ? (0u - min(integer, limit)) : min(integer, limit - 1u);

    return width == 32u ? bits : (bits & ((1u << width) - 1u));
}

// dm2q_float_to_int with the rounding already applied; limit is the largest result.
uint dm2q_to_unsigned(float value, float rounded, uint limit)
{
    uint integer = value >= 4294967296.0f ? 0xffffffffu : uint(value > 0.0f ? rounded : 0.0f);
    return min(integer, limit);
}

// The same for signed types; limit is the magnitude of the smallest result.
uint dm2q_to_signed(float value, float rounded, uint limit)
{
    float magnitude = abs(rounded);
    uint integer = magnitude >= 4294967296.0f ? 0xffffffffu : uint(dm2q_isnan(value) ? 0.0f : magnitude);
    return value < 0.0f ? 0u - min(integer, limit) : min(integer, limit - 1u);
}

uint dm2q_convert(uint raw, uint srcType, uint dstType, uint round, bool sat)
{
    if (srcType == dstType)
    {
        if (!sat || !dm2q_type_float(srcType)) return raw;
        if (srcType == 1u) return dm2q_flush32(floatBitsToUint(dm2q_saturate(uintBitsToFloat(dm2q_flush32(raw)))));
        return dm2q_f2h(dm2q_saturate(dm2q_h2f(dm2q_flush16(raw))), 1u, true);
    }

    if (dm2q_type_float(srcType))
    {
        float value = (srcType == 1u) ? uintBitsToFloat(dm2q_flush32(raw)) : dm2q_h2f(dm2q_flush16(raw));
        if (!dm2q_type_float(dstType)) return dm2q_float_to_int(value, dstType, round);
        if (sat) value = dm2q_saturate(value);
        if (dstType == 0u) return dm2q_f2h(value, round, true);
        return dm2q_flush32(floatBitsToUint(value));
    }

    bool signedValue = dm2q_type_signed(srcType) || (srcType == 6u && dm2q_type_signed(dstType));
    uint srcWidth = dm2q_type_width(srcType);
    uint bits = raw;

    if (srcWidth != 32u) bits = signedValue ? uint(dm2q_sign_extend(raw, srcWidth)) : (raw & ((1u << srcWidth) - 1u));

    if (dm2q_type_float(dstType))
    {
        float value = signedValue ? float(int(bits)) : float(bits);
        return dstType == 0u ? dm2q_f2h(value, round, true) : floatBitsToUint(value);
    }

    uint width = dm2q_type_width(dstType);
    uint mask = width == 32u ? 0xffffffffu : ((1u << width) - 1u);
    if (!sat) return bits & mask;

    bool negative = signedValue && int(bits) < 0;
    if (!dm2q_type_signed(dstType)) return negative ? 0u : min(bits, mask);

    uint limit = 1u << (width - 1u);
    if (negative) return uint(max(int(bits), int(0u - limit))) & mask;
    return min(bits, limit - 1u);
}

#ifndef DM2Q_VERTEX
uint dm2q_quad_index()
{
    uint self = gl_SubgroupInvocationID;
    uint first = subgroupQuadBroadcast(self, 0u);
    uint second = subgroupQuadBroadcast(self, 1u);
    uint third = subgroupQuadBroadcast(self, 2u);

    if (self == first) return 0u;
    if (self == second) return 1u;
    if (self == third) return 2u;

    return 3u;
}

uint dm2q_quad_select(uint value, uint position)
{
    uint v0 = subgroupQuadBroadcast(value, 0u);
    uint v1 = subgroupQuadBroadcast(value, 1u);
    uint v2 = subgroupQuadBroadcast(value, 2u);
    uint v3 = subgroupQuadBroadcast(value, 3u);

    switch (position & 3u)
    {
        case 0u: return v0;
        case 1u: return v1;
        case 2u: return v2;
        default: break;
    }

    return v3;
}
#endif
)GLSL";

static const char* const TEST_ENVIRONMENT = R"GLSL(
#ifdef DM2Q_SAMPLING
layout(set = 1, binding = 0) uniform texture2DArray dm2qTextures[32];
layout(set = 1, binding = 1) uniform sampler dm2qSamplers[32];

layout(buffer_reference, buffer_reference_align = 4, std430) buffer Dm2qWords { uint data[]; };
layout(set = 0, binding = 3, std430) readonly buffer Dm2qUboBlock { uvec4 dm2qUbos[16]; };

vec4 dm2q_sample3(uint slot, uint samplerSlot, float u, float v, float r, float a, float lod)
{
    return textureLod(sampler2DArray(dm2qTextures[slot], dm2qSamplers[samplerSlot]), vec3(u, v, r), lod);
}

vec4 dm2q_gather(uint slot, uint samplerSlot, float u, float v, float r, float a, uint component)
{
    vec3 at = vec3(u, v, r);

    switch (component)
    {
        case 0u: return textureGather(sampler2DArray(dm2qTextures[slot], dm2qSamplers[samplerSlot]), at, 0);
        case 1u: return textureGather(sampler2DArray(dm2qTextures[slot], dm2qSamplers[samplerSlot]), at, 1);
        case 2u: return textureGather(sampler2DArray(dm2qTextures[slot], dm2qSamplers[samplerSlot]), at, 2);
        default: break;
    }

    return textureGather(sampler2DArray(dm2qTextures[slot], dm2qSamplers[samplerSlot]), at, 3);
}

void dm2q_fetch(uint slot, int x, int y, int z, out uvec4 raw, out vec4 value)
{
    value = texelFetch(sampler2DArray(dm2qTextures[slot], dm2qSamplers[0]), ivec3(x, y, z), 0);
    raw = uvec4(clamp(value, vec4(0.0f), vec4(1.0f)) * 255.0f + 0.5f);
}

uint dm2q_ubo_read(uint slot, uint byteOffset)
{
    uvec4 ubo = dm2qUbos[slot];
    if (byteOffset > ubo.z || ubo.z - byteOffset < 4u) return 0u;
    return Dm2qWords(ubo.xy).data[byteOffset >> 2];
}

uint dm2q_buffer_element(uint slot, int index, uint bytes)
{
    uvec4 view = dm2qUbos[slot & 15u];
    uint offset = uint(index) * bytes;
    if (index < 0 || offset >= view.z) return 0u;
    uint word = Dm2qWords(view.xy).data[offset >> 2] >> ((offset & 3u) * 8u);
    return bytes == 2u ? (word & 0xffffu) : word;
}

float dm2q_quad_lod(uint slot, float u, float v)
{
#ifdef DM2Q_VERTEX
    return 0.0f;
#else
    vec2 size = vec2(textureSize(sampler2DArray(dm2qTextures[slot], dm2qSamplers[0]), 0).xy);
    vec2 at = vec2(u, v) * size;
    vec2 origin = subgroupQuadBroadcast(at, 0u);
    vec2 dx = subgroupQuadBroadcast(at, 1u) - origin;
    vec2 dy = subgroupQuadBroadcast(at, 2u) - origin;
    float rho = max(length(dx), length(dy));
    return rho > 0.0f ? log2(rho) : -128.0f;
#endif
}
#endif

#ifdef DM2Q_TEXTURE_QUERIES
uvec4 dm2q_texture_size(uint slot, uint lod)
{
    ivec3 size = textureSize(sampler2DArray(dm2qTextures[slot], dm2qSamplers[0]), int(lod));
    return uvec4(uint(size.x), uint(size.y), 1u, uint(size.z));
}

uvec4 dm2q_texture_info(uint slot)
{
    return uvec4(0u, 0u, uint(textureQueryLevels(sampler2DArray(dm2qTextures[slot], dm2qSamplers[0]))), 1u);
}

vec2 dm2q_texture_lod(uint slot, uint samplerSlot, float u, float v, float r)
{
    float lod = dm2q_quad_lod(slot, u, v);
    return vec2(max(lod, 0.0f), lod);
}

void dm2q_fetch_level(uint slot, int x, int y, int z, int lod, int sampleIndex, out uvec4 raw, out vec4 value)
{
    value = texelFetch(sampler2DArray(dm2qTextures[slot], dm2qSamplers[0]), ivec3(x, y, z), lod);
    raw = uvec4(clamp(value, vec4(0.0f), vec4(1.0f)) * 255.0f + 0.5f);
}
#endif

#ifdef DM2Q_GLOBAL_MEMORY
layout(buffer_reference, buffer_reference_align = 4, std430) buffer Dm2qGlobalWords { uint data[]; };

bool dm2q_global_load(uvec2 address, uint bytes, out uint value)
{
    value = 0u;
    if ((address.x & (bytes - 1u)) != 0u || (address.x | address.y) == 0u) return false;
    uint word = Dm2qGlobalWords(uvec2(address.x & ~3u, address.y)).data[0] >> ((address.x & 3u) * 8u);
    value = bytes == 2u ? (word & 0xffffu) : word;
    return true;
}

bool dm2q_global_store(uvec2 address, uint bytes, uint value)
{
    if ((address.x & (bytes - 1u)) != 0u || (address.x | address.y) == 0u) return false;
    Dm2qGlobalWords words = Dm2qGlobalWords(uvec2(address.x & ~3u, address.y));
    uint shift = (address.x & 3u) * 8u;
    uint mask = bytes == 2u ? (0xffffu << shift) : 0xffffffffu;
    words.data[0] = (words.data[0] & ~mask) | ((value << shift) & mask);
    return true;
}
#endif

#ifdef DM2Q_COMPUTE
layout(set = 0, binding = 4, std430) coherent buffer Dm2qTestImageBlock { uint dm2qImageWords[]; };

uvec3 dm2q_image_info(uint slot) { return uvec3(64u, 64u, 1u); }

uint dm2q_image_at(uint slot, uvec4 coords) { return slot * 4096u + ((coords.y & 63u) * 64u + (coords.x & 63u)); }

uvec4 dm2q_image_load(uint slot, bool typed, uint type, uint dims, uvec4 coords, uint components)
{
    return uvec4(dm2qImageWords[dm2q_image_at(slot, coords)], 0u, 0u, 0u);
}

void dm2q_image_store(uint slot, bool typed, uint type, uint dims, uvec4 coords, uint components, uvec4 values)
{
    dm2qImageWords[dm2q_image_at(slot, coords)] = values.x;
}

uint dm2q_image_atomic(uint slot, bool typed, uint type, uint dims, uvec4 coords, uint op, uint value, uint second)
{
    uint at = dm2q_image_at(slot, coords);

    switch (op)
    {
        case 0u: return atomicAdd(dm2qImageWords[at], value);
        case 1u: return atomicAdd(dm2qImageWords[at], 0u - value);
        case 2u: return atomicExchange(dm2qImageWords[at], value);
        case 5u: return atomicCompSwap(dm2qImageWords[at], value, second);
        case 6u: return atomicMin(dm2qImageWords[at], value);
        case 7u: return atomicMax(dm2qImageWords[at], value);
        case 8u: return atomicAnd(dm2qImageWords[at], value);
        case 9u: return atomicOr(dm2qImageWords[at], value);
        default: break;
    }

    return atomicXor(dm2qImageWords[at], value);
}
#endif
)GLSL";

struct Emitter
{
    std::string body;
    const Program* program;
    const Ir3Msl::Options* options;
    bool branches;
    bool predication;
    bool aliases;
    bool simdWaves;
    std::vector<std::pair<U32, bool>> pendingAliases;
    std::size_t repeatStart;
    U32 repeatCount;
    U32 privateComponents;
    const Inst* latched;
    U32 firstUnsupported;
    const char* unsupportedReason;
    Ir3Msl::Bindings bindings;
    bool sharedStorage;
};

static void Line(Emitter& emitter, const char* text)
{
    emitter.body += "        ";
    emitter.body += text;
    emitter.body += "\n";
}

static U32 PrivateComponents(const Program& program);

static bool Compute(const Emitter& emitter)
{
    return emitter.options != nullptr && emitter.options->compute;
}

static void Reject(Emitter& emitter, U32 pc, const char* reason)
{
    if (emitter.firstUnsupported != 0xffffffffu) return;

    emitter.firstUnsupported = pc;
    emitter.unsupportedReason = reason;
}

static std::string Uint(U64 value)
{
    char text[32];
    std::snprintf(text, sizeof(text), "%lluu", static_cast<unsigned long long>(value));

    return text;
}

static bool LatchedRegister(const Operand& operand)
{
    return operand.kind == Ir3::OPERAND_FULL || operand.kind == Ir3::OPERAND_HALF;
}

// Whether register components first to last are private and in the declared register file. Those need no range check and
// are never shared between lanes, so the shader can index the array directly instead of calling an accessor.
static bool PrivateRegisters(const Emitter& emitter, U32 first, U32 last, bool half)
{
    if (first > last || last >= SHARED_FIRST) return false;

    return (half ? (emitter.program->mergedRegs ? last / 2u : 0u) : last) < emitter.privateComponents;
}

// A private half register's word, and its bit offset in it. The index is a constant expression.
static std::string HalfWord(const Emitter& emitter, const std::string& index)
{
    return emitter.program->mergedRegs ? "DM2Q_FULL((" + index + ") >> 1)" : "DM2Q_HREG(" + index + ")";
}

static std::string HalfShift(const std::string& index)
{
    return "(((" + index + ") & 1u) << 4)";
}

static std::string ReadPrivate(const Emitter& emitter, const std::string& index, bool half)
{
    if (!half) return "DM2Q_FULL(" + index + ")";
    if (!emitter.program->mergedRegs) return "(" + HalfWord(emitter, index) + " & 0xffffu)";

    return "((" + HalfWord(emitter, index) + " >> " + HalfShift(index) + ") & 0xffffu)";
}

static std::string WritePrivate(const Emitter& emitter, const std::string& index, bool half, const std::string& value)
{
    if (!half) return "DM2Q_FULL(" + index + ") = " + value + ";";

    const std::string word = HalfWord(emitter, index);
    const std::string bits = "((" + value + ") & 0xffffu)";

    if (!emitter.program->mergedRegs) return word + " = " + bits + ";";

    return word + " = (" + word + " & (0xffff0000u >> " + HalfShift(index) + ")) | (" + bits + " << " + HalfShift(index) + ");";
}

static std::string ReadRegister(const Emitter& emitter, U32 component, bool half)
{
    if (PrivateRegisters(emitter, component, component, half)) return ReadPrivate(emitter, Uint(component), half);

    return half ? "dm2q_read_half(" + Uint(component) + ")" : "dm2q_read_full(" + Uint(component) + ")";
}

static std::string WriteRegister(const Emitter& emitter, U32 component, bool half, const std::string& value)
{
    if (PrivateRegisters(emitter, component, component, half)) return WritePrivate(emitter, Uint(component), half, value);

    return half ? "dm2q_write_half(" + Uint(component) + ", (" + value + ") & 0xffffu);" : "dm2q_write_full(" + Uint(component) + ", " + value + ");";
}

// dm2q_convert for types and a rounding mode known here. raw must be a variable: it can be read more than once.
static std::string ConvertExpr(const std::string& raw, U32 source, U32 destination, U32 round, bool saturate)
{
    const auto isFloat = [](U32 type) { return type <= 1u; };
    const auto isSigned = [](U32 type) { return type == 4u || type == 5u; };
    const auto width = [](U32 type) { return type == 6u ? 8u : (type == 0u || type == 2u || type == 4u ? 16u : 32u); };
    const auto toHalf = [&](const std::string& value) { return std::string(round == 1u ? "dm2q_f2h_even(" : "dm2q_f2h_zero(") + value + ")"; };
    const std::string general = "dm2q_convert(" + raw + ", " + Uint(source) + ", " + Uint(destination) + ", " + Uint(round) + ", " +
                                (saturate ? "true" : "false") + ")";

    if (source == destination && !(saturate && isFloat(source))) return raw;
    if (source > 6u || destination > 6u || round > 3u || (destination == 0u && round > 1u)) return general;

    if (isFloat(source))
    {
        const std::string value = "uintBitsToFloat(" + (source == 1u ? raw : "dm2q_h2f_bits(" + raw + ")") + ")";

        if (isFloat(destination))
        {
            const std::string result = saturate ? "dm2q_saturate(" + value + ")" : value;

            if (destination == 1u) return "floatBitsToUint(" + result + ")";

            return source == destination ? "dm2q_f2h_even(" + result + ")" : toHalf(result);
        }

        static const char* const ROUND[4] = { "trunc(", "roundEven(", "ceil(", "floor(" };
        const std::string arguments = "(" + value + ", " + ROUND[round] + value + "), ";
        const U32 bits = width(destination);

        if (!isSigned(destination)) return "dm2q_to_unsigned" + arguments + Uint(bits == 32u ? 0xffffffffu : (1u << bits) - 1u) + ")";

        return "(dm2q_to_signed" + arguments + Uint(1u << (bits - 1u)) + ") & " + Uint(bits == 32u ? 0xffffffffu : (1u << bits) - 1u) + ")";
    }

    if (saturate && !isFloat(destination)) return general;

    const bool signedValue = isSigned(source) || (source == 6u && isSigned(destination));
    const U32 sourceBits = width(source);
    std::string bits = raw;

    if (sourceBits != 32u) bits = signedValue ? "uint(dm2q_sign_extend(" + raw + ", " + Uint(sourceBits) + "))" : "(" + raw + " & " + Uint((1u << sourceBits) - 1u) + ")";

    if (isFloat(destination))
    {
        const std::string value = signedValue ? "float(int(" + bits + "))" : "float(" + bits + ")";

        return destination == 0u ? toHalf(value) : "floatBitsToUint(" + value + ")";
    }

    return width(destination) == 32u ? bits : "(" + bits + " & " + Uint((1u << width(destination)) - 1u) + ")";
}

static std::string ReadOperandExpr(Emitter& emitter, U32 pc, const Operand& operand, const char* repeat)
{
    const std::string inc = std::string("(") + repeat + ")";
    const std::string incFlag = (operand.flags & Ir3::OPERAND_FLAG_INC) != 0u ? inc : std::string("0u");

    for (U32 source = 0; emitter.latched != nullptr && source < 3u; ++source)
    {
        if (&operand == &emitter.latched->src[source] && LatchedRegister(operand)) return "dm2q_latch" + Uint(source) + "[" + inc + "]";
    }

    switch (operand.kind)
    {
        case Ir3::OPERAND_FULL:
            if (PrivateRegisters(emitter, operand.index, operand.index + emitter.repeatCount, false))
                return ReadPrivate(emitter, Uint(operand.index) + " + " + incFlag, false);
            return "dm2q_read_full(" + Uint(operand.index) + " + " + incFlag + ")";
        case Ir3::OPERAND_HALF:
            if (PrivateRegisters(emitter, operand.index, operand.index + emitter.repeatCount, true))
                return ReadPrivate(emitter, Uint(operand.index) + " + " + incFlag, true);
            return "dm2q_read_half(" + Uint(operand.index) + " + " + incFlag + ")";
        case Ir3::OPERAND_CONST:
            return "dm2q_read_const(int(" + Uint(operand.index) + " + " + incFlag + "))";
        case Ir3::OPERAND_CONST_HALF_F:
            return "dm2q_f2h_even(uintBitsToFloat(dm2q_read_const(int(" + Uint(operand.index) + " + " + incFlag + "))))";
        case Ir3::OPERAND_CONST_HALF_I:
            return "(dm2q_read_const(int(" + Uint(operand.index) + " + " + incFlag + ")) & 0xffffu)";
        case Ir3::OPERAND_IMM:
            return Uint(operand.value) + " + " + incFlag;
        case Ir3::OPERAND_REL_FULL:
            return "dm2q_read_full(uint(dm2q_address() + int(" + Uint(operand.value) + ") + int(" + incFlag + ")))";
        case Ir3::OPERAND_REL_HALF:
            return "uint(dm2q_read_half(uint(dm2q_address() + int(" + Uint(operand.value) + ") + int(" + incFlag + "))))";
        case Ir3::OPERAND_REL_CONST:
            return "dm2q_read_const(dm2q_address() + int(" + Uint(operand.value) + ") + int(" + incFlag + "))";
        case Ir3::OPERAND_REL_CONST_HALF_F:
            return "dm2q_f2h_even(uintBitsToFloat(dm2q_read_const(dm2q_address() + int(" + Uint(operand.value) + ") + int(" + incFlag + "))))";
        case Ir3::OPERAND_REL_CONST_HALF_I:
            return "(dm2q_read_const(dm2q_address() + int(" + Uint(operand.value) + ") + int(" + incFlag + ")) & 0xffffu)";
        case Ir3::OPERAND_P0:
            return "uint(s.p0[" + Uint(operand.index & 3u) + "])";
        case Ir3::OPERAND_A0:
            return "uint(s.a0)";
        case Ir3::OPERAND_A1:
            return "uint(s.a1)";
        default:
            Reject(emitter, pc, "translator: operand read out of range");
            return "0u";
    }
}

static std::string WriteOperandStmt(Emitter& emitter, U32 pc, const Operand& operand, const char* repeat, const std::string& value)
{
    const std::string inc = std::string("(") + repeat + ")";

    switch (operand.kind)
    {
        case Ir3::OPERAND_FULL:
            if (PrivateRegisters(emitter, operand.index, operand.index + emitter.repeatCount, false))
                return WritePrivate(emitter, Uint(operand.index) + " + " + inc, false, value);
            return "dm2q_write_full(" + Uint(operand.index) + " + " + inc + ", " + value + ");";
        case Ir3::OPERAND_HALF:
            if (PrivateRegisters(emitter, operand.index, operand.index + emitter.repeatCount, true))
                return WritePrivate(emitter, Uint(operand.index) + " + " + inc, true, value);
            return "dm2q_write_half(" + Uint(operand.index) + " + " + inc + ", (" + value + ") & 0xffffu);";
        case Ir3::OPERAND_REL_FULL:
            return "dm2q_write_full(uint(dm2q_address() + int(" + Uint(operand.value) + ") + int(" + inc + ")), " + value + ");";
        case Ir3::OPERAND_REL_HALF:
            return "dm2q_write_half(uint(dm2q_address() + int(" + Uint(operand.value) + ") + int(" + inc + ")), (" + value +
                   ") & 0xffffu);";
        case Ir3::OPERAND_P0:
            emitter.predication = true;
            return "s.p0[(" + Uint(operand.index) + " + " + inc + ") & 3u] = (" + value + ") != 0u ? 1u : 0u;";
        case Ir3::OPERAND_A0:
            return "s.a0 = (" + value + ") & 0xffffu;";
        case Ir3::OPERAND_A1:
            return "s.a1 = (" + value + ") & 0xffffu;";
        default:
            Reject(emitter, pc, "translator: operand write out of range");
            return "";
    }
}

static bool DstIsFull(const Operand& dst)
{
    return dst.kind == Ir3::OPERAND_FULL || dst.kind == Ir3::OPERAND_REL_FULL;
}

static bool DstIsHalf(const Operand& dst)
{
    return dst.kind == Ir3::OPERAND_HALF || dst.kind == Ir3::OPERAND_REL_HALF;
}

static std::string ReadIntExpr(Emitter& emitter, U32 pc, const Operand& operand, const char* repeat, bool full, U32 cls)
{
    const std::string raw = "(" + ReadOperandExpr(emitter, pc, operand, repeat) + " & " + (full ? "0xffffffffu" : "0xffffu") + ")";

    if (cls == 2u)
    {
        if (operand.flags & Ir3::OPERAND_FLAG_NEG) return "((~" + raw + ") & " + (full ? "0xffffffffu" : "0xffffu") + ")";
        return raw;
    }

    if (cls == 3u)
    {
        std::string signed32 = full ? ("int(" + raw + ")") : ("dm2q_sign_extend(" + raw + ", 16u)");
        std::string result = signed32;
        if (operand.flags & Ir3::OPERAND_FLAG_ABS) result = "abs(" + result + ")";
        if (operand.flags & Ir3::OPERAND_FLAG_NEG) result = "(-(" + result + "))";
        return "(uint(" + result + ") & " + (full ? "0xffffffffu" : "0xffffu") + ")";
    }

    return raw;
}

static std::string ReadFloatExpr(Emitter& emitter, U32 pc, const Operand& operand, const char* repeat, bool full)
{
    const std::string raw = ReadOperandExpr(emitter, pc, operand, repeat);
    std::string bits = full ? "(" + raw + ")" : "dm2q_h2f_bits(" + raw + ")";

    if ((operand.flags & Ir3::OPERAND_FLAG_ABS) != 0u) bits = "(" + bits + " & 0x7fffffffu)";
    if ((operand.flags & Ir3::OPERAND_FLAG_NEG) != 0u) bits = "(" + bits + " ^ 0x80000000u)";

    return "uintBitsToFloat(" + bits + ")";
}

static std::string WriteFloatStmt(Emitter& emitter, U32 pc, const Inst& inst, const char* repeat, const std::string& value, bool full)
{
    const std::string result = (inst.flags & Ir3::INST_FLAG_SAT) != 0u ? "dm2q_saturate(" + value + ")" : value;
    std::string packed;

    if (full) packed = DstIsHalf(inst.dst) ? "dm2q_f2h_zero(" + result + ")" : "floatBitsToUint(" + result + ")";
    else packed = DstIsFull(inst.dst) ? "dm2q_h2f_bits(dm2q_f2h_even(" + result + "))" : "dm2q_f2h_even(" + result + ")";

    return WriteOperandStmt(emitter, pc, inst.dst, repeat, packed);
}

static std::string WriteIntStmt(Emitter& emitter, U32 pc, const Inst& inst, const char* repeat, const std::string& value, bool full)
{
    if (full && DstIsHalf(inst.dst)) return WriteOperandStmt(emitter, pc, inst.dst, repeat, "(" + value + ") & 0xffffu");

    if (!full && DstIsFull(inst.dst))
    {
        const std::string wide = (inst.flags & Ir3::INST_FLAG_SIGNED)
                                     ? ("uint(dm2q_sign_extend((" + value + ") & 0xffffu, 16u))")
                                     : ("((" + value + ") & 0xffffu)");
        return WriteOperandStmt(emitter, pc, inst.dst, repeat, wide);
    }

    const bool wideMask = full || !DstIsHalf(inst.dst);
    return WriteOperandStmt(emitter, pc, inst.dst, repeat, "(" + value + ") & " + (wideMask ? "0xffffffffu" : "0xffffu"));
}

static const char* CompareFloat(U32 cond)
{
    switch (cond)
    {
        case Ir3Isa::COND_LT: return "<";
        case Ir3Isa::COND_LE: return "<=";
        case Ir3Isa::COND_GT: return ">";
        case Ir3Isa::COND_GE: return ">=";
        case Ir3Isa::COND_EQ: return "==";
        default: return "!=";
    }
}

static void OpenRepeat(Emitter& emitter, const Inst& inst)
{
    emitter.repeatCount = inst.repeat;

    if ((inst.flags & Ir3::INST_FLAG_LATCH) != 0u)
    {
        Line(emitter, "{");

        for (U32 source = 0; source < 3u; ++source)
        {
            if (!LatchedRegister(inst.src[source])) continue;

            const std::string name = "dm2q_latch" + Uint(source);

            Line(emitter, ("uint " + name + "[" + Uint(inst.repeat + 1u) + "];").c_str());

            for (U32 iteration = 0; iteration <= inst.repeat; ++iteration)
            {
                const std::string index = Uint(iteration);

                Line(emitter, (name + "[" + index + "] = " + ReadOperandExpr(emitter, 0u, inst.src[source], index.c_str()) + ";").c_str());
            }
        }

        emitter.latched = &inst;
    }

    emitter.repeatStart = emitter.body.size();
    Line(emitter, REPEAT_HEADER);
}

static void CloseRepeat(Emitter& emitter)
{
    Line(emitter, "}");

    const std::string iteration = emitter.body.substr(emitter.repeatStart);
    const std::size_t header = iteration.find(REPEAT_HEADER);

    for (U32 index = 1u; index <= emitter.repeatCount; ++index)
    {
        std::string copy = iteration;

        copy.replace(header, std::strlen(REPEAT_HEADER), "{ const uint rr = " + Uint(index) + ";");
        emitter.body += copy;
    }

    emitter.repeatCount = 0u;

    if (emitter.latched == nullptr) return;

    emitter.latched = nullptr;
    Line(emitter, "}");
}

static void EmitLane(Emitter& emitter, const std::string& stmt)
{
    Line(emitter, ("if (exec) { " + stmt + " }").c_str());
}

static void OutsideCompute(Emitter& emitter, U32 pc, const char* reason)
{
    if (emitter.options != nullptr && emitter.options->preambleOnly)
    {
        EmitLane(emitter, "s.status = 5u;");
        return;
    }

    Reject(emitter, pc, reason);
}

// Applies the .mul2 or .div2 suffix of add.f, mul.f and mad.f.
static std::string ScaleResult(const Inst& inst, const std::string& value)
{
    if (inst.cond == Ir3::RESULT_SCALE_NONE) return value;

    return "(" + value + (inst.cond == Ir3::RESULT_SCALE_MUL2 ? " * 2.0f)" : " * 0.5f)");
}

static void EmitCat2(Emitter& emitter, U32 pc, const Inst& inst)
{
    const Op op = static_cast<Op>(inst.exec);
    const bool full = (inst.flags & Ir3::INST_FLAG_FULL) != 0u;
    const Operand& a = inst.src[0];
    const Operand& b = inst.src[1];

    OpenRepeat(emitter, inst);

    auto floatBinary = [&](const std::string& expr) {
        Line(emitter, ("float x = " + ReadFloatExpr(emitter, pc, a, "rr", full) + ";").c_str());
        Line(emitter, ("float y = " + ReadFloatExpr(emitter, pc, b, "rr", full) + ";").c_str());
        EmitLane(emitter, WriteFloatStmt(emitter, pc, inst, "rr", expr, full));
    };

    switch (op)
    {
        case Op::AddF: floatBinary(ScaleResult(inst, "(x + y)")); break;
        case Op::MulF: floatBinary(ScaleResult(inst, "(x * y)")); break;
        case Op::MinF: floatBinary("dm2q_min(x, y)"); break;
        case Op::MaxF: floatBinary("dm2q_max(x, y)"); break;
        case Op::SignF:
            Line(emitter, ("float x = " + ReadFloatExpr(emitter, pc, a, "rr", full) + ";").c_str());
            EmitLane(emitter, WriteFloatStmt(emitter, pc, inst, "rr", "((x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : x))", full));
            break;
        case Op::AbsnegF:
            Line(emitter, ("float x = " + ReadFloatExpr(emitter, pc, a, "rr", full) + ";").c_str());
            EmitLane(emitter, WriteFloatStmt(emitter, pc, inst, "rr", "x", full));
            break;
        case Op::FloorF:
        case Op::CeilF:
        case Op::TruncF:
        {
            Line(emitter, ("float x = " + ReadFloatExpr(emitter, pc, a, "rr", full) + ";").c_str());
            const char* fn = op == Op::FloorF ? "floor(x)" : (op == Op::CeilF ? "ceil(x)" : "trunc(x)");
            EmitLane(emitter, WriteFloatStmt(emitter, pc, inst, "rr", fn, full));
            break;
        }
        case Op::RndneF:
            Line(emitter, ("float x = " + ReadFloatExpr(emitter, pc, a, "rr", full) + ";").c_str());
            EmitLane(emitter, WriteFloatStmt(emitter, pc, inst, "rr", "roundEven(x)", full));
            break;
        case Op::RndazF:
            Line(emitter, ("float x = " + ReadFloatExpr(emitter, pc, a, "rr", full) + ";").c_str());
            EmitLane(emitter, WriteFloatStmt(emitter, pc, inst, "rr", "dm2q_round_away(x)", full));
            break;
        case Op::CmpsF:
        case Op::CmpvF:
        {
            const std::string truth = op == Op::CmpvF ? "0xffffffffu" : "1u";
            Line(emitter, ("float x = " + ReadFloatExpr(emitter, pc, a, "rr", full) + ";").c_str());
            Line(emitter, ("float y = " + ReadFloatExpr(emitter, pc, b, "rr", full) + ";").c_str());
            const std::string cmp = std::string("(x ") + CompareFloat(inst.cond) + " y) ? " + truth + " : 0u";
            EmitLane(emitter, WriteOperandStmt(emitter, pc, inst.dst, "rr", cmp));
            break;
        }
        case Op::CmpsU:
        case Op::CmpsS:
        case Op::CmpvU:
        case Op::CmpvS:
        {
            const bool sign = op == Op::CmpsS || op == Op::CmpvS;
            const std::string truth = op == Op::CmpvU || op == Op::CmpvS ? "0xffffffffu" : "1u";
            Line(emitter, ("uint x = " + ReadIntExpr(emitter, pc, a, "rr", full, 1u) + ";").c_str());
            Line(emitter, ("uint y = " + ReadIntExpr(emitter, pc, b, "rr", full, 1u) + ";").c_str());
            std::string cmp;
            if (!sign)
            {
                cmp = std::string("(x ") + CompareFloat(inst.cond) + " y) ? " + truth + " : 0u";
            }
            else
            {
                const std::string sx = full ? "int(x)" : "dm2q_sign_extend(x, 16u)";
                const std::string sy = full ? "int(y)" : "dm2q_sign_extend(y, 16u)";
                cmp = "(" + sx + " " + CompareFloat(inst.cond) + " " + sy + ") ? " + truth + " : 0u";
            }
            EmitLane(emitter, WriteOperandStmt(emitter, pc, inst.dst, "rr", cmp));
            break;
        }
        case Op::AddU:
        case Op::AddS:
        case Op::SubU:
        case Op::SubS:
        {
            const bool sign = op == Op::AddS || op == Op::SubS;
            const bool sub = op == Op::SubU || op == Op::SubS;
            Line(emitter, ("uint x = " + ReadIntExpr(emitter, pc, a, "rr", full, 1u) + ";").c_str());
            Line(emitter, ("uint y = " + ReadIntExpr(emitter, pc, b, "rr", full, 1u) + ";").c_str());
            const bool halve = (inst.flags & Ir3::INST_FLAG_EI) != 0u;
            const bool sat = (inst.flags & Ir3::INST_FLAG_SAT) != 0u;
            const std::string shape = std::string(sign ? "true" : "false") + ", " + (full ? "true" : "false") + ", ";
            const std::string saturate = sat ? "true" : "false";
            const std::string result = sub ? "dm2q_sub(x, y, " + shape + saturate + ")"
                                           : "dm2q_add(x, y, " + shape + (halve ? "true" : "false") + ", " + saturate + ")";
            EmitLane(emitter, WriteIntStmt(emitter, pc, inst, "rr", result, full));
            break;
        }
        case Op::MinU:
        case Op::MinS:
        case Op::MaxU:
        case Op::MaxS:
        {
            const bool uns = op == Op::MinU || op == Op::MaxU;
            const bool isMin = op == Op::MinU || op == Op::MinS;
            Line(emitter, ("uint x = " + ReadIntExpr(emitter, pc, a, "rr", full, 1u) + ";").c_str());
            Line(emitter, ("uint y = " + ReadIntExpr(emitter, pc, b, "rr", full, 1u) + ";").c_str());
            std::string result;
            if (uns)
            {
                result = std::string("((x < y) == ") + (isMin ? "true" : "false") + ") ? x : y";
            }
            else
            {
                const std::string sx = full ? "int(x)" : "dm2q_sign_extend(x, 16u)";
                const std::string sy = full ? "int(y)" : "dm2q_sign_extend(y, 16u)";
                result = "((" + sx + " < " + sy + ") == " + (isMin ? "true" : "false") + ") ? x : y";
            }
            EmitLane(emitter, WriteIntStmt(emitter, pc, inst, "rr", result, full));
            break;
        }
        case Op::AbsnegS:
            EmitLane(emitter, WriteIntStmt(emitter, pc, inst, "rr", ReadIntExpr(emitter, pc, a, "rr", full, 3u), full));
            break;
        case Op::AndB:
        case Op::OrB:
        case Op::XorB:
        {
            const U32 bitClass = (inst.flags & Ir3::INST_FLAG_SAT) != 0u ? 3u : 2u;

            Line(emitter, ("uint x = " + ReadIntExpr(emitter, pc, a, "rr", full, bitClass) + ";").c_str());
            Line(emitter, ("uint y = " + ReadIntExpr(emitter, pc, b, "rr", full, bitClass) + ";").c_str());
            const char* fn = op == Op::AndB ? "(x & y)" : (op == Op::OrB ? "(x | y)" : "(x ^ y)");
            EmitLane(emitter, WriteIntStmt(emitter, pc, inst, "rr", fn, full));
            break;
        }
        case Op::NotB:
            EmitLane(emitter, WriteIntStmt(emitter, pc, inst, "rr", "(~" + ReadIntExpr(emitter, pc, a, "rr", full, 2u) + ") & " +
                                                                         std::string(full ? "0xffffffffu" : "0xffffu"),
                                           full));
            break;
        case Op::ShlB:
        case Op::ShrB:
        case Op::AshrB:
        case Op::GetbitB:
        {
            const U32 width = full ? 32u : 16u;
            Line(emitter, ("uint x = " + ReadIntExpr(emitter, pc, a, "rr", full, 2u) + ";").c_str());
            Line(emitter, ("uint sh = " + ReadIntExpr(emitter, pc, b, "rr", full, 2u) + " & " + Uint(width - 1u) + ";").c_str());
            std::string result;
            if (op == Op::GetbitB) result = "(x >> sh) & 1u";
            else if (op == Op::ShlB) result = "(x << sh) & " + std::string(full ? "0xffffffffu" : "0xffffu");
            else if (op == Op::ShrB) result = "x >> sh";
            else result = "uint((" + std::string(full ? "int(x)" : "dm2q_sign_extend(x, 16u)") + ") >> sh) & " +
                          std::string(full ? "0xffffffffu" : "0xffffu");
            EmitLane(emitter, WriteIntStmt(emitter, pc, inst, "rr", result, full));
            break;
        }
        case Op::MulU24:
        case Op::MulS24:
        case Op::MullU:
        {
            Line(emitter, ("uint x = " + ReadIntExpr(emitter, pc, a, "rr", full, 1u) + ";").c_str());
            Line(emitter, ("uint y = " + ReadIntExpr(emitter, pc, b, "rr", full, 1u) + ";").c_str());
            std::string result;
            if (op == Op::MulU24) result = "(x & 0xffffffu) * (y & 0xffffffu)";
            else if (op == Op::MulS24) result = "uint(dm2q_sign_extend(x, 24u)) * uint(dm2q_sign_extend(y, 24u))";
            else result = "(x & 0xffffu) * (y & 0xffffu)";
            EmitLane(emitter, WriteOperandStmt(emitter, pc, inst.dst, "rr", result));
            break;
        }
        case Op::BfrevB:
        case Op::ClzB:
        case Op::ClzS:
        case Op::CbitsB:
        {
            const U32 width = full ? 32u : 16u;
            Line(emitter, ("uint x = " + ReadIntExpr(emitter, pc, a, "rr", full, 2u) + ";").c_str());
            std::string result;
            if (op == Op::BfrevB) result = "bitfieldReverse(x) >> " + Uint(32u - width);
            else if (op == Op::ClzB) result = "(x == 0u ? 0xffffffffu : (dm2q_count_leading(x) - " + Uint(32u - width) + ")) & " +
                                              std::string(full ? "0xffffffffu" : "0xffffu");
            else if (op == Op::CbitsB) result = "uint(bitCount(x))";
            else
            {
                Line(emitter, ("uint sm = (x >> " + Uint(width - 1u) + ") != 0u ? " + std::string(full ? "0xffffffffu" : "0xffffu") + " : 0u;").c_str());
                Line(emitter, ("uint xv = (x ^ sm) & " + std::string(full ? "0xffffffffu" : "0xffffu") + ";").c_str());
                result = "(xv == 0u ? 0xffffffffu : (dm2q_count_leading(xv) - " + Uint(32u - width) + ")) & " + std::string(full ? "0xffffffffu" : "0xffffu");
            }
            EmitLane(emitter, WriteIntStmt(emitter, pc, inst, "rr", result, full));
            break;
        }
        case Op::BaryF:
        case Op::FlatB:
        {
            Line(emitter, ("uint inloc = " + ReadOperandExpr(emitter, pc, a, "rr") + ";").c_str());
            Line(emitter, "bool located = exec && dm2q_varying_valid(inloc);");
            if (op == Op::FlatB)
            {
                const std::string plane = "dm2q_read_varying(inloc * 3u)";
                const std::string value = DstIsHalf(inst.dst) ? "(" + plane + " & 0xffffu)" : plane;
                EmitLane(emitter, "if (located) { " + WriteOperandStmt(emitter, pc, inst.dst, "rr", value) + " }");
            }
            else
            {
                Line(emitter, ("float ii = uintBitsToFloat(dm2q_flush32(dm2q_read_full(" + Uint(b.index) + ")));").c_str());
                Line(emitter, ("float jj = uintBitsToFloat(dm2q_flush32(dm2q_read_full(" + Uint(b.index + 1u) + ")));").c_str());
                Line(emitter, "float p0 = uintBitsToFloat(dm2q_flush32(dm2q_read_varying(inloc * 3u)));");
                Line(emitter, "float p1 = uintBitsToFloat(dm2q_flush32(dm2q_read_varying(inloc * 3u + 1u)));");
                Line(emitter, "float p2 = uintBitsToFloat(dm2q_flush32(dm2q_read_varying(inloc * 3u + 2u)));");
                EmitLane(emitter, "if (located) { " + WriteFloatStmt(emitter, pc, inst, "rr", "dm2q_bary(p0, p1, p2, ii, jj)", true) + " }");
            }
            break;
        }
        default:
            Reject(emitter, pc, inst.reason != nullptr ? inst.reason : Ir3Isa::OpName(op));
            break;
    }

    CloseRepeat(emitter);
}

static void EmitCat3(Emitter& emitter, U32 pc, const Inst& inst)
{
    const Op op = static_cast<Op>(inst.exec);
    const bool full = (inst.flags & Ir3::INST_FLAG_FULL) != 0u;

    OpenRepeat(emitter, inst);

    switch (op)
    {
        case Op::MadF32:
        case Op::MadF16:
        case Op::Mad32F16:
        {
            const bool factorFull = full && op != Op::Mad32F16;
            Line(emitter, ("float x = " + ReadFloatExpr(emitter, pc, inst.src[0], "rr", factorFull) + ";").c_str());
            Line(emitter, ("float y = " + ReadFloatExpr(emitter, pc, inst.src[1], "rr", factorFull) + ";").c_str());
            Line(emitter, ("float z = " + ReadFloatExpr(emitter, pc, inst.src[2], "rr", full) + ";").c_str());
            EmitLane(emitter, WriteFloatStmt(emitter, pc, inst, "rr", ScaleResult(inst, "dm2q_mad(x, y, z)"), full));
            break;
        }
        case Op::MadU24:
        case Op::MadS24:
        {
            Line(emitter, ("uint x = " + ReadIntExpr(emitter, pc, inst.src[0], "rr", true, 1u) + ";").c_str());
            Line(emitter, ("uint y = " + ReadIntExpr(emitter, pc, inst.src[1], "rr", true, 1u) + ";").c_str());
            Line(emitter, ("uint z = " + ReadIntExpr(emitter, pc, inst.src[2], "rr", true, 1u) + ";").c_str());
            const std::string product = op == Op::MadU24
                                            ? "(x & 0xffffffu) * (y & 0xffffffu)"
                                            : "uint(dm2q_sign_extend(x, 24u)) * uint(dm2q_sign_extend(y, 24u))";
            EmitLane(emitter, WriteOperandStmt(emitter, pc, inst.dst, "rr", "(" + product + ") + z"));
            break;
        }
        case Op::MadshM16:
        case Op::MadshU16:
        {
            Line(emitter, ("uint x = " + ReadIntExpr(emitter, pc, inst.src[0], "rr", true, 1u) + ";").c_str());
            Line(emitter, ("uint y = " + ReadIntExpr(emitter, pc, inst.src[1], "rr", true, 1u) + ";").c_str());
            Line(emitter, ("uint z = " + ReadIntExpr(emitter, pc, inst.src[2], "rr", true, 1u) + ";").c_str());
            const std::string product = op == Op::MadshM16 ? "(x & 0xffffu) * (y >> 16)" : "(x >> 16) * (y & 0xffffu)";
            EmitLane(emitter, WriteOperandStmt(emitter, pc, inst.dst, "rr", "((" + product + ") << 16) + z"));
            break;
        }
        case Op::SelB16:
        case Op::SelB32:
        {
            Line(emitter, ("uint cond = " + ReadIntExpr(emitter, pc, inst.src[1], "rr", full, 1u) + ";").c_str());
            const std::string chosenA = ReadOperandExpr(emitter, pc, inst.src[0], "rr");
            const std::string chosenC = ReadOperandExpr(emitter, pc, inst.src[2], "rr");
            const std::string mask = full ? "0xffffffffu" : "0xffffu";
            Line(emitter, ("uint value = (cond != 0u) ? ((" + chosenA + ") & " + mask + ") : ((" + chosenC + ") & " + mask + ");").c_str());
            if (inst.src[0].flags & Ir3::OPERAND_FLAG_NEG)
                Line(emitter, ("if (cond != 0u) value ^= " + std::string(full ? "0x80000000u" : "0x8000u") + ";").c_str());
            if (inst.src[2].flags & Ir3::OPERAND_FLAG_NEG)
                Line(emitter, ("if (cond == 0u) value ^= " + std::string(full ? "0x80000000u" : "0x8000u") + ";").c_str());
            EmitLane(emitter, WriteIntStmt(emitter, pc, inst, "rr", "value", full));
            break;
        }
        case Op::SelS16:
        case Op::SelS32:
        case Op::SelF16:
        case Op::SelF32:
        {
            if (op == Op::SelF16 || op == Op::SelF32)
            {
                Line(emitter, ("bool positive = " + ReadFloatExpr(emitter, pc, inst.src[1], "rr", full) + " >= 0.0f;").c_str());
            }
            else
            {
                Line(emitter, ("uint cond = " + ReadIntExpr(emitter, pc, inst.src[1], "rr", full, 3u) + ";").c_str());
                Line(emitter, (std::string("bool positive = ") + (full ? "int(cond) > 0;" : "dm2q_sign_extend(cond, 16u) > 0;")).c_str());
            }

            const std::string chosenA = ReadOperandExpr(emitter, pc, inst.src[0], "rr");
            const std::string chosenC = ReadOperandExpr(emitter, pc, inst.src[2], "rr");
            const std::string mask = full ? "0xffffffffu" : "0xffffu";
            const std::string sign = full ? "0x80000000u" : "0x8000u";
            Line(emitter, ("uint value = positive ? ((" + chosenA + ") & " + mask + ") : ((" + chosenC + ") & " + mask + ");").c_str());
            if (inst.src[0].flags & Ir3::OPERAND_FLAG_NEG) Line(emitter, ("if (positive) value ^= " + sign + ";").c_str());
            if (inst.src[2].flags & Ir3::OPERAND_FLAG_NEG) Line(emitter, ("if (!positive) value ^= " + sign + ";").c_str());
            EmitLane(emitter, WriteIntStmt(emitter, pc, inst, "rr", "value", full));
            break;
        }
        case Op::SadS16:
        case Op::SadS32:
        case Op::Shrm:
        case Op::Shlm:
        case Op::Shrg:
        case Op::Shlg:
        case Op::Andg:
        {
            const bool sad = op == Op::SadS16 || op == Op::SadS32;
            const std::string mask = full ? "0xffffffffu" : "0xffffu";
            Line(emitter, ("uint x = " + ReadIntExpr(emitter, pc, inst.src[0], "rr", full, 1u) + ";").c_str());
            Line(emitter, ("uint y = " + ReadIntExpr(emitter, pc, inst.src[1], "rr", full, sad ? 3u : 1u) + ";").c_str());
            Line(emitter, ("uint z = " + ReadIntExpr(emitter, pc, inst.src[2], "rr", full, 1u) + ";").c_str());
            const std::string shift = "(x & " + Uint(full ? 31u : 15u) + ")";
            std::string result;
            if (sad) result = "x + y + z";
            else if (op == Op::Shrm) result = "(y >> " + shift + ") & z";
            else if (op == Op::Shlm) result = "(y << " + shift + ") & z";
            else if (op == Op::Shrg) result = "(y >> " + shift + ") | z";
            else if (op == Op::Shlg) result = "(y << " + shift + ") | z";
            else result = "(y & x) | z";
            EmitLane(emitter, WriteIntStmt(emitter, pc, inst, "rr", "(" + result + ") & " + mask, full));
            break;
        }
        case Op::Dp2acc:
        case Op::Dp4acc:
        {
            const bool four = op == Op::Dp4acc;
            Line(emitter, ("uint x = " + ReadIntExpr(emitter, pc, inst.src[0], "rr", true, 1u) + ";").c_str());
            Line(emitter, ("uint y = " + ReadIntExpr(emitter, pc, inst.src[1], "rr", true, 1u) + ";").c_str());
            Line(emitter, ("uint z = " + ReadIntExpr(emitter, pc, inst.src[2], "rr", true, 1u) + ";").c_str());
            EmitLane(emitter, WriteOperandStmt(emitter, pc, inst.dst, "rr",
                                               "dm2q_dot_acc(x, y, z, " + Uint(!four && inst.cond != 0u ? 2u : 0u) + ", " + Uint(four ? 4u : 2u) + ", " +
                                                   ((inst.flags & Ir3::INST_FLAG_SIGNED) ? "true" : "false") + ", " +
                                                   ((inst.flags & Ir3::INST_FLAG_SAT) ? "true" : "false") + ")"));
            break;
        }
        default:
            Reject(emitter, pc, inst.reason != nullptr ? inst.reason : Ir3Isa::OpName(op));
            break;
    }

    CloseRepeat(emitter);
}

static void EmitCat4(Emitter& emitter, U32 pc, const Inst& inst)
{
    const Op op = static_cast<Op>(inst.exec);
    const bool full = (inst.flags & Ir3::INST_FLAG_FULL) != 0u;

    OpenRepeat(emitter, inst);
    Line(emitter, ("float x = " + ReadFloatExpr(emitter, pc, inst.src[0], "rr", full) + ";").c_str());

    const char* expr = "sqrt(x)";
    switch (op)
    {
        case Op::Rcp: expr = "(1.0f / x)"; break;
        case Op::Rsq:
        case Op::Hrsq: expr = "(1.0f / sqrt(x))"; break;
        case Op::Log2:
        case Op::Hlog2: expr = "log2(x)"; break;
        case Op::Exp2:
        case Op::Hexp2: expr = "exp2(x)"; break;
        case Op::Sin: expr = "sin(x)"; break;
        case Op::Cos: expr = "cos(x)"; break;
        default: expr = "sqrt(x)"; break;
    }

    EmitLane(emitter, WriteFloatStmt(emitter, pc, inst, "rr", expr, full));
    CloseRepeat(emitter);
}

static void EmitMov(Emitter& emitter, U32 pc, const Inst& inst)
{
    OpenRepeat(emitter, inst);
    Line(emitter, ("uint raw = " + ReadOperandExpr(emitter, pc, inst.src[0], "rr") + ";").c_str());
    Line(emitter, ("uint value = " + ConvertExpr("raw", inst.srcType, inst.dstType, inst.round, (inst.flags & Ir3::INST_FLAG_SAT) != 0u) + ";").c_str());
    EmitLane(emitter, WriteOperandStmt(emitter, pc, inst.dst, "rr", "value"));
    CloseRepeat(emitter);
}

static void EmitParallelMov(Emitter& emitter, U32 pc, const Inst& inst, const Instr& instr)
{
    const bool srcHalf = Ir3Isa::TypeIsHalf(inst.srcType);
    const bool dstHalf = Ir3Isa::TypeIsHalf(inst.dstType);
    U32 srcNums[4] = { 0u, 0u, 0u, 0u };
    U32 dstNums[4] = { 0u, 0u, 0u, 0u };
    U32 count = 0u;

    if (instr.form == Form::Cat1Swz)
    {
        srcNums[0] = instr.src[0].num;
        srcNums[1] = instr.src[1].num;
        dstNums[0] = instr.dsts[0].num;
        dstNums[1] = instr.dsts[1].num;
        count = 2u;
    }
    else if (instr.form == Form::Cat1Gat)
    {
        for (U32 index = 0; index < 4u; ++index)
        {
            srcNums[index] = instr.src[index].num;
            dstNums[index] = instr.dsts[0].num + index;
        }
        count = 4u;
    }
    else
    {
        for (U32 index = 0; index < 4u; ++index)
        {
            srcNums[index] = instr.src[0].num + index;
            dstNums[index] = instr.dsts[index].num;
        }
        count = 4u;
    }

    for (U32 index = 0; index < count; ++index)
    {
        Line(emitter, ("uint raw" + Uint(index) + " = " + ReadRegister(emitter, srcNums[index], srcHalf) + ";").c_str());
    }

    for (U32 index = 0; index < count; ++index)
    {
        const std::string value =
            ConvertExpr("raw" + Uint(index), inst.srcType, inst.dstType, inst.round, (inst.flags & Ir3::INST_FLAG_SAT) != 0u);
        EmitLane(emitter, WriteRegister(emitter, dstNums[index], dstHalf, value));
    }
}

static bool FetchSlot(Emitter& emitter, U32 pc, const Instr& instr, U32& textureSlot)
{
    textureSlot = instr.tex;

    if (instr.s2enBindless)
    {
        const Ir3Msl::Binding* binding = Ir3Msl::FindBinding(emitter.bindings, *emitter.program, pc);

        if (binding == nullptr)
        {
            Reject(emitter, pc, "translator: indirect or unbindable texture instruction");
            return false;
        }

        textureSlot = binding->textureSlot;
    }

    if (instr.src[0].kind != SrcKind::Gpr)
    {
        Reject(emitter, pc, "translator: texture coordinates not in registers");
        return false;
    }

    return true;
}

static std::string SampleSource(const Emitter& emitter, U32 comp, bool half)
{
    std::string value = PrivateRegisters(emitter, comp, comp, half) ? ReadPrivate(emitter, Uint(comp), half)
                                                                    : "dm2q_sample_source(" + Uint(comp) + ", " + (half ? "true" : "false") + ")";

    for (std::size_t entry = 0; entry < emitter.pendingAliases.size(); ++entry)
    {
        if (emitter.pendingAliases[entry].first != comp || emitter.pendingAliases[entry].second != half) continue;

        value = "(((s.aliasValid >> " + Uint(static_cast<U32>(entry)) + ") & 1u) != 0u ? s.aliasValue[" + Uint(static_cast<U32>(entry)) + "] : " + value + ")";
    }

    return value;
}

static void ResetAliases(Emitter& emitter)
{
    emitter.pendingAliases.clear();
    Line(emitter, "s.aliasValid = 0u;");
}

static std::string FetchCoordinate(const Emitter& emitter, const Instr& instr, U32 index)
{
    const std::string raw = SampleSource(emitter, instr.src[0].num + index, !instr.full);

    return instr.full ? "int(" + raw + ")" : "dm2q_sign_extend(" + raw + ", 16u)";
}

static void EmitTexelFetch(Emitter& emitter, U32 pc, const Instr& instr)
{
    U32 textureSlot = 0u;

    if (!FetchSlot(emitter, pc, instr, textureSlot)) return;

    const bool layered = instr.is3d || instr.isArray;
    const bool resultHalf = Ir3Isa::TypeIsHalf(instr.type);
    const bool integerResult = instr.type != Ir3Isa::TYPE_F16 && instr.type != Ir3Isa::TYPE_F32;

    Line(emitter, "uvec4 fetchedRaw;");
    Line(emitter, "vec4 fetchedValue;");

    const std::string coordinates = Uint(textureSlot) + ", " + FetchCoordinate(emitter, instr, 0u) + ", " + FetchCoordinate(emitter, instr, 1u) + ", " +
                                    (layered ? FetchCoordinate(emitter, instr, 2u) : std::string("0"));

    if (instr.op == Op::Isam)
    {
        Line(emitter, ("dm2q_fetch(" + coordinates + ", fetchedRaw, fetchedValue);").c_str());
    }
    else
    {
        const std::string source = instr.op == Op::Isaml ? SampleSource(emitter, instr.src[1].num, !instr.full) : std::string("0u");
        const std::string lod = instr.full ? "int(" + source + ")" : "dm2q_sign_extend(" + source + ", 16u)";
        const std::string sampleIndex = instr.op == Op::Isamm ? FetchCoordinate(emitter, instr, layered ? 3u : 2u) : std::string("0");

        Line(emitter, ("dm2q_fetch_level(" + coordinates + ", " + lod + ", " + sampleIndex + ", fetchedRaw, fetchedValue);").c_str());
    }

    for (U32 component = 0; component < 4u; ++component)
    {
        if ((instr.wrmask & (1u << component)) == 0u) continue;

        const U32 dst = instr.dst.num + component;
        const std::string rawValue = "fetchedRaw[" + Uint(component) + "]";
        const std::string floatValue = "fetchedValue[" + Uint(component) + "]";

        if (integerResult && resultHalf) EmitLane(emitter, WriteRegister(emitter, dst, true, rawValue));
        else if (integerResult) EmitLane(emitter, WriteRegister(emitter, dst, false, rawValue));
        else if (resultHalf) EmitLane(emitter, WriteRegister(emitter, dst, true, "dm2q_f2h_trunc(" + floatValue + ")"));
        else EmitLane(emitter, WriteRegister(emitter, dst, false, "floatBitsToUint(" + floatValue + ")"));
    }
}

static void EmitBufferFetch(Emitter& emitter, U32 pc, const Instr& instr)
{
    U32 textureSlot = 0u;

    if (!FetchSlot(emitter, pc, instr, textureSlot)) return;

    const bool resultHalf = Ir3Isa::TypeIsHalf(instr.type);
    const U32 offset = instr.src[1].kind == SrcKind::Immed ? instr.src[1].imm : 0u;

    Line(emitter, ("int element = " + FetchCoordinate(emitter, instr, 0u) + " + " + std::to_string(offset) + ";").c_str());

    for (U32 component = 0; component < 4u; ++component)
    {
        if ((instr.wrmask & (1u << component)) == 0u) continue;

        const U32 dst = instr.dst.num + component;
        const std::string value =
            "dm2q_buffer_element(" + Uint(textureSlot) + ", element + " + std::to_string(component) + ", " + (resultHalf ? "2u" : "4u") + ")";

        if (resultHalf) EmitLane(emitter, WriteRegister(emitter, dst, true, value));
        else EmitLane(emitter, WriteRegister(emitter, dst, false, value));
    }
}

static bool IsTextureQuery(Op op)
{
    return op == Op::Getsize || op == Op::Getinfo || op == Op::Getlod;
}

static void EmitTextureQuery(Emitter& emitter, U32 pc, const Instr& instr)
{
    U32 textureSlot = instr.tex;
    U32 samplerSlot = instr.samp;

    if (instr.s2enBindless)
    {
        const Ir3Msl::Binding* binding = Ir3Msl::FindBinding(emitter.bindings, *emitter.program, pc);

        if (binding == nullptr)
        {
            Reject(emitter, pc, "translator: indirect or unbindable texture instruction");
            return;
        }

        textureSlot = binding->textureSlot;
        samplerSlot = binding->samplerSlot;
    }

    const std::string slot = Uint(textureSlot);

    if (instr.op == Op::Getinfo)
    {
        Line(emitter, ("uvec4 queried = dm2q_texture_info(" + slot + ");").c_str());
    }
    else if (instr.op == Op::Getsize)
    {
        Line(emitter, ("uvec4 queried = dm2q_texture_size(" + slot + ", " + SampleSource(emitter, instr.src[0].num, !instr.full) + ");").c_str());
    }
    else
    {
        const auto coordinate = [&](U32 index) {
            const std::string raw = SampleSource(emitter, instr.src[0].num + index, !instr.full);

            return instr.full ? "uintBitsToFloat(" + raw + ")" : "dm2q_h2f(" + raw + ")";
        };

        Line(emitter, ("vec2 lods = dm2q_texture_lod(" + slot + ", " + Uint(samplerSlot) + ", " + coordinate(0u) + ", " + coordinate(1u) + ", " +
                       (instr.is3d ? coordinate(2u) : std::string("0.0f")) + ");")
                          .c_str());
        Line(emitter, "ivec2 fixedLods = ivec2(roundEven(clamp(lods, vec2(-64.0f), vec2(64.0f)) * 256.0f));");
        Line(emitter, "uvec4 queried = uvec4(uint(fixedLods.x), uint(fixedLods.y), 0u, 0u);");
    }

    const bool resultFloat = instr.type == Ir3Isa::TYPE_F16 || instr.type == Ir3Isa::TYPE_F32;
    const bool resultHalf = Ir3Isa::TypeIsHalf(instr.type);

    if (resultFloat)
    {
        Reject(emitter, pc, "translator: texture query with a float result");
        return;
    }

    for (U32 component = 0; component < 4u; ++component)
    {
        if ((instr.wrmask & (1u << component)) == 0u) continue;

        const std::string value = "queried[" + Uint(component) + "]";

        if (resultHalf) EmitLane(emitter, WriteRegister(emitter, instr.dst.num + component, true, value));
        else EmitLane(emitter, WriteRegister(emitter, instr.dst.num + component, false, value));
    }
}

static void EmitRealSample(Emitter& emitter, U32 pc, const Instr& instr)
{
    const Op op = instr.op;

    if (op == Op::Isam && instr.svFlag && !instr.is3d && !instr.isArray)
    {
        EmitBufferFetch(emitter, pc, instr);
        return;
    }

    if (IsTextureQuery(op))
    {
        EmitTextureQuery(emitter, pc, instr);
        return;
    }

    if ((op == Op::Isam && !instr.svFlag) || op == Op::Isaml || op == Op::Isamm)
    {
        EmitTexelFetch(emitter, pc, instr);
        return;
    }

    const bool gather = op == Op::Gather4r || op == Op::Gather4g || op == Op::Gather4b || op == Op::Gather4a;

    if (op != Op::Sam && op != Op::Samb && op != Op::Saml && !gather)
    {
        Reject(emitter, pc, "translator: unsupported texture instruction");
        return;
    }

    U32 textureSlot = instr.tex;
    U32 samplerSlot = instr.samp;

    if (instr.s2enBindless)
    {
        const Ir3Msl::Binding* binding = Ir3Msl::FindBinding(emitter.bindings, *emitter.program, pc);

        if (binding == nullptr)
        {
            Reject(emitter, pc, "translator: indirect or unbindable texture instruction");
            return;
        }

        textureSlot = binding->textureSlot;
        samplerSlot = binding->samplerSlot;
    }

    if (instr.src[0].kind != SrcKind::Gpr)
    {
        Reject(emitter, pc, "translator: texture coordinates not in registers");
        return;
    }

    const bool srcHalf = !instr.full;
    const bool resultHalf = Ir3Isa::TypeIsHalf(instr.type);
    const auto coordinate = [&](U32 index) {
        const std::string raw = SampleSource(emitter, instr.src[0].num + index, srcHalf);

        return srcHalf ? ("dm2q_h2f(" + raw + " & 0xffffu)") : ("uintBitsToFloat(" + raw + ")");
    };

    Line(emitter, ("float su = " + coordinate(0u) + ";").c_str());
    Line(emitter, ("float sv = " + coordinate(1u) + ";").c_str());

    if (instr.src[1].kind == SrcKind::Gpr)
    {
        const std::string raw = SampleSource(emitter, instr.src[1].num, srcHalf);

        Line(emitter, ("float extra = " + (srcHalf ? ("dm2q_h2f(" + raw + " & 0xffffu)") : ("uintBitsToFloat(" + raw + ")")) + ";").c_str());
    }
    else
    {
        Line(emitter, "float extra = 0.0f;");
    }

    Line(emitter, ("float sr = " + ((instr.is3d || instr.isArray) ? coordinate(2u) : std::string("0.0f")) + ";").c_str());
    Line(emitter, ("float sa = " + ((instr.is3d && instr.isArray) ? coordinate(3u) : std::string("0.0f")) + ";").c_str());

    if (gather)
    {
        const U32 component = static_cast<U32>(op) - static_cast<U32>(Op::Gather4r);

        Line(emitter, ("vec4 sampled = dm2q_gather(" + Uint(textureSlot) + ", " + Uint(samplerSlot) + ", su, sv, sr, sa, " + Uint(component) + ");").c_str());
    }
    else
    {
        if (op == Op::Saml) Line(emitter, "float lod = extra;");
        else if (emitter.options != nullptr && emitter.options->vertex) Line(emitter, "float lod = 0.0f;");
        else Line(emitter, ("float lod = dm2q_quad_lod(" + Uint(textureSlot) + ", su, sv);").c_str());

        if (op == Op::Samb) Line(emitter, "lod += extra;");

        Line(emitter, ("vec4 sampled = dm2q_sample3(" + Uint(textureSlot) + ", " + Uint(samplerSlot) + ", su, sv, sr, sa, lod);").c_str());
    }

    for (U32 component = 0; component < 4u; ++component)
    {
        if ((instr.wrmask & (1u << component)) == 0u) continue;

        const U32 dst = instr.dst.num + component;
        const std::string value = "sampled[" + Uint(component) + "]";

        if (resultHalf) EmitLane(emitter, WriteRegister(emitter, dst, true, "dm2q_f2h_trunc(" + value + ")"));
        else EmitLane(emitter, WriteRegister(emitter, dst, false, "floatBitsToUint(" + value + ")"));
    }
}

static void EmitAlias(Emitter& emitter, U32 pc, const Instr& instr)
{
    emitter.aliases = true;

    if (instr.aliasScope >= 2u)
    {
        Reject(emitter, pc, "translator: alias.mem");
        return;
    }

    const Src& src = instr.src[0];
    const bool half = instr.aliasTypeSize == 0u;

    if (instr.aliasScope == 1u)
    {
        if (src.kind == SrcKind::Gpr)
        {
            Reject(emitter, pc, "translator: alias.rt from a GPR");
            return;
        }

        if (instr.dst.num >= 32u) return;

        const std::string value = src.kind == SrcKind::Const ? "dm2q_read_const(" + std::to_string(src.num) + ")" : Uint(src.imm);

        Line(emitter, ("if (dm2q_vote_any(exec)) { s.rtAliasValid |= " + Uint(1ull << instr.dst.num) + "; s.rtAliasValue[" + Uint(instr.dst.num) +
                       "] = (" + value + ")" + (half ? " & 0xffffu" : "") + "; }")
                          .c_str());
        return;
    }

    std::string value;

    if (src.kind == SrcKind::Gpr) value = ReadRegister(emitter, src.num, half);
    else if (src.kind == SrcKind::Const) value = "(dm2q_read_const(" + std::to_string(src.num) + ")" + (half ? " & 0xffffu)" : ")");
    else value = Uint(half ? (src.imm & 0xffffu) : src.imm);

    if (emitter.pendingAliases.size() >= ALIAS_ENTRIES) return;

    const U32 entry = static_cast<U32>(emitter.pendingAliases.size());

    emitter.pendingAliases.emplace_back(instr.dst.num, half);
    EmitLane(emitter, "s.aliasValid |= " + Uint(1u << entry) + "; s.aliasValue[" + Uint(entry) + "] = " + value + ";");
}

static void EmitSample(Emitter& emitter, U32 pc, const Instr& instr)
{
    static const U32 HALF_VALUES[4] = { 0x3800u, 0x3400u, 0x3a00u, 0x3c00u };
    const bool half = Ir3Isa::TypeIsHalf(instr.type);

    if (emitter.options != nullptr && emitter.options->sampling)
    {
        EmitRealSample(emitter, pc, instr);
        ResetAliases(emitter);
        return;
    }

    if (emitter.options == nullptr || !emitter.options->fixedSamples)
    {
        Reject(emitter, pc, "texture instruction without sampling");
        return;
    }

    for (U32 component = 0; component < 4u; ++component)
    {
        if ((instr.wrmask & (1u << component)) == 0u) continue;

        const U32 dst = instr.dst.num + component;
        std::string value;

        if (half)
        {
            value = Uint(HALF_VALUES[component]);
            EmitLane(emitter, "dm2q_write_half(" + Uint(dst) + ", " + value + ");");
        }
        else
        {
            char bits[16];
            const float sampled = 0.25f * static_cast<float>(component + 1u);
            U32 asBits;
            std::memcpy(&asBits, &sampled, sizeof(asBits));
            std::snprintf(bits, sizeof(bits), "%uu", asBits);
            EmitLane(emitter, WriteRegister(emitter, dst, false, bits));
        }
    }
}

static void EmitQuad(Emitter& emitter, U32 pc, const Instr& instr)
{
    const Op op = instr.op;

    if (!Compute(emitter) && emitter.options != nullptr && emitter.options->vertex)
    {
        Reject(emitter, pc, "translator: quad instruction in a vertex stage");
        return;
    }

    const bool srcHalf = !instr.full;
    const bool dstHalf = Ir3Isa::TypeIsHalf(instr.type);
    const bool coarse = op == Op::Dsx || op == Op::Dsy;
    const bool derivative = coarse || op == Op::Dsxpp1 || op == Op::Dsypp1;

    if (!coarse) Line(emitter, "uint position = dm2q_quad_index();");
    if (op == Op::QuadShuffleBrcst) Line(emitter, ("uint selector = " + ReadRegister(emitter, instr.src[1].num, srcHalf) + ";").c_str());

    std::string from = "0u";
    std::string to = op == Op::Dsx ? "1u" : "2u";

    switch (op)
    {
        case Op::Dsxpp1:
            from = "position & 2u";
            to = "(position & 2u) + 1u";
            break;
        case Op::Dsypp1:
            from = "position & 1u";
            to = "(position & 1u) + 2u";
            break;
        case Op::QuadShuffleHoriz: from = "position ^ 1u"; break;
        case Op::QuadShuffleVert: from = "position ^ 2u"; break;
        case Op::QuadShuffleDiag: from = "position ^ 3u"; break;
        case Op::QuadShuffleBrcst: from = "selector"; break;
        default: break;
    }

    const std::string select = coarse ? "subgroupQuadBroadcast(" : "dm2q_quad_select(";

    for (U32 component = 0; component < 4u; ++component)
    {
        if ((instr.wrmask & (1u << component)) == 0u) continue;

        const std::string id = std::to_string(component);
        const std::string read = ReadRegister(emitter, instr.src[0].num + component, srcHalf);

        Line(emitter, ("uint raw" + id + " = " + read + ";").c_str());
        Line(emitter, ("uint from" + id + " = " + select + "raw" + id + ", " + from + ");").c_str());

        if (derivative) Line(emitter, ("uint to" + id + " = " + select + "raw" + id + ", " + to + ");").c_str());
    }

    for (U32 component = 0; component < 4u; ++component)
    {
        if ((instr.wrmask & (1u << component)) == 0u) continue;

        const std::string id = std::to_string(component);
        const std::string dst = Uint(instr.dst.num + component);

        if (!derivative)
        {
            EmitLane(emitter, WriteRegister(emitter, instr.dst.num + component, dstHalf, "from" + id));
            continue;
        }

        const std::string open = srcHalf ? "dm2q_h2f(dm2q_flush16(" : "uintBitsToFloat(dm2q_flush32(";

        Line(emitter, ("float diff" + id + " = " + open + "to" + id + ")) - " + open + "from" + id + "));").c_str());

        if (dstHalf) EmitLane(emitter, "dm2q_write_half(" + dst + ", dm2q_f2h_even(diff" + id + "));");
        else EmitLane(emitter, "dm2q_write_full(" + dst + ", dm2q_flush32(floatBitsToUint(diff" + id + ")));");
    }
}

static void EmitStc(Emitter& emitter, U32 pc, const Instr& instr)
{
    const U32 base = (instr.dst.kind == SrcKind::ConstA1) ? 0xffffffffu : 0u;

    Line(emitter, "if (exec && s.lane == s.firstLane) {");

    for (U32 component = 0; component < instr.size; ++component)
    {
        std::string dest;
        if (base == 0xffffffffu) dest = "uint(s.a1) + " + Uint(instr.dst.num + component);
        else dest = Uint(instr.dst.num + component);

        Line(emitter, ("    if (" + dest + " < DM2Q_PARAM(0)) DM2Q_CONST_STORE(" + dest + ", dm2q_read_full(" + Uint(instr.src[0].num + component) +
                       "));")
                          .c_str());
    }

    Line(emitter, "}");
}

static void EmitStsc(Emitter& emitter, const Instr& instr)
{
    // Every lane stores the same values, so that none reads a constant before another lane has written it.
    Line(emitter, "if (exec) {");

    for (U32 component = 0; component < instr.size; ++component)
    {
        const std::string dest = Uint(instr.dst.num + component);
        const std::string source = Uint(Ir3Msl::PARAM_SHARED_CONSTS + instr.src[0].imm + component);

        Line(emitter, ("    if (" + dest + " < DM2Q_PARAM(0)) DM2Q_CONST_STORE(" + dest + ", DM2Q_PARAM(" + source + "));").c_str());
    }

    Line(emitter, "}");
}

static std::string Cat6Value(const Emitter& emitter, const Src& src)
{
    if (src.kind == SrcKind::Immed) return Uint(src.imm);

    return ReadRegister(emitter, src.num, false);
}

static void EmitLdc(Emitter& emitter, U32 pc, const Instr& instr)
{
    U32 slot = 0u;

    if (emitter.options == nullptr || !emitter.options->sampling || !Ir3Msl::FindUbo(emitter.bindings, instr, slot))
    {
        Reject(emitter, pc, "translator: ldc without a bindable UBO");
        return;
    }

    if (instr.src[0].kind != SrcKind::Immed && instr.src[0].kind != SrcKind::Gpr)
    {
        Reject(emitter, pc, "translator: ldc offset not in a register or immediate");
        return;
    }

    const std::string byteOffset = "(" + Cat6Value(emitter, instr.src[0]) + ") * 16u + " + Uint(static_cast<U32>(instr.offset) * 4u);

    if (instr.op == Op::Ldc)
    {
        for (U32 component = 0; component < instr.typeSize; ++component)
        {
            EmitLane(emitter, "dm2q_write_full(" + Uint(instr.dst.num + component) + ", dm2q_ubo_read(" + Uint(slot) + ", " + byteOffset +
                                  " + " + Uint(component * 4u) + "));");
        }

        return;
    }

    const std::string vec4Offset = "(" + Cat6Value(emitter, instr.src[0]) + ") * 16u";

    Line(emitter, "if (exec && s.lane == s.firstLane) {");
    Line(emitter, ("    for (uint dword = 0u; dword < " + Uint(instr.size * 4u) + "; ++dword) {").c_str());
    Line(emitter, "        uint dest = uint(s.a1) + dword;");
    Line(emitter, ("        if (dest < DM2Q_PARAM(0)) DM2Q_CONST_STORE(dest, dm2q_ubo_read(" + Uint(slot) + ", " + vec4Offset + " + dword * 4u));").c_str());
    Line(emitter, "    }");
    Line(emitter, "}");
}

static bool EmitFlow(Emitter& emitter, U32 pc, const Inst& inst, const Instr& instr)
{
    const Op op = static_cast<Op>(inst.exec);
    const std::string fall = Uint(pc + 1u);
    const std::string target = Uint(inst.target);

    auto branchTaken = [&]() {
        const U32 comp1 = inst.cond & 3u;
        const U32 comp2 = (inst.cond >> 2) & 3u;
        const bool inv1 = (inst.flags & Ir3::INST_FLAG_INV1) != 0u;
        const bool inv2 = (inst.flags & Ir3::INST_FLAG_INV2) != 0u;
        const std::string first = "((s.p0[" + Uint(comp1) + "] != 0u) != " + (inv1 ? "true" : "false") + ")";
        const std::string second = "((s.p0[" + Uint(comp2) + "] != 0u) != " + (inv2 ? "true" : "false") + ")";

        if (op == Op::Brao) return "(" + first + " || " + second + ")";
        if (op == Op::Braa) return "(" + first + " && " + second + ")";
        return first;
    };

    emitter.branches = true;

    switch (op)
    {
        case Op::Jump:
            Line(emitter, ("if (act) tpc = " + target + "; else tpc = tpc;").c_str());
            return true;
        case Op::Br:
        case Op::Brao:
        case Op::Braa:
            Line(emitter, ("if (act) tpc = (" + branchTaken() + ") ? " + target + " : " + fall + ";").c_str());
            return true;
        case Op::Bany:
        case Op::Ball:
        {
            if (Compute(emitter))
            {
                Line(emitter, ("bool bit = act && " + branchTaken() + ";").c_str());
                Line(emitter, "uvec2 votes = dm2q_wave_ballot(bit);");

                if (op == Op::Bany) Line(emitter, "bool reduced = votes.x != 0u || votes.y != 0u;");
                else Line(emitter, "bool reduced = votes.x == s.activeLo && votes.y == s.activeHi;");

                Line(emitter, ("if (act) tpc = reduced ? " + target + " : " + fall + ";").c_str());
                return true;
            }

            const char* reduce = op == Op::Bany ? "dm2q_vote_any" : "dm2q_vote_all";
            Line(emitter, ("bool bit = act && " + branchTaken() + ";").c_str());
            Line(emitter, ("bool reduced = " + std::string(reduce) + "(act ? bit : " + (op == Op::Bany ? "false" : "true") + ");").c_str());
            Line(emitter, ("if (act) tpc = reduced ? " + target + " : " + fall + ";").c_str());
            return true;
        }
        case Op::Brac:
            Line(emitter, ("bool cf = ((DM2Q_PARAM(2) >> " + Uint(instr.index & 31u) + ") & 1u) != 0u;").c_str());
            Line(emitter, ("if (act) tpc = cf ? " + target + " : " + fall + ";").c_str());
            return true;
        case Op::Getone:
            if (Compute(emitter) && !emitter.simdWaves)
            {
                Line(emitter, "uint lowest = dm2q_first_bit(s.activeLo, s.activeHi);");
                Line(emitter, ("if (act) tpc = (s.lane != lowest) ? " + target + " : " + fall + ";").c_str());
                return true;
            }

            Line(emitter, ("if (act) tpc = (s.lane != s.firstLane) ? " + target + " : " + fall + ";").c_str());
            return true;
        case Op::Getlast:
        {
            if (!Compute(emitter))
            {
                OutsideCompute(emitter, pc, "translator: getlast outside compute");
                Line(emitter, "if (act) tstate = 1u;");
                return true;
            }

            const std::string cluster = Uint(GETLAST_CLUSTER);

            Line(emitter, ("uint group = dm2q_first_bit(s.activeLo, s.activeHi) / " + cluster + ";").c_str());
            Line(emitter, ("uint shift = group * " + cluster + ";").c_str());
            Line(emitter, "uint word = group < 4u ? s.activeLo : (group < 8u ? s.activeHi : 0u);");
            Line(emitter, "uint bits = (word >> ((group & 3u) * 8u)) & 0xffu;");
            Line(emitter, "uint last = bits != 0u ? shift + uint(findMSB(bits)) : 0xffffffffu;");
            Line(emitter, ("bool taken = act && s.lane / " + cluster + " == group && s.lane != last;").c_str());
            Line(emitter, ("if (act) tpc = taken ? " + target + " : " + fall + ";").c_str());
            return true;
        }
        case Op::Shps:
            Line(emitter, ("if (act) tpc = (DM2Q_PARAM(5) != 0u) ? " + target + " : " + fall + ";").c_str());
            return true;
        case Op::Kill:
            Line(emitter, ("if (act && " + branchTaken() + ") { tstate = 2u; } else if (act) { tpc = " + fall + "; }").c_str());
            return true;
        case Op::End:
            Line(emitter, "if (act) tstate = 1u;");
            return true;
        case Op::Predt:
        case Op::Predf:
            Line(emitter, "if (act) { s.predMask = s.p0[0]; }");
            Line(emitter, ("if (act) s.predMode = " + std::string(op == Op::Predt ? "1u" : "2u") + ";").c_str());
            Line(emitter, ("if (act) tpc = " + fall + ";").c_str());
            return true;
        case Op::Prede:
            Line(emitter, "if (act) s.predMode = 0u;");
            Line(emitter, ("if (act) tpc = " + fall + ";").c_str());
            return true;
        default:
            return false;
    }
}

static void EmitLocalMemory(Emitter& emitter, U32 pc, const Instr& instr)
{
    const bool privateMemory = instr.op == Op::Ldp || instr.op == Op::Stp;

    if (!Compute(emitter) && !privateMemory)
    {
        OutsideCompute(emitter, pc, "translator: memory access outside compute");
        return;
    }

    const bool load = instr.op == Op::Ldl || instr.op == Op::Ldlw || instr.op == Op::Ldp;
    const bool half = Ir3Isa::TypeIsHalf(instr.type);
    const U32 bytes = half ? 2u : 4u;
    const std::string space = privateMemory ? "dm2q_private_" : "dm2q_local_";
    const U32 address = load ? instr.src[0].num : instr.dst.num;

    Line(emitter, ("int dm2qAddress = int(dm2q_read_full(" + Uint(address) + ")) + " + std::to_string(instr.offset) + ";").c_str());

    for (U32 component = 0; component < instr.size; ++component)
    {
        const std::string at = "dm2qAddress + " + std::to_string(component * bytes);

        if (load)
        {
            EmitLane(emitter, WriteRegister(emitter, instr.dst.num + component, half, space + "load(" + at + ", " + Uint(bytes) + ")"));
        }
        else
        {
            EmitLane(emitter, space + "store(" + at + ", " + Uint(bytes) + ", " + ReadRegister(emitter, instr.src[0].num + component, half) + ");");
        }
    }
}

static void EmitGlobalMemory(Emitter& emitter, const Instr& instr)
{
    const bool load = instr.op == Op::Ldg;
    const bool half = Ir3Isa::TypeIsHalf(instr.type);
    const U32 bytes = half ? 2u : 4u;
    const U32 base = instr.src[0].num;

    if (load) Line(emitter, "uint dm2qLoaded = 0u;");

    Line(emitter, ("uvec2 dm2qBase = uvec2(" + ReadRegister(emitter, base, false) + ", " + ReadRegister(emitter, base + 1u, false) + ");").c_str());
    Line(emitter, "bool dm2qMapped = true;");

    for (U32 component = 0; component < instr.size; ++component)
    {
        const std::string address =
            "dm2q_global_address(dm2qBase.x, dm2qBase.y, " + std::to_string(instr.offset + static_cast<Types::I32>(component * bytes)) + ")";

        if (load)
        {
            EmitLane(emitter, "dm2qMapped = dm2qMapped && dm2q_global_load(" + address + ", " + Uint(bytes) + ", dm2qLoaded);");
            EmitLane(emitter, "if (dm2qMapped) " + WriteRegister(emitter, instr.dst.num + component, half, "dm2qLoaded"));
        }
        else
        {
            EmitLane(emitter, "dm2qMapped = dm2qMapped && dm2q_global_store(" + address + ", " + Uint(bytes) + ", " +
                                  ReadRegister(emitter, instr.src[2].num + component, half) + ");");
        }
    }

    EmitLane(emitter, "if (!dm2qMapped) s.status = 5u;");
}

static U32 LocalAtomicCode(Op op)
{
    switch (op)
    {
        case Op::AtomicAdd: return 0u;
        case Op::AtomicSub: return 1u;
        case Op::AtomicXchg: return 2u;
        case Op::AtomicInc: return 3u;
        case Op::AtomicDec: return 4u;
        case Op::AtomicCmpxchg: return 5u;
        case Op::AtomicMin: return 6u;
        case Op::AtomicMax: return 7u;
        case Op::AtomicAnd: return 8u;
        case Op::AtomicOr: return 9u;
        default: return 10u;
    }
}

static void EmitLocalAtomic(Emitter& emitter, U32 pc, const Instr& instr)
{
    if (!Compute(emitter))
    {
        OutsideCompute(emitter, pc, "translator: local atomic outside compute");
        return;
    }

    const bool pair = instr.op == Op::AtomicCmpxchg && instr.src[1].kind == SrcKind::Gpr;
    const bool signedType = instr.type == Ir3Isa::TYPE_S32 || instr.type == Ir3Isa::TYPE_S16;
    const std::string compare = pair ? ReadRegister(emitter, instr.src[1].num + 1u, false) : "0u";

    EmitLane(emitter, "dm2q_write_full(" + Uint(instr.dst.num) + ", dm2q_local_atomic(" + Uint(LocalAtomicCode(instr.op)) + ", " +
                          (signedType ? "true" : "false") + ", int(" + Cat6Value(emitter, instr.src[0]) + "), " + Cat6Value(emitter, instr.src[1]) + ", " + compare +
                          "));");
}

static void EmitShuffle(Emitter& emitter, U32 pc, const Instr& instr)
{
    if (!Compute(emitter))
    {
        OutsideCompute(emitter, pc, "translator: shuffle outside compute");
        return;
    }

    const bool half = Ir3Isa::TypeIsHalf(instr.type);
    std::string source;

    switch (instr.shflMode)
    {
        case 1u: source = "int(s.lane ^ dm2qDelta)"; break;
        case 2u: source = "int(s.lane) - int(dm2qDelta)"; break;
        case 3u: source = "int(s.lane) + int(dm2qDelta)"; break;
        case 6u: source = "int((s.lane + s.laneCount - (dm2qDelta % s.laneCount)) % s.laneCount)"; break;
        case 7u: source = "int((s.lane + dm2qDelta) % s.laneCount)"; break;
        default:
            Reject(emitter, pc, "translator: invalid shuffle mode");
            return;
    }

    Line(emitter, ("uint dm2qDelta = " + Cat6Value(emitter, instr.src[1]) + ";").c_str());
    Line(emitter, ("int dm2qSource = " + source + ";").c_str());
    Line(emitter, "uint dm2qFrom = (dm2qSource >= 0 && dm2qSource < int(s.laneCount)) ? uint(dm2qSource) : s.lane;");
    Line(emitter, ("uint dm2qShuffled = dm2q_wave_exchange(" + ReadRegister(emitter, instr.src[0].num, half) + ", dm2qFrom);").c_str());
    EmitLane(emitter, WriteRegister(emitter, instr.dst.num, half, "dm2qShuffled"));
}

static void EmitMoveMask(Emitter& emitter, U32 pc, const Instr& instr)
{
    if (!Compute(emitter))
    {
        OutsideCompute(emitter, pc, "translator: movmsk outside compute");
        return;
    }

    for (U32 index = 0; index <= instr.repeat; ++index)
    {
        const std::string word = index == 0u ? "s.activeLo" : (index == 1u ? "s.activeHi" : "0u");

        EmitLane(emitter, "dm2q_write_full(" + Uint(instr.dst.num + index) + ", " + word + ");");
    }
}

static void EmitBroadcast(Emitter& emitter, U32 pc, const Instr& instr)
{
    if (!Compute(emitter))
    {
        OutsideCompute(emitter, pc, "translator: broadcast outside compute");
        return;
    }

    const bool srcHalf = !instr.full;
    const bool dstHalf = Ir3Isa::TypeIsHalf(instr.type);
    const U32 cluster = std::max<U32>(instr.clusterSize, 2u);
    const U32 half = cluster / 2u;

    Line(emitter, ("uint dm2qFirstOfCluster = (s.lane / " + Uint(cluster) + ") * " + Uint(cluster) + ";").c_str());
    Line(emitter, "uint dm2qSourceLane = 0xffffffffu;");
    Line(emitter, ("for (uint dm2qOffset = " + Uint(half) + "; dm2qOffset > 0u; --dm2qOffset)").c_str());
    Line(emitter, "{");
    Line(emitter, "    uint dm2qCandidate = dm2qFirstOfCluster + dm2qOffset - 1u;");
    Line(emitter, "    if (dm2qCandidate < s.laneCount && dm2q_mask_bit(s.execLo, s.execHi, dm2qCandidate)) { dm2qSourceLane = dm2qCandidate; break; }");
    Line(emitter, "}");
    Line(emitter, ("bool dm2qReceiver = dm2qSourceLane != 0xffffffffu && s.lane >= dm2qFirstOfCluster + " + Uint(half) + ";").c_str());

    for (U32 component = 0; component < 4u; ++component)
    {
        if ((instr.wrmask & (1u << component)) == 0u) continue;

        const std::string value = "dm2qBroadcast" + Uint(component);

        Line(emitter, ("uint " + value + " = dm2q_wave_exchange(" + ReadRegister(emitter, instr.src[0].num + component, srcHalf) +
                       ", dm2qSourceLane != 0xffffffffu ? dm2qSourceLane : s.lane);")
                          .c_str());
        EmitLane(emitter, "if (dm2qReceiver) " + WriteRegister(emitter, instr.dst.num + component, dstHalf, value));
    }
}

static U32 ImageAtomicCode(Op op)
{
    switch (op)
    {
        case Op::AtomicBAdd: return 0u;
        case Op::AtomicBSub: return 1u;
        case Op::AtomicBXchg: return 2u;
        case Op::AtomicBCmpxchg: return 5u;
        case Op::AtomicBMin: return 6u;
        case Op::AtomicBMax: return 7u;
        case Op::AtomicBAnd: return 8u;
        case Op::AtomicBOr: return 9u;
        default: return 10u;
    }
}

static void EmitImage(Emitter& emitter, U32 pc, const Instr& instr)
{
    U32 slot = 0u;

    if (!Compute(emitter))
    {
        OutsideCompute(emitter, pc, "translator: image access outside compute");
        return;
    }

    if (!Ir3Msl::FindImage(emitter.bindings, *emitter.program, pc, slot))
    {
        Reject(emitter, pc, "translator: indirect or unbindable image instruction");
        return;
    }

    const Op op = instr.op;
    const bool half = Ir3Isa::TypeIsHalf(instr.type);
    const std::string image = Uint(slot);

    if (op == Op::ResinfoB)
    {
        Line(emitter, ("uvec3 dm2qInfo = dm2q_image_info(" + image + ");").c_str());

        for (U32 component = 0; component < 3u; ++component)
        {
            EmitLane(emitter, "dm2q_write_full(" + Uint(instr.dst.num + component) + ", dm2qInfo[" + Uint(component) + "]);");
        }

        return;
    }

    std::string coords = "uvec4(";

    for (U32 axis = 0; axis < 4u; ++axis)
    {
        std::string value = axis < instr.dim ? ReadRegister(emitter, instr.src[1].num + axis, false) : "0u";

        if (axis == 0u && instr.hasOffset) value += " + " + Uint(static_cast<U32>(instr.offset));

        coords += (axis == 0u ? "" : ", ") + value;
    }

    coords += ")";

    const std::string typed = instr.typed ? "true" : "false";
    const std::string common = image + ", " + typed + ", " + Uint(instr.type) + ", " + Uint(instr.dim) + ", " + coords;

    if (op == Op::LdibB)
    {
        Line(emitter, "uvec4 dm2qLoaded = uvec4(0u);");
        EmitLane(emitter, "dm2qLoaded = dm2q_image_load(" + common + ", " + Uint(instr.typeSize) + ");");

        for (U32 component = 0; component < instr.typeSize && component < 4u; ++component)
        {
            EmitLane(emitter, WriteRegister(emitter, instr.src[0].num + component, half, "dm2qLoaded[" + Uint(component) + "]"));
        }

        return;
    }

    if (op == Op::StibB)
    {
        std::string values = "uvec4(";

        for (U32 component = 0; component < 4u; ++component)
        {
            const std::string value = component < instr.typeSize ? ReadRegister(emitter, instr.src[0].num + component, half) : "0u";

            values += (component == 0u ? "" : ", ") + value;
        }

        values += ")";
        EmitLane(emitter, "dm2q_image_store(" + common + ", " + Uint(instr.typeSize) + ", " + values + ");");

        return;
    }

    if (instr.type == ATOMIC_TYPE_U64)
    {
        Reject(emitter, pc, "translator: 64-bit image atomic");
        return;
    }

    const std::string operands = ReadRegister(emitter, instr.src[0].num + 1u, false) + ", " + ReadRegister(emitter, instr.src[0].num + 2u, false);

    EmitLane(emitter, "dm2q_write_full(" + Uint(instr.src[0].num) + ", dm2q_image_atomic(" + common + ", " + Uint(ImageAtomicCode(op)) +
                          ", " + operands + "));");
}

static bool SharedRange(const Src& dst, U32 count)
{
    if (dst.kind == SrcKind::RelGpr) return true;
    if (dst.kind != SrcKind::Gpr) return false;

    const U32 gpr = dst.num >> 2;

    if (gpr == Ir3Isa::REG_P0 || gpr == Ir3Isa::REG_A0) return false;

    const U32 last = dst.half ? HALF_LIMIT : Ir3::SHARED_LAST_COMPONENT + 1u;

    return dst.num + count > SHARED_FIRST && dst.num < last;
}

static bool WritesShared(const Instr& instr)
{
    if (instr.cat == 0 || instr.cat == 7) return false;

    const U32 count = instr.cat == 5 ? 4u : (instr.cat == 6 ? std::max(instr.size, 4u) : static_cast<U32>(instr.repeat) + 1u);

    if (SharedRange(instr.dst, instr.form == Form::Cat1Gat ? 4u : count)) return true;

    for (const Src& dst : instr.dsts)
    {
        if (SharedRange(dst, instr.form == Form::Cat1Gat ? 4u : 1u)) return true;
    }

    return Ir3Msl::IsImageOp(instr.op) && SharedRange(instr.src[0], count);
}

static bool EmitInstruction(Emitter& emitter, U32 pc, const Inst& inst, const Instr& instr)
{
    const Op op = static_cast<Op>(inst.exec);

    switch (op)
    {
        case Op::Invalid:
            Reject(emitter, pc, inst.reason != nullptr ? inst.reason : "translator: invalid instruction");
            return false;
        case Op::Shpe:
            if (emitter.options == nullptr || !emitter.options->preambleOnly) return false;

            Line(emitter, "if (act) tstate = 1u;");
            return true;
        case Op::Bar:
        case Op::Fence:
            if (Compute(emitter)) Line(emitter, "memoryBarrierShared(); memoryBarrierBuffer(); memoryBarrierImage(); barrier();");
            return false;
        case Op::Nop:
        case Op::Tcinv:
        case Op::Sleep:
        case Op::Icinv:
        case Op::Dccln:
        case Op::Dcinv:
        case Op::Dcflu:
        case Op::Ccinv:
        case Op::Lock:
        case Op::Unlock:
            return false;
        case Op::Ldl:
        case Op::Stl:
        case Op::Ldlw:
        case Op::Stlw:
        case Op::Ldp:
        case Op::Stp:
            EmitLocalMemory(emitter, pc, instr);
            return false;
        case Op::Ldg:
        case Op::Stg:
            EmitGlobalMemory(emitter, instr);
            return false;
        case Op::AtomicAdd:
        case Op::AtomicSub:
        case Op::AtomicXchg:
        case Op::AtomicInc:
        case Op::AtomicDec:
        case Op::AtomicCmpxchg:
        case Op::AtomicMin:
        case Op::AtomicMax:
        case Op::AtomicAnd:
        case Op::AtomicOr:
        case Op::AtomicXor:
            EmitLocalAtomic(emitter, pc, instr);
            return false;
        case Op::LdibB:
        case Op::StibB:
        case Op::ResinfoB:
        case Op::AtomicBAdd:
        case Op::AtomicBSub:
        case Op::AtomicBXchg:
        case Op::AtomicBCmpxchg:
        case Op::AtomicBMin:
        case Op::AtomicBMax:
        case Op::AtomicBAnd:
        case Op::AtomicBOr:
        case Op::AtomicBXor:
            EmitImage(emitter, pc, instr);
            return false;
        case Op::Shfl:
            EmitShuffle(emitter, pc, instr);
            return false;
        case Op::Movmsk:
            EmitMoveMask(emitter, pc, instr);
            return false;
        case Op::BrcstActive:
            EmitBroadcast(emitter, pc, instr);
            return false;
        case Op::Getlast:
        case Op::Jump:
        case Op::Br:
        case Op::Brao:
        case Op::Braa:
        case Op::Bany:
        case Op::Ball:
        case Op::Brac:
        case Op::Getone:
        case Op::Shps:
        case Op::Kill:
        case Op::End:
        case Op::Predt:
        case Op::Predf:
        case Op::Prede:
            return EmitFlow(emitter, pc, inst, instr);
        case Op::MovImmed:
        case Op::MovConst:
        case Op::MovGpr:
        case Op::MovRelgpr:
        case Op::MovRelconst:
            EmitMov(emitter, pc, inst);
            return false;
        case Op::Swz:
        case Op::Gat:
        case Op::Sct:
            EmitParallelMov(emitter, pc, inst, instr);
            return false;
        case Op::Rcp:
        case Op::Rsq:
        case Op::Log2:
        case Op::Exp2:
        case Op::Sin:
        case Op::Cos:
        case Op::Sqrt:
        case Op::Hrsq:
        case Op::Hlog2:
        case Op::Hexp2:
            EmitCat4(emitter, pc, inst);
            return false;
        case Op::Stc:
            EmitStc(emitter, pc, instr);
            return false;
        case Op::Stsc:
            EmitStsc(emitter, instr);
            return false;
        case Op::Ldc:
        case Op::LdcK:
            EmitLdc(emitter, pc, instr);
            return false;
        case Op::Getfiberid:
            EmitLane(emitter, "dm2q_write_full(" + Uint(instr.dst.num) + ", s.lane);");
            return false;
        case Op::Alias:
            EmitAlias(emitter, pc, instr);
            return false;
        case Op::Dsx:
        case Op::Dsy:
        case Op::Dsxpp1:
        case Op::Dsypp1:
        case Op::QuadShuffleBrcst:
        case Op::QuadShuffleHoriz:
        case Op::QuadShuffleVert:
        case Op::QuadShuffleDiag:
            EmitQuad(emitter, pc, instr);
            ResetAliases(emitter);
            return false;
        default:
            if (instr.cat == 2)
            {
                EmitCat2(emitter, pc, inst);
                return false;
            }
            if (instr.cat == 3)
            {
                EmitCat3(emitter, pc, inst);
                return false;
            }
            if (instr.cat == 5)
            {
                EmitSample(emitter, pc, instr);
                return false;
            }
            Reject(emitter, pc, inst.reason != nullptr ? inst.reason : "translator: unsupported instruction");
            return false;
    }
}

static bool EmitSynchronised(Emitter& emitter, const Program& program, U32 pc)
{
    const Instr& instr = program.decoded[pc];
    const bool shared = emitter.sharedStorage && WritesShared(instr);
    const bool consts = emitter.sharedStorage && (instr.op == Op::Stc || instr.op == Op::Stsc || instr.op == Op::LdcK);

    if (shared) Line(emitter, "dm2q_shared_sync();");
    if (consts) Line(emitter, "dm2q_const_sync();");

    Line(emitter, "{");
    const bool flow = EmitInstruction(emitter, pc, program.code[pc], instr);
    Line(emitter, "}");

    if (shared) Line(emitter, "dm2q_shared_sync();");
    if (consts) Line(emitter, "dm2q_const_sync();");

    return flow;
}

static bool IsFlow(const Inst& inst)
{
    switch (static_cast<Op>(inst.exec))
    {
        case Op::Jump:
        case Op::Br:
        case Op::Brao:
        case Op::Braa:
        case Op::Bany:
        case Op::Ball:
        case Op::Brac:
        case Op::Getone:
        case Op::Getlast:
        case Op::Shps:
        case Op::Kill:
        case Op::End:
        case Op::Predt:
        case Op::Predf:
        case Op::Prede:
            return true;
        default:
            return false;
    }
}

static std::vector<bool> BlockLeaders(const Program& program, U32 count)
{
    std::vector<bool> leaders(count + 1u, false);

    leaders[0] = true;
    leaders[count] = true;

    for (U32 pc = 0; pc < count; ++pc)
    {
        const Inst& inst = program.code[pc];

        if (!IsFlow(inst)) continue;

        leaders[pc + 1u] = true;

        if (inst.target < count) leaders[inst.target] = true;
    }

    return leaders;
}

static void EmitCases(Emitter& emitter, const Program& program, U32 count)
{
    const std::vector<bool> leaders = BlockLeaders(program, count);
    U32 pc = 0;

    while (pc < count)
    {
        Line(emitter, ("    case " + Uint(pc) + ":").c_str());
        Line(emitter, "    {");

        bool flow = false;

        do
        {
            flow = EmitSynchronised(emitter, program, pc);
            ++pc;
        } while (!flow && !leaders[pc]);

        if (!flow) Line(emitter, ("if (act) tpc = " + Uint(pc) + ";").c_str());

        Line(emitter, "    }");
        Line(emitter, "    break;");
    }
}

static U32 PrivateOperand(const Src& operand, bool mergedRegs)
{
    if (operand.kind == SrcKind::RelGpr) return SHARED_FIRST;
    if (operand.kind != SrcKind::Gpr) return 0u;

    const U32 gpr = operand.num >> 2;

    if (gpr == Ir3Isa::REG_P0 || gpr == Ir3Isa::REG_A0) return 0u;

    const U32 component = operand.half ? (mergedRegs ? operand.num / 2u : 0u) : operand.num;

    return component < SHARED_FIRST ? component + 1u : 0u;
}

static U32 PrivateComponents(const Program& program)
{
    U32 used = 0u;

    for (const Instr& instr : program.decoded)
    {
        U32 instrUsed = PrivateOperand(instr.dst, program.mergedRegs);

        for (const Src& destination : instr.dsts) instrUsed = std::max(instrUsed, PrivateOperand(destination, program.mergedRegs));
        for (const Src& source : instr.src) instrUsed = std::max(instrUsed, PrivateOperand(source, program.mergedRegs));

        if (instrUsed != 0u) used = std::max(used, instrUsed + instr.repeat);
    }

    return std::max(std::min(used + PRIVATE_SLACK, SHARED_FIRST), 1u);
}

static bool FinishTranslation(Emitter& emitter, const Program& program, const Ir3Msl::Options& options, Ir3Msl::Output& output)
{
    output.source = emitter.body;
    output.name = options.name != nullptr ? options.name : "shader";
    output.fullComponents = program.fullComponents;
    output.privateComponents = PrivateComponents(program);
    output.halfComponents = program.mergedRegs ? 0u : HALF_LIMIT;
    output.mergedRegs = program.mergedRegs;
    output.branches = emitter.branches;
    output.predication = emitter.predication;
    output.aliases = emitter.aliases;
    output.simdWaves = emitter.simdWaves;
    output.firstUnsupported = emitter.firstUnsupported;
    output.unsupportedReason = emitter.unsupportedReason;

    return emitter.firstUnsupported == 0xffffffffu;
}

struct LoopRegion
{
    U32 header;
    U32 latch;
};

static bool BranchTarget(const Inst& inst, U32 count, U32& target)
{
    if (!IsFlow(inst) || inst.target >= count) return false;

    target = inst.target;

    return true;
}

static bool StructuredLoops(const Program& program, U32 count, std::vector<LoopRegion>& loops)
{
    loops.clear();

    for (U32 pc = 0; pc < count; ++pc)
    {
        U32 target = 0u;

        if (!BranchTarget(program.code[pc], count, target) || target > pc) continue;

        bool merged = false;

        for (LoopRegion& loop : loops)
        {
            if (loop.header != target) continue;

            loop.latch = std::max(loop.latch, pc);
            merged = true;
        }

        if (!merged) loops.push_back(LoopRegion{ target, pc });
    }

    for (const LoopRegion& first : loops)
    {
        for (const LoopRegion& second : loops)
        {
            const bool disjoint = first.latch < second.header || second.latch < first.header;
            const bool nested = (first.header <= second.header && second.latch <= first.latch) ||
                                (second.header <= first.header && first.latch <= second.latch);

            if (!disjoint && !nested) return false;
        }
    }

    for (U32 pc = 0; pc < count; ++pc)
    {
        U32 target = 0u;

        if (!BranchTarget(program.code[pc], count, target)) continue;

        for (const LoopRegion& loop : loops)
        {
            const bool sourceInside = pc >= loop.header && pc <= loop.latch;
            const bool targetInside = target >= loop.header && target <= loop.latch;

            if (!sourceInside && targetInside && target != loop.header) return false;
            if (target < pc && !(target == loop.header && sourceInside) && targetInside) return false;
        }

        if (target <= pc)
        {
            bool closes = false;

            for (const LoopRegion& loop : loops) closes = closes || (loop.header == target && pc <= loop.latch);

            if (!closes) return false;
        }
    }

    return true;
}

static void EmitStructuredRange(Emitter& emitter, const Program& program, const std::vector<bool>& leaders, const std::vector<LoopRegion>& loops,
                                U32 begin, U32 end, U32 skipHeader, U32& loopId)
{
    U32 pc = begin;

    while (pc < end)
    {
        const LoopRegion* outer = nullptr;

        for (const LoopRegion& loop : loops)
        {
            if (loop.header != pc || pc == skipHeader || loop.latch >= end) continue;
            if (outer == nullptr || loop.latch > outer->latch) outer = &loop;
        }

        if (outer != nullptr)
        {
            const std::string guard = "dm2qLoop" + std::to_string(loopId++);

            Line(emitter, ("for (uint " + guard + " = 0u; " + guard + " < DM2Q_BLOCK_LIMIT; ++" + guard + ")").c_str());
            Line(emitter, "{");
            Line(emitter, ("if (!dm2q_vote_any(tstate == 0u && tpc >= " + Uint(outer->header) + " && tpc <= " + Uint(outer->latch) + ")) break;").c_str());
            EmitStructuredRange(emitter, program, leaders, loops, outer->header, outer->latch + 1u, outer->header, loopId);
            Line(emitter, "}");

            pc = outer->latch + 1u;

            continue;
        }

        const std::string start = Uint(pc);

        Line(emitter, ("if (dm2q_vote_any(tstate == 0u && tpc == " + start + "))").c_str());
        Line(emitter, "{");
        Line(emitter, ("bool act = tstate == 0u && tpc == " + start + ";").c_str());
        Line(emitter, "bool exec = act;");
        Line(emitter, "if (s.predMode == 1u) exec = act && (s.predMask != 0u);");
        Line(emitter, "if (s.predMode == 2u) exec = act && (s.predMask == 0u);");
        Line(emitter, "uint dm2qFirst = subgroupMin(exec ? s.lane : 0xffffffffu);");
        Line(emitter, "if (dm2qFirst == 0xffffffffu) dm2qFirst = subgroupMin(act ? s.lane : 0xffffffffu);");
        Line(emitter, "s.firstLane = dm2qFirst;");

        bool flow = false;

        do
        {
            flow = EmitSynchronised(emitter, program, pc);
            ++pc;
        } while (!flow && pc < end && !leaders[pc]);

        if (!flow) Line(emitter, ("if (act) tpc = " + Uint(pc) + ";").c_str());

        Line(emitter, "}");
    }
}

static bool WaveScoped(const Program& program)
{
    bool preamble = false;

    for (const Instr& instr : program.decoded) preamble = preamble || instr.op == Op::Shps;

    for (const Instr& instr : program.decoded)
    {
        switch (instr.op)
        {
            case Op::Shpe:
                preamble = false;
                break;
            case Op::Getone:
                if (!preamble) return true;
                break;
            case Op::Bar:
            case Op::Fence:
            case Op::Bany:
            case Op::Ball:
            case Op::Getlast:
            case Op::Shfl:
            case Op::Movmsk:
            case Op::BrcstActive:
                return true;
            default:
                break;
        }
    }

    return false;
}

static bool UsesQuads(const Program& program, const Ir3Msl::Options& options)
{
    for (const Instr& instr : program.decoded)
    {
        switch (instr.op)
        {
            case Op::Dsx:
            case Op::Dsy:
            case Op::Dsxpp1:
            case Op::Dsypp1:
            case Op::QuadShuffleBrcst:
            case Op::QuadShuffleHoriz:
            case Op::QuadShuffleVert:
            case Op::QuadShuffleDiag:
            case Op::Getlod:
                return true;
            case Op::Sam:
            case Op::Samb:
                if (!options.vertex) return true;
                break;
            default:
                break;
        }
    }

    return false;
}

bool Ir3Glsl::Translate(const Program& program, const Ir3Msl::Options& options, Ir3Msl::Output& output)
{
    Emitter emitter;
    emitter.program = &program;
    emitter.options = &options;
    emitter.branches = false;
    emitter.predication = false;
    emitter.aliases = false;
    emitter.simdWaves = false;
    emitter.repeatStart = 0u;
    emitter.repeatCount = 0u;
    emitter.privateComponents = std::min(PrivateComponents(program), SHARED_FIRST);
    emitter.latched = nullptr;
    emitter.firstUnsupported = 0xffffffffu;
    emitter.unsupportedReason = nullptr;
    emitter.sharedStorage = false;

    if (!Ir3Msl::AssignBindings(program, emitter.bindings)) emitter.bindings.count = 0u;

    const U32 count = static_cast<U32>(program.code.size());
    std::vector<LoopRegion> loops;

    const bool graphics = options.fragment || (options.vertex && !options.compute);
    const bool structured = StructuredLoops(program, count, loops);
    const bool simdCompute = options.compute && !WaveScoped(program) && (structured || !UsesQuads(program, options));

    if ((graphics || simdCompute) && structured)
    {
        const std::vector<bool> leaders = BlockLeaders(program, count);
        U32 loopId = 0u;

        emitter.simdWaves = simdCompute;
        EmitStructuredRange(emitter, program, leaders, loops, 0u, count, count, loopId);
        Line(emitter, "if (tstate == 0u) tstate = 1u;");
        Line(emitter, "if (dm2q_vote_any(s.status != 0u)) dm2q_report(tpc);");

        return FinishTranslation(emitter, program, options, output);
    }

    if (simdCompute)
    {
        emitter.simdWaves = true;
        Line(emitter, "s.firstLane = s.lane;");
        Line(emitter, "for (uint guard = 0u; guard < DM2Q_BLOCK_LIMIT; ++guard)");
        Line(emitter, "{");
        Line(emitter, "    if (tstate != 0u) break;");
        Line(emitter, "    uint execpc = tpc;");
        Line(emitter, "    bool act = true;");
        Line(emitter, "    bool exec = act;");
        Line(emitter, "    if (s.predMode == 1u) exec = s.predMask != 0u;");
        Line(emitter, "    if (s.predMode == 2u) exec = s.predMask == 0u;");
        Line(emitter, "    switch (execpc)");
        Line(emitter, "    {");
        EmitCases(emitter, program, count);
        Line(emitter, "    default: tstate = 1u; break;");
        Line(emitter, "    }");
        Line(emitter, "    if (s.status != 0u) { dm2q_report(execpc); break; }");
        Line(emitter, "}");

        return FinishTranslation(emitter, program, options, output);
    }

    if (graphics)
    {
        Line(emitter, "for (uint guard = 0u; guard < DM2Q_BLOCK_LIMIT; ++guard)");
        Line(emitter, "{");
        Line(emitter, "    bool running = tstate == 0u;");
        Line(emitter, "    uint execpc = subgroupMin(running ? tpc : 0xffffffffu);");
        Line(emitter, "    if (execpc == 0xffffffffu) break;");
        Line(emitter, "    bool act = running && (tpc == execpc);");
        Line(emitter, "    bool exec = act;");
        Line(emitter, "    if (s.predMode == 1u) exec = act && (s.predMask != 0u);");
        Line(emitter, "    if (s.predMode == 2u) exec = act && (s.predMask == 0u);");
        Line(emitter, "    uint dm2qFirst = subgroupMin(exec ? s.lane : 0xffffffffu);");
        Line(emitter, "    if (dm2qFirst == 0xffffffffu) dm2qFirst = subgroupMin(act ? s.lane : 0xffffffffu);");
        Line(emitter, "    s.firstLane = dm2qFirst;");
        Line(emitter, "    switch (execpc)");
        Line(emitter, "    {");
        EmitCases(emitter, program, count);
        Line(emitter, "    default: if (act) tstate = 1u; break;");
        Line(emitter, "    }");
        Line(emitter, "    if (dm2q_vote_any(s.status != 0u)) { dm2q_report(execpc); break; }");
        Line(emitter, "}");

        return FinishTranslation(emitter, program, options, output);
    }

    if (options.compute)
    {
        emitter.sharedStorage = true;
        Line(emitter, "for (uint guard = 0u; guard < DM2Q_BLOCK_LIMIT; ++guard)");
        Line(emitter, "{");
        Line(emitter, "    bool running = tstate == 0u;");
        Line(emitter, "    bool failed = false;");
        Line(emitter, "    uint execpc = dm2q_group_schedule(running ? tpc : 0xffffffffu, s.status != 0u, failed);");
        Line(emitter, "    if (failed) { dm2q_report(tpc); break; }");
        Line(emitter, "    if (execpc == 0xffffffffu) break;");
        Line(emitter, "    bool act = running && (tpc == execpc);");
        Line(emitter, "    bool exec = act;");
        Line(emitter, "    if (s.predMode == 1u) exec = act && (s.predMask != 0u);");
        Line(emitter, "    if (s.predMode == 2u) exec = act && (s.predMask == 0u);");
        Line(emitter, "    dm2q_wave_masks(act, exec);");
        Line(emitter, "    uint dm2qFirst = dm2q_first_bit(s.execLo, s.execHi);");
        Line(emitter, "    s.firstLane = dm2qFirst != 0xffffffffu ? dm2qFirst : dm2q_first_bit(s.activeLo, s.activeHi);");
        Line(emitter, "    switch (execpc)");
        Line(emitter, "    {");
        EmitCases(emitter, program, count);
        Line(emitter, "    default: if (act) tstate = 1u; break;");
        Line(emitter, "    }");
        Line(emitter, "}");

        return FinishTranslation(emitter, program, options, output);
    }

    emitter.sharedStorage = true;
    Line(emitter, "for (uint guard = 0u; guard < DM2Q_BLOCK_LIMIT; ++guard)");
    Line(emitter, "{");
    Line(emitter, "    bool running = tstate == 0u;");
    Line(emitter, "    uint execpc = dm2q_lane_min(running ? tpc : 0xffffffffu);");
    Line(emitter, "    if (execpc == 0xffffffffu) break;");
    Line(emitter, "    bool act = running && (tpc == execpc);");
    Line(emitter, "    bool exec = act;");
    Line(emitter, "    if (s.predMode == 1u) exec = act && (s.predMask != 0u);");
    Line(emitter, "    if (s.predMode == 2u) exec = act && (s.predMask == 0u);");
    Line(emitter, "    uint dm2qFirst = dm2q_lane_min(exec ? s.lane : 0xffffffffu);");
    Line(emitter, "    if (dm2qFirst == 0xffffffffu) dm2qFirst = dm2q_lane_min(act ? s.lane : 0xffffffffu);");
    Line(emitter, "    s.firstLane = dm2qFirst;");
    Line(emitter, "    switch (execpc)");
    Line(emitter, "    {");

    EmitCases(emitter, program, count);

    Line(emitter, "    default: if (act) tstate = 1u; break;");
    Line(emitter, "    }");
    Line(emitter, "    if (dm2q_vote_any(s.status != 0u)) { dm2q_report(execpc); break; }");
    Line(emitter, "}");

    return FinishTranslation(emitter, program, options, output);
}

const char* Ir3Glsl::Extensions()
{
    return EXTENSIONS;
}

const char* Ir3Glsl::Runtime()
{
    return RUNTIME;
}

const char* Ir3Glsl::TestEnvironment()
{
    return TEST_ENVIRONMENT;
}

static std::string Define(const char* name, const std::string& value)
{
    return std::string("#define ") + name + " " + value + "\n";
}

std::string Ir3Glsl::Defines(const Ir3Msl::Output& output, const Shell& shell)
{
    const U32 full = std::min(std::max(output.privateComponents, 1u), SHARED_FIRST);
    std::string source;

    if (shell.stage == Stage::Fragment) source += Define("DM2Q_FRAGMENT", "1");
    if (shell.stage == Stage::Vertex) source += Define("DM2Q_VERTEX", "1");

    if (shell.stage == Stage::Compute)
    {
        source += Define("DM2Q_COMPUTE", "1");
        source += Define("DM2Q_THREADS", Uint(std::max(shell.threads, 1u)));
        source += Define("DM2Q_LOCAL_BYTES", Uint(shell.localBytes));
    }

    if (shell.stage == Stage::Compute && output.simdWaves) source += Define("DM2Q_PRIVATE_SHARED", "1");
    if (shell.sampling) source += Define("DM2Q_SAMPLING", "1");
    if (shell.textureQueries) source += Define("DM2Q_TEXTURE_QUERIES", "1");
    if (shell.globalMemory) source += Define("DM2Q_GLOBAL_MEMORY", "1");
    if (shell.privateBytes != 0u) source += Define("DM2Q_PRIVATE_BYTES", Uint(shell.privateBytes));
    if (shell.constsReadOnly) source += Define("DM2Q_CONSTS_READONLY", "1");
    if (shell.nativeHalf) source += Define("DM2Q_NATIVE_HALF", "1");

    source += Define("DM2Q_FULL_COUNT", Uint(full));
    source += Define("DM2Q_MERGED_REGS", output.mergedRegs ? "1" : "0");
    source += Define("DM2Q_BLOCK_LIMIT", Uint(Ir3Msl::DEFAULT_BLOCK_LIMIT));

    return source;
}

std::string Ir3Glsl::TestShader(const Ir3Msl::Output& output, const Shell& shell)
{
    const U32 threads = std::max(shell.threads, 1u);
    std::string source = Extensions();

    source += Define("DM2Q_DEFAULT_STORAGE", "1");
    source += Defines(output, shell);
    source += RUNTIME;
    source += TEST_ENVIRONMENT;

    switch (shell.stage)
    {
        case Stage::Fragment:
            source += "layout(location = 0) out vec4 dm2qColor;\n";
            break;
        case Stage::Vertex:
            break;
        default:
            source += "layout(local_size_x = " + std::to_string(threads) + ") in;\n";
            source += "layout(set = 0, binding = 14, std430) readonly buffer Dm2qFullIn { uint fullIn[]; };\n";
            source += "layout(set = 0, binding = 15, std430) buffer Dm2qFullOut { uint fullOut[]; };\n";
            break;
    }

    source += "void main()\n{\n";

    switch (shell.stage)
    {
        case Stage::Fragment: source += "    dm2q_reset(gl_SubgroupInvocationID, gl_SubgroupSize);\n"; break;
        case Stage::Vertex: source += "    dm2q_reset(gl_SubgroupInvocationID, gl_SubgroupSize);\n"; break;
        case Stage::Compute:
            source += "    uint waveBase = gl_LocalInvocationIndex & ~63u;\n";
            source += "    dm2q_reset(gl_LocalInvocationIndex - waveBase, min(64u, " + Uint(threads) + " - waveBase));\n";
            source += "    s.localSize = DM2Q_LOCAL_BYTES; s.localIndex = gl_LocalInvocationIndex; s.waveBase = waveBase;\n";
            break;
        default: source += "    dm2q_reset(gl_LocalInvocationIndex, " + Uint(threads) + ");\n"; break;
    }

    const bool compute = shell.stage == Stage::Compute || shell.stage == Stage::Kernel;

    source += "    dm2qVaryingBase = 0u;\n";
    source += "    for (uint i = 0u; i < DM2Q_FULL_COUNT; ++i) DM2Q_FULL(i) = 0u;\n";
    source += "    for (uint i = 0u; i < 32u; ++i) DM2Q_HIGH(i) = 0u;\n";
    source += "    if (!DM2Q_MERGED_FLAG) { for (uint i = 0u; i < dm2qHreg.length(); ++i) dm2qHreg[i] = 0u; }\n";
    source += "#ifndef DM2Q_PRIVATE_SHARED\n    if (s.lane == 0u)\n#endif\n";
    source += "    {\n        for (uint i = 0u; i < 32u; ++i) DM2Q_SHARED_FULL(i) = 0u;\n";
    source += "        for (uint i = 0u; i < 64u; ++i) DM2Q_SHARED_HALF(i) = 0u;\n    }\n";

    if (shell.stage == Stage::Compute)
    {
        source += "    for (uint i = gl_LocalInvocationIndex; i < (DM2Q_LOCAL_BYTES + 7u) / 4u; i += DM2Q_THREADS) DM2Q_LOCAL(i) = 0u;\n";
    }

    if (compute)
    {
        source += "    barrier();\n";
        source += "    uint invocation = gl_WorkGroupID.x * " + Uint(threads) + " + gl_LocalInvocationIndex;\n";
        source += "    for (uint i = 0u; i < DM2Q_FULL_COUNT; ++i) DM2Q_FULL(i) = fullIn[invocation * DM2Q_FULL_COUNT + i];\n";
    }

    source += "    uint tpc = 0u;\n    uint tstate = 0u;\n";
    source += output.source;

    if (compute)
    {
        source += "    barrier();\n";
        source += "    for (uint i = 0u; i < DM2Q_FULL_COUNT; ++i) fullOut[invocation * DM2Q_FULL_COUNT + i] = DM2Q_FULL(i);\n";
    }
    else if (shell.stage == Stage::Fragment)
    {
        source += "    if (tstate == 2u || s.status != 0u) discard;\n";
        source += "    dm2qColor = vec4(uintBitsToFloat(dm2q_read_full(0u)), uintBitsToFloat(dm2q_read_full(1u)), "
                  "uintBitsToFloat(dm2q_read_full(2u)), uintBitsToFloat(dm2q_read_full(3u)));\n";
    }
    else
    {
        source += "    gl_Position = vec4(uintBitsToFloat(dm2q_read_full(0u)), uintBitsToFloat(dm2q_read_full(1u)), "
                  "uintBitsToFloat(dm2q_read_full(2u)), uintBitsToFloat(dm2q_read_full(3u)));\n";
    }

    source += "}\n";

    return source;
}

std::string Ir3Glsl::TestKernel(const Ir3Msl::Output& output, const char* kernelName)
{
    Shell shell = {};

    shell.stage = Stage::Kernel;
    shell.threads = 4u;

    std::string source = TestShader(output, shell);

    source += std::string("// ") + (kernelName != nullptr ? kernelName : "kernel") + "\n";

    return source;
}
