#include "GpuVulkanGlsl.hpp"

#include "Crypto.hpp"
#include "GpuDraw.hpp"
#include "Ir3.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string_view>
#include <unordered_map>
#include <utility>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef DM2Q_HAS_SHADERC
#include <shaderc/shaderc.hpp>
#endif

using Types::U32;
using Types::U64;
using Types::U8;

// std430 mirrors: the GLSL structs below must match these offsets. tests/dm2q/test_vulkan_surface_glsl.py re-checks every member
// against the OpMemberDecorate offsets in the generated SPIR-V.
static_assert(sizeof(GpuMetalMsl::SurfaceLayout) == 64u && offsetof(GpuMetalMsl::SurfaceLayout, pageCount) == 16u);
static_assert(sizeof(GpuMetalMsl::CopyParams) == 168u && offsetof(GpuMetalMsl::CopyParams, sourceX) == 128u);
static_assert(sizeof(GpuMetalMsl::FillParams) == 104u && offsetof(GpuMetalMsl::FillParams, packed) == 88u);
static_assert(sizeof(GpuMetalMsl::TextureEntry) == 160u && offsetof(GpuMetalMsl::TextureEntry, reservedNative) == 152u);
static_assert(sizeof(GpuMetalMsl::LevelEntry) == 80u);
static_assert(sizeof(GpuMetalMsl::SamplerEntry) == 48u);
static_assert(sizeof(GpuMetalMsl::ImageEntry) == 128u);
static_assert(sizeof(GpuMetalMsl::UboEntry) == 32u);
static_assert(offsetof(GpuMetalMsl::FragmentInterface, samplers) ==
              offsetof(GpuMetalMsl::FragmentInterface, textures) + GpuMetalMsl::TEXTURE_SLOTS * sizeof(GpuMetalMsl::TextureEntry));
static_assert(offsetof(GpuMetalMsl::FragmentInterface, textures) % 8u == 0u && offsetof(GpuMetalMsl::FragmentInterface, levels) % 8u == 0u);
static_assert(sizeof(GpuMetalMsl::TriangleEntry) == GpuMetalMsl::TRIANGLE_ENTRY_WORDS * 4u);
static_assert(sizeof(GpuMetalMsl::VertexParams) == 32u);
static_assert(sizeof(GpuMetalMsl::SetupParams) == 116u && offsetof(GpuMetalMsl::SetupParams, nearClip) == 112u);
static_assert(sizeof(GpuMetalMsl::SetupTable) == 1024u);
static_assert(sizeof(GpuMetalMsl::VertexAttribute) == 80u);
static_assert(sizeof(GpuMetalMsl::VertexFetch) == 64u + GpuMetalMsl::FETCH_ATTRIBUTES * 80u);
static_assert(GpuMetalMsl::TEXTURE_SLOTS == 32u && GpuMetalMsl::SAMPLER_SLOTS == 32u && GpuMetalMsl::LEVEL_SLOTS == 256u &&
              GpuMetalMsl::UBO_SLOTS == 16u && GpuMetalMsl::NATIVE_SAMPLER_SLOTS == 16u && GpuMetalMsl::SETUP_LOCATIONS == 128u);

static const char* const VERSION = "#version 460\n"
                                   "#extension GL_EXT_buffer_reference : require\n"
                                   "#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require\n";

static const char* const SUBGROUP_EXTENSIONS = "#extension GL_KHR_shader_subgroup_basic : require\n"
                                               "#extension GL_KHR_shader_subgroup_vote : require\n"
                                               "#extension GL_KHR_shader_subgroup_arithmetic : require\n"
                                               "#extension GL_KHR_shader_subgroup_ballot : require\n"
                                               "#extension GL_KHR_shader_subgroup_quad : require\n"
                                               "#extension GL_EXT_subgroup_uniform_control_flow : require\n"
                                               "#extension GL_EXT_samplerless_texture_functions : require\n";

static const char* const COMMON_RUNTIME = R"GLSL(
#ifndef DM2Q_WORD_ACCESS
#define DM2Q_WORD_ACCESS
#endif

struct Dm2qSurfaceLayout
{
    uint64_t address;
    uint64_t pageBase;
    uint pageCount;
    uint pageIndex;
    uint pitch;
    uint bytesPerPixel;
    uint tiled;
    uint blockWidth;
    uint blockHeight;
    uint macrotileStride;
    uint bankMask;
    uint bankShift;
    uint eightChannel;
    uint reserved;
};

layout(std430, set = 0, binding = 1) readonly buffer Dm2qPages { uint64_t entries[]; } dm2qPages;

layout(buffer_reference, std430, buffer_reference_align = 4) DM2Q_WORD_ACCESS buffer Dm2qWord { uint value; };
layout(buffer_reference, std430, buffer_reference_align = 4) DM2Q_WORD_ACCESS buffer Dm2qSignedWord { int value; };

#define DM2Q_INFINITY uintBitsToFloat(0x7f800000u)
#define DM2Q_NAN uintBitsToFloat(0x7fc00000u)

// Bit tests: isnan()/isinf() may be folded away by drivers that do not preserve NaN.
bool dm2q_is_nan(float value) { return (floatBitsToUint(value) & 0x7fffffffu) > 0x7f800000u; }
bool dm2q_finite(float value) { return (floatBitsToUint(value) & 0x7f800000u) != 0x7f800000u; }

// MSL clamp() sends NaN to the lower bound; GLSL leaves it undefined.
float dm2q_nclamp(float value, float low, float high) { return dm2q_is_nan(value) ? low : clamp(value, low, high); }

uint dm2q_byte_mask(uint bytes)
{
    return ((bytes & 1u) != 0u ? 0x000000ffu : 0u) | ((bytes & 2u) != 0u ? 0x0000ff00u : 0u) | ((bytes & 4u) != 0u ? 0x00ff0000u : 0u) |
           ((bytes & 8u) != 0u ? 0xff000000u : 0u);
}

uint dm2q_get_byte(uvec4 data, uint index) { return (data[index >> 2] >> ((index & 3u) * 8u)) & 0xffu; }

// Little-endian load of up to 16 bytes through aligned words. Only words that hold requested bytes are touched.
uvec4 dm2q_load_bytes(uint64_t address, uint bytes)
{
    uvec4 data = uvec4(0u);
    uint lead = uint(address) & 3u;
    uint64_t base = address - uint64_t(lead);
    uint count = min(bytes, 16u);

    if (count == 0u) return data;

    if (lead == 0u)
    {
        for (uint word = 0u; word * 4u < count; ++word) data[word] = Dm2qWord(base + uint64_t(word * 4u)).value;
    }
    else
    {
        uint shift = lead * 8u;
        uint words = (lead + count + 3u) >> 2;
        uint previous = Dm2qWord(base).value;

        for (uint word = 0u; word * 4u < count; ++word)
        {
            uint next = word + 1u < words ? Dm2qWord(base + uint64_t((word + 1u) * 4u)).value : 0u;

            data[word] = (previous >> shift) | (next << (32u - shift));
            previous = next;
        }
    }

    if ((count & 3u) != 0u) data[count >> 2] &= (1u << ((count & 3u) * 8u)) - 1u;

    return data;
}

// Partial words go through atomics: neighbouring invocations may own the other bytes of the same word.
void dm2q_store_masked(uint64_t address, uint value, uint mask)
{
    if (mask == 0u) return;

    if (mask == 0xffffffffu)
    {
        Dm2qWord(address).value = value;
        return;
    }

    atomicAnd(Dm2qWord(address).value, ~mask);
    atomicOr(Dm2qWord(address).value, value & mask);
}

void dm2q_store_bytes(uint64_t address, uvec4 data, uint bytes, uint byteMask)
{
    uint lead = uint(address) & 3u;

    if (bytes < 16u) byteMask &= (1u << bytes) - 1u;

    if (lead == 0u)
    {
        for (uint word = 0u; word < 4u && word * 4u < bytes; ++word)
        {
            dm2q_store_masked(address + uint64_t(word * 4u), data[word], dm2q_byte_mask((byteMask >> (word * 4u)) & 15u));
        }

        return;
    }

    for (uint byte = 0u; byte < bytes && byte < 16u; ++byte)
    {
        if (((byteMask >> byte) & 1u) == 0u) continue;

        uint64_t at = address + uint64_t(byte);
        uint shift = (uint(at) & 3u) * 8u;

        dm2q_store_masked(at & ~uint64_t(3), dm2q_get_byte(data, byte) << shift, 0xffu << shift);
    }
}

// Device address of a guest byte, or 0 where MSL returned nullptr.
uint64_t dm2q_guest_address(uint64_t pageBase, uint pageIndex, uint pageCount, uint64_t iova)
{
    if (iova < pageBase) return uint64_t(0);

    uint64_t page = (iova - pageBase) >> 12;

    if (page >= uint64_t(pageCount)) return uint64_t(0);

    uint64_t host = dm2qPages.entries[pageIndex + uint(page)];

    return host == uint64_t(0) ? uint64_t(0) : host + (iova & uint64_t(4095));
}

// On failure `data` keeps the bytes that precede the unmapped page, like the byte loops in the MSL.
bool dm2q_guest_read(uint64_t pageBase, uint pageIndex, uint pageCount, uint64_t iova, uint bytes, inout uvec4 data)
{
    if ((uint(iova) & 4095u) + bytes <= 4096u)
    {
        uint64_t address = dm2q_guest_address(pageBase, pageIndex, pageCount, iova);

        if (address == uint64_t(0)) return bytes == 0u;

        data = dm2q_load_bytes(address, bytes);

        return true;
    }

    data = uvec4(0u);

    for (uint byte = 0u; byte < bytes && byte < 16u; ++byte)
    {
        uint64_t address = dm2q_guest_address(pageBase, pageIndex, pageCount, iova + uint64_t(byte));

        if (address == uint64_t(0)) return false;

        data[byte >> 2] |= dm2q_load_bytes(address, 1u).x << ((byte & 3u) * 8u);
    }

    return true;
}

bool dm2q_surface_read(Dm2qSurfaceLayout surface, uint64_t iova, uint bytes, inout uvec4 data)
{
    return dm2q_guest_read(surface.pageBase, surface.pageIndex, surface.pageCount, iova, bytes, data);
}

uint Dm2qPixelInBlock(uint x, uint y)
{
    return (x & 1u) | ((y & 1u) << 1) | (((x & 2u) >> 1) << 2) | (((y & 2u) >> 1) << 3) | (((x & 0x1Cu) >> 2) << 4) | (((y & 4u) >> 2) << 7);
}

uint Dm2qBlockXorX(uint blockX, uint bytesPerPixel, bool eightChannel)
{
    uint channelBits = bytesPerPixel < 16u ? (blockX & (eightChannel ? 0x6u : 0x2u)) : 0u;

    return (((blockX & 1u) * 0x7u) ^ channelBits ^ ((blockX >> 1) << 3)) << 8;
}

uint Dm2qBlockXorY(uint blockY, uint bytesPerPixel, bool eightChannel, uint bankMask, uint bankShift)
{
    uint channelBits = (eightChannel && bytesPerPixel < 16u) ? (blockY & 0x4u) : 0u;

    return ((((blockY & 1u) * 0x6u) ^ (((blockY >> 1) & 1u) * 0x3u) ^ channelBits) << 8) | ((blockY & bankMask) << bankShift);
}

uint64_t Dm2qOffsetOf(Dm2qSurfaceLayout surface, uint x, uint y)
{
    if (surface.tiled == 0u) return uint64_t(y) * uint64_t(surface.pitch) + uint64_t(x) * uint64_t(surface.bytesPerPixel);

    uint blockX = x / surface.blockWidth;
    uint blockY = y / surface.blockHeight;
    bool eight = surface.eightChannel != 0u;
    uint xorMask = Dm2qBlockXorX(blockX, surface.bytesPerPixel, eight) ^
                   Dm2qBlockXorY(blockY, surface.bytesPerPixel, eight, surface.bankMask, surface.bankShift);
    uint64_t macrotileRow = uint64_t(blockY >> 2) * uint64_t(surface.macrotileStride) * uint64_t(4096);
    uint inBlock = Dm2qPixelInBlock(x % surface.blockWidth, y % surface.blockHeight);

    return macrotileRow + uint64_t(xorMask) + uint64_t(inBlock) * uint64_t(surface.bytesPerPixel);
}

bool dm2q_surface_write(Dm2qSurfaceLayout surface, uint64_t iova, uint bytes, uvec4 data, uint byteMask)
{
    uint count = min(bytes, 16u);

    if ((uint(iova) & 4095u) + count <= 4096u)
    {
        uint64_t address = dm2q_guest_address(surface.pageBase, surface.pageIndex, surface.pageCount, iova);

        if (address == uint64_t(0)) return count == 0u;

        dm2q_store_bytes(address, data, count, byteMask);

        return true;
    }

    for (uint byte = 0u; byte < count; ++byte)
    {
        if ((byteMask & (1u << byte)) == 0u) continue;

        uint64_t address = dm2q_guest_address(surface.pageBase, surface.pageIndex, surface.pageCount, iova + uint64_t(byte));

        if (address == uint64_t(0)) return false;

        dm2q_store_bytes(address, uvec4(dm2q_get_byte(data, byte), 0u, 0u, 0u), 1u, 1u);
    }

    return true;
}

float dm2q_srgb(float value)
{
    if (value <= 0.04045f) return value / 12.92f;

    return pow((value + 0.055f) / 1.055f, 2.4f);
}

uint dm2q_extract(uvec4 data, uint shift, uint bits)
{
    uint word = shift >> 5;
    uint within = shift & 31u;
    uint value = word < 4u ? data[word] >> within : 0u;

    if (within != 0u && word < 3u) value |= data[word + 1u] << (32u - within);

    return bits >= 32u ? value : value & ((1u << bits) - 1u);
}

float dm2q_small_float(uint value, uint mantissaBits)
{
    uint mantissa = value & ((1u << mantissaBits) - 1u);
    uint exponent = (value >> mantissaBits) & 31u;
    float scale = float(1u << mantissaBits);

    if (exponent == 0u) return ldexp(float(mantissa) / scale, -14);
    if (exponent == 31u) return mantissa == 0u ? DM2Q_INFINITY : DM2Q_NAN;

    return ldexp(1.0f + float(mantissa) / scale, int(exponent) - 15);
}

float dm2q_half_value(uint value)
{
    float magnitude = dm2q_small_float(value & 0x7fffu, 10u);

    return (value & 0x8000u) != 0u ? -magnitude : magnitude;
}

vec4 dm2q_unpack_bits(uint packedBits, uint numeric, uint components, uvec4 data)
{
    vec4 rgba = vec4(0.0f, 0.0f, 0.0f, 1.0f);
    uint shift = 0u;

    for (uint component = 0u; component < components && component < 4u; ++component)
    {
        uint bits = (packedBits >> (component * 8u)) & 0xffu;
        uint value = dm2q_extract(data, shift, bits);
        uint range = bits >= 32u ? 0xffffffffu : (1u << bits) - 1u;

        if (numeric == 1u)
        {
            int extended = bits >= 32u ? int(value) : int(value << (32u - bits)) >> (32u - bits);

            rgba[component] = max(float(extended) / float(range >> 1), -1.0f);
        }
        else if (numeric == 2u)
        {
            rgba[component] = bits == 16u ? dm2q_half_value(value) : uintBitsToFloat(value);
        }
        else if (numeric == 3u)
        {
            rgba[component] = dm2q_small_float(value, bits - 5u);
        }
        else
        {
            rgba[component] = float(value) / float(range);
        }

        shift += bits;
    }

    if (numeric == 4u) rgba = vec4(0.0f, 0.0f, 0.0f, rgba.x);

    return rgba;
}
)GLSL";

static const char* const COPY_KERNEL = R"GLSL(
struct Dm2qCopyParams
{
    Dm2qSurfaceLayout source;
    Dm2qSurfaceLayout destination;
    uint sourceX;
    uint sourceY;
    uint destinationX;
    uint destinationY;
    uint width;
    uint height;
    uint sourceSamples;
    uint destinationSamples;
    uint mode;
    uint reserved;
};

layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, set = 0, binding = 0) readonly buffer Dm2qParams { Dm2qCopyParams params; };

void main()
{
    uvec2 position = gl_GlobalInvocationID.xy;

    if (position.x >= params.width || position.y >= params.height) return;

    uint bytes = min(params.destination.bytesPerPixel, 16u);
    uint sourceRow = params.sourceY + position.y;
    uint destinationRow = params.destinationY + position.y;
    // In system memory the samples of a pixel are one wide pixel; in GMEM they are columns.
    bool wide = params.source.bytesPerPixel != params.destination.bytesPerPixel;
    uint sourceColumn = (params.sourceX + position.x) * (wide ? 1u : params.sourceSamples);
    uint destinationColumn = (params.destinationX + position.x) * params.destinationSamples;
    uvec4 value = uvec4(0u);

    if (params.mode != 2u)
    {
        uint64_t source = params.source.address + Dm2qOffsetOf(params.source, sourceColumn, sourceRow);

        if (!dm2q_surface_read(params.source, source, bytes, value)) value = uvec4(0u);
    }
    else
    {
        uint sums[16];

        for (uint byte = 0u; byte < 16u; ++byte) sums[byte] = params.sourceSamples / 2u;

        for (uint index = 0u; index < params.sourceSamples; ++index)
        {
            uint64_t source = params.source.address + Dm2qOffsetOf(params.source, sourceColumn + (wide ? 0u : index), sourceRow);

            if (wide) source += uint64_t(index * bytes);

            uvec4 texel = uvec4(0u);

            if (!dm2q_surface_read(params.source, source, bytes, texel)) continue;

            for (uint byte = 0u; byte < bytes; ++byte) sums[byte] += dm2q_get_byte(texel, byte);
        }

        for (uint byte = 0u; byte < bytes; ++byte) value[byte >> 2] |= ((sums[byte] / params.sourceSamples) & 0xffu) << ((byte & 3u) * 8u);
    }

    for (uint index = 0u; index < params.destinationSamples; ++index)
    {
        uint64_t destination = params.destination.address + Dm2qOffsetOf(params.destination, destinationColumn + index, destinationRow);

        dm2q_surface_write(params.destination, destination, bytes, value, 0xffffu);
    }
}
)GLSL";

static const char* const FILL_KERNEL = R"GLSL(
struct Dm2qFillParams
{
    Dm2qSurfaceLayout destination;
    uint x;
    uint y;
    uint width;
    uint height;
    uint byteMask;
    uint reserved;
    uint packedBytes[4];
};

layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, set = 0, binding = 0) readonly buffer Dm2qParams { Dm2qFillParams params; };

void main()
{
    uvec2 position = gl_GlobalInvocationID.xy;

    if (position.x >= params.width || position.y >= params.height) return;

    uint64_t destination = params.destination.address + Dm2qOffsetOf(params.destination, params.x + position.x, params.y + position.y);

    uvec4 value = uvec4(params.packedBytes[0], params.packedBytes[1], params.packedBytes[2], params.packedBytes[3]);

    dm2q_surface_write(params.destination, destination, min(params.destination.bytesPerPixel, 16u), value, params.byteMask & 0xffffu);
}
)GLSL";

static const char* const DRAW_TYPES = R"GLSL(
struct Dm2qTexture
{
    Dm2qSurfaceLayout surface;
    uint width;
    uint height;
    uint format;
    uint srgb;
    uint swizzle[4];
    uint valid;
    uint arrayPitchLow;
    uint arrayPitchHigh;
    uint layers;
    uint rawBits;
    uint rawComponents;
    uint rawSigned;
    uint volume;
    uint levelCount;
    uint firstLevel;
    uint packedBits;
    uint packedNumeric;
    uint packedBytes;
    uint native;
    uint reservedNative;
};

struct Dm2qLevel
{
    Dm2qSurfaceLayout surface;
    uint width;
    uint height;
    uint reserved[2];
};

struct Dm2qSampler
{
    uint wrapS;
    uint wrapT;
    uint magLinear;
    uint minLinear;
    uint unnormalized;
    float lodBias;
    uint wrapR;
    uint mipLinear;
    float minLod;
    float maxLod;
    uint native;
    uint reservedNative;
};

struct Dm2qUbo
{
    uint addressLow;
    uint addressHigh;
    uint pageBaseLow;
    uint pageBaseHigh;
    uint size;
    uint pageIndex;
    uint pageCount;
    uint valid;
};

struct Dm2qFragmentInterface
{
    uint ij[6];
    uint fragCoordRegid;
    uint fragDepthRegid;
    uint depthMode;
    uint depthBase;
    uint depthPitch;
    uint depthControl;
    uint depthOutputRegid;
    float depthClampMin;
    float depthClampMax;
    uint stencilBytes;
    uint stencilBase;
    uint stencilPitch;
    uint stencilControl;
    uint stencilReference;
    uint stencilMask;
    uint stencilWriteMask;
    uint faceRegid;
    int offsetX;
    int offsetY;
    int depthOffsetX;
    int depthOffsetY;
    uint planeStride;
    uint prefetchCount;
    uint regidNone;
    uint samples;
    uint prefetchSource[4];
    uint prefetchTexture[4];
    uint prefetchSampler[4];
    uint prefetchDestination[4];
    uint prefetchMask[4];
    uint prefetchHalf[4];
    uint outputRegid[8];
    uint outputHalf[8];
    Dm2qTexture textures[32];
    Dm2qSampler samplers[32];
    Dm2qUbo ubos[16];
    Dm2qLevel levels[256];
};

layout(std430, set = 0, binding = 0) readonly buffer Dm2qParams { uint dm2qParams[]; };
layout(std430, set = 0, binding = 3) readonly buffer Dm2qFace { Dm2qFragmentInterface face; };

#define DM2Q_PARAM(i) dm2qParams[i]

#ifdef DM2Q_CONSTS_READONLY
layout(std430, set = 0, binding = 2) readonly buffer Dm2qConsts { uint dm2qConsts[]; };
#else
layout(std430, set = 0, binding = 2) coherent buffer Dm2qConsts { uint dm2qConsts[]; };
#endif

#define DM2Q_CONST(i) dm2qConsts[i]

#ifdef DM2Q_HAS_NATIVE
layout(set = 0, binding = 16) uniform texture2DArray dm2qTextures[32];
layout(set = 0, binding = 17) uniform texture3D dm2qVolumes[32];
layout(set = 0, binding = 18) uniform sampler dm2qSamplers[16];
#endif

uint dm2qFullRegs[DM2Q_FULL_COUNT];
uint dm2qHighRegs[32];
uint dm2qHalfRegs[DM2Q_HALF_COUNT];

#define DM2Q_FULL(i) dm2qFullRegs[i]
#define DM2Q_HIGH(i) dm2qHighRegs[i]
#define DM2Q_HREG(i) dm2qHalfRegs[i]

void dm2q_clear_registers()
{
    for (uint index = 0u; index < DM2Q_FULL_COUNT; ++index) dm2qFullRegs[index] = 0u;
    for (uint index = 0u; index < 32u; ++index) dm2qHighRegs[index] = 0u;
    for (uint index = 0u; index < DM2Q_HALF_COUNT; ++index) dm2qHalfRegs[index] = 0u;
}
)GLSL";

static const char* const PRIVATE_SHARED = R"GLSL(
uint dm2qSharedFull[32];
uint dm2qSharedHalf[64];

#define DM2Q_SHARED_FULL(i) dm2qSharedFull[i]
#define DM2Q_SHARED_HALF(i) dm2qSharedHalf[i]

void dm2q_clear_shared()
{
    for (uint index = 0u; index < 32u; ++index) dm2qSharedFull[index] = 0u;
    for (uint index = 0u; index < 64u; ++index) dm2qSharedHalf[index] = 0u;
}
)GLSL";

static const char* const SAMPLING_RUNTIME = R"GLSL(
#define DM2Q_TEX face.textures[slot]
#define DM2Q_SMP face.samplers[samplerSlot]
#define DM2Q_LEVEL face.levels[levelIndex]

vec4 dm2q_depth_texel(vec4 bytes)
{
    uvec3 value = uvec3(roundEven(bytes.xyz * 255.0f));
    uint depth = value.x | (value.y << 8) | (value.z << 16);

    return vec4(float(depth) / 16777215.0f, bytes.w, 0.0f, 1.0f);
}

vec4 dm2q_swizzle(uint slot, vec4 rgba)
{
    vec4 result;

    for (uint component = 0u; component < 4u; ++component)
    {
        uint swizzle = DM2Q_TEX.swizzle[component];

        result[component] = swizzle < 4u ? rgba[swizzle] : (swizzle == 5u ? 1.0f : 0.0f);
    }

    return result;
}

uvec4 dm2q_swizzle_raw(uint slot, uvec4 bits)
{
    uvec4 result;

    for (uint component = 0u; component < 4u; ++component)
    {
        uint swizzle = DM2Q_TEX.swizzle[component];

        result[component] = swizzle < 4u ? bits[swizzle] : (swizzle == 5u ? 1u : 0u);
    }

    return result;
}

uint dm2q_cube_face(inout float u, inout float v, float r)
{
    float ax = abs(u);
    float ay = abs(v);
    float aw = abs(r);
    float major = 1.0f;
    float sc = 0.0f;
    float tc = 0.0f;
    uint cubeFace = 0u;

    if (ax >= ay && ax >= aw)
    {
        cubeFace = u >= 0.0f ? 0u : 1u;
        major = ax;
        sc = u >= 0.0f ? -r : r;
        tc = -v;
    }
    else if (ay >= aw)
    {
        cubeFace = v >= 0.0f ? 2u : 3u;
        major = ay;
        sc = u;
        tc = v >= 0.0f ? r : -r;
    }
    else
    {
        cubeFace = r >= 0.0f ? 4u : 5u;
        major = aw;
        sc = r >= 0.0f ? u : -u;
        tc = -v;
    }

    float scale = major > 0.0f ? 0.5f / major : 0.0f;

    u = sc * scale + 0.5f;
    v = tc * scale + 0.5f;

    return cubeFace;
}

// GLSL leaves % undefined for negative operands, so fold through unsigned arithmetic.
int dm2q_modulo(int value, int size)
{
    if (value >= 0) return int(uint(value) % uint(size));

    return size - 1 - int(uint(-1 - value) % uint(size));
}

int dm2q_wrap(int coordinate, int size, uint mode, out bool border)
{
    border = false;

    // One division serves repeat (mode 0) and mirrored repeat (mode 2): the driver inlines this at every texel fetch.
    if (mode == 0u || mode == 2u)
    {
        int period = mode == 2u ? 2 * size : size;
        int wrapped = dm2q_modulo(coordinate, period);

        return wrapped < size ? wrapped : period - 1 - wrapped;
    }

    if (mode == 4u)
    {
        int mirrored = coordinate < 0 ? -1 - coordinate : coordinate;

        return mirrored >= size ? size - 1 : mirrored;
    }

    if (mode == 3u && (coordinate < 0 || coordinate >= size))
    {
        border = true;

        return 0;
    }

    return clamp(coordinate, 0, size - 1);
}

// Decodes every non-raw texel format, sRGB conversion included.
vec4 dm2q_decode(uint slot, uvec4 data)
{
    uint format = DM2Q_TEX.format;
    bool srgb = DM2Q_TEX.srgb != 0u;
    vec4 rgba;

    if (format == 1u)
    {
        rgba = vec4(float(data.x & 0x3ffu) / 1023.0f, float((data.x >> 10) & 0x3ffu) / 1023.0f, float((data.x >> 20) & 0x3ffu) / 1023.0f,
                    float(data.x >> 30) / 3.0f);
    }
    else if (format == 2u)
    {
        rgba = vec4(float(data.x & 0xffu) / 255.0f, 0.0f, 0.0f, 1.0f);
    }
    else if (format == 3u)
    {
        for (uint component = 0u; component < 4u; ++component)
        {
            uint value = dm2q_extract(data, component * 16u, 16u);

            rgba[component] = srgb ? float(value >> 8) / 255.0f : float(value) / 65535.0f;
        }
    }
    else if (format == 4u)
    {
        rgba = dm2q_unpack_bits(DM2Q_TEX.packedBits, DM2Q_TEX.packedNumeric, DM2Q_TEX.rawComponents, data);
    }
    else
    {
        rgba = vec4(float(data.x & 0xffu), float((data.x >> 8) & 0xffu), float((data.x >> 16) & 0xffu), float(data.x >> 24)) / 255.0f;
    }

    if (srgb) rgba.xyz = vec3(dm2q_srgb(rgba.x), dm2q_srgb(rgba.y), dm2q_srgb(rgba.z));

    return rgba;
}

uint64_t dm2q_array_pitch(uint slot) { return (uint64_t(DM2Q_TEX.arrayPitchHigh) << 32) | uint64_t(DM2Q_TEX.arrayPitchLow); }

vec4 dm2q_texel(uint slot, uint samplerSlot, uint levelIndex, int x, int y, uint layer)
{
    bool borderX = false;
    bool borderY = false;
    int wrappedX = dm2q_wrap(x, int(DM2Q_LEVEL.width), DM2Q_SMP.wrapS, borderX);
    int wrappedY = dm2q_wrap(y, int(DM2Q_LEVEL.height), DM2Q_SMP.wrapT, borderY);

    if (borderX || borderY) return vec4(0.0f);

    Dm2qSurfaceLayout surface = DM2Q_LEVEL.surface;
    uint format = DM2Q_TEX.format;
    uint bytes = format == 4u ? min(DM2Q_TEX.packedBytes, 16u) : (format == 2u ? 1u : (format == 3u ? 8u : 4u));
    uint64_t iova = surface.address + dm2q_array_pitch(slot) * uint64_t(layer) + Dm2qOffsetOf(surface, uint(wrappedX), uint(wrappedY));
    uvec4 data = uvec4(0u);

    if (!dm2q_surface_read(surface, iova, bytes, data)) return vec4(0.0f);

    return dm2q_decode(slot, data);
}

// Integer/raw component expansion shared by texel buffers and TEXEL_RAW.
void dm2q_raw_components(uint slot, uvec4 data, bool convert, inout uvec4 components, inout vec4 rgba)
{
    uint shift = 0u;

    for (uint component = 0u; component < DM2Q_TEX.rawComponents && component < 4u; ++component)
    {
        uint width = (DM2Q_TEX.packedBits >> (component * 8u)) & 0xffu;
        uint bits = dm2q_extract(data, shift, width);

        if (DM2Q_TEX.rawSigned != 0u && width < 32u && ((bits >> (width - 1u)) & 1u) != 0u) bits |= ~((1u << width) - 1u);

        components[component] = bits;

        if (convert) rgba[component] = DM2Q_TEX.rawSigned != 0u ? float(int(bits)) : float(bits);

        shift += width;
    }
}

void dm2q_fetch_buffer(uint slot, int x, inout uvec4 raw, inout vec4 value)
{
    uint bytes = DM2Q_TEX.packedBytes;

    if (x < 0 || bytes == 0u || bytes > 16u || uint64_t(uint(x) + 1u) * uint64_t(bytes) > uint64_t(DM2Q_TEX.width)) return;

    Dm2qSurfaceLayout surface = DM2Q_TEX.surface;
    uvec4 data = uvec4(0u);

    if (!dm2q_surface_read(surface, surface.address + uint64_t(uint(x)) * uint64_t(bytes), bytes, data)) return;

    uvec4 components = uvec4(0u, 0u, 0u, 1u);
    vec4 rgba = dm2q_unpack_bits(DM2Q_TEX.packedBits, DM2Q_TEX.packedNumeric, DM2Q_TEX.rawComponents, data);

    dm2q_raw_components(slot, data, DM2Q_TEX.rawBits != 0u, components, rgba);
    raw = dm2q_swizzle_raw(slot, components);
    value = dm2q_swizzle(slot, rgba);
}

void dm2q_fetch(uint slot, int x, int y, int z, out uvec4 raw, out vec4 value)
{
    raw = uvec4(0u);
    value = vec4(0.0f);

    if (slot >= 32u) return;
    if (DM2Q_TEX.valid == 0u) return;

    uint format = DM2Q_TEX.format;

    if (format == 15u)
    {
        if (y == 0 && z == 0) dm2q_fetch_buffer(slot, x, raw, value);

        return;
    }

    if (x < 0 || y < 0 || z < 0 || x >= int(DM2Q_TEX.width) || y >= int(DM2Q_TEX.height) || z >= int(max(DM2Q_TEX.layers, 1u))) return;

    uvec4 components = uvec4(0u, 0u, 0u, 1u);
    vec4 rgba = vec4(0.0f, 0.0f, 0.0f, 1.0f);

#ifdef DM2Q_HAS_NATIVE
    if (DM2Q_NATIVE_ONLY || DM2Q_TEX.native != 0u)
    {
        if (DM2Q_TEX.volume == 1u) rgba = texelFetch(dm2qVolumes[slot], ivec3(x, y, z), 0);
        else rgba = texelFetch(dm2qTextures[slot], ivec3(x, y, z), 0);

        if (DM2Q_TEX.native == 2u) rgba = dm2q_depth_texel(rgba);

        for (uint component = 0u; component < 4u; ++component) components[component] = uint(dm2q_nclamp(rgba[component], 0.0f, 1.0f) * 255.0f + 0.5f);

        raw = dm2q_swizzle_raw(slot, components);
        value = dm2q_swizzle(slot, rgba);

        return;
    }
#endif

    Dm2qSurfaceLayout surface = DM2Q_TEX.surface;
    uint64_t iova = surface.address + dm2q_array_pitch(slot) * uint64_t(uint(z)) + Dm2qOffsetOf(surface, uint(x), uint(y));
    uint bytes = (format == 16u || format == 4u) ? min(DM2Q_TEX.packedBytes, 16u) : (format == 2u ? 1u : (format == 3u ? 8u : 4u));
    uvec4 data = uvec4(0u);

    if (!dm2q_surface_read(surface, iova, bytes, data)) return;

    if (format == 16u)
    {
        dm2q_raw_components(slot, data, true, components, rgba);
    }
    else
    {
        rgba = dm2q_decode(slot, data);

        for (uint component = 0u; component < 4u; ++component)
        {
            components[component] = format == 3u ? dm2q_extract(data, component * 16u + 8u, 8u)
                                                 : uint(dm2q_nclamp(rgba[component], 0.0f, 1.0f) * 255.0f + 0.5f);
        }
    }

    raw = dm2q_swizzle_raw(slot, components);
    value = dm2q_swizzle(slot, rgba);
}

uint dm2q_buffer_element(uint slot, int index, uint elementBytes)
{
    if (DM2Q_TEX.valid == 0u || DM2Q_TEX.format != 15u || index < 0 || elementBytes > 4u) return 0u;

    uint64_t offset = uint64_t(uint(index)) * uint64_t(elementBytes);

    if (offset + uint64_t(elementBytes) > uint64_t(DM2Q_TEX.width)) return 0u;

    Dm2qSurfaceLayout surface = DM2Q_TEX.surface;
    uvec4 data = uvec4(0u);

    return dm2q_surface_read(surface, surface.address + offset, elementBytes, data) ? data.x : 0u;
}

uint dm2q_ubo_read(uint slot, uint byteOffset)
{
    Dm2qUbo ubo = face.ubos[slot];

    if (ubo.valid == 0u || uint64_t(byteOffset) + uint64_t(4) > uint64_t(ubo.size)) return 0u;

    uint64_t iova = ((uint64_t(ubo.addressHigh) << 32) | uint64_t(ubo.addressLow)) + uint64_t(byteOffset);
    uint64_t pageBase = (uint64_t(ubo.pageBaseHigh) << 32) | uint64_t(ubo.pageBaseLow);
    uvec4 data = uvec4(0u);

    return dm2q_guest_read(pageBase, ubo.pageIndex, ubo.pageCount, iova, 4u, data) ? data.x : 0u;
}

vec4 dm2q_filter_slice(uint slot, uint samplerSlot, uint levelIndex, uint layer, float u, float v, bool linear)
{
    float x = DM2Q_SMP.unnormalized != 0u ? u : u * float(DM2Q_LEVEL.width);
    float y = DM2Q_SMP.unnormalized != 0u ? v : v * float(DM2Q_LEVEL.height);
    float fx = linear ? floor(x - 0.5f) : floor(x);
    float fy = linear ? floor(y - 0.5f) : floor(y);
    int ix = int(fx);
    int iy = int(fy);
    uint tapCount = linear ? 4u : 1u;
    vec4 taps[4];

    for (uint tap = 0u; tap < tapCount; ++tap) taps[tap] = dm2q_texel(slot, samplerSlot, levelIndex, ix + int(tap & 1u), iy + int(tap >> 1), layer);

    if (!linear) return taps[0];

    float ax = x - 0.5f - fx;
    float ay = y - 0.5f - fy;
    vec4 top = taps[0] + (taps[1] - taps[0]) * ax;
    vec4 bottom = taps[2] + (taps[3] - taps[2]) * ax;

    return top + (bottom - top) * ay;
}

uint dm2q_cube_base(uint slot, float a)
{
    uint cubes = max(DM2Q_TEX.layers / 6u, 1u);

    return dm2q_finite(a) ? uint(clamp(floor(a + 0.5f), 0.0f, float(cubes - 1u))) * 6u : 0u;
}

uint dm2q_array_layer(uint slot, float r)
{
    return dm2q_finite(r) ? uint(clamp(floor(r + 0.5f), 0.0f, float(max(DM2Q_TEX.layers, 1u) - 1u))) : 0u;
}

vec4 dm2q_filter_level(uint slot, uint samplerSlot, uint levelIndex, float u, float v, float r, float a, bool linear)
{
    if (levelIndex >= 256u) return vec4(0.0f);

    uint layers = max(DM2Q_TEX.layers, 1u);
    uint volume = DM2Q_TEX.volume;
    uint slices[2] = uint[2](0u, 0u);
    bool borders[2] = bool[2](false, false);
    uint sliceCount = 1u;
    float az = 0.0f;

    if (volume == 2u)
    {
        uint cube = dm2q_cube_base(slot, a);

        slices[0] = cube + dm2q_cube_face(u, v, r);
    }
    else if (volume == 0u || layers <= 1u)
    {
        if (volume == 0u) slices[0] = dm2q_array_layer(slot, r);
    }
    else
    {
        int depth = int(layers);
        float z = DM2Q_SMP.unnormalized != 0u ? r : r * float(depth);

        float fz = linear ? floor(z - 0.5f) : floor(z);

        if (linear)
        {
            az = z - 0.5f - fz;
            sliceCount = 2u;
        }

        for (uint slice = 0u; slice < sliceCount; ++slice)
        {
            bool border;

            slices[slice] = uint(dm2q_wrap(int(fz) + int(slice), depth, DM2Q_SMP.wrapR, border));
            borders[slice] = border;
        }
    }

    vec4 values[2] = vec4[2](vec4(0.0f), vec4(0.0f));

    for (uint slice = 0u; slice < sliceCount; ++slice)
    {
        if (!borders[slice]) values[slice] = dm2q_filter_slice(slot, samplerSlot, levelIndex, slices[slice], u, v, linear);
    }

    return sliceCount == 2u ? values[0] + (values[1] - values[0]) * az : values[0];
}

float dm2q_saturate_coordinate(float value) { return dm2q_is_nan(value) ? 0.0f : clamp(value, -65536.0f, 65536.0f); }

vec4 dm2q_sample3(uint slot, uint samplerSlot, float u, float v, float r, float a, float lod)
{
    if (slot >= 32u || samplerSlot >= 32u) return vec4(0.0f);
    if (DM2Q_TEX.valid == 0u || DM2Q_TEX.levelCount == 0u) return vec4(0.0f);

    u = dm2q_saturate_coordinate(u);
    v = dm2q_saturate_coordinate(v);
    r = dm2q_saturate_coordinate(r);

    float biased = lod + DM2Q_SMP.lodBias;

#ifdef DM2Q_HAS_NATIVE
    uint nativeSampler = DM2Q_SMP.native;
    bool depthNative = DM2Q_TEX.native == 2u && DM2Q_SMP.minLinear == 0u && DM2Q_SMP.magLinear == 0u && DM2Q_SMP.mipLinear == 0u;

    if (DM2Q_NATIVE_ONLY || ((DM2Q_TEX.native == 1u || depthNative) && nativeSampler < 16u))
    {
        vec4 texel;

        if (DM2Q_TEX.volume == 1u)
        {
            texel = textureLod(sampler3D(dm2qVolumes[slot], dm2qSamplers[nativeSampler]), vec3(u, v, r), biased);
        }
        else
        {
            uint layer = 0u;

            if (DM2Q_TEX.volume == 2u)
            {
                layer = dm2q_cube_base(slot, a);
                layer += dm2q_cube_face(u, v, r);
            }
            else
            {
                layer = dm2q_array_layer(slot, r);
            }

            texel = textureLod(sampler2DArray(dm2qTextures[slot], dm2qSamplers[nativeSampler]), vec3(u, v, float(layer)), biased);
        }

        if (DM2Q_TEX.native == 2u) texel = dm2q_depth_texel(texel);

        return dm2q_swizzle(slot, texel);
    }
#endif

    uint levelCount = DM2Q_TEX.levelCount;
    bool minifying = biased > 0.0f;
    bool linear = minifying ? DM2Q_SMP.minLinear != 0u : DM2Q_SMP.magLinear != 0u;
    float highest = min(DM2Q_SMP.maxLod, float(levelCount - 1u));
    float clamped = max(min(minifying ? biased : 0.0f, highest), min(DM2Q_SMP.minLod, highest));
    uint first = 0u;
    uint second = 0u;
    bool blend = false;
    float fraction = 0.0f;

    if (DM2Q_SMP.unnormalized != 0u || !minifying || levelCount == 1u)
    {
        first = 0u;
    }
    else if (DM2Q_SMP.mipLinear == 0u)
    {
        first = min(uint(floor(clamped + 0.5f)), levelCount - 1u);
    }
    else
    {
        first = min(uint(floor(clamped)), levelCount - 1u);
        second = min(first + 1u, levelCount - 1u);
        fraction = clamped - floor(clamped);
        blend = true;
    }

    // A loop, so that the driver inlines the filter once per sample instead of twice.
    vec4 rgba = vec4(0.0f);

    for (uint pass = 0u; pass < (blend ? 2u : 1u); ++pass)
    {
        vec4 filtered = dm2q_filter_level(slot, samplerSlot, DM2Q_TEX.firstLevel + (pass == 0u ? first : second), u, v, r, a, linear);

        rgba = pass == 0u ? filtered : rgba + (filtered - rgba) * fraction;
    }

    return dm2q_swizzle(slot, rgba);
}

vec4 dm2q_gather(uint slot, uint samplerSlot, float u, float v, float r, float a, uint component)
{
    if (slot >= 32u || samplerSlot >= 32u || component >= 4u) return vec4(0.0f);
    if (DM2Q_TEX.valid == 0u || DM2Q_TEX.levelCount == 0u) return vec4(0.0f);

    u = dm2q_saturate_coordinate(u);
    v = dm2q_saturate_coordinate(v);
    r = dm2q_saturate_coordinate(r);

    uint swizzle = DM2Q_TEX.swizzle[component];

    if (swizzle >= 4u) return vec4(swizzle == 5u ? 1.0f : 0.0f);

    uint layer = 0u;

    if (DM2Q_TEX.volume == 2u)
    {
        layer = dm2q_cube_base(slot, a);
        layer += dm2q_cube_face(u, v, r);
    }
    else if (DM2Q_TEX.volume == 0u)
    {
        layer = dm2q_array_layer(slot, r);
    }

#ifdef DM2Q_HAS_NATIVE
    uint nativeSampler = DM2Q_SMP.native;

    if (DM2Q_NATIVE_ONLY || (DM2Q_TEX.native == 1u && nativeSampler < 16u && DM2Q_TEX.volume != 1u))
    {
        vec3 coordinate = vec3(u, v, float(layer));

        switch (swizzle)
        {
            case 0u: return textureGather(sampler2DArray(dm2qTextures[slot], dm2qSamplers[nativeSampler]), coordinate, 0);
            case 1u: return textureGather(sampler2DArray(dm2qTextures[slot], dm2qSamplers[nativeSampler]), coordinate, 1);
            case 2u: return textureGather(sampler2DArray(dm2qTextures[slot], dm2qSamplers[nativeSampler]), coordinate, 2);
            default: return textureGather(sampler2DArray(dm2qTextures[slot], dm2qSamplers[nativeSampler]), coordinate, 3);
        }
    }
#endif

    uint levelIndex = DM2Q_TEX.firstLevel;

    if (levelIndex >= 256u) return vec4(0.0f);

    float x = DM2Q_SMP.unnormalized != 0u ? u : u * float(DM2Q_LEVEL.width);
    float y = DM2Q_SMP.unnormalized != 0u ? v : v * float(DM2Q_LEVEL.height);
    int ix = int(floor(x - 0.5f));
    int iy = int(floor(y - 0.5f));
    const int offsets[8] = int[8](0, 1, 1, 1, 1, 0, 0, 0);
    vec4 result;

    for (uint tap = 0u; tap < 4u; ++tap)
    {
        result[tap] = dm2q_texel(slot, samplerSlot, levelIndex, ix + offsets[tap * 2u], iy + offsets[tap * 2u + 1u], layer)[swizzle];
    }

    return result;
}

float dm2q_quad_lod(uint slot, float u, float v)
{
    float width = slot < 32u ? float(DM2Q_TEX.width) : 0.0f;
    float height = slot < 32u ? float(DM2Q_TEX.height) : 0.0f;
    vec2 at = vec2(u, v);
    vec2 origin = subgroupQuadBroadcast(at, 0u);
    vec2 dx = (subgroupQuadBroadcast(at, 1u) - origin) * vec2(width, height);
    vec2 dy = (subgroupQuadBroadcast(at, 2u) - origin) * vec2(width, height);
    float rho = max(sqrt(dx.x * dx.x + dx.y * dx.y), sqrt(dy.x * dy.x + dy.y * dy.y));

    return rho > 0.0f ? log2(rho) : -128.0f;
}
)GLSL";

// dm2q_h2f for Lavapipe, for the text that follows it: the same bits without a branch, which costs lanes a mask each. A denormal is a multiple
// of 2^-24.
static const char* const HALF_CPU_RUNTIME = R"GLSL(
float dm2q_half_float(uint bits)
{
    uint magnitude = bits & 0x7fffu;
    uint wide = magnitude >= 0x7c00u ? ((magnitude << 13) | 0x7f800000u) : ((magnitude << 13) + 0x38000000u);
    uint tiny = floatBitsToUint(float(magnitude) * 5.9604644775390625e-8f);

    return uintBitsToFloat(((bits & 0x8000u) << 16) | (magnitude < 0x0400u ? tiny : wide));
}

#define dm2q_h2f dm2q_half_float
)GLSL";

// dm2q_edge for Lavapipe: the same integer from 32-bit differences, because NEON multiplies 32 x 32 to 64 bits but has no 64 x 64 multiply.
// Corners are clamped to +-2^30 (WINDOW_LIMIT and SUBPIXEL_BITS) and a pixel is within 2^23, so only b - a can wrap, and only from +2^31 to
// -2^31. dm2q_edge_product puts that one case right.
static const char* const FRAGMENT_CPU_RUNTIME = R"GLSL(
int64_t dm2q_edge_product(int a, int b, int offset)
{
    int difference = b - a;
    int64_t product = int64_t(difference) * int64_t(offset);

    return difference < 0 && b > a ? -product : product;
}

int64_t dm2q_edge_pixel(int ax, int ay, int bx, int by, int px, int py)
{
    return dm2q_edge_product(ax, bx, py - ay) - dm2q_edge_product(ay, by, px - ax);
}
)GLSL";

static const char* const FRAGMENT_RUNTIME = R"GLSL(
struct Dm2qTriangle
{
    int vx[3];
    int vy[3];
    float inverseW[3];
    float windowZ[3];
    uint backFacing;
    float depthScale[3];
};

layout(std430, set = 0, binding = 10) readonly buffer Dm2qTriangles { Dm2qTriangle dm2qTriangles[]; };

int64_t dm2q_edge(int ax, int ay, int bx, int by, int64_t px, int64_t py)
{
    return (int64_t(bx) - int64_t(ax)) * (py - int64_t(ay)) - (int64_t(by) - int64_t(ay)) * (px - int64_t(ax));
}

float dm2q_output_component(uint alias, uint regid, bool half16)
{
    if (alias < 32u && ((s.rtAliasValid >> alias) & 1u) != 0u)
    {
        uint value = s.rtAliasValue[alias];

        return half16 ? dm2q_h2f(value & 0xffffu) : uintBitsToFloat(value);
    }

    return half16 ? dm2q_h2f(dm2q_read_half(regid)) : uintBitsToFloat(dm2q_read_full(regid));
}

vec4 dm2q_output(uint target, uint regid, bool half16)
{
    return vec4(dm2q_output_component(target * 4u, regid, half16), dm2q_output_component(target * 4u + 1u, regid + 1u, half16),
                dm2q_output_component(target * 4u + 2u, regid + 2u, half16), dm2q_output_component(target * 4u + 3u, regid + 3u, half16));
}

vec4 dm2q_unorm(vec4 value)
{
    return vec4(dm2q_nclamp(value.x, 0.0f, 1.0f), dm2q_nclamp(value.y, 0.0f, 1.0f), dm2q_nclamp(value.z, 0.0f, 1.0f), dm2q_nclamp(value.w, 0.0f, 1.0f));
}
)GLSL";

static const char* const GMEM_RUNTIME = R"GLSL(
layout(std430, set = 0, binding = 11) coherent buffer Dm2qGmem { uint dm2qGmem[]; };

uint dm2q_gmem_load(uint offset, uint bytes)
{
    uint shift = (offset & 3u) * 8u;
    uint value = dm2qGmem[offset >> 2] >> shift;

    if (shift + bytes * 8u > 32u) value |= dm2qGmem[(offset >> 2) + 1u] << (32u - shift);

    return bytes >= 4u ? value : value & ((1u << (bytes * 8u)) - 1u);
}

// The interlock only orders one pixel; other pixels may share the word, so partial writes are atomic.
void dm2q_gmem_store_word(uint index, uint value, uint mask)
{
    if (mask == 0xffffffffu)
    {
        dm2qGmem[index] = value;
        return;
    }

    atomicAnd(dm2qGmem[index], ~mask);
    atomicOr(dm2qGmem[index], value & mask);
}

void dm2q_gmem_store(uint offset, uint bytes, uint value)
{
    uint shift = (offset & 3u) * 8u;
    uint mask = bytes >= 4u ? 0xffffffffu : (1u << (bytes * 8u)) - 1u;

    dm2q_gmem_store_word(offset >> 2, value << shift, mask << shift);

    if (shift + bytes * 8u > 32u) dm2q_gmem_store_word((offset >> 2) + 1u, value >> (32u - shift), mask >> (32u - shift));
}

bool dm2q_depth_compare(uint function, float incoming, float stored)
{
    switch (function)
    {
        case 0u: return false;
        case 1u: return incoming < stored;
        case 2u: return incoming == stored;
        case 3u: return incoming <= stored;
        case 4u: return incoming > stored;
        case 5u: return incoming != stored;
        case 6u: return incoming >= stored;
        default: return true;
    }
}

uint dm2q_depth_offset(uint x, uint y) { return face.depthBase + y * face.depthPitch + x * (face.depthMode == 1u ? 2u : 4u); }
uint dm2q_stencil_offset(uint x, uint y) { return face.stencilBase + y * face.stencilPitch + x * face.stencilBytes; }

bool dm2q_depth_test(uint texel, float z, bool write)
{
    if ((face.depthControl & 32u) != 0u) z = dm2q_nclamp(z, face.depthClampMin, face.depthClampMax);

    float quantized = z;
    float stored = 0.0f;
    uint bytes = face.depthMode == 1u ? 2u : (face.depthMode == 2u ? 3u : 4u);
    uint bits = dm2q_gmem_load(texel, bytes);

    if (face.depthMode == 1u)
    {
        quantized = floor(fma(dm2q_nclamp(z, 0.0f, 1.0f), 65535.0f, 0.5f));
        stored = float(bits);
    }
    else if (face.depthMode == 2u)
    {
        quantized = floor(fma(dm2q_nclamp(z, 0.0f, 1.0f), 16777215.0f, 0.5f));
        stored = float(bits);
    }
    else
    {
        stored = uintBitsToFloat(bits);
    }

    bool passed = (face.depthControl & 1u) == 0u || dm2q_depth_compare((face.depthControl >> 2) & 7u, quantized, stored);

    if (!passed || !write || (face.depthControl & 2u) == 0u) return passed;

    dm2q_gmem_store(texel, bytes, bytes == 4u ? floatBitsToUint(quantized) : uint(quantized));

    return true;
}

bool dm2q_stencil_compare(uint function, uint reference, uint value)
{
    switch (function)
    {
        case 0u: return false;
        case 1u: return reference < value;
        case 2u: return reference == value;
        case 3u: return reference <= value;
        case 4u: return reference > value;
        case 5u: return reference != value;
        case 6u: return reference >= value;
        default: return true;
    }
}

uint dm2q_stencil_operation(uint operation, uint value, uint reference)
{
    switch (operation)
    {
        case 1u: return 0u;
        case 2u: return reference;
        case 3u: return value < 0xffu ? value + 1u : 0xffu;
        case 4u: return value > 0u ? value - 1u : 0u;
        case 5u: return ~value & 0xffu;
        case 6u: return (value + 1u) & 0xffu;
        case 7u: return (value - 1u) & 0xffu;
        default: return value;
    }
}

bool dm2q_stencil_test(uint texel, bool back)
{
    uint function = back ? (face.stencilControl >> 20) & 7u : (face.stencilControl >> 8) & 7u;
    uint reference = back ? (face.stencilReference >> 8) & 0xffu : face.stencilReference & 0xffu;
    uint mask = back ? (face.stencilMask >> 8) & 0xffu : face.stencilMask & 0xffu;

    return dm2q_stencil_compare(function, reference & mask, dm2q_gmem_load(texel, 1u) & mask);
}

void dm2q_stencil_update(uint texel, bool back, bool stencilPassed, bool depthPassed)
{
    uint control = back ? face.stencilControl >> 12 : face.stencilControl;
    uint shift = !stencilPassed ? 11u : (depthPassed ? 14u : 17u);
    uint reference = back ? (face.stencilReference >> 8) & 0xffu : face.stencilReference & 0xffu;
    uint writeMask = back ? (face.stencilWriteMask >> 8) & 0xffu : face.stencilWriteMask & 0xffu;
    uint value = dm2q_gmem_load(texel, 1u);
    uint written = (value & ~writeMask) | (dm2q_stencil_operation((control >> shift) & 7u, value, reference) & writeMask);

    if (written != value) dm2q_gmem_store(texel, 1u, written & 0xffu);
}
)GLSL";

static const char* const VERTEX_SHADER = R"GLSL(
layout(std430, set = 0, binding = 9) readonly buffer Dm2qCorners { vec4 dm2qCorners[]; };

layout(push_constant, std430) uniform Dm2qVertexParams
{
    float width;
    float height;
    float offsetX;
    float offsetY;
    float scaleX;
    float shiftX;
    float shiftY;
    uint sampleIndex;
} params;

layout(location = 0) flat out uint dm2qSample;

void main()
{
    vec4 value = dm2qCorners[gl_VertexIndex];
    float x = ((value.x - params.offsetX) * params.scaleX + params.shiftX) / params.width * 2.0f - 1.0f;
    // MSL: 1 - (...) for Metal's Y-up NDC. Vulkan's NDC is Y-down, hence the negated form.
    float y = (value.y - params.offsetY + params.shiftY) / params.height * 2.0f - 1.0f;

    gl_Position = vec4(x * value.w, y * value.w, 0.5f * value.w, value.w);
    dm2qSample = params.sampleIndex;
}
)GLSL";

static const char* const IMAGE_TYPES = R"GLSL(
struct Dm2qImage
{
    Dm2qSurfaceLayout surface;
    uint width;
    uint height;
    uint depth;
    uint elements;
    uint startOffset;
    uint arrayPitchLow;
    uint arrayPitchHigh;
    uint bytes;
    uint components;
    uint packedBits;
    uint numeric;
    uint swap;
    uint linearBuffer;
    uint valid;
    uint alpha;
    uint reserved;
};

layout(std430, set = 0, binding = 4) readonly buffer Dm2qImages { Dm2qImage dm2qImages[]; };
)GLSL";

static const char* const COMPUTE_RUNTIME = R"GLSL(
uint dm2q_swap_source(uint swap, uint component)
{
    const uint sources[16] = uint[16](0u, 1u, 2u, 3u, 2u, 1u, 0u, 3u, 1u, 2u, 3u, 0u, 3u, 2u, 1u, 0u);

    return sources[(swap & 3u) * 4u + (component & 3u)];
}

bool dm2q_image_write(Dm2qSurfaceLayout surface, uint64_t iova, uint bytes, uvec4 data)
{
    return dm2q_surface_write(surface, iova, bytes, data, 0xffffu);
}

uint64_t dm2q_image_texel(Dm2qImage image, uvec4 coords, uint dims, out bool inside)
{
    if (image.linearBuffer != 0u)
    {
        inside = coords.x < image.elements;

        return image.surface.address + (uint64_t(image.startOffset) + uint64_t(coords.x)) * uint64_t(image.bytes);
    }

    uint y = dims >= 2u ? coords.y : 0u;
    uint z = dims >= 3u ? coords.z : 0u;
    uint64_t arrayPitch = (uint64_t(image.arrayPitchHigh) << 32) | uint64_t(image.arrayPitchLow);

    inside = coords.x < image.width && y < image.height && z < max(image.depth, 1u);

    return image.surface.address + arrayPitch * uint64_t(z) + Dm2qOffsetOf(image.surface, coords.x, y);
}

uvec3 dm2q_image_info(uint slot)
{
    Dm2qImage image = dm2qImages[slot];

    if (image.valid == 0u) { s.status = 5u; return uvec3(0u); }

    return image.linearBuffer != 0u ? uvec3(image.elements, 1u, 1u) : uvec3(image.width, image.height, 1u);
}

bool dm2q_image_half(uint type) { return type == 0u || type == 2u || type == 4u || type == 6u; }

uint64_t dm2q_image_limit(Dm2qImage image)
{
    return image.linearBuffer != 0u ? uint64_t(image.elements) * uint64_t(image.bytes) : 0xfffffffffffffffful;
}

uvec4 dm2q_image_load(uint slot, bool typed, uint type, uint dims, uvec4 coords, uint components)
{
    Dm2qImage image = dm2qImages[slot];
    uvec4 values = uvec4(0u);

    if (image.valid == 0u) { s.status = 5u; return values; }

    if (!typed)
    {
        uint bytes = dm2q_image_half(type) ? 2u : 4u;
        uint64_t limit = dm2q_image_limit(image);
        uint64_t first = uint64_t(image.startOffset) * uint64_t(image.bytes) + uint64_t(coords.x) * uint64_t(bytes);

        for (uint component = 0u; component < components && component < 4u; ++component)
        {
            uint64_t offset = first + uint64_t(component * bytes);
            uvec4 data = uvec4(0u);

            if (offset + uint64_t(bytes) > limit) continue;
            if (!dm2q_surface_read(image.surface, image.surface.address + offset, bytes, data)) { s.status = 5u; return values; }

            values[component] = data.x;
        }

        return values;
    }

    bool inside = false;
    uint64_t iova = dm2q_image_texel(image, coords, dims, inside);

    if (!inside) return values;

    uvec4 data = uvec4(0u);

    if (!dm2q_surface_read(image.surface, iova, min(image.bytes, 16u), data)) { s.status = 5u; return values; }

    vec4 rgba = vec4(0.0f, 0.0f, 0.0f, 1.0f);
    uvec4 raw = uvec4(0u, 0u, 0u, 1u);

    if (image.numeric >= 4u)
    {
        uint shift = 0u;

        for (uint component = 0u; component < image.components && component < 4u; ++component)
        {
            uint bits = (image.packedBits >> (component * 8u)) & 0xffu;
            uint value = dm2q_extract(data, shift, bits);

            if (image.numeric == 5u && bits < 32u) value = uint(int(value << (32u - bits)) >> (32u - bits));

            raw[component] = value;
            rgba[component] = image.numeric == 5u ? float(int(value)) : float(value);
            shift += bits;
        }
    }
    else
    {
        rgba = dm2q_unpack_bits(image.packedBits, image.numeric, image.components, data);

        if (image.alpha != 0u) rgba = vec4(0.0f, 0.0f, 0.0f, rgba.x);
    }

    if (image.components >= 3u)
    {
        vec4 swappedRgba = rgba;
        uvec4 swappedRaw = raw;

        for (uint component = 0u; component < 4u; ++component)
        {
            swappedRgba[component] = rgba[dm2q_swap_source(image.swap, component)];
            swappedRaw[component] = raw[dm2q_swap_source(image.swap, component)];
        }

        rgba = swappedRgba;
        raw = swappedRaw;
    }

    for (uint component = 0u; component < 4u; ++component)
    {
        if (type == 1u) values[component] = floatBitsToUint(rgba[component]);
        else if (type == 0u) values[component] = dm2q_f2h(rgba[component], 0u, false);
        else if (image.numeric >= 4u) values[component] = raw[component];
        else values[component] = uint(int(rgba[component]));
    }

    return values;
}

uint dm2q_encode_small_float(float value, uint mantissaBits)
{
    uint infinity = 31u << mantissaBits;

    if (dm2q_is_nan(value)) return infinity | (1u << (mantissaBits - 1u));
    if (!(value > 0.0f)) return 0u;

    uint word = floatBitsToUint(value);
    int biased = int((word >> 23) & 0xffu) - 127 + 15;

    if (biased >= 31) return infinity;

    uint mantissa = (word & 0x7fffffu) | 0x800000u;
    uint shift = biased <= 0 ? 24u - mantissaBits - uint(biased) : 23u - mantissaBits;
    uint source = biased <= 0 ? mantissa : (mantissa & 0x7fffffu);
    uint rounded = 0u;

    if (shift >= 32u)
    {
        rounded = 0u;
    }
    else if (shift == 0u)
    {
        rounded = source;
    }
    else
    {
        uint kept = source >> shift;
        uint remainder = source & ((1u << shift) - 1u);
        uint halfway = 1u << (shift - 1u);

        rounded = remainder > halfway || (remainder == halfway && (kept & 1u) != 0u) ? kept + 1u : kept;
    }

    uint result = biased <= 0 ? rounded : (uint(biased) << mantissaBits) + rounded;

    return min(result, infinity);
}

uint dm2q_encode_component(uint numeric, float value, uint bits)
{
    uint range = bits >= 32u ? 0xffffffffu : (1u << bits) - 1u;

    if (numeric == 0u)
    {
        float clamped = !(value > 0.0f) ? 0.0f : (value >= 1.0f ? 1.0f : value);

        return uint(floor(fma(clamped, float(range), 0.5f)));
    }

    if (numeric == 1u)
    {
        float clamped = dm2q_is_nan(value) ? 0.0f : clamp(value, -1.0f, 1.0f);

        return uint(int(floor(fma(clamped, float(range >> 1), 0.5f)))) & range;
    }

    if (numeric == 2u)
    {
        if (bits == 16u)
        {
            uint signBit = dm2q_is_nan(value) ? 0u : (floatBitsToUint(value) >> 16) & 0x8000u;

            return signBit | dm2q_encode_small_float(abs(value), 10u);
        }

        return floatBitsToUint(value);
    }

    if (numeric == 3u) return dm2q_encode_small_float(value, bits - 5u);

    return 0u;
}

void dm2q_deposit(inout uvec4 data, uint shift, uint bits, uint value)
{
    if (bits == 0u || shift >= 128u) return;

    uint mask = bits >= 32u ? 0xffffffffu : (1u << bits) - 1u;
    uint word = shift >> 5;
    uint within = shift & 31u;

    value &= mask;
    data[word] = (data[word] & ~(mask << within)) | (value << within);

    if (within + bits > 32u && word < 3u) data[word + 1u] = (data[word + 1u] & ~(mask >> (32u - within))) | (value >> (32u - within));
}

void dm2q_image_store(uint slot, bool typed, uint type, uint dims, uvec4 coords, uint components, uvec4 values)
{
    Dm2qImage image = dm2qImages[slot];

    if (image.valid == 0u) { s.status = 5u; return; }

    if (!typed)
    {
        uint bytes = dm2q_image_half(type) ? 2u : 4u;
        uint64_t limit = dm2q_image_limit(image);
        uint64_t first = uint64_t(image.startOffset) * uint64_t(image.bytes) + uint64_t(coords.x) * uint64_t(bytes);

        for (uint component = 0u; component < components && component < 4u; ++component)
        {
            uint64_t offset = first + uint64_t(component * bytes);

            if (offset + uint64_t(bytes) > limit) continue;

            if (!dm2q_image_write(image.surface, image.surface.address + offset, bytes, uvec4(values[component], 0u, 0u, 0u)))
            {
                s.status = 5u;
                return;
            }
        }

        return;
    }

    bool inside = false;
    uint64_t iova = dm2q_image_texel(image, coords, dims, inside);

    if (!inside) return;

    uvec4 data = uvec4(0u);
    bool floatType = type == 0u || type == 1u;
    uint shift = 0u;

    if (image.numeric >= 4u && !floatType)
    {
        uvec4 stored = values;

        if (image.components >= 3u)
        {
            for (uint component = 0u; component < 4u; ++component) stored[dm2q_swap_source(image.swap, component)] = values[component];
        }

        for (uint component = 0u; component < image.components && component < 4u; ++component)
        {
            uint bits = (image.packedBits >> (component * 8u)) & 0xffu;
            uint value = stored[component];

            if (bits < 32u)
            {
                uint range = (1u << bits) - 1u;

                if (image.numeric == 4u)
                {
                    value = min(value, range);
                }
                else
                {
                    int limit = int(range >> 1);

                    value = uint(clamp(int(value), -limit - 1, limit)) & range;
                }
            }

            dm2q_deposit(data, shift, bits, value);
            shift += bits;
        }
    }
    else
    {
        vec4 rgba;

        for (uint component = 0u; component < 4u; ++component)
        {
            if (type == 1u) rgba[component] = uintBitsToFloat(values[component]);
            else if (type == 0u) rgba[component] = dm2q_h2f(values[component] & 0xffffu);
            else rgba[component] = float(int(values[component]));
        }

        vec4 stored = rgba;

        if (image.components >= 3u)
        {
            for (uint component = 0u; component < 4u; ++component) stored[dm2q_swap_source(image.swap, component)] = rgba[component];
        }

        for (uint component = 0u; component < image.components && component < 4u; ++component)
        {
            uint bits = (image.packedBits >> (component * 8u)) & 0xffu;
            float value = image.alpha != 0u ? rgba[3] : stored[component];

            dm2q_deposit(data, shift, bits, dm2q_encode_component(image.numeric, value, bits));
            shift += bits;
        }
    }

    if (!dm2q_image_write(image.surface, iova, image.bytes, data)) s.status = 5u;
}

uint dm2q_image_atomic(uint slot, bool typed, uint type, uint dims, uvec4 coords, uint op, uint value, uint second)
{
    Dm2qImage image = dm2qImages[slot];

    if (image.valid == 0u) { s.status = 5u; return 0u; }

    uint64_t iova = uint64_t(0);
    bool inside = false;

    if (!typed)
    {
        uint64_t offset = uint64_t(image.startOffset) * uint64_t(image.bytes) + uint64_t(coords.x) * uint64_t(4);

        inside = offset + uint64_t(4) <= dm2q_image_limit(image);
        iova = image.surface.address + offset;
    }
    else
    {
        iova = dm2q_image_texel(image, coords, dims, inside);
    }

    if (!inside) return 0u;

    uint64_t address = dm2q_guest_address(image.surface.pageBase, image.surface.pageIndex, image.surface.pageCount, iova);

    if (address == uint64_t(0) || (uint(iova) & 3u) != 0u) { s.status = 5u; return 0u; }

    Dm2qWord word = Dm2qWord(address);
    Dm2qSignedWord signedWord = Dm2qSignedWord(address);
    bool signedType = type == 5u;

    switch (op)
    {
        case 0u: return atomicAdd(word.value, value);
        case 1u: return atomicAdd(word.value, 0u - value);
        case 2u: return atomicExchange(word.value, value);
        case 5u: return atomicCompSwap(word.value, value, second);
        case 6u:
            if (signedType) return uint(atomicMin(signedWord.value, int(value)));
            return atomicMin(word.value, value);
        case 7u:
            if (signedType) return uint(atomicMax(signedWord.value, int(value)));
            return atomicMax(word.value, value);
        case 8u: return atomicAnd(word.value, value);
        case 9u: return atomicOr(word.value, value);
        default: return atomicXor(word.value, value);
    }
}
)GLSL";

static const char* const SETUP_KERNEL = R"GLSL(
struct Dm2qSetupParams
{
    uint primitive;
    uint primitives;
    uint instances;
    uint unique;
    uint outputWords;
    uint locationCount;
    uint planeStride;
    uint provokingLast;
    uint cull;
    uint polygonOffset;
    uint positionWord[4];
    float viewport[6];
    float offsetScale;
    float offsetUnits;
    float offsetClamp;
    float depthMaximum;
    float wEpsilon;
    float windowLimit;
    float subpixelScale;
    uint identitySlots;
    uint nearClip;
};

struct Dm2qSetupTable
{
    uint locationWord[128];
    uint interpMode[128];
};

struct Dm2qClipVertex
{
    vec4 clip;
    vec3 weights;
};

layout(local_size_x = 64) in;
layout(std430, set = 0, binding = 0) readonly buffer Dm2qParams { Dm2qSetupParams params; };
layout(std430, set = 0, binding = 6) readonly buffer Dm2qVertexOut { float dm2qOutputs[]; };
layout(std430, set = 0, binding = 8) writeonly buffer Dm2qPlanes { uint dm2qPlanes[]; };
layout(std430, set = 0, binding = 9) writeonly buffer Dm2qCorners { vec4 dm2qCorners[]; };
layout(std430, set = 0, binding = 10) writeonly buffer Dm2qEntries { uint dm2qEntries[]; };
layout(std430, set = 0, binding = 12) readonly buffer Dm2qSlots { uint dm2qSlots[]; };
layout(std430, set = 0, binding = 13) readonly buffer Dm2qTable { Dm2qSetupTable table; };

float dm2q_setup_word(uint point, uint word) { return word == 0xffffffffu ? 0.0f : dm2qOutputs[point * params.outputWords + word]; }

float dm2q_setup_value(uint vertices[3], vec3 weights, uint word)
{
    float a = dm2q_setup_word(vertices[0], word);
    float b = dm2q_setup_word(vertices[1], word);
    float c = dm2q_setup_word(vertices[2], word);

    return a * weights.x + b * weights.y + c * weights.z;
}

float dm2q_clip_distance(uint plane, vec4 clip)
{
    if (plane == DM2Q_CLIP_W) return clip.w - params.wEpsilon;
    if (params.nearClip == DM2Q_NEAR_CLIP_NEGATIVE_W) return clip.z + clip.w;
    if (params.nearClip == DM2Q_NEAR_CLIP_ZERO) return clip.z;

    return 0.0f;
}

bool dm2q_clip_inside(vec4 clip) { return dm2q_clip_distance(DM2Q_CLIP_NEAR, clip) >= 0.0f && dm2q_clip_distance(DM2Q_CLIP_W, clip) >= 0.0f; }

Dm2qClipVertex dm2q_clip_cut(uint plane, Dm2qClipVertex inside, Dm2qClipVertex outside)
{
    float start = dm2q_clip_distance(plane, inside.clip);
    float t = start / (start - dm2q_clip_distance(plane, outside.clip));
    Dm2qClipVertex cut;

    cut.clip = inside.clip + (outside.clip - inside.clip) * t;
    cut.weights = inside.weights + (outside.weights - inside.weights) * t;

    if (plane == DM2Q_CLIP_W) cut.clip.w = max(params.wEpsilon, cut.clip.w);
    else cut.clip.z = params.nearClip == DM2Q_NEAR_CLIP_ZERO ? 0.0f : -cut.clip.w;

    return cut;
}

uint dm2q_clip_polygon(uint plane, inout Dm2qClipVertex polygon[DM2Q_CLIP_POLYGON_LIMIT], uint count)
{
    Dm2qClipVertex clipped[DM2Q_CLIP_POLYGON_LIMIT];
    uint written = 0u;

    for (uint index = 0u; index < count; ++index)
    {
        Dm2qClipVertex current = polygon[index];
        Dm2qClipVertex next = polygon[(index + 1u) % count];
        bool currentInside = dm2q_clip_distance(plane, current.clip) >= 0.0f;
        bool nextInside = dm2q_clip_distance(plane, next.clip) >= 0.0f;

        if (currentInside && written < DM2Q_CLIP_POLYGON_LIMIT) clipped[written++] = current;

        if (currentInside != nextInside && written < DM2Q_CLIP_POLYGON_LIMIT)
        {
            if (currentInside) clipped[written++] = dm2q_clip_cut(plane, current, next);
            else clipped[written++] = dm2q_clip_cut(plane, next, current);
        }
    }

    for (uint index = 0u; index < written; ++index) polygon[index] = clipped[index];

    return written;
}

int64_t dm2q_setup_round(float value) { return int64_t(value >= 0.0f ? floor(value + 0.5f) : -floor(-value + 0.5f)); }

// MSL max(-limit, min(limit, NaN)) yields limit.
float dm2q_window_clamp(float value) { return (floatBitsToUint(value) & 0x7fffffffu) > 0x7f800000u ? params.windowLimit : max(-params.windowLimit, min(params.windowLimit, value)); }

void dm2q_setup_degenerate(uint slot)
{
    for (uint corner = 0u; corner < 3u; ++corner) dm2qCorners[slot * 3u + corner] = vec4(0.0f, 0.0f, 0.0f, 1.0f);
    for (uint word = 0u; word < 16u; ++word) dm2qEntries[slot * 16u + word] = 0u;
}

void dm2q_setup_emit(uint vertices[3], Dm2qClipVertex corners[3], uint slot)
{
    vec3 window[3];
    int64_t vx[3];
    int64_t vy[3];

    for (uint index = 0u; index < 3u; ++index)
    {
        vec4 value = corners[index].clip;
        float x = value.x / value.w;
        float y = value.y / value.w;
        float z = value.z / value.w;

        window[index].x = dm2q_window_clamp(x * params.viewport[1] + params.viewport[0]);
        window[index].y = dm2q_window_clamp(y * params.viewport[3] + params.viewport[2]);
        window[index].z = z * params.viewport[5] + params.viewport[4];
        vx[index] = dm2q_setup_round(window[index].x * params.subpixelScale);
        vy[index] = dm2q_setup_round(window[index].y * params.subpixelScale);
    }

    int64_t area2 = (vx[1] - vx[0]) * (vy[2] - vy[0]) - (vy[1] - vy[0]) * (vx[2] - vx[0]);
    bool frontClockwise = (params.cull & 4u) != 0u;
    bool alwaysFront = (params.cull & 8u) != 0u;
    bool backFacing = (area2 > int64_t(0)) != frontClockwise;

    if (!alwaysFront && (params.cull & 3u) != 0u && area2 != int64_t(0))
    {
        bool culled = backFacing ? (params.cull & 2u) != 0u : (params.cull & 1u) != 0u;

        if (culled)
        {
            dm2q_setup_degenerate(slot);
            return;
        }
    }

    float bias = 0.0f;

    if (params.polygonOffset != 0u)
    {
        float ex1 = window[1].x - window[0].x;
        float ey1 = window[1].y - window[0].y;
        float ex2 = window[2].x - window[0].x;
        float ey2 = window[2].y - window[0].y;
        float ez1 = window[1].z - window[0].z;
        float ez2 = window[2].z - window[0].z;
        float determinant = ex1 * ey2 - ex2 * ey1;
        float slope = 0.0f;

        if (determinant != 0.0f)
        {
            float dzdx = (ez1 * ey2 - ez2 * ey1) / determinant;
            float dzdy = (ex1 * ez2 - ex2 * ez1) / determinant;

            slope = max(abs(dzdx), abs(dzdy));
        }

        float unit = params.depthMaximum != 0.0f ? 1.0f / (params.depthMaximum + 1.0f) : 0.0f;

        if (params.depthMaximum == 0.0f)
        {
            float largest = max(abs(window[0].z), max(abs(window[1].z), abs(window[2].z)));
            int exponent = 0;

            frexp(largest, exponent);
            unit = ldexp(1.0f, exponent - 24);
        }

        bias = params.offsetScale * slope + params.offsetUnits * unit;

        if (params.offsetClamp > 0.0f) bias = min(bias, params.offsetClamp);
        if (params.offsetClamp < 0.0f) bias = max(bias, params.offsetClamp);
    }

    uint count = max(params.locationCount, 1u);
    uint provoking = params.provokingLast != 0u ? 2u : 0u;

    for (uint location = 0u; location < count && location < 128u; ++location)
    {
        uint mode = table.interpMode[location];
        uint word = table.locationWord[location];
        uint plane = slot * params.planeStride + location * 3u;

        if (mode == 0u)
        {
            float a = dm2q_setup_value(vertices, corners[0].weights, word);
            float b = dm2q_setup_value(vertices, corners[1].weights, word);
            float c = dm2q_setup_value(vertices, corners[2].weights, word);

            dm2qPlanes[plane] = floatBitsToUint(a);
            dm2qPlanes[plane + 1u] = floatBitsToUint(b - a);
            dm2qPlanes[plane + 2u] = floatBitsToUint(c - a);
        }
        else
        {
            uint constant = mode == 3u ? floatBitsToUint(1.0f) : 0u;

            if (mode == 1u) constant = floatBitsToUint(dm2q_setup_word(vertices[provoking], word));

            dm2qPlanes[plane] = constant;
            dm2qPlanes[plane + 1u] = 0u;
            dm2qPlanes[plane + 2u] = 0u;
        }
    }

    float z[3];

    for (uint index = 0u; index < 3u; ++index)
    {
        float w = corners[index].clip.w;

        dm2qCorners[slot * 3u + index] = vec4(window[index], w);
        z[index] = window[index].z + bias;
        dm2qEntries[slot * 16u + index] = uint(int(vx[index]));
        dm2qEntries[slot * 16u + 3u + index] = uint(int(vy[index]));
        dm2qEntries[slot * 16u + 6u + index] = floatBitsToUint(1.0f / w);
        dm2qEntries[slot * 16u + 9u + index] = floatBitsToUint(z[index]);
    }

    float divisor = area2 != int64_t(0) ? float(area2) : 1.0f;

    dm2qEntries[slot * 16u + 12u] = !alwaysFront && backFacing ? 1u : 0u;
    dm2qEntries[slot * 16u + 13u] = floatBitsToUint(z[0]);
    dm2qEntries[slot * 16u + 14u] = floatBitsToUint((z[1] - z[0]) / divisor);
    dm2qEntries[slot * 16u + 15u] = floatBitsToUint((z[2] - z[0]) / divisor);
}

void main()
{
    uint primitive = gl_GlobalInvocationID.x;

    if (primitive >= params.primitives * params.instances) return;

    uint instance = primitive / params.primitives;
    uint local = primitive % params.primitives;
    uint indices[3];

    if (params.primitive == 0u)
    {
        indices[0] = local * 3u;
        indices[1] = local * 3u + 1u;
        indices[2] = local * 3u + 2u;
    }
    else if (params.primitive == 1u)
    {
        indices[0] = (local & 1u) != 0u ? local + 1u : local;
        indices[1] = (local & 1u) != 0u ? local : local + 1u;
        indices[2] = local + 2u;
    }
    else
    {
        indices[0] = 0u;
        indices[1] = local + 1u;
        indices[2] = local + 2u;
    }

    uint vertices[3];
    Dm2qClipVertex polygon[DM2Q_CLIP_POLYGON_LIMIT];

    for (uint index = 0u; index < 3u; ++index)
    {
        vertices[index] = instance * params.unique + (params.identitySlots != 0u ? indices[index] : dm2qSlots[indices[index]]);
        polygon[index].weights = vec3(index == 0u ? 1.0f : 0.0f, index == 1u ? 1.0f : 0.0f, index == 2u ? 1.0f : 0.0f);

        for (uint component = 0u; component < 4u; ++component)
        {
            polygon[index].clip[component] = dm2q_setup_word(vertices[index], params.positionWord[component]);
        }
    }

    uint first = primitive * DM2Q_SETUP_SLOTS;
    uint count = 3u;

    if (!dm2q_clip_inside(polygon[0].clip) || !dm2q_clip_inside(polygon[1].clip) || !dm2q_clip_inside(polygon[2].clip))
    {
        for (uint plane = DM2Q_CLIP_NEAR; plane <= DM2Q_CLIP_W && count >= 3u; ++plane) count = dm2q_clip_polygon(plane, polygon, count);
    }

    for (uint slot = 0u; slot < DM2Q_SETUP_SLOTS; ++slot)
    {
        if (slot + 3u > count)
        {
            dm2q_setup_degenerate(first + slot);
            continue;
        }

        Dm2qClipVertex corners[3] = Dm2qClipVertex[3](polygon[0], polygon[slot + 1u], polygon[slot + 2u]);

        dm2q_setup_emit(vertices, corners, first + slot);
    }
}
)GLSL";

static const char* const VERTEX_FETCH_RUNTIME = R"GLSL(
struct Dm2qVertexAttribute
{
    uint64_t base;
    uint64_t pageBase;
    uint pageIndex;
    uint pageCount;
    uint size;
    uint stride;
    uint offset;
    uint regid;
    uint mask;
    uint components;
    uint bits;
    uint numeric;
    uint isPacked;
    uint toFloat;
    uint swap;
    uint instanced;
    uint stepRate;
    uint reserved;
};

struct Dm2qVertexFetch
{
    uint64_t indexBase;
    uint64_t indexPageBase;
    uint indexPageIndex;
    uint indexPageCount;
    uint count;
    uint instances;
    uint indexed;
    uint indexBytes;
    uint indexOffset;
    uint instanceStart;
    uint vertexIdRegid;
    uint instanceIdRegid;
    uint attributeCount;
    uint reserved;
    Dm2qVertexAttribute attributes[32];
};

layout(std430, set = 0, binding = 5) readonly buffer Dm2qVertexIn { Dm2qVertexFetch fetch; };

uint dm2q_attribute_component(Dm2qVertexAttribute attrib, uvec4 data, uint component)
{
    uint bits = attrib.isPacked != 0u ? (component == 3u ? 2u : 10u) : attrib.bits;
    uint raw = dm2q_extract(data, component * (attrib.isPacked != 0u ? 10u : bits), bits);
    int signedRaw = bits >= 32u ? int(raw) : (int(raw << (32u - bits)) >> (32u - bits));
    float range = bits >= 32u ? 4294967295.0f : float((1u << bits) - 1u);
    float signedRange = bits >= 32u ? 2147483647.0f : float((1u << (bits - 1u)) - 1u);
    bool toFloat = attrib.toFloat != 0u;

    switch (attrib.numeric)
    {
        case 4u: return bits == 16u ? floatBitsToUint(dm2q_half_value(raw)) : raw;
        case 5u: return floatBitsToUint(float(int(raw)) / 65536.0f);
        case 0u: return toFloat ? floatBitsToUint(float(raw) / range) : raw;
        case 1u: return toFloat ? floatBitsToUint(max(float(signedRaw) / signedRange, -1.0f)) : uint(signedRaw);
        case 2u: return toFloat ? floatBitsToUint(float(raw)) : raw;
        case 3u: return toFloat ? floatBitsToUint(float(signedRaw)) : uint(signedRaw);
        default: return raw;
    }
}

void dm2q_fetch_vertex(uint position, uint instance, uint regidNone)
{
    const uint swaps[16] = uint[16](0u, 1u, 2u, 3u, 2u, 1u, 0u, 3u, 1u, 2u, 3u, 0u, 3u, 2u, 1u, 0u);
    uint index = position;

    if (fetch.indexed != 0u)
    {
        uvec4 raw = uvec4(0u);

        index = 0u;

        if (dm2q_guest_read(fetch.indexPageBase, fetch.indexPageIndex, fetch.indexPageCount,
                            fetch.indexBase + uint64_t(position) * uint64_t(fetch.indexBytes), fetch.indexBytes, raw))
        {
            index = raw.x;
        }
    }

    index += fetch.indexOffset;

    for (uint slot = 0u; slot < fetch.attributeCount && slot < 32u; ++slot)
    {
        Dm2qVertexAttribute attrib = fetch.attributes[slot];
        uint bytes = attrib.isPacked != 0u ? 4u : attrib.components * attrib.bits / 8u;
        uint element = attrib.instanced != 0u ? instance / max(attrib.stepRate, 1u) + fetch.instanceStart : index;
        uint64_t offset = uint64_t(element) * uint64_t(attrib.stride) + uint64_t(attrib.offset);
        uvec4 data = uvec4(0u);
        uint values[4] = uint[4](0u, 0u, 0u, attrib.toFloat != 0u ? floatBitsToUint(1.0f) : 1u);

        if (bytes <= 16u && offset + uint64_t(bytes) <= uint64_t(attrib.size))
        {
            dm2q_guest_read(attrib.pageBase, attrib.pageIndex, attrib.pageCount, attrib.base + offset, bytes, data);
        }

        for (uint component = 0u; component < attrib.components && component < 4u; ++component)
        {
            values[component] = dm2q_attribute_component(attrib, data, component);
        }

        for (uint component = 0u; component < 4u; ++component)
        {
            if (((attrib.mask >> component) & 1u) == 0u) continue;

            dm2q_write_full(attrib.regid + component, values[swaps[(attrib.swap & 3u) * 4u + component]]);
        }
    }

    if (fetch.vertexIdRegid != regidNone) dm2q_write_full(fetch.vertexIdRegid, index);
    if (fetch.instanceIdRegid != regidNone) dm2q_write_full(fetch.instanceIdRegid, instance);
}
)GLSL";

static std::string Count(U32 value)
{
    return std::to_string(value) + "u";
}

static std::string Define(const char* name, const std::string& value)
{
    return std::string("#define ") + name + " " + value + "\n";
}

static U32 RegisterSpan(U32 regid, U32 width, U32 none)
{
    if (regid == none || regid >= Ir3::SHARED_FIRST_COMPONENT) return 0u;

    return regid + width;
}

static std::string RegisterDefines(U32 full, bool merged)
{
    return Define("DM2Q_SAMPLING", "1") + Define("DM2Q_HIGH_REGS", "1") + Define("DM2Q_FULL_COUNT", Count(full)) +
           Define("DM2Q_HALF_COUNT", Count(merged ? 1u : Ir3::HALF_LIMIT)) + Define("DM2Q_MERGED_REGS", merged ? "1" : "0") +
           Define("DM2Q_BLOCK_LIMIT", Count(Ir3Msl::DEFAULT_BLOCK_LIMIT));
}

// Zeroes every register, exactly as the loops of dm2q_clear_registers() and dm2q_clear_shared() do. llvmpipe does not unroll
// loops this long, and one loop is enough to keep the whole register file in memory, for every lane of every pixel.
// Constant indices let it become plain values, so a register that the program never reads costs nothing.
static std::string ClearRegisters(U32 full, bool merged, bool shared, const GpuVulkanGlsl::Target& target)
{
    if (!target.straightLineClears) return std::string("    dm2q_clear_registers();\n") + (shared ? "    dm2q_clear_shared();\n" : "");

    std::string source;
    const auto clear = [&source](const char* name, U32 count)
    {
        for (U32 index = 0; index < count; ++index) source += std::string("    ") + name + "[" + Count(index) + "] = 0u;\n";
    };

    clear("dm2qFullRegs", full);
    clear("dm2qHighRegs", 32u);
    clear("dm2qHalfRegs", merged ? 1u : Ir3::HALF_LIMIT);

    if (shared)
    {
        clear("dm2qSharedFull", 32u);
        clear("dm2qSharedHalf", 64u);
    }

    return source;
}

static std::string WriteFull(U32 regid, const std::string& value)
{
    return "    dm2q_write_full(" + Count(regid) + ", " + value + ");\n";
}

const char* GpuVulkanGlsl::CommonRuntime()
{
    return COMMON_RUNTIME;
}

std::string GpuVulkanGlsl::CopyKernelSource()
{
    return std::string(VERSION) + COMMON_RUNTIME + COPY_KERNEL;
}

// The same kernel, but it takes the rows of the source rectangle bottom up. Empty, which does not compile, if the row is computed elsewhere.
std::string GpuVulkanGlsl::FlippedCopyKernelSource()
{
    const std::string upright = "uint sourceRow = params.sourceY + position.y;";
    std::string source = CopyKernelSource();
    const std::size_t at = source.find(upright);

    if (at == std::string::npos) return std::string();

    return source.replace(at, upright.size(), "uint sourceRow = params.sourceY + (params.height - 1u - position.y);");
}

std::string GpuVulkanGlsl::FillKernelSource()
{
    return std::string(VERSION) + COMMON_RUNTIME + FILL_KERNEL;
}

std::string GpuVulkanGlsl::SetupKernelSource()
{
    return std::string(VERSION) + Define("DM2Q_SETUP_SLOTS", Count(GpuMetalMsl::SETUP_SLOTS_PER_PRIMITIVE)) +
           Define("DM2Q_CLIP_POLYGON_LIMIT", "6u") + Define("DM2Q_CLIP_NEAR", "0u") + Define("DM2Q_CLIP_W", "1u") +
           Define("DM2Q_NEAR_CLIP_NEGATIVE_W", Count(GpuDraw::NEAR_CLIP_NEGATIVE_W)) +
           Define("DM2Q_NEAR_CLIP_ZERO", Count(GpuDraw::NEAR_CLIP_ZERO)) + SETUP_KERNEL;
}

std::string GpuVulkanGlsl::VertexShaderSource()
{
    return std::string("#version 460\n") + VERTEX_SHADER;
}

std::string GpuVulkanGlsl::VertexKernelSource(const Ir3Msl::Output& ir3Glsl, const GpuMetalMsl::ComputeLayout& layout, const char* ir3Runtime,
                                              const Target& target)
{
    return layout.vertex != 0u ? ComputeKernelSource(ir3Glsl, layout, ir3Runtime, target) : std::string();
}

std::string GpuVulkanGlsl::ComputeKernelSource(const Ir3Msl::Output& ir3Glsl, const GpuMetalMsl::ComputeLayout& layout, const char* ir3Runtime,
                                              const Target& target)
{
    U32 full = std::max(ir3Glsl.privateComponents, 1u);

    full = std::max(full, RegisterSpan(layout.localRegid, 3u, layout.regidNone));
    full = std::max(full, RegisterSpan(layout.workgroupRegid, 3u, layout.regidNone));
    full = std::max(full, RegisterSpan(layout.sizeRegid, 3u, layout.regidNone));
    full = std::max(full, RegisterSpan(layout.offsetRegid, 3u, layout.regidNone));
    full = std::max(full, RegisterSpan(layout.linearRegid, 1u, layout.regidNone));
    full = std::min(full, Ir3::SHARED_FIRST_COMPONENT);

    const U32 local[3] = { std::max(layout.local[0], 1u), std::max(layout.local[1], 1u), std::max(layout.local[2], 1u) };
    const U32 threads = local[0] * local[1] * local[2];
    const U32 waves = (threads + GpuMetalMsl::WAVE_LANES - 1u) / GpuMetalMsl::WAVE_LANES;
    const U32 localWords = (layout.localBytes + 3u) / 4u + 1u; // one spare word for unaligned loads at the end
    std::string source = std::string(VERSION) + SUBGROUP_EXTENSIONS;

    source += Define("DM2Q_COMPUTE", "1") + Define("DM2Q_HAS_NATIVE", "1") + Define("DM2Q_NATIVE_ONLY", "false") +
              Define("DM2Q_WORD_ACCESS", "coherent") + RegisterDefines(full, ir3Glsl.mergedRegs);

    if (ir3Glsl.simdWaves) source += Define("DM2Q_PRIVATE_SHARED", "1");

    source += "layout(local_size_x = " + std::to_string(local[0]) + ", local_size_y = " + std::to_string(local[1]) +
              ", local_size_z = " + std::to_string(local[2]) + ") in;\n";
    source += COMMON_RUNTIME;
    source += DRAW_TYPES;
    source += IMAGE_TYPES;
    source += "shared uint dm2qLocalMem[" + Count(localWords) + "];\n#define DM2Q_LOCAL(i) dm2qLocalMem[i]\n";

    if (ir3Glsl.simdWaves)
    {
        source += PRIVATE_SHARED;
    }
    else
    {
        source += "shared uint dm2qExchange[" + Count(threads) + "];\n#define DM2Q_EXCHANGE(i) dm2qExchange[i]\n";
        source += "shared uint dm2qBallots[" + Count(waves * 4u) + "];\n#define DM2Q_BALLOT(i) dm2qBallots[i]\n";
        source += "shared uint dm2qSchedule[1];\n#define DM2Q_SCHEDULE(i) dm2qSchedule[i]\n";
        source += "shared uint dm2qFailure[1];\n#define DM2Q_FAILURE(i) dm2qFailure[i]\n";
        source += "shared uint dm2qSharedFull[" + Count(waves * 32u) + "];\n";
        source += "shared uint dm2qSharedHalf[" + Count(waves * 64u) + "];\n";
        source += "#define DM2Q_SHARED_FULL(i) dm2qSharedFull[(gl_LocalInvocationIndex >> 6) * 32u + (i)]\n";
        source += "#define DM2Q_SHARED_HALF(i) dm2qSharedHalf[(gl_LocalInvocationIndex >> 6) * 64u + (i)]\n";
    }

    if (layout.vertex == GpuMetalMsl::VERTEX_CPU_INPUTS)
    {
        source += "layout(std430, set = 0, binding = 5) readonly buffer Dm2qVertexIn { uint vertexIn[]; };\n";
    }

    if (layout.vertex != 0u)
    {
        source += "layout(std430, set = 0, binding = 6) writeonly buffer Dm2qVertexOut { uint vertexOut[]; };\n";
        source += "layout(std430, set = 0, binding = 7) readonly buffer Dm2qVertexIo { uint vertexIo[]; };\n";
    }

    source += ir3Runtime;
    source += SAMPLING_RUNTIME;
    source += COMPUTE_RUNTIME;

    if (layout.vertex == GpuMetalMsl::VERTEX_GPU_FETCH) source += VERTEX_FETCH_RUNTIME;

    source += "\nvoid main() [[subgroup_uniform_control_flow]]\n{\n";
    source += "    uint localIndex = gl_LocalInvocationIndex;\n";
    source += "    uint waveBase = localIndex & ~63u;\n";
    source += ClearRegisters(full, ir3Glsl.mergedRegs, ir3Glsl.simdWaves, target);

    if (!ir3Glsl.simdWaves)
    {
        source += "    if (localIndex == waveBase) { for (uint k = 0u; k < 32u; ++k) DM2Q_SHARED_FULL(k) = 0u; for (uint k = 0u; k < 64u; ++k) DM2Q_SHARED_HALF(k) = 0u; }\n";
        source += "    if (localIndex == 0u) { for (uint k = 0u; k < " + Count(waves * 4u) +
                  "; ++k) dm2qBallots[k] = 0u; dm2qSchedule[0] = 0xffffffffu; dm2qFailure[0] = 0u; }\n";
        source += "    dm2qExchange[localIndex] = 0u;\n";
    }

    source += "    for (uint i = localIndex; i < " + Count(localWords) + "; i += " + Count(threads) + ") dm2qLocalMem[i] = 0u;\n";
    source += "    memoryBarrierShared();\n    barrier();\n";
    source += "    dm2q_reset(localIndex - waveBase, min(64u, " + Count(threads) + " - waveBase));\n";
    source += "    s.localSize = " + Count(layout.localBytes) + "; s.localIndex = localIndex; s.waveBase = waveBase;\n";

    static const char* const AXES[3] = { ".x", ".y", ".z" };

    for (U32 axis = 0; axis < 3u; ++axis)
    {
        const std::string group = std::string("gl_WorkGroupID") + AXES[axis];

        if (layout.localRegid != layout.regidNone) source += WriteFull(layout.localRegid + axis, std::string("gl_LocalInvocationID") + AXES[axis]);
        if (layout.workgroupRegid != layout.regidNone) source += WriteFull(layout.workgroupRegid + axis, group);
        if (layout.sizeRegid != layout.regidNone) source += WriteFull(layout.sizeRegid + axis, Count(layout.local[axis]));
        if (layout.offsetRegid != layout.regidNone) source += WriteFull(layout.offsetRegid + axis, group + " * " + Count(layout.local[axis]));
    }

    if (layout.linearRegid != layout.regidNone) source += WriteFull(layout.linearRegid, "localIndex");

    const std::string header = Count(GpuMetalMsl::VERTEX_IO_HEADER);

    if (layout.vertex != 0u) source += "    uint vertexIndex = gl_WorkGroupID.x * " + Count(threads) + " + localIndex;\n";

    if (layout.vertex == GpuMetalMsl::VERTEX_CPU_INPUTS)
    {
        source += "    if (vertexIndex >= vertexIo[2]) return;\n";
        source += "    for (uint k = 0u; k < vertexIo[0]; ++k) dm2q_write_full(vertexIo[" + header + " + k], vertexIn[vertexIndex * vertexIo[0] + k]);\n";
    }
    else if (layout.vertex == GpuMetalMsl::VERTEX_GPU_FETCH)
    {
        source += "    if (fetch.count == 0u || vertexIndex >= fetch.count * fetch.instances) return;\n";
        source += "    dm2q_fetch_vertex(vertexIndex % fetch.count, vertexIndex / fetch.count, " + Count(layout.regidNone) + ");\n";
    }

    source += "    uint tpc = 0u;\n    uint tstate = 0u;\n";
    source += ir3Glsl.source;

    if (layout.vertex != 0u)
    {
        source += "    for (uint k = 0u; k < vertexIo[1]; ++k) vertexOut[vertexIndex * vertexIo[1] + k] = dm2q_read_full(vertexIo[" + header +
                  " + vertexIo[0] + k]);\n";
    }

    source += "}\n";

    return source;
}

std::string GpuVulkanGlsl::PrepassKernelSource(const Ir3Msl::Output& ir3Glsl, const char* ir3Runtime, const Target& target)
{
    std::string source = std::string(VERSION) + SUBGROUP_EXTENSIONS;

    source += Define("DM2Q_NATIVE_ONLY", "false") + RegisterDefines(std::max(ir3Glsl.privateComponents, 1u), ir3Glsl.mergedRegs);
    source += "layout(local_size_x = 1) in;\n";
    source += COMMON_RUNTIME;
    source += DRAW_TYPES;
    source += "shared uint dm2qSharedFull[32];\nshared uint dm2qSharedHalf[64];\nshared uint dm2qLanePc[" + Count(Ir3::MAX_LANES) + "];\n";
    source += "#define DM2Q_SHARED_FULL(i) dm2qSharedFull[i]\n#define DM2Q_SHARED_HALF(i) dm2qSharedHalf[i]\n#define DM2Q_LANE_PC(i) dm2qLanePc[i]\n";
    source += ir3Runtime;
    source += SAMPLING_RUNTIME;
    source += "\nvoid main() [[subgroup_uniform_control_flow]]\n{\n";
    source += ClearRegisters(std::max(ir3Glsl.privateComponents, 1u), ir3Glsl.mergedRegs, false, target);
    source += "    for (uint k = 0u; k < 32u; ++k) dm2qSharedFull[k] = 0u;\n";
    source += "    for (uint k = 0u; k < 64u; ++k) dm2qSharedHalf[k] = 0u;\n";
    source += "    dm2q_reset(gl_LocalInvocationIndex, 1u);\n";
    source += "    uint tpc = 0u;\n    uint tstate = 0u;\n";
    source += "    memoryBarrierShared();\n    barrier();\n";
    source += ir3Glsl.source;
    source += "}\n";

    return source;
}

static std::string OutputRead(const GpuMetalMsl::FragmentLayout& layout, U32 target)
{
    const std::string read =
        "dm2q_output(" + Count(target) + ", " + Count(layout.outputRegid[target]) + ", " + (layout.outputHalf[target] != 0u ? "true" : "false") + ")";

    return layout.outputUnorm[target] != 0u ? "dm2q_unorm(" + read + ")" : read;
}

std::string GpuVulkanGlsl::FragmentShaderSource(const Ir3Msl::Output& ir3Glsl, U32 outputMask, bool dualSource,
                                                const GpuMetalMsl::FragmentLayout& layout, const char* ir3Runtime, bool gmemTests,
                                                const Target& target)
{
    const bool merged = ir3Glsl.mergedRegs;
    U32 full = std::max(ir3Glsl.privateComponents, 1u);

    for (U32 kind = 0; kind < 6u; ++kind) full = std::max(full, RegisterSpan(layout.ij[kind], 2u, layout.regidNone));

    full = std::max(full, RegisterSpan(layout.fragCoordRegid, 2u, layout.regidNone));
    full = std::max(full, RegisterSpan(layout.fragDepthRegid, 2u, layout.regidNone));
    full = std::max(full, RegisterSpan(layout.depthOutputRegid, 1u, layout.regidNone));

    if (layout.faceRegid != layout.regidNone && merged) full = std::max(full, RegisterSpan(layout.faceRegid / 2u, 1u, layout.regidNone));

    for (U32 prefetch = 0; prefetch < layout.prefetchCount && prefetch < GpuMetalMsl::PREFETCH_SLOTS; ++prefetch)
    {
        const U32 destination = layout.prefetchDestination[prefetch];

        full = std::max(full, RegisterSpan(layout.prefetchHalf[prefetch] != 0u ? destination / 2u : destination, 4u, layout.regidNone));
    }

    for (U32 target = 0; target < GpuMetalMsl::OUTPUT_SLOTS; ++target)
    {
        if (((outputMask >> target) & 1u) == 0u && !(dualSource && target == 1u)) continue;

        const U32 regid = layout.outputRegid[target];

        full = std::max(full, RegisterSpan(layout.outputHalf[target] != 0u ? regid / 2u : regid, 4u, layout.regidNone));
    }

    full = std::min(full, Ir3::SHARED_FIRST_COMPONENT);

    std::string source = std::string(VERSION) + SUBGROUP_EXTENSIONS + "#extension GL_EXT_demote_to_helper_invocation : require\n";

    if (gmemTests) source += "#extension GL_ARB_fragment_shader_interlock : require\n";

    source += Define("DM2Q_FRAGMENT", "1") + Define("DM2Q_HAS_NATIVE", "1") + Define("DM2Q_NATIVE_ONLY", "dm2q_all_native");

    if (layout.constsReadOnly != 0u) source += Define("DM2Q_CONSTS_READONLY", "1");

    source += RegisterDefines(full, merged);
    source += "layout(constant_id = 0) const bool dm2q_all_native = false;\n";

    if (gmemTests) source += "layout(pixel_interlock_ordered) in;\n";

    source += "layout(location = 0) flat in uint dm2qSample;\n";

    for (U32 target = 0; target < GpuMetalMsl::OUTPUT_SLOTS; ++target)
    {
        if (((outputMask >> target) & 1u) == 0u) continue;

        source += "layout(location = " + std::to_string(target) + (dualSource && target == 0u ? ", index = 0" : "") + ") out vec4 dm2qColor" +
                  std::to_string(target) + ";\n";
    }

    if (dualSource) source += "layout(location = 0, index = 1) out vec4 dm2qSecondary;\n";

    source += COMMON_RUNTIME;
    source += DRAW_TYPES;
    source += PRIVATE_SHARED;
    source += "layout(std430, set = 0, binding = 8) readonly buffer Dm2qPlanes { uint dm2qPlanes[]; };\n";
    source += "uint dm2qVaryingBase = 0u;\n#define DM2Q_VARYING(i) dm2qPlanes[dm2qVaryingBase + (i)]\n";
    source += ir3Runtime;

    if (!target.fixedSubgroup) source += HALF_CPU_RUNTIME;

    source += SAMPLING_RUNTIME;
    source += FRAGMENT_RUNTIME;

    if (!target.fixedSubgroup) source += FRAGMENT_CPU_RUNTIME;
    if (gmemTests) source += GMEM_RUNTIME;

    source += "\nvoid main() [[subgroup_uniform_control_flow]]\n{\n";
    source += ClearRegisters(full, merged, true, target);
    source += target.fixedSubgroup ? "    dm2q_reset(gl_SubgroupInvocationID, 32u);\n" : "    dm2q_reset(gl_SubgroupInvocationID, gl_SubgroupSize);\n";
    // A Lavapipe subgroup lies in one triangle. Saying so turns every read of the triangle and its planes into one load for all lanes.
    source += target.fixedSubgroup ? "    dm2qVaryingBase = uint(gl_PrimitiveID) * face.planeStride;\n"
                                   : "    uint dm2qPrimitive = subgroupBroadcastFirst(uint(gl_PrimitiveID));\n    dm2qVaryingBase = dm2qPrimitive * face.planeStride;\n";
    source += "    uint gmemX = uint(floor(gl_FragCoord.x));\n";
    source += "    int pixelY = int(floor(gl_FragCoord.y));\n";
    source += "    bool discarded = face.samples > 1u && gmemX % face.samples != dm2qSample;\n";
    source += "    if (discarded) demote;\n";
    source += "    int pixelX = int(gmemX / face.samples);\n";

    if (target.fixedSubgroup)
    {
        source += "    Dm2qTriangle triangle = dm2qTriangles[gl_PrimitiveID];\n";
        source += "    int64_t cx = int64_t(pixelX + face.offsetX) * int64_t(256) + int64_t(128);\n";
        source += "    int64_t cy = int64_t(pixelY + face.offsetY) * int64_t(256) + int64_t(128);\n";
        source += "    int64_t area = dm2q_edge(triangle.vx[0], triangle.vy[0], triangle.vx[1], triangle.vy[1], int64_t(triangle.vx[2]), int64_t(triangle.vy[2]));\n";
        source += "    float areaValue = area != int64_t(0) ? float(area) : 1.0f;\n";
        source += "    int64_t e0 = dm2q_edge(triangle.vx[1], triangle.vy[1], triangle.vx[2], triangle.vy[2], cx, cy);\n";
        source += "    int64_t e1 = dm2q_edge(triangle.vx[2], triangle.vy[2], triangle.vx[0], triangle.vy[0], cx, cy);\n";
        source += "    int64_t e2 = dm2q_edge(triangle.vx[0], triangle.vy[0], triangle.vx[1], triangle.vy[1], cx, cy);\n";
    }
    else
    {
        source += "    Dm2qTriangle triangle = dm2qTriangles[dm2qPrimitive];\n";
        source += "    int cx = (pixelX + face.offsetX) * 256 + 128;\n";
        source += "    int cy = (pixelY + face.offsetY) * 256 + 128;\n";
        source += "    int64_t e0 = dm2q_edge_pixel(triangle.vx[1], triangle.vy[1], triangle.vx[2], triangle.vy[2], cx, cy);\n";
        source += "    int64_t e1 = dm2q_edge_pixel(triangle.vx[2], triangle.vy[2], triangle.vx[0], triangle.vy[0], cx, cy);\n";
        source += "    int64_t e2 = dm2q_edge_pixel(triangle.vx[0], triangle.vy[0], triangle.vx[1], triangle.vy[1], cx, cy);\n";
        source += "    int64_t area = e0 + e1 + e2;\n";
        source += "    float areaValue = area != int64_t(0) ? float(area) : 1.0f;\n";
    }

    source += "    float l0 = float(e0) / areaValue;\n";
    source += "    float li = float(e1) / areaValue;\n";
    source += "    float lj = float(e2) / areaValue;\n";
    source += "    float weight = l0 * triangle.inverseW[0] + li * triangle.inverseW[1] + lj * triangle.inverseW[2];\n";
    source += "    float pi = weight != 0.0f ? li * triangle.inverseW[1] / weight : li;\n";
    source += "    float pj = weight != 0.0f ? lj * triangle.inverseW[2] / weight : lj;\n";

    for (U32 kind = 0; kind < 6u; ++kind)
    {
        if (layout.ij[kind] == layout.regidNone) continue;

        const bool perspective = kind == 0u || kind == 2u || kind == 4u;

        source += WriteFull(layout.ij[kind], std::string("floatBitsToUint(") + (perspective ? "pi" : "li") + ")");
        source += WriteFull(layout.ij[kind] + 1u, std::string("floatBitsToUint(") + (perspective ? "pj" : "lj") + ")");
    }

    if (layout.fragCoordRegid != layout.regidNone)
    {
        const std::string fixed = " << " + Count(GpuDraw::FRAG_COORD_SUBPIXEL_SHIFT) + ") + " + Count(GpuDraw::FRAG_COORD_CENTER);

        source += WriteFull(layout.fragCoordRegid, "(uint(pixelX + face.offsetX)" + fixed);
        source += WriteFull(layout.fragCoordRegid + 1u, "(uint(pixelY + face.offsetY)" + fixed);
    }

    if (layout.faceRegid != layout.regidNone)
    {
        source += "    dm2q_write_half(" + Count(layout.faceRegid) + ", triangle.backFacing != 0u ? 0xffffu : 0u);\n";
    }

    if (layout.fragDepthRegid != layout.regidNone)
    {
        source += WriteFull(layout.fragDepthRegid, "floatBitsToUint(l0 * triangle.windowZ[0] + li * triangle.windowZ[1] + lj * triangle.windowZ[2])");
        source += WriteFull(layout.fragDepthRegid + 1u, "floatBitsToUint(weight)");
    }

    for (U32 prefetch = 0; prefetch < layout.prefetchCount && prefetch < GpuMetalMsl::PREFETCH_SLOTS; ++prefetch)
    {
        const std::string index = Count(prefetch);
        const auto plane = [&](U32 word) { return "uintBitsToFloat(DM2Q_VARYING(" + Count(layout.prefetchSource[prefetch] * 3u + word) + "))"; };

        source += "    {\n";
        source += "        float su = " + plane(0u) + " + pi * " + plane(1u) + " + pj * " + plane(2u) + ";\n";
        source += "        float sv = " + plane(3u) + " + pi * " + plane(4u) + " + pj * " + plane(5u) + ";\n";
        source += "        vec4 rgba = dm2q_sample3(face.prefetchTexture[" + index + "], face.prefetchSampler[" + index + "], su, sv, 0.0f, 0.0f, 0.0f);\n";

        for (U32 component = 0; component < 4u; ++component)
        {
            if (((layout.prefetchMask[prefetch] >> component) & 1u) == 0u) continue;

            const U32 destination = layout.prefetchDestination[prefetch] + component;
            const std::string value = "rgba[" + Count(component) + "]";

            if (layout.prefetchHalf[prefetch] != 0u) source += "        dm2q_write_half(" + Count(destination) + ", dm2q_f2h(" + value + ", 0u, false));\n";
            else source += WriteFull(destination, "floatBitsToUint(" + value + ")");
        }

        source += "    }\n";
    }

    const bool shaderDepth = layout.depthOutputRegid != layout.regidNone;

    if (gmemTests)
    {
        source += "    uint depthX = uint(int(gmemX) + (face.offsetX - face.depthOffsetX) * int(face.samples));\n";
        source += "    uint depthY = uint(pixelY + face.offsetY - face.depthOffsetY);\n";
        source += "    precise float fragmentZ = fma(float(e1), triangle.depthScale[1], fma(float(e2), triangle.depthScale[2], triangle.depthScale[0]));\n";
        source += "    bool back = triangle.backFacing != 0u && (face.stencilControl & 2u) != 0u;\n";
    }

    if (gmemTests && !shaderDepth)
    {
        // Metal orders raster_order_group memory from its first access, which is this early test, so the interlock starts here.
        source += "    beginInvocationInterlockARB();\n";
        source += "    {\n";
        source += "        uint earlyControl = back ? face.stencilControl >> 12 : face.stencilControl;\n";
        source += "        bool earlyStencil = face.stencilBytes != 0u;\n";
        source += "        bool earlyDepth = face.depthMode != 0u && (face.depthControl & 1u) != 0u;\n";
        source += "        bool keepFails = !earlyStencil || (((earlyControl >> 11) & 7u) == 0u && ((earlyControl >> 17) & 7u) == 0u);\n";
        source += "        bool rejected = false;\n";
        source += "        if (!discarded && keepFails && earlyStencil) rejected = !dm2q_stencil_test(dm2q_stencil_offset(depthX, depthY), back);\n";
        source += "        if (!discarded && !rejected && keepFails && earlyDepth) rejected = !dm2q_depth_test(dm2q_depth_offset(depthX, depthY), fragmentZ, false);\n";
        source += "        if (rejected) { discarded = true; demote; }\n";
        source += "    }\n";
    }

    source += "    uint tpc = 0u;\n    uint tstate = 0u;\n";
    source += ir3Glsl.source;
    source += "    bool killed = discarded || tstate == 2u || s.status != 0u;\n";
    source += "    if (killed) demote;\n";

    if (gmemTests)
    {
        if (shaderDepth) source += "    beginInvocationInterlockARB();\n";

        source += "    if (!killed && (face.depthMode != 0u || face.stencilBytes != 0u))\n    {\n";
        source += shaderDepth ? "        float z = uintBitsToFloat(dm2q_read_full(" + Count(layout.depthOutputRegid) + "));\n" : "        float z = fragmentZ;\n";
        source += "        bool hasStencil = face.stencilBytes != 0u;\n";
        source += "        uint stencilTexel = dm2q_stencil_offset(depthX, depthY);\n";
        source += "        bool stencilPassed = !hasStencil || dm2q_stencil_test(stencilTexel, back);\n";
        source += "        bool depthPassed = stencilPassed;\n";
        source += "        if (stencilPassed && face.depthMode != 0u) depthPassed = dm2q_depth_test(dm2q_depth_offset(depthX, depthY), z, true);\n";
        source += "        if (hasStencil) dm2q_stencil_update(stencilTexel, back, stencilPassed, depthPassed);\n";
        source += "        if (!depthPassed) demote;\n";
        source += "    }\n";
        source += "    endInvocationInterlockARB();\n";
    }

    for (U32 target = 0; target < GpuMetalMsl::OUTPUT_SLOTS; ++target)
    {
        if (((outputMask >> target) & 1u) != 0u) source += "    dm2qColor" + std::to_string(target) + " = " + OutputRead(layout, target) + ";\n";
    }

    if (dualSource) source += "    dm2qSecondary = " + OutputRead(layout, 1u) + ";\n";

    source += "}\n";

    return source;
}

static constexpr U32 SPIRV_MAGIC = 0x07230203u;
static constexpr std::size_t SPIRV_HEADER_WORDS = 5u;
static constexpr U32 SPIRV_OP_FUNCTION_END = 56u;
static constexpr U64 SPIRV_LIMIT_BYTES = 64ull * 1024ull * 1024ull;

// Bump when compiler options change; the key must cover everything that shapes the binary. ReachableSource is left out on purpose: a binary
// made with it and one made without it run the same code, so the caches that hosts already have stay valid.
static constexpr const char* SPIRV_CACHE_SCHEMA = "dm2q-spirv-1;vulkan1.3;spirv1.6;O0";

bool GpuVulkanGlsl::ValidSpirv(const std::vector<U32>& words)
{
    if (words.size() <= SPIRV_HEADER_WORDS || words[0] != SPIRV_MAGIC) return false;

    std::size_t at = SPIRV_HEADER_WORDS;
    U32 opcode = 0u;

    while (at < words.size())
    {
        const std::size_t length = words[at] >> 16;

        if (length == 0u || length > words.size() - at) return false;

        opcode = words[at] & 0xFFFFu;
        at += length;
    }

    return opcode == SPIRV_OP_FUNCTION_END;
}

std::string GpuVulkanGlsl::SpirvCacheKey(Stage stage, const std::string& source)
{
    const std::string prefix = std::string(SPIRV_CACHE_SCHEMA) + ";stage=" + std::to_string(static_cast<U32>(stage)) + "\n";
    Crypto::HashContext context;
    U8 digest[Crypto::MAX_DIGEST_BYTES] = {};

    if (!Crypto::HashInit(context, Crypto::Digest::Sha256)) return std::string();

    Crypto::HashUpdate(context, reinterpret_cast<const U8*>(prefix.data()), prefix.size());
    Crypto::HashUpdate(context, reinterpret_cast<const U8*>(source.data()), source.size());
    Crypto::HashFinal(context, digest);

    static const char* const HEX = "0123456789abcdef";
    std::string key;

    for (U32 index = 0; index < Crypto::SHA256_DIGEST_BYTES; ++index)
    {
        key += HEX[digest[index] >> 4];
        key += HEX[digest[index] & 15u];
    }

    return key;
}

namespace GpuVulkanGlsl
{
static bool Trusted(const struct stat& info)
{
    return (info.st_uid == ::geteuid() || info.st_uid == 0u) && (info.st_mode & (S_IWGRP | S_IWOTH)) == 0;
}

bool TrustedCacheFile(int file, struct stat& info)
{
    return ::fstat(file, &info) == 0 && S_ISREG(info.st_mode) && Trusted(info);
}

static std::string ValidateCacheDirectory()
{
    const char* configured = std::getenv(SPIRV_CACHE_ENV);
    const std::string path = configured && *configured ? configured : SPIRV_CACHE_DIR;
    if (path.front() != '/') return {};

    // Check each parent before creating children. Never follow symlinks or accept sticky shared directories.
    std::string directory = "/";
    struct stat info = {};
    if (::lstat("/", &info) != 0 || !Trusted(info)) return {};

    for (std::size_t start = 1u; start < path.size();)
    {
        const std::size_t end = path.find('/', start);
        const std::string component = path.substr(start, end - start);
        if (component == "..") return {};
        if (!component.empty() && component != ".")
        {
            if (directory.size() > 1u) directory += '/';
            directory += component;
            if (::mkdir(directory.c_str(), 0700) != 0 && errno != EEXIST) return {};
            if (::lstat(directory.c_str(), &info) != 0 || !S_ISDIR(info.st_mode) || !Trusted(info)) return {};
        }
        if (end == std::string::npos) break;
        start = end + 1u;
    }

    if (directory == "/" || ::access(directory.c_str(), W_OK | X_OK) != 0) return {};
    return directory;
}

// Share one decision across pipeline and SPIR-V caches, including standalone compiler users.
// An empty result permanently disables disk caching for this process.
const std::string& CacheDirectory()
{
    static const std::string directory = ValidateCacheDirectory();
    return directory;
}
}

static bool ValidCacheKey(const std::string& key)
{
    return key.size() == 64u && key.find_first_not_of("0123456789abcdef") == std::string::npos;
}

static bool Transfer(int file, void* data, std::size_t bytes, bool writing)
{
    U8* cursor = static_cast<U8*>(data);

    while (bytes != 0u)
    {
        const ssize_t moved = writing ? ::write(file, cursor, bytes) : ::read(file, cursor, bytes);

        if (moved < 0 && errno == EINTR) continue;
        if (moved <= 0) return false;

        cursor += moved;
        bytes -= static_cast<std::size_t>(moved);
    }

    return true;
}

bool GpuVulkanGlsl::LoadCachedSpirv(const std::string& key, std::vector<U32>& words)
{
    if (!ValidCacheKey(key) || CacheDirectory().empty()) return false;

    const int file = ::open((CacheDirectory() + "/" + key + ".spv").c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW);

    if (file < 0) return false;

    struct stat info = {};
    std::vector<U32> loaded;
    bool good = TrustedCacheFile(file, info) && info.st_size > 0 && info.st_size % 4 == 0 &&
                static_cast<U64>(info.st_size) <= SPIRV_LIMIT_BYTES;

    if (good)
    {
        loaded.resize(static_cast<std::size_t>(info.st_size) / 4u);
        good = Transfer(file, loaded.data(), loaded.size() * 4u, false) && ValidSpirv(loaded);
    }

    ::close(file);

    if (good) words = std::move(loaded);

    return good;
}

bool GpuVulkanGlsl::StoreCachedSpirv(const std::string& key, const std::vector<U32>& words)
{
    static std::atomic<U32> sequence{ 0u };

    if (!ValidCacheKey(key) || !ValidSpirv(words)) return false;

    const std::string& directory = CacheDirectory();
    if (directory.empty()) return false;

    // Unique per process and call; hosts in separate PID namespaces are covered by O_EXCL, where a collision only skips the store.
    const std::string target = directory + "/" + key + ".spv";
    const std::string temporary = directory + "/." + key + "." + std::to_string(::getpid()) + "." + std::to_string(sequence.fetch_add(1u)) + ".tmp";
    const int file = ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0644);

    if (file < 0) return false;

    struct stat info = {};
    bool good = TrustedCacheFile(file, info) && Transfer(file, const_cast<U32*>(words.data()), words.size() * 4u, true) && ::fsync(file) == 0;

    good = ::close(file) == 0 && good;
    good = good && ::rename(temporary.c_str(), target.c_str()) == 0;

    if (!good) ::unlink(temporary.c_str());

    return good;
}

static bool IdentifierStart(char byte)
{
    return (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') || byte == '_';
}

static bool IdentifierByte(char byte)
{
    return IdentifierStart(byte) || (byte >= '0' && byte <= '9');
}

// The text without comments, indentation and empty lines. A block comment becomes a space, and keeps its line breaks.
static std::string StripComments(const std::string& source)
{
    std::string text;
    bool lineStart = true;

    text.reserve(source.size());

    for (std::size_t at = 0; at < source.size();)
    {
        const char byte = source[at];
        const char next = at + 1u < source.size() ? source[at + 1u] : '\0';

        if (byte == '/' && next == '/')
        {
            at = std::min(source.find('\n', at), source.size());
            continue;
        }

        if (byte == '/' && next == '*')
        {
            const std::size_t close = source.find("*/", at + 2u);
            const std::size_t end = close == std::string::npos ? source.size() : close + 2u;

            text += ' ';
            for (; at < end; ++at) if (source[at] == '\n') text += '\n';
            continue;
        }

        ++at;

        if (byte == '\n')
        {
            if (!lineStart) text += '\n';
            lineStart = true;
            continue;
        }

        if (lineStart && (byte == ' ' || byte == '\t')) continue;

        lineStart = false;
        text += byte;
    }

    return text;
}

// A declaration at file scope, or a directive between two of them.
struct GlslPiece
{
    std::size_t begin;
    std::size_t end;
    std::string_view name; // of a function or a macro; everything else is kept
    bool function;
    bool kept;
};

// The end of the directive that starts at `at`, past its line break.
static std::size_t DirectiveEnd(std::string_view text, std::size_t at)
{
    const std::size_t end = text.find('\n', at);

    return end == std::string_view::npos ? text.size() : end + 1u;
}

static std::string_view NextWord(std::string_view text, std::size_t& at)
{
    while (at < text.size() && (text[at] == ' ' || text[at] == '\t' || text[at] == '\n')) ++at;

    const std::size_t begin = at;

    if (at < text.size() && IdentifierStart(text[at])) while (at < text.size() && IdentifierByte(text[at])) ++at;

    return text.substr(begin, at - begin);
}

// The name if the piece is `type name(...`, the only form of a function that is recognised.
static std::string_view FunctionName(std::string_view piece)
{
    std::size_t at = 0;

    if (NextWord(piece, at).empty()) return {};

    const std::string_view name = NextWord(piece, at);

    if (!NextWord(piece, at).empty() || at >= piece.size() || piece[at] != '(') return {};

    return name;
}

static bool SplitGlsl(std::string_view text, std::vector<GlslPiece>& pieces)
{
    std::size_t begin = std::string_view::npos;
    U32 braces = 0u;
    U32 parens = 0u;
    U32 conditions = 0u;     // open #if inside the current piece
    bool removable = true;   // no directive in the piece reaches beyond it
    bool lineStart = true;

    for (std::size_t at = 0; at < text.size();)
    {
        const char byte = text[at];

        if (byte == '#' && lineStart)
        {
            const std::size_t end = DirectiveEnd(text, at);
            std::size_t cursor = at + 1u;
            const std::string_view directive = NextWord(text, cursor);

            if (begin == std::string_view::npos)
            {
                const std::string_view name = directive == "define" ? NextWord(text, cursor) : std::string_view();

                pieces.push_back(GlslPiece{ at, end, name, false, true });
            }
            else if (directive == "if" || directive == "ifdef" || directive == "ifndef") ++conditions;
            else if (directive == "endif" && conditions != 0u) --conditions;
            else if ((directive != "else" && directive != "elif") || conditions == 0u) removable = false;

            at = end;
            continue;
        }

        if (byte == '\n') lineStart = true;
        else if (byte != ' ' && byte != '\t') lineStart = false;

        ++at;

        if (begin == std::string_view::npos)
        {
            if (byte == ' ' || byte == '\t' || byte == '\n') continue;

            begin = at - 1u;
            conditions = 0u;
            removable = true;
        }

        if (byte == '{') ++braces;
        if (byte == '(') ++parens;

        if (byte == '}' || byte == ')')
        {
            U32& depth = byte == '}' ? braces : parens;

            if (depth == 0u) return false;

            --depth;
        }

        if (braces != 0u || parens != 0u || (byte != ';' && byte != '}')) continue;

        const std::string_view name = FunctionName(text.substr(begin, at - begin));

        // The brace that ends a struct or a block is not the end of its declaration.
        if (byte == '}' && name.empty()) continue;

        const bool function = !name.empty() && removable && conditions == 0u;

        pieces.push_back(GlslPiece{ begin, at, name, function, !function });
        begin = std::string_view::npos;
    }

    return begin == std::string_view::npos && braces == 0u && parens == 0u;
}

std::string GpuVulkanGlsl::ReachableSource(const std::string& source)
{
    // Pasted tokens hide names, and a continued line hides where a directive ends.
    if (source.find("##") != std::string::npos || source.find('\\') != std::string::npos) return source;

    const std::string text = StripComments(source);
    const std::string_view view = text;
    std::vector<GlslPiece> pieces;

    if (!SplitGlsl(view, pieces)) return source;

    // Overloads, prototypes and the definitions in both branches of an #if share a name, and are kept or dropped together.
    std::unordered_map<std::string_view, std::vector<std::size_t>> named;
    std::vector<std::size_t> pending;
    bool entry = false;

    for (std::size_t index = 0; index < pieces.size(); ++index)
    {
        GlslPiece& piece = pieces[index];

        if (piece.name == "main")
        {
            piece.function = false;
            piece.kept = true;
            entry = true;
        }

        if (!piece.name.empty()) named[piece.name].push_back(index);

        // A macro counts when its name does. Whatever else is always kept can use a function too.
        if (piece.kept && (piece.name.empty() || piece.name == "main" || view[piece.begin] != '#')) pending.push_back(index);
    }

    if (!entry) return source;

    while (!pending.empty())
    {
        const GlslPiece piece = pieces[pending.back()];

        pending.pop_back();

        for (std::size_t at = piece.begin; at < piece.end;)
        {
            if (!IdentifierByte(view[at]))
            {
                ++at;
                continue;
            }

            const std::size_t begin = at;

            while (at < piece.end && IdentifierByte(view[at])) ++at;

            const auto found = named.find(view.substr(begin, at - begin));

            if (found == named.end()) continue;

            for (const std::size_t index : found->second)
            {
                pieces[index].kept = true;
                pending.push_back(index);
            }

            named.erase(found);
        }
    }

    std::string reachable;

    reachable.reserve(text.size());

    for (const GlslPiece& piece : pieces)
    {
        if (!piece.kept) continue;

        reachable.append(text, piece.begin, piece.end - piece.begin);
        if (reachable.back() != '\n') reachable += '\n';
    }

    return reachable;
}

#ifdef DM2Q_HAS_SHADERC
// One compiler for the whole process, and never destroyed: the last one to go frees glslang's tables of built-in functions, and building them
// again takes several times longer than a shader. It has no state of its own, so build threads share it.
static const shaderc::Compiler& SharedCompiler()
{
    static const shaderc::Compiler* const compiler = new shaderc::Compiler();

    return *compiler;
}

static shaderc::SpvCompilationResult RunCompiler(GpuVulkanGlsl::Stage stage, const std::string& source, const char* name)
{
    using GpuVulkanGlsl::Stage;

    const shaderc_shader_kind kind = stage == Stage::Compute ? shaderc_compute_shader
                                                             : (stage == Stage::Vertex ? shaderc_vertex_shader : shaderc_fragment_shader);
    shaderc::CompileOptions options;

    options.SetTargetEnvironment(shaderc_target_env_vulkan, shaderc_env_version_vulkan_1_3);
    options.SetTargetSpirv(shaderc_spirv_version_1_6);
    // spirv-opt costs ~1 s per draw shader and inlines it to ~2.7x the size; the driver optimizes on its own.
    options.SetOptimizationLevel(shaderc_optimization_level_zero);

    return SharedCompiler().CompileGlslToSpv(source.data(), source.size(), kind, name, options);
}
#endif

void GpuVulkanGlsl::WarmCompiler()
{
#ifdef DM2Q_HAS_SHADERC
    static_cast<void>(RunCompiler(Stage::Fragment, "#version 460\nvoid main() {}\n", "warm"));
#endif
}

bool GpuVulkanGlsl::TranslateSpirv(Stage stage, const std::string& source, const char* name, std::vector<U32>& words, std::string& error)
{
    const char* const label = name != nullptr ? name : "dm2q";

    error.clear();

#ifdef DM2Q_HAS_SHADERC
    shaderc::SpvCompilationResult result = RunCompiler(stage, ReachableSource(source), label);

    // The whole text has the last word, and its line numbers are the ones a reader can look up.
    if (result.GetCompilationStatus() != shaderc_compilation_status_success) result = RunCompiler(stage, source, label);

    if (result.GetCompilationStatus() != shaderc_compilation_status_success)
    {
        error = result.GetErrorMessage();

        return false;
    }

    words.assign(result.cbegin(), result.cend());

    return true;
#else
    static_cast<void>(stage);
    static_cast<void>(source);
    static_cast<void>(words);
    error = std::string(label) + ": not in the SPIR-V cache and built without DM2Q_HAS_SHADERC";

    return false;
#endif
}

bool GpuVulkanGlsl::CompileSpirv(Stage stage, const std::string& source, const char* name, std::vector<U32>& words, std::string& error)
{
    const std::string key = SpirvCacheKey(stage, source);

    error.clear();

    if (LoadCachedSpirv(key, words)) return true;
    if (!TranslateSpirv(stage, source, name, words, error)) return false;

    static_cast<void>(StoreCachedSpirv(key, words));

    return true;
}
