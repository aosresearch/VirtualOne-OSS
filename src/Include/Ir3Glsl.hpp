#pragma once

#include "Ir3Msl.hpp"

#include <string>

// IR3 -> GLSL 460 (Vulkan 1.3) translator. Port of Ir3Msl; the binding, option and output types are shared with it, so a
// caller switches back ends by switching namespaces.
//
// Module layout expected from the host:
//
//     Extensions()          #version 460 and every #extension the runtime needs (must be first)
//     DM2Q_* defines        see Defines()
//     storage               accessor macros below, or DM2Q_DEFAULT_STORAGE
//     Runtime()             file scope state `s`, register file, conversions, votes; contains no layout() of its own
//     host hooks            definitions for the functions Runtime() forward declares
//     void main()
//     {
//         dm2q_reset(lane, laneCount);          then the compute fields of `s`, registers, `uint tpc = 0u; uint tstate = 0u;`
//         output.source
//         tstate == 2u means killed; s.status != 0u means a runtime fault at s.failedPc
//     }
//
// GLSL has no pointers, so the MSL `thread Dm2qState& s` argument became a global and buffers became accessor macros:
//
//     DM2Q_FULL(i) DM2Q_HIGH(i) DM2Q_HREG(i)      private uint[DM2Q_FULL_COUNT], [32], [256 when unmerged]
//     DM2Q_SHARED_FULL(i) DM2Q_SHARED_HALF(i)     uint[32], [64]; private with DM2Q_PRIVATE_SHARED, else per-wave `shared`
//     DM2Q_CONST(i) DM2Q_PARAM(i)                 const file (coherent when writable) and the Ir3Msl::PARAM_* words
//     DM2Q_VARYING(i)                             optional, planes of the current primitive (3 words per component)
//     DM2Q_LOCAL(i)                               compute, `shared`, at least localBytes + 4 bytes
//     DM2Q_EXCHANGE(i)                            compute waves, `shared`, one word per thread
//     DM2Q_BALLOT(i) DM2Q_SCHEDULE(i) DM2Q_FAILURE(i)   compute waves, `shared`, 4 words per 64-lane wave, 1, 1
//     DM2Q_LANE_PC(i)                             kernel/prepass stage, `shared` uint[64]
//     DM2Q_PRIVATE(i) with DM2Q_PRIVATE_BYTES     optional, ldp/stp scratch, privateBytes + 4 bytes
//
// Stage defines: DM2Q_FRAGMENT, DM2Q_VERTEX, DM2Q_COMPUTE, or none for the barrier-stepped kernel (preamble prepass).
// When Output::simdWaves is true a compute module must define DM2Q_PRIVATE_SHARED.
//
// Optional hooks: DM2Q_GLOBAL_MEMORY (ldg/stg) and DM2Q_TEXTURE_QUERIES (getsize/getinfo/getlod/isaml/isamm). Without them
// those instructions still translate but set s.status = 5 when executed.
//
// Lanes: quad operations need lanes 4n..4n+3 of a subgroup to be a quad, and the simdWaves/fragment bodies rely on subgroup
// operations inside subgroup-uniform control flow (VK_KHR_shader_subgroup_uniform_control_flow makes that a guarantee).
// The compute wave path uses only shared memory and barriers and does not depend on the subgroup size or numbering, apart
// from quad operations.
namespace Ir3Glsl
{
    using Ir3Msl::Binding;
    using Ir3Msl::Bindings;
    using Ir3Msl::ImageBinding;
    using Ir3Msl::Options;
    using Ir3Msl::Output;
    using Ir3Msl::UboBinding;

    using Ir3Msl::AssignBindings;
    using Ir3Msl::FindBinding;
    using Ir3Msl::FindImage;
    using Ir3Msl::FindUbo;
    using Ir3Msl::IsImageOp;

    // Descriptors declared by DM2Q_DEFAULT_STORAGE, all std430 uint[] storage buffers in set 0. A host that supplies its own
    // accessor macros is free to number its descriptors differently.
    static constexpr Types::U32 DEFAULT_SET = 0u;
    static constexpr Types::U32 DEFAULT_BINDING_CONSTS = 0u;
    static constexpr Types::U32 DEFAULT_BINDING_PARAMS = 1u;
    static constexpr Types::U32 DEFAULT_BINDING_VARYINGS = 2u;

    enum class Stage : Types::U8
    {
        Kernel = 0,
        Fragment,
        Vertex,
        Compute
    };

    struct Shell
    {
        Stage stage;
        Types::U32 threads;
        Types::U32 localBytes;
        Types::U32 privateBytes;
        bool sampling;
        bool textureQueries;
        bool globalMemory;
        bool constsReadOnly;
        // Use packHalf2x16/unpackHalf2x16 instead of the bit-exact conversions. Faster, but rounding of ties and half
        // denormals is then up to the driver.
        bool nativeHalf;
    };

    const char* Extensions();
    const char* Runtime();
    // Reference hook definitions, enough to compile and validate any translated program. Not a guest-accurate sampler.
    const char* TestEnvironment();
    bool Translate(const Ir3::Program& program, const Ir3Msl::Options& options, Ir3Msl::Output& output);
    std::string Defines(const Ir3Msl::Output& output, const Shell& shell);
    // Complete, standalone module around a translated body.
    std::string TestShader(const Ir3Msl::Output& output, const Shell& shell);
    // Four-lane Stage::Kernel module for a body translated without fragment/vertex/compute. The entry point is always main.
    std::string TestKernel(const Ir3Msl::Output& output, const char* kernelName);
}
