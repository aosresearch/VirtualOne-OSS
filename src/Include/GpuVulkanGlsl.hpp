#pragma once

#include "GpuMetalMsl.hpp"
#include "Ir3Msl.hpp"
#include "Types.hpp"

#include <string>
#include <vector>

// GLSL 460 / Vulkan 1.3 port of GpuMetalMsl. All parameter PODs are the GpuMetalMsl ones, bound as-is (std430).
//
// DESCRIPTOR SET 0 - one VkDescriptorSetLayout serves every pipeline; each shader declares only the bindings it uses.
//
//  bind  descriptor type        name         copy/fill    setup           compute/vertex kernel      prepass       fragment  vertex shader
//  0     STORAGE_BUFFER         PARAMS       Copy/Fill    SetupParams     u32[PARAM_WORDS]           u32[]         u32[]     -
//  1     STORAGE_BUFFER         PAGES        u64[]        -               u64[]                      u64[]         u64[]     -
//  2     STORAGE_BUFFER (rw)    CONSTS       -            -               u32[]                      u32[]         u32[]     -
//  3     STORAGE_BUFFER         FACE         -            -               FragmentInterface          same          same      -
//  4     STORAGE_BUFFER         IMAGES       -            -               ImageEntry[]               -             -         -
//  5     STORAGE_BUFFER         VERTEX_IN    -            -               u32[] | VertexFetch        -             -         -
//  6     STORAGE_BUFFER (rw)    VERTEX_OUT   -            float[] (read)  u32[] (write)              -             -         -
//  7     STORAGE_BUFFER         VERTEX_IO    -            -               u32[]                      -             -         -
//  8     STORAGE_BUFFER (rw)    PLANES       -            u32[] (write)   -                          -             u32[]     -
//  9     STORAGE_BUFFER (rw)    CORNERS      -            vec4[] (write)  -                          -             -         vec4[]
//  10    STORAGE_BUFFER (rw)    TRIANGLES    -            u32[] (write)   -                          -             TriangleEntry[]
//  11    STORAGE_BUFFER (rw)    GMEM         -            -               -                          -             u32[]     -
//  12    STORAGE_BUFFER         SETUP_SLOTS  -            u32[]           -                          -             -         -
//  13    STORAGE_BUFFER         SETUP_TABLE  -            SetupTable      -                          -             -         -
//  16    SAMPLED_IMAGE x32      TEXTURES     -            -               2D_ARRAY views             -             same      -
//  17    SAMPLED_IMAGE x32      VOLUMES      -            -               3D views                   -             same      -
//  18    SAMPLER x16            SAMPLERS     -            -               by SamplerEntry.native     -             same      -
//
// - STORAGE_BUFFER may equally be STORAGE_BUFFER_DYNAMIC. Bindings 16..18 need PARTIALLY_BOUND. VERTEX_IN and VERTEX_IO
//   exist only when ComputeLayout.vertex != 0.
// - Push constants: VertexShaderSource only, a VertexParams (32 bytes) at offset 0, VK_SHADER_STAGE_VERTEX_BIT.
// - PAGES holds, per 4 KiB guest page, the VkDeviceAddress of that page or 0 when unmapped; it replaces [MTLBuffer gpuAddress].
//   Addresses must be 4 KiB aligned. Guest RAM buffers need SHADER_DEVICE_ADDRESS usage.
// - Entry point is always "main". Specialization constant 0 (VkBool32, fragment only) is DM2Q_NATIVE_ONLY.
// - Dispatch: copy/fill ceil(width/16) x ceil(height/16) x 1 groups; setup ceil(primitives*instances/64); prepass 1;
//   compute/vertex kernels take the same group counts as Metal's dispatchThreadgroups.
// - Draw: non-indexed triangle list, one draw per sample, cull none, ordinary positive-height viewport. The vertex shader already
//   emits Vulkan's Y-down NDC (Metal's is Y-up), so framebuffer row 0 is guest row 0. Do not also flip the viewport.
// - Samplers with unnormalized coordinates must keep SamplerEntry.native == NATIVE_NONE (illegal on array views in Vulkan).
//
// Required device features: shaderInt64, bufferDeviceAddress, fragmentStoresAndAtomics, geometryShader (gl_PrimitiveID in fragment),
// dualSrcBlend, shaderSampledImageArrayDynamicIndexing, shaderDemoteToHelperInvocation, descriptorBindingPartiallyBound,
// fragmentShaderPixelInterlock (VK_EXT_fragment_shader_interlock), shaderSubgroupUniformControlFlow
// (VK_KHR_shader_subgroup_uniform_control_flow), subgroup size 32 with BASIC|VOTE|ARITHMETIC|BALLOT|QUAD in
// compute and fragment. With Target::fixedSubgroup false, any subgroup that holds a whole quad.
namespace GpuVulkanGlsl
{
    static constexpr Types::U32 DESCRIPTOR_SET = 0u;
    static constexpr Types::U32 BINDING_PARAMS = 0u;
    static constexpr Types::U32 BINDING_PAGES = 1u;
    static constexpr Types::U32 BINDING_CONSTS = 2u;
    static constexpr Types::U32 BINDING_FACE = 3u;
    static constexpr Types::U32 BINDING_IMAGES = 4u;
    static constexpr Types::U32 BINDING_VERTEX_IN = 5u;
    static constexpr Types::U32 BINDING_VERTEX_OUT = 6u;
    static constexpr Types::U32 BINDING_VERTEX_IO = 7u;
    static constexpr Types::U32 BINDING_PLANES = 8u;
    static constexpr Types::U32 BINDING_CORNERS = 9u;
    static constexpr Types::U32 BINDING_TRIANGLES = 10u;
    static constexpr Types::U32 BINDING_GMEM = 11u;
    static constexpr Types::U32 BINDING_SETUP_SLOTS = 12u;
    static constexpr Types::U32 BINDING_SETUP_TABLE = 13u;
    static constexpr Types::U32 BINDING_TEXTURES = 16u;
    static constexpr Types::U32 BINDING_VOLUMES = 17u;
    static constexpr Types::U32 BINDING_SAMPLERS = 18u;
    static constexpr Types::U32 SPEC_NATIVE_ONLY = 0u;
    static constexpr Types::U32 SURFACE_GROUP = 16u;
    static constexpr Types::U32 REQUIRED_SUBGROUP = GpuMetalMsl::SIMD_LANES;

    // Declarations shared by all stages: guest structs, PAGES access, tiling, texel decode. Follows the #version/#extension header.
    const char* CommonRuntime();

    // How the generated shaders fit the device. The defaults are a GPU's, and their text is the text there was before this
    // struct: the SPIR-V caches of the GPU hosts stay valid. CpuTarget() is for Lavapipe.
    struct Target
    {
        // Subgroups have REQUIRED_SUBGROUP lanes. Otherwise fragment shaders ask the device through gl_SubgroupSize.
        bool fixedSubgroup = true;
        // Zero the register file with one store per register instead of loops. The result is the same.
        bool straightLineClears = false;
    };

    constexpr Target CpuTarget() { return { false, true }; }

    std::string CopyKernelSource();
    /** The copy kernel for a source rectangle that is read bottom up. Empty if the kernel's text no longer has the line it changes. */
    std::string FlippedCopyKernelSource();
    std::string FillKernelSource();
    std::string SetupKernelSource();

    // `ir3Glsl` is the GLSL translator's output; `ir3Runtime` its register runtime (Ir3Glsl::Runtime()).
    // VertexKernelSource requires layout.vertex != 0 and returns an empty string otherwise.
    std::string ComputeKernelSource(const Ir3Msl::Output& ir3Glsl, const GpuMetalMsl::ComputeLayout& layout, const char* ir3Runtime,
                                    const Target& target = Target());
    std::string VertexKernelSource(const Ir3Msl::Output& ir3Glsl, const GpuMetalMsl::ComputeLayout& layout, const char* ir3Runtime,
                                    const Target& target = Target());
    std::string PrepassKernelSource(const Ir3Msl::Output& ir3Glsl, const char* ir3Runtime, const Target& target = Target());

    // gmemTests == false omits the GMEM binding and the ordered interlock. Only valid when depthMode and stencilBytes are both 0.
    std::string FragmentShaderSource(const Ir3Msl::Output& ir3Glsl, Types::U32 outputMask, bool dualSource,
                                     const GpuMetalMsl::FragmentLayout& layout, const char* ir3Runtime, bool gmemTests = true,
                                     const Target& target = Target());
    std::string VertexShaderSource();

    enum class Stage : Types::U32
    {
        Compute = 0u,
        Vertex = 1u,
        Fragment = 2u
    };

    static constexpr const char* SPIRV_CACHE_DIR = "/var/cache/dm2q/spirv";
    static constexpr const char* SPIRV_CACHE_ENV = "DM2Q_SPIRV_CACHE_DIR";

    // The cache directory is shared by every VM on the host. Entries are published by rename, so readers never see partial files;
    // it must be writable only by the emulator's own user. Any cache failure degrades to a plain compile.
    std::string SpirvCacheKey(Stage stage, const std::string& source);
    bool LoadCachedSpirv(const std::string& key, std::vector<Types::U32>& words);
    bool StoreCachedSpirv(const std::string& key, const std::vector<Types::U32>& words);
    bool ValidSpirv(const std::vector<Types::U32>& words);

    // The text without comments and without the functions that main() cannot reach. Returns the source as it is when it cannot tell.
    std::string ReachableSource(const std::string& source);

    // Builds the compiler's tables of built-in functions, which the first compile of a process otherwise waits for. Any thread may call it.
    void WarmCompiler();

    // The compiler alone: no cache lookup and no store. `source` is the whole text, the one that SpirvCacheKey takes.
    bool TranslateSpirv(Stage stage, const std::string& source, const char* name, std::vector<Types::U32>& words, std::string& error);

    // Cache lookup, then libshaderc. Without DM2Q_HAS_SHADERC a cache miss fails with an explanatory error.
    bool CompileSpirv(Stage stage, const std::string& source, const char* name, std::vector<Types::U32>& words, std::string& error);
}
