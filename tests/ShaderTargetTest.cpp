// The shaders for Lavapipe (GpuVulkanGlsl::CpuTarget) against the ones for a GPU. They may differ in a few places only: how the registers are
// zeroed, who says how wide a subgroup is, and, in a fragment, how a half becomes a float and how its triangle and its place in it are found.
// Everything else has to be the same text, and the text for a GPU is pinned: the SPIR-V caches of the GPU hosts are keyed by it.
#include "GpuDraw.hpp"
#include "GpuVulkanGlsl.hpp"
#include "Ir3.hpp"

#include <bit>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>

using Types::I32;
using Types::I64;
using Types::U32;
using Types::U64;

static U32 checks;

static const char* const CPU_HALF = R"GLSL(
float dm2q_half_float(uint bits)
{
    uint magnitude = bits & 0x7fffu;
    uint wide = magnitude >= 0x7c00u ? ((magnitude << 13) | 0x7f800000u) : ((magnitude << 13) + 0x38000000u);
    uint tiny = floatBitsToUint(float(magnitude) * 5.9604644775390625e-8f);

    return uintBitsToFloat(((bits & 0x8000u) << 16) | (magnitude < 0x0400u ? tiny : wide));
}

#define dm2q_h2f dm2q_half_float
)GLSL";

static const char* const CPU_EDGES = R"GLSL(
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

static const char* const GPU_VARYINGS = "    dm2qVaryingBase = uint(gl_PrimitiveID) * face.planeStride;\n";
static const char* const CPU_VARYINGS = "    uint dm2qPrimitive = subgroupBroadcastFirst(uint(gl_PrimitiveID));\n    dm2qVaryingBase = dm2qPrimitive * face.planeStride;\n";

static const char* const GPU_TRIANGLE = R"GLSL(    Dm2qTriangle triangle = dm2qTriangles[gl_PrimitiveID];
    int64_t cx = int64_t(pixelX + face.offsetX) * int64_t(256) + int64_t(128);
    int64_t cy = int64_t(pixelY + face.offsetY) * int64_t(256) + int64_t(128);
    int64_t area = dm2q_edge(triangle.vx[0], triangle.vy[0], triangle.vx[1], triangle.vy[1], int64_t(triangle.vx[2]), int64_t(triangle.vy[2]));
    float areaValue = area != int64_t(0) ? float(area) : 1.0f;
    int64_t e0 = dm2q_edge(triangle.vx[1], triangle.vy[1], triangle.vx[2], triangle.vy[2], cx, cy);
    int64_t e1 = dm2q_edge(triangle.vx[2], triangle.vy[2], triangle.vx[0], triangle.vy[0], cx, cy);
    int64_t e2 = dm2q_edge(triangle.vx[0], triangle.vy[0], triangle.vx[1], triangle.vy[1], cx, cy);
)GLSL";

static const char* const CPU_TRIANGLE = R"GLSL(    Dm2qTriangle triangle = dm2qTriangles[dm2qPrimitive];
    int cx = (pixelX + face.offsetX) * 256 + 128;
    int cy = (pixelY + face.offsetY) * 256 + 128;
    int64_t e0 = dm2q_edge_pixel(triangle.vx[1], triangle.vy[1], triangle.vx[2], triangle.vy[2], cx, cy);
    int64_t e1 = dm2q_edge_pixel(triangle.vx[2], triangle.vy[2], triangle.vx[0], triangle.vy[0], cx, cy);
    int64_t e2 = dm2q_edge_pixel(triangle.vx[0], triangle.vy[0], triangle.vx[1], triangle.vy[1], cx, cy);
    int64_t area = e0 + e1 + e2;
    float areaValue = area != int64_t(0) ? float(area) : 1.0f;
)GLSL";

static void Require(bool condition, const char* shader, const char* what)
{
    ++checks;

    if (condition) return;

    std::fprintf(stderr, "FAIL %s: %s\n", shader, what);
    std::exit(1);
}

static U32 Replace(std::string& text, const std::string& from, const std::string& to)
{
    U32 count = 0u;

    for (std::size_t at = 0; (at = text.find(from, at)) != std::string::npos; at += to.size(), ++count) text.replace(at, from.size(), to);

    return count;
}

// Takes out one store per register, in order, and requires that there is one for every element the array is declared with.
static void TakeClears(std::string& text, const char* shader, const char* array, const std::string& count, const std::string& instead)
{
    const std::string first = std::string("    ") + array + "[0u] = 0u;\n";
    const std::size_t begin = text.find(first);

    Require(begin != std::string::npos, shader, array);

    std::size_t end = begin;
    U32 index = 0u;

    for (;;)
    {
        const std::string line = std::string("    ") + array + "[" + std::to_string(index) + "u] = 0u;\n";

        if (text.compare(end, line.size(), line) != 0) break;

        end += line.size();
        ++index;
    }

    Require(std::to_string(index) + "u" == count, shader, "every register is zeroed, and none past the end");
    text.replace(begin, end - begin, instead);
}

static std::string Defined(const std::string& text, const char* name)
{
    const std::string start = std::string("#define ") + name + " ";
    const std::size_t at = text.find(start);

    return at == std::string::npos ? std::string() : text.substr(at + start.size(), text.find('\n', at) - at - start.size());
}

static void Compare(const char* shader, const std::string& gpu, std::string cpu, bool shared, bool fragment)
{
    Require(gpu != cpu, shader, "the CPU target changes the text");
    Require(gpu.find("    dm2q_clear_registers();\n") != std::string::npos, shader, "a GPU keeps the loops");
    Require(gpu.find("] = 0u;\n    dm2qFullRegs[") == std::string::npos, shader, "a GPU has no straight-line clears");

    TakeClears(cpu, shader, "dm2qFullRegs", Defined(gpu, "DM2Q_FULL_COUNT"), "    dm2q_clear_registers();\n");
    TakeClears(cpu, shader, "dm2qHighRegs", "32u", "");
    TakeClears(cpu, shader, "dm2qHalfRegs", Defined(gpu, "DM2Q_HALF_COUNT"), "");

    if (shared)
    {
        TakeClears(cpu, shader, "dm2qSharedFull", "32u", "    dm2q_clear_shared();\n");
        TakeClears(cpu, shader, "dm2qSharedHalf", "64u", "");
    }

    if (fragment)
    {
        const U32 resets = Replace(cpu, "    dm2q_reset(gl_SubgroupInvocationID, gl_SubgroupSize);\n", "    dm2q_reset(gl_SubgroupInvocationID, 32u);\n");

        Require(resets == 1u, shader, "the CPU target asks for the subgroup size");
        Require(Replace(cpu, CPU_HALF, "") == 1u, shader, "the CPU target has its own half to float");
        Require(Replace(cpu, CPU_EDGES, "") == 1u, shader, "the CPU target has its own edge functions");
        Require(Replace(cpu, CPU_VARYINGS, GPU_VARYINGS) == 1u, shader, "the CPU target reads one triangle per subgroup");
        Require(Replace(cpu, CPU_TRIANGLE, GPU_TRIANGLE) == 1u, shader, "the CPU target uses its edge functions");
    }

    Require(cpu == gpu, shader, "nothing else differs");
}

// The two edge functions as GLSL computes them: int wraps, and int64_t never overflows here.
static I64 Edge(I32 ax, I32 ay, I32 bx, I32 by, I64 px, I64 py)
{
    return (I64(bx) - ax) * (py - ay) - (I64(by) - ay) * (px - ax);
}

static I64 EdgeProduct(I32 a, I32 b, I32 offset)
{
    const I32 difference = static_cast<I32>(static_cast<U32>(b) - static_cast<U32>(a));
    const I64 product = I64(difference) * offset;

    return difference < 0 && b > a ? -product : product;
}

static I64 EdgePixel(I32 ax, I32 ay, I32 bx, I32 by, I32 px, I32 py)
{
    Require(I64(py) - ay == I32(static_cast<U32>(py) - static_cast<U32>(ay)), "edges", "a pixel minus a corner fits 32 bits");
    Require(I64(px) - ax == I32(static_cast<U32>(px) - static_cast<U32>(ax)), "edges", "a pixel minus a corner fits 32 bits");

    return EdgeProduct(ax, bx, I32(static_cast<U32>(py) - static_cast<U32>(ay))) - EdgeProduct(ay, by, I32(static_cast<U32>(px) - static_cast<U32>(ax)));
}

static void CompareTriangle(const I32 (&x)[3], const I32 (&y)[3], I32 px, I32 py)
{
    I64 sum = 0;

    for (U32 edge = 0; edge < 3u; ++edge)
    {
        const U32 from = (edge + 1u) % 3u;
        const U32 to = (edge + 2u) % 3u;
        const I64 value = EdgePixel(x[from], y[from], x[to], y[to], px, py);

        Require(value == Edge(x[from], y[from], x[to], y[to], px, py), "edges", "the 32-bit edge is the 64-bit edge");
        sum += value;
    }

    Require(sum == Edge(x[0], y[0], x[1], y[1], x[2], y[2]), "edges", "the three edges add up to the area");
}

static void CompareEdges()
{
    const I32 limit = static_cast<I32>(GpuDraw::WINDOW_LIMIT) << GpuDraw::SUBPIXEL_BITS;
    // gl_FragCoord is below 16384 and a window offset has 14 bits.
    const I32 pixels = 32768;
    const I32 corners[] = { -limit, -limit + 1, -1, 0, 128, limit - 1, limit };
    const I32 places[] = { 0, 1, 16383, pixels - 1 };
    const U32 count = sizeof(corners) / sizeof(corners[0]);
    std::mt19937_64 random(1u);

    Require(limit == 1 << 30, "edges", "a corner is within 2^30");

    // Every triangle with corners at the limits, seen from the first and the last pixels.
    for (U32 code = 0; code < count * count * count * count * count * count; ++code)
    {
        U32 rest = code;
        I32 at[6];

        for (I32& value : at) value = corners[rest % count], rest /= count;

        const I32 x[3] = { at[0], at[1], at[2] };
        const I32 y[3] = { at[3], at[4], at[5] };

        CompareTriangle(x, y, places[code % 4u] * 256 + 128, places[(code / 7u) % 4u] * 256 + 128);
    }

    for (U32 round = 0; round < 200000u; ++round)
    {
        // Small triangles as well as huge ones.
        const I32 range = limit >> (random() % 24u);
        std::uniform_int_distribution<I32> corner(-range, range);
        std::uniform_int_distribution<I32> pixel(0, pixels - 1);
        const I32 x[3] = { corner(random), corner(random), corner(random) };
        const I32 y[3] = { corner(random), corner(random), corner(random) };

        CompareTriangle(x, y, pixel(random) * 256 + 128, pixel(random) * 256 + 128);
    }
}

// dm2q_h2f of the IR3 runtime and dm2q_half_float, for every half.
static U32 HalfBits(U32 bits)
{
    const U32 sign = (bits & 0x8000u) << 16;
    const U32 exponent = (bits >> 10) & 0x1fu;
    const U32 mantissa = bits & 0x3ffu;

    if (exponent == 0x1fu) return sign | 0x7f800000u | (mantissa << 13);
    if (exponent != 0u) return sign | ((exponent + 112u) << 23) | (mantissa << 13);
    if (mantissa == 0u) return sign;

    const U32 top = 31u - static_cast<U32>(std::countl_zero(mantissa));

    return sign | ((top + 103u) << 23) | ((mantissa << (23u - top)) & 0x7fffffu);
}

static U32 HalfFloatBits(U32 bits)
{
    const U32 magnitude = bits & 0x7fffu;
    const U32 wide = magnitude >= 0x7c00u ? ((magnitude << 13) | 0x7f800000u) : ((magnitude << 13) + 0x38000000u);
    const U32 tiny = std::bit_cast<U32>(static_cast<float>(magnitude) * 5.9604644775390625e-8f);

    return ((bits & 0x8000u) << 16) | (magnitude < 0x0400u ? tiny : wide);
}

static void CompareHalves()
{
    // The callers mask to 16 bits or read a half register, but neither version looks further.
    for (U32 bits = 0; bits < 0x20000u; ++bits) Require(HalfFloatBits(bits) == HalfBits(bits), "halves", "the same float for every half");
}

static U64 Digest(U64 digest, const std::string& text)
{
    for (const char byte : text) digest = (digest ^ static_cast<unsigned char>(byte)) * 0x100000001b3ull;

    return (digest ^ text.size()) * 0x100000001b3ull;
}

static void Pin(const char* shader, U64 digest, U64 expected)
{
    if (digest != expected) std::fprintf(stderr, "%s digest is 0x%016llx\n", shader, static_cast<unsigned long long>(digest));

    Require(digest == expected, shader, "the text for a GPU is the pinned one; a new digest means every GPU host compiles its shaders again");
}

// Every generator without a target, over random layouts. mt19937_64 gives the same numbers everywhere; the standard distributions do not.
static void PinGpuText()
{
    std::mt19937_64 random(2u);
    const auto pick = [&](U32 below) { return static_cast<U32>(random() % below); };
    const auto regid = [&](U32 below) { return pick(3u) == 0u ? 252u : pick(below); };
    const U64 start = 0xcbf29ce484222325ull;
    const char* const runtime = "// runtime\n";
    U64 fragments = start;
    U64 kernels = start;
    U64 fixed = start;

    for (U32 round = 0; round < 512u; ++round)
    {
        Ir3Msl::Output output = {};
        GpuMetalMsl::FragmentLayout fragment = {};
        GpuMetalMsl::ComputeLayout compute = {};

        output.source = "    dm2q_write_full(4u, 1u);\n";
        output.privateComponents = pick(64u);
        output.mergedRegs = pick(2u) != 0u;
        output.simdWaves = pick(2u) != 0u;

        fragment.regidNone = compute.regidNone = 252u;
        fragment.fragCoordRegid = regid(64u);
        fragment.fragDepthRegid = regid(64u);
        fragment.faceRegid = regid(64u);
        fragment.depthOutputRegid = regid(64u);
        for (U32& value : fragment.ij) value = regid(64u);
        fragment.prefetchCount = pick(GpuMetalMsl::PREFETCH_SLOTS + 1u);

        for (U32 slot = 0; slot < GpuMetalMsl::PREFETCH_SLOTS; ++slot)
        {
            fragment.prefetchSource[slot] = pick(32u);
            fragment.prefetchDestination[slot] = pick(64u);
            fragment.prefetchMask[slot] = pick(16u);
            fragment.prefetchHalf[slot] = pick(2u);
        }

        for (U32 slot = 0; slot < GpuMetalMsl::OUTPUT_SLOTS; ++slot)
        {
            fragment.outputRegid[slot] = regid(64u);
            fragment.outputHalf[slot] = pick(2u);
            fragment.outputUnorm[slot] = pick(2u);
        }

        fragment.constsReadOnly = pick(2u);

        compute.workgroupRegid = regid(64u);
        compute.sizeRegid = regid(64u);
        compute.offsetRegid = regid(64u);
        compute.localRegid = regid(64u);
        compute.linearRegid = regid(64u);
        for (U32& value : compute.local) value = 1u + pick(64u);
        compute.localBytes = pick(3u) * 1024u;

        const U32 mask = pick(256u);
        const bool dualSource = pick(4u) == 0u;
        const bool gmemTests = pick(2u) != 0u;

        fragments = Digest(fragments, GpuVulkanGlsl::FragmentShaderSource(output, dualSource ? 1u : mask, dualSource, fragment, runtime, gmemTests));
        kernels = Digest(kernels, GpuVulkanGlsl::PrepassKernelSource(output, runtime));
        kernels = Digest(kernels, GpuVulkanGlsl::ComputeKernelSource(output, compute, runtime));
        compute.vertex = 1u + pick(GpuMetalMsl::VERTEX_GPU_FETCH);
        kernels = Digest(kernels, GpuVulkanGlsl::VertexKernelSource(output, compute, runtime));
    }

    fixed = Digest(fixed, GpuVulkanGlsl::CopyKernelSource());
    fixed = Digest(fixed, GpuVulkanGlsl::FillKernelSource());
    fixed = Digest(fixed, GpuVulkanGlsl::SetupKernelSource());
    fixed = Digest(fixed, GpuVulkanGlsl::VertexShaderSource());

    Pin("fragment", fragments, 0x23bc6b60a7fd363eull);
    Pin("kernel", kernels, 0xd671cd67d01065cbull);
    Pin("fixed", fixed, 0x5b939e700f485963ull);
}

// The text the compiler gets. test_vulkan_surface_glsl.py compares the binaries; these are the cases no generator makes.
static void CheckReachable()
{
    const auto expect = [](const char* what, const std::string& source, const std::string& wanted) {
        const std::string found = GpuVulkanGlsl::ReachableSource(source);

        if (found != wanted) std::fprintf(stderr, "got:\n%s\n", found.c_str());

        Require(found == wanted, "reachable", what);
    };
    const auto same = [&](const char* what, const std::string& source) { expect(what, source, source); };

    expect("a chain is kept, the rest goes", "int a() { return 1; }\nint b() { return a(); }\nint c() { return b(); }\nvoid main() { b(); }\n",
           "int a() { return 1; }\nint b() { return a(); }\nvoid main() { b(); }\n");
    expect("prototypes and overloads go together", "int a(int x);\nint a(int x) { return x; }\nint a(uint x) { return 1; }\nint b(int x);\nvoid main() { a(1); }\n",
           "int a(int x);\nint a(int x) { return x; }\nint a(uint x) { return 1; }\nvoid main() { a(1); }\n");
    expect("a macro reaches what it names", "int a() { return 1; }\nint b() { return 2; }\n#define A(x) (a() + (x))\n#define B b()\nvoid main() { A(1); }\n",
           "int a() { return 1; }\n#define A(x) (a() + (x))\n#define B b()\nvoid main() { A(1); }\n");
    expect("a global reaches what sets it", "int a() { return 1; }\nint g = a();\nvoid main() { }\n", "int a() { return 1; }\nint g = a();\nvoid main() { }\n");
    expect("directives around and inside functions", "#ifdef X\nint a() { return 1; }\n#else\nint a() { return 2; }\n#endif\nint b()\n{\n#ifdef X\nreturn 1;\n#else\nreturn 2;\n#endif\n}\nvoid main() { a(); }\n",
           "#ifdef X\nint a() { return 1; }\n#else\nint a() { return 2; }\n#endif\nvoid main() { a(); }\n");
    expect("a function that defines a macro stays", "int b() {\n#define N 1\nreturn N; }\nvoid main() { int x = N; }\n",
           "int b() {\n#define N 1\nreturn N; }\nvoid main() { int x = N; }\n");
    expect("comments", "/* int a() { */ int a() { return 1; } // }\n\n  // void main() {\n  void main() [[x]] { a /* ; */ (); }\n",
           "int a() { return 1; }\nvoid main() [[x]] { a   (); }\n");
    expect("structs, blocks and arrays stay", "struct S { int a; };\nlayout(std430) buffer B { S s[]; } b;\nint n[2] = int[2](1, 2);\nint[2] f() { return n; }\nvoid main() { }\n",
           "struct S { int a; };\nlayout(std430) buffer B { S s[]; } b;\nint n[2] = int[2](1, 2);\nint[2] f() { return n; }\nvoid main() { }\n");
    same("no main", "int a() { return 1; }  \n");
    same("a pasted name", "#define P(x) a##x()\nint ab() { return 1; }\nvoid main() { P(b); }\n");
    same("a continued line", "#define P \\\n b()\nint b() { return 1; }\nvoid main() { P; }\n");
    same("braces that do not close", "void main() { {\n#if 1\n}\n#else\n}\n#endif\n}\n int b() { return 1; }\n");
}

int main()
{
    const GpuVulkanGlsl::Target cpu = GpuVulkanGlsl::CpuTarget();
    const char* const runtime = "// runtime\n";

    for (U32 variant = 0; variant < 4u; ++variant)
    {
        const bool merged = (variant & 1u) != 0u;
        const bool other = (variant & 2u) != 0u;
        Ir3Msl::Output output = {};
        GpuMetalMsl::FragmentLayout fragment = {};
        GpuMetalMsl::ComputeLayout compute = {};

        output.source = "    dm2q_write_full(4u, 1u);\n";
        output.privateComponents = other ? 48u : 7u;
        output.mergedRegs = merged;
        output.simdWaves = other;

        fragment.regidNone = 252u;
        fragment.fragCoordRegid = fragment.fragDepthRegid = fragment.faceRegid = fragment.depthOutputRegid = 252u;
        for (U32& regid : fragment.ij) regid = 252u;
        for (U32& regid : fragment.outputRegid) regid = 252u;
        fragment.ij[0] = 0u;
        fragment.outputRegid[0] = 8u;

        compute.regidNone = 252u;
        compute.workgroupRegid = compute.sizeRegid = compute.offsetRegid = compute.localRegid = compute.linearRegid = 252u;
        compute.local[0] = 64u;
        compute.local[1] = compute.local[2] = 1u;

        Compare("fragment", GpuVulkanGlsl::FragmentShaderSource(output, 1u, false, fragment, runtime, other),
                GpuVulkanGlsl::FragmentShaderSource(output, 1u, false, fragment, runtime, other, cpu), true, true);
        Compare("prepass", GpuVulkanGlsl::PrepassKernelSource(output, runtime), GpuVulkanGlsl::PrepassKernelSource(output, runtime, cpu), false, false);
        Compare("compute", GpuVulkanGlsl::ComputeKernelSource(output, compute, runtime), GpuVulkanGlsl::ComputeKernelSource(output, compute, runtime, cpu),
                other, false);

        compute.vertex = GpuMetalMsl::VERTEX_GPU_FETCH;
        Compare("vertex", GpuVulkanGlsl::VertexKernelSource(output, compute, runtime), GpuVulkanGlsl::VertexKernelSource(output, compute, runtime, cpu),
                other, false);
    }

    CompareEdges();
    CompareHalves();
    PinGpuText();
    CheckReachable();

    std::printf("PASS shader targets: %u checks\n", checks);

    return 0;
}
