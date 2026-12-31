// Vulkan 1.3 implementation of GpuMetal.hpp and HostGpu.hpp for Linux hosts with a discrete GPU (NVIDIA T4G).
//
// GpuMetal.mm relies on Apple's unified memory: shaders dereference guest RAM directly. Here guest RAM is only reachable over
// PCIe, so every guest page a shader touches has a mirror in VRAM:
//
//   guest page -> Mirror (4 KiB of a device-local buffer) -> u64 device address in the PAGES table (binding 1)
//
// - A mirror is validated once per command buffer (an "epoch"), again after GpuMemory::Write. Guest CPUs write RAM without
//   telling us, so validation compares a content hash; only changed pages cross the bus, through a "prelude" command buffer that
//   runs ahead of the main one.
// - Pages a shader writes are copied back at the end of the command buffer and stored into guest RAM, only the written byte
//   ranges, by the completion thread before the ticket is marked complete. Until then VRAM is authoritative for those bytes.
// - GMEM and system-memory render targets live in a linear buffer plus an optimally tiled image; whichever side is current is
//   tracked, and copies happen only when the other side is needed.
//
// Every submission starts with a full barrier, so submissions execute in order and a resource can be reused by a later command
// buffer as soon as it has been recorded. Host-visible memory and object destruction wait for the ticket.

#include "GpuMetal.hpp"

#include "Astc.hpp"
#include "Clock.hpp"
#include "GpuBands.hpp"
#include "GpuCpuCopy.hpp"
#include "GpuDump.hpp"
#include "GpuExec.hpp"
#include "GpuMetalMsl.hpp"
#include "GpuRegs.hpp"
#include "GpuTexture.hpp"
#include "GpuVulkanGlsl.hpp"
#include "GpuVulkanScanout.hpp"
#include "HostGpu.hpp"
#include "Ir3Glsl.hpp"
#include "Ir3Isa.hpp"
#include "Ir3Msl.hpp"
#include "Log.hpp"
#include "PageHash.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

using Types::I32;
using Types::I64;
using Types::U16;
using Types::U32;
using Types::U64;
using Types::U8;

namespace GpuVulkanGlsl
{
    const std::string& CacheDirectory();
    bool TrustedCacheFile(int file, struct stat& info);
}

namespace GpuVulkan
{
    static constexpr const char* INDEX_ENV = "DM2Q_GPU_INDEX";
    static constexpr const char* BUDGET_ENV = "DM2Q_GPU_VRAM_BUDGET_MB";
    static constexpr const char* IN_FLIGHT_ENV = "DM2Q_GPU_MAX_IN_FLIGHT";
    // After this many command buffers without a use, a texture or staged target is freed. 0 keeps them until the budget is full.
    static constexpr const char* IDLE_ENV = "DM2Q_GPU_IDLE_COMMITS";

    static constexpr const char* COMPILE_THREADS_ENV = "DM2Q_GPU_COMPILE_THREADS";

    // 0 maps and compares every page of a surface for each command, as before.
    static constexpr const char* PARTIAL_PAGES_ENV = "DM2Q_GPU_PARTIAL_PAGES";

    // How many threads share a large surface copy on the CPU, 1 to 4. By default up to half of the CPUs.
    static constexpr const char* COPY_THREADS_ENV = "DM2Q_GPU_COPY_THREADS";

    // Compose the display on the GPU: on unless this is 0. On a CPU device it is off unless this is 1, because Scanout::Compose does the same
    // work without shaders: Lavapipe is far slower, and the phone waits for the same threads.
    static constexpr const char* SCANOUT_ENV = "DM2Q_GPU_SCANOUT";

    constexpr bool ScanoutWanted(std::string_view setting, bool software) { return software ? setting == "1" : setting != "0"; }

    static constexpr const char* STATS_SECONDS_ENV = "DM2Q_GPU_STATS_SECONDS";

    std::string StatsLine();
    // Between two tiles of one render pass: keeps the GPU busy, but leaves what the tiles wrote in VRAM until the next Submit.
    void NextBin();
    bool DispatchFits(const U32* local, const U32* groups, U32 localBytes, U32 threads);
    // What GpuVulkanScanout forwards to; its header offers only stubs away from Linux, where the tests still need these.
    bool ScanoutAvailable();
    Types::Status ComposeScanout(const Mdss::Composition& composition, U8* rgba, U64 capacity, Scanout::Report& report);
}

static constexpr U64 MIB = 1024ull * 1024ull;
static constexpr U64 PAGE = GpuMemory::PAGE_BYTES;
static constexpr U64 SLOW_OPERATION_NANOS = 20000000ull;
static constexpr U64 GPU_WAIT_STEP_NANOS = 2000000000ull;
static constexpr U32 VENDOR_NVIDIA = 0x10DEu;
static constexpr U32 MAX_COMPILE_THREADS = 16u;
static constexpr U64 SAVE_IDLE_NANOS = 5000000000ull;
static constexpr U64 SAVE_BUSY_NANOS = 30000000000ull; // also the wait after a failed save
static constexpr U32 SAVE_DRAIN_MS = 3000u;            // how long SavePipelineCacheNow waits for builds to finish
static constexpr VkPipelineStageFlags2 ALL_STAGES = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
static constexpr VkAccessFlags2 ALL_ACCESS = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

static U64 AlignUp(U64 value, U64 alignment)
{
    return (value + alignment - 1ull) / alignment * alignment;
}

static U64 HostNanos()
{
    return Clock::HostNanos();
}

static U64 Mix(U64 hash, U64 value)
{
    hash ^= value + 0x9E3779B97F4A7C15ull + (hash << 6) + (hash >> 2);

    return hash;
}

static U32 AsBits32(float value)
{
    U32 bits = 0u;

    std::memcpy(&bits, &value, sizeof(bits));

    return bits;
}

static U64 EnvironmentNumber(const char* name, U64 fallback)
{
    const char* text = std::getenv(name);

    if (text == nullptr || text[0] == '\0') return fallback;

    char* end = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 0);

    if (*end == '\0') return value;

    LOG_WARN(Log::Category::Device, "gpu vulkan: ignoring %s=%s, not a number", name, text);

    return fallback;
}

static GpuMetal::Counters counters;
static std::atomic<U64> compileNanos{ 0u };
static std::atomic<U64> gpuNanos{ 0u };
// The longest stalls since the last statistics line: a submission on the GPU, and a wait for a pipeline build.
static std::atomic<U64> longestGpuNanos{ 0u };
static std::atomic<U64> buildWaitNanos{ 0u };
static std::atomic<U64> longestBuildWaitNanos{ 0u };

static void Longest(std::atomic<U64>& longest, U64 nanos)
{
    U64 seen = longest.load(std::memory_order_relaxed);

    while (nanos > seen && !longest.compare_exchange_weak(seen, nanos, std::memory_order_relaxed)) {}
}

// Where the time of a shader goes that no cache has. Nanoseconds, except for the counts. Prewarming is not in here; it has prewarm_ms.
enum class Stage : U32
{
    Ir3 = 0,   // translation to GLSL, on the thread that encodes the draws
    Queue,     // from the request until a compile thread takes it
    Lookup,    // hashing the source and looking for its SPIR-V on disk
    Glslang,   // GLSL to SPIR-V
    Module,    // vkCreateShaderModule
    Pipeline,  // vkCreateGraphicsPipelines or vkCreateComputePipelines
    Store,     // writing the SPIR-V to disk
    Count
};

using StageNanos = std::array<U64, static_cast<U32>(Stage::Count)>;

static std::array<std::atomic<U64>, static_cast<U32>(Stage::Count)> stageNanos;
static thread_local StageNanos buildStages; // of the build that this thread is doing
static std::atomic<U64> glslangRuns{ 0u };
static std::atomic<U64> longestBuildNanos{ 0u };
// Draws that waited longer than FRAGMENT_COMPILE_WAIT_NANOS allows, those of them that got their pipeline, and draws that went to software with
// a build still going on, with what that was estimated to cost.
static std::atomic<U64> extendedWaits{ 0u };
static std::atomic<U64> extendedWaitHits{ 0u };
static std::atomic<U64> softwareDraws{ 0u };
static std::atomic<U64> softwareDrawNanos{ 0u };

static void AddStage(Stage stage, U64 nanos)
{
    stageNanos[static_cast<U32>(stage)].fetch_add(nanos, std::memory_order_relaxed);
}

// Adds the time until the end of the scope to the build of this thread.
class StageTimer
{
public:
    explicit StageTimer(Stage stage) : stage_(stage), began_(HostNanos()) {}
    ~StageTimer() { buildStages[static_cast<U32>(stage_)] += HostNanos() - began_; }
    StageTimer(const StageTimer&) = delete;
    StageTimer& operator=(const StageTimer&) = delete;

private:
    Stage stage_;
    U64 began_;
};

// Adds what this thread has measured to the totals.
static void CountStages()
{
    for (U32 stage = 0; stage < buildStages.size(); ++stage) stageNanos[stage].fetch_add(buildStages[stage], std::memory_order_relaxed);

    buildStages = {};
}

// What the GPU spends its time on.
enum class Work : U8
{
    Upload = 0,
    Draw,
    Compute,
    Copy, // Fills, copies and untiling
    Readback,
    Count
};

static constexpr U32 WORK_KINDS = static_cast<U32>(Work::Count);
static std::atomic<U64> workNanos[WORK_KINDS];
static U32 refusalLog;

static void Refuse(const char* why)
{
    ++counters.refusals;

    if (refusalLog >= 16u) return;

    ++refusalLog;
    LOG_WARN(Log::Category::Device, "gpu vulkan: %s", why);
}

// ---------------------------------------------------------------------------------------------------------------------------
// Device
// ---------------------------------------------------------------------------------------------------------------------------

struct DeviceState
{
    VkInstance instance;
    VkPhysicalDevice physical;
    VkDevice device;
    VkQueue queue;
    U32 family;
    U32 index;
    VkPhysicalDeviceProperties properties;
    VkPhysicalDeviceMemoryProperties memory;
    U8 driverUuid[VK_UUID_SIZE];
    double timestampPeriod;
    U64 timestampMask;
    // The subgroup size has to be requested when the device could pick another one.
    bool requestSubgroupSize;
    U32 subgroupSize;
    VkShaderStageFlags subgroupSizeStages;
    bool hasSubgroupUniformControlFlow;
    // Lavapipe, or another Vulkan that runs on the host's CPU.
    bool software;
    GpuVulkanGlsl::Target target;
    // Buffers in device memory are mapped for the CPU as well, so there is nothing to stage.
    bool unified;
    // Surface copies and fills run on the completion thread instead of in COPY_KERNEL and FILL_KERNEL.
    bool hostCopies;
    // Draws sample staged render targets themselves instead of copies of them.
    bool directTargets;
    // They can also be sampled as another format of the same size, for which the image has to be mutable.
    bool mutableTargets;
    // Build the pipelines of the last runs before a draw asks for them.
    bool prewarm;
};

static DeviceState vk;

static std::once_flag deviceOnce;
static bool deviceReady;
static std::atomic<bool> deviceLost{ false };
static std::mutex queueMutex;

static bool Check(VkResult result, const char* what)
{
    if (result == VK_SUCCESS) return true;

    if (result == VK_ERROR_DEVICE_LOST && !deviceLost.exchange(true))
    {
        LOG_ERROR(Log::Category::Device, "gpu vulkan: device lost in %s; rendering continues on the CPU", what);
    }

    static std::atomic<U32> reports{ 0u };

    if (reports.fetch_add(1u) < 32u) LOG_WARN(Log::Category::Device, "gpu vulkan: %s failed: VkResult %d", what, static_cast<int>(result));

    return false;
}

static bool HasExtension(const std::vector<VkExtensionProperties>& available, const char* name)
{
    for (const VkExtensionProperties& extension : available)
    {
        if (std::strcmp(extension.extensionName, name) == 0) return true;
    }

    return false;
}

static bool CreateInstance()
{
    VkApplicationInfo application = {};
    std::vector<const char*> extensions;
    U32 loaderVersion = 0u;

    if (vkEnumerateInstanceVersion(&loaderVersion) != VK_SUCCESS || loaderVersion < VK_API_VERSION_1_3)
    {
        LOG_WARN(Log::Category::Device, "gpu vulkan: the Vulkan loader is older than 1.3");

        return false;
    }

    application.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    application.pApplicationName = "dm2q-emu";
    application.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo info = {};

    info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &application;

#ifdef __APPLE__
    // MoltenVK is a portability driver; only used to test this file on a development machine.
    info.flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    extensions.push_back(VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME);
#endif

    info.enabledExtensionCount = static_cast<U32>(extensions.size());
    info.ppEnabledExtensionNames = extensions.data();

    return Check(vkCreateInstance(&info, nullptr, &vk.instance), "vkCreateInstance");
}

struct Candidate
{
    VkPhysicalDevice device;
    VkPhysicalDeviceProperties properties;
    U32 rank;
    U64 bus;
};

static U32 DeviceRank(const VkPhysicalDeviceProperties& properties)
{
    if (properties.vendorID == VENDOR_NVIDIA) return 0u;
    if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return 1u;
    if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) return 3u;

    return 2u;
}

static std::vector<VkExtensionProperties> DeviceExtensions(VkPhysicalDevice physical)
{
    U32 count = 0u;

    vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr);

    std::vector<VkExtensionProperties> extensions(count);

    vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data());
    extensions.resize(count);

    return extensions;
}

// DM2Q_GPU_INDEX counts devices of the best available class in PCI order, so index 0 is a real GPU even
// when a software rasteriser is installed as well.
static bool SelectDevice()
{
    U32 count = 0u;

    vkEnumeratePhysicalDevices(vk.instance, &count, nullptr);

    std::vector<VkPhysicalDevice> devices(count);

    if (count == 0u || vkEnumeratePhysicalDevices(vk.instance, &count, devices.data()) < VK_SUCCESS)
    {
        LOG_WARN(Log::Category::Device, "gpu vulkan: no Vulkan device");

        return false;
    }

    std::vector<Candidate> candidates;

    for (U32 index = 0; index < count; ++index)
    {
        Candidate candidate = {};

        candidate.device = devices[index];
        candidate.bus = index;
        vkGetPhysicalDeviceProperties(devices[index], &candidate.properties);

        if (candidate.properties.apiVersion < VK_API_VERSION_1_3) continue;

        candidate.rank = DeviceRank(candidate.properties);

        if (HasExtension(DeviceExtensions(devices[index]), VK_EXT_PCI_BUS_INFO_EXTENSION_NAME))
        {
            VkPhysicalDevicePCIBusInfoPropertiesEXT bus = {};
            VkPhysicalDeviceProperties2 properties = {};

            bus.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;
            properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            properties.pNext = &bus;
            vkGetPhysicalDeviceProperties2(devices[index], &properties);
            candidate.bus = (static_cast<U64>(bus.pciDomain) << 32) | (bus.pciBus << 16) | (bus.pciDevice << 8) | bus.pciFunction;
        }

        candidates.push_back(candidate);
    }

    std::sort(candidates.begin(), candidates.end(), [](const Candidate& left, const Candidate& right) {
        return left.rank != right.rank ? left.rank < right.rank : left.bus < right.bus;
    });

    const U32 best = candidates.empty() ? 0u : candidates.front().rank;

    while (!candidates.empty() && candidates.back().rank != best) candidates.pop_back();

    const U64 wanted = EnvironmentNumber(GpuVulkan::INDEX_ENV, 0u);

    if (wanted >= candidates.size())
    {
        LOG_WARN(Log::Category::Device, "gpu vulkan: %s=%llu but %zu usable Vulkan 1.3 device(s) were found", GpuVulkan::INDEX_ENV,
                 static_cast<unsigned long long>(wanted), candidates.size());

        return false;
    }

    vk.physical = candidates[wanted].device;
    vk.properties = candidates[wanted].properties;
    vk.index = static_cast<U32>(wanted);
    vk.software = vk.properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU;

    return true;
}

static bool SelectQueueFamily()
{
    U32 count = 0u;

    vkGetPhysicalDeviceQueueFamilyProperties(vk.physical, &count, nullptr);

    std::vector<VkQueueFamilyProperties> families(count);

    vkGetPhysicalDeviceQueueFamilyProperties(vk.physical, &count, families.data());

    for (U32 index = 0; index < count; ++index)
    {
        const VkQueueFlags needed = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;

        if ((families[index].queueFlags & needed) != needed) continue;

        vk.family = index;
        vk.timestampMask = families[index].timestampValidBits >= 64u ? ~0ull : (1ull << families[index].timestampValidBits) - 1ull;

        return true;
    }

    LOG_WARN(Log::Category::Device, "gpu vulkan: no queue family with graphics and compute");

    return false;
}

// On by default for a device of type CPU. The copies need unified memory.
static constexpr const char* CPU_COPY_ENV = "DM2Q_CPU_COPY";
static constexpr const char* UNIFIED_ENV = "DM2Q_GPU_UNIFIED";
static constexpr const char* DIRECT_TARGETS_ENV = "DM2Q_GPU_DIRECT_RT_SAMPLE";
// 0 copies every rendered target that a shader samples, as DIRECT_TARGETS_ENV=0 does. That one wins if both are set.
static constexpr const char* SAMPLE_TARGETS_ENV = "DM2Q_GPU_SAMPLE_TARGETS";
static constexpr const char* PREWARM_ENV = "DM2Q_GPU_PREWARM";
static constexpr VkMemoryPropertyFlags UNIFIED_MEMORY = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                        VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;

struct FeatureCheck
{
    const char* name;
    VkBool32 available;
    VkBool32* enable;
};

static bool CreateDevice()
{
    const std::vector<VkExtensionProperties> available = DeviceExtensions(vk.physical);
    std::vector<const char*> extensions = { VK_EXT_FRAGMENT_SHADER_INTERLOCK_EXTENSION_NAME };

    for (const char* name : extensions)
    {
        if (HasExtension(available, name)) continue;

        LOG_WARN(Log::Category::Device, "gpu vulkan: %s lacks %s", vk.properties.deviceName, name);

        return false;
    }

    const bool hasFlowExt = HasExtension(available, VK_KHR_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_EXTENSION_NAME);
    if (hasFlowExt)
        extensions.push_back(VK_KHR_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_EXTENSION_NAME);
    else
        LOG_INFO(Log::Category::Device, "gpu vulkan: %s lacks %s; compiling shaders without subgroup_uniform_control_flow",
                 vk.properties.deviceName, VK_KHR_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_EXTENSION_NAME);

#ifdef __APPLE__
    if (HasExtension(available, "VK_KHR_portability_subset")) extensions.push_back("VK_KHR_portability_subset");
#endif

    VkPhysicalDeviceFeatures2 supported = {};
    VkPhysicalDeviceVulkan11Features supported11 = {};
    VkPhysicalDeviceVulkan12Features supported12 = {};
    VkPhysicalDeviceVulkan13Features supported13 = {};
    VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT supportedInterlock = {};
    VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR supportedFlow = {};

    supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    supported11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    supported12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    supported13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    supportedInterlock.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT;
    supportedFlow.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR;
    supported.pNext = &supported11;
    supported11.pNext = &supported12;
    supported12.pNext = &supported13;
    supported13.pNext = &supportedInterlock;
    if (hasFlowExt) supportedInterlock.pNext = &supportedFlow;
    vkGetPhysicalDeviceFeatures2(vk.physical, &supported);

    VkPhysicalDeviceFeatures2 enabled = {};
    VkPhysicalDeviceVulkan12Features enabled12 = {};
    VkPhysicalDeviceVulkan13Features enabled13 = {};
    VkPhysicalDeviceFragmentShaderInterlockFeaturesEXT enabledInterlock = {};
    VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR enabledFlow = {};

    enabled.sType = supported.sType;
    enabled12.sType = supported12.sType;
    enabled13.sType = supported13.sType;
    enabledInterlock.sType = supportedInterlock.sType;
    enabledFlow.sType = supportedFlow.sType;
    enabled.pNext = &enabled12;
    enabled12.pNext = &enabled13;
    enabled13.pNext = &enabledInterlock;
    vk.hasSubgroupUniformControlFlow = hasFlowExt && supportedFlow.shaderSubgroupUniformControlFlow == VK_TRUE;
    if (vk.hasSubgroupUniformControlFlow)
    {
        enabledFlow.shaderSubgroupUniformControlFlow = VK_TRUE;
        enabledInterlock.pNext = &enabledFlow;
    }

    const FeatureCheck required[] = {
        { "shaderInt64", supported.features.shaderInt64, &enabled.features.shaderInt64 },
        { "fragmentStoresAndAtomics", supported.features.fragmentStoresAndAtomics, &enabled.features.fragmentStoresAndAtomics },
        { "dualSrcBlend", supported.features.dualSrcBlend, &enabled.features.dualSrcBlend },
        { "independentBlend", supported.features.independentBlend, &enabled.features.independentBlend },
        { "shaderSampledImageArrayDynamicIndexing", supported.features.shaderSampledImageArrayDynamicIndexing,
          &enabled.features.shaderSampledImageArrayDynamicIndexing },
        { "bufferDeviceAddress", supported12.bufferDeviceAddress, &enabled12.bufferDeviceAddress },
        { "timelineSemaphore", supported12.timelineSemaphore, &enabled12.timelineSemaphore },
        { "descriptorBindingPartiallyBound", supported12.descriptorBindingPartiallyBound, &enabled12.descriptorBindingPartiallyBound },
        { "samplerMirrorClampToEdge", supported12.samplerMirrorClampToEdge, &enabled12.samplerMirrorClampToEdge },
        { "dynamicRendering", supported13.dynamicRendering, &enabled13.dynamicRendering },
        { "synchronization2", supported13.synchronization2, &enabled13.synchronization2 },
        { "shaderDemoteToHelperInvocation", supported13.shaderDemoteToHelperInvocation, &enabled13.shaderDemoteToHelperInvocation },
        { "fragmentShaderPixelInterlock", supportedInterlock.fragmentShaderPixelInterlock, &enabledInterlock.fragmentShaderPixelInterlock },
#ifndef __APPLE__
        // Provides gl_PrimitiveID in fragment shaders. MoltenVK has the built-in without the feature.
        { "geometryShader", supported.features.geometryShader, &enabled.features.geometryShader },
#endif
    };

    for (const FeatureCheck& feature : required)
    {
        if (feature.available != VK_TRUE)
        {
            LOG_WARN(Log::Category::Device, "gpu vulkan: %s lacks the %s feature", vk.properties.deviceName, feature.name);

            return false;
        }

        *feature.enable = VK_TRUE;
    }

    enabled.features.robustBufferAccess = supported.features.robustBufferAccess;
    enabled.features.textureCompressionASTC_LDR = supported.features.textureCompressionASTC_LDR;
    enabled13.subgroupSizeControl = supported13.subgroupSizeControl;
    // Mandatory in Vulkan 1.3; glslang gives memoryBarrierBuffer() a scope that needs it.
    enabled12.vulkanMemoryModel = supported12.vulkanMemoryModel;
    enabled12.vulkanMemoryModelDeviceScope = supported12.vulkanMemoryModelDeviceScope;

    VkPhysicalDeviceProperties2 properties = {};
    VkPhysicalDeviceVulkan11Properties properties11 = {};
    VkPhysicalDeviceVulkan13Properties properties13 = {};

    properties.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    properties11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES;
    properties13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
    properties.pNext = &properties11;
    properties11.pNext = &properties13;
    vkGetPhysicalDeviceProperties2(vk.physical, &properties);

    const VkSubgroupFeatureFlags operations = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                              VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT;
    const VkShaderStageFlags stages = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    const U32 lanes = GpuVulkanGlsl::REQUIRED_SUBGROUP;
    const bool fixed = properties13.minSubgroupSize == lanes && properties13.maxSubgroupSize == lanes;
    const bool selectable = supported13.subgroupSizeControl == VK_TRUE && properties13.minSubgroupSize <= lanes && properties13.maxSubgroupSize >= lanes &&
                            (properties13.requiredSubgroupSizeStages & stages) == stages;
    // Lavapipe's subgroup is as wide as the host's vectors: 4 lanes with 128-bit ones, which is one quad. Its shaders ask for the size.
    const bool quads = vk.software && properties11.subgroupSize >= 4u;

    if ((properties11.subgroupSupportedOperations & operations) != operations || (properties11.subgroupSupportedStages & stages) != stages ||
        (!fixed && !selectable && !quads && properties11.subgroupSize != lanes))
    {
        LOG_WARN(Log::Category::Device, "gpu vulkan: %s subgroups do not fit: size %u (%u-%u), operations 0x%x, stages 0x%x", vk.properties.deviceName,
                 properties11.subgroupSize, properties13.minSubgroupSize, properties13.maxSubgroupSize, properties11.subgroupSupportedOperations,
                 properties11.subgroupSupportedStages);

        return false;
    }

    vk.requestSubgroupSize = !fixed && selectable;
    vk.subgroupSize = properties11.subgroupSize;
    vk.target = vk.software ? GpuVulkanGlsl::CpuTarget() : GpuVulkanGlsl::Target();
    // Off on a GPU unless asked for: other shader text means that every shader in the SPIR-V and pipeline caches is compiled again.
    vk.target.straightLineClears = EnvironmentNumber("DM2Q_GPU_STRAIGHT_CLEARS", vk.target.straightLineClears ? 1u : 0u) != 0u;
    vk.subgroupSizeStages = properties13.requiredSubgroupSizeStages;
    vk.timestampPeriod = static_cast<double>(vk.properties.limits.timestampPeriod);
    std::memcpy(vk.driverUuid, properties11.driverUUID, sizeof(vk.driverUuid));

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queueInfo = {};
    VkDeviceCreateInfo info = {};

    queueInfo.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queueInfo.queueFamilyIndex = vk.family;
    queueInfo.queueCount = 1u;
    queueInfo.pQueuePriorities = &priority;
    info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    info.pNext = &enabled;
    info.queueCreateInfoCount = 1u;
    info.pQueueCreateInfos = &queueInfo;
    info.enabledExtensionCount = static_cast<U32>(extensions.size());
    info.ppEnabledExtensionNames = extensions.data();

    if (!Check(vkCreateDevice(vk.physical, &info, nullptr, &vk.device), "vkCreateDevice")) return false;

    vkGetDeviceQueue(vk.device, vk.family, 0u, &vk.queue);
    vkGetPhysicalDeviceMemoryProperties(vk.physical, &vk.memory);

    const bool copies = EnvironmentNumber(CPU_COPY_ENV, vk.software ? 1u : 0u) != 0u;

    vk.unified = EnvironmentNumber(UNIFIED_ENV, vk.software ? 1u : 0u) != 0u;
    vk.prewarm = EnvironmentNumber(PREWARM_ENV, 1u) != 0u;
    vk.directTargets = EnvironmentNumber(DIRECT_TARGETS_ENV, EnvironmentNumber(SAMPLE_TARGETS_ENV, 1u)) != 0u;
    // A GPU may keep a mutable image in a less compact form, so there it has to be asked for: DM2Q_GPU_DIRECT_RT_SAMPLE=1.
    vk.mutableTargets = vk.directTargets && EnvironmentNumber(DIRECT_TARGETS_ENV, vk.software ? 1u : 0u) != 0u;

    if ((vk.unified || copies) &&
        std::none_of(vk.memory.memoryTypes, vk.memory.memoryTypes + vk.memory.memoryTypeCount,
                     [](const VkMemoryType& type) { return (type.propertyFlags & UNIFIED_MEMORY) == UNIFIED_MEMORY; }))
    {
        LOG_INFO(Log::Category::Device, "gpu vulkan: %s has no cached host memory that is its own; staging as usual", vk.properties.deviceName);
        vk.unified = false;
    }

    vk.hostCopies = vk.unified && copies;

    return true;
}

static bool FormatUsable(VkFormat format, VkFormatFeatureFlags needed)
{
    VkFormatProperties properties = {};

    vkGetPhysicalDeviceFormatProperties(vk.physical, format, &properties);

    return (properties.optimalTilingFeatures & needed) == needed;
}

// ---------------------------------------------------------------------------------------------------------------------------
// Memory
// ---------------------------------------------------------------------------------------------------------------------------

enum class MemoryKind : U32
{
    Buffer = 0,
    Image,
    Upload,
    Readback
};

static constexpr U64 MEMORY_BLOCK_BYTES = 64ull * MIB;

struct MemoryBlock
{
    VkDeviceMemory memory;
    U64 size;
    U8* mapped;
    U32 type;
    MemoryKind kind;
    U32 live;
    std::map<U64, U64> free;
};

struct Allocation
{
    MemoryBlock* block;
    VkDeviceMemory memory;
    U64 offset;
    U64 size;
    U8* mapped;
};

struct Buffer
{
    VkBuffer handle;
    Allocation allocation;
    U64 size;
    U64 address;
    U8* mapped;
};

static std::mutex memoryMutex;
static std::list<MemoryBlock> memoryBlocks;
static std::atomic<U64> vramBytes{ 0u };

static bool OnDevice(MemoryKind kind)
{
    return kind == MemoryKind::Buffer || kind == MemoryKind::Image;
}

static bool Mapped(MemoryKind kind)
{
    return !OnDevice(kind) || (vk.unified && kind == MemoryKind::Buffer);
}

static bool MemoryType(U32 allowed, MemoryKind kind, U32& type)
{
    const VkMemoryPropertyFlags device = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags cached = VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    const bool unified = vk.unified && kind == MemoryKind::Buffer;
    const VkMemoryPropertyFlags needed = unified ? UNIFIED_MEMORY : (OnDevice(kind) ? device : host);
    U32 best = ~0u;

    for (U32 index = 0; index < vk.memory.memoryTypeCount; ++index)
    {
        const VkMemoryPropertyFlags flags = vk.memory.memoryTypes[index].propertyFlags;

        if (((allowed >> index) & 1u) == 0u || (flags & needed) != needed) continue;

        // Keep VRAM out of the small host-visible window, staging out of VRAM, and read back through cached memory only.
        const VkMemoryPropertyFlags unwanted = unified ? 0u : OnDevice(kind) ? host : (kind == MemoryKind::Readback ? device : (device | cached));
        U32 score = 0u;

        for (VkMemoryPropertyFlags bit = 1u; bit <= cached; bit <<= 1)
        {
            if ((flags & unwanted & bit) != 0u) ++score;
        }

        if (kind == MemoryKind::Readback && (flags & cached) == 0u) score += 4u;
        if (score >= best) continue;

        best = score;
        type = index;
    }

    return best != ~0u;
}

static bool CarveBlock(MemoryBlock& block, const VkMemoryRequirements& requirements, Allocation& allocation)
{
    for (auto range = block.free.begin(); range != block.free.end(); ++range)
    {
        const U64 start = AlignUp(range->first, requirements.alignment);
        const U64 end = range->first + range->second;

        if (start + requirements.size > end) continue;

        const U64 before = range->first;

        block.free.erase(range);

        if (start > before) block.free.emplace(before, start - before);
        if (start + requirements.size < end) block.free.emplace(start + requirements.size, end - start - requirements.size);

        ++block.live;
        allocation.block = &block;
        allocation.memory = block.memory;
        allocation.offset = start;
        allocation.size = requirements.size;
        allocation.mapped = block.mapped != nullptr ? block.mapped + start : nullptr;

        return true;
    }

    return false;
}

static bool Allocate(const VkMemoryRequirements& requirements, MemoryKind kind, Allocation& allocation)
{
    std::lock_guard<std::mutex> lock(memoryMutex);
    U32 type = 0u;

    if (!MemoryType(requirements.memoryTypeBits, kind, type)) return false;

    for (MemoryBlock& block : memoryBlocks)
    {
        if (block.kind == kind && block.type == type && CarveBlock(block, requirements, allocation)) return true;
    }

    VkMemoryAllocateFlagsInfo flags = {};
    VkMemoryAllocateInfo info = {};
    MemoryBlock block = {};

    flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    info.pNext = kind == MemoryKind::Buffer ? &flags : nullptr;
    info.memoryTypeIndex = type;
    block.type = type;
    block.kind = kind;

    // Fall back to an exact allocation when VRAM is nearly full.
    const U64 sizes[2] = { std::max(MEMORY_BLOCK_BYTES, requirements.size), requirements.size };
    VkResult result = VK_ERROR_OUT_OF_DEVICE_MEMORY;

    for (U64 size : sizes)
    {
        info.allocationSize = size;
        result = vkAllocateMemory(vk.device, &info, nullptr, &block.memory);

        if (result == VK_SUCCESS) break;
    }

    if (!Check(result, "vkAllocateMemory")) return false;

    block.size = info.allocationSize;
    block.free.emplace(0u, block.size);

    if (Mapped(kind))
    {
        void* mapped = nullptr;

        if (!Check(vkMapMemory(vk.device, block.memory, 0u, VK_WHOLE_SIZE, 0u, &mapped), "vkMapMemory"))
        {
            vkFreeMemory(vk.device, block.memory, nullptr);

            return false;
        }

        block.mapped = static_cast<U8*>(mapped);
    }

    if (OnDevice(kind)) vramBytes += block.size;

    memoryBlocks.push_back(std::move(block));

    return CarveBlock(memoryBlocks.back(), requirements, allocation);
}

static void Free(Allocation& allocation)
{
    if (allocation.block == nullptr) return;

    std::lock_guard<std::mutex> lock(memoryMutex);
    MemoryBlock& block = *allocation.block;
    auto range = block.free.emplace(allocation.offset, allocation.size).first;
    const auto next = std::next(range);

    if (next != block.free.end() && range->first + range->second == next->first)
    {
        range->second += next->second;
        block.free.erase(next);
    }

    if (range != block.free.begin())
    {
        const auto previous = std::prev(range);

        if (previous->first + previous->second == range->first)
        {
            previous->second += range->second;
            block.free.erase(range);
        }
    }

    --block.live;
    allocation = {};

    if (block.live != 0u) return;

    // Keep one empty block of each kind, so that a resource recreated every frame does not reach the driver's allocator.
    const bool spare = std::any_of(memoryBlocks.begin(), memoryBlocks.end(), [&block](const MemoryBlock& entry) {
        return &entry != &block && entry.live == 0u && entry.kind == block.kind && entry.type == block.type;
    });

    if (!spare && block.size <= MEMORY_BLOCK_BYTES) return;

    vkFreeMemory(vk.device, block.memory, nullptr);

    if (OnDevice(block.kind)) vramBytes -= block.size;

    memoryBlocks.remove_if([&block](const MemoryBlock& entry) { return &entry == &block; });
}

static void DestroyBuffer(Buffer& buffer)
{
    if (buffer.handle != VK_NULL_HANDLE) vkDestroyBuffer(vk.device, buffer.handle, nullptr);

    Free(buffer.allocation);
    buffer = {};
}

static bool CreateBuffer(U64 size, MemoryKind kind, Buffer& buffer)
{
    VkBufferCreateInfo info = {};
    VkMemoryRequirements requirements = {};

    buffer = {};
    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = size;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (kind == MemoryKind::Buffer) info.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (!Check(vkCreateBuffer(vk.device, &info, nullptr, &buffer.handle), "vkCreateBuffer")) return false;

    vkGetBufferMemoryRequirements(vk.device, buffer.handle, &requirements);

    if (!Allocate(requirements, kind, buffer.allocation) ||
        !Check(vkBindBufferMemory(vk.device, buffer.handle, buffer.allocation.memory, buffer.allocation.offset), "vkBindBufferMemory"))
    {
        DestroyBuffer(buffer);

        return false;
    }

    buffer.size = size;
    buffer.mapped = buffer.allocation.mapped;

    if (kind == MemoryKind::Buffer)
    {
        VkBufferDeviceAddressInfo address = {};

        address.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        address.buffer = buffer.handle;
        buffer.address = vkGetBufferDeviceAddress(vk.device, &address);

        // The CPU follows the kernels' page table, so a device address has to be the pointer the CPU uses. Lavapipe's are.
        if (vk.hostCopies && buffer.address != reinterpret_cast<U64>(buffer.mapped))
        {
            LOG_INFO(Log::Category::Device, "gpu vulkan: device addresses are not host pointers; copying surfaces on the GPU");
            vk.hostCopies = false;
        }
    }

    return true;
}

// Views of a render target for the shaders that sample it: as it is, as RGBA whatever the order of its channels, and as sRGB.
static constexpr U32 SAMPLED_VIEWS = 3u;

struct Image
{
    VkImage handle;
    VkImageView view;
    // Of a target that can be sampled; made when first needed.
    bool sampled;
    VkImageView sampledViews[SAMPLED_VIEWS];
    VkFormat sampledFormats[SAMPLED_VIEWS];
    Allocation allocation;
    VkFormat format;
    U32 width;
    U32 height;
    bool volume;
    bool initialised;
};

static void DestroyImage(Image& image)
{
    if (image.view != VK_NULL_HANDLE) vkDestroyImageView(vk.device, image.view, nullptr);

    for (const VkImageView view : image.sampledViews)
    {
        if (view != VK_NULL_HANDLE) vkDestroyImageView(vk.device, view, nullptr);
    }

    if (image.handle != VK_NULL_HANDLE) vkDestroyImage(vk.device, image.handle, nullptr);

    Free(image.allocation);
    image = {};
}

struct ImageShape
{
    VkFormat format;
    U32 width;
    U32 height;
    U32 layers;
    U32 levels;
    bool volume;
    bool target;
    bool alphaOnly;
    // A target that shaders should be able to sample as well, if the device can do that.
    bool sampledTarget;
};

static bool CreateImage(const ImageShape& shape, Image& image)
{
    VkImageCreateInfo info = {};
    VkImageViewCreateInfo view = {};
    VkImageFormatProperties limits = {};
    VkMemoryRequirements requirements = {};

    image = {};
    info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    info.imageType = shape.volume ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    info.format = shape.format;
    info.extent = { shape.width, shape.height, shape.volume ? shape.layers : 1u };
    info.mipLevels = shape.levels;
    info.arrayLayers = shape.volume ? 1u : shape.layers;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                 (shape.target ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : VK_IMAGE_USAGE_SAMPLED_BIT);
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    const VkImageCreateFlags sampledFlags = vk.mutableTargets ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0u;

    if (shape.target && shape.sampledTarget &&
        FormatUsable(shape.format, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) &&
        vkGetPhysicalDeviceImageFormatProperties(vk.physical, info.format, info.imageType, info.tiling, info.usage | VK_IMAGE_USAGE_SAMPLED_BIT,
                                                 sampledFlags, &limits) == VK_SUCCESS &&
        info.extent.width <= limits.maxExtent.width && info.extent.height <= limits.maxExtent.height)
    {
        info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        info.flags = sampledFlags;
        image.sampled = true;
    }

    // Guest descriptors can ask for shapes no device supports; creating such an image is undefined behaviour, not an error.
    if (vkGetPhysicalDeviceImageFormatProperties(vk.physical, info.format, info.imageType, info.tiling, info.usage, info.flags, &limits) != VK_SUCCESS) return false;
    if (info.extent.width == 0u || info.extent.height == 0u || info.extent.width > limits.maxExtent.width ||
        info.extent.height > limits.maxExtent.height || info.extent.depth > limits.maxExtent.depth || info.arrayLayers > limits.maxArrayLayers)
    {
        return false;
    }

    U32 levels = 1u;

    for (U32 extent = std::max(std::max(info.extent.width, info.extent.height), info.extent.depth); extent > 1u; extent >>= 1) ++levels;

    if (info.mipLevels == 0u || info.mipLevels > std::min(levels, limits.maxMipLevels)) return false;
    if (!Check(vkCreateImage(vk.device, &info, nullptr, &image.handle), "vkCreateImage")) return false;

    vkGetImageMemoryRequirements(vk.device, image.handle, &requirements);

    if (!Allocate(requirements, MemoryKind::Image, image.allocation) ||
        !Check(vkBindImageMemory(vk.device, image.handle, image.allocation.memory, image.allocation.offset), "vkBindImageMemory"))
    {
        DestroyImage(image);

        return false;
    }

    view.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view.image = image.handle;
    view.viewType = shape.volume ? VK_IMAGE_VIEW_TYPE_3D : (shape.target ? VK_IMAGE_VIEW_TYPE_2D : VK_IMAGE_VIEW_TYPE_2D_ARRAY);
    view.format = shape.format;
    view.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, info.mipLevels, 0u, info.arrayLayers };

    if (shape.alphaOnly) view.components = { VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_R };

    if (!Check(vkCreateImageView(vk.device, &view, nullptr, &image.view), "vkCreateImageView"))
    {
        DestroyImage(image);

        return false;
    }

    image.format = shape.format;
    image.width = shape.width;
    image.height = shape.height;
    image.volume = shape.volume;

    return true;
}

// ---------------------------------------------------------------------------------------------------------------------------
// Tickets, command buffers, transient memory
// ---------------------------------------------------------------------------------------------------------------------------

static constexpr U32 DESCRIPTOR_POOL_SETS = 256u;
static constexpr U32 QUERY_UPLOADED = 2u;
static constexpr U32 QUERY_MARKS = 3u;
static constexpr U32 FRAME_QUERIES = 256u;
static constexpr U32 STORAGE_BINDINGS = 14u;
static constexpr U64 ARENA_CHUNK_BYTES = 8ull * MIB;
static constexpr U64 STORAGE_ALIGNMENT = 256ull;

// A surface copy or fill for the completion thread.
struct HostOperation
{
    bool fill;
    GpuMetalMsl::CopyParams copy;
    GpuMetalMsl::FillParams filling;
};

using HostStep = std::vector<HostOperation>;

struct Frame
{
    VkCommandPool pool;
    VkCommandBuffer prelude;
    // The one of `segments` that is being recorded.
    VkCommandBuffer main;
    // Host step N runs between segments N and N + 1. Without host steps there is one segment.
    std::vector<VkCommandBuffer> segments;
    std::vector<HostStep> hostSteps;
    // Something was recorded after the last host step.
    bool mainUsed;
    bool recorded;
    std::vector<VkDescriptorPool> descriptorPools;
    U32 descriptorPool;
    U32 descriptorSets;
    // The start, the end, the end of the uploads, then one for every change to another kind of work.
    VkQueryPool queries;
    Buffer stamps; // see CopyStamps
    std::vector<Work> marks;
    U64 ticket;
};

struct Slice
{
    VkBuffer buffer;
    U64 offset;
    U64 size;
    U64 address;
    U8* mapped;
};

struct ArenaChunk
{
    Buffer buffer;
    U64 used;
    U64 ticket;
};

// Bump allocator for memory that lives until the current command buffer completes.
struct Arena
{
    MemoryKind kind;
    std::list<ArenaChunk> chunks;
};

struct Retired
{
    U64 ticket;
    Buffer buffer;
    Image image;
};

static std::vector<Frame> frames;
static Frame* frame;
static U32 maxInFlight;
static VkSemaphore timeline;
// Count host steps: the queue has reached one, and the completion thread has finished it.
static VkSemaphore hostReached;
static VkSemaphore hostFinished;
static U64 hostStepCount;
static std::atomic<U64> hostCopyNanos{ 0u };
static std::atomic<U64> hostCopies{ 0u };
static VkDescriptorSetLayout setLayout;
static VkPipelineLayout pipelineLayout;
static Arena stagingArena = { MemoryKind::Upload, {} };
static Arena deviceArena = { MemoryKind::Buffer, {} };
static Arena readbackArena = { MemoryKind::Readback, {} };
static std::deque<Retired> retired;

static U64 nextTicket;
static std::atomic<U64> completedTicket{ 0u };
static std::atomic<void (*)()> completionNotifier{ nullptr };
static std::mutex completionMutex;
static std::condition_variable completionChanged;

static Buffer uploadRing[GpuMetal::UPLOAD_RING];
// The shaders' copy of the ring. In unified memory they read the ring itself.
static Buffer uploadDevice;
static U64 uploadTickets[GpuMetal::UPLOAD_RING];
static U32 uploadSlot;
static U64 uploadUsed;
static bool writingBack;
// Set when a draw could not be encoded because a per-command-buffer resource ran out; submitting and retrying helps.
static bool exhausted;

// The number of the command buffer being recorded. Everything a command buffer has read stays unchanged until the next epoch.
static U64 epoch = 1u;

static bool passOpen;

static U64 CurrentTicket()
{
    return nextTicket + 1u;
}

static bool Reusable(U64 ticket)
{
    // A timed-out ticket can retire on the CPU while hardware still owns its resources.
    if (deviceLost) return false;
    if (GpuMetal::Completed(ticket)) return true;

    // Tagged for a command buffer that was never recorded.
    return ticket > nextTicket && frame == nullptr && uploadUsed == 0u && GpuMetal::Completed(nextTicket);
}

static void EnsureCommandBuffer();

static bool ArenaAllocate(Arena& arena, U64 bytes, U64 alignment, Slice& slice)
{
    EnsureCommandBuffer();

    const U64 wanted = std::max<U64>(bytes, 16u);
    ArenaChunk* found = nullptr;

    for (ArenaChunk& chunk : arena.chunks)
    {
        if (chunk.used != 0u && Reusable(chunk.ticket)) chunk.used = 0u;
        if (found == nullptr && AlignUp(chunk.used, alignment) + wanted <= chunk.buffer.size) found = &chunk;
    }

    if (found == nullptr)
    {
        // Oversized and surplus chunks go before growing further.
        for (auto chunk = arena.chunks.begin(); chunk != arena.chunks.end();)
        {
            if (chunk->used != 0u || (arena.chunks.size() < 4u && chunk->buffer.size <= ARENA_CHUNK_BYTES))
            {
                ++chunk;
                continue;
            }

            DestroyBuffer(chunk->buffer);
            chunk = arena.chunks.erase(chunk);
        }

        ArenaChunk fresh = {};

        if (!CreateBuffer(std::max(ARENA_CHUNK_BYTES, AlignUp(wanted, PAGE)), arena.kind, fresh.buffer)) return false;

        arena.chunks.push_back(fresh);
        found = &arena.chunks.back();
    }

    slice.offset = AlignUp(found->used, alignment);
    slice.buffer = found->buffer.handle;
    slice.size = wanted;
    slice.address = found->buffer.address + slice.offset;
    slice.mapped = found->buffer.mapped != nullptr ? found->buffer.mapped + slice.offset : nullptr;
    found->used = slice.offset + wanted;
    found->ticket = CurrentTicket();

    return true;
}

static void ArenaRelease(Arena& arena)
{
    for (ArenaChunk& chunk : arena.chunks) DestroyBuffer(chunk.buffer);

    arena.chunks.clear();
}

static void RetireBuffer(Buffer& buffer)
{
    if (buffer.handle != VK_NULL_HANDLE) retired.push_back(Retired{ CurrentTicket(), buffer, {} });

    buffer = {};
}

static void RetireImage(Image& image)
{
    if (image.handle != VK_NULL_HANDLE) retired.push_back(Retired{ CurrentTicket(), {}, image });

    image = {};
}

static void CollectRetired()
{
    while (!retired.empty() && Reusable(retired.front().ticket))
    {
        DestroyBuffer(retired.front().buffer);
        DestroyImage(retired.front().image);
        retired.pop_front();
    }
}

static void Barrier(VkCommandBuffer commands, VkPipelineStageFlags2 fromStage, VkAccessFlags2 fromAccess, VkPipelineStageFlags2 stage,
                    VkAccessFlags2 access)
{
    VkMemoryBarrier2 barrier = {};
    VkDependencyInfo dependency = {};

    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
    barrier.srcStageMask = fromStage;
    barrier.srcAccessMask = fromAccess;
    barrier.dstStageMask = stage;
    barrier.dstAccessMask = access;
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.memoryBarrierCount = 1u;
    dependency.pMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(commands, &dependency);
}

static void FullBarrier(VkCommandBuffer commands, VkPipelineStageFlags2 stage, VkAccessFlags2 access)
{
    Barrier(commands, ALL_STAGES, VK_ACCESS_2_MEMORY_WRITE_BIT, stage, access);
}

static bool CreateDescriptorPool(VkDescriptorPool& pool)
{
    const VkDescriptorPoolSize sizes[3] = {
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, DESCRIPTOR_POOL_SETS * STORAGE_BINDINGS },
        { VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, DESCRIPTOR_POOL_SETS * GpuMetalMsl::TEXTURE_SLOTS * 2u },
        { VK_DESCRIPTOR_TYPE_SAMPLER, DESCRIPTOR_POOL_SETS * GpuMetalMsl::NATIVE_SAMPLER_SLOTS },
    };
    VkDescriptorPoolCreateInfo info = {};

    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    info.maxSets = DESCRIPTOR_POOL_SETS;
    info.poolSizeCount = 3u;
    info.pPoolSizes = sizes;

    return Check(vkCreateDescriptorPool(vk.device, &info, nullptr, &pool), "vkCreateDescriptorPool");
}

static VkDescriptorSet NewDescriptorSet()
{
    if (frame->descriptorSets == DESCRIPTOR_POOL_SETS)
    {
        ++frame->descriptorPool;
        frame->descriptorSets = 0u;
    }

    if (frame->descriptorPool == frame->descriptorPools.size())
    {
        VkDescriptorPool pool = VK_NULL_HANDLE;

        if (!CreateDescriptorPool(pool)) return VK_NULL_HANDLE;

        frame->descriptorPools.push_back(pool);
    }

    VkDescriptorSetAllocateInfo info = {};
    VkDescriptorSet set = VK_NULL_HANDLE;

    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    info.descriptorPool = frame->descriptorPools[frame->descriptorPool];
    info.descriptorSetCount = 1u;
    info.pSetLayouts = &setLayout;

    if (!Check(vkAllocateDescriptorSets(vk.device, &info, &set), "vkAllocateDescriptorSets")) return VK_NULL_HANDLE;

    ++frame->descriptorSets;

    return set;
}

static bool CreateLayouts()
{
    VkDescriptorSetLayoutBinding bindings[STORAGE_BINDINGS + 3u] = {};
    VkDescriptorBindingFlags flags[STORAGE_BINDINGS + 3u] = {};
    const VkShaderStageFlags sampling = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    U32 count = 0u;

    for (; count < STORAGE_BINDINGS; ++count)
    {
        bindings[count] = { count, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, sampling, nullptr };
    }

    bindings[GpuVulkanGlsl::BINDING_CORNERS].stageFlags |= VK_SHADER_STAGE_VERTEX_BIT;
    bindings[count++] = { GpuVulkanGlsl::BINDING_TEXTURES, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, GpuMetalMsl::TEXTURE_SLOTS, sampling, nullptr };
    bindings[count++] = { GpuVulkanGlsl::BINDING_VOLUMES, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, GpuMetalMsl::TEXTURE_SLOTS, sampling, nullptr };
    bindings[count++] = { GpuVulkanGlsl::BINDING_SAMPLERS, VK_DESCRIPTOR_TYPE_SAMPLER, GpuMetalMsl::NATIVE_SAMPLER_SLOTS, sampling, nullptr };

    for (VkDescriptorBindingFlags& flag : flags) flag = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT;

    VkDescriptorSetLayoutBindingFlagsCreateInfo flagInfo = {};
    VkDescriptorSetLayoutCreateInfo info = {};

    flagInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO;
    flagInfo.bindingCount = count;
    flagInfo.pBindingFlags = flags;
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    info.pNext = &flagInfo;
    info.bindingCount = count;
    info.pBindings = bindings;

    if (!Check(vkCreateDescriptorSetLayout(vk.device, &info, nullptr, &setLayout), "vkCreateDescriptorSetLayout")) return false;

    const VkPushConstantRange constants = { VK_SHADER_STAGE_VERTEX_BIT, 0u, sizeof(GpuMetalMsl::VertexParams) };
    VkPipelineLayoutCreateInfo layout = {};

    layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layout.setLayoutCount = 1u;
    layout.pSetLayouts = &setLayout;
    layout.pushConstantRangeCount = 1u;
    layout.pPushConstantRanges = &constants;

    return Check(vkCreatePipelineLayout(vk.device, &layout, nullptr, &pipelineLayout), "vkCreatePipelineLayout");
}

// vkGetQueryPoolResults of Lavapipe first waits until the queue is idle, whatever the flags say. The completion thread must never do that:
// a later command buffer in the queue may wait for a host step, which only that thread can do. There, the command buffer copies its own
// timestamps into host memory instead, on Lavapipe's queue thread and without a wait for anything behind it.
static bool CreateStamps(U32 count, Buffer& stamps)
{
    return !vk.software || CreateBuffer(count * sizeof(U64), MemoryKind::Readback, stamps);
}

// After the last timestamp of a submission. `count` is how many it wrote.
static void CopyStamps(VkCommandBuffer commands, VkQueryPool queries, U32 count, const Buffer& stamps)
{
    if (stamps.handle == VK_NULL_HANDLE) return;

    vkCmdCopyQueryPoolResults(commands, queries, 0u, count, stamps.handle, 0u, sizeof(U64), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    FullBarrier(commands, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
}

// The submission has finished. False if there are no timestamps.
static bool ReadStamps(VkQueryPool queries, U32 count, const Buffer& copied, U64* stamps)
{
    if (copied.mapped != nullptr)
    {
        std::memcpy(stamps, copied.mapped, count * sizeof(U64));

        return true;
    }

    return queries != VK_NULL_HANDLE &&
           vkGetQueryPoolResults(vk.device, queries, 0u, count, count * sizeof(U64), stamps, sizeof(U64), VK_QUERY_RESULT_64_BIT) == VK_SUCCESS;
}

static bool CreateFrames()
{
    VkSemaphoreTypeCreateInfo type = {};
    VkSemaphoreCreateInfo semaphore = {};

    type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    semaphore.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    semaphore.pNext = &type;

    for (VkSemaphore* created : { &timeline, &hostReached, &hostFinished })
    {
        if (!Check(vkCreateSemaphore(vk.device, &semaphore, nullptr, created), "vkCreateSemaphore")) return false;
    }

    frames.resize(maxInFlight + 1u);

    for (Frame& entry : frames)
    {
        VkCommandPoolCreateInfo pool = {};
        VkCommandBufferAllocateInfo allocate = {};
        VkQueryPoolCreateInfo queries = {};
        VkCommandBuffer buffers[2] = {};

        entry = {};
        pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        pool.queueFamilyIndex = vk.family;

        if (!Check(vkCreateCommandPool(vk.device, &pool, nullptr, &entry.pool), "vkCreateCommandPool")) return false;

        allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocate.commandPool = entry.pool;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 2u;

        if (!Check(vkAllocateCommandBuffers(vk.device, &allocate, buffers), "vkAllocateCommandBuffers")) return false;

        entry.prelude = buffers[0];
        entry.main = buffers[1];
        entry.segments.push_back(buffers[1]);

        if (vk.timestampMask == 0u) continue;

        queries.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        queries.queryType = VK_QUERY_TYPE_TIMESTAMP;
        queries.queryCount = FRAME_QUERIES;

        if (!Check(vkCreateQueryPool(vk.device, &queries, nullptr, &entry.queries), "vkCreateQueryPool") ||
            !CreateStamps(FRAME_QUERIES, entry.stamps))
        {
            return false;
        }
    }

    return true;
}

static void EnsureCommandBuffer()
{
    if (frame != nullptr) return;

    GpuMetal::WaitForTicket(uploadTickets[uploadSlot]);

    // Pacing: one phone never queues more than maxInFlight command buffers on a GPU it shares with others.
    if (nextTicket >= maxInFlight) GpuMetal::WaitForTicket(nextTicket + 1u - maxInFlight);

    Frame* free = nullptr;

    for (Frame& entry : frames)
    {
        if (free == nullptr || entry.ticket < free->ticket) free = &entry;
    }

    GpuMetal::WaitForTicket(free->ticket);
    CollectRetired();
    frame = free;
    frame->descriptorPool = 0u;
    frame->descriptorSets = 0u;
    frame->marks.clear();
    frame->main = frame->segments.front();
    frame->hostSteps.clear();
    frame->mainUsed = false;
    frame->recorded = true;
    Check(vkResetCommandPool(vk.device, frame->pool, 0u), "vkResetCommandPool");

    for (VkDescriptorPool pool : frame->descriptorPools) vkResetDescriptorPool(vk.device, pool, 0u);

    VkCommandBufferBeginInfo begin = {};

    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    Check(vkBeginCommandBuffer(frame->prelude, &begin), "vkBeginCommandBuffer");
    Check(vkBeginCommandBuffer(frame->main, &begin), "vkBeginCommandBuffer");
    FullBarrier(frame->prelude, ALL_STAGES, ALL_ACCESS);

    if (frame->queries != VK_NULL_HANDLE)
    {
        vkCmdResetQueryPool(frame->prelude, frame->queries, 0u, FRAME_QUERIES);
        // After the barrier, so that time spent behind the previous command buffer is not counted.
        vkCmdWriteTimestamp2(frame->prelude, ALL_STAGES, frame->queries, 0u);
    }

    ++counters.commandBuffers;
}

static VkImageView openAttachments[GpuDraw::MAX_TARGETS];
static bool openColorless;
static U32 openWidth;
static U32 openHeight;
static bool openGmemDepth;
static I32 openDepthShiftX;
static I32 openDepthShiftY;

static void ClosePass()
{
    if (!passOpen) return;

    vkCmdEndRendering(frame->main);
    passOpen = false;
    openGmemDepth = false;

    for (VkImageView& attachment : openAttachments) attachment = VK_NULL_HANDLE;
}

// Commands recorded from here on are of this kind. Once the queries run out, the rest counts as the last one.
static void MarkWork(Work work)
{
    if (frame->queries == VK_NULL_HANDLE || (!frame->marks.empty() && frame->marks.back() == work) ||
        QUERY_MARKS + frame->marks.size() >= FRAME_QUERIES) return;

    vkCmdWriteTimestamp2(frame->main, ALL_STAGES, frame->queries, QUERY_MARKS + static_cast<U32>(frame->marks.size()));
    frame->marks.push_back(work);
}

// Starts a group of compute or transfer commands that has to see everything recorded before it.
static VkCommandBuffer BeginOperation(Work work)
{
    EnsureCommandBuffer();
    ClosePass();
    FullBarrier(frame->main, ALL_STAGES, ALL_ACCESS);
    MarkWork(work);
    frame->mainUsed = true;

    return frame->main;
}

// Ends the segment being recorded, so that the CPU can work on what it leaves behind, and starts the next one.
static bool BeginHostStep()
{
    const std::size_t next = frame->hostSteps.size() + 1u;

    if (frame->segments.size() <= next)
    {
        VkCommandBufferAllocateInfo allocate = {};
        VkCommandBuffer fresh = VK_NULL_HANDLE;

        allocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        allocate.commandPool = frame->pool;
        allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocate.commandBufferCount = 1u;

        if (!Check(vkAllocateCommandBuffers(vk.device, &allocate, &fresh), "vkAllocateCommandBuffers")) return false;

        frame->segments.push_back(fresh);
    }

    ClosePass();
    FullBarrier(frame->main, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT | VK_ACCESS_2_HOST_WRITE_BIT);
    // The time until the next segment marks other work is the copies'.
    MarkWork(Work::Copy);
    frame->recorded = Check(vkEndCommandBuffer(frame->main), "vkEndCommandBuffer") && frame->recorded;

    VkCommandBufferBeginInfo begin = {};

    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    frame->main = frame->segments[next];
    frame->recorded = Check(vkBeginCommandBuffer(frame->main, &begin), "vkBeginCommandBuffer") && frame->recorded;
    Barrier(frame->main, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_WRITE_BIT, ALL_STAGES, ALL_ACCESS);
    frame->hostSteps.emplace_back();
    frame->mainUsed = false;

    return true;
}

// Runs after everything recorded so far, and before everything recorded from here on.
static bool QueueHostOperation(const HostOperation& operation)
{
    EnsureCommandBuffer();

    if ((frame->hostSteps.empty() || frame->mainUsed) && !BeginHostStep()) return false;

    frame->hostSteps.back().push_back(operation);

    return true;
}

static bool Upload(U64 bytes, U64 alignment, U64& offset)
{
    const U64 start = AlignUp(uploadUsed, alignment);
    const U64 limit = writingBack ? GpuMetal::UPLOAD_BYTES : GpuMetal::UPLOAD_BYTES - GpuMetal::UPLOAD_RESERVE;

    if (start + bytes > limit)
    {
        exhausted = true;

        return false;
    }

    GpuMetal::WaitForTicket(uploadTickets[uploadSlot]);
    if (deviceLost) return false;
    offset = start;
    uploadUsed = start + bytes;

    return true;
}

static U8* UploadPointer(U64 offset)
{
    return uploadRing[uploadSlot].mapped + offset;
}

static bool UploadData(const void* data, U64 bytes, U64 alignment, U64& offset)
{
    if (!Upload(bytes == 0u ? 16u : bytes, alignment, offset)) return false;
    if (bytes != 0u) std::memcpy(UploadPointer(offset), data, bytes);

    return true;
}

// What the shaders of this command buffer read.
static const Buffer& UploadSource()
{
    return vk.unified ? uploadRing[uploadSlot] : uploadDevice;
}

static Slice UploadSlice(U64 offset, U64 bytes)
{
    const Buffer& source = UploadSource();

    return Slice{ source.handle, offset, std::max<U64>(bytes, 16u), source.address + offset, nullptr };
}

static Slice PagesSlice()
{
    const Buffer& source = UploadSource();

    return Slice{ source.handle, 0u, source.size, source.address, nullptr };
}

struct Binding
{
    U32 binding;
    Slice slice;
};

struct BoundTexture
{
    VkImageView view;
    bool volume;
};

static VkDescriptorSet BindSet(VkPipelineBindPoint point, const Binding* bindings, U32 count, const BoundTexture* textures, const VkSampler* samplers)
{
    VkDescriptorBufferInfo buffers[STORAGE_BINDINGS] = {};
    VkDescriptorImageInfo images[GpuMetalMsl::TEXTURE_SLOTS + GpuMetalMsl::NATIVE_SAMPLER_SLOTS] = {};
    VkWriteDescriptorSet writes[STORAGE_BINDINGS + GpuMetalMsl::TEXTURE_SLOTS + GpuMetalMsl::NATIVE_SAMPLER_SLOTS] = {};
    const VkDescriptorSet set = NewDescriptorSet();
    U32 writeCount = 0u;
    U32 imageCount = 0u;

    if (set == VK_NULL_HANDLE) return VK_NULL_HANDLE;

    const auto next = [&](U32 binding, U32 element, VkDescriptorType type) -> VkWriteDescriptorSet& {
        VkWriteDescriptorSet& write = writes[writeCount++];

        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.dstBinding = binding;
        write.dstArrayElement = element;
        write.descriptorCount = 1u;
        write.descriptorType = type;

        return write;
    };

    for (U32 index = 0; index < count; ++index)
    {
        buffers[index] = { bindings[index].slice.buffer, bindings[index].slice.offset, bindings[index].slice.size };
        next(bindings[index].binding, 0u, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER).pBufferInfo = &buffers[index];
    }

    for (U32 slot = 0; textures != nullptr && slot < GpuMetalMsl::TEXTURE_SLOTS; ++slot)
    {
        if (textures[slot].view == VK_NULL_HANDLE) continue;

        VkDescriptorImageInfo& image = images[imageCount++];

        image.imageView = textures[slot].view;
        image.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        next(textures[slot].volume ? GpuVulkanGlsl::BINDING_VOLUMES : GpuVulkanGlsl::BINDING_TEXTURES, slot, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE).pImageInfo = &image;
    }

    for (U32 slot = 0; samplers != nullptr && slot < GpuMetalMsl::NATIVE_SAMPLER_SLOTS; ++slot)
    {
        if (samplers[slot] == VK_NULL_HANDLE) continue;

        VkDescriptorImageInfo& image = images[imageCount++];

        image.sampler = samplers[slot];
        next(GpuVulkanGlsl::BINDING_SAMPLERS, slot, VK_DESCRIPTOR_TYPE_SAMPLER).pImageInfo = &image;
    }

    vkUpdateDescriptorSets(vk.device, writeCount, writes, 0u, nullptr);
    vkCmdBindDescriptorSets(frame->main, point, pipelineLayout, GpuVulkanGlsl::DESCRIPTOR_SET, 1u, &set, 0u, nullptr);

    return set;
}

// ---------------------------------------------------------------------------------------------------------------------------
// Shader compilation
// ---------------------------------------------------------------------------------------------------------------------------

enum class BuildState : U32
{
    Pending = 0,
    Ready,
    Failed
};

struct Module
{
    // Of the source; only computed for the list of pipelines to prewarm.
    std::once_flag keyOnce;
    std::string key;
    GpuVulkanGlsl::Stage stage;
    std::string source;
    std::string name;
    std::once_flag once;
    VkShaderModule handle;
};

struct WarmPipeline;

struct Pipeline
{
    WarmPipeline* warm = nullptr; // set before `state` if the pipeline belongs on the list of those to prewarm
    std::atomic<BuildState> state{ BuildState::Pending };
    VkPipeline handle = VK_NULL_HANDLE;
    // Only the encoding thread uses these.
    mutable bool waited = false;      // a draw has spent its wait on this build
    mutable U64 waitedNanos = 0u;     // what all draws together have waited for it
    mutable U64 softwareNanos = 0u;   // the estimated cost of the draws that went to software meanwhile
};

struct BuildJob
{
    std::shared_ptr<Module> module;
    Pipeline* pipeline;
    U64 queuedNanos;
    bool compute;
    // Graphics state.
    bool nativeOnly;
    U32 attachmentCount;
    VkFormat formats[GpuDraw::MAX_TARGETS];
    VkPipelineColorBlendAttachmentState blend[GpuDraw::MAX_TARGETS];
};

// ---------------------------------------------------------------------------------------------------------------------------
// Prewarming: Lavapipe has no use for a pipeline cache, so a restored phone would wait up to a second for each pipeline that its first
// frames need. A GPU driver has its cache, but still reads the SPIR-V and creates the pipeline while the draw waits. A list of the pipelines used lately, kept next to their SPIR-V, lets other threads build them before anybody asks.
// ---------------------------------------------------------------------------------------------------------------------------

static constexpr const char* PREWARM_FILE = "/prewarm.bin";
static constexpr U8 PREWARM_MAGIC[8] = { 'D', 'M', '2', 'Q', 'W', 'A', 'R', 'M' };
// Bump when CreateGraphicsPipeline, CreateComputePipeline or the pipeline layout change.
static constexpr U32 PREWARM_VERSION = 2u;
// An unused pipeline costs about 1 MiB and 0.1 s of a thread, so a full list costs 130 MiB and 13 s at worst.
static constexpr U32 PREWARM_ENTRIES = 128u;
static constexpr U64 PREWARM_SPIRV_BYTES = 16ull * MIB;
static constexpr U32 PREWARM_KEY_BYTES = 64u;
static constexpr U32 BLEND_WORDS = 8u;

// All that CreateGraphicsPipeline or CreateComputePipeline make a pipeline from, and the form of an entry in the file.
struct Recipe
{
    char key[PREWARM_KEY_BYTES]; // of the SPIR-V, as in SpirvCacheKey
    U32 compute;
    U32 nativeOnly;
    U32 attachmentCount;
    U32 formats[GpuDraw::MAX_TARGETS];
    U32 blend[GpuDraw::MAX_TARGETS][BLEND_WORDS];
};

struct PrewarmHeader
{
    U8 magic[8];
    U32 version;
    U32 count;
    char context[PREWARM_KEY_BYTES]; // PrewarmContext()
    U64 checksum;                    // of the whole file with 0 here
};

static_assert(sizeof(VkPipelineColorBlendAttachmentState) == BLEND_WORDS * sizeof(U32) && sizeof(VkFormat) == sizeof(U32));
static_assert(offsetof(VkPipelineColorBlendAttachmentState, blendEnable) == 0u && offsetof(VkPipelineColorBlendAttachmentState, srcColorBlendFactor) == 4u &&
              offsetof(VkPipelineColorBlendAttachmentState, dstColorBlendFactor) == 8u && offsetof(VkPipelineColorBlendAttachmentState, colorBlendOp) == 12u &&
              offsetof(VkPipelineColorBlendAttachmentState, srcAlphaBlendFactor) == 16u && offsetof(VkPipelineColorBlendAttachmentState, dstAlphaBlendFactor) == 20u &&
              offsetof(VkPipelineColorBlendAttachmentState, alphaBlendOp) == 24u && offsetof(VkPipelineColorBlendAttachmentState, colorWriteMask) == 28u);
static_assert(sizeof(Recipe) == PREWARM_KEY_BYTES + 3u * sizeof(U32) + GpuDraw::MAX_TARGETS * (1u + BLEND_WORDS) * sizeof(U32));
static_assert(sizeof(PrewarmHeader) == 24u + PREWARM_KEY_BYTES);

static constexpr U64 PREWARM_FILE_BYTES = sizeof(PrewarmHeader) + PREWARM_ENTRIES * sizeof(Recipe);

enum class WarmState : U32
{
    Queued = 0, // On the list; nobody has started on it
    Building,
    Ready,
    Failed
};

struct WarmPipeline
{
    Recipe recipe;
    WarmState state;
    bool listed;    // came from the file
    bool prewarmed; // built, or being built, before a draw asked
    U64 order;
    VkPipeline handle;
    // Requests that came while it was being built.
    std::vector<BuildJob> joined;
    std::atomic<U64> lastUsed;
};

static std::string prewarmPath;
static std::atomic<U64> warmClock{ 0u };
static std::atomic<U64> prewarmed{ 0u };
static std::atomic<U64> prewarmHits{ 0u };
static std::atomic<U64> prewarmNanos{ 0u };
// All under buildMutex. Pipelines live as long as the device, so nothing is ever taken out of the map.
static std::unordered_map<std::string, std::unique_ptr<WarmPipeline>> warmPipelines;
static std::deque<WarmPipeline*> prewarmQueue;
static U64 prewarmSpirvBytes;
static std::string prewarmContext; // empty until the list has been read, and nothing is saved before
static U64 savedWarm;
static U64 savedWarmClock;
static U64 savedWarmNanos;
static bool savingWarmFailed;
// Prewarming starts no build while a draw's request waits for a thread, or while so many builds are going on, those for draws included. It does
// not stop for a single one: draws mostly ask for one pipeline at a time, and with a full stop only 7 to 16 of the 29 in a capture of Settings
// were built in time instead of 20.
static constexpr U32 PREWARM_BUILDS = 3u;
static U32 drawBuilds;
static U32 warmBuilds;
static std::condition_variable prewarmTurn;

static U64 PrewarmChecksum(const U8* data, std::size_t bytes)
{
    U64 hash = 0xCBF29CE484222325ull;

    for (std::size_t index = 0u; index < bytes; ++index) hash = (hash ^ data[index]) * 0x100000001B3ull;

    return hash;
}

// Whether RenderPipeline or EnqueueCompute could have asked for this. The file may hold anything.
static bool ValidRecipe(const Recipe& recipe)
{
    static constexpr U32 FORMATS[] = {
        VK_FORMAT_R8G8B8A8_UNORM,     VK_FORMAT_B8G8R8A8_UNORM,          VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_R8_UNORM,
        VK_FORMAT_R16_UNORM,          VK_FORMAT_R16G16_UNORM,            VK_FORMAT_R16G16B16A16_UNORM,       VK_FORMAT_R16_SFLOAT,
        VK_FORMAT_R16G16_SFLOAT,      VK_FORMAT_R16G16B16A16_SFLOAT,     VK_FORMAT_R32_SFLOAT,               VK_FORMAT_R32G32_SFLOAT,
        VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_B10G11R11_UFLOAT_PACK32
    };

    for (const char digit : recipe.key)
    {
        if (!((digit >= '0' && digit <= '9') || (digit >= 'a' && digit <= 'f'))) return false;
    }

    if (recipe.compute > 1u || recipe.nativeOnly > 1u || recipe.attachmentCount > GpuDraw::MAX_TARGETS) return false;
    if (recipe.compute != 0u && (recipe.nativeOnly != 0u || recipe.attachmentCount != 0u)) return false;

    for (U32 index = 0; index < GpuDraw::MAX_TARGETS; ++index)
    {
        // As numbers: an enum must not hold a value that is out of its range. The order is that of VkPipelineColorBlendAttachmentState.
        const auto& [enable, sourceColor, destinationColor, colorOperation, sourceAlpha, destinationAlpha, alphaOperation, mask] = recipe.blend[index];
        const U32 format = recipe.formats[index];

        if (format == VK_FORMAT_UNDEFINED)
        {
            // Unused, or a gap between targets.
            if ((enable | sourceColor | destinationColor | colorOperation | sourceAlpha | destinationAlpha | alphaOperation | mask) != 0u) return false;
            if (index + 1u == recipe.attachmentCount) return false;

            continue;
        }

        if (index >= recipe.attachmentCount || std::find(std::begin(FORMATS), std::end(FORMATS), format) == std::end(FORMATS)) return false;

        for (const U32 factor : { sourceColor, destinationColor, sourceAlpha, destinationAlpha })
        {
            if (factor > VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA) return false;
            if (factor >= VK_BLEND_FACTOR_SRC1_COLOR && recipe.attachmentCount != 1u) return false;
        }

        if (enable > VK_TRUE || colorOperation > VK_BLEND_OP_MAX || alphaOperation > VK_BLEND_OP_MAX || mask > 0xFu) return false;
    }

    return true;
}

// Two recipes for the same pipeline have the same identity.
static std::string RecipeIdentity(const Recipe& recipe)
{
    return std::string(reinterpret_cast<const char*>(&recipe), sizeof(recipe));
}

static std::vector<U8> PackRecipes(const std::vector<Recipe>& recipes, const std::string& context)
{
    PrewarmHeader header = {};
    const std::size_t count = std::min<std::size_t>(recipes.size(), PREWARM_ENTRIES);
    std::vector<U8> data(sizeof(header) + count * sizeof(Recipe));

    if (context.size() != sizeof(header.context)) return {};

    std::memcpy(header.magic, PREWARM_MAGIC, sizeof(header.magic));
    header.version = PREWARM_VERSION;
    header.count = static_cast<U32>(count);
    std::memcpy(header.context, context.data(), sizeof(header.context));
    std::memcpy(data.data(), &header, sizeof(header));
    if (count != 0u) std::memcpy(data.data() + sizeof(header), recipes.data(), count * sizeof(Recipe));
    header.checksum = PrewarmChecksum(data.data(), data.size());
    std::memcpy(data.data(), &header, sizeof(header));

    return data;
}

// The entries of a list without the invalid ones, or none if the file is damaged or was made for something else.
static std::vector<Recipe> ParseRecipes(std::vector<U8> data, const std::string& context)
{
    PrewarmHeader header = {};

    if (data.size() < sizeof(header) || data.size() > PREWARM_FILE_BYTES) return {};

    std::memcpy(&header, data.data(), sizeof(header));

    if (std::memcmp(header.magic, PREWARM_MAGIC, sizeof(header.magic)) != 0 || header.version != PREWARM_VERSION || header.count > PREWARM_ENTRIES ||
        data.size() != sizeof(header) + header.count * sizeof(Recipe) || context.size() != sizeof(header.context) ||
        std::memcmp(header.context, context.data(), sizeof(header.context)) != 0)
    {
        return {};
    }

    const U64 checksum = std::exchange(header.checksum, 0u);

    std::memcpy(data.data(), &header, sizeof(header));

    if (PrewarmChecksum(data.data(), data.size()) != checksum) return {};

    std::vector<Recipe> recipes(header.count);

    if (header.count != 0u) std::memcpy(recipes.data(), data.data() + sizeof(header), header.count * sizeof(Recipe));

    std::erase_if(recipes, [](const Recipe& recipe) { return !ValidRecipe(recipe); });

    return recipes;
}

// Whether the module has one entry point, "main", for that stage. The driver does not check.
static bool SpirvIsFor(const std::vector<U32>& words, bool compute)
{
    static constexpr U32 HEADER_WORDS = 5u;
    static constexpr U32 OP_ENTRY_POINT = 15u;
    static constexpr U32 MODEL_FRAGMENT = 4u;
    static constexpr U32 MODEL_COMPUTE = 5u;
    static constexpr U32 MAIN = 0x6E69616Du;
    U32 found = 0u;

    for (std::size_t at = HEADER_WORDS; at < words.size();)
    {
        const std::size_t length = words[at] >> 16;

        if (length == 0u || length > words.size() - at) return false;

        if ((words[at] & 0xFFFFu) == OP_ENTRY_POINT)
        {
            if (length < 5u || words[at + 1u] != (compute ? MODEL_COMPUTE : MODEL_FRAGMENT) || words[at + 3u] != MAIN || words[at + 4u] != 0u) return false;

            ++found;
        }

        at += length;
    }

    return found == 1u;
}


// Guards the opening, saving and closing of the cache, not its use by pipeline creation, which the driver synchronizes.
// Never take it with buildMutex held, nor the other way round.
static std::mutex saveMutex;
static bool pipelineCacheClosed;
static VkPipelineCache pipelineCache;
static std::string pipelineCachePath;
static std::atomic<U64> pipelinesBuilt{ 0u };
static std::atomic<U64> spirvHits{ 0u };
static std::shared_ptr<Module> vertexModule;

static std::mutex buildMutex;
static std::condition_variable buildReady;
static std::condition_variable buildDone;
static std::deque<BuildJob> buildJobs;
static std::vector<std::thread> buildThreads;
static bool buildStopping;
static U64 savedPipelines;
static constexpr U64 SAVE_RETRY_NANOS = 60000000000ull;
static U64 savedNanos;
static bool saveFailed;

static std::string AdaptGlslForDevice(const std::string& source)
{
    if (vk.hasSubgroupUniformControlFlow) return source;
    std::string out = source;
    for (const char* needle : { "#extension GL_EXT_subgroup_uniform_control_flow : require\n", " [[subgroup_uniform_control_flow]]" })
    {
        const std::size_t len = std::strlen(needle);
        std::size_t pos = 0;
        while ((pos = out.find(needle, pos)) != std::string::npos) out.erase(pos, len);
    }
    return out;
}

// Writes SPIR-V to disk on a thread of its own. A store ends with an fsync, and the draw that waits for the shader has no use for it.
struct SpirvStore
{
    std::string key;
    std::vector<U32> words;
};

static constexpr std::size_t SPIRV_STORES = 64u;
static constexpr U64 SPIRV_DRAIN_NANOS = 3000000000ull; // how long a save waits for them
static std::mutex storeMutex; // taken last, with nothing else locked under it
static std::condition_variable storeReady;
static std::condition_variable storeDone;
static std::deque<SpirvStore> spirvStores;
static bool storeRunning; // the thread takes stores; without it, or with a full queue, the caller writes the file itself
static bool storeBusy;
static std::thread storeThread;

static void WriteSpirv(const SpirvStore& store)
{
    const U64 began = HostNanos();

    static_cast<void>(GpuVulkanGlsl::StoreCachedSpirv(store.key, store.words)); // it is only a cache
    AddStage(Stage::Store, HostNanos() - began);
}

static void StoreSpirv(std::string key, std::vector<U32> words)
{
    SpirvStore store = { std::move(key), std::move(words) };

    {
        std::lock_guard<std::mutex> lock(storeMutex);

        if (storeRunning && spirvStores.size() < SPIRV_STORES)
        {
            spirvStores.push_back(std::move(store));
            storeReady.notify_one();

            return;
        }
    }

    WriteSpirv(store);
}

// Ends once it is told to stop and has written everything.
static void StoreWorker()
{
    std::unique_lock<std::mutex> lock(storeMutex);

    while (true)
    {
        storeReady.wait(lock, [] { return !storeRunning || !spirvStores.empty(); });

        if (spirvStores.empty()) return;

        const SpirvStore store = std::move(spirvStores.front());

        spirvStores.pop_front();
        storeBusy = true;
        lock.unlock();
        WriteSpirv(store);
        lock.lock();
        storeBusy = false;
        storeDone.notify_all();
    }
}

static void StartSpirvStores()
{
    {
        std::lock_guard<std::mutex> lock(storeMutex);

        storeRunning = true;
    }

    storeThread = std::thread(StoreWorker);
}

static void StopSpirvStores()
{
    {
        std::lock_guard<std::mutex> lock(storeMutex);

        storeRunning = false;
        storeReady.notify_all();
    }

    if (storeThread.joinable()) storeThread.join();
}

// Whether everything that was compiled is on disk now.
static bool DrainSpirvStores(U64 limitNanos)
{
    std::unique_lock<std::mutex> lock(storeMutex);

    return storeDone.wait_for(lock, std::chrono::nanoseconds(limitNanos), [] { return spirvStores.empty() && !storeBusy; });
}

static bool Compile(GpuVulkanGlsl::Stage stage, const std::string& rawSource, const char* name, std::vector<U32>& words, std::string& error)
{
    const std::string source = AdaptGlslForDevice(rawSource);
    std::string key;

    {
        const StageTimer timer(Stage::Lookup);

        key = GpuVulkanGlsl::SpirvCacheKey(stage, source);

        if (GpuVulkanGlsl::LoadCachedSpirv(key, words))
        {
            spirvHits.fetch_add(1u, std::memory_order_relaxed);

            return true;
        }
    }

    glslangRuns.fetch_add(1u, std::memory_order_relaxed);

    {
        const StageTimer timer(Stage::Glslang);

        if (!GpuVulkanGlsl::TranslateSpirv(stage, source, name, words, error)) return false;
    }

    StoreSpirv(std::move(key), words);

    return true;
}

static VkShaderModule CreateModule(GpuVulkanGlsl::Stage stage, const std::string& source, const char* name)
{
    std::vector<U32> words;
    std::string error;
    VkShaderModuleCreateInfo info = {};
    VkShaderModule module = VK_NULL_HANDLE;

    if (!Compile(stage, source, name, words, error))
    {
        LOG_WARN(Log::Category::Device, "gpu vulkan: shader %s failed to compile: %.600s", name, error.c_str());

        return VK_NULL_HANDLE;
    }

    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = words.size() * sizeof(U32);
    info.pCode = words.data();

    const StageTimer timer(Stage::Module);

    Check(vkCreateShaderModule(vk.device, &info, nullptr, &module), "vkCreateShaderModule");

    return module;
}

static const std::string& ModuleKey(Module& module)
{
    std::call_once(module.keyOnce, [&module] { module.key = GpuVulkanGlsl::SpirvCacheKey(module.stage, AdaptGlslForDevice(module.source)); });

    return module.key;
}

static VkShaderModule ModuleHandle(Module& module)
{
    // The source is gone afterwards.
    if (vk.prewarm) ModuleKey(module);

    std::call_once(module.once, [&module] {
        module.handle = CreateModule(module.stage, module.source, module.name.c_str());
        module.source = std::string();
    });

    return module.handle;
}

static std::shared_ptr<Module> NewModule(GpuVulkanGlsl::Stage stage, std::string source, std::string name)
{
    std::shared_ptr<Module> module = std::make_shared<Module>();

    module->stage = stage;
    module->source = std::move(source);
    module->name = std::move(name);
    module->handle = VK_NULL_HANDLE;

    return module;
}

static VkPipelineShaderStageCreateInfo StageInfo(VkShaderStageFlagBits stage, VkShaderModule module,
                                                 VkPipelineShaderStageRequiredSubgroupSizeCreateInfo& subgroup)
{
    VkPipelineShaderStageCreateInfo info = {};

    info.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage = stage;
    info.module = module;
    info.pName = "main";

    if (vk.requestSubgroupSize && (vk.subgroupSizeStages & stage) != 0u)
    {
        subgroup = {};
        subgroup.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        subgroup.requiredSubgroupSize = GpuVulkanGlsl::REQUIRED_SUBGROUP;
        info.pNext = &subgroup;
    }

    return info;
}

static VkPipeline CreateComputePipeline(VkShaderModule module)
{
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup = {};
    VkComputePipelineCreateInfo info = {};
    VkPipeline pipeline = VK_NULL_HANDLE;

    if (module == VK_NULL_HANDLE) return VK_NULL_HANDLE;

    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage = StageInfo(VK_SHADER_STAGE_COMPUTE_BIT, module, subgroup);
    info.layout = pipelineLayout;
    info.basePipelineIndex = -1;

    const StageTimer timer(Stage::Pipeline);

    Check(vkCreateComputePipelines(vk.device, pipelineCache, 1u, &info, nullptr, &pipeline), "vkCreateComputePipelines");

    return pipeline;
}

static VkPipeline CreateGraphicsPipeline(const BuildJob& job)
{
    const VkShaderModule vertex = ModuleHandle(*vertexModule);
    const VkShaderModule fragment = ModuleHandle(*job.module);

    if (vertex == VK_NULL_HANDLE || fragment == VK_NULL_HANDLE) return VK_NULL_HANDLE;

    const VkBool32 nativeOnly = job.nativeOnly ? VK_TRUE : VK_FALSE;
    const VkSpecializationMapEntry entry = { GpuVulkanGlsl::SPEC_NATIVE_ONLY, 0u, sizeof(nativeOnly) };
    const VkSpecializationInfo specialization = { 1u, &entry, sizeof(nativeOnly), &nativeOnly };
    const VkDynamicState dynamics[3] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_BLEND_CONSTANTS };
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup = {};
    VkPipelineShaderStageCreateInfo stages[2] = {};
    VkPipelineVertexInputStateCreateInfo input = {};
    VkPipelineInputAssemblyStateCreateInfo assembly = {};
    VkPipelineViewportStateCreateInfo viewport = {};
    VkPipelineRasterizationStateCreateInfo raster = {};
    VkPipelineMultisampleStateCreateInfo multisample = {};
    VkPipelineDepthStencilStateCreateInfo depth = {};
    VkPipelineColorBlendStateCreateInfo blend = {};
    VkPipelineDynamicStateCreateInfo dynamic = {};
    VkPipelineRenderingCreateInfo rendering = {};
    VkGraphicsPipelineCreateInfo info = {};
    VkPipeline pipeline = VK_NULL_HANDLE;

    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vertex;
    stages[0].pName = "main";
    stages[1] = StageInfo(VK_SHADER_STAGE_FRAGMENT_BIT, fragment, subgroup);
    stages[1].pSpecializationInfo = &specialization;
    input.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    assembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    viewport.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    viewport.viewportCount = 1u;
    viewport.scissorCount = 1u;
    raster.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.frontFace = VK_FRONT_FACE_CLOCKWISE;
    raster.lineWidth = 1.0f;
    multisample.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    multisample.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    depth.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    blend.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    blend.attachmentCount = job.attachmentCount;
    blend.pAttachments = job.blend;
    dynamic.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dynamic.dynamicStateCount = 3u;
    dynamic.pDynamicStates = dynamics;
    rendering.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rendering.colorAttachmentCount = job.attachmentCount;
    rendering.pColorAttachmentFormats = job.formats;
    info.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    info.pNext = &rendering;
    info.stageCount = 2u;
    info.pStages = stages;
    info.pVertexInputState = &input;
    info.pInputAssemblyState = &assembly;
    info.pViewportState = &viewport;
    info.pRasterizationState = &raster;
    info.pMultisampleState = &multisample;
    info.pDepthStencilState = &depth;
    info.pColorBlendState = &blend;
    info.pDynamicState = &dynamic;
    info.layout = pipelineLayout;
    info.basePipelineIndex = -1;

    const StageTimer timer(Stage::Pipeline);

    Check(vkCreateGraphicsPipelines(vk.device, pipelineCache, 1u, &info, nullptr, &pipeline), "vkCreateGraphicsPipelines");

    return pipeline;
}

static std::vector<U8> ReadWhole(const std::string& path, U64 limit = 512ull * MIB)
{
    std::vector<U8> data;
    const int file = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW);
    struct stat info = {};

    if (file < 0) return data;

    if (GpuVulkanGlsl::TrustedCacheFile(file, info) && info.st_size > 0 && static_cast<U64>(info.st_size) <= limit)
    {
        data.resize(static_cast<std::size_t>(info.st_size));

        std::size_t used = 0u;

        while (used < data.size())
        {
            const ssize_t moved = ::read(file, data.data() + used, data.size() - used);

            if (moved < 0 && errno == EINTR) continue;
            if (moved <= 0) break;

            used += static_cast<std::size_t>(moved);
        }

        data.resize(used);
    }

    ::close(file);

    return data;
}

static VkPipelineCache NewPipelineCache(const std::vector<U8>& data)
{
    VkPipelineCacheCreateInfo info = {};
    VkPipelineCache cache = VK_NULL_HANDLE;
    VkPipelineCacheHeaderVersionOne header = {};

    info.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;

    // The driver checks the header as well, but a mismatch here only means another GPU or driver wrote the file.
    if (data.size() > sizeof(header))
    {
        std::memcpy(&header, data.data(), sizeof(header));

        if (header.headerVersion == VK_PIPELINE_CACHE_HEADER_VERSION_ONE && header.vendorID == vk.properties.vendorID &&
            header.deviceID == vk.properties.deviceID &&
            std::memcmp(header.pipelineCacheUUID, vk.properties.pipelineCacheUUID, VK_UUID_SIZE) == 0)
        {
            info.initialDataSize = data.size();
            info.pInitialData = data.data();
        }
    }

    Check(vkCreatePipelineCache(vk.device, &info, nullptr, &cache), "vkCreatePipelineCache");

    return cache;
}

// Removes what emulators that were killed while writing `path` left behind. A young file may belong to one that is still writing.
static void RemoveLeftovers(const std::string& path)
{
    static constexpr I64 ABANDONED_SECONDS = 3600;
    const std::size_t slash = path.rfind('/');

    if (slash == std::string::npos) return;

    const std::string directory = path.substr(0u, slash + 1u);
    const std::string prefix = path.substr(slash + 1u) + ".";
    DIR* const listing = ::opendir(directory.c_str());

    if (listing == nullptr) return;

    while (const dirent* const entry = ::readdir(listing))
    {
        const std::string name = entry->d_name;
        struct stat info = {};

        if (!name.starts_with(prefix) || !name.ends_with(".tmp")) continue;
        // Neither call follows a link.
        if (::lstat((directory + name).c_str(), &info) != 0 || static_cast<I64>(::time(nullptr)) - static_cast<I64>(info.st_mtime) <= ABANDONED_SECONDS)
            continue;

        ::unlink((directory + name).c_str());
    }

    ::closedir(listing);
}

// Replaces a file of the cache as a whole, or not at all.
static bool WriteWhole(const std::string& path, const std::vector<U8>& data)
{
    static std::atomic<U32> sequence{ 0u };
    std::string temporary;
    struct stat info = {};
    int file = -1;

    // Emulators in PID namespaces of their own often have the same PID, and so has the next one after a crash. The time tells them apart, and
    // O_EXCL settles the rest.
    for (U32 attempt = 0; attempt < 4u && file < 0; ++attempt)
    {
        temporary = path + "." + std::to_string(::getpid()) + "." + std::to_string(HostNanos()) + "." + std::to_string(sequence.fetch_add(1u)) + ".tmp";
        file = ::open(temporary.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0644);

        if (file < 0 && errno != EEXIST) return false;
    }

    if (file < 0) return false;

    if (!GpuVulkanGlsl::TrustedCacheFile(file, info))
    {
        ::close(file);
        ::unlink(temporary.c_str());
        return false;
    }

    std::size_t used = 0u;

    while (used < data.size())
    {
        const ssize_t moved = ::write(file, data.data() + used, data.size() - used);

        if (moved < 0 && errno == EINTR) continue;
        if (moved <= 0) break;

        used += static_cast<std::size_t>(moved);
    }

    const bool closed = ::close(file) == 0;

    if (closed && used == data.size() && ::rename(temporary.c_str(), path.c_str()) == 0) return true;

    ::unlink(temporary.c_str());

    return false;
}

// The file may be shared with other emulators: merge what others have added, then replace it atomically.
// True means that the file now holds every pipeline that was in the cache when this started.
static bool SavePipelineCache()
{
    std::lock_guard<std::mutex> lock(saveMutex);

    if (pipelineCacheClosed || pipelineCache == VK_NULL_HANDLE || pipelineCachePath.empty() || deviceLost) return false;

    const VkPipelineCache merged = NewPipelineCache(ReadWhole(pipelineCachePath));

    if (merged == VK_NULL_HANDLE) return false;

    std::vector<U8> data;
    std::size_t bytes = 0u;

    if (vkMergePipelineCaches(vk.device, merged, 1u, &pipelineCache) == VK_SUCCESS && vkGetPipelineCacheData(vk.device, merged, &bytes, nullptr) == VK_SUCCESS)
    {
        data.resize(bytes);

        if (vkGetPipelineCacheData(vk.device, merged, &bytes, data.data()) != VK_SUCCESS) bytes = 0u;

        data.resize(bytes);
    }

    vkDestroyPipelineCache(vk.device, merged, nullptr);

    return !data.empty() && WriteWhole(pipelineCachePath, data);
}

static void OpenCaches()
{
    std::lock_guard<std::mutex> lock(saveMutex);

    pipelineCachePath.clear();
    const std::string& directory = GpuVulkanGlsl::CacheDirectory();

    if (!directory.empty())
    {
        char name[128];
        int used = std::snprintf(name, sizeof(name), "/pipelines-%04x-%04x-", vk.properties.vendorID, vk.properties.deviceID);

        for (U32 index = 0; index < VK_UUID_SIZE; ++index)
        {
            used += std::snprintf(name + used, sizeof(name) - static_cast<std::size_t>(used), "%02x", vk.properties.pipelineCacheUUID[index]);
        }

        pipelineCachePath = directory + name + ".bin";
        RemoveLeftovers(pipelineCachePath);

        if (vk.prewarm)
        {
            prewarmPath = directory + PREWARM_FILE;
            RemoveLeftovers(prewarmPath);
        }
    }
    else
    {
        const char* configured = std::getenv(GpuVulkanGlsl::SPIRV_CACHE_ENV);

        LOG_ERROR(Log::Category::Device, "gpu vulkan: untrusted or unavailable cache directory, disk caching disabled: %s and every directory above "
                  "it must belong to root or uid %u, be writable by nobody else and not be a symlink; every shader will be built again",
                  configured != nullptr && *configured != '\0' ? configured : GpuVulkanGlsl::SPIRV_CACHE_DIR, static_cast<U32>(::geteuid()));
    }

    pipelineCache = NewPipelineCache(pipelineCachePath.empty() ? std::vector<U8>() : ReadWhole(pipelineCachePath));
}

// Saves the cache and records the result. buildMutex must be held; it is released while saving.
static bool SaveBuiltPipelines(std::unique_lock<std::mutex>& lock)
{
    const U64 built = pipelinesBuilt.load();

    savedNanos = HostNanos();
    lock.unlock();

    const bool saved = SavePipelineCache();

    lock.lock();

    if (saved) savedPipelines = std::max(savedPipelines, built);

    saveFailed = !saved;

    return saved;
}

// Saves the pipelines built since the last save. buildMutex must be held; it is released while saving. A failed save is tried again,
// but no more often than the busy interval.
static void SaveNewPipelines(std::unique_lock<std::mutex>& lock, U64 interval)
{
    if (saveFailed) interval = std::max(interval, SAVE_BUSY_NANOS);
    if (pipelinesBuilt.load() == savedPipelines || HostNanos() - savedNanos < interval) return;

    SaveBuiltPipelines(lock);
}

// What the SPIR-V of a recipe does not say, but the pipeline depends on: the driver and what is asked of it, the vertex shader, and the parts of
// the generated shaders that are the same in all. A shader that is translated differently has another key, so its old entry is never used.
static std::string PrewarmContext()
{
    std::string text = std::to_string(PREWARM_VERSION) + ";" + std::to_string(vk.properties.vendorID) + ";" + std::to_string(vk.properties.deviceID) + ";" +
                       std::to_string(vk.properties.driverVersion) + ";" + std::to_string(vk.properties.apiVersion) + ";" + vk.properties.deviceName + ";";

    for (const U8 byte : vk.properties.pipelineCacheUUID) text += std::to_string(byte) + ".";

    text += ";" + std::to_string(vk.subgroupSize) + ";" + std::to_string(vk.requestSubgroupSize) + ";" + std::to_string(vk.subgroupSizeStages) + ";" +
            std::to_string(vk.target.fixedSubgroup) + ";" + std::to_string(vk.target.straightLineClears) + ";" + ModuleKey(*vertexModule) + "\n";

    Ir3Msl::Output empty = {};

    empty.fullComponents = 1u;
    empty.privateComponents = 1u;
    text += GpuVulkanGlsl::PrepassKernelSource(empty, Ir3Glsl::Runtime(), vk.target);
    text += GpuVulkanGlsl::FragmentShaderSource(empty, 1u, false, GpuMetalMsl::FragmentLayout{}, Ir3Glsl::Runtime(), true, vk.target);

    // Covers the compiler's version and options as well.
    return GpuVulkanGlsl::SpirvCacheKey(GpuVulkanGlsl::Stage::Compute, text);
}

static Recipe RecipeOf(const BuildJob& job)
{
    Recipe recipe = {};
    const std::string& key = ModuleKey(*job.module);

    static_assert(sizeof(job.blend) == sizeof(recipe.blend) && sizeof(job.formats) == sizeof(recipe.formats));
    if (key.size() == sizeof(recipe.key)) std::memcpy(recipe.key, key.data(), sizeof(recipe.key));
    recipe.compute = job.compute ? 1u : 0u;
    recipe.nativeOnly = job.nativeOnly ? 1u : 0u;
    recipe.attachmentCount = job.attachmentCount;
    std::memcpy(recipe.formats, job.formats, sizeof(recipe.formats));
    std::memcpy(recipe.blend, job.blend, sizeof(recipe.blend));

    return recipe;
}

static WarmPipeline& NewWarm(const std::string& identity, const Recipe& recipe, WarmState state)
{
    std::unique_ptr<WarmPipeline>& warm = warmPipelines[identity];

    warm = std::make_unique<WarmPipeline>();
    warm->recipe = recipe;
    warm->state = state;
    warm->order = warmPipelines.size();

    return *warm;
}

// buildMutex must be held.
static void DeliverPipeline(Pipeline& pipeline, VkPipeline handle, WarmPipeline* warm)
{
    pipeline.handle = handle;
    pipeline.warm = handle != VK_NULL_HANDLE ? warm : nullptr;
    pipeline.state.store(handle != VK_NULL_HANDLE ? BuildState::Ready : BuildState::Failed, std::memory_order_release);
}

// Whether the pipeline that a draw asks for exists already or is being built, so that there is nothing left to do for this job. Otherwise the
// caller builds it, and then `warm`, unless it is null, takes the result. buildMutex must be held.
static bool TakeWarm(BuildJob& job, const Recipe& recipe, WarmPipeline*& warm)
{
    const std::string identity = RecipeIdentity(recipe);
    const auto found = warmPipelines.find(identity);

    if (found == warmPipelines.end())
    {
        warm = &NewWarm(identity, recipe, WarmState::Building);

        return false;
    }

    WarmPipeline& known = *found->second;

    // Without its SPIR-V file it could not be built before. A draw brings the source, but if even that fails there is nothing to share.
    if (known.state == WarmState::Failed && !known.prewarmed) return false;

    if (known.state == WarmState::Queued || known.state == WarmState::Failed)
    {
        known.state = WarmState::Building;
        known.prewarmed = false;
        warm = &known;

        return false;
    }

    if (known.prewarmed) prewarmHits.fetch_add(1u, std::memory_order_relaxed);
    if (known.state == WarmState::Ready) DeliverPipeline(*job.pipeline, known.handle, &known);
    else known.joined.push_back(std::move(job));

    return true;
}

// Frees the text of a shader whose pipeline came from prewarming, which can be 200 KB. A compute module makes one pipeline and has it now. A
// fragment module may be asked for another one, with other blending, so it becomes what it would have been without prewarming.
static void ReleaseSource(const BuildJob& job)
{
    Module& module = *job.module;

    if (job.compute) std::call_once(module.once, [&module] { module.source = std::string(); });
    else ModuleHandle(module);
}

// Returns the jobs that joined and have their pipeline now, for ReleaseSource. buildMutex must be held.
static std::vector<BuildJob> FinishWarm(WarmPipeline& warm, VkPipeline handle)
{
    std::vector<BuildJob> joined = std::exchange(warm.joined, {});

    warm.handle = handle;
    warm.state = handle != VK_NULL_HANDLE ? WarmState::Ready : WarmState::Failed;

    for (BuildJob& job : joined)
    {
        if (handle != VK_NULL_HANDLE) DeliverPipeline(*job.pipeline, handle, &warm);
        else buildJobs.push_front(std::move(job)); // Perhaps only the file was gone: these have the source.
    }

    if (handle != VK_NULL_HANDLE) return joined;
    if (!joined.empty()) buildReady.notify_all();

    return {};
}

// The pipelines used last come first, then those that were on the list and had no use yet, in the order they had. So what was not used for the
// longest time leaves the list, but only when it is full: a phone that runs one app for a while keeps the pipelines of the others.
// buildMutex must be held.
static std::vector<Recipe> CurrentRecipes()
{
    std::vector<std::pair<U64, const WarmPipeline*>> order;
    std::vector<Recipe> recipes;

    for (const auto& entry : warmPipelines)
    {
        const WarmPipeline& warm = *entry.second;

        if (warm.state == WarmState::Failed || (warm.state != WarmState::Ready && !warm.listed)) continue;

        order.emplace_back(warm.lastUsed.load(std::memory_order_relaxed), &warm);
    }

    std::sort(order.begin(), order.end(), [](const auto& left, const auto& right) {
        return left.first != right.first ? left.first > right.first : left.second->order < right.second->order;
    });

    for (const auto& [unused, warm] : order)
    {
        // Guests can ask for pipelines that a list may not have.
        if (!ValidRecipe(warm->recipe)) continue;

        recipes.push_back(warm->recipe);

        if (recipes.size() == PREWARM_ENTRIES) break;
    }

    return recipes;
}

// Like SaveNewPipelines. A list that only changed its order is not worth writing often.
static void SaveRecipes(std::unique_lock<std::mutex>& lock, U64 interval)
{
    static constexpr U64 ORDER_INTERVAL = 300000000000ull;

    if (prewarmContext.empty() || deviceLost) return;

    const U64 now = HostNanos();
    const U64 clock = warmClock.load(std::memory_order_relaxed);
    const U64 ready = static_cast<U64>(std::count_if(warmPipelines.begin(), warmPipelines.end(), [](const auto& entry) {
        return !entry.second->listed && entry.second->state == WarmState::Ready;
    }));

    if (ready == savedWarm && (clock == savedWarmClock || (interval != 0u && now - savedWarmNanos < ORDER_INTERVAL))) return;
    if (now - savedWarmNanos < (savingWarmFailed && interval != 0u ? std::max(interval, SAVE_RETRY_NANOS) : interval)) return;

    savedWarmNanos = now;

    const std::vector<Recipe> recipes = CurrentRecipes();

    lock.unlock();

    // The list names SPIR-V files, so they have to be on disk first.
    const bool saved = DrainSpirvStores(SPIRV_DRAIN_NANOS) && WriteWhole(prewarmPath, PackRecipes(recipes, prewarmContext));

    lock.lock();
    savingWarmFailed = !saved;

    if (saved)
    {
        savedWarm = ready;
        savedWarmClock = clock;
    }
}

// The list of pipelines to prewarm is written as well: Lavapipe has no use for the cache itself.
bool GpuMetal::SavePipelineCacheNow()
{
    {
        std::lock_guard<std::mutex> lock(saveMutex);

        if (pipelineCacheClosed || pipelineCache == VK_NULL_HANDLE || pipelineCachePath.empty() || deviceLost) return false;
    }

    std::unique_lock<std::mutex> lock(buildMutex);
    const bool drained = buildDone.wait_for(lock, std::chrono::milliseconds(SAVE_DRAIN_MS),
                                            [] { return buildStopping || (buildJobs.empty() && drawBuilds == 0u); });
    const std::size_t left = buildJobs.size() + drawBuilds;

    // A snapshot archives the directory next.
    lock.unlock();

    const bool stored = DrainSpirvStores(SPIRV_DRAIN_NANOS);

    lock.lock();

    bool saved = SaveBuiltPipelines(lock);

    if (vk.prewarm)
    {
        SaveRecipes(lock, 0u);
        saved = saved && !savingWarmFailed;
    }

    lock.unlock();

    saved = saved && stored;

    if (!stored) LOG_WARN(Log::Category::Device, "gpu vulkan: some SPIR-V is not on disk yet");
    else if (!saved) LOG_WARN(Log::Category::Device, "gpu vulkan: could not save the pipeline cache");
    else if (!drained) LOG_WARN(Log::Category::Device, "gpu vulkan: saved the pipeline cache without %zu pipelines still being built", left);

    return saved;
}

// The same functions as for a draw, only with SPIR-V from the cache: nothing is compiled for a pipeline that may never be used.
static VkPipeline BuildRecipe(const Recipe& recipe)
{
    std::vector<U32> words;

    if (!GpuVulkanGlsl::LoadCachedSpirv(std::string(recipe.key, sizeof(recipe.key)), words) || !SpirvIsFor(words, recipe.compute != 0u)) return VK_NULL_HANDLE;

    {
        std::lock_guard<std::mutex> lock(buildMutex);

        prewarmSpirvBytes += words.size() * sizeof(U32);
    }

    BuildJob job = {};
    VkShaderModuleCreateInfo info = {};

    job.compute = recipe.compute != 0u;
    job.nativeOnly = recipe.nativeOnly != 0u;
    job.attachmentCount = recipe.attachmentCount;
    std::memcpy(job.formats, recipe.formats, sizeof(job.formats));
    std::memcpy(job.blend, recipe.blend, sizeof(job.blend));

    if (job.attachmentCount > vk.properties.limits.maxColorAttachments) return VK_NULL_HANDLE;

    for (const VkFormat format : job.formats)
    {
        if (format != VK_FORMAT_UNDEFINED && !FormatUsable(format, VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT))
            return VK_NULL_HANDLE;
    }

    job.module = NewModule(job.compute ? GpuVulkanGlsl::Stage::Compute : GpuVulkanGlsl::Stage::Fragment, std::string(), "prewarm");
    info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    info.codeSize = words.size() * sizeof(U32);
    info.pCode = words.data();

    if (!Check(vkCreateShaderModule(vk.device, &info, nullptr, &job.module->handle), "vkCreateShaderModule")) return VK_NULL_HANDLE;

    std::call_once(job.module->once, [] {}); // It has its handle.

    const VkPipeline handle = job.compute ? CreateComputePipeline(job.module->handle) : CreateGraphicsPipeline(job);

    vkDestroyShaderModule(vk.device, job.module->handle, nullptr);

    return handle;
}

// buildMutex must be held.
static void EndDrawBuild()
{
    --drawBuilds;
    prewarmTurn.notify_all();
}

// Whether prewarming may start another build. buildMutex must be held.
static bool PrewarmTurn()
{
    return buildJobs.empty() && drawBuilds + warmBuilds < PREWARM_BUILDS;
}

// Builds what is left on the list, on threads of its own: a draw's request never waits for a free one, and takes what nobody has started.
static void PrewarmPipelines()
{
    std::unique_lock<std::mutex> lock(buildMutex);
    const auto wait = [&lock] { prewarmTurn.wait(lock, [] { return buildStopping || prewarmQueue.empty() || PrewarmTurn(); }); };

    for (wait(); !buildStopping && !deviceLost && !prewarmQueue.empty() && prewarmSpirvBytes < PREWARM_SPIRV_BYTES; wait())
    {
        WarmPipeline& warm = *prewarmQueue.front();

        prewarmQueue.pop_front();

        if (warm.state != WarmState::Queued) continue;

        ++warmBuilds;
        warm.state = WarmState::Building;
        warm.prewarmed = true;
        lock.unlock();

        const U64 start = HostNanos();
        const VkPipeline handle = BuildRecipe(warm.recipe);

        prewarmNanos.fetch_add(HostNanos() - start, std::memory_order_relaxed);
        if (handle != VK_NULL_HANDLE) prewarmed.fetch_add(1u, std::memory_order_relaxed);

        lock.lock();

        const std::vector<BuildJob> served = FinishWarm(warm, handle);

        --warmBuilds;
        prewarmTurn.notify_all();
        buildDone.notify_all();

        if (!served.empty())
        {
            lock.unlock();
            for (const BuildJob& job : served) ReleaseSource(job);
            lock.lock();
        }
    }
}

static void PrewarmWorker()
{
    const std::string context = PrewarmContext();
    const std::vector<Recipe> recipes = ParseRecipes(ReadWhole(prewarmPath, PREWARM_FILE_BYTES), context);

    {
        std::lock_guard<std::mutex> lock(buildMutex);

        for (const Recipe& recipe : recipes)
        {
            const std::string identity = RecipeIdentity(recipe);

            if (warmPipelines.contains(identity)) continue; // twice on the list, or a draw was faster

            WarmPipeline& warm = NewWarm(identity, recipe, WarmState::Queued);

            warm.listed = true;
            prewarmQueue.push_back(&warm);
        }

        prewarmContext = context;
    }

    std::thread helper(PrewarmPipelines);

    PrewarmPipelines();
    helper.join();
}

static constexpr U64 SLOW_BUILD_NANOS = 200000000ull;

static void BuildWorker()
{
    std::unique_lock<std::mutex> lock(buildMutex);

    while (true)
    {
        const bool idle = !buildReady.wait_for(lock, std::chrono::seconds(5), [] { return buildStopping || !buildJobs.empty(); });

        if (buildStopping) return;

        if (idle)
        {
            SaveNewPipelines(lock, SAVE_IDLE_NANOS);
            if (vk.prewarm) SaveRecipes(lock, SAVE_IDLE_NANOS);

            continue;
        }

        BuildJob job = std::move(buildJobs.front());

        buildJobs.pop_front();
        ++drawBuilds;
        if (buildJobs.empty()) prewarmTurn.notify_all();
        lock.unlock();

        const U64 start = HostNanos();

        AddStage(Stage::Queue, start - std::min(start, job.queuedNanos));
        buildStages = {};

        WarmPipeline* warm = nullptr;

        if (vk.prewarm)
        {
            const Recipe recipe = RecipeOf(job);

            lock.lock();

            if (TakeWarm(job, recipe, warm))
            {
                buildDone.notify_all();
                EndDrawBuild();

                // A job that joined a build has moved there.
                if (job.pipeline->state.load(std::memory_order_relaxed) == BuildState::Ready)
                {
                    lock.unlock();
                    ReleaseSource(job);
                    CountStages();
                    lock.lock();
                }

                continue;
            }

            lock.unlock();
        }

        const VkPipeline handle = job.compute ? CreateComputePipeline(ModuleHandle(*job.module)) : CreateGraphicsPipeline(job);
        const U64 elapsed = HostNanos() - start;

        compileNanos.fetch_add(elapsed, std::memory_order_relaxed);
        Longest(longestBuildNanos, elapsed);

        if (handle != VK_NULL_HANDLE) pipelinesBuilt.fetch_add(1u);
        if (elapsed >= SLOW_BUILD_NANOS)
        {
            const auto millis = [](Stage stage) { return static_cast<double>(buildStages[static_cast<U32>(stage)]) / 1e6; };

            LOG_INFO(Log::Category::Device, "gpu vulkan: %s pipeline %s took %.0f ms (lookup_ms=%.1f glslang_ms=%.1f vk_module_ms=%.1f vk_pipe_ms=%.1f) "
                     "after %.0f ms in the queue", job.compute ? "compute" : "render", job.module->name.c_str(), static_cast<double>(elapsed) / 1e6,
                     millis(Stage::Lookup), millis(Stage::Glslang), millis(Stage::Module), millis(Stage::Pipeline),
                     static_cast<double>(start - std::min(start, job.queuedNanos)) / 1e6);
        }

        CountStages();
        lock.lock();
        DeliverPipeline(*job.pipeline, handle, warm);
        const std::vector<BuildJob> served = warm != nullptr ? FinishWarm(*warm, handle) : std::vector<BuildJob>();

        buildDone.notify_all();
        EndDrawBuild();

        if (!served.empty())
        {
            lock.unlock();
            for (const BuildJob& other : served) ReleaseSource(other);
            CountStages();
            lock.lock();
        }

        SaveNewPipelines(lock, SAVE_BUSY_NANOS);  // a new phone can keep these threads busy for minutes, and may be killed
        if (vk.prewarm) SaveRecipes(lock, SAVE_BUSY_NANOS);
    }
}

static void Enqueue(BuildJob job)
{
    ++counters.compiles;
    job.queuedNanos = HostNanos();

    std::lock_guard<std::mutex> lock(buildMutex);

    buildJobs.push_back(std::move(job));
    buildReady.notify_one();
}

static void EnqueueCompute(const std::shared_ptr<Module>& module, Pipeline& pipeline)
{
    BuildJob job = {};

    job.module = module;
    job.pipeline = &pipeline;
    job.compute = true;
    Enqueue(std::move(job));
}

static BuildState PipelineState(const Pipeline& pipeline)
{
    const BuildState state = pipeline.state.load(std::memory_order_acquire);

    if (state == BuildState::Ready && pipeline.warm != nullptr)
        pipeline.warm->lastUsed.store(warmClock.fetch_add(1u, std::memory_order_relaxed) + 1u, std::memory_order_relaxed);

    return state;
}

// A draw waits for this pipeline, so it goes ahead of those that nobody waits for yet. buildMutex must be held.
static void BuildNext(const Pipeline& pipeline)
{
    const auto found = std::find_if(buildJobs.begin(), buildJobs.end(), [&pipeline](const BuildJob& job) { return job.pipeline == &pipeline; });

    if (found != buildJobs.end()) std::rotate(buildJobs.begin(), found, found + 1);
}

static BuildState Await(const Pipeline& pipeline, U64 limitNanos)
{
    const BuildState state = PipelineState(pipeline);

    if (state != BuildState::Pending || limitNanos == 0u) return state;

    const U64 began = HostNanos();
    std::unique_lock<std::mutex> lock(buildMutex);
    const auto done = [&pipeline] { return pipeline.state.load(std::memory_order_acquire) != BuildState::Pending; };

    BuildNext(pipeline);

    if (limitNanos == ~0ull) buildDone.wait(lock, done);
    else
    {
        // Nothing announces that the guest has reset the GPU, after which nobody wants this draw.
        const auto end = std::chrono::steady_clock::now() + std::chrono::nanoseconds(limitNanos);

        while (!done() && !GpuExec::Abandoned() && std::chrono::steady_clock::now() < end)
            buildDone.wait_until(lock, std::min(end, std::chrono::steady_clock::now() + std::chrono::milliseconds(20)), done);
    }

    const U64 waited = HostNanos() - began;

    buildWaitNanos.fetch_add(waited, std::memory_order_relaxed);
    Longest(longestBuildWaitNanos, waited);

    return PipelineState(pipeline);
}

static U64 CompileWait(U64 limit)
{
    static const bool synchronous = std::getenv(GpuMetal::SYNC_COMPILE_ENV) != nullptr;

    return synchronous ? ~0ull : GpuExec::WaitLimit(limit);
}

// What a draw costs in software, for the GPU worker thread and so for everything queued behind it. In a session on a Galaxy S23+ 4.46 million
// pixels took 803 ms. That leaves out what comes on top: the GPU finishes what it has, and the targets go to the CPU and back.
static constexpr U64 SOFTWARE_PIXEL_NANOS = 180u;
// From here on a draw is better off waiting for the pipeline: builds took 275 to 490 ms, and most of that is over after the first wait.
static constexpr U64 SOFTWARE_WORTH_WAITING_NANOS = 10000000ull;
// The most that all draws together wait for one pipeline: twice the slowest of those builds.
static constexpr U64 EXTENDED_WAIT_NANOS = 1000000000ull;
// The same for what one submission waits beyond the first waits, whatever the number of its pipelines. kgsl gives up on a submission after
// two seconds where it runs the rings itself; what the guest allows where it does not is unknown.
static U32 extendedSubmission;
static U64 extendedNanos;

static U64 SoftwareCost(const GpuState::Rect& area)
{
    if (area.x2 < area.x1 || area.y2 < area.y1) return 0u;

    const U64 width = static_cast<U64>(static_cast<I64>(area.x2) - area.x1 + 1);
    const U64 height = static_cast<U64>(static_cast<I64>(area.y2) - area.y1 + 1);

    // Scissors are at most 16 bits a side, but nothing here checks that.
    return std::min<U64>(width, 65536u) * std::min<U64>(height, 65536u) * SOFTWARE_PIXEL_NANOS;
}

// How long a draw may wait for a pipeline on a phone that sets no budget for a submission. The first draw gets FRAGMENT_COMPILE_WAIT_NANOS.
// After that the draws used to go to software at once, up to 125 ms each, while the build had less than that left. So one that costs much
// there waits on, and so does the one that makes the small draws before it add up to much.
static U64 DrawWait(const Pipeline& pipeline, U64 softwareCost, U64 submissionNanos)
{
    const U64 first = pipeline.waited ? 0u : GpuMetal::FRAGMENT_COMPILE_WAIT_NANOS;

    // Lavapipe can take seconds to build a pipeline, so there the software often does finish first.
    if (vk.software || pipeline.softwareNanos + softwareCost < SOFTWARE_WORTH_WAITING_NANOS) return first;

    const U64 pipelineLeft = EXTENDED_WAIT_NANOS - std::min(EXTENDED_WAIT_NANOS, pipeline.waitedNanos);
    const U64 submissionLeft = EXTENDED_WAIT_NANOS - std::min(EXTENDED_WAIT_NANOS, submissionNanos);

    return std::max(first, std::min(pipelineLeft, first + submissionLeft));
}

// Waits for a build that a draw needs. Without a submission budget to stop them, a frame's draws would each wait the full time for the
// same slow build, so they share what DrawWait allows. With a budget, waiting is what spends it, and the late draws are then left out:
// waiting any longer there would leave out more of them.
static BuildState AwaitForDraw(const Pipeline& pipeline, const GpuState::Rect& area, U32 submission)
{
    const BuildState known = PipelineState(pipeline);

    if (known != BuildState::Pending) return known;

    if (std::exchange(extendedSubmission, submission) != submission) extendedNanos = 0u;

    const U64 softwareCost = SoftwareCost(area);
    const U64 first = pipeline.waited ? 0u : GpuMetal::FRAGMENT_COMPILE_WAIT_NANOS;
    const bool budgeted = GpuExec::WaitLimit(~0ull) != ~0ull;
    const U64 wanted = budgeted ? GpuMetal::FRAGMENT_COMPILE_WAIT_NANOS : DrawWait(pipeline, softwareCost, extendedNanos);
    const U64 limit = CompileWait(wanted);
    const U64 began = HostNanos();
    const BuildState state = Await(pipeline, limit);

    if (budgeted || limit == ~0ull) return state;

    const U64 waited = HostNanos() - began;
    const bool extended = limit > first && waited > first;

    pipeline.waitedNanos += waited;
    if (extended) extendedNanos += waited - first;
    if (extended) extendedWaits.fetch_add(1u, std::memory_order_relaxed);
    if (extended && state == BuildState::Ready) extendedWaitHits.fetch_add(1u, std::memory_order_relaxed);

    // The limit is also 0 once the guest has reset the GPU. That was no wait, so the next submission still gets its own.
    if (state == BuildState::Pending && !GpuExec::Abandoned())
    {
        pipeline.waited = true;
        pipeline.softwareNanos += softwareCost;
        softwareDraws.fetch_add(1u, std::memory_order_relaxed);
        softwareDrawNanos.fetch_add(softwareCost, std::memory_order_relaxed);
    }

    return state;
}

// ---------------------------------------------------------------------------------------------------------------------------
// Budgets
// ---------------------------------------------------------------------------------------------------------------------------

static U64 budgetBytes = 1024ull * MIB;
// Lavapipe's images are the phone's own RAM, so there what the guest no longer uses has to go. This is a few seconds of fast drawing,
// or minutes at the few command buffers per second of a loaded host.
static constexpr U64 SOFTWARE_IDLE_COMMITS = 512u;
static U64 idleCommits;
static std::atomic<U64> nativeBytes{ 0u };
static std::atomic<U64> decodedBytes{ 0u };
static U64 gpuGeometryBytes;
static U64 mirrorBytes;

static U64 DecodedBudget()
{
    return std::min<U64>(192ull * MIB, budgetBytes / 5u);
}

static U64 MirrorBudget()
{
    return budgetBytes / 4u;
}

static U64 GeometryBudget()
{
    return budgetBytes / 4u;
}

// Native textures get whatever the other users leave.
static U64 NativeBudget()
{
    const U64 others = decodedBytes + gpuGeometryBytes + mirrorBytes;

    return std::max(budgetBytes / 4u, budgetBytes - std::min(budgetBytes, others));
}

// ---------------------------------------------------------------------------------------------------------------------------
// Write tracking (same bookkeeping as GpuMetal.mm)
// ---------------------------------------------------------------------------------------------------------------------------

struct WrittenRange
{
    U64 address;
    U64 bytes;
    U64 generation;
};

static constexpr U64 DEFERRED_WRITE_BYTES = 64u;

struct DeferredWrite
{
    U8* host;
    U64 iova;
    U32 bytes;
    U8 data[DEFERRED_WRITE_BYTES];
    GpuMemory::Claim claim;
};

struct InFlight
{
    U64 ticket;
    std::vector<WrittenRange> ranges;
};

static constexpr std::size_t WRITE_HISTORY_LIMIT = 1024u;

static std::vector<WrittenRange> writtenRanges;
static std::vector<WrittenRange> writeHistory;
static U64 writeHistoryFloor;
static U64 gpuWriteGeneration;
static std::deque<InFlight> inflight;
static std::vector<DeferredWrite> deferredWrites;
// Deferred writes of submitted command buffers, which guest RAM may not show yet.
static std::deque<std::pair<U64, DeferredWrite>> submittedWrites;

// How many of the writes above fall on the pages that share a slot. 0 means that none of them touches the page.
static constexpr U32 DEFERRED_SLOT_BITS = 12u;
static U32 deferredPages[1u << DEFERRED_SLOT_BITS];

static U32& DeferredPages(const U8* host)
{
    return deferredPages[((reinterpret_cast<U64>(host) >> 12) * 0x9E3779B185EBCA87ull) >> (64u - DEFERRED_SLOT_BITS)];
}

static void RecordWrite(std::vector<WrittenRange>& ranges, U64 address, U64 bytes)
{
    for (WrittenRange& range : ranges)
    {
        if (range.address == address)
        {
            if (bytes > range.bytes) range.bytes = bytes;

            range.generation = gpuWriteGeneration;

            return;
        }
    }

    ranges.push_back(WrittenRange{ address, bytes, gpuWriteGeneration });
}

static void RecordHistory(U64 address, U64 bytes)
{
    RecordWrite(writeHistory, address, bytes);

    if (writeHistory.size() <= WRITE_HISTORY_LIMIT) return;

    // Forget the older half; LastWritten answers with their newest generation for every address instead.
    std::nth_element(writeHistory.begin(), writeHistory.begin() + WRITE_HISTORY_LIMIT / 2u, writeHistory.end(),
                     [](const WrittenRange& left, const WrittenRange& right) { return left.generation > right.generation; });
    writeHistoryFloor = std::max(writeHistoryFloor, writeHistory[WRITE_HISTORY_LIMIT / 2u].generation);
    writeHistory.resize(WRITE_HISTORY_LIMIT / 2u);
}

static U64 LastWritten(U64 address, U64 bytes)
{
    U64 last = writeHistoryFloor;

    for (const WrittenRange& range : writeHistory)
    {
        if (address < range.address + range.bytes && range.address < address + bytes) last = std::max(last, range.generation);
    }

    return last;
}

// Unlike LastWritten, false for writes that are forgotten already.
static bool WrittenSince(U64 address, U64 bytes, U64 generation)
{
    return std::any_of(writeHistory.begin(), writeHistory.end(), [=](const WrittenRange& range) {
        return range.generation > generation && address < range.address + range.bytes && range.address < address + bytes;
    });
}

// ---------------------------------------------------------------------------------------------------------------------------
// Guest page mirrors
// ---------------------------------------------------------------------------------------------------------------------------

static constexpr U64 MIRROR_CHUNK_BYTES = 16ull * MIB;
static constexpr U32 GRANULE_BYTES = static_cast<U32>(PAGE / 64u);
static constexpr U64 HASH_SEED = 0x9E3779B185EBCA87ull;

struct MirrorChunk
{
    Buffer buffer;
    U32 used;
};

struct Mirror
{
    U8* host;
    VkBuffer buffer;
    U64 offset;
    U64 address;
    // Hash of the VRAM copy as last uploaded or read back.
    U64 hash;
    bool known;
    U64 checkedEpoch;
    U64 checkedGeneration;
    U64 usedEpoch;
    // Bytes (as 64-byte granules) the GPU has written that guest RAM does not show yet, and the ticket that delivers them.
    U64 writeMask;
    U64 writeTicket;
    // Changes with every upload and every write of the GPU. No two mirrors ever have the same one, not even after one was evicted.
    U64 version;
    U64 writtenBatch;
    U32 writtenIndex;
    // The display commit during which the page was last read back.
    U64 readbackCommit;
    // The command buffer that brings the last upload to VRAM; until it completes `hash` runs ahead of the VRAM contents.
    U64 uploadTicket;
    // The VRAM copy, in unified memory.
    U8* mapped;
};

struct PageSpan
{
    U32 page;
    U16 begin;
    U16 end;
};

struct ReadbackPage
{
    Mirror* mirror;
    U8* host;
    const U8* data;
    U64 version;
    U64 hash;
    GpuMemory::Claim claim;
};

// A guest page about to be written, and what has to hold for the bytes to be delivered.
struct ClaimedPage
{
    U8* host;
    GpuMemory::Claim claim;
};

struct CopyGroup
{
    VkBuffer source;
    VkBuffer destination;
    std::vector<VkBufferCopy> regions;
};

struct PageRange
{
    U32 index;
    U64 generation;
};

static std::deque<MirrorChunk> mirrorChunks;
static std::vector<std::pair<U32, U64>> freeMirrors;
static std::unordered_map<U64, Mirror> mirrors;
static U64 mirrorVersions;

// Remembers where `mirrors` keeps a page, for the GPU worker only. The map never moves an entry; whoever erases one empties this.
struct MirrorSlot
{
    U64 host;
    Mirror* mirror;
};

static constexpr U32 MIRROR_SLOT_BITS = 14u;
static MirrorSlot mirrorSlots[1u << MIRROR_SLOT_BITS];

static U32 PageSlot(U64 host, U32 bits)
{
    return static_cast<U32>(((host >> 12) * HASH_SEED) >> (64u - bits));
}

static void ForgetMirrorSlots()
{
    std::fill(std::begin(mirrorSlots), std::end(mirrorSlots), MirrorSlot{});
}

static Mirror* FindMirror(const U8* host)
{
    const U64 key = reinterpret_cast<U64>(host);
    MirrorSlot& slot = mirrorSlots[PageSlot(key, MIRROR_SLOT_BITS)];

    if (slot.host == key && slot.mirror != nullptr) return slot.mirror;

    const auto found = mirrors.find(key);

    if (found == mirrors.end()) return nullptr;

    slot = MirrorSlot{ key, &found->second };

    return slot.mirror;
}

static bool PartialPages()
{
    static const bool enabled = EnvironmentNumber(GpuVulkan::PARTIAL_PAGES_ENV, 1u) != 0u;

    return enabled;
}

static bool WaitForScanouts();
// Only the GPU worker changes mirrors, so it reads them freely and takes this to change the map or what ResolveMirrors reads.
// Order: scanoutMutex, mirrorMutex, then readbackMutex, queueMutex or memoryMutex.
static std::mutex mirrorMutex;
static std::unordered_map<U64, PageRange> pageRanges;
static std::vector<CopyGroup> preludeCopies;
static std::vector<ReadbackPage> writtenPages;
static std::vector<PageSpan> writtenSpans;
// Counts the readbacks: written pages gather until the next one, which NextBin puts off over several command buffers.
static U64 writtenBatch = 1u;
static std::mutex readbackMutex;
static std::vector<std::pair<U64, ReadbackPage>> readbackResults;
static U64 uploadedBytes;
// Pages written straight into unified memory.
static U64 directPages;
static U64 readbackBytes;
// Without the pages that were read back before since the last display commit.
static U64 uniqueReadbackBytes;

// Guards the scanout plan and the submission of its slots. A scanout may still be reading mirrors after it was let go: see
// WaitForScanouts.
static std::mutex scanoutMutex;
// Scanouts that read mirrors and are not known to have finished. Goes up under mirrorMutex.
static std::atomic<U32> mirrorScanouts{ 0u };
static bool scanoutStopping;
static constexpr U64 SCANOUT_SLOW_NANOS = 50000000ull;
static constexpr U32 SCANOUT_SLOW_REPORTS = 32u;
static std::atomic<U64> scanoutFrames{ 0u };
static std::atomic<U64> scanoutFallbacks{ 0u };
static std::atomic<U64> scanoutNanos{ 0u };
static std::atomic<U64> scanoutGpuNanos{ 0u };
static std::atomic<U64> scanoutMirrorPages{ 0u };
static std::atomic<U64> scanoutUploadPages{ 0u };

// Why bytes are hashed, for the statistics.
enum class HashUse : U32
{
    Check,    // a mirrored page before the GPU uses it
    Upload,   // a mirrored page that had changed
    Texture,  // a texture, which may be mirrored as well
    Readback, // a page the GPU has written
    Scanout,
    Count,
};

static std::atomic<U64> hashedBytes[static_cast<U32>(HashUse::Count)];

// The rows are in PageHash.hpp; what is left over and the lanes are folded in here.
static U64 HashBlock(const U8* data, U64 bytes, U64 seed, HashUse use)
{
    hashedBytes[static_cast<U32>(use)].fetch_add(bytes, std::memory_order_relaxed);

    U64 lanes[PageHash::LANES];

    for (U32 lane = 0; lane < PageHash::LANES; ++lane) lanes[lane] = seed ^ (HASH_SEED * (lane + 1u));

    U64 offset = PageHash::AddRows(lanes, data, bytes);
    U64 hash = bytes * HASH_SEED;

    for (; offset < bytes; ++offset) hash = (hash ^ data[offset]) * 0x100000001B3ull;

    for (U64 lane : lanes)
    {
        lane ^= lane >> 33;
        lane *= 0xFF51AFD7ED558CCDull;
        lane ^= lane >> 33;
        hash = Mix(hash, lane);
    }

    return hash;
}

static void AddCopy(std::vector<CopyGroup>& groups, VkBuffer source, U64 sourceOffset, VkBuffer destination, U64 destinationOffset, U64 bytes)
{
    CopyGroup* group = nullptr;

    // Neighbouring pages nearly always share buffers with the previous one.
    for (auto candidate = groups.rbegin(); candidate != groups.rend() && group == nullptr; ++candidate)
    {
        if (candidate->source == source && candidate->destination == destination) group = &*candidate;
    }

    if (group == nullptr)
    {
        groups.push_back(CopyGroup{ source, destination, {} });
        group = &groups.back();
    }

    if (!group->regions.empty())
    {
        VkBufferCopy& last = group->regions.back();

        if (last.srcOffset + last.size == sourceOffset && last.dstOffset + last.size == destinationOffset)
        {
            last.size += bytes;

            return;
        }
    }

    group->regions.push_back(VkBufferCopy{ sourceOffset, destinationOffset, bytes });
}

static void RecordCopies(VkCommandBuffer commands, const std::vector<CopyGroup>& groups)
{
    for (const CopyGroup& group : groups)
    {
        vkCmdCopyBuffer(commands, group.source, group.destination, static_cast<U32>(group.regions.size()), group.regions.data());
    }
}

static void CollectReadbacks()
{
    std::vector<std::pair<U64, ReadbackPage>> results;

    {
        std::lock_guard<std::mutex> lock(readbackMutex);

        results.swap(readbackResults);
    }

    std::unique_lock<std::mutex> lock(mirrorMutex, std::defer_lock);

    if (!results.empty()) lock.lock();

    for (const auto& result : results)
    {
        Mirror* const found = FindMirror(result.second.host);

        if (found == nullptr || found->writeTicket != result.first) continue;

        Mirror& mirror = *found;

        mirror.writeTicket = 0u;
        mirror.writeMask = 0u;
        mirror.known = mirror.version == result.second.version;
        mirror.hash = result.second.hash;
        // While its writes were under way the page passed as checked without a comparison.
        mirror.checkedEpoch = 0u;
    }

    if (lock.owns_lock()) lock.unlock();

    while (!submittedWrites.empty() && GpuMetal::Completed(submittedWrites.front().first))
    {
        --DeferredPages(submittedWrites.front().second.host);
        submittedWrites.pop_front();
    }
}

static void EvictMirrors()
{
    std::vector<std::pair<U64, U64>> candidates;

    for (const auto& entry : mirrors)
    {
        // The page being placed is in the map already but has no buffer yet.
        const bool idle = entry.second.buffer != VK_NULL_HANDLE && entry.second.usedEpoch != epoch && entry.second.writeTicket == 0u;

        if (idle) candidates.emplace_back(entry.second.usedEpoch, entry.first);
    }

    // Evicting an eighth at a time keeps the scan rare.
    const std::size_t wanted = std::min<std::size_t>(candidates.size(), std::max<std::size_t>(mirrors.size() / 8u, 256u));

    if (wanted == 0u) return;

    std::nth_element(candidates.begin(), candidates.begin() + static_cast<std::ptrdiff_t>(wanted - 1u), candidates.end());

    for (std::size_t index = 0; index < wanted; ++index)
    {
        const auto entry = mirrors.find(candidates[index].second);

        for (U32 chunk = 0; chunk < mirrorChunks.size(); ++chunk)
        {
            if (mirrorChunks[chunk].buffer.handle == entry->second.buffer) freeMirrors.emplace_back(chunk, entry->second.offset);
        }

        mirrors.erase(entry);
    }

    ForgetMirrorSlots();

    // Hand slots out in ascending order, so that neighbouring pages stay neighbours and copies merge.
    std::sort(freeMirrors.begin(), freeMirrors.end(), std::greater<>());
}

static bool PlaceMirror(Mirror& mirror)
{
    const auto fresh = [&mirror]() {
        MirrorChunk& chunk = mirrorChunks.back();

        mirror.buffer = chunk.buffer.handle;
        mirror.offset = static_cast<U64>(chunk.used) * PAGE;
        mirror.address = chunk.buffer.address + mirror.offset;
        mirror.mapped = chunk.buffer.mapped != nullptr ? chunk.buffer.mapped + mirror.offset : nullptr;
        ++chunk.used;

        return true;
    };

    if (!mirrorChunks.empty() && mirrorChunks.back().used * PAGE < MIRROR_CHUNK_BYTES) return fresh();
    if (freeMirrors.empty() && mirrorBytes >= MirrorBudget()) EvictMirrors();

    if (!freeMirrors.empty())
    {
        const std::pair<U32, U64> slot = freeMirrors.back();
        const MirrorChunk& chunk = mirrorChunks[slot.first];

        freeMirrors.pop_back();
        mirror.buffer = chunk.buffer.handle;
        mirror.offset = slot.second;
        mirror.address = chunk.buffer.address + slot.second;
        mirror.mapped = chunk.buffer.mapped != nullptr ? chunk.buffer.mapped + slot.second : nullptr;
        // Command buffers in flight may still read the page that was here before.
        mirror.uploadTicket = CurrentTicket();

        return true;
    }

    // One command buffer may need more than the budget; submitting it would not help, so go over up to twice.
    if (mirrorBytes >= MirrorBudget() * 2u) return false;

    MirrorChunk chunk = {};

    if (!CreateBuffer(MIRROR_CHUNK_BYTES, MemoryKind::Buffer, chunk.buffer)) return false;

    mirrorBytes += MIRROR_CHUNK_BYTES;
    mirrorChunks.push_back(chunk);

    return fresh();
}

static bool OverlayDeferred(const U8* host, U8* page)
{
    bool changed = false;
    const auto apply = [&](const DeferredWrite& write) {
        if (write.host < host || write.host >= host + PAGE) return;

        // DeferWrite splits at page boundaries, so a write never leaves its page.
        std::memcpy(page + (write.host - host), write.data, write.bytes);
        changed = true;
    };

    for (const auto& entry : submittedWrites) apply(entry.second);
    for (const DeferredWrite& write : deferredWrites) apply(write);

    return changed;
}

// In unified memory a page can go straight to where the shaders read it, if nothing on the GPU reads or writes that place: no
// command buffer that has not completed, recorded or submitted, and no scanout.
static bool WriteIdleMirror(Mirror& mirror, const U8* page)
{
    // `usedEpoch` is also the ticket of the command buffer that used it; both count commits.
    if (mirror.mapped == nullptr || mirror.writeMask != 0u || mirror.writeTicket != 0u || !GpuMetal::Completed(mirror.usedEpoch) ||
        !GpuMetal::Completed(mirror.uploadTicket) || deviceLost)
    {
        return false;
    }

    const U64 hash = HashBlock(page, PAGE, 0u, HashUse::Upload);
    // A scanout looks mirrors up and is submitted under this mutex.
    std::lock_guard<std::mutex> lock(mirrorMutex);

    if (mirrorScanouts.load() != 0u) return false;

    std::memcpy(mirror.mapped, page, PAGE);
    mirror.hash = hash;
    mirror.known = true;
    mirror.uploadTicket = 0u;
    mirror.version = ++mirrorVersions;
    uploadedBytes += PAGE;
    ++directPages;

    return true;
}

// Makes the VRAM copy show what the CPU sees at this point of the command stream, except for bytes the GPU has written since.
static bool ValidateMirror(Mirror& mirror, U64 generation)
{
    if (mirror.known && mirror.checkedEpoch == epoch)
    {
        if (mirror.checkedGeneration == generation) return true;

        // This thread has written guest memory since, but not this page.
        if (PartialPages() && GpuMemory::PageWriteGeneration(mirror.host) <= mirror.checkedGeneration)
        {
            mirror.checkedGeneration = generation;

            return true;
        }
    }

    const bool used = mirror.usedEpoch == epoch;
    const bool overlaid = DeferredPages(mirror.host) != 0u;

    mirror.checkedEpoch = epoch;
    mirror.checkedGeneration = generation;

    if (mirror.writeMask == ~0ull) return true;

    if (mirror.known)
    {
        U64 hash = 0u;

        if (overlaid)
        {
            alignas(64) U8 copy[PAGE];

            std::memcpy(copy, mirror.host, PAGE);
            hash = HashBlock(OverlayDeferred(mirror.host, copy) ? copy : mirror.host, PAGE, 0u, HashUse::Check);
        }
        else
        {
            hash = HashBlock(mirror.host, PAGE, 0u, HashUse::Check);
        }

        if (hash == mirror.hash) return true;
    }

    // Guest CPUs may be writing the page right now. Hashing the private copy keeps the hash true to what VRAM receives.
    alignas(64) U8 copy[PAGE];

    std::memcpy(copy, mirror.host, PAGE);

    if (overlaid) OverlayDeferred(mirror.host, copy);
    if (WriteIdleMirror(mirror, copy)) return true;

    Slice staging = {};

    if (!ArenaAllocate(stagingArena, PAGE, PAGE, staging))
    {
        mirror.checkedEpoch = 0u;

        return false;
    }

    std::memcpy(staging.mapped, copy, PAGE);

    const U64 hash = HashBlock(copy, PAGE, 0u, HashUse::Upload);

    {
        std::lock_guard<std::mutex> lock(mirrorMutex);

        mirror.hash = hash;
        mirror.known = true;
        mirror.uploadTicket = CurrentTicket();
        mirror.version = ++mirrorVersions;
    }

    std::vector<CopyGroup> late;
    std::vector<CopyGroup>& copies = used ? late : preludeCopies;

    for (U32 granule = 0; granule < 64u;)
    {
        if (((mirror.writeMask >> granule) & 1u) != 0u)
        {
            ++granule;
            continue;
        }

        const U32 start = granule;

        while (granule < 64u && ((mirror.writeMask >> granule) & 1u) == 0u) ++granule;

        const U64 offset = static_cast<U64>(start) * GRANULE_BYTES;

        AddCopy(copies, staging.buffer, staging.offset + offset, mirror.buffer, mirror.offset + offset, static_cast<U64>(granule - start) * GRANULE_BYTES);
    }

    // Commands already recorded must keep seeing the old contents, so a page they use is updated in line with them.
    if (used) RecordCopies(BeginOperation(Work::Upload), late);

    uploadedBytes += PAGE;

    return true;
}

// `overwritten`: the command replaces every byte of the page and reads none, so its contents are not compared or uploaded. The mirror
// then stays unchecked, and any other use in this command buffer checks it first.
static Mirror* MirrorFor(U8* host, U64 generation, bool overwritten)
{
    Mirror* mirror = FindMirror(host);

    if (mirror == nullptr)
    {
        std::lock_guard<std::mutex> lock(mirrorMutex);

        const auto created = mirrors.try_emplace(reinterpret_cast<U64>(host)).first;

        created->second = {};
        created->second.host = host;

        if (!PlaceMirror(created->second))
        {
            mirrors.erase(created);
            exhausted = true;

            return nullptr;
        }

        mirror = &created->second;
    }

    if (!overwritten && !ValidateMirror(*mirror, generation))
    {
        exhausted = true;

        return nullptr;
    }

    mirror->usedEpoch = epoch;

    return mirror;
}

// ---------------------------------------------------------------------------------------------------------------------------
// GMEM and raster images
// ---------------------------------------------------------------------------------------------------------------------------

// An optimally tiled attachment paired with the linear buffer range that compute kernels and depth tests use.
struct RasterImage
{
    Image image;
    VkBuffer buffer;
    U64 offset;
    U64 bytes;
    U32 rowTexels;
    // `current`: the image shows the latest contents. `dirty`: the buffer does not.
    bool current;
    bool dirty;
    U64 usedEpoch;
    U64 memory;
};

static constexpr U64 GMEM_IMAGE_LIMIT = 96ull * MIB;

static U8* gmemShadow;
static U8* gmemSynced;
static U64 gmemBytes;
static Buffer gmemBuffer;
// VRAM is newer than the shadow; the CPU may have written the shadow since the last flush; copy VRAM back at the next submit.
static bool gmemDirty;
static bool gmemCheck;
static bool gmemDownload;
static U64 gmemDownloads;
static std::unordered_map<U64, RasterImage> gmemImages;
static U64 gmemImageBytes;

static void TransitionImage(VkCommandBuffer commands, Image& image)
{
    if (image.initialised) return;

    VkImageMemoryBarrier2 barrier = {};
    VkDependencyInfo dependency = {};

    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask = ALL_STAGES;
    barrier.srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT;
    barrier.dstStageMask = ALL_STAGES;
    barrier.dstAccessMask = ALL_ACCESS;
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image.handle;
    barrier.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, VK_REMAINING_MIP_LEVELS, 0u, VK_REMAINING_ARRAY_LAYERS };
    dependency.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dependency.imageMemoryBarrierCount = 1u;
    dependency.pImageMemoryBarriers = &barrier;
    vkCmdPipelineBarrier2(commands, &dependency);
    image.initialised = true;
}

static VkBufferImageCopy RasterRegion(const RasterImage& raster)
{
    VkBufferImageCopy region = {};

    region.bufferOffset = raster.offset;
    region.bufferRowLength = raster.rowTexels;
    region.bufferImageHeight = raster.image.height;
    region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
    region.imageExtent = { raster.image.width, raster.image.height, 1u };

    return region;
}

static void StoreRaster(RasterImage& raster)
{
    if (!raster.dirty) return;

    const VkCommandBuffer commands = BeginOperation(Work::Copy);
    const VkBufferImageCopy region = RasterRegion(raster);

    vkCmdCopyImageToBuffer(commands, raster.image.handle, VK_IMAGE_LAYOUT_GENERAL, raster.buffer, 1u, &region);
    raster.dirty = false;
}

static void LoadRaster(RasterImage& raster)
{
    if (raster.current) return;

    const VkCommandBuffer commands = BeginOperation(Work::Copy);
    const VkBufferImageCopy region = RasterRegion(raster);

    TransitionImage(commands, raster.image);
    vkCmdCopyBufferToImage(commands, raster.buffer, raster.image.handle, VK_IMAGE_LAYOUT_GENERAL, 1u, &region);
    raster.current = true;
}

static bool CreateRaster(VkFormat format, U32 width, U32 height, U32 pitch, U32 bytesPerPixel, VkBuffer buffer, U64 offset, bool sampled,
                         RasterImage& raster)
{
    raster = {};

    if (pitch % bytesPerPixel != 0u || offset % bytesPerPixel != 0u || pitch / bytesPerPixel < width) return false;
    if (!CreateImage(ImageShape{ format, width, height, 1u, 1u, false, true, false, sampled }, raster.image)) return false;

    raster.buffer = buffer;
    raster.offset = offset;
    raster.bytes = static_cast<U64>(pitch) * height;
    raster.rowTexels = pitch / bytesPerPixel;
    raster.memory = raster.image.allocation.size;

    return true;
}

// Uploads what the CPU rasteriser wrote into the GMEM shadow since the last flush.
static void SyncGmem()
{
    if (!gmemCheck || gmemBuffer.handle == VK_NULL_HANDLE) return;

    gmemCheck = false;

    std::vector<CopyGroup> copies;

    for (U64 offset = 0; offset < gmemBytes; offset += PAGE)
    {
        if (std::memcmp(gmemShadow + offset, gmemSynced + offset, PAGE) == 0) continue;

        Slice staging = {};

        if (!ArenaAllocate(stagingArena, PAGE, PAGE, staging))
        {
            Refuse("no staging memory for GMEM");

            return;
        }

        std::memcpy(gmemSynced + offset, gmemShadow + offset, PAGE);
        std::memcpy(staging.mapped, gmemSynced + offset, PAGE);
        AddCopy(copies, staging.buffer, staging.offset, gmemBuffer.handle, offset, PAGE);

        for (auto& entry : gmemImages)
        {
            RasterImage& raster = entry.second;

            if (offset < raster.offset + raster.bytes && raster.offset < offset + PAGE) raster.current = false;
        }
    }

    if (!copies.empty()) RecordCopies(BeginOperation(Work::Upload), copies);
}

// Call before a shader uses the GMEM buffer range.
static void UseGmemBuffer(U64 offset, U64 bytes, bool write)
{
    SyncGmem();

    for (auto& entry : gmemImages)
    {
        RasterImage& raster = entry.second;

        if (offset >= raster.offset + raster.bytes || raster.offset >= offset + bytes) continue;

        StoreRaster(raster);

        if (write) raster.current = false;
    }

    if (write) gmemDirty = true;
}

// Call before rendering to a GMEM attachment.
static void UseGmemImage(RasterImage& target)
{
    SyncGmem();
    target.usedEpoch = epoch;

    if (!(target.current && target.dirty))
    {
        for (auto& entry : gmemImages)
        {
            RasterImage& raster = entry.second;

            if (&raster == &target || target.offset >= raster.offset + raster.bytes || raster.offset >= target.offset + target.bytes) continue;

            StoreRaster(raster);
            raster.current = false;
        }

        LoadRaster(target);
    }

    target.dirty = true;
    gmemDirty = true;
}

static void EvictGmemImages()
{
    if (gmemImageBytes <= GMEM_IMAGE_LIMIT) return;

    for (auto entry = gmemImages.begin(); entry != gmemImages.end();)
    {
        if (entry->second.usedEpoch == epoch || entry->second.dirty)
        {
            ++entry;
            continue;
        }

        gmemImageBytes -= entry->second.memory;
        RetireImage(entry->second.image);
        entry = gmemImages.erase(entry);
    }
}

Types::U8* GpuMetal::GmemStorage(U64 bytes)
{
    if (!GpuMetal::Enabled()) return gmemShadow != nullptr && gmemBytes >= bytes ? gmemShadow : nullptr;
    if (gmemShadow != nullptr) return gmemBytes >= bytes ? gmemShadow : nullptr;

    const U64 length = AlignUp(bytes, 16384u);

    if (!CreateBuffer(length, MemoryKind::Buffer, gmemBuffer)) return nullptr;

    void* shadow = nullptr;
    void* synced = nullptr;

    if (::posix_memalign(&shadow, 16384u, length) != 0 || ::posix_memalign(&synced, 16384u, length) != 0)
    {
        std::free(shadow);
        DestroyBuffer(gmemBuffer);

        return nullptr;
    }

    gmemBytes = length;
    gmemShadow = static_cast<U8*>(shadow);
    gmemSynced = static_cast<U8*>(synced);
    std::memset(gmemShadow, 0, length);
    std::memset(gmemSynced, 0, length);
    vkCmdFillBuffer(BeginOperation(Work::Upload), gmemBuffer.handle, 0u, VK_WHOLE_SIZE, 0u);

    return gmemShadow;
}

static bool InGmem(U64 iova, U64 bytes)
{
    return iova < GpuExec::GMEM_IOVA + gmemBytes && GpuExec::GMEM_IOVA < iova + bytes;
}

// ---------------------------------------------------------------------------------------------------------------------------
// Page tables and surface layouts
// ---------------------------------------------------------------------------------------------------------------------------

enum class PageUse : U8
{
    None,        // no command looks at this entry
    Checked,
    Overwritten, // see MirrorFor
};

// `uses` has an entry for each page, and `variant` tells apart the ranges that differ only in it. Without `uses` every page is checked.
static bool MapPages(const GpuMemory::Space& space, U64 first, U32 count, bool write, U32& index, const PageUse* uses = nullptr, U64 variant = 0u)
{
    if (InGmem(first, static_cast<U64>(count) * PAGE))
    {
        const U64 start = std::max(first, GpuExec::GMEM_IOVA) - GpuExec::GMEM_IOVA;
        const U64 end = std::min(first + static_cast<U64>(count) * PAGE - GpuExec::GMEM_IOVA, gmemBytes);

        UseGmemBuffer(start, end - start, write);
    }

    const U64 generation = GpuMemory::WriteGeneration();
    const U64 whole = Mix(Mix(HASH_SEED, first), (static_cast<U64>(count) << 1) | (write ? 1u : 0u));
    const U64 key = uses != nullptr ? Mix(whole, variant) : whole;
    const auto cached = pageRanges.find(key);

    if (cached != pageRanges.end() && cached->second.generation == generation)
    {
        index = cached->second.index;

        return true;
    }

    U64 offset = 0u;

    if (!Upload(static_cast<U64>(count) * 8ull, 8ull, offset)) return false;

    U64* entries = reinterpret_cast<U64*>(UploadPointer(offset));

    for (U32 page = 0; page < count; ++page)
    {
        entries[page] = 0ull;

        if (uses != nullptr && uses[page] == PageUse::None) continue;

        const U64 iova = first + static_cast<U64>(page) * PAGE;
        U8* host = space.page(space.opaque, iova, write);

        if (host == nullptr) continue;

        if (gmemShadow != nullptr && host >= gmemShadow && host < gmemShadow + gmemBytes)
        {
            entries[page] = gmemBuffer.address + static_cast<U64>(host - gmemShadow);
            continue;
        }

        const Mirror* mirror = MirrorFor(host, generation, uses != nullptr && uses[page] == PageUse::Overwritten);

        if (mirror == nullptr) return false;

        entries[page] = mirror->address;
        ++counters.pagesMapped;
    }

    index = static_cast<U32>(offset / 8ull);
    pageRanges[key] = PageRange{ index, generation };

    return true;
}

static void NoteRange(U64 address, U64 bytes)
{
    ++gpuWriteGeneration;
    RecordWrite(writtenRanges, address, bytes);
    RecordHistory(address, bytes);
}

static ClaimedPage ResolveClaimed(const GpuMemory::Space& space, U64 page)
{
    return ClaimedPage{ space.page(space.opaque, page, true), GpuMemory::ClaimPage(space, page) };
}

static bool SameClaim(const GpuMemory::Claim& left, const GpuMemory::Claim& right)
{
    return left.page == right.page && left.pageTable == right.pageTable && left.submission == right.submission;
}

// Registers bytes a shader is about to write, so that they reach guest RAM when the command buffer completes.
template <typename PageAt>
static void NotePages(U64 address, U64 bytes, PageAt pageAt)
{
    const U64 end = address + bytes;

    for (U64 cursor = address; cursor < end;)
    {
        const U64 page = cursor & ~GpuMemory::PAGE_OFFSET_MASK;
        const U64 stop = std::min(page + PAGE, end);
        const ClaimedPage claimed = pageAt(page);
        U8* const host = claimed.host;
        const U32 begin = static_cast<U32>(cursor - page);
        const U32 finish = static_cast<U32>(stop - page);

        cursor = stop;

        if (host == nullptr) continue;

        Mirror* const found = FindMirror(host);

        if (found == nullptr || found->usedEpoch != epoch) continue;

        Mirror& mirror = *found;
        const U32 firstGranule = begin / GRANULE_BYTES;
        const U32 lastGranule = (finish - 1u) / GRANULE_BYTES;
        const U64 upper = lastGranule == 63u ? ~0ull : (1ull << (lastGranule + 1u)) - 1ull;

        // A page mapped at two addresses is delivered once for each, as either mapping can go away.
        if (mirror.writtenBatch != writtenBatch || !SameClaim(writtenPages[mirror.writtenIndex].claim, claimed.claim))
        {
            mirror.writtenBatch = writtenBatch;
            mirror.writtenIndex = static_cast<U32>(writtenPages.size());
            writtenPages.push_back(ReadbackPage{ &mirror, host, nullptr, 0u, 0u, claimed.claim });
        }

        {
            std::lock_guard<std::mutex> lock(mirrorMutex);

            mirror.writeMask |= upper & ~((1ull << firstGranule) - 1ull);
            mirror.writeTicket = CurrentTicket();
            mirror.version = ++mirrorVersions;
        }

        const PageSpan span = { mirror.writtenIndex, static_cast<U16>(begin), static_cast<U16>(finish) };
        // Rewriting the same surface is the common case; its spans were appended in the same order.
        const bool repeated = std::any_of(writtenSpans.rbegin(), writtenSpans.rbegin() + static_cast<std::ptrdiff_t>(std::min<std::size_t>(writtenSpans.size(), 4u)),
                                          [&span](const PageSpan& old) { return old.page == span.page && old.begin <= span.begin && old.end >= span.end; });

        if (!repeated) writtenSpans.push_back(span);
    }
}

template <typename PageAt>
static void NoteWrittenPages(U64 address, U64 bytes, PageAt pageAt)
{
    if (bytes == 0u || InGmem(address, bytes)) return;

    NoteRange(address, bytes);
    NotePages(address, bytes, pageAt);
}

static void NoteWritten(const GpuMemory::Space& space, U64 address, U64 bytes)
{
    NoteWrittenPages(address, bytes, [&space](U64 page) { return ResolveClaimed(space, page); });
}

static U64 SurfaceBytes(const Surface::View& view);

// [ForEachPage] tests/dm2q/test_surface_pages.py compiles this part by itself.
// Calls fn(address, bytes) for every piece of guest memory that holds texels of the rectangle, at most a page each. False when the layout
// does not say, with nothing called. UBWC flags are not included: the GPU never writes them, Surface::BeginWrite does so in guest RAM.
template <typename Function>
static bool ForEachPage(const Surface::View& view, U32 x, U32 y, U32 width, U32 height, Function fn)
{
    constexpr U64 SIZE = 4096ull;
    const U64 base = view.desc.address;

    if (width == 0u || height == 0u) return true;
    if (static_cast<U64>(x) + width > view.desc.width || static_cast<U64>(y) + height > view.desc.height || view.bytesPerPixel == 0u) return false;

    if (view.desc.tileMode == Surface::TILE6_LINEAR)
    {
        const U64 rowBytes = static_cast<U64>(width) * view.bytesPerPixel;
        const U64 first = base + static_cast<U64>(y) * view.desc.pitch + static_cast<U64>(x) * view.bytesPerPixel;
        // Rows that share pages go out together: reading back the gap between them is cheaper than keeping track of it.
        const bool joined = view.desc.pitch - std::min<U64>(rowBytes, view.desc.pitch) < SIZE;
        const U64 rows = joined ? 1u : height;
        const U64 bytes = joined ? static_cast<U64>(height - 1u) * view.desc.pitch + rowBytes : rowBytes;

        for (U64 row = 0; row < rows; ++row)
        {
            const U64 start = first + row * view.desc.pitch;

            for (U64 cursor = start; cursor < start + bytes;)
            {
                const U64 stop = std::min<U64>((cursor & ~(SIZE - 1ull)) + SIZE, start + bytes);

                fn(cursor, stop - cursor);
                cursor = stop;
            }
        }

        return true;
    }

    // A macrotile is 4x4 blocks and exactly one page; the bank swizzle moves whole macrotiles within their row.
    if (view.splitChannels || base % SIZE != 0u || view.macrotileStride == 0u || view.desc.bank.highestBankBit < 14u) return false;

    const U32 tileWidth = 4u * view.blockWidth;
    const U32 tileHeight = 4u * view.blockHeight;

    for (U32 tileY = y / tileHeight; tileY <= (y + height - 1u) / tileHeight; ++tileY)
    {
        const U32 swizzle = static_cast<U32>((static_cast<U64>((tileY << 2) & view.bankMask) << view.bankShift) / SIZE);

        for (U32 tileX = x / tileWidth; tileX <= (x + width - 1u) / tileWidth; ++tileX)
            fn(base + (static_cast<U64>(tileY) * view.macrotileStride + (tileX ^ swizzle)) * SIZE, SIZE);
    }

    return true;
}
// [/ForEachPage]

// Registers the part of a surface a kernel is about to write. Overlap checks still go by the whole surface.
static void NoteWrittenRect(const GpuMemory::Space& space, const Surface::View& view, U32 x, U32 y, U32 width, U32 height)
{
    const U64 total = SurfaceBytes(view);
    const U64 end = view.desc.address + total;

    if (InGmem(view.desc.address, total)) return;

    const auto pageAt = [&space](U64 page) { return ResolveClaimed(space, page); };
    const bool exact = ForEachPage(view, x, y, width, height, [&](U64 address, U64 bytes) {
        if (address < end) NotePages(address, std::min(bytes, end - address), pageAt);
    });

    if (exact) NoteRange(view.desc.address, total);
    else NoteWritten(space, view.desc.address, total);
}

static U64 SurfaceBytes(const Surface::View& view)
{
    const bool tiled = view.desc.tileMode != Surface::TILE6_LINEAR;
    const U64 rows = tiled ? AlignUp(view.desc.height, 4ull * view.blockHeight) : view.desc.height;

    return rows * view.desc.pitch;
}

struct TexelRect
{
    U32 x;
    U32 y;
    U32 width;
    U32 height;
};

// Marks the pages that hold only texels of `rect`, so nothing of a neighbour and no padding. Needs a surface that ForEachPage knows.
static void MarkOverwritten(const Surface::View& view, const TexelRect& rect, U64 first, std::vector<PageUse>& uses)
{
    TexelRect inner = rect;

    if (view.desc.tileMode != Surface::TILE6_LINEAR)
    {
        const U32 tileWidth = 4u * view.blockWidth;
        const U32 tileHeight = 4u * view.blockHeight;
        const U32 right = (rect.x + rect.width) / tileWidth * tileWidth;
        const U32 bottom = (rect.y + rect.height) / tileHeight * tileHeight;

        inner.x = (rect.x + tileWidth - 1u) / tileWidth * tileWidth;
        inner.y = (rect.y + tileHeight - 1u) / tileHeight * tileHeight;

        if (right <= inner.x || bottom <= inner.y) return;

        inner.width = right - inner.x;
        inner.height = bottom - inner.y;
    }
    else if (static_cast<U64>(rect.width) * view.bytesPerPixel != view.desc.pitch)
    {
        return; // the end of each row shares its page with something else, or may do so
    }

    ForEachPage(view, inner.x, inner.y, inner.width, inner.height, [&](U64 address, U64 bytes) {
        const U64 page = (address - first) / PAGE;

        if (bytes == PAGE && page < uses.size()) uses[page] = PageUse::Overwritten;
    });
}

// `used`: the only texels that commands touch through this layout; null for all of the surface. `overwritten`: the ones that they replace
// completely without reading them.
static bool Layout(const GpuMemory::Space& space, const Surface::View& view, bool write, GpuMetalMsl::SurfaceLayout& layout,
                   const TexelRect* used = nullptr, const TexelRect* overwritten = nullptr)
{
    if (view.splitChannels) return false;

    const bool tiled = view.desc.tileMode != Surface::TILE6_LINEAR;
    const U64 first = view.desc.address & ~GpuMemory::PAGE_OFFSET_MASK;
    const U64 end = AlignUp(view.desc.address + SurfaceBytes(view), PAGE);
    const U64 count = (end - first) / PAGE;

    if (count == 0ull || count > 0x7FFFFull) return false;

    layout = {};
    layout.address = view.desc.address;
    layout.pageBase = first;
    layout.pageCount = static_cast<U32>(count);
    layout.pitch = view.desc.pitch;
    layout.bytesPerPixel = view.bytesPerPixel;
    layout.tiled = tiled ? 1u : 0u;
    layout.blockWidth = view.blockWidth;
    layout.blockHeight = view.blockHeight;
    layout.macrotileStride = view.macrotileStride;
    layout.bankMask = view.bankMask;
    layout.bankShift = view.bankShift;
    layout.eightChannel = view.desc.bank.macrotile8Channel ? 1u : 0u;

    if ((used == nullptr && overwritten == nullptr) || !PartialPages() || InGmem(first, count * PAGE))
    {
        return MapPages(space, first, layout.pageCount, write, layout.pageIndex);
    }

    static std::vector<PageUse> uses;
    const TexelRect whole = { 0u, 0u, view.desc.width, view.desc.height };
    const TexelRect& touched = used != nullptr ? *used : whole;

    uses.assign(static_cast<std::size_t>(count), used != nullptr ? PageUse::None : PageUse::Checked);

    const bool known = ForEachPage(view, touched.x, touched.y, touched.width, touched.height, [&](U64 address, U64) {
        const U64 page = (address - first) / PAGE;

        if (page < count) uses[page] = PageUse::Checked;
    });

    if (!known) return MapPages(space, first, layout.pageCount, write, layout.pageIndex);
    if (overwritten != nullptr) MarkOverwritten(view, *overwritten, first, uses);

    const U64 variant = HashBlock(reinterpret_cast<const U8*>(uses.data()), uses.size(), HASH_SEED, HashUse::Check);

    return MapPages(space, first, layout.pageCount, write, layout.pageIndex, uses.data(), variant);
}

// A layout over a VRAM buffer instead of guest memory.
static bool LinearLayout(U64 address, U32 pitch, U32 bytesPerPixel, U32 height, GpuMetalMsl::SurfaceLayout& layout)
{
    const U64 count = AlignUp(static_cast<U64>(pitch) * height, PAGE) / PAGE;
    U64 offset = 0u;

    if (!Upload(count * 8ull, 8ull, offset)) return false;

    U64* entries = reinterpret_cast<U64*>(UploadPointer(offset));

    for (U64 page = 0; page < count; ++page) entries[page] = address + page * PAGE;

    layout = {};
    layout.pageCount = static_cast<U32>(count);
    layout.pageIndex = static_cast<U32>(offset / 8ull);
    layout.pitch = pitch;
    layout.bytesPerPixel = bytesPerPixel;
    layout.blockWidth = 1u;
    layout.blockHeight = 1u;

    return true;
}

static VkPipeline copyPipeline;
static VkPipeline fillPipeline;
static VkPipeline setupPipeline;

static bool DispatchSurface(VkPipeline pipeline, U64 paramsOffset, U64 paramsBytes, U32 width, U32 height)
{
    const VkCommandBuffer commands = BeginOperation(Work::Copy);
    const Binding bindings[2] = { { GpuVulkanGlsl::BINDING_PARAMS, UploadSlice(paramsOffset, paramsBytes) }, { GpuVulkanGlsl::BINDING_PAGES, PagesSlice() } };

    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);

    if (BindSet(VK_PIPELINE_BIND_POINT_COMPUTE, bindings, 2u, nullptr, nullptr) == VK_NULL_HANDLE) return false;

    vkCmdDispatch(commands, (width + GpuVulkanGlsl::SURFACE_GROUP - 1u) / GpuVulkanGlsl::SURFACE_GROUP,
                  (height + GpuVulkanGlsl::SURFACE_GROUP - 1u) / GpuVulkanGlsl::SURFACE_GROUP, 1u);

    return true;
}

static VkPipeline BuiltinPipeline(const std::string& source, const char* name);

// The copy kernel for COPY_FLIP_Y. It is separate because the text of the other one is pinned (ShaderTargetTest), and built by the first
// flipped copy because many phones never make one. Null on a CPU device: there GpuCpuCopy flips, or else the caller.
static VkPipeline FlipPipeline()
{
    static const VkPipeline pipeline = vk.software ? VK_NULL_HANDLE : BuiltinPipeline(GpuVulkanGlsl::FlippedCopyKernelSource(), "copy-flipped");

    return pipeline;
}

static bool EncodeSurfaceCopy(const GpuMetalMsl::CopyParams& params)
{
    U64 offset = 0u;

    if (vk.hostCopies) return QueueHostOperation(HostOperation{ false, params, {} });

    const bool flipped = (params.mode & GpuMetalMsl::COPY_FLIP_Y) != 0u;
    GpuMetalMsl::CopyParams kernel = params;

    // The kernels know only the other bits.
    kernel.mode &= ~GpuMetalMsl::COPY_FLIP_Y;

    return UploadData(&kernel, sizeof(kernel), STORAGE_ALIGNMENT, offset) &&
           DispatchSurface(flipped ? FlipPipeline() : copyPipeline, offset, sizeof(kernel), kernel.width, kernel.height);
}

static bool EncodeSurfaceFill(const GpuMetalMsl::FillParams& params)
{
    U64 offset = 0u;

    if (vk.hostCopies) return QueueHostOperation(HostOperation{ true, {}, params });

    return UploadData(&params, sizeof(params), STORAGE_ALIGNMENT, offset) &&
           DispatchSurface(fillPipeline, offset, sizeof(params), params.width, params.height);
}

static bool Prepare()
{
    if (!GpuMetal::Enabled()) return false;

    CollectReadbacks();
    exhausted = false;

    return true;
}

// ---------------------------------------------------------------------------------------------------------------------------
// Staged render targets
// ---------------------------------------------------------------------------------------------------------------------------

struct StagedTarget
{
    U64 key;
    U64 address;
    U64 bytes;
    U32 format;
    U32 width;
    U32 height;
    U32 pitch;
    Surface::View view;
    GpuMetalMsl::SurfaceLayout guest;
    GpuMetalMsl::SurfaceLayout staging;
    Buffer buffer;
    RasterImage raster;
    VkFormat pixelFormat;
    bool loaded;
    bool dirty;
    U64 usedEpoch;
    // Changes whenever the contents do, and is never reused.
    U64 serial;
    // Write-back can happen after the submission's address space is gone.
    std::vector<ClaimedPage> pages;
};

static constexpr std::size_t STAGED_TARGET_LIMIT = 24u;

static std::list<StagedTarget> staged;
static U64 stagedSerial;

static bool PixelFormat(U32 format, U32 swap, VkFormat& pixelFormat)
{
    const bool eightBit = format == Surface::FMT6_8_8_8_8_UNORM || format == Surface::FMT6_8_8_8_X8_UNORM;

    if (eightBit && swap == Surface::SWAP_WZYX) pixelFormat = VK_FORMAT_R8G8B8A8_UNORM;
    else if (eightBit && swap == Surface::SWAP_WXYZ) pixelFormat = VK_FORMAT_B8G8R8A8_UNORM;
    else if (swap != Surface::SWAP_WZYX) return false;
    else if (format == Surface::FMT6_10_10_10_2_UNORM || format == Surface::FMT6_10_10_10_2_UNORM_DEST) pixelFormat = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    else if (format == Surface::FMT6_8_UNORM) pixelFormat = VK_FORMAT_R8_UNORM;
    else if (format == Surface::FMT6_16_UNORM) pixelFormat = VK_FORMAT_R16_UNORM;
    else if (format == Surface::FMT6_16_16_UNORM) pixelFormat = VK_FORMAT_R16G16_UNORM;
    else if (format == Surface::FMT6_16_16_16_16_UNORM) pixelFormat = VK_FORMAT_R16G16B16A16_UNORM;
    else if (format == Surface::FMT6_16_FLOAT) pixelFormat = VK_FORMAT_R16_SFLOAT;
    else if (format == Surface::FMT6_16_16_FLOAT) pixelFormat = VK_FORMAT_R16G16_SFLOAT;
    else if (format == Surface::FMT6_16_16_16_16_FLOAT) pixelFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
    else if (format == Surface::FMT6_32_FLOAT) pixelFormat = VK_FORMAT_R32_SFLOAT;
    else if (format == Surface::FMT6_32_32_FLOAT) pixelFormat = VK_FORMAT_R32G32_SFLOAT;
    else if (format == Surface::FMT6_32_32_32_32_FLOAT) pixelFormat = VK_FORMAT_R32G32B32A32_SFLOAT;
    else if (format == Surface::FMT6_11_11_10_FLOAT) pixelFormat = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    else return false;

    static std::unordered_map<U32, bool> usable;
    const auto known = usable.find(static_cast<U32>(pixelFormat));

    if (known != usable.end()) return known->second;

    return usable[static_cast<U32>(pixelFormat)] =
               FormatUsable(pixelFormat, VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT |
                                             VK_FORMAT_FEATURE_TRANSFER_SRC_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT);
}

// Call before a kernel or depth test uses the linear side of a staged target.
static void UseStagedBuffer(StagedTarget& target, bool write)
{
    StoreRaster(target.raster);
    target.usedEpoch = epoch;

    if (!write) return;

    target.raster.current = false;
    target.serial = ++stagedSerial;
}

static bool EncodeCopy(const GpuMetalMsl::SurfaceLayout& source, const GpuMetalMsl::SurfaceLayout& destination, U32 x, U32 y, U32 width, U32 height)
{
    GpuMetalMsl::CopyParams params = {};

    if (width == 0u || height == 0u) return true;

    params.source = source;
    params.destination = destination;
    params.sourceX = x;
    params.sourceY = y;
    params.destinationX = x;
    params.destinationY = y;
    params.width = width;
    params.height = height;
    params.sourceSamples = 1u;
    params.destinationSamples = 1u;
    params.mode = GpuMetalMsl::COPY_DUPLICATE;

    return EncodeSurfaceCopy(params);
}

static bool WriteBack(StagedTarget& target)
{
    if (!target.dirty) return true;

    UseStagedBuffer(target, false);

    if (!EncodeCopy(target.staging, target.guest, 0u, 0u, target.width, target.height)) return false;

    const U64 first = target.address & ~GpuMemory::PAGE_OFFSET_MASK;

    NoteWrittenPages(target.address, target.bytes, [&target, first](U64 page) { return target.pages[(page - first) / PAGE]; });
    target.dirty = false;

    return true;
}

static bool SettleOverlaps(U64 address, U64 bytes, const StagedTarget* keep)
{
    for (StagedTarget& target : staged)
    {
        if (&target == keep || !target.loaded) continue;
        if (address >= target.address + target.bytes || target.address >= address + bytes) continue;
        if (!WriteBack(target)) return false;

        target.loaded = false;
    }

    return true;
}

static bool SettleView(const Surface::View& view)
{
    return SettleOverlaps(view.desc.address, SurfaceBytes(view), nullptr);
}

static void WriteBackAll()
{
    for (StagedTarget& target : staged)
    {
        if (target.loaded && !WriteBack(target)) Refuse("render target write-back did not fit in the upload buffer");
    }
}

static U64 StageKey(const Surface::Desc& desc, U32 swap)
{
    U64 key = Mix(desc.address, desc.format | (swap << 8));

    key = Mix(key, desc.flagAddress);
    key = Mix(key, (static_cast<U64>(desc.width) << 32) | desc.height);

    return Mix(key, (static_cast<U64>(desc.pitch) << 8) | (desc.tileMode << 4) | (desc.ubwc ? 1u : 0u));
}

static StagedTarget* FindStaged(U64 key)
{
    for (StagedTarget& candidate : staged)
    {
        if (candidate.key == key) return &candidate;
    }

    return nullptr;
}

static bool LoadStaged(const GpuMemory::Space& space, StagedTarget& target, U32 coveredWidth, U32 coveredHeight)
{
    const Surface::Desc& desc = target.view.desc;

    if (!Types::IsOk(Surface::BeginRead(target.view, 0u, 0u, desc.width, desc.height))) return false;
    if (!Types::IsOk(Surface::BeginWrite(target.view, 0u, 0u, desc.width, desc.height))) return false;

    target.address = desc.address;
    target.bytes = SurfaceBytes(target.view);
    target.pages.clear();

    for (U64 page = target.address & ~GpuMemory::PAGE_OFFSET_MASK; page < target.address + target.bytes; page += PAGE)
    {
        target.pages.push_back(ResolveClaimed(space, page));
    }

    if (!SettleOverlaps(target.address, target.bytes, &target)) return false;

    coveredWidth = std::min(coveredWidth, target.width);
    coveredHeight = std::min(coveredHeight, target.height);

    // WriteBack replaces every texel, and only the ones outside the covered part are read before that.
    const TexelRect covered = { 0u, 0u, coveredWidth, coveredHeight };

    if (!Layout(space, target.view, true, target.guest, nullptr, coveredWidth != 0u && coveredHeight != 0u ? &covered : nullptr) ||
        !LinearLayout(target.buffer.address, target.pitch, target.view.bytesPerPixel, target.height, target.staging))
    {
        return false;
    }

    // The old contents are being replaced, not kept.
    target.raster.dirty = false;
    UseStagedBuffer(target, true);

    if (!EncodeCopy(target.guest, target.staging, coveredWidth, 0u, target.width - coveredWidth, coveredHeight)) return false;
    if (!EncodeCopy(target.guest, target.staging, 0u, coveredHeight, target.width, target.height - coveredHeight)) return false;

    target.loaded = true;
    target.dirty = coveredWidth != 0u && coveredHeight != 0u;

    return true;
}

static StagedTarget* StagedFor(const GpuMemory::Space& space, const Surface::View& view, U32 coveredWidth, U32 coveredHeight)
{
    StagedTarget* target = FindStaged(StageKey(view.desc, view.desc.swap));

    if (target == nullptr || target->format != view.desc.format) return nullptr;
    if (target->loaded) return target;
    if (coveredWidth * 2u < target->width || coveredHeight * 2u < target->height) return nullptr;

    target->view = view;

    return LoadStaged(space, *target, coveredWidth, coveredHeight) ? target : nullptr;
}

static void ReleaseStaged(StagedTarget& target)
{
    RetireImage(target.raster.image);
    RetireBuffer(target.buffer);
}

static void TrimStaged()
{
    while (staged.size() > STAGED_TARGET_LIMIT)
    {
        auto oldest = staged.end();

        for (auto entry = staged.begin(); entry != staged.end(); ++entry)
        {
            if (!entry->loaded && (oldest == staged.end() || entry->usedEpoch < oldest->usedEpoch)) oldest = entry;
        }

        if (oldest == staged.end()) return;

        ReleaseStaged(*oldest);
        staged.erase(oldest);
    }
}

static StagedTarget* StageTarget(const GpuMemory::Space& space, const GpuState::TargetPlan& plan)
{
    const Surface::Desc& desc = plan.target.desc;
    const U64 key = StageKey(desc, plan.swap);
    StagedTarget* target = FindStaged(key);

    if (target == nullptr)
    {
        StagedTarget fresh = {};

        if (!PixelFormat(plan.format, plan.swap, fresh.pixelFormat) || desc.width == 0u || desc.height == 0u) return nullptr;

        const U32 bytesPerPixel = GpuSurface::BytesPerPixel(plan.format);

        fresh.key = key;
        fresh.format = plan.format;
        fresh.width = desc.width;
        fresh.height = desc.height;
        fresh.pitch = static_cast<U32>(AlignUp(static_cast<U64>(desc.width) * bytesPerPixel, 256u));

        if (!CreateBuffer(AlignUp(static_cast<U64>(fresh.pitch) * desc.height, PAGE), MemoryKind::Buffer, fresh.buffer)) return nullptr;

        staged.push_back(fresh);
        target = &staged.back();
    }

    target->usedEpoch = epoch;

    if (target->loaded) return target;
    if (!GpuSurface::Open(plan.target, space, target->view, "render target")) return nullptr;

    return LoadStaged(space, *target, 0u, 0u) ? target : nullptr;
}

static RasterImage* StagedRaster(StagedTarget& target)
{
    if (target.raster.image.handle == VK_NULL_HANDLE &&
        !CreateRaster(target.pixelFormat, target.width, target.height, target.pitch, GpuSurface::BytesPerPixel(target.format), target.buffer.handle, 0u,
                      vk.directTargets, target.raster))
    {
        return nullptr;
    }

    return &target.raster;
}

static void Continue();

bool GpuMetal::Fill(const GpuMemory::Space& space, Surface::View& view, U32 x, U32 y, U32 width, U32 height, const U8* packed, U32 byteMask)
{
    if (!Prepare()) return false;
    if (width == 0u || height == 0u) return true;
    if (view.bytesPerPixel > 16u) return false;

    const U32 fullMask = (1u << view.bytesPerPixel) - 1u;
    const bool replacing = (byteMask & fullMask) == fullMask;
    const bool covering = x == 0u && y == 0u && replacing;
    const TexelRect filled = { x, y, width, height };

    for (U32 attempt = 0; attempt < 2u; ++attempt)
    {
        // Looked up again on every attempt: Continue() unloads all staged targets.
        StagedTarget* target = StagedFor(space, view, covering ? width : 0u, covering ? height : 0u);

        if ((target == nullptr && !SettleView(view)) || (target != nullptr && !SettleOverlaps(target->address, target->bytes, target)))
        {
            Continue();
            continue;
        }

        GpuMetalMsl::FillParams params = {};
        bool ready = true;

        if (target != nullptr)
        {
            UseStagedBuffer(*target, true);
            params.destination = target->staging;
        }
        else
        {
            ready = Layout(space, view, true, params.destination, &filled, replacing ? &filled : nullptr);
        }

        params.x = x;
        params.y = y;
        params.width = width;
        params.height = height;
        params.byteMask = byteMask;
        std::memcpy(params.packed, packed, view.bytesPerPixel);

        if (ready && EncodeSurfaceFill(params))
        {
            if (target != nullptr) target->dirty = true;
            else NoteWrittenRect(space, view, x, y, width, height);

            ++counters.fills;

            return true;
        }

        Continue();
    }

    Refuse("fill could not be encoded");

    return false;
}

bool GpuMetal::Copy(const GpuMemory::Space& space, Surface::View& source, U32 sourceX, U32 sourceY, Surface::View& destination, U32 destinationX,
                    U32 destinationY, U32 width, U32 height, U32 sourceSamples, U32 destinationSamples, U32 mode)
{
    if (!Prepare()) return false;
    if (width == 0u || height == 0u) return true;
    // Without either the caller flips.
    if ((mode & GpuMetalMsl::COPY_FLIP_Y) != 0u && !vk.hostCopies && FlipPipeline() == VK_NULL_HANDLE) return false;
    if (source.bytesPerPixel > 16u || destination.bytesPerPixel > 16u) return false;
    if (source.bytesPerPixel != destination.bytesPerPixel &&
        (source.bytesPerPixel != destination.bytesPerPixel * sourceSamples || destinationSamples != 1u)) return false;

    // Samples are columns, except in system memory, where they are one wide pixel.
    const U32 columns = source.bytesPerPixel == destination.bytesPerPixel ? sourceSamples : 1u;
    const TexelRect from = { sourceX * columns, sourceY, width * columns, height };
    const TexelRect to = { destinationX * destinationSamples, destinationY, width * destinationSamples, height };

    for (U32 attempt = 0; attempt < 2u; ++attempt)
    {
        GpuMetalMsl::CopyParams params = {};

        params.sourceX = sourceX;
        params.sourceY = sourceY;
        params.destinationX = destinationX;
        params.destinationY = destinationY;
        params.width = width;
        params.height = height;
        params.sourceSamples = sourceSamples;
        params.destinationSamples = destinationSamples;
        params.mode = mode;

        // The source comes first: a page that is in both is then checked before the copy replaces it.
        if (SettleView(source) && SettleView(destination) && Layout(space, source, false, params.source, &from) &&
            Layout(space, destination, true, params.destination, &to, &to) && EncodeSurfaceCopy(params))
        {
            NoteWrittenRect(space, destination, destinationX * destinationSamples, destinationY, width * destinationSamples, height);
            ++counters.copies;

            return true;
        }

        Continue();
    }

    Refuse("copy could not be encoded");

    return false;
}

// ---------------------------------------------------------------------------------------------------------------------------
// Textures
// ---------------------------------------------------------------------------------------------------------------------------

static bool RefuseDraw(const char* why, U64 detail);
static bool PendingGpuWrites(U64 iova, U64 bytes);

static constexpr U64 NATIVE_COPY_ALIGNMENT = 256ull;
static constexpr U32 NATIVE_UNCHECKED = 0xFFFFFFFFu;
static constexpr U64 NATIVE_VOLUME_KEY = 1ull << 48;
static constexpr U32 NATIVE_ASTC_KEY = 0x10000u;
static constexpr U32 NATIVE_PLANAR_KEY = 0x20000u;
static constexpr U32 PLANAR_TEXEL_BYTES = 4u;

struct DecodedTexture
{
    U64 hash;
    U32 checkedSubmission;
    U64 checkedGeneration;
    Buffer buffer;
    U64 bytes;
    U64 layerStride;
    U64 levelOffset[GpuTexture::MAX_LEVELS];
    U32 levelPitch[GpuTexture::MAX_LEVELS];
    // Page table entries of the current command buffer.
    U64 tableEpoch;
    U32 tableIndex;
    U64 usedEpoch;
};

struct NativeTexture
{
    Image image;
    U64 bytes;
    U64 hash;
    bool valid;
    U32 checkedSubmission;
    U64 checkedWrites;
    U64 refreshedWrites;
    // The staged target contents this texture holds, or 0.
    U64 renderedSerial;
    // GuestVersion of the pages this texture was filled from, or 0. It then has no hash.
    U64 guestVersion;
    U32 lastSubmission;
    U64 usedEpoch;
};

struct NativeCopy
{
    U64 offset;
    U32 rowTexels;
    U32 width;
    U32 height;
    U32 level;
    U32 layer;
};

static std::unordered_map<U64, DecodedTexture> decodedTextures;
static std::unordered_map<U64, NativeTexture> nativeTextures;
static std::unordered_map<U64, VkSampler> samplerStates;

static U64 HashGuest(const GpuMemory::Space& space, U64 address, U64 bytes)
{
    const U64 end = address + bytes;
    U64 hash = HASH_SEED ^ bytes;

    for (U64 cursor = address; cursor < end;)
    {
        const U64 page = cursor & ~GpuMemory::PAGE_OFFSET_MASK;
        const U64 stop = std::min(page + PAGE, end);
        const U8* host = space.page(space.opaque, page, false);

        hash = host != nullptr ? HashBlock(host + (cursor - page), stop - cursor, hash, HashUse::Texture) : Mix(hash, page);
        cursor = stop;
    }

    return hash;
}

// Address range of all layers and levels.
static U64 BoundSpan(const GpuTexture::Bound& bound)
{
    const Surface::View& last = bound.levels[bound.levelCount - 1u].view;

    return last.desc.address + SurfaceBytes(last) - bound.descriptor.desc.address +
           static_cast<U64>(std::max(bound.layers, 1u) - 1u) * bound.descriptor.arrayPitch;
}

static void EvictDecoded(U32 submission, U64 needed)
{
    if (decodedBytes + needed <= DecodedBudget()) return;

    std::vector<std::pair<U32, U64>> candidates;

    for (const auto& entry : decodedTextures)
    {
        if (entry.second.buffer.handle != VK_NULL_HANDLE && entry.second.checkedSubmission != submission)
        {
            candidates.emplace_back(entry.second.checkedSubmission, entry.first);
        }
    }

    std::sort(candidates.begin(), candidates.end());

    for (const auto& candidate : candidates)
    {
        if (decodedBytes + needed <= DecodedBudget()) break;

        const auto entry = decodedTextures.find(candidate.second);

        decodedBytes -= entry->second.bytes;
        RetireBuffer(entry->second.buffer);
        decodedTextures.erase(entry);
    }
}

static void EvictNative(U32 submission, U64 needed)
{
    if (nativeBytes + needed <= NativeBudget()) return;

    std::vector<std::pair<U32, U64>> candidates;

    for (const auto& entry : nativeTextures)
    {
        if (entry.second.lastSubmission != submission) candidates.emplace_back(entry.second.lastSubmission, entry.first);
    }

    std::sort(candidates.begin(), candidates.end());

    for (const auto& candidate : candidates)
    {
        if (nativeBytes + needed <= NativeBudget()) break;

        const auto entry = nativeTextures.find(candidate.second);

        nativeBytes -= entry->second.bytes;
        RetireImage(entry->second.image);
        nativeTextures.erase(entry);
    }
}

static bool Idle(U64 usedEpoch)
{
    return usedEpoch + idleCommits < epoch;
}

// Frees what the guest has stopped using. Command buffers in flight may still read it, so it goes through the retired queue.
static void EvictIdle()
{
    // The scan is not free either.
    if (idleCommits == 0u || epoch % std::max<U64>(idleCommits / 8u, 1u) != 0u) return;

    for (auto entry = nativeTextures.begin(); entry != nativeTextures.end();)
    {
        if (!Idle(entry->second.usedEpoch))
        {
            ++entry;
            continue;
        }

        nativeBytes -= entry->second.bytes;
        RetireImage(entry->second.image);
        entry = nativeTextures.erase(entry);
    }

    for (auto entry = decodedTextures.begin(); entry != decodedTextures.end();)
    {
        if (!Idle(entry->second.usedEpoch))
        {
            ++entry;
            continue;
        }

        decodedBytes -= entry->second.bytes;
        RetireBuffer(entry->second.buffer);
        entry = decodedTextures.erase(entry);
    }

    for (auto target = staged.begin(); target != staged.end();)
    {
        if (target->loaded || !Idle(target->usedEpoch))
        {
            ++target;
            continue;
        }

        ReleaseStaged(*target);
        target = staged.erase(target);
    }
}

struct AstcLevel
{
    std::vector<U8> blocks;
    U32 blocksX;
    U32 blocksY;
    U32 width;
    U32 height;
    U8* destination;
    U32 pitch;
};

struct AstcJob
{
    std::vector<AstcLevel> levels;
    std::vector<std::pair<U32, U32>> rows;
    U32 blockWidth;
    U32 blockHeight;
    bool srgb;
    // Eight-bit output keeps the upper byte, which is what the specification prescribes for UNORM8 and sRGB decoding.
    bool narrow;
    U32 rowsPerBand;
};

static void DecodeBand(void* context, U32 band)
{
    const AstcJob& job = *static_cast<const AstcJob*>(context);
    const std::size_t first = static_cast<std::size_t>(band) * job.rowsPerBand;
    const std::size_t end = std::min(first + job.rowsPerBand, job.rows.size());
    const U32 texelBytes = job.narrow ? 4u : 8u;
    U16 texels[GpuTexture::MAX_BLOCK_TEXELS][4];

    for (std::size_t index = first; index < end; ++index)
    {
        const AstcLevel& level = job.levels[job.rows[index].first];
        const U32 blockY = job.rows[index].second;

        for (U32 blockX = 0; blockX < level.blocksX; ++blockX)
        {
            Astc::DecodeBlock(level.blocks.data() + (static_cast<std::size_t>(blockY) * level.blocksX + blockX) * Astc::BLOCK_BYTES, job.blockWidth,
                              job.blockHeight, job.srgb, texels);

            const U32 left = blockX * job.blockWidth;
            const U32 columns = left < level.width ? std::min(job.blockWidth, level.width - left) : 0u;

            for (U32 row = 0; row < job.blockHeight && blockY * job.blockHeight + row < level.height; ++row)
            {
                U8* out = level.destination + static_cast<U64>(blockY * job.blockHeight + row) * level.pitch + static_cast<U64>(left) * texelBytes;
                const U16* in = texels[static_cast<std::size_t>(row) * job.blockWidth];

                if (!job.narrow)
                {
                    std::memcpy(out, in, static_cast<std::size_t>(columns) * 8u);
                    continue;
                }

                for (U32 value = 0; value < columns * 4u; ++value) out[value] = static_cast<U8>(in[value] >> 8);
            }
        }
    }
}

static void DecodeAstc(AstcJob& job)
{
    static constexpr U32 BANDS = 48u;

    for (U32 level = 0; level < job.levels.size(); ++level)
    {
        for (U32 row = 0; row < job.levels[level].blocksY; ++row) job.rows.emplace_back(level, row);
    }

    if (job.rows.empty()) return;

    job.rowsPerBand = static_cast<U32>((job.rows.size() + BANDS - 1u) / BANDS);
    GpuBands::Run(static_cast<U32>((job.rows.size() + job.rowsPerBand - 1u) / job.rowsPerBand), DecodeBand, &job);
}

// Untiles every level of every layer into plain block rows; level `n` of layer `l` is entry l * levelCount + n.
static bool ReadBlocks(const GpuTexture::Bound& bound, std::vector<AstcLevel>& levels)
{
    const U32 layers = std::max(bound.layers, 1u);

    levels.resize(static_cast<std::size_t>(bound.levelCount) * layers);

    for (U32 layer = 0; layer < layers; ++layer)
    {
        for (U32 index = 0; index < bound.levelCount; ++index)
        {
            Surface::View view = bound.levels[index].view;
            AstcLevel& level = levels[static_cast<std::size_t>(layer) * bound.levelCount + index];

            view.desc.address += static_cast<U64>(layer) * bound.descriptor.arrayPitch;
            level.blocksX = view.desc.width;
            level.blocksY = view.desc.height;
            level.width = bound.levels[index].width;
            level.height = bound.levels[index].height;
            level.blocks.resize(static_cast<std::size_t>(level.blocksX) * level.blocksY * Astc::BLOCK_BYTES);

            if (!Types::IsOk(Surface::ReadPixels(view, 0u, 0u, level.blocksX, level.blocksY, level.blocks.data(),
                                                 static_cast<U64>(level.blocksX) * Astc::BLOCK_BYTES)))
            {
                return false;
            }
        }
    }

    return true;
}

// Sixteen-bit texels in a VRAM buffer, for shaders that fetch single texels of a compressed texture.
static const DecodedTexture* DecodedFor(const GpuMemory::Space& space, const GpuTexture::Bound& bound, U32 submission)
{
    const Surface::Desc& base = bound.descriptor.desc;
    const U64 key = Mix(Mix(Mix(base.address, base.format), static_cast<U64>(base.width) | (static_cast<U64>(base.height) << 32)),
                        bound.levelCount | (bound.descriptor.srgb ? 0x100u : 0u) | (static_cast<U64>(bound.layers) << 16));
    const U32 layers = std::max(bound.layers, 1u);
    const U64 span = BoundSpan(bound);

    if (PendingGpuWrites(base.address, span)) return nullptr;

    const U64 generation = GpuMemory::WriteGeneration() + LastWritten(base.address, span);
    const auto found = decodedTextures.find(key);

    if (found != decodedTextures.end() && found->second.checkedSubmission == submission && found->second.checkedGeneration == generation)
    {
        found->second.usedEpoch = epoch;

        return &found->second;
    }

    const U64 hash = HashGuest(space, base.address, span);

    if (found != decodedTextures.end())
    {
        if (found->second.hash == hash)
        {
            found->second.checkedSubmission = submission;
            found->second.checkedGeneration = generation;
            found->second.usedEpoch = epoch;

            return &found->second;
        }

        decodedBytes -= found->second.bytes;
        RetireBuffer(found->second.buffer);
        decodedTextures.erase(found);
    }

    DecodedTexture entry = {};
    AstcJob job = {};

    if (!ReadBlocks(bound, job.levels)) return nullptr;

    for (U32 level = 0; level < bound.levelCount; ++level)
    {
        entry.levelOffset[level] = entry.layerStride;
        entry.levelPitch[level] = bound.levels[level].width * 8u;
        entry.layerStride += AlignUp(static_cast<U64>(entry.levelPitch[level]) * bound.levels[level].height, PAGE);
    }

    entry.bytes = entry.layerStride * layers;
    EvictDecoded(submission, entry.bytes);

    Slice staging = {};

    if (decodedBytes + entry.bytes > DecodedBudget() || !ArenaAllocate(stagingArena, entry.bytes, PAGE, staging) ||
        !CreateBuffer(entry.bytes, MemoryKind::Buffer, entry.buffer))
    {
        return nullptr;
    }

    for (std::size_t index = 0; index < job.levels.size(); ++index)
    {
        const U32 level = static_cast<U32>(index % bound.levelCount);

        job.levels[index].destination = staging.mapped + (index / bound.levelCount) * entry.layerStride + entry.levelOffset[level];
        job.levels[index].pitch = entry.levelPitch[level];
    }

    job.blockWidth = bound.blockWidth;
    job.blockHeight = bound.blockHeight;
    job.srgb = bound.descriptor.srgb;
    DecodeAstc(job);

    const VkBufferCopy region = { staging.offset, 0u, entry.bytes };

    vkCmdCopyBuffer(BeginOperation(Work::Upload), staging.buffer, entry.buffer.handle, 1u, &region);
    uploadedBytes += entry.bytes;
    decodedBytes += entry.bytes;
    entry.hash = hash;
    entry.checkedSubmission = submission;
    entry.checkedGeneration = generation;
    entry.usedEpoch = epoch;

    return &(decodedTextures[key] = entry);
}

static bool DecodedLayout(const DecodedTexture& decoded, U32 level, GpuMetalMsl::SurfaceLayout& layout)
{
    DecodedTexture& entry = const_cast<DecodedTexture&>(decoded);
    const U64 count = decoded.bytes / PAGE;

    if (entry.tableEpoch != epoch)
    {
        U64 offset = 0u;

        if (!Upload(count * 8ull, 8ull, offset)) return false;

        U64* entries = reinterpret_cast<U64*>(UploadPointer(offset));

        for (U64 page = 0; page < count; ++page) entries[page] = decoded.buffer.address + page * PAGE;

        entry.tableEpoch = epoch;
        entry.tableIndex = static_cast<U32>(offset / 8ull);
    }

    layout = {};
    layout.address = decoded.levelOffset[level];
    layout.pageCount = static_cast<U32>(count);
    layout.pageIndex = entry.tableIndex;
    layout.pitch = decoded.levelPitch[level];
    layout.bytesPerPixel = 8u;
    layout.blockWidth = 1u;
    layout.blockHeight = 1u;

    return true;
}

static bool ExtendLayers(const GpuMemory::Space& space, U32 layers, U64 arrayPitch, bool write, GpuMetalMsl::SurfaceLayout& layout)
{
    if (layers <= 1u) return true;

    const U64 layerEnd = layout.pageBase + static_cast<U64>(layout.pageCount) * PAGE;
    const U64 end = AlignUp(layerEnd + static_cast<U64>(layers - 1u) * arrayPitch, PAGE);
    const U64 count = (end - layout.pageBase) / PAGE;

    if (count > 0x100000ull) return false;
    if (!SettleOverlaps(layout.pageBase, end - layout.pageBase, nullptr)) return false;
    if (!MapPages(space, layout.pageBase, static_cast<U32>(count), write, layout.pageIndex)) return false;

    layout.pageCount = static_cast<U32>(count);

    return true;
}

static bool NativePixelFormat(U32 format, bool srgb, VkFormat& pixelFormat)
{
    struct Mapping
    {
        U32 format;
        VkFormat linear;
        VkFormat srgb;
    };

    static const Mapping MAPPINGS[] = {
        { Surface::FMT6_8_8_8_8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB },
        { Surface::FMT6_8_8_8_X8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB },
        { Surface::FMT6_8_8_8_8_SNORM, VK_FORMAT_R8G8B8A8_SNORM, VK_FORMAT_UNDEFINED },
        { Surface::FMT6_10_10_10_2_UNORM, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_UNDEFINED },
        { Surface::FMT6_10_10_10_2_UNORM_DEST, VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_UNDEFINED },
        { Surface::FMT6_8_UNORM, VK_FORMAT_R8_UNORM, VK_FORMAT_R8_SRGB },
        { Surface::FMT6_8_8_UNORM, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_SRGB },
        { Surface::FMT6_A8_UNORM, VK_FORMAT_R8_UNORM, VK_FORMAT_UNDEFINED },
        { Surface::FMT6_16_UNORM, VK_FORMAT_R16_UNORM, VK_FORMAT_UNDEFINED },
        { Surface::FMT6_16_16_UNORM, VK_FORMAT_R16G16_UNORM, VK_FORMAT_UNDEFINED },
        { Surface::FMT6_16_16_16_16_UNORM, VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_UNDEFINED },
        { Surface::FMT6_16_FLOAT, VK_FORMAT_R16_SFLOAT, VK_FORMAT_UNDEFINED },
        { Surface::FMT6_16_16_FLOAT, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_UNDEFINED },
        { Surface::FMT6_16_16_16_16_FLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_UNDEFINED },
        { Surface::FMT6_11_11_10_FLOAT, VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_FORMAT_UNDEFINED },
        { Surface::FMT6_32_FLOAT, VK_FORMAT_R32_SFLOAT, VK_FORMAT_UNDEFINED },
        { Surface::FMT6_32_32_FLOAT, VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_UNDEFINED },
        { Surface::FMT6_32_32_32_32_FLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_UNDEFINED },
        { Surface::FMT6_Z24_UNORM_S8_UINT, VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED },
    };

    static std::unordered_map<U32, bool> usable;

    for (const Mapping& mapping : MAPPINGS)
    {
        if (mapping.format != format) continue;

        pixelFormat = srgb ? mapping.srgb : mapping.linear;

        if (pixelFormat == VK_FORMAT_UNDEFINED) return false;

        const auto known = usable.find(static_cast<U32>(pixelFormat));

        if (known != usable.end()) return known->second;

        return usable[static_cast<U32>(pixelFormat)] =
                   FormatUsable(pixelFormat, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                                                 VK_FORMAT_FEATURE_TRANSFER_DST_BIT);
    }

    return false;
}

static void EncodeNativeCopies(VkBuffer source, U64 sourceOffset, Image& image, const std::vector<NativeCopy>& copies)
{
    const VkCommandBuffer commands = BeginOperation(Work::Copy);
    std::vector<VkBufferImageCopy> regions;

    TransitionImage(commands, image);

    for (const NativeCopy& copy : copies)
    {
        VkBufferImageCopy region = {};

        region.bufferOffset = sourceOffset + copy.offset;
        region.bufferRowLength = copy.rowTexels;
        region.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, copy.level, image.volume ? 0u : copy.layer, 1u };
        region.imageOffset = { 0, 0, image.volume ? static_cast<I32>(copy.layer) : 0 };
        region.imageExtent = { copy.width, copy.height, 1u };
        regions.push_back(region);
    }

    vkCmdCopyBufferToImage(commands, source, image.handle, VK_IMAGE_LAYOUT_GENERAL, static_cast<U32>(regions.size()), regions.data());
}

static U64 LinearBytes(const GpuTexture::Bound& bound, U32 bytesPerPixel)
{
    U64 bytes = 0u;

    for (U32 level = 0; level < bound.levelCount; ++level)
    {
        bytes += AlignUp(static_cast<U64>(bound.levels[level].width) * bound.levels[level].height * bytesPerPixel, NATIVE_COPY_ALIGNMENT);
    }

    return bytes * std::max(bound.layers, 1u);
}

// Untiles the guest surface with the copy kernel, then fills the image from the linear result.
static bool RefreshFromGuest(const GpuMemory::Space& space, const GpuTexture::Bound& bound, NativeTexture& entry, U32 bytesPerPixel)
{
    const U32 layers = std::max(bound.layers, 1u);
    std::vector<NativeCopy> copies;
    Slice linear = {};
    U64 offset = 0u;

    for (U32 level = 0; level < bound.levelCount; ++level)
    {
        if (!SettleView(bound.levels[level].view)) return false;
    }

    if (!ArenaAllocate(deviceArena, LinearBytes(bound, bytesPerPixel), NATIVE_COPY_ALIGNMENT, linear)) return false;

    for (U32 layer = 0; layer < layers; ++layer)
    {
        for (U32 level = 0; level < bound.levelCount; ++level)
        {
            Surface::View view = bound.levels[level].view;
            const U32 width = bound.levels[level].width;
            const U32 height = bound.levels[level].height;
            const U32 pitch = width * bytesPerPixel;
            GpuMetalMsl::SurfaceLayout guest;
            GpuMetalMsl::SurfaceLayout target;

            view.desc.address += static_cast<U64>(layer) * bound.descriptor.arrayPitch;

            if (view.bytesPerPixel != bytesPerPixel || !Layout(space, view, false, guest) ||
                !LinearLayout(linear.address + offset, pitch, bytesPerPixel, height, target) || !EncodeCopy(guest, target, 0u, 0u, width, height))
            {
                return false;
            }

            copies.push_back(NativeCopy{ offset, width, width, height, level, layer });
            offset += AlignUp(static_cast<U64>(pitch) * height, NATIVE_COPY_ALIGNMENT);
        }
    }

    EncodeNativeCopies(linear.buffer, linear.offset, entry.image, copies);

    return true;
}

// Combines the versions of the mirrors behind a range, which stay the same only while guest RAM does. With `check` the pages are first
// compared with guest RAM, unless this command buffer has done so. False if a page has no mirror or was not compared.
static bool GuestVersion(const GpuMemory::Space& space, U64 address, U64 bytes, bool check, U64& version)
{
    const U64 generation = GpuMemory::WriteGeneration();

    for (U64 page = address & ~GpuMemory::PAGE_OFFSET_MASK; page < address + bytes; page += PAGE)
    {
        U8* const host = space.page(space.opaque, page, false);

        if (host == nullptr)
        {
            version = Mix(version, page);
            continue;
        }

        Mirror* const found = FindMirror(host);

        if (found == nullptr) return false;
        if (check ? !ValidateMirror(*found, generation) : found->checkedEpoch != epoch) return false;

        version = Mix(version, found->version);
    }

    return true;
}

static bool HasDeferredOverlap(U64 iova, U64 bytes)
{
    for (const DeferredWrite& write : deferredWrites)
    {
        if (iova < write.iova + write.bytes && write.iova < iova + bytes) return true;
    }

    return false;
}

static bool SurfaceFlagRange(const Surface::Desc& desc, U32 layers, U64 flagArrayPitch, U64& address, U64& bytes)
{
    address = 0ull;
    bytes = 0ull;

    if (!desc.ubwc || desc.flagAddress == 0ull || desc.flagAddress == desc.address) return false;

    Surface::FlagPlane plane = {};

    if (!Types::IsOk(Surface::ExpectedFlagPlane(desc, plane))) return false;

    address = plane.address;
    bytes = plane.bytes + static_cast<U64>(std::max(layers, 1u) - 1u) * flagArrayPitch;

    return bytes != 0ull;
}

static bool BoundOverlapsDeferred(const GpuTexture::Bound& bound)
{
    if (deferredWrites.empty() || bound.gmem || bound.levelCount == 0u) return false;

    const Surface::Desc& base = bound.descriptor.desc;

    if (HasDeferredOverlap(base.address, BoundSpan(bound))) return true;

    U64 flagAddress = 0ull;
    U64 flagBytes = 0ull;

    return SurfaceFlagRange(base, std::max(bound.layers, 1u), bound.descriptor.flagArrayPitch, flagAddress, flagBytes) &&
           HasDeferredOverlap(flagAddress, flagBytes);
}

static bool SameMapping(const Surface::View& left, const Surface::View& right)
{
    return left.desc.address == right.desc.address && left.desc.flagAddress == right.desc.flagAddress && left.desc.format == right.desc.format &&
           left.desc.swap == right.desc.swap && left.desc.pitch == right.desc.pitch && left.desc.tileMode == right.desc.tileMode &&
           left.desc.ubwc == right.desc.ubwc && left.bytesPerPixel == right.bytesPerPixel && left.blockWidth == right.blockWidth &&
           left.blockHeight == right.blockHeight && left.macrotileStride == right.macrotileStride && left.bankMask == right.bankMask &&
           left.bankShift == right.bankShift && left.desc.bank.macrotile8Channel == right.desc.bank.macrotile8Channel && !left.splitChannels &&
           !right.splitChannels;
}

static StagedTarget* RenderedSource(const GpuTexture::Bound& bound)
{
    if (bound.gmem || bound.buffer || bound.compressed || bound.volume || bound.cube || bound.levelCount != 1u || bound.layers > 1u) return nullptr;

    for (StagedTarget& target : staged)
    {
        if (!target.loaded || !SameMapping(target.view, bound.view)) continue;
        if (bound.view.desc.width > target.width || bound.view.desc.height > target.height) continue;

        return &target;
    }

    return nullptr;
}

// Finds or creates the image; `created` tells that its contents are undefined.
static NativeTexture* NativeEntry(U64 key, const ImageShape& shape, U64 bytes, U32 submission)
{
    NativeTexture& entry = nativeTextures[key];

    entry.lastSubmission = submission;
    entry.usedEpoch = epoch;

    if (entry.image.handle != VK_NULL_HANDLE) return &entry;

    EvictNative(submission, bytes);

    if (nativeBytes + bytes > NativeBudget() || !CreateImage(shape, entry.image))
    {
        nativeTextures.erase(key);

        return nullptr;
    }

    entry.bytes = bytes;
    entry.valid = false;
    nativeBytes += bytes;

    return &entry;
}

// Textures the GPU has written: found unchanged by their pages' versions, and filled again without being hashed.
static U64 versionsKept;
static U64 versionsRefreshed;

// How draws and dispatches got at the staged targets that they sample.
enum class TargetUse : U8
{
    Direct = 0,
    Unchanged, // A copy from before still holds the same contents
    // Copies, by what stood in the way of sampling the target itself
    Off,
    Feedback, // The draw renders to it, too: what it samples has to stay as it was
    Extent,   // Part of a larger target; the coordinates would mean something else
    Buffer,   // The latest contents are in the buffer
    Format,
    Count
};

static std::atomic<U64> targetUses[static_cast<U32>(TargetUse::Count)];
static std::atomic<U64> targetCopyBytes{ 0u };

// The formats of the two sides are the same (SameMapping), so what is left are the two orders of 8-bit channels, which the descriptor's swizzle
// undoes, and sRGB. Vulkan calls a view compatible if its texels have the same size and the format is not compressed.
static VkImageView SampledTargetView(Image& image, VkFormat format)
{
    if (!image.sampled || (format != image.format && !vk.mutableTargets)) return VK_NULL_HANDLE;

    U32 slot = 0u;

    while (slot < SAMPLED_VIEWS && image.sampledViews[slot] != VK_NULL_HANDLE && image.sampledFormats[slot] != format) ++slot;

    if (slot == SAMPLED_VIEWS) return VK_NULL_HANDLE;
    if (image.sampledViews[slot] != VK_NULL_HANDLE) return image.sampledViews[slot];

    VkImageViewCreateInfo info = {};
    VkImageViewUsageCreateInfo usage = {};

    // Without this the view would need a format that can be rendered to as well.
    usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
    usage.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    info.pNext = &usage;
    info.image = image.handle;
    info.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    info.format = format;
    info.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u };

    if (!Check(vkCreateImageView(vk.device, &info, nullptr, &image.sampledViews[slot]), "vkCreateImageView"))
    {
        image.sampledViews[slot] = VK_NULL_HANDLE;

        return VK_NULL_HANDLE;
    }

    image.sampledFormats[slot] = format;

    return image.sampledViews[slot];
}

// Whether a shader can sample the target's own image, and otherwise why not. No layout changes and no barrier of its own: images stay in GENERAL,
// and rendering to another image, a copy or a dispatch starts with a full barrier (BeginOperation). It makes finished rendering visible, and it
// also holds back whatever writes to the target next until the shaders have read it.
static TargetUse DirectTarget(StagedTarget& rendered, bool feedback, VkFormat format, U32 width, U32 height, BoundTexture& texture)
{
    if (!vk.directTargets) return TargetUse::Off;
    if (feedback) return TargetUse::Feedback;
    if (width != rendered.width || height != rendered.height) return TargetUse::Extent;
    // A GPU loads the image once, for all of the draws that follow. An image that does not exist yet cannot be sampled.
    if (!rendered.raster.current && (vk.software || rendered.raster.image.handle == VK_NULL_HANDLE)) return TargetUse::Buffer;

    const VkImageView view = SampledTargetView(rendered.raster.image, format);

    if (view == VK_NULL_HANDLE) return TargetUse::Format;

    LoadRaster(rendered.raster);

    rendered.usedEpoch = epoch;
    texture = BoundTexture{ view, false };

    return TargetUse::Direct;
}

static bool CopyRendered(StagedTarget& rendered, NativeTexture& entry, U32 width, U32 height, TargetUse why)
{
    if (entry.valid && entry.renderedSerial == rendered.serial)
    {
        ++targetUses[static_cast<U32>(TargetUse::Unchanged)];

        return true;
    }

    ++targetUses[static_cast<U32>(why)];
    targetCopyBytes += static_cast<U64>(width) * height * GpuSurface::BytesPerPixel(rendered.format);

    if (!rendered.raster.current)
    {
        EncodeNativeCopies(rendered.buffer.handle, 0u, entry.image,
                           { NativeCopy{ 0u, rendered.pitch / GpuSurface::BytesPerPixel(rendered.format), width, height, 0u, 0u } });
    }
    else
    {
        const VkCommandBuffer commands = BeginOperation(Work::Copy);
        VkImageCopy region = {};

        TransitionImage(commands, entry.image);
        region.srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u };
        region.dstSubresource = region.srcSubresource;
        region.extent = { width, height, 1u };
        vkCmdCopyImage(commands, rendered.raster.image.handle, VK_IMAGE_LAYOUT_GENERAL, entry.image.handle, VK_IMAGE_LAYOUT_GENERAL, 1u, &region);
    }

    entry.renderedSerial = rendered.serial;

    return true;
}

static bool StagesDepthStencil(const GpuMetal::DrawRequest& request)
{
    return request.depth ? request.depthSysmem : request.stencil && request.stencilSysmem;
}

// Whether the draw renders to that target, or uses it for depth or stencil.
static bool DrawsTo(const GpuMetal::DrawRequest& request, const StagedTarget& target)
{
    const auto same = [&](const GpuState::TargetPlan& plan) { return StageKey(plan.target.desc, plan.swap) == target.key; };

    for (U32 index = 0; index < request.targetCount; ++index)
    {
        if (request.targets[index].enabled && request.targets[index].sysmem && same(request.targets[index])) return true;
    }

    return StagesDepthStencil(request) && same(request.depthStencilPlan);
}

static bool NativeTextureFor(const GpuMemory::Space& space, const GpuTexture::Bound& bound, StagedTarget* rendered, const GpuMetal::DrawRequest& request,
                             BoundTexture& texture)
{
    if (bound.gmem || bound.buffer || bound.compressed || bound.levelCount == 0u) return false;
    if (bound.volume && bound.levelCount != 1u) return false;

    const Surface::Desc& base = bound.descriptor.desc;
    const bool srgb = bound.descriptor.srgb;
    VkFormat pixelFormat = VK_FORMAT_UNDEFINED;

    if (!NativePixelFormat(base.format, srgb, pixelFormat)) return false;

    TargetUse use = TargetUse::Off;

    if (rendered != nullptr)
    {
        use = DirectTarget(*rendered, DrawsTo(request, *rendered), pixelFormat, base.width, base.height, texture);

        if (use == TargetUse::Direct)
        {
            ++targetUses[static_cast<U32>(use)];

            return true;
        }
    }

    const U32 submission = request.submission;
    const U32 bytesPerPixel = Surface::BytesPerPixel(base.format);
    const U32 layers = std::max(bound.layers, 1u);
    U64 key = Mix(Mix(base.address, base.format | (srgb ? 0x100u : 0u)), static_cast<U64>(base.width) | (static_cast<U64>(base.height) << 32));

    key = Mix(Mix(key, bound.levelCount | (static_cast<U64>(layers) << 16) | (bound.volume ? NATIVE_VOLUME_KEY : 0u)), bound.descriptor.arrayPitch);
    key = Mix(key, base.flagAddress);
    key = Mix(key, (static_cast<U64>(base.pitch) << 8) | (base.swap << 6) | (base.tileMode << 4) | (base.ubwc ? 1u : 0u));

    NativeTexture* const entry = NativeEntry(key, ImageShape{ pixelFormat, base.width, base.height, layers, bound.levelCount, bound.volume, false,
                                                              base.format == Surface::FMT6_A8_UNORM, false },
                                             LinearBytes(bound, bytesPerPixel), submission);

    if (entry == nullptr) return false;

    texture = BoundTexture{ entry->image.view, entry->image.volume };

    if (rendered != nullptr)
    {
        if (!CopyRendered(*rendered, *entry, base.width, base.height, use)) return false;

        entry->valid = true;
        entry->hash = 0u;
        entry->guestVersion = 0u;
        entry->checkedSubmission = NATIVE_UNCHECKED;
        entry->refreshedWrites = gpuWriteGeneration;

        return true;
    }

    const U64 span = BoundSpan(bound);
    U64 flagAddress = 0ull;
    U64 flagBytes = 0ull;
    const bool hasFlags = SurfaceFlagRange(base, layers, bound.descriptor.flagArrayPitch, flagAddress, flagBytes);

    if (HasDeferredOverlap(base.address, span) || (hasFlags && HasDeferredOverlap(flagAddress, flagBytes))) return false;

    const U64 lastWritten = std::max<U64>(LastWritten(base.address, span), hasFlags ? LastWritten(flagAddress, flagBytes) : 0ull);
    static const bool useVersions = EnvironmentNumber("DM2Q_GPU_TEXTURE_VERSIONS", 1u) != 0u;
    const auto guestVersion = [&](bool check) {
        U64 version = HASH_SEED;
        const bool known = useVersions && GuestVersion(space, base.address, span, check, version) &&
                           (!hasFlags || GuestVersion(space, flagAddress, flagBytes, check, version));

        return known ? version : 0ull;
    };

    if (PendingGpuWrites(base.address, span) || (hasFlags && PendingGpuWrites(flagAddress, flagBytes)))
    {
        if (entry->valid && entry->refreshedWrites >= lastWritten) return true;
        if (!RefreshFromGuest(space, bound, *entry, bytesPerPixel)) return false;

        entry->valid = true;
        entry->hash = 0u;
        entry->guestVersion = guestVersion(false);
        entry->renderedSerial = 0u;
        entry->checkedSubmission = NATIVE_UNCHECKED;
        entry->refreshedWrites = gpuWriteGeneration;

        return true;
    }

    if (entry->valid && entry->checkedSubmission == request.submission && entry->checkedWrites >= lastWritten) return true;

    // What the GPU has written has changed for certain, and filling the texture compares the same pages with guest RAM anyway. From then on
    // their versions tell whether anything else has written to them, guest CPUs included.
    if (useVersions)
    {
        // The pages are compared once for each command buffer, so this submission must not end without one.
        if (entry->valid && entry->guestVersion != 0u) EnsureCommandBuffer();

        const U64 version = entry->valid && entry->guestVersion != 0u ? guestVersion(true) : 0ull;
        const U64 checked = entry->valid ? entry->checkedWrites : 0ull;
        const bool kept = version != 0u && version == entry->guestVersion;

        if (kept || version != 0u || WrittenSince(base.address, span, checked) || (hasFlags && WrittenSince(flagAddress, flagBytes, checked)))
        {
            if (!kept)
            {
                if (!RefreshFromGuest(space, bound, *entry, bytesPerPixel)) return false;

                entry->guestVersion = guestVersion(false);
                entry->renderedSerial = 0u;
            }

            ++(kept ? versionsKept : versionsRefreshed);
            entry->valid = true;
            entry->hash = 0u;
            entry->checkedSubmission = submission;
            entry->checkedWrites = gpuWriteGeneration;
            entry->refreshedWrites = gpuWriteGeneration;

            return true;
        }
    }

    U64 hash = HashGuest(space, base.address, span);

    if (hasFlags) hash = Mix(hash, HashGuest(space, flagAddress, flagBytes));

    if (!entry->valid || hash != entry->hash)
    {
        if (!RefreshFromGuest(space, bound, *entry, bytesPerPixel)) return false;

        entry->renderedSerial = 0u;
    }

    entry->valid = true;
    entry->hash = hash;
    entry->guestVersion = 0u;
    entry->checkedSubmission = submission;
    entry->checkedWrites = gpuWriteGeneration;
    entry->refreshedWrites = gpuWriteGeneration;

    return true;
}

static bool AstcPixelFormat(U32 blockWidth, U32 blockHeight, bool srgb, VkFormat& pixelFormat)
{
    struct Mapping
    {
        U32 width;
        U32 height;
        VkFormat linear;
    };

    static const Mapping MAPPINGS[] = {
        { 4u, 4u, VK_FORMAT_ASTC_4x4_UNORM_BLOCK },     { 5u, 4u, VK_FORMAT_ASTC_5x4_UNORM_BLOCK },     { 5u, 5u, VK_FORMAT_ASTC_5x5_UNORM_BLOCK },
        { 6u, 5u, VK_FORMAT_ASTC_6x5_UNORM_BLOCK },     { 6u, 6u, VK_FORMAT_ASTC_6x6_UNORM_BLOCK },     { 8u, 5u, VK_FORMAT_ASTC_8x5_UNORM_BLOCK },
        { 8u, 6u, VK_FORMAT_ASTC_8x6_UNORM_BLOCK },     { 8u, 8u, VK_FORMAT_ASTC_8x8_UNORM_BLOCK },     { 10u, 5u, VK_FORMAT_ASTC_10x5_UNORM_BLOCK },
        { 10u, 6u, VK_FORMAT_ASTC_10x6_UNORM_BLOCK },   { 10u, 8u, VK_FORMAT_ASTC_10x8_UNORM_BLOCK },   { 10u, 10u, VK_FORMAT_ASTC_10x10_UNORM_BLOCK },
        { 12u, 10u, VK_FORMAT_ASTC_12x10_UNORM_BLOCK }, { 12u, 12u, VK_FORMAT_ASTC_12x12_UNORM_BLOCK },
    };

    static_assert(VK_FORMAT_ASTC_4x4_SRGB_BLOCK == VK_FORMAT_ASTC_4x4_UNORM_BLOCK + 1 && VK_FORMAT_ASTC_12x12_SRGB_BLOCK == VK_FORMAT_ASTC_12x12_UNORM_BLOCK + 1);

    for (const Mapping& mapping : MAPPINGS)
    {
        if (mapping.width != blockWidth || mapping.height != blockHeight) continue;

        pixelFormat = static_cast<VkFormat>(static_cast<U32>(mapping.linear) + (srgb ? 1u : 0u));

        return true;
    }

    return false;
}

// Compressed textures the hardware can filter: as ASTC where the device has it, decoded to RGBA8 on the CPU elsewhere (NVIDIA).
static bool NativeAstcFor(const GpuMemory::Space& space, const GpuTexture::Bound& bound, U32 submission, BoundTexture& texture)
{
    const Surface::Desc& base = bound.descriptor.desc;
    const bool srgb = bound.descriptor.srgb;
    VkFormat pixelFormat = VK_FORMAT_UNDEFINED;

    if (bound.gmem || bound.volume || bound.levelCount == 0u) return false;
    if (!AstcPixelFormat(bound.blockWidth, bound.blockHeight, srgb, pixelFormat)) return false;

    static const bool forced = std::getenv("DM2Q_GPU_ASTC_DECODE") != nullptr;
    static const bool hardware = !forced && FormatUsable(VK_FORMAT_ASTC_4x4_SRGB_BLOCK, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                                                                            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) &&
                                 FormatUsable(VK_FORMAT_ASTC_12x12_UNORM_BLOCK, VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                                                                    VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT);

    if (!hardware) pixelFormat = srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM;

    const U32 layers = std::max(bound.layers, 1u);
    const U64 span = BoundSpan(bound);

    if (PendingGpuWrites(base.address, span)) return false;

    U64 key = Mix(Mix(base.address, base.format | NATIVE_ASTC_KEY | (srgb ? 0x100u : 0u)), static_cast<U64>(base.width) | (static_cast<U64>(base.height) << 32));

    key = Mix(Mix(key, bound.levelCount | (static_cast<U64>(layers) << 16)), bound.descriptor.arrayPitch);

    U64 total = 0u;

    for (U32 level = 0; level < bound.levelCount; ++level)
    {
        const Surface::View& view = bound.levels[level].view;

        total += hardware ? AlignUp(static_cast<U64>(view.desc.width) * view.desc.height * Astc::BLOCK_BYTES, NATIVE_COPY_ALIGNMENT)
                          : AlignUp(static_cast<U64>(bound.levels[level].width) * bound.levels[level].height * 4u, NATIVE_COPY_ALIGNMENT);
    }

    total *= layers;

    NativeTexture* const entry = NativeEntry(key, ImageShape{ pixelFormat, base.width, base.height, layers, bound.levelCount, false, false, false, false }, total,
                                             submission);

    if (entry == nullptr) return false;

    texture = BoundTexture{ entry->image.view, false };

    if (entry->valid && entry->checkedSubmission == submission && entry->checkedWrites >= LastWritten(base.address, span)) return true;

    const U64 hash = HashGuest(space, base.address, span);

    if (!entry->valid || hash != entry->hash)
    {
        std::vector<NativeCopy> copies;
        AstcJob job = {};
        Slice staging = {};
        U64 offset = 0u;

        if (!ReadBlocks(bound, job.levels) || !ArenaAllocate(stagingArena, total, NATIVE_COPY_ALIGNMENT, staging)) return false;

        for (std::size_t index = 0; index < job.levels.size(); ++index)
        {
            AstcLevel& level = job.levels[index];
            const U32 rowTexels = hardware ? level.blocksX * bound.blockWidth : level.width;

            copies.push_back(NativeCopy{ offset, rowTexels, level.width, level.height, static_cast<U32>(index % bound.levelCount),
                                         static_cast<U32>(index / bound.levelCount) });
            level.destination = staging.mapped + offset;
            level.pitch = level.width * 4u;

            if (hardware) std::memcpy(level.destination, level.blocks.data(), level.blocks.size());

            offset += AlignUp(hardware ? level.blocks.size() : static_cast<U64>(level.pitch) * level.height, NATIVE_COPY_ALIGNMENT);
        }

        if (!hardware)
        {
            job.blockWidth = bound.blockWidth;
            job.blockHeight = bound.blockHeight;
            job.srgb = srgb;
            job.narrow = true;
            DecodeAstc(job);
        }

        EncodeNativeCopies(staging.buffer, staging.offset, entry->image, copies);
        uploadedBytes += total;
    }

    entry->valid = true;
    entry->hash = hash;
    entry->checkedSubmission = submission;
    entry->checkedWrites = gpuWriteGeneration;

    return true;
}

static bool NativePlanarFor(const GpuMemory::Space& space, const GpuTexture::Bound& bound, U32 submission, BoundTexture& texture)
{
    const Surface::Desc& base = bound.descriptor.desc;
    const Surface::View& chromaView = bound.chroma;
    const U64 flags = bound.levels[0].view.desc.flagAddress;
    const U64 first = std::min(flags != 0u ? flags : base.address, base.address);
    const U64 span = chromaView.desc.address + SurfaceBytes(chromaView) - first;

    if (!bound.planar || PendingGpuWrites(first, span)) return false;

    const U64 key = Mix(Mix(base.address, base.format | NATIVE_PLANAR_KEY), static_cast<U64>(base.width) | (static_cast<U64>(base.height) << 32));
    const U32 width = base.width;
    const U32 height = base.height;
    const U32 chromaWidth = chromaView.desc.width;
    const U32 chromaHeight = chromaView.desc.height;
    const U64 total = static_cast<U64>(width) * height * PLANAR_TEXEL_BYTES;

    if (chromaWidth == 0u || chromaHeight == 0u) return false;

    NativeTexture* const entry = NativeEntry(key, ImageShape{ VK_FORMAT_R8G8B8A8_UNORM, width, height, 1u, 1u, false, false, false, false }, total, submission);

    if (entry == nullptr) return false;

    texture = BoundTexture{ entry->image.view, false };

    if (entry->valid && entry->checkedSubmission == submission && entry->checkedWrites >= LastWritten(first, span)) return true;

    const U64 hash = HashGuest(space, first, span);

    if (!entry->valid || hash != entry->hash)
    {
        Surface::View luma = bound.levels[0].view;
        Surface::View chroma = bound.chroma;
        std::vector<U8> lumaBytes(static_cast<std::size_t>(width) * height);
        std::vector<U8> chromaBytes(static_cast<std::size_t>(chromaWidth) * chromaHeight * 2u);
        Slice staging = {};

        if (!Types::IsOk(Surface::ReadPixels(luma, 0u, 0u, width, height, lumaBytes.data(), width))) return false;
        if (!Types::IsOk(Surface::ReadPixels(chroma, 0u, 0u, chromaWidth, chromaHeight, chromaBytes.data(), chromaWidth * 2ull))) return false;
        if (!ArenaAllocate(stagingArena, total, NATIVE_COPY_ALIGNMENT, staging)) return false;

        for (U32 y = 0; y < height; ++y)
        {
            const U8* lumaRow = lumaBytes.data() + static_cast<std::size_t>(y) * width;
            const U8* chromaRow = chromaBytes.data() + static_cast<std::size_t>(std::min(y / 2u, chromaHeight - 1u)) * chromaWidth * 2u;
            U32* out = reinterpret_cast<U32*>(staging.mapped + static_cast<std::size_t>(y) * width * PLANAR_TEXEL_BYTES);

            for (U32 x = 0; x < width; ++x)
            {
                const U32 cx = std::min(x / 2u, chromaWidth - 1u) * 2u;

                out[x] = static_cast<U32>(lumaRow[x]) | (static_cast<U32>(chromaRow[cx]) << 8) | (static_cast<U32>(chromaRow[cx + 1u]) << 16) | 0xFF000000u;
            }
        }

        EncodeNativeCopies(staging.buffer, staging.offset, entry->image, { NativeCopy{ 0u, width, width, height, 0u, 0u } });
        uploadedBytes += total;
    }

    entry->valid = true;
    entry->hash = hash;
    entry->checkedSubmission = submission;
    entry->checkedWrites = gpuWriteGeneration;

    return true;
}

static VkSamplerAddressMode AddressMode(U32 wrap)
{
    if (wrap == GpuTexture::WRAP_REPEAT) return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    if (wrap == GpuTexture::WRAP_MIRROR_REPEAT) return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    if (wrap == GpuTexture::WRAP_CLAMP_TO_BORDER) return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    if (wrap == GpuTexture::WRAP_MIRROR_CLAMP) return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;

    return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
}

static VkSampler NativeSampler(const GpuTexture::Sampler& sampler)
{
    if (sampler.unnormalized) return VK_NULL_HANDLE;

    const U64 key = Mix(Mix(sampler.wrapS | (sampler.wrapT << 8) | (sampler.wrapR << 16),
                            (sampler.magLinear ? 1u : 0u) | (sampler.minLinear ? 2u : 0u) | (sampler.mipLinear ? 4u : 0u)),
                        (static_cast<U64>(AsBits32(sampler.minLod)) << 32) | AsBits32(sampler.maxLod));
    const auto found = samplerStates.find(key);

    if (found != samplerStates.end()) return found->second;

    VkSamplerCreateInfo info = {};
    VkSampler state = VK_NULL_HANDLE;

    info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    info.magFilter = sampler.magLinear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    info.minFilter = sampler.minLinear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    info.mipmapMode = sampler.mipLinear ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    info.addressModeU = AddressMode(sampler.wrapS);
    info.addressModeV = AddressMode(sampler.wrapT);
    info.addressModeW = AddressMode(sampler.wrapR);
    info.minLod = std::max(sampler.minLod, 0.0f);
    info.maxLod = std::max(sampler.maxLod, info.minLod);
    info.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    Check(vkCreateSampler(vk.device, &info, nullptr, &state), "vkCreateSampler");
    samplerStates.emplace(key, state);

    return state;
}

// ---------------------------------------------------------------------------------------------------------------------------
// Programs
// ---------------------------------------------------------------------------------------------------------------------------

struct ProgramEntry
{
    U64 key;
    bool translated;
    bool hasPreamble;
    // The preamble samples textures, which the prepass can only do through guest pages.
    bool preambleSamples;
    std::shared_ptr<Module> module;
    Pipeline pipeline;
    Pipeline prepass;
};

static constexpr U32 DUAL_SOURCE_FLAG = 1u << 8;
static constexpr U32 GMEM_TESTS_FLAG = 1u << 9;

static std::unordered_map<U64, ProgramEntry> programs;
static std::unordered_map<U64, ProgramEntry> computePrograms;
static std::unordered_map<U64, Pipeline> renderPipelines;
static std::unordered_map<std::string, U64> refusalReasons;
static U32 drawRefusalLog;

static bool RefuseDraw(const char* why, U64 detail)
{
    // The caller submits and tries once more.
    if (exhausted) return false;

    GpuMetal::lastRefusal = why;
    ++counters.drawRefusals;

    const bool first = ++refusalReasons[why] == 1u;

    if (first || (drawRefusalLog < 32u && std::strcmp(why, "fragment program still compiling") != 0))
    {
        ++drawRefusalLog;
        LOG_WARN(Log::Category::Device, "gpu vulkan: draw left to software: %s (0x%llx)", why, static_cast<unsigned long long>(detail));
    }

    return false;
}

static void InspectPreamble(const Ir3::Program& program, ProgramEntry& entry)
{
    bool inside = false;

    for (const Ir3Isa::Instr& instr : program.decoded)
    {
        if (instr.op == Ir3Isa::Op::Shps) entry.hasPreamble = inside = true;
        if (inside && instr.cat == 5) entry.preambleSamples = true;
        if (instr.op == Ir3Isa::Op::Shpe) inside = false;
    }
}

static void DumpProgram(const Ir3::Program& program, U64 key, const std::string& source)
{
    static const char* directory = std::getenv(GpuMetal::DUMP_ENV);

    if (directory == nullptr) return;

    char path[1024];

    std::snprintf(path, sizeof(path), "%s/%016llx.glsl", directory, static_cast<unsigned long long>(key));

    std::FILE* file = std::fopen(path, "w");

    if (file == nullptr) return;

    std::fputs(source.c_str(), file);
    std::fputs("\n/*\n", file);

    for (std::size_t pc = 0; pc < program.decoded.size(); ++pc)
    {
        char text[256];

        Ir3Isa::Disassemble(program.decoded[pc], text, sizeof(text));
        std::fprintf(file, "%4zu: %s\n", pc, text);
    }

    std::fputs("*/\n", file);
    std::fclose(file);
}

static std::string ProgramName(const char* kind, U64 key)
{
    char name[48];

    std::snprintf(name, sizeof(name), "%s-%016llx", kind, static_cast<unsigned long long>(key));

    return name;
}

static bool ConstsReadOnly(const Ir3::Program* program)
{
    if (program == nullptr) return true;

    bool preamble = false;

    for (const Ir3Isa::Instr& instr : program->decoded) preamble = preamble || instr.op == Ir3Isa::Op::Shps;

    for (const Ir3Isa::Instr& instr : program->decoded)
    {
        if (instr.op == Ir3Isa::Op::Shpe) preamble = false;
        if (!preamble && (instr.op == Ir3Isa::Op::Stc || instr.op == Ir3Isa::Op::Stsc || instr.op == Ir3Isa::Op::LdcK)) return false;
    }

    return true;
}

static GpuMetalMsl::FragmentLayout LayoutFor(const GpuMetal::DrawRequest& request)
{
    const GpuState::Setup& setup = *request.setup;
    GpuMetalMsl::FragmentLayout layout = {};

    layout.regidNone = GpuRegs::REGID_NONE;

    for (U32 kind = 0; kind < 6u; ++kind) layout.ij[kind] = setup.ij[kind];

    layout.fragCoordRegid = setup.fragCoordRegid;
    layout.fragDepthRegid = setup.fragDepthRegid;
    layout.faceRegid = setup.faceRegid;
    layout.depthOutputRegid = setup.depthOutputRegid;
    layout.prefetchCount = std::min(setup.prefetchCount, GpuMetalMsl::PREFETCH_SLOTS);

    for (U32 index = 0; index < layout.prefetchCount; ++index)
    {
        const GpuState::Prefetch& prefetch = setup.prefetches[index];

        layout.prefetchSource[index] = prefetch.source;
        layout.prefetchDestination[index] = prefetch.destination;
        layout.prefetchMask[index] = prefetch.mask;
        layout.prefetchHalf[index] = prefetch.half ? 1u : 0u;
    }

    for (U32 index = 0; index < request.targetCount && index < GpuMetalMsl::OUTPUT_SLOTS; ++index)
    {
        U32 bits[4] = {};
        U32 numeric = Surface::NUMERIC_FLOAT;

        layout.outputRegid[index] = request.targets[index].outputRegid;
        layout.outputHalf[index] = request.targets[index].outputHalf ? 1u : 0u;
        layout.outputUnorm[index] =
            Surface::ComponentLayout(request.targets[index].format, bits, numeric) && numeric == Surface::NUMERIC_UNORM ? 1u : 0u;
    }

    layout.constsReadOnly = ConstsReadOnly(request.program) ? 1u : 0u;

    return layout;
}

// Translation runs on the encoding thread, outside any build.
struct Ir3Timer
{
    U64 began = HostNanos();

    ~Ir3Timer() { AddStage(Stage::Ir3, HostNanos() - began); }
};

static bool TranslatePrepass(const Ir3::Program& program, U64 key, ProgramEntry& entry)
{
    if (!entry.hasPreamble) return true;

    Ir3Msl::Options options = {};
    Ir3Msl::Output output = {};

    options.name = "prepass";
    options.preambleOnly = true;
    options.sampling = true;

    if (!Ir3Glsl::Translate(program, options, output))
    {
        return RefuseDraw(output.unsupportedReason != nullptr ? output.unsupportedReason : "preamble translation failed", output.firstUnsupported);
    }

    EnqueueCompute(NewModule(GpuVulkanGlsl::Stage::Compute, GpuVulkanGlsl::PrepassKernelSource(output, Ir3Glsl::Runtime(), vk.target), ProgramName("prepass", key)),
                   entry.prepass);

    return true;
}

static ProgramEntry* ProgramFor(const Ir3::Program& program, U64 key, bool merged, U32 outputMask, const GpuMetalMsl::FragmentLayout& layout)
{
    const U64 cacheKey = Mix(Mix(Mix(key, outputMask), merged ? 1u : 0u), GpuMetalMsl::LayoutKey(layout));
    const auto inserted = programs.try_emplace(cacheKey);
    ProgramEntry& entry = inserted.first->second;

    if (!inserted.second)
    {
        if (!entry.translated) RefuseDraw("fragment program not translatable or compilable", key);

        return entry.translated ? &entry : nullptr;
    }

    const bool empty = program.code.empty();
    Ir3Msl::Options options = {};
    Ir3Msl::Output output = {};

    const Ir3Timer timer;

    entry.key = cacheKey;
    entry.translated = false;
    entry.hasPreamble = false;
    entry.preambleSamples = false;
    options.name = "fragment";
    options.fragment = true;
    options.sampling = true;
    output.fullComponents = 1u;
    output.privateComponents = 1u;
    output.mergedRegs = merged;

    if (!empty) InspectPreamble(program, entry);

    if (!empty && !Ir3Glsl::Translate(program, options, output))
    {
        RefuseDraw(output.unsupportedReason != nullptr ? output.unsupportedReason : "translation failed", output.firstUnsupported);
        DumpProgram(program, key, std::string());

        return nullptr;
    }

    if (!TranslatePrepass(program, key, entry)) return nullptr;

    std::string source = GpuVulkanGlsl::FragmentShaderSource(output, outputMask & 0xFFu, (outputMask & DUAL_SOURCE_FLAG) != 0u, layout,
                                                             Ir3Glsl::Runtime(), (outputMask & GMEM_TESTS_FLAG) != 0u, vk.target);

    DumpProgram(program, key, source);
    entry.module = NewModule(GpuVulkanGlsl::Stage::Fragment, std::move(source), ProgramName("fragment", key));
    entry.translated = true;

    return &entry;
}

static bool BlendFactor(U32 factor, VkBlendFactor& out)
{
    static const VkBlendFactor FACTORS[17] = {
        VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_SRC_COLOR,
        VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_FACTOR_DST_COLOR,
        VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR, VK_BLEND_FACTOR_DST_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA, VK_BLEND_FACTOR_CONSTANT_COLOR,
        VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR, VK_BLEND_FACTOR_CONSTANT_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
        VK_BLEND_FACTOR_SRC_ALPHA_SATURATE
    };
    static const VkBlendFactor DUAL_FACTORS[4] = { VK_BLEND_FACTOR_SRC1_COLOR, VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR, VK_BLEND_FACTOR_SRC1_ALPHA,
                                                   VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA };

    if (factor >= 20u && factor <= 23u)
    {
        out = DUAL_FACTORS[factor - 20u];

        return true;
    }

    if (factor > 16u || factor == 2u || factor == 3u) return false;

    out = FACTORS[factor];

    return true;
}

static bool UsesDualSource(const GpuState::TargetPlan& plan)
{
    if ((plan.control & 3u) == 0u) return false;

    for (U32 shift = 0; shift < 32u; shift += 8u)
    {
        const U32 factor = (plan.blend >> shift) & 0x1Fu;

        if (factor >= 20u && factor <= 23u) return true;
    }

    return false;
}

static bool BlendOperation(U32 operation, VkBlendOp& out)
{
    static const VkBlendOp OPERATIONS[5] = { VK_BLEND_OP_ADD, VK_BLEND_OP_SUBTRACT, VK_BLEND_OP_REVERSE_SUBTRACT, VK_BLEND_OP_MIN, VK_BLEND_OP_MAX };

    if (operation > 4u) return false;

    out = OPERATIONS[operation];

    return true;
}

static bool ConfigureBlend(const GpuState::TargetPlan& plan, VkPipelineColorBlendAttachmentState& state)
{
    const U32 enable = (plan.control >> 7) & 0xFu;

    state = {};
    state.srcColorBlendFactor = state.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    state.dstColorBlendFactor = state.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
    state.colorBlendOp = state.alphaBlendOp = VK_BLEND_OP_ADD;

    if ((enable & 1u) != 0u) state.colorWriteMask |= VK_COLOR_COMPONENT_R_BIT;
    if ((enable & 2u) != 0u) state.colorWriteMask |= VK_COLOR_COMPONENT_G_BIT;
    if ((enable & 4u) != 0u) state.colorWriteMask |= VK_COLOR_COMPONENT_B_BIT;
    if ((enable & 8u) != 0u) state.colorWriteMask |= VK_COLOR_COMPONENT_A_BIT;
    if ((plan.control & 3u) == 0u) return true;

    state.blendEnable = VK_TRUE;

    if ((plan.control & 1u) != 0u && (!BlendFactor(plan.blend & 0x1Fu, state.srcColorBlendFactor) ||
                                      !BlendFactor((plan.blend >> 8) & 0x1Fu, state.dstColorBlendFactor) ||
                                      !BlendOperation((plan.blend >> 5) & 7u, state.colorBlendOp)))
    {
        return false;
    }

    return (plan.control & 2u) == 0u || (BlendFactor((plan.blend >> 16) & 0x1Fu, state.srcAlphaBlendFactor) &&
                                         BlendFactor((plan.blend >> 24) & 0x1Fu, state.dstAlphaBlendFactor) &&
                                         BlendOperation((plan.blend >> 21) & 7u, state.alphaBlendOp));
}

static Pipeline& RenderPipeline(const GpuMetal::DrawRequest& request, const ProgramEntry& program, U32 outputMask, bool nativeOnly)
{
    U64 key = Mix(program.key, nativeOnly ? 1u : 0u);

    for (U32 index = 0; index < request.targetCount; ++index)
    {
        const GpuState::TargetPlan& plan = request.targets[index];

        if (((outputMask >> index) & 1u) == 0u) continue;

        key = Mix(key, (static_cast<U64>(plan.format | (plan.swap << 8)) << 32) | plan.control);
        key = Mix(key, plan.blend + (static_cast<U64>(index) << 40));
    }

    const auto inserted = renderPipelines.try_emplace(key);
    Pipeline& pipeline = inserted.first->second;

    if (!inserted.second) return pipeline;

    BuildJob job = {};

    job.module = program.module;
    job.pipeline = &pipeline;
    job.nativeOnly = nativeOnly;

    for (U32 index = 0; index < request.targetCount && index < GpuDraw::MAX_TARGETS; ++index)
    {
        if (((outputMask >> index) & 1u) == 0u) continue;

        job.attachmentCount = index + 1u;

        if (!PixelFormat(request.targets[index].format, request.targets[index].swap, job.formats[index]) ||
            !ConfigureBlend(request.targets[index], job.blend[index]))
        {
            pipeline.state.store(BuildState::Failed);

            return pipeline;
        }
    }

    Enqueue(std::move(job));

    return pipeline;
}

static VkPipeline SelectPipeline(const GpuMetal::DrawRequest& request, const ProgramEntry& program, U32 outputMask, bool nativeOnly)
{
    if (nativeOnly)
    {
        Pipeline& native = RenderPipeline(request, program, outputMask, true);
        const BuildState state = AwaitForDraw(native, request.area, request.submission);

        if (state == BuildState::Ready) return native.handle;
        if (state == BuildState::Pending)
        {
            RefuseDraw("fragment program still compiling", request.programKey);

            return VK_NULL_HANDLE;
        }
    }

    Pipeline& generic = RenderPipeline(request, program, outputMask, false);
    const BuildState state = AwaitForDraw(generic, request.area, request.submission);

    if (state != BuildState::Ready)
    {
        RefuseDraw(state == BuildState::Pending ? "fragment program still compiling" : "render pipeline", request.programKey);
    }

    return state == BuildState::Ready ? generic.handle : VK_NULL_HANDLE;
}

// ---------------------------------------------------------------------------------------------------------------------------
// Shader resources
// ---------------------------------------------------------------------------------------------------------------------------

static bool TexelFormat(U32 format, U32& texel)
{
    if (format == Surface::FMT6_8_8_8_8_UNORM || format == Surface::FMT6_8_8_8_X8_UNORM) texel = GpuMetalMsl::TEXEL_RGBA8;
    else if (format == Surface::FMT6_10_10_10_2_UNORM || format == Surface::FMT6_10_10_10_2_UNORM_DEST) texel = GpuMetalMsl::TEXEL_RGB10_A2;
    else if (format == Surface::FMT6_8_UNORM) texel = GpuMetalMsl::TEXEL_R8;
    else return false;

    return true;
}

static bool PackedFormat(U32 format, GpuMetalMsl::TextureEntry& entry)
{
    U32 bits[4] = {};
    U32 numeric = 0u;
    const U32 components = Surface::ComponentCount(format);
    const U32 bytes = Surface::BytesPerPixel(format);

    if (!Surface::ComponentLayout(format, bits, numeric) || components == 0u || bytes == 0u || bytes > 16u) return false;
    if (numeric == Surface::NUMERIC_UINT || numeric == Surface::NUMERIC_SINT) return false;

    entry.format = GpuMetalMsl::TEXEL_PACKED;
    entry.rawComponents = components;
    entry.packedBits = 0u;
    entry.packedBytes = bytes;

    for (U32 component = 0; component < components; ++component)
    {
        if (bits[component] == 0u || bits[component] > 32u) return false;
        if (numeric == Surface::NUMERIC_FLOAT && bits[component] != 16u && bits[component] != 32u) return false;

        entry.packedBits |= bits[component] << (component * 8u);
    }

    if (format == Surface::FMT6_A8_UNORM) entry.packedNumeric = GpuMetalMsl::PACKED_ALPHA;
    else if (numeric == Surface::NUMERIC_SNORM) entry.packedNumeric = GpuMetalMsl::PACKED_SNORM;
    else if (numeric == Surface::NUMERIC_FLOAT) entry.packedNumeric = GpuMetalMsl::PACKED_FLOAT;
    else if (numeric == Surface::NUMERIC_SMALL_FLOAT) entry.packedNumeric = GpuMetalMsl::PACKED_SMALL_FLOAT;
    else entry.packedNumeric = GpuMetalMsl::PACKED_UNORM;

    return true;
}

static void BufferLayout(U32 format, GpuMetalMsl::TextureEntry& entry)
{
    U32 bits[4] = {};
    U32 numeric = 0u;

    entry.rawComponents = 0u;
    entry.rawBits = 0u;
    entry.rawSigned = 0u;
    entry.packedBits = 0u;
    entry.packedNumeric = GpuMetalMsl::PACKED_UNORM;

    if (!Surface::ComponentLayout(format, bits, numeric)) return;

    entry.rawComponents = std::min(Surface::ComponentCount(format), 4u);

    for (U32 component = 0; component < entry.rawComponents; ++component) entry.packedBits |= std::min(bits[component], 32u) << (component * 8u);

    if (numeric == Surface::NUMERIC_UINT || numeric == Surface::NUMERIC_SINT)
    {
        entry.rawBits = 1u;
        entry.rawSigned = numeric == Surface::NUMERIC_SINT ? 1u : 0u;
    }
    else if (numeric == Surface::NUMERIC_SNORM) entry.packedNumeric = GpuMetalMsl::PACKED_SNORM;
    else if (numeric == Surface::NUMERIC_FLOAT) entry.packedNumeric = GpuMetalMsl::PACKED_FLOAT;
    else if (numeric == Surface::NUMERIC_SMALL_FLOAT) entry.packedNumeric = GpuMetalMsl::PACKED_SMALL_FLOAT;
}

struct TextureSources
{
    bool usedTexture[GpuMetalMsl::TEXTURE_SLOTS];
    bool usedSampler[GpuMetalMsl::SAMPLER_SLOTS];
    U64 textureIova[GpuMetalMsl::TEXTURE_SLOTS];
    U64 samplerOfTexture[GpuMetalMsl::TEXTURE_SLOTS];
    U64 samplerIova[GpuMetalMsl::SAMPLER_SLOTS];
};

static U64 BindlessIova(const GpuState::Setup& setup, U32 base, U32 index)
{
    const U64 set = setup.bindlessBases[base % GpuExec::BINDLESS_SETS];
    const U64 stride = (2ull << (set & 3ull)) * 4ull;

    return (set & ~3ull) + static_cast<U64>(index) * stride;
}

static void UseSlot(TextureSources& sources, U32 textureSlot, U64 textureIova, U32 samplerSlot, U64 samplerIova)
{
    sources.usedTexture[textureSlot] = true;
    sources.usedSampler[samplerSlot] = true;
    sources.textureIova[textureSlot] = textureIova;
    sources.samplerOfTexture[textureSlot] = samplerIova;
    sources.samplerIova[samplerSlot] = samplerIova;
}

static bool FreeSlot(const bool* used, U32 count, U32& slot)
{
    for (slot = 0; slot < count; ++slot)
    {
        if (!used[slot]) return true;
    }

    return false;
}

static bool UsedTextures(const Ir3::Program& program, const GpuState::Setup& setup, TextureSources& sources, GpuMetalMsl::FragmentInterface& face)
{
    sources = {};

    for (const Ir3Isa::Instr& instr : program.decoded)
    {
        if (instr.cat != 5 || instr.s2enBindless) continue;
        const bool gather = instr.op == Ir3Isa::Op::Gather4r || instr.op == Ir3Isa::Op::Gather4g || instr.op == Ir3Isa::Op::Gather4b ||
                            instr.op == Ir3Isa::Op::Gather4a;

        if (instr.op != Ir3Isa::Op::Sam && instr.op != Ir3Isa::Op::Samb && instr.op != Ir3Isa::Op::Saml && instr.op != Ir3Isa::Op::Isam && !gather) continue;
        if (instr.tex >= GpuMetalMsl::TEXTURE_SLOTS || instr.samp >= GpuMetalMsl::SAMPLER_SLOTS) continue;

        UseSlot(sources, instr.tex, setup.psTextures + static_cast<U64>(instr.tex) * 64ull, instr.samp,
                setup.psSamplers + static_cast<U64>(instr.samp) * 16ull);
    }

    const Ir3Msl::ProgramBindings& assigned = Ir3Msl::BindingsOf(program);
    const Ir3Msl::Bindings& bindings = assigned.bindings;

    if (!assigned.assigned) return RefuseDraw("too many bindless textures", bindings.count);

    for (U32 index = 0; index < bindings.count; ++index)
    {
        const Ir3Msl::Binding& binding = bindings.entries[index];

        UseSlot(sources, binding.textureSlot, BindlessIova(setup, binding.base, binding.texture), binding.samplerSlot,
                BindlessIova(setup, binding.samplerBase, binding.sampler));
    }

    for (U32 index = 0; index < setup.prefetchCount && index < GpuMetalMsl::PREFETCH_SLOTS; ++index)
    {
        const GpuState::Prefetch& prefetch = setup.prefetches[index];
        U32 textureSlot = prefetch.texture;
        U32 samplerSlot = prefetch.sampler;

        if (prefetch.bindless)
        {
            if (!FreeSlot(sources.usedTexture, GpuMetalMsl::TEXTURE_SLOTS, textureSlot) ||
                !FreeSlot(sources.usedSampler, GpuMetalMsl::SAMPLER_SLOTS, samplerSlot))
            {
                return RefuseDraw("no free slot for a bindless prefetch", index);
            }

            UseSlot(sources, textureSlot, BindlessIova(setup, prefetch.texture, prefetch.textureIndex), samplerSlot,
                    BindlessIova(setup, prefetch.sampler, prefetch.samplerIndex));
        }
        else
        {
            if (textureSlot >= GpuMetalMsl::TEXTURE_SLOTS || samplerSlot >= GpuMetalMsl::SAMPLER_SLOTS) return RefuseDraw("prefetch slot", index);

            UseSlot(sources, textureSlot, setup.psTextures + static_cast<U64>(textureSlot) * 64ull, samplerSlot,
                    setup.psSamplers + static_cast<U64>(samplerSlot) * 16ull);
        }

        face.prefetchTexture[index] = textureSlot;
        face.prefetchSampler[index] = samplerSlot;
    }

    return true;
}

static bool BindUbos(const GpuMemory::Space& space, const GpuMetal::DrawRequest& request, GpuMetalMsl::FragmentInterface& face)
{
    for (U32 slot = 0; slot < request.uboCount && slot < GpuMetalMsl::UBO_SLOTS; ++slot)
    {
        GpuMetalMsl::UboEntry& entry = face.ubos[slot];
        const U64 address = request.uboAddress[slot];
        const U64 size = request.uboSize[slot];

        entry = {};

        if (address == 0ull || size == 0ull) continue;

        const U64 first = address & ~GpuMemory::PAGE_OFFSET_MASK;
        const U64 end = AlignUp(address + size, GpuMemory::PAGE_BYTES);
        const U64 count = (end - first) / GpuMemory::PAGE_BYTES;

        if (count > 0x10000ull) return RefuseDraw("uniform buffer too large", size);

        U32 index = 0;

        if (!MapPages(space, first, static_cast<U32>(count), false, index)) return RefuseDraw("uniform buffer pages", address);

        entry.addressLow = static_cast<U32>(address);
        entry.addressHigh = static_cast<U32>(address >> 32);
        entry.pageBaseLow = static_cast<U32>(first);
        entry.pageBaseHigh = static_cast<U32>(first >> 32);
        entry.size = static_cast<U32>(std::min<U64>(size, 0xFFFFFFFFull));
        entry.pageIndex = index;
        entry.pageCount = static_cast<U32>(count);
        entry.valid = 1u;
    }

    return true;
}

static bool LayeredUbwcReady(const GpuMemory::Space& space, const Surface::Desc& desc, U32 layers, U64 arrayPitch,
                             U64 flagArrayPitch, bool write)
{
    if (flagArrayPitch == 0u || arrayPitch == 0u) return false;

    for (U32 layer = 0; layer < layers; ++layer)
    {
        GpuSurface::Target target = {};
        Surface::View view;

        target.desc = desc;
        target.desc.address += static_cast<U64>(layer) * arrayPitch;
        target.desc.flagAddress += static_cast<U64>(layer) * flagArrayPitch;
        target.gmem = false;

        if (!GpuSurface::Open(target, space, view, "layered surface")) return false;
        if (write && !Types::IsOk(Surface::BeginRead(view, 0u, 0u, desc.width, desc.height))) return false;
        if (write && !Types::IsOk(Surface::BeginWrite(view, 0u, 0u, desc.width, desc.height))) return false;
    }

    return true;
}

// Guest pages of natively sampled textures are only mapped when the shader turns out to read them; mapping means hashing and
// possibly uploading the whole surface.
struct PendingLayout
{
    GpuMetalMsl::SurfaceLayout* layout;
    Surface::View view;
    U32 layers;
    U64 arrayPitch;
};

struct TextureBindings
{
    BoundTexture textures[GpuMetalMsl::TEXTURE_SLOTS];
    VkSampler samplers[GpuMetalMsl::NATIVE_SAMPLER_SLOTS];
    std::vector<PendingLayout> layouts;
    bool readsGmem;
};

static void NativeOnlyEntry(const GpuTexture::Bound& bound, GpuMetalMsl::TextureEntry& entry)
{
    entry = {};
    entry.format = GpuMetalMsl::TEXEL_DECODED16;
    entry.width = bound.descriptor.desc.width;
    entry.height = bound.descriptor.desc.height;
    entry.layers = std::max(bound.layers, 1u);
    entry.levelCount = bound.levelCount;
    entry.firstLevel = GpuMetalMsl::LEVEL_SLOTS;
    entry.valid = 1u;
    entry.native = 1u;

    for (U32 component = 0; component < 4u; ++component) entry.swizzle[component] = bound.descriptor.swizzle[component];
}

static bool BindCompressed(const GpuMemory::Space& space, const GpuTexture::Bound& bound, U32 slot, bool fetched, U32 submission,
                           GpuMetalMsl::FragmentInterface& face, U32& nextLevel, BoundTexture& texture)
{
    GpuMetalMsl::TextureEntry& entry = face.textures[slot];
    const U64 start = HostNanos();
    BoundTexture native = {};
    const bool filtered = NativeSampler(bound.sampler) != VK_NULL_HANDLE && NativeAstcFor(space, bound, submission, native);

    counters.decodeNanos += HostNanos() - start;

    if (filtered && !fetched)
    {
        NativeOnlyEntry(bound, entry);
        entry.srgb = bound.descriptor.srgb ? 1u : 0u;
        entry.volume = bound.cube ? GpuMetalMsl::TEXTURE_CUBE : 0u;
        texture = native;

        return true;
    }

    if (nextLevel + bound.levelCount > GpuMetalMsl::LEVEL_SLOTS) return RefuseDraw("too many texture levels", nextLevel);

    const U64 decodeStart = HostNanos();
    const DecodedTexture* decoded = DecodedFor(space, bound, submission);

    counters.decodeNanos += HostNanos() - decodeStart;

    if (decoded == nullptr) return RefuseDraw("compressed texture decode", slot);

    NativeOnlyEntry(bound, entry);
    entry.srgb = bound.descriptor.srgb ? 1u : 0u;
    entry.volume = bound.cube ? GpuMetalMsl::TEXTURE_CUBE : (bound.volume ? GpuMetalMsl::TEXTURE_VOLUME : 0u);
    entry.arrayPitchLow = static_cast<U32>(decoded->layerStride);
    entry.arrayPitchHigh = static_cast<U32>(decoded->layerStride >> 32);
    entry.firstLevel = nextLevel;

    for (U32 level = 0; level < bound.levelCount; ++level)
    {
        GpuMetalMsl::LevelEntry& levelEntry = face.levels[nextLevel++];

        if (!DecodedLayout(*decoded, level, levelEntry.layout)) return RefuseDraw("compressed texture pages", level);

        levelEntry.width = bound.levels[level].width;
        levelEntry.height = bound.levels[level].height;
    }

    entry.layout = face.levels[entry.firstLevel].layout;

    if (BoundOverlapsDeferred(bound)) return RefuseDraw("deferred write overlap", slot);

    texture = filtered ? native : BoundTexture{};
    entry.native = filtered ? 1u : 0u;

    return true;
}

static bool BindBufferTexture(const GpuMemory::Space& space, const GpuTexture::Bound& bound, U32 slot, GpuMetalMsl::TextureEntry& entry)
{
    const U64 texelBytes = Surface::BytesPerPixel(bound.descriptor.desc.format);
    const U64 start = bound.descriptor.desc.address + static_cast<U64>(bound.descriptor.startOffset) * texelBytes;
    const U64 bytes = static_cast<U64>(bound.descriptor.elements) * texelBytes;
    const U64 first = start & ~GpuMemory::PAGE_OFFSET_MASK;
    const U64 count = (AlignUp(start + bytes, PAGE) - first) / PAGE;

    if (texelBytes == 0ull || bytes == 0ull || bytes > 0xFFFFFFFFull || count > 0x100000ull) return RefuseDraw("buffer texture size", bytes);
    if (!SettleOverlaps(start, bytes, nullptr)) return RefuseDraw("buffer texture write-back", slot);

    entry.layout = {};
    entry.layout.address = start;
    entry.layout.pageBase = first;
    entry.layout.pageCount = static_cast<U32>(count);
    entry.layout.pitch = static_cast<U32>(bytes);
    entry.layout.bytesPerPixel = 1u;
    entry.layout.blockWidth = 1u;
    entry.layout.blockHeight = 1u;

    if (!MapPages(space, first, entry.layout.pageCount, false, entry.layout.pageIndex)) return RefuseDraw("buffer texture pages", slot);

    entry.format = GpuMetalMsl::TEXEL_BUFFER;
    entry.width = static_cast<U32>(bytes);
    entry.height = 1u;
    entry.valid = 1u;
    entry.packedBytes = static_cast<U32>(texelBytes);
    BufferLayout(bound.descriptor.desc.format, entry);

    for (U32 component = 0; component < 4u; ++component) entry.swizzle[component] = bound.descriptor.swizzle[component];

    return true;
}

static bool TexelEntry(U32 format, GpuMetalMsl::TextureEntry& entry)
{
    entry.rawBits = 0u;
    entry.rawComponents = 0u;
    entry.rawSigned = 0u;

    if (!Surface::IsIntegerFormat(format)) return TexelFormat(format, entry.format) || PackedFormat(format, entry);

    U32 bits[4] = {};
    U32 numeric = 0u;
    U32 rawBits = 0u;
    const U32 bytes = Surface::BytesPerPixel(format);

    if (!Surface::ComponentLayout(format, bits, numeric) || bytes == 0u || bytes > 16u) return false;

    entry.format = GpuMetalMsl::TEXEL_RAW;
    entry.rawBits = Surface::UniformComponentBits(format, rawBits) ? rawBits : 0u;
    entry.rawComponents = Surface::ComponentCount(format);
    entry.rawSigned = Surface::IsSignedIntegerFormat(format) ? 1u : 0u;
    entry.packedBytes = bytes;
    entry.packedBits = 0u;

    for (U32 component = 0; component < entry.rawComponents && component < 4u; ++component) entry.packedBits |= bits[component] << (component * 8u);

    return true;
}

static bool BindSurface(const GpuMemory::Space& space, const GpuTexture::Bound& bound, U32 slot, const GpuMetal::DrawRequest& request,
                        GpuMetalMsl::FragmentInterface& face, U32& nextLevel, TextureBindings& bindings)
{
    GpuMetalMsl::TextureEntry& entry = face.textures[slot];
    const U32 format = bound.descriptor.desc.format;

    if (!TexelEntry(format, entry)) return RefuseDraw("texture format", format);

    StagedTarget* const rendered = RenderedSource(bound);

    if (rendered != nullptr ? !SettleOverlaps(bound.view.desc.address, SurfaceBytes(bound.view), rendered) : !SettleView(bound.view))
    {
        return RefuseDraw("texture write-back", slot);
    }

    if (nextLevel + bound.levelCount > GpuMetalMsl::LEVEL_SLOTS) return RefuseDraw("too many texture levels", nextLevel);

    entry.layers = std::max(bound.layers, 1u);
    entry.volume = bound.cube ? GpuMetalMsl::TEXTURE_CUBE : (bound.volume ? GpuMetalMsl::TEXTURE_VOLUME : 0u);
    entry.arrayPitchLow = static_cast<U32>(bound.descriptor.arrayPitch);
    entry.arrayPitchHigh = static_cast<U32>(bound.descriptor.arrayPitch >> 32);
    entry.firstLevel = nextLevel;
    entry.levelCount = bound.levelCount;
    bindings.layouts.push_back(PendingLayout{ &entry.layout, bound.view, entry.layers, bound.descriptor.arrayPitch });

    for (U32 level = 0; level < bound.levelCount; ++level)
    {
        GpuMetalMsl::LevelEntry& levelEntry = face.levels[nextLevel++];

        if (rendered == nullptr && !SettleView(bound.levels[level].view)) return RefuseDraw("texture level write-back", level);

        levelEntry.width = bound.levels[level].width;
        levelEntry.height = bound.levels[level].height;
        bindings.layouts.push_back(PendingLayout{ &levelEntry.layout, bound.levels[level].view, entry.layers, bound.descriptor.arrayPitch });
    }

    entry.width = bound.descriptor.desc.width;
    entry.height = bound.descriptor.desc.height;
    entry.srgb = bound.descriptor.srgb ? 1u : 0u;
    entry.valid = 1u;

    for (U32 component = 0; component < 4u; ++component)
    {
        const U32 swizzle = bound.descriptor.swizzle[component];
        const bool swapped = swizzle < 4u && Surface::ComponentCount(format) >= 3u;

        entry.swizzle[component] = swapped ? Surface::SwapSource(bound.descriptor.desc.swap, swizzle) : swizzle;
    }

    if (BoundOverlapsDeferred(bound)) return RefuseDraw("deferred write overlap", slot);

    bool native = NativeTextureFor(space, bound, rendered, request, bindings.textures[slot]);

    if (!native && rendered != nullptr)
    {
        if (!SettleView(bound.view)) return RefuseDraw("texture write-back", slot);

        native = NativeTextureFor(space, bound, nullptr, request, bindings.textures[slot]);
    }

    if (!native) bindings.textures[slot] = {};
    if (exhausted) return false;

    entry.native = !native ? 0u : (format == Surface::FMT6_Z24_UNORM_S8_UINT ? 2u : 1u);

    return true;
}

static void BindSampler(const GpuTexture::Sampler& sampler, GpuMetalMsl::SamplerEntry& entry, VkSampler* samplers)
{
    entry.wrapS = sampler.wrapS;
    entry.wrapT = sampler.wrapT;
    entry.magLinear = sampler.magLinear ? 1u : 0u;
    entry.minLinear = sampler.minLinear ? 1u : 0u;
    entry.unnormalized = sampler.unnormalized ? 1u : 0u;
    entry.lodBias = sampler.lodBias;
    entry.wrapR = sampler.wrapR;
    entry.mipLinear = sampler.mipLinear ? 1u : 0u;
    entry.minLod = sampler.minLod;
    entry.maxLod = sampler.maxLod;
    entry.native = GpuMetalMsl::NATIVE_NONE;

    const VkSampler state = NativeSampler(sampler);

    for (U32 index = 0; state != VK_NULL_HANDLE && index < GpuMetalMsl::NATIVE_SAMPLER_SLOTS; ++index)
    {
        if (samplers[index] != VK_NULL_HANDLE && samplers[index] != state) continue;

        samplers[index] = state;
        entry.native = index;

        break;
    }
}

static bool BindTextures(const GpuMemory::Space& space, const GpuMetal::DrawRequest& request, GpuMetalMsl::FragmentInterface& face, TextureBindings& bindings)
{
    static TextureSources sources;
    static const bool traced = std::getenv(GpuMetal::TRACE_ENV) != nullptr;
    U32 nextLevel = 0u;

    for (BoundTexture& texture : bindings.textures) texture = {};
    for (VkSampler& sampler : bindings.samplers) sampler = VK_NULL_HANDLE;

    bindings.layouts.clear();
    bindings.readsGmem = false;

    if (request.program == nullptr) return true;
    if (!UsedTextures(*request.program, *request.setup, sources, face)) return false;

    const U32 fetchedSlots = Ir3Msl::BindingsOf(*request.program).fetchedSlots;

    for (U32 slot = 0; slot < GpuMetalMsl::TEXTURE_SLOTS; ++slot)
    {
        if (!sources.usedTexture[slot]) continue;

        static GpuTexture::Bound bound;

        if (!GpuTexture::Bind(space, sources.textureIova[slot], sources.samplerOfTexture[slot], request.setup->textureWindowOffset, bound))
        {
            return RefuseDraw("texture refused by the descriptor or surface", slot);
        }

        if ((bound.volume || bound.layers > 1u) && bound.descriptor.desc.ubwc)
        {
            for (U32 level = 0; level < bound.levelCount; ++level)
            {
                if (!LayeredUbwcReady(space, bound.levels[level].view.desc, std::max(bound.layers, 1u), bound.descriptor.arrayPitch,
                                      bound.descriptor.flagArrayPitch, false))
                {
                    return RefuseDraw("layered UBWC texture", slot);
                }
            }
        }

        if (bound.gmem && bound.compressed) return RefuseDraw("compressed texture read from gmem", slot);
        if (bound.gmem) bindings.readsGmem = true;

        const bool fetched = ((fetchedSlots >> slot) & 1u) != 0u;

        if (bound.planar)
        {
            if (fetched || NativeSampler(bound.sampler) == VK_NULL_HANDLE) return RefuseDraw("fetched two-plane texture", slot);
            if (!NativePlanarFor(space, bound, request.submission, bindings.textures[slot])) return RefuseDraw("two-plane texture", slot);

            NativeOnlyEntry(bound, face.textures[slot]);
            face.textures[slot].layers = 1u;
            face.textures[slot].levelCount = 1u;
        }
        else if (bound.compressed)
        {
            if (!BindCompressed(space, bound, slot, fetched, request.submission, face, nextLevel, bindings.textures[slot])) return false;
        }
        else if (bound.buffer)
        {
            if (!BindBufferTexture(space, bound, slot, face.textures[slot])) return false;
        }
        else if (!BindSurface(space, bound, slot, request, face, nextLevel, bindings))
        {
            return false;
        }

        if (traced)
        {
            const GpuMetalMsl::TextureEntry& entry = face.textures[slot];

            LOG_INFO(Log::Category::Device,
                     "gpu vulkan:   texture %u at 0x%llx format 0x%x %ux%u tile %u ubwc %u flags %u swizzle %u%u%u%u native %u gmem %u volume %u srgb %u", slot,
                     static_cast<unsigned long long>(bound.descriptor.desc.address), bound.descriptor.desc.format, entry.width, entry.height,
                     bound.descriptor.desc.tileMode, bound.descriptor.desc.ubwc ? 1u : 0u, static_cast<U32>(bound.view.flags), entry.swizzle[0],
                     entry.swizzle[1], entry.swizzle[2], entry.swizzle[3], entry.native, bound.gmem ? 1u : 0u, bound.volume ? 1u : 0u,
                     bound.descriptor.srgb ? 1u : 0u);
        }
    }

    for (U32 slot = 0; slot < GpuMetalMsl::SAMPLER_SLOTS; ++slot)
    {
        if (!sources.usedSampler[slot]) continue;

        U32 words[GpuTexture::SAMPLER_DWORDS];

        if (!GpuMemory::Read(space, sources.samplerIova[slot], words, sizeof(words))) return RefuseDraw("sampler unreadable", slot);

        BindSampler(GpuTexture::DecodeSampler(words), face.samplers[slot], bindings.samplers);
    }

    return true;
}

// Whether every sample and fetch of the program goes through a hardware texture.
static bool AllNative(const Ir3::Program* program, U32 prefetchCount, const GpuMetalMsl::FragmentInterface& face)
{
    if (program == nullptr) return true;

    const Ir3Msl::ProgramBindings& assigned = Ir3Msl::BindingsOf(*program);
    const Ir3Msl::Bindings& bindings = assigned.bindings;

    if (!assigned.assigned) return false;

    for (U32 index = 0; index < prefetchCount && index < GpuMetalMsl::PREFETCH_SLOTS; ++index)
    {
        const U32 textureSlot = face.prefetchTexture[index];
        const U32 samplerSlot = face.prefetchSampler[index];

        if (textureSlot >= GpuMetalMsl::TEXTURE_SLOTS || samplerSlot >= GpuMetalMsl::SAMPLER_SLOTS) return false;
        if (face.textures[textureSlot].valid != 0u && face.textures[textureSlot].native != 1u) return false;
        if (face.samplers[samplerSlot].native >= GpuMetalMsl::NATIVE_SAMPLER_SLOTS) return false;
    }

    for (U32 pc = 0; pc < program->decoded.size(); ++pc)
    {
        const Ir3Isa::Instr& instr = program->decoded[pc];
        const Ir3Isa::Op op = instr.op;
        const bool gather = op == Ir3Isa::Op::Gather4r || op == Ir3Isa::Op::Gather4g || op == Ir3Isa::Op::Gather4b || op == Ir3Isa::Op::Gather4a;
        const bool sample = op == Ir3Isa::Op::Sam || op == Ir3Isa::Op::Samb || op == Ir3Isa::Op::Saml || gather;
        const bool fetch = op == Ir3Isa::Op::Isam || op == Ir3Isa::Op::Isaml;

        if (!sample && !fetch) continue;

        U32 textureSlot = instr.tex;
        U32 samplerSlot = instr.samp;

        if (instr.s2enBindless)
        {
            const Ir3Msl::Binding* binding = Ir3Msl::FindBinding(bindings, *program, pc);

            if (binding == nullptr) return false;

            textureSlot = binding->textureSlot;
            samplerSlot = binding->samplerSlot;
        }

        if (textureSlot >= GpuMetalMsl::TEXTURE_SLOTS || samplerSlot >= GpuMetalMsl::SAMPLER_SLOTS) return false;

        const GpuMetalMsl::TextureEntry& texture = face.textures[textureSlot];
        const GpuMetalMsl::SamplerEntry& sampler = face.samplers[samplerSlot];

        if (texture.valid == 0u || texture.format == GpuMetalMsl::TEXEL_BUFFER) continue;

        if (fetch)
        {
            if (texture.native == 0u) return false;

            continue;
        }

        const bool nearest = sampler.minLinear == 0u && sampler.magLinear == 0u && sampler.mipLinear == 0u;

        if (sampler.native >= GpuMetalMsl::NATIVE_SAMPLER_SLOTS || (gather && texture.volume == GpuMetalMsl::TEXTURE_VOLUME)) return false;
        if (texture.native != 1u && !(texture.native == 2u && nearest && !gather)) return false;
    }

    return true;
}

static bool MapLayouts(const GpuMemory::Space& space, const TextureBindings& bindings)
{
    for (const PendingLayout& pending : bindings.layouts)
    {
        if (!SettleView(pending.view) || !Layout(space, pending.view, false, *pending.layout) ||
            !ExtendLayers(space, pending.layers, pending.arrayPitch, false, *pending.layout))
        {
            return RefuseDraw("texture pages", pending.view.desc.address);
        }
    }

    return true;
}

static bool EncodePrepass(const ProgramEntry& program, U64 constsOffset, U64 constsBytes, U64 paramsOffset, U64 faceOffset)
{
    const VkCommandBuffer commands = BeginOperation(Work::Compute);
    const Binding bindings[4] = {
        { GpuVulkanGlsl::BINDING_PARAMS, UploadSlice(paramsOffset, Ir3Msl::PARAM_WORDS * 4u) },
        { GpuVulkanGlsl::BINDING_PAGES, PagesSlice() },
        { GpuVulkanGlsl::BINDING_CONSTS, UploadSlice(constsOffset, constsBytes) },
        { GpuVulkanGlsl::BINDING_FACE, UploadSlice(faceOffset, sizeof(GpuMetalMsl::FragmentInterface)) },
    };

    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, program.prepass.handle);

    if (BindSet(VK_PIPELINE_BIND_POINT_COMPUTE, bindings, 4u, nullptr, nullptr) == VK_NULL_HANDLE) return false;

    vkCmdDispatch(commands, 1u, 1u, 1u);

    return true;
}

// ---------------------------------------------------------------------------------------------------------------------------
// Draws
// ---------------------------------------------------------------------------------------------------------------------------

struct GeometrySlices
{
    Slice planes;
    Slice corners;
    Slice entries;
};

struct GeometryChunk
{
    Buffer buffer;
    U64 used;
    U32 live;
    U64 ticket;
};

struct GpuGeometry
{
    GeometrySlices slices;
    GeometryChunk* chunk;
    U32 triangles;
    U64 bytes;
};

static constexpr U64 GEOMETRY_CHUNK_BYTES = 32ull * MIB;

static std::list<GeometryChunk> geometryChunks;
static std::unordered_map<U64, GpuGeometry> gpuGeometries;
static std::unordered_map<U64, GeometrySlices> geometryUploads;

enum class EncodeResult : U8
{
    Done = 0,
    Refused
};

static bool UploadGeometry(const GpuMetal::DrawRequest& request, GeometrySlices& slices)
{
    const GpuState::Setup& setup = *request.setup;
    const std::vector<GpuState::Triangle>& triangles = *request.triangles;
    const U64 count = triangles.size();
    const U64 planeBytes = request.planes->size() * 4ull;
    const U64 entryBytes = count * sizeof(GpuMetalMsl::TriangleEntry);
    const double scale = static_cast<double>(1u << GpuDraw::SUBPIXEL_BITS);
    U64 planes = 0u;
    U64 corners = 0u;
    U64 entriesOffset = 0u;

    if (!UploadData(request.planes->data(), planeBytes, STORAGE_ALIGNMENT, planes)) return false;
    if (!Upload(std::max<U64>(count * 48ull, 16ull), STORAGE_ALIGNMENT, corners)) return false;
    if (!Upload(std::max<U64>(entryBytes, 16ull), STORAGE_ALIGNMENT, entriesOffset)) return false;

    float* vertices = reinterpret_cast<float*>(UploadPointer(corners));

    for (std::size_t triangle = 0; triangle < count; ++triangle)
    {
        // Built on the stack because DepthScale reads back what it is given, and the upload buffer is write-combined.
        GpuMetalMsl::TriangleEntry entry = {};
        const float bias = request.depthBias != nullptr ? (*request.depthBias)[triangle] : 0.0f;

        for (U32 corner = 0; corner < 3u; ++corner)
        {
            const GpuState::Vertex& vertex = triangles[triangle].vertex[corner];
            float* out = vertices + (triangle * 3u + corner) * 4u;

            out[0] = vertex.window[0];
            out[1] = vertex.window[1];
            out[2] = vertex.window[2];
            out[3] = vertex.clip[3];
            entry.vx[corner] = static_cast<I32>(std::llround(static_cast<double>(vertex.window[0]) * scale));
            entry.vy[corner] = static_cast<I32>(std::llround(static_cast<double>(vertex.window[1]) * scale));
            entry.inverseW[corner] = static_cast<float>(1.0 / static_cast<double>(vertex.clip[3]));
            entry.windowZ[corner] = vertex.window[2] + bias;
        }

        const I64 area2 = (static_cast<I64>(entry.vx[1]) - entry.vx[0]) * (static_cast<I64>(entry.vy[2]) - entry.vy[0]) -
                          (static_cast<I64>(entry.vy[1]) - entry.vy[0]) * (static_cast<I64>(entry.vx[2]) - entry.vx[0]);

        entry.backFacing = !setup.alwaysFront && (area2 > 0) != setup.frontClockwise ? 1u : 0u;
        GpuDraw::DepthScale(entry.windowZ, area2, entry.depthScale);
        std::memcpy(UploadPointer(entriesOffset) + triangle * sizeof(entry), &entry, sizeof(entry));
    }

    slices.planes = UploadSlice(planes, planeBytes);
    slices.corners = UploadSlice(corners, count * 48ull);
    slices.entries = UploadSlice(entriesOffset, entryBytes);

    return true;
}

static U64 GmemPlaneEnd(U64 address, U32 pitch, U32 bytes, U32 columns, U32 rows)
{
    return address - GpuExec::GMEM_IOVA + static_cast<U64>(rows - 1u) * pitch + static_cast<U64>(columns) * bytes;
}

static RasterImage* GmemRaster(const GpuState::TargetPlan& plan)
{
    const Surface::Desc& desc = plan.target.desc;

    if (gmemBuffer.handle == VK_NULL_HANDLE || desc.address < GpuExec::GMEM_IOVA) return nullptr;

    const U64 offset = desc.address - GpuExec::GMEM_IOVA;
    const U64 key = Mix(Mix(Mix(offset, desc.width), desc.pitch), (static_cast<U64>(desc.height) << 16) | plan.format | (static_cast<U64>(plan.swap) << 12));
    const auto found = gmemImages.find(key);

    if (found != gmemImages.end()) return &found->second;

    VkFormat pixelFormat = VK_FORMAT_UNDEFINED;
    RasterImage raster = {};

    if (!PixelFormat(plan.format, plan.swap, pixelFormat)) return nullptr;
    if (offset + static_cast<U64>(desc.pitch) * desc.height > gmemBytes || desc.width == 0u || desc.height == 0u) return nullptr;
    if (!CreateRaster(pixelFormat, desc.width, desc.height, desc.pitch, GpuSurface::BytesPerPixel(plan.format), gmemBuffer.handle, offset, false,
                      raster)) return nullptr;

    gmemImageBytes += raster.memory;

    return &gmemImages.emplace(key, raster).first->second;
}

static void OpenPass(RasterImage* const* attachments, U32 count, U32 width, U32 height)
{
    VkRenderingAttachmentInfo colors[GpuDraw::MAX_TARGETS] = {};
    VkRenderingInfo info = {};
    const VkCommandBuffer commands = BeginOperation(Work::Draw);

    for (U32 index = 0; index < count; ++index)
    {
        colors[index].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        colors[index].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        colors[index].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        colors[index].storeOp = VK_ATTACHMENT_STORE_OP_STORE;

        if (attachments[index] == nullptr) continue;

        colors[index].imageView = attachments[index]->image.view;
        openAttachments[index] = attachments[index]->image.view;
    }

    info.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    info.renderArea = { { 0, 0 }, { width, height } };
    info.layerCount = 1u;
    info.colorAttachmentCount = count;
    info.pColorAttachments = colors;
    vkCmdBeginRendering(commands, &info);
    passOpen = true;
    openColorless = count == 0u;
    openWidth = width;
    openHeight = height;
}

static EncodeResult EncodeDraw(const GpuMemory::Space& space, const GpuMetal::DrawRequest& request, const ProgramEntry& program, U32 outputMask)
{
    const GpuState::Setup& setup = *request.setup;
    const GpuState::TargetPlan* first = nullptr;
    GpuGeometry* gpuGeometry = nullptr;

    if (request.gpuGeometry != 0u)
    {
        const auto found = gpuGeometries.find(request.gpuGeometry);

        if (found == gpuGeometries.end()) return EncodeResult::Refused;

        gpuGeometry = &found->second;
    }

    const U64 triangleCount = gpuGeometry != nullptr ? gpuGeometry->triangles : request.triangles->size();

    for (U32 index = 0; index < request.targetCount; ++index)
    {
        if (((outputMask >> index) & 1u) != 0u && first == nullptr) first = &request.targets[index];
    }

    if (first == nullptr && (outputMask & 0xFFu) != 0u) return EncodeResult::Refused;

    const I32 offsetX = first != nullptr ? first->offsetX : request.passOffsetX;
    const I32 offsetY = first != nullptr ? first->offsetY : request.passOffsetY;
    static GpuMetalMsl::FragmentInterface face;
    static TextureBindings textures;

    face = {};

    if (!BindTextures(space, request, face, textures)) return EncodeResult::Refused;

    const bool native = AllNative(request.program, setup.prefetchCount, face);
    const VkPipeline pipeline = SelectPipeline(request, program, outputMask, native);

    if (pipeline == VK_NULL_HANDLE) return EncodeResult::Refused;
    if ((!native || program.preambleSamples) && !MapLayouts(space, textures)) return EncodeResult::Refused;
    if (!BindUbos(space, request, face)) return EncodeResult::Refused;

    for (U32 kind = 0; kind < 6u; ++kind) face.ij[kind] = setup.ij[kind];

    face.fragCoordRegid = setup.fragCoordRegid;
    face.fragDepthRegid = setup.fragDepthRegid;
    face.depthMode = 0u;
    face.depthOutputRegid = setup.depthOutputRegid;

    StagedTarget* depthTarget = nullptr;

    if (StagesDepthStencil(request))
    {
        depthTarget = StageTarget(space, request.depthStencilPlan);

        if (depthTarget == nullptr)
        {
            RefuseDraw("system-memory depth buffer could not be staged", request.depthStencilPlan.target.desc.address);

            return EncodeResult::Refused;
        }
    }

    if (request.depth)
    {
        face.depthMode = request.depthFormat == GpuRegs::FMT6_16_UNORM ? 1u : (request.depthFormat == GpuRegs::FMT6_32_FLOAT ? 3u : 2u);
        face.depthBase = depthTarget != nullptr ? 0u : static_cast<U32>(request.depthAddress - GpuExec::GMEM_IOVA);
        face.depthPitch = depthTarget != nullptr ? depthTarget->pitch : request.depthPitch;
        face.depthControl = setup.depthControl;
        face.depthClampMin = setup.depthClampMin;
        face.depthClampMax = setup.depthClampMax;
    }

    face.stencilBytes = 0u;
    face.faceRegid = setup.faceRegid;

    if (request.stencil)
    {
        const U32 stencilBase = depthTarget != nullptr ? 0u : static_cast<U32>(request.stencilAddress - GpuExec::GMEM_IOVA);

        face.stencilBytes = request.stencilBytes;
        face.stencilBase = stencilBase + request.stencilBytes - 1u;
        face.stencilPitch = depthTarget != nullptr ? depthTarget->pitch : request.stencilPitch;
        face.stencilControl = setup.stencilControl;
        face.stencilReference = setup.stencilReference;
        face.stencilMask = setup.stencilMask;
        face.stencilWriteMask = setup.stencilWriteMask;
    }

    const bool usesDepthStencil = request.depth || request.stencil;
    const bool gmemDepthStencil = usesDepthStencil && depthTarget == nullptr;
    const GpuState::TargetPlan& depthPlan = request.depthStencilPlan;

    face.offsetX = offsetX;
    face.offsetY = offsetY;
    face.depthOffsetX = usesDepthStencil ? depthPlan.offsetX : offsetX;
    face.depthOffsetY = usesDepthStencil ? depthPlan.offsetY : offsetY;
    face.planeStride = request.planeStride;
    face.prefetchCount = setup.prefetchCount;
    face.regidNone = GpuRegs::REGID_NONE;
    face.samples = setup.samples;

    for (U32 index = 0; index < setup.prefetchCount && index < GpuMetalMsl::PREFETCH_SLOTS; ++index)
    {
        const GpuState::Prefetch& prefetch = setup.prefetches[index];

        face.prefetchSource[index] = prefetch.source;
        face.prefetchDestination[index] = prefetch.destination;
        face.prefetchMask[index] = prefetch.mask;
        face.prefetchHalf[index] = prefetch.half ? 1u : 0u;
    }

    for (U32 index = 0; index < request.targetCount && index < GpuMetalMsl::OUTPUT_SLOTS; ++index)
    {
        face.outputRegid[index] = request.targets[index].outputRegid;
        face.outputHalf[index] = request.targets[index].outputHalf ? 1u : 0u;
    }

    RasterImage* attachments[GpuDraw::MAX_TARGETS] = {};
    StagedTarget* stagedTargets[GpuDraw::MAX_TARGETS] = {};
    const RasterImage* reference = nullptr;
    U32 attachmentCount = 0u;

    for (U32 index = 0; index < request.targetCount && index < GpuDraw::MAX_TARGETS; ++index)
    {
        const GpuState::TargetPlan& plan = request.targets[index];

        if (((outputMask >> index) & 1u) == 0u) continue;

        if (plan.sysmem)
        {
            stagedTargets[index] = StageTarget(space, plan);

            if (stagedTargets[index] == nullptr)
            {
                RefuseDraw("system-memory render target could not be staged", plan.target.desc.address);

                return EncodeResult::Refused;
            }
        }

        attachments[index] = plan.sysmem ? StagedRaster(*stagedTargets[index]) : GmemRaster(plan);

        if (attachments[index] == nullptr)
        {
            RefuseDraw("render target image", plan.target.desc.address);

            return EncodeResult::Refused;
        }

        if (reference == nullptr) reference = attachments[index];

        if (attachments[index]->image.width != reference->image.width || attachments[index]->image.height != reference->image.height)
        {
            RefuseDraw("render targets of different sizes", index);

            return EncodeResult::Refused;
        }

        attachmentCount = index + 1u;
    }

    // Staging one target can write another one back.
    for (U32 index = 0; index < attachmentCount; ++index)
    {
        if ((stagedTargets[index] != nullptr && !stagedTargets[index]->loaded) || (depthTarget != nullptr && !depthTarget->loaded))
        {
            RefuseDraw("overlapping system-memory render targets", index);

            return EncodeResult::Refused;
        }
    }

    const U32 width = reference != nullptr ? reference->image.width : request.passWidth;
    const U32 height = reference != nullptr ? reference->image.height : request.passHeight;

    if (depthTarget != nullptr)
    {
        for (U32 index = 0; index < attachmentCount; ++index)
        {
            if (((outputMask >> index) & 1u) == 0u || stagedTargets[index] != nullptr) continue;

            RefuseDraw("gmem render target with a system-memory depth buffer", index);

            return EncodeResult::Refused;
        }

        if (width > depthTarget->width || height > depthTarget->height || depthPlan.offsetX != offsetX || depthPlan.offsetY != offsetY)
        {
            RefuseDraw("system-memory depth buffer does not cover the pass", depthPlan.target.desc.address);

            return EncodeResult::Refused;
        }
    }

    const U32 samples = std::clamp(setup.samples, 1u, 4u);
    GpuState::Rect visible = { std::max(request.area.x1, offsetX), std::max(request.area.y1, offsetY),
                               std::min(request.area.x2, offsetX + static_cast<I32>(width / samples) - 1),
                               std::min(request.area.y2, offsetY + static_cast<I32>(height) - 1) };

    // The shader addresses gmem depth directly, so the scissor is what keeps it inside the current bin.
    if (gmemDepthStencil)
    {
        visible.x1 = std::max(visible.x1, depthPlan.offsetX);
        visible.y1 = std::max(visible.y1, depthPlan.offsetY);
        visible.x2 = std::min(visible.x2, depthPlan.offsetX + static_cast<I32>(depthPlan.target.desc.width / samples) - 1);
        visible.y2 = std::min(visible.y2, depthPlan.offsetY + static_cast<I32>(depthPlan.target.desc.height) - 1);
    }

    if (visible.x2 < visible.x1 || visible.y2 < visible.y1 || triangleCount == 0u) return EncodeResult::Done;

    const U32 columns = static_cast<U32>(visible.x2 - depthPlan.offsetX + 1) * samples;
    const U32 rows = static_cast<U32>(visible.y2 - depthPlan.offsetY + 1);
    const U64 depthEnd = gmemDepthStencil && request.depth ? GmemPlaneEnd(request.depthAddress, request.depthPitch, face.depthMode == 1u ? 2u : 4u, columns, rows) : 0u;
    const U64 stencilEnd = gmemDepthStencil && request.stencil ? GmemPlaneEnd(request.stencilAddress, request.stencilPitch, request.stencilBytes, columns, rows) : 0u;

    if (depthEnd > GpuExec::GMEM_BYTES || stencilEnd > GpuExec::GMEM_BYTES)
    {
        RefuseDraw("depth or stencil buffer extends past gmem", request.depth ? request.depthAddress : request.stencilAddress);

        return EncodeResult::Refused;
    }

    GeometrySlices geometry = {};
    const auto uploaded = request.geometryKey != 0u ? geometryUploads.find(request.geometryKey) : geometryUploads.end();

    if (gpuGeometry != nullptr)
    {
        geometry = gpuGeometry->slices;
        gpuGeometry->chunk->ticket = CurrentTicket();
    }
    else if (uploaded != geometryUploads.end())
    {
        geometry = uploaded->second;
        ++counters.geometryReused;
    }
    else
    {
        if (!UploadGeometry(request, geometry)) return EncodeResult::Refused;
        if (request.geometryKey != 0u) geometryUploads[request.geometryKey] = geometry;
    }

    const U32 fullCount = request.program == nullptr || request.program->fullComponents == 0u ? 1u : request.program->fullComponents;
    const U32 constDwords = std::min(std::max(request.constDwords, 1u), GpuExec::CONST_DWORDS);
    const U64 constBytes = static_cast<U64>(constDwords) * 4ull;
    U32 params[Ir3Msl::PARAM_WORDS] = { constDwords, std::max(setup.locationCount, 1u), request.booleanMask, fullCount, request.merged ? 1u : 0u, 0u };
    std::copy(std::begin(setup.sharedConsts), std::end(setup.sharedConsts), params + Ir3Msl::PARAM_SHARED_CONSTS);
    U64 constsOffset = 0u;
    U64 paramsOffset = 0u;
    U64 faceOffset = 0u;
    U64 prepassParamsOffset = 0u;

    if (!UploadData(request.consts, constBytes, STORAGE_ALIGNMENT, constsOffset) || !UploadData(&face, sizeof(face), STORAGE_ALIGNMENT, faceOffset) ||
        !UploadData(params, sizeof(params), STORAGE_ALIGNMENT, prepassParamsOffset))
    {
        return EncodeResult::Refused;
    }

    params[Ir3Msl::PARAM_SKIP_PREAMBLE] = program.hasPreamble ? 1u : 0u;

    if (!UploadData(params, sizeof(params), STORAGE_ALIGNMENT, paramsOffset)) return EncodeResult::Refused;

    EnsureCommandBuffer();

    if (program.hasPreamble && !request.preambleDone)
    {
        const BuildState state = AwaitForDraw(program.prepass, request.area, request.submission);

        if (state != BuildState::Ready)
        {
            RefuseDraw(state == BuildState::Pending ? "fragment program still compiling" : "preamble pipeline", request.programKey);

            return EncodeResult::Refused;
        }

        if (!EncodePrepass(program, constsOffset, constBytes, prepassParamsOffset, faceOffset)) return EncodeResult::Refused;
    }

    // Bring every image and linear buffer up to date before the pass opens; each of these closes an open pass if it has work to do.
    if (depthTarget != nullptr)
    {
        UseStagedBuffer(*depthTarget, true);
        depthTarget->dirty = true;
    }

    if (gmemDepthStencil && request.depth)
    {
        const U64 start = request.depthAddress - GpuExec::GMEM_IOVA;

        UseGmemBuffer(start, depthEnd - start, true);
    }

    if (gmemDepthStencil && request.stencil)
    {
        const U64 start = request.stencilAddress - GpuExec::GMEM_IOVA;

        UseGmemBuffer(start, stencilEnd - start, true);
    }

    bool reuse = passOpen && !textures.readsGmem && openWidth == width && openHeight == height && openColorless == (attachmentCount == 0u);

    for (U32 index = 0; index < GpuDraw::MAX_TARGETS; ++index)
    {
        RasterImage* const attachment = attachments[index];

        if (attachment != nullptr && stagedTargets[index] != nullptr)
        {
            LoadRaster(*attachment);
            attachment->dirty = true;
            stagedTargets[index]->dirty = true;
            stagedTargets[index]->serial = ++stagedSerial;
        }
        else if (attachment != nullptr)
        {
            UseGmemImage(*attachment);
        }

        if (openAttachments[index] != (attachment != nullptr ? attachment->image.view : VK_NULL_HANDLE)) reuse = false;
    }

    // Raster order only covers fragments at the same attachment position, so a pass must not alias gmem depth through two bin offsets.
    const I32 depthShiftX = offsetX - face.depthOffsetX;
    const I32 depthShiftY = offsetY - face.depthOffsetY;

    if (gmemDepthStencil && openGmemDepth && (openDepthShiftX != depthShiftX || openDepthShiftY != depthShiftY)) reuse = false;
    if (!passOpen || !reuse) OpenPass(attachments, attachmentCount, width, height);

    if (gmemDepthStencil)
    {
        openGmemDepth = true;
        openDepthShiftX = depthShiftX;
        openDepthShiftY = depthShiftY;
    }

    const VkCommandBuffer commands = frame->main;
    const VkViewport viewport = { 0.0f, 0.0f, static_cast<float>(width), static_cast<float>(height), 0.0f, 1.0f };
    const VkRect2D scissor = { { (visible.x1 - offsetX) * static_cast<I32>(samples), visible.y1 - offsetY },
                               { static_cast<U32>(visible.x2 - visible.x1 + 1) * samples, static_cast<U32>(visible.y2 - visible.y1 + 1) } };
    Binding bindings[8] = {
        { GpuVulkanGlsl::BINDING_PARAMS, UploadSlice(paramsOffset, sizeof(params)) },
        { GpuVulkanGlsl::BINDING_PAGES, PagesSlice() },
        { GpuVulkanGlsl::BINDING_CONSTS, UploadSlice(constsOffset, constBytes) },
        { GpuVulkanGlsl::BINDING_FACE, UploadSlice(faceOffset, sizeof(face)) },
        { GpuVulkanGlsl::BINDING_PLANES, geometry.planes },
        { GpuVulkanGlsl::BINDING_CORNERS, geometry.corners },
        { GpuVulkanGlsl::BINDING_TRIANGLES, geometry.entries },
    };
    U32 bindingCount = 7u;

    if (usesDepthStencil)
    {
        const Buffer& buffer = depthTarget != nullptr ? depthTarget->buffer : gmemBuffer;

        bindings[bindingCount++] = { GpuVulkanGlsl::BINDING_GMEM, Slice{ buffer.handle, 0u, buffer.size, buffer.address, nullptr } };
    }

    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
    vkCmdSetViewport(commands, 0u, 1u, &viewport);
    vkCmdSetScissor(commands, 0u, 1u, &scissor);
    vkCmdSetBlendConstants(commands, setup.blendConstant);

    if (BindSet(VK_PIPELINE_BIND_POINT_GRAPHICS, bindings, bindingCount, textures.textures, textures.samplers) == VK_NULL_HANDLE) return EncodeResult::Refused;

    for (U32 sample = 0; sample < samples; ++sample)
    {
        const float sampleX = static_cast<float>(setup.sampleX[sample]) / 256.0f;
        const float sampleY = static_cast<float>(setup.sampleY[sample]) / 256.0f;
        GpuMetalMsl::VertexParams vertex = {};

        vertex.width = static_cast<float>(width);
        vertex.height = static_cast<float>(height);
        vertex.offsetX = static_cast<float>(offsetX);
        vertex.offsetY = static_cast<float>(offsetY);
        vertex.scaleX = static_cast<float>(samples);
        vertex.shiftX = samples == 1u ? 0.0f : static_cast<float>(sample) + 0.5f - static_cast<float>(samples) * sampleX;
        vertex.shiftY = samples == 1u ? 0.0f : 0.5f - sampleY;
        vertex.sample = sample;
        vkCmdPushConstants(commands, pipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0u, sizeof(vertex), &vertex);
        vkCmdDraw(commands, static_cast<U32>(triangleCount * 3u), 1u, 0u, 0u);
    }

    return EncodeResult::Done;
}

static bool ForcedSoftware(const GpuMetal::DrawRequest& request)
{
    static const char* text = std::getenv(GpuMetal::SOFTWARE_ENV);

    for (const char* cursor = text; cursor != nullptr && *cursor != '\0';)
    {
        char* end = nullptr;
        const unsigned long submission = std::strtoul(cursor, &end, 10);
        unsigned long ordinal = 0xFFFFFFFFul;

        if (end == cursor) return false;
        if (*end == ':') ordinal = std::strtoul(end + 1, &end, 10);
        if (submission == request.submission && (ordinal == 0xFFFFFFFFul || ordinal == request.ordinal)) return true;
        if (*end != ',') return false;

        cursor = end + 1;
    }

    return false;
}

static void TraceDraw(const GpuMetal::DrawRequest& request)
{
    static const bool enabled = std::getenv(GpuMetal::TRACE_ENV) != nullptr;

    if (!enabled) return;

    const GpuState::Setup& setup = *request.setup;
    const GpuState::TargetPlan& target = request.targets[0];

    LOG_INFO(Log::Category::Device,
             "gpu vulkan: draw %u.%u program %016llx triangles %zu gpu geometry %u locations %u prefetches %u frag %x targets %u output %x/%u control %x "
             "blend %x format %x sysmem %u depth %u stencil %u",
             request.submission, request.ordinal, static_cast<unsigned long long>(request.programKey),
             request.gpuGeometry != 0u ? static_cast<std::size_t>(gpuGeometries[request.gpuGeometry].triangles) : request.triangles->size(),
             request.gpuGeometry != 0u ? 1u : 0u, setup.locationCount, setup.prefetchCount, setup.fragCoordRegid, request.targetCount, target.outputRegid,
             target.outputHalf ? 1u : 0u, target.control, target.blend, target.format, target.sysmem ? 1u : 0u, request.depth ? 1u : 0u,
             request.stencil ? 1u : 0u);
    LOG_INFO(Log::Category::Device, "gpu vulkan:   area %d,%d-%d,%d target %ux%u at 0x%llx offset %d,%d", request.area.x1, request.area.y1, request.area.x2,
             request.area.y2, target.target.desc.width, target.target.desc.height, static_cast<unsigned long long>(target.target.desc.address),
             target.offsetX, target.offsetY);
}

static bool DrawEncoded(const GpuMemory::Space& space, const GpuMetal::DrawRequest& request)
{
    if (!Prepare() || ForcedSoftware(request)) return false;

    TraceDraw(request);

    const bool stagedBuffer = StagesDepthStencil(request);
    const bool separateStencil = request.stencil && request.depth && request.stencilAddress != request.depthAddress;
    const bool gmemReady = gmemBuffer.handle != VK_NULL_HANDLE;

    if (separateStencil && (request.depthSysmem || request.stencilSysmem)) return RefuseDraw("separate system-memory stencil buffer", request.stencilAddress);
    if (request.stencil && !stagedBuffer && (request.stencilAddress < GpuExec::GMEM_IOVA || !gmemReady)) return RefuseDraw("stencil buffer outside gmem", request.stencilAddress);
    if (request.depth && !stagedBuffer && (request.depthAddress < GpuExec::GMEM_IOVA || !gmemReady)) return RefuseDraw("depth buffer outside gmem", request.depthAddress);
    if (stagedBuffer && !request.depthStencilPlan.enabled) return RefuseDraw("system-memory depth buffer without a plan", request.depthAddress);
    if (request.setup->samples != 1u && stagedBuffer) return RefuseDraw("multisampled system-memory depth or stencil buffer", request.setup->samples);
    if (request.setup->prefetchCount > GpuMetalMsl::PREFETCH_SLOTS) return RefuseDraw("prefetch count", request.setup->prefetchCount);

    U32 outputMask = 0u;
    I32 offsetX = 0;
    I32 offsetY = 0;

    for (U32 index = 0; index < request.targetCount; ++index)
    {
        const GpuState::TargetPlan& plan = request.targets[index];

        if (!plan.enabled) continue;
        if (index >= GpuMetalMsl::OUTPUT_SLOTS) return RefuseDraw("render target index", index);
        if (plan.sysmem && request.setup->samples != 1u) return RefuseDraw("multisampled system-memory render target", index);

        VkFormat pixelFormat = VK_FORMAT_UNDEFINED;

        if (!PixelFormat(plan.format, plan.swap, pixelFormat)) return RefuseDraw("render target format", plan.format);
        if (outputMask != 0u && (plan.offsetX != offsetX || plan.offsetY != offsetY)) return RefuseDraw("render targets at different offsets", index);

        offsetX = plan.offsetX;
        offsetY = plan.offsetY;
        outputMask |= 1u << index;
    }

    if (outputMask == 0u && !request.depth && !request.stencil) return RefuseDraw("no enabled render target", 0u);
    if (outputMask == 0u && (request.passWidth == 0u || request.passHeight == 0u)) return RefuseDraw("no pass size for a colorless draw", 0u);

    if ((outputMask & 1u) != 0u && UsesDualSource(request.targets[0]))
    {
        if (request.targetCount < 2u || request.targets[1].outputRegid == GpuRegs::REGID_NONE)
        {
            return RefuseDraw("dual-source blend without a second output", request.targets[0].blend);
        }

        outputMask = 1u | DUAL_SOURCE_FLAG;
    }

    if (request.depth || request.stencil) outputMask |= GMEM_TESTS_FLAG;

    static const Ir3::Program emptyProgram = {};
    const ProgramEntry* program = ProgramFor(request.program != nullptr ? *request.program : emptyProgram, request.programKey, request.merged, outputMask,
                                             LayoutFor(request));

    if (program == nullptr) return false;

    for (U32 attempt = 0; attempt < 2u; ++attempt)
    {
        exhausted = false;

        if (EncodeDraw(space, request, *program, outputMask) == EncodeResult::Done)
        {
            ++counters.draws;

            return true;
        }

        if (!exhausted) return false;

        Continue();
    }

    exhausted = false;

    return RefuseDraw("draw did not fit into one command buffer", 0u);
}

bool GpuMetal::Draw(const GpuMemory::Space& space, const GpuMetal::DrawRequest& request)
{
    const U64 started = HostNanos();
    const bool drawn = DrawEncoded(space, request);

    counters.encodeNanos += HostNanos() - started;

    return drawn;
}

// ---------------------------------------------------------------------------------------------------------------------------
// Compute, vertex processing and geometry
// ---------------------------------------------------------------------------------------------------------------------------

static Slice lastVertexOutput;

static ProgramEntry* ComputeFor(const GpuMetal::DispatchRequest& request)
{
    const U64 key = Mix(Mix(request.programKey, request.merged ? 1u : 0u), GpuMetalMsl::ComputeKey(request.layout));
    const auto inserted = computePrograms.try_emplace(key);
    ProgramEntry& entry = inserted.first->second;
    U64 limit = 0u;

    if (inserted.second)
    {
        const Ir3::Program& program = *request.program;
        Ir3Msl::Options options = {};
        Ir3Msl::Output output = {};
        const Ir3Timer timer;

        entry.key = key;
        entry.translated = false;
        entry.hasPreamble = false;
        entry.preambleSamples = false;
        InspectPreamble(program, entry);
        options.name = "compute";
        options.compute = true;
        options.sampling = true;
        options.vertex = request.layout.vertex != 0u;

        if (!Ir3Glsl::Translate(program, options, output))
        {
            RefuseDraw(output.unsupportedReason != nullptr ? output.unsupportedReason : "compute translation failed", output.firstUnsupported);

            return nullptr;
        }

        if (options.vertex && !output.simdWaves)
        {
            RefuseDraw("vertex shader with wave operations", request.programKey);

            return nullptr;
        }

        if (!TranslatePrepass(program, request.programKey, entry)) return nullptr;

        std::string source = options.vertex ? GpuVulkanGlsl::VertexKernelSource(output, request.layout, Ir3Glsl::Runtime(), vk.target)
                                            : GpuVulkanGlsl::ComputeKernelSource(output, request.layout, Ir3Glsl::Runtime(), vk.target);

        DumpProgram(program, request.programKey, source);
        entry.module = NewModule(GpuVulkanGlsl::Stage::Compute, std::move(source), ProgramName(options.vertex ? "vertex" : "compute", request.programKey));
        entry.translated = true;
        EnqueueCompute(entry.module, entry.pipeline);
        limit = GpuMetal::COMPUTE_COMPILE_WAIT_NANOS;
    }

    if (!entry.translated) return nullptr;

    const BuildState state = Await(entry.pipeline, CompileWait(limit));
    const BuildState prepass = entry.hasPreamble ? Await(entry.prepass, CompileWait(limit)) : BuildState::Ready;

    if (state == BuildState::Ready && prepass == BuildState::Ready) return &entry;

    RefuseDraw(state == BuildState::Failed || prepass == BuildState::Failed ? "compute pipeline" : "compute program still compiling", request.programKey);

    return nullptr;
}

// Slots the program stores to or changes atomically. Treating a slot that is only read as written would copy stale bytes over
// whatever the guest CPU puts there meanwhile.
static U32 WrittenImages(const Ir3::Program& program)
{
    const Ir3Msl::ProgramBindings& assigned = Ir3Msl::BindingsOf(program);
    const Ir3Msl::Bindings& bindings = assigned.bindings;
    U32 slots = 0u;

    if (!assigned.assigned) return ~0u;

    for (U32 pc = 0; pc < program.decoded.size(); ++pc)
    {
        const Ir3Isa::Op op = program.decoded[pc].op;
        U32 slot = 0u;

        if (!Ir3Msl::IsImageOp(op) || op == Ir3Isa::Op::LdibB || op == Ir3Isa::Op::ResinfoB) continue;
        if (!Ir3Msl::FindImage(bindings, program, pc, slot)) return ~0u;

        slots |= 1u << (slot & 31u);
    }

    return slots;
}

static bool BindImage(const GpuMemory::Space& space, U64 descriptorIova, bool written, GpuMetalMsl::ImageEntry& entry)
{
    U32 words[GpuTexture::DESCRIPTOR_DWORDS] = {};
    GpuTexture::Descriptor descriptor = {};

    entry = {};

    if (!GpuMemory::Read(space, descriptorIova, words, sizeof(words))) return RefuseDraw("image descriptor unreadable", descriptorIova);

    GpuTexture::DecodeDescriptor(words, descriptor);

    const Surface::Desc& desc = descriptor.desc;
    U32 bits[4] = {};
    U32 numeric = 0u;
    const U32 bytes = Surface::BytesPerPixel(desc.format);

    if (desc.address == 0u || bytes == 0u || bytes > 16u) return RefuseDraw("image descriptor", desc.format);
    if (!Surface::ComponentLayout(desc.format, bits, numeric)) return RefuseDraw("image format", desc.format);

    entry.bytes = bytes;
    entry.components = Surface::ComponentCount(desc.format);
    entry.numeric = numeric;
    entry.swap = desc.swap;
    entry.alpha = desc.format == Surface::FMT6_A8_UNORM ? 1u : 0u;

    for (U32 component = 0; component < entry.components && component < 4u; ++component) entry.packedBits |= bits[component] << (component * 8u);

    if (descriptor.type == GpuTexture::TYPE_BUFFER)
    {
        const U64 span = (static_cast<U64>(descriptor.startOffset) + descriptor.elements) * bytes;
        const U64 first = desc.address & ~GpuMemory::PAGE_OFFSET_MASK;
        const U64 count = (AlignUp(desc.address + std::max<U64>(span, 1u), PAGE) - first) / PAGE;

        if (count > 0x100000ull) return RefuseDraw("image buffer size", span);
        if (!SettleOverlaps(desc.address, span, nullptr)) return RefuseDraw("image buffer write-back", desc.address);

        entry.layout.address = desc.address;
        entry.layout.pageBase = first;
        entry.layout.pageCount = static_cast<U32>(count);
        entry.layout.pitch = static_cast<U32>(std::min<U64>(span, 0xFFFFFFFFull));
        entry.layout.bytesPerPixel = 1u;
        entry.layout.blockWidth = 1u;
        entry.layout.blockHeight = 1u;

        if (!MapPages(space, first, entry.layout.pageCount, written, entry.layout.pageIndex)) return RefuseDraw("image buffer pages", desc.address);

        entry.elements = descriptor.elements;
        entry.startOffset = descriptor.startOffset;
        entry.buffer = 1u;
        entry.valid = 1u;

        if (written) NoteWritten(space, desc.address, span);

        return true;
    }

    const U32 depth = std::max(descriptor.depth, 1u);
    GpuSurface::Target target = {};
    Surface::View view;

    target.desc = desc;
    target.gmem = false;

    if (!GpuSurface::Open(target, space, view, "compute image")) return RefuseDraw("image surface", desc.address);
    if (view.splitChannels) return RefuseDraw("image with split channels", desc.format);

    GpuDump::NoteTarget(target);

    const U64 bytesSpan = SurfaceBytes(view) + static_cast<U64>(depth - 1u) * descriptor.arrayPitch;

    if (!SettleOverlaps(desc.address, bytesSpan, nullptr)) return RefuseDraw("image write-back", desc.address);

    if (desc.ubwc)
    {
        if (PendingGpuWrites(desc.address, bytesSpan)) GpuMetal::Flush();

        if (depth > 1u)
        {
            if (!LayeredUbwcReady(space, desc, depth, descriptor.arrayPitch, descriptor.flagArrayPitch, true))
            {
                return RefuseDraw("layered UBWC image", desc.address);
            }
        }
        else
        {
            if (!Types::IsOk(Surface::BeginRead(view, 0u, 0u, desc.width, desc.height))) return RefuseDraw("image read", desc.address);
            if (written && !Types::IsOk(Surface::BeginWrite(view, 0u, 0u, desc.width, desc.height))) return RefuseDraw("image write", desc.address);
        }
    }

    if (!Layout(space, view, written, entry.layout)) return RefuseDraw("image pages", desc.address);
    if (!ExtendLayers(space, depth, descriptor.arrayPitch, written, entry.layout)) return RefuseDraw("image layer pages", desc.address);

    entry.width = desc.width;
    entry.height = desc.height;
    entry.depth = depth;
    entry.arrayPitchLow = static_cast<U32>(descriptor.arrayPitch);
    entry.arrayPitchHigh = static_cast<U32>(descriptor.arrayPitch >> 32);
    entry.valid = 1u;

    if (written) NoteWritten(space, desc.address, bytesSpan);

    return true;
}

static bool MapRange(const GpuMemory::Space& space, U64 address, U64 bytes, U64& pageBase, U32& pageIndex, U32& pageCount)
{
    pageBase = address & ~GpuMemory::PAGE_OFFSET_MASK;
    pageIndex = 0u;
    pageCount = 0u;

    if (bytes == 0u) return true;

    const U64 count = (AlignUp(address + bytes, PAGE) - pageBase) / PAGE;

    if (count > GpuMetal::MAX_FETCH_PAGES) return RefuseDraw("vertex buffer range", bytes);

    pageCount = static_cast<U32>(count);

    return MapPages(space, pageBase, pageCount, false, pageIndex);
}

// The smallest and largest vertex the draw fetches, or false when they cannot be known on the CPU.
static bool VertexBounds(const GpuMemory::Space& space, const GpuMetalMsl::VertexFetch& fetch, U64& lowest, U64& highest)
{
    if (fetch.count == 0u) return false;

    U32 low = 0u;
    U32 high = fetch.count - 1u;

    if (fetch.indexed != 0u)
    {
        const U64 bytes = static_cast<U64>(fetch.count) * fetch.indexBytes;

        if ((fetch.indexBytes != 1u && fetch.indexBytes != 2u && fetch.indexBytes != 4u) || PendingGpuWrites(fetch.indexBase, bytes)) return false;

        static std::vector<U8> indices;

        indices.resize(bytes);

        if (!GpuMemory::Read(space, fetch.indexBase, indices.data(), bytes)) return false;

        low = ~0u;
        high = 0u;

        const auto scan = [&](auto sample) {
            for (U32 position = 0; position < fetch.count; ++position)
            {
                std::memcpy(&sample, indices.data() + position * sizeof(sample), sizeof(sample));
                low = std::min<U32>(low, sample);
                high = std::max<U32>(high, sample);
            }
        };

        if (fetch.indexBytes == 1u) scan(U8{});
        else if (fetch.indexBytes == 2u) scan(U16{});
        else scan(U32{});
    }

    // The shader adds the base vertex modulo 2^32.
    lowest = static_cast<U32>(low + fetch.indexOffset);
    highest = static_cast<U32>(high + fetch.indexOffset);

    return lowest <= highest;
}

// Guest vertex buffers are usually described up to the end of a large shared allocation. Map only what the draw can reach.
static bool MapFetch(const GpuMemory::Space& space, GpuMetalMsl::VertexFetch& fetch)
{
    static constexpr U64 TRIM_BYTES = 64ull * 1024ull;
    const U64 indexBytes = fetch.indexed != 0u ? static_cast<U64>(fetch.count) * fetch.indexBytes : 0u;
    U64 total = 0u;
    U64 lowest = 0u;
    U64 highest = 0u;

    if (!MapRange(space, fetch.indexBase, indexBytes, fetch.indexPageBase, fetch.indexPageIndex, fetch.indexPageCount)) return false;

    for (U32 index = 0; index < fetch.attributeCount && index < GpuMetalMsl::FETCH_ATTRIBUTES; ++index) total += fetch.attributes[index].size;

    const bool bounded = total > TRIM_BYTES && VertexBounds(space, fetch, lowest, highest);

    for (U32 index = 0; index < fetch.attributeCount && index < GpuMetalMsl::FETCH_ATTRIBUTES; ++index)
    {
        GpuMetalMsl::VertexAttribute& attribute = fetch.attributes[index];
        U64 start = 0u;
        U64 end = attribute.size;
        U64 first = lowest;
        U64 last = highest;

        if (attribute.instanced != 0u)
        {
            first = fetch.instanceStart;
            last = first + (std::max(fetch.instances, 1u) - 1u) / std::max(attribute.stepRate, 1u);
        }

        if ((bounded || (attribute.instanced != 0u && total > TRIM_BYTES)) && last <= 0xFFFFFFFFull)
        {
            start = std::min<U64>(first * attribute.stride + attribute.offset, attribute.size);
            end = std::min<U64>(last * attribute.stride + attribute.offset + 16u, attribute.size);
        }

        if (!MapRange(space, attribute.base + start, end - start, attribute.pageBase, attribute.pageIndex, attribute.pageCount)) return false;
    }

    return true;
}

bool GpuVulkan::DispatchFits(const U32* local, const U32* groups, U32 localBytes, U32 threads)
{
    const VkPhysicalDeviceLimits& limits = vk.properties.limits;

    // What ComputeKernelSource declares: guest local memory, one exchange word per thread and the state of each wave.
    const U32 waves = (threads + GpuMetalMsl::WAVE_LANES - 1u) / GpuMetalMsl::WAVE_LANES;
    const U64 shared = localBytes + 16ull + threads * 4u + waves * 400u;

    if (threads > limits.maxComputeWorkGroupInvocations || shared > limits.maxComputeSharedMemorySize) return false;

    for (U32 axis = 0; axis < 3u; ++axis)
    {
        if (local[axis] > limits.maxComputeWorkGroupSize[axis] || groups[axis] > limits.maxComputeWorkGroupCount[axis]) return false;
    }

    return true;
}

bool GpuMetal::Dispatch(const GpuMemory::Space& space, const GpuMetal::DispatchRequest& request)
{
    static const char* forced = std::getenv(GpuMetal::COMPUTE_SOFTWARE_ENV);

    if (!Prepare() || forced != nullptr || request.program == nullptr) return false;

    const U64 started = HostNanos();
    const U64 invocations = static_cast<U64>(request.layout.local[0]) * request.layout.local[1] * request.layout.local[2];

    if (invocations == 0u || invocations > GpuMetal::MAX_COMPUTE_THREADS) return RefuseDraw("compute workgroup size", invocations);

    const U32 threads = static_cast<U32>(invocations);

    if (!GpuVulkan::DispatchFits(request.layout.local, request.groups, request.layout.localBytes, threads)) return RefuseDraw("compute workgroup exceeds device limits", threads);

    const bool vertex = request.layout.vertex != 0u;
    const bool gpuFetch = request.layout.vertex == GpuMetalMsl::VERTEX_GPU_FETCH;

    if (gpuFetch && (request.vertexFetch == nullptr || request.vertexOut != nullptr)) return false;

    const ProgramEntry* program = ComputeFor(request);

    if (program == nullptr) return false;

    const U64 vertexIoBytes = vertex ? (static_cast<U64>(GpuMetalMsl::VERTEX_IO_HEADER) + request.vertexIo[0] + request.vertexIo[1]) * 4ull : 0ull;
    const U64 inBytes = vertex ? static_cast<U64>(request.vertexIo[0]) * request.vertexIo[2] * 4ull : 0ull;
    const U64 outBytes = vertex ? static_cast<U64>(request.vertexIo[1]) * request.vertexIo[2] * 4ull : 0ull;
    const bool readback = vertex && request.vertexOut != nullptr;
    const U32 writtenImages = WrittenImages(*request.program);
    GpuMetal::DrawRequest draw = {};

    draw.submission = request.submission;
    draw.ordinal = request.ordinal;
    draw.setup = request.setup;
    draw.program = request.program;
    draw.programKey = request.programKey;
    draw.merged = request.merged;
    draw.uboCount = request.uboCount;

    for (U32 slot = 0; slot < request.uboCount && slot < Ir3Msl::UBO_SLOTS; ++slot)
    {
        draw.uboAddress[slot] = request.uboAddress[slot];
        draw.uboSize[slot] = request.uboSize[slot];
    }

    // One retry for running out of space and one for a flush that BindImage needed.
    for (U32 attempt = 0; attempt < 3u; ++attempt)
    {
        static GpuMetalMsl::FragmentInterface face;
        static GpuMetalMsl::ImageEntry images[GpuMetalMsl::IMAGE_SLOTS];
        static GpuMetalMsl::VertexFetch fetch;
        static TextureBindings textures;
        const U64 startEpoch = epoch;

        exhausted = false;
        face = {};
        std::memset(images, 0, sizeof(images));

        bool bound = BindTextures(space, draw, face, textures);

        if (bound && textures.readsGmem) return RefuseDraw("compute texture read from gmem", 0u);

        bound = bound && ((AllNative(request.program, 0u, face) && !program->preambleSamples) || MapLayouts(space, textures)) && BindUbos(space, draw, face);

        for (U32 slot = 0; bound && slot < request.imageCount && slot < GpuMetalMsl::IMAGE_SLOTS; ++slot)
        {
            bound = BindImage(space, request.imageDescriptors[slot], ((writtenImages >> slot) & 1u) != 0u, images[slot]);
        }

        if (bound && gpuFetch)
        {
            fetch = *request.vertexFetch;
            bound = MapFetch(space, fetch);
        }

        if (!bound && !exhausted) return false;

        // A submit in between threw away the page tables written so far.
        if (bound && epoch != startEpoch) continue;

        const U32 constDwords = std::min(std::max(request.constDwords, 1u), GpuExec::CONST_DWORDS);
        const U64 constBytes = static_cast<U64>(constDwords) * 4ull;
        const U32 fullCount = request.program->fullComponents == 0u ? 1u : request.program->fullComponents;
        U32 params[Ir3Msl::PARAM_WORDS] = { constDwords, 1u, request.booleanMask, fullCount, request.merged ? 1u : 0u, 0u };
        std::copy(std::begin(request.setup->sharedConsts), std::end(request.setup->sharedConsts), params + Ir3Msl::PARAM_SHARED_CONSTS);
        U64 constsOffset = 0u;
        U64 paramsOffset = 0u;
        U64 prepassParamsOffset = 0u;
        U64 faceOffset = 0u;
        U64 imagesOffset = 0u;
        U64 vertexIoOffset = 0u;
        U64 fetchOffset = 0u;
        Slice input = {};
        Slice output = {};
        Slice staging = {};
        Slice result = {};

        bound = bound && UploadData(request.consts, constBytes, STORAGE_ALIGNMENT, constsOffset) &&
                UploadData(params, sizeof(params), STORAGE_ALIGNMENT, prepassParamsOffset);
        params[Ir3Msl::PARAM_SKIP_PREAMBLE] = program->hasPreamble ? 1u : 0u;
        bound = bound && UploadData(params, sizeof(params), STORAGE_ALIGNMENT, paramsOffset) && UploadData(&face, sizeof(face), STORAGE_ALIGNMENT, faceOffset) &&
                UploadData(images, sizeof(images), STORAGE_ALIGNMENT, imagesOffset) &&
                (!vertex || UploadData(request.vertexIo, vertexIoBytes, STORAGE_ALIGNMENT, vertexIoOffset)) &&
                (!gpuFetch || UploadData(&fetch, sizeof(fetch), STORAGE_ALIGNMENT, fetchOffset));

        if (!bound)
        {
            Continue();
            continue;
        }

        if (vertex && (!ArenaAllocate(deviceArena, outBytes, STORAGE_ALIGNMENT, output) || (readback && !ArenaAllocate(readbackArena, outBytes, 16u, result))))
        {
            return RefuseDraw("vertex buffers", outBytes);
        }

        if (vertex && !gpuFetch)
        {
            if (!ArenaAllocate(deviceArena, inBytes, STORAGE_ALIGNMENT, input) || !ArenaAllocate(stagingArena, inBytes, 16u, staging))
            {
                return RefuseDraw("vertex buffers", inBytes);
            }

            if (inBytes != 0u)
            {
                const VkBufferCopy region = { staging.offset, input.offset, inBytes };

                std::memcpy(staging.mapped, request.vertexIn, inBytes);
                vkCmdCopyBuffer(BeginOperation(Work::Compute), staging.buffer, input.buffer, 1u, &region);
            }
        }

        if (program->hasPreamble && !EncodePrepass(*program, constsOffset, constBytes, prepassParamsOffset, faceOffset)) return RefuseDraw("descriptor sets", 0u);

        const VkCommandBuffer commands = BeginOperation(Work::Compute);
        Binding bindings[8] = {
            { GpuVulkanGlsl::BINDING_PARAMS, UploadSlice(paramsOffset, sizeof(params)) },
            { GpuVulkanGlsl::BINDING_PAGES, PagesSlice() },
            { GpuVulkanGlsl::BINDING_CONSTS, UploadSlice(constsOffset, constBytes) },
            { GpuVulkanGlsl::BINDING_FACE, UploadSlice(faceOffset, sizeof(face)) },
            { GpuVulkanGlsl::BINDING_IMAGES, UploadSlice(imagesOffset, sizeof(images)) },
        };
        U32 bindingCount = 5u;

        if (vertex)
        {
            bindings[bindingCount++] = { GpuVulkanGlsl::BINDING_VERTEX_IN, gpuFetch ? UploadSlice(fetchOffset, sizeof(fetch)) : input };
            bindings[bindingCount++] = { GpuVulkanGlsl::BINDING_VERTEX_OUT, output };
            bindings[bindingCount++] = { GpuVulkanGlsl::BINDING_VERTEX_IO, UploadSlice(vertexIoOffset, vertexIoBytes) };
        }

        vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, program->pipeline.handle);

        if (BindSet(VK_PIPELINE_BIND_POINT_COMPUTE, bindings, bindingCount, textures.textures, textures.samplers) == VK_NULL_HANDLE)
        {
            return RefuseDraw("descriptor sets", 0u);
        }

        vkCmdDispatch(commands, request.groups[0], request.groups[1], request.groups[2]);
        ++counters.dispatches;
        counters.encodeNanos += HostNanos() - started;

        if (vertex) ++counters.vertexDispatches;
        if (vertex && !readback) lastVertexOutput = output;
        if (!readback) return true;

        const VkBufferCopy region = { output.offset, result.offset, output.size };

        vkCmdCopyBuffer(BeginOperation(Work::Compute), output.buffer, result.buffer, 1u, &region);
        GpuMetal::Flush();

        if (deviceLost) return false;

        std::memcpy(request.vertexOut, result.mapped, outBytes);

        return true;
    }

    exhausted = false;

    return RefuseDraw("dispatch did not fit into one command buffer", 0u);
}

bool GpuMetal::GeometrySupported()
{
    return Prepare() && setupPipeline != VK_NULL_HANDLE;
}

static bool AllocateGeometry(U64 bytes, GeometryChunk*& chunk, U64& offset)
{
    chunk = nullptr;

    for (GeometryChunk& candidate : geometryChunks)
    {
        if (candidate.live == 0u && candidate.used != 0u && Reusable(candidate.ticket)) candidate.used = 0u;
        if (chunk == nullptr && candidate.used + bytes <= candidate.buffer.size) chunk = &candidate;
    }

    if (chunk == nullptr)
    {
        for (auto entry = geometryChunks.begin(); entry != geometryChunks.end();)
        {
            if (entry->used != 0u || (entry->buffer.size <= GEOMETRY_CHUNK_BYTES && geometryChunks.size() < 3u))
            {
                ++entry;
                continue;
            }

            DestroyBuffer(entry->buffer);
            entry = geometryChunks.erase(entry);
        }

        GeometryChunk fresh = {};

        if (!CreateBuffer(std::max(GEOMETRY_CHUNK_BYTES, bytes), MemoryKind::Buffer, fresh.buffer)) return false;

        geometryChunks.push_back(fresh);
        chunk = &geometryChunks.back();
    }

    offset = chunk->used;
    chunk->used += bytes;
    chunk->ticket = CurrentTicket();
    ++chunk->live;

    return true;
}

static Slice GeometrySlice(const GeometryChunk& chunk, U64 offset, U64 bytes)
{
    return Slice{ chunk.buffer.handle, offset, bytes, chunk.buffer.address + offset, nullptr };
}

bool GpuMetal::BuildGeometry(const GpuMemory::Space& space, const GpuMetal::GeometryRequest& request)
{
    if (!GpuMetal::GeometrySupported() || request.table == nullptr) return false;
    if (request.slots == nullptr && request.params.identitySlots == 0u) return false;

    const GpuMetalMsl::SetupParams& params = request.params;
    const U64 primitives = static_cast<U64>(params.primitives) * params.instances;
    const U64 slots = primitives * GpuMetalMsl::SETUP_SLOTS_PER_PRIMITIVE;
    const U64 groups = (primitives + GpuMetalMsl::SETUP_GROUP - 1u) / GpuMetalMsl::SETUP_GROUP;
    const U64 slotBytes = request.slots != nullptr ? request.slotCount * 4ull : 0ull;
    const U64 planeBytes = AlignUp(std::max<U64>(slots * params.planeStride * 4ull, 16ull), STORAGE_ALIGNMENT);
    const U64 cornerBytes = AlignUp(slots * 48ull, STORAGE_ALIGNMENT);
    const U64 entryBytes = AlignUp(slots * GpuMetalMsl::TRIANGLE_ENTRY_WORDS * 4ull, STORAGE_ALIGNMENT);
    const U64 bytes = planeBytes + cornerBytes + entryBytes;

    if (primitives == 0u || slots * 3u > 0xFFFFFFFFull || groups > vk.properties.limits.maxComputeWorkGroupCount[0]) return false;
    if (bytes > GeometryBudget() || planeBytes > vk.properties.limits.maxStorageBufferRange) return RefuseDraw("geometry buffers", bytes);

    // The vertex dispatch and the setup kernel have to land in the same command buffer; make room for both up front.
    if (uploadUsed > GpuMetal::UPLOAD_BYTES / 2u) Continue();

    lastVertexOutput = {};

    if (!GpuMetal::Dispatch(space, request.vertex) || lastVertexOutput.buffer == VK_NULL_HANDLE) return false;

    const Slice outputs = lastVertexOutput;
    U64 paramsOffset = 0u;
    U64 tableOffset = 0u;
    U64 slotsOffset = 0u;
    U64 offset = 0u;
    GpuGeometry geometry = {};

    lastVertexOutput = {};

    if (!UploadData(&params, sizeof(params), STORAGE_ALIGNMENT, paramsOffset) ||
        !UploadData(request.table, sizeof(GpuMetalMsl::SetupTable), STORAGE_ALIGNMENT, tableOffset) ||
        !UploadData(request.slots, slotBytes, STORAGE_ALIGNMENT, slotsOffset))
    {
        exhausted = false;

        return RefuseDraw("geometry tables", slotBytes);
    }

    if (!AllocateGeometry(bytes, geometry.chunk, offset)) return RefuseDraw("geometry buffers", bytes);

    geometry.slices.planes = GeometrySlice(*geometry.chunk, offset, planeBytes);
    geometry.slices.corners = GeometrySlice(*geometry.chunk, offset + planeBytes, cornerBytes);
    geometry.slices.entries = GeometrySlice(*geometry.chunk, offset + planeBytes + cornerBytes, entryBytes);
    geometry.triangles = static_cast<U32>(slots);
    geometry.bytes = bytes;

    const VkCommandBuffer commands = BeginOperation(Work::Compute);
    const Binding bindings[7] = {
        { GpuVulkanGlsl::BINDING_PARAMS, UploadSlice(paramsOffset, sizeof(params)) },
        { GpuVulkanGlsl::BINDING_VERTEX_OUT, outputs },
        { GpuVulkanGlsl::BINDING_PLANES, geometry.slices.planes },
        { GpuVulkanGlsl::BINDING_CORNERS, geometry.slices.corners },
        { GpuVulkanGlsl::BINDING_TRIANGLES, geometry.slices.entries },
        { GpuVulkanGlsl::BINDING_SETUP_SLOTS, UploadSlice(slotsOffset, slotBytes) },
        { GpuVulkanGlsl::BINDING_SETUP_TABLE, UploadSlice(tableOffset, sizeof(GpuMetalMsl::SetupTable)) },
    };

    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, setupPipeline);

    if (BindSet(VK_PIPELINE_BIND_POINT_COMPUTE, bindings, 7u, nullptr, nullptr) == VK_NULL_HANDLE)
    {
        --geometry.chunk->live;

        return RefuseDraw("descriptor sets", 0u);
    }

    vkCmdDispatch(commands, static_cast<U32>(groups), 1u, 1u);
    GpuMetal::ReleaseGeometry(request.key);
    gpuGeometries[request.key] = geometry;
    gpuGeometryBytes += geometry.bytes;
    ++counters.geometryBuilds;
    counters.geometryTriangles += primitives;

    return true;
}

bool GpuMetal::HasGeometry(U64 key)
{
    return gpuGeometries.find(key) != gpuGeometries.end();
}

Types::U64 GpuMetal::GeometryBytes()
{
    // GpuDraw keeps geometry for reuse by later bins while this stays below its own limit, which is sized for unified memory.
    if (gpuGeometryBytes >= GeometryBudget()) return std::max(gpuGeometryBytes, GpuDraw::GPU_GEOMETRY_CACHE_BYTES);

    return gpuGeometryBytes;
}

Types::U64 GpuMetal::NativeTextureBytes()
{
    return nativeBytes.load(std::memory_order_relaxed);
}

Types::U64 GpuMetal::DecodedTextureBytes()
{
    return decodedBytes.load(std::memory_order_relaxed);
}

void GpuMetal::ReleaseGeometry(U64 key)
{
    const auto found = gpuGeometries.find(key);

    if (found == gpuGeometries.end()) return;

    --found->second.chunk->live;
    gpuGeometryBytes -= found->second.bytes;
    gpuGeometries.erase(found);
}

void GpuMetal::ReleaseAllGeometry()
{
    for (auto& entry : gpuGeometries) --entry.second.chunk->live;

    gpuGeometries.clear();
    gpuGeometryBytes = 0u;
}

// ---------------------------------------------------------------------------------------------------------------------------
// Submission and completion
// ---------------------------------------------------------------------------------------------------------------------------

struct Completion
{
    U64 ticket;
    U64 committedNanos;
    VkQueryPool queries;
    Buffer stamps;
    std::vector<Work> marks;
    std::vector<ReadbackPage> pages;
    std::vector<PageSpan> spans;
    std::vector<DeferredWrite> writes;
    const U8* gmem;
    std::vector<HostStep> hostSteps;
    // The steps are numbered from here on, and use this page table.
    U64 hostBase;
    const U64* hostPages;
};

static constexpr U32 TICKET_TIMINGS = 256u;

static std::deque<Completion> completions;
static std::condition_variable completionQueued;
static std::thread completionThread;
static bool completionStopping;
static bool completionActive;
static GpuMetal::TicketTiming ticketTimings[TICKET_TIMINGS];
static std::mutex ticketTimingMutex;
static U64 statsNanos;

// Counters at the start of the interval the next statistics line covers.
struct StatsBase
{
    U64 commits;
    U64 bins;
    U64 kicks;
    U64 submits;
    U64 readbackBytes;
    U64 uniqueReadbackBytes;
    U64 workNanos[WORK_KINDS];
    U64 scanoutGpuNanos;
};

static StatsBase statsBase;

bool GpuMetal::Completed(U64 ticket)
{
    return ticket == 0u || completedTicket.load(std::memory_order_acquire) >= ticket;
}

void GpuMetal::WaitForTicket(U64 ticket)
{
    if (GpuMetal::Completed(ticket)) return;

    const U64 start = HostNanos();
    std::unique_lock<std::mutex> lock(completionMutex);

    completionChanged.wait(lock, [ticket]() {
        // A rewind must not race the command stream's deferred guest writes, even on GPU loss.
        return GpuMetal::Completed(ticket) || (deviceLost && !completionActive && completions.empty());
    });

    const U64 elapsed = HostNanos() - start;

    counters.waitNanos += elapsed;
    lock.unlock();

    if (elapsed >= SLOW_OPERATION_NANOS * 5u)
    {
        LOG_INFO(Log::Category::Device, "gpu vulkan: waited %.2f ms for ticket %llu", static_cast<double>(elapsed) / 1e6,
                 static_cast<unsigned long long>(ticket));
    }
}

void GpuMetal::SetCompletionNotifier(void (*notifier)())
{
    completionNotifier.store(notifier, std::memory_order_release);
}

bool GpuMetal::Timing(U64 ticket, GpuMetal::TicketTiming& timing)
{
    std::lock_guard<std::mutex> lock(ticketTimingMutex);

    timing = ticketTimings[ticket % TICKET_TIMINGS];

    return ticket != 0u && timing.ticket == ticket;
}

// `host` may be anywhere in the claimed page.
static void DeliverWrite(const DeferredWrite& write)
{
    const U64 within = reinterpret_cast<U64>(write.host) & GpuMemory::PAGE_OFFSET_MASK;

    GpuMemory::WriteClaimed(write.claim, write.host - within, within, write.data, write.bytes);
}

// Threads that share the pages of one completion with the completion thread. The guest's fence waits for all of a frame's 10 to 17 MB, and
// so does the command stream when every command buffer is in flight.
static constexpr U32 DELIVERY_HELPERS = 2u;
static constexpr std::size_t SHARED_DELIVERY_PAGES = 256u; // fewer are not worth waking anybody for

static std::vector<std::thread> deliveryThreads; // only changes while the completion thread does not run
static std::mutex deliveryMutex; // guards the rest
static std::condition_variable deliveryReady;
static std::condition_variable deliveryDone;
static Completion* deliveryJob;
static U64 deliveryRound;
static U32 deliveryBusy;
static bool deliveryStopping;

// Two addresses may map one page. It always falls to the same thread, so that its spans arrive in their order.
static void DeliverPages(Completion& completion, U32 part, U32 parts)
{
    for (const PageSpan& span : completion.spans)
    {
        const ReadbackPage& page = completion.pages[span.page];

        if (reinterpret_cast<U64>(page.host) / PAGE % parts != part) continue;

        GpuMemory::WriteClaimed(page.claim, page.host, span.begin, page.data + span.begin, static_cast<U64>(span.end - span.begin));
    }

    const std::size_t count = completion.pages.size();

    for (std::size_t index = count * part / parts; index < count * (part + 1u) / parts; ++index)
        completion.pages[index].hash = HashBlock(completion.pages[index].data, PAGE, 0u, HashUse::Readback);
}

static void DeliveryWorker(U32 part)
{
    U64 round = 0u;
    std::unique_lock<std::mutex> lock(deliveryMutex);

    while (true)
    {
        deliveryReady.wait(lock, [&round] { return deliveryStopping || deliveryRound != round; });

        if (deliveryStopping) return;

        round = deliveryRound;

        Completion& completion = *deliveryJob;

        lock.unlock();
        DeliverPages(completion, part, DELIVERY_HELPERS + 1u);
        lock.lock();

        if (--deliveryBusy == 0u) deliveryDone.notify_one();
    }
}

// Returns once every page has arrived.
static void SharePages(Completion& completion)
{
    if (deliveryThreads.empty() || completion.pages.size() < SHARED_DELIVERY_PAGES)
    {
        DeliverPages(completion, 0u, 1u);

        return;
    }

    {
        std::lock_guard<std::mutex> lock(deliveryMutex);

        deliveryJob = &completion;
        deliveryBusy = DELIVERY_HELPERS;
        ++deliveryRound;
    }

    deliveryReady.notify_all();
    DeliverPages(completion, DELIVERY_HELPERS, DELIVERY_HELPERS + 1u);

    std::unique_lock<std::mutex> lock(deliveryMutex);

    deliveryDone.wait(lock, [] { return deliveryBusy == 0u; });
}

// The guest may have unmapped a page or reset the GPU since the work was recorded, so each copy checks its claim.
static void DeliverWrites(Completion& completion)
{
    SharePages(completion);

    // Only now: the command stream's own writes have the fences among them.
    for (const DeferredWrite& write : completion.writes) DeliverWrite(write);

    if (completion.gmem != nullptr)
    {
        std::memcpy(gmemShadow, completion.gmem, gmemBytes);
        std::memcpy(gmemSynced, completion.gmem, gmemBytes);
    }

    if (completion.pages.empty()) return;

    std::lock_guard<std::mutex> lock(readbackMutex);

    for (const ReadbackPage& page : completion.pages) readbackResults.emplace_back(completion.ticket, page);
}

// The time between two timestamps of this device.
static U64 StampNanos(U64 from, U64 to)
{
    return static_cast<U64>(static_cast<double>((to - from) & vk.timestampMask) * vk.timestampPeriod);
}

static void CountWork(Work work, U64 nanos)
{
    workNanos[static_cast<U32>(work)].fetch_add(nanos, std::memory_order_relaxed);
}

static void FinishTicket(Completion& completion)
{
    const U64 ended = HostNanos();
    const U32 stampCount = QUERY_MARKS + static_cast<U32>(completion.marks.size());
    U64 stamps[FRAME_QUERIES] = {};
    U64 duration = 0u;

    if (!deviceLost)
    {
        if (ReadStamps(completion.queries, stampCount, completion.stamps, stamps))
        {
            duration = StampNanos(stamps[0], stamps[1]);
            CountWork(Work::Upload, StampNanos(stamps[0], stamps[QUERY_UPLOADED]));

            for (U32 mark = QUERY_MARKS; mark < stampCount; ++mark)
                CountWork(completion.marks[mark - QUERY_MARKS], StampNanos(stamps[mark], stamps[mark + 1u < stampCount ? mark + 1u : 1u]));
        }

        DeliverWrites(completion);
    }
    else
    {
        // The GPU results are gone, but the command stream's own writes (fences above all) still have to arrive.
        for (const DeferredWrite& write : completion.writes) DeliverWrite(write);
    }

    gpuNanos.fetch_add(duration, std::memory_order_relaxed);
    Longest(longestGpuNanos, duration);

    {
        // GPU timestamps have their own clock; the semaphore wait returns within microseconds of the end, which is close enough.
        std::lock_guard<std::mutex> lock(ticketTimingMutex);

        ticketTimings[completion.ticket % TICKET_TIMINGS] = GpuMetal::TicketTiming{ completion.ticket, completion.committedNanos,
                                                                                    ended - std::min(duration, ended - completion.committedNanos), ended,
                                                                                    HostNanos() };
    }

    {
        std::lock_guard<std::mutex> lock(completionMutex);

        completedTicket.store(completion.ticket, std::memory_order_release);
        completionActive = false;
        completionChanged.notify_all();
    }

    void (*notifier)() = completionNotifier.load(std::memory_order_acquire);

    if (notifier != nullptr) notifier();
}

// Waits for the queue to signal `value`. The time for the whole ticket is limited; past that the device counts as lost.
static bool WaitForQueue(VkSemaphore semaphore, U64 value, U64 ticket, U64 start, U64& elapsed)
{
    VkSemaphoreWaitInfo info = {};

    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
    info.semaphoreCount = 1u;
    info.pSemaphores = &semaphore;
    info.pValues = &value;

    while (!deviceLost)
    {
        const U64 step = std::min(GPU_WAIT_STEP_NANOS, ScanoutRing::FINISH_WAIT_NANOS - elapsed);
        const VkResult result = vkWaitSemaphores(vk.device, &info, step);

        if (result == VK_SUCCESS) return true;

        const U64 waited = HostNanos() - start;
        if (result != VK_TIMEOUT || waited >= ScanoutRing::FINISH_WAIT_NANOS)
        {
            // No scanout watchdog runs on an unwatched phone. Retire this ticket and
            // all queued tickets through FinishTicket's lost-device path, without readback.
            deviceLost = true;
            LOG_ERROR(Log::Category::Device, "gpu vulkan: ticket %llu failed after %.2f s (VkResult %d); disabling GPU",
                      static_cast<unsigned long long>(ticket), static_cast<double>(waited) / 1e9, static_cast<int>(result));
            break;
        }
        if (elapsed == 0u)
        {
            LOG_WARN(Log::Category::Device, "gpu vulkan: ticket %llu has been running for %.2f s", static_cast<unsigned long long>(ticket),
                     static_cast<double>(waited) / 1e9);
        }
        elapsed = waited;
    }

    return false;
}

static void FinishHostStep(U64 step)
{
    VkSemaphoreSignalInfo info = {};

    info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO;
    info.semaphore = hostFinished;
    info.value = step;
    Check(vkSignalSemaphore(vk.device, &info), "vkSignalSemaphore");
}

// The queue stops before each step until this thread has done it. All steps of earlier tickets are done, as this thread did them.
static void RunHostSteps(const Completion& completion, U64 start, U64& elapsed, GpuCpuCopy::Pool* pool)
{
    for (std::size_t index = 0; index < completion.hostSteps.size(); ++index)
    {
        const U64 step = completion.hostBase + index + 1u;

        if (!WaitForQueue(hostReached, step, completion.ticket, start, elapsed))
        {
            // Nobody uses the results any more, but the queue must not wait forever.
            FinishHostStep(completion.hostBase + completion.hostSteps.size());

            return;
        }

        const U64 began = HostNanos();

        for (const HostOperation& operation : completion.hostSteps[index])
        {
            if (operation.fill) GpuCpuCopy::Fill(operation.filling, completion.hostPages, pool);
            else GpuCpuCopy::Copy(operation.copy, completion.hostPages, pool);
        }

        hostCopyNanos.fetch_add(HostNanos() - began, std::memory_order_relaxed);
        hostCopies.fetch_add(completion.hostSteps[index].size(), std::memory_order_relaxed);
        FinishHostStep(step);
    }
}

static void CompletionWorker()
{
    // Its threads end with this one.
    const U32 threads = static_cast<U32>(std::clamp<U64>(EnvironmentNumber(GpuVulkan::COPY_THREADS_ENV, GpuCpuCopy::DefaultThreads()), 1u, GpuCpuCopy::MAX_THREADS));
    const std::unique_ptr<GpuCpuCopy::Pool> pool = vk.hostCopies && threads > 1u ? std::make_unique<GpuCpuCopy::Pool>(threads) : nullptr;

    while (true)
    {
        Completion completion;

        {
            std::unique_lock<std::mutex> lock(completionMutex);

            completionQueued.wait(lock, [] { return completionStopping || !completions.empty(); });

            if (completions.empty()) return;

            completion = std::move(completions.front());
            completions.pop_front();
            completionActive = true;
        }

        const U64 start = HostNanos();
        U64 elapsed = 0u;

        RunHostSteps(completion, start, elapsed, pool.get());
        WaitForQueue(timeline, completion.ticket, completion.ticket, start, elapsed);
        FinishTicket(completion);
    }
}

// Copies the pages written by this command buffer into host memory, whole pages at a time so that their hash can be taken there.
static void EncodeReadback(Completion& completion)
{
    std::vector<CopyGroup> copies;
    const bool gmem = gmemDownload && gmemBuffer.handle != VK_NULL_HANDLE && gmemDirty;

    if (gmem)
    {
        Slice slice = {};

        for (auto& entry : gmemImages) StoreRaster(entry.second);

        if (ArenaAllocate(readbackArena, gmemBytes, PAGE, slice))
        {
            AddCopy(copies, gmemBuffer.handle, 0u, slice.buffer, slice.offset, gmemBytes);
            completion.gmem = slice.mapped;
            gmemDirty = false;
            ++gmemDownloads;
        }
        else
        {
            Refuse("no readback memory for GMEM");
        }
    }

    constexpr std::size_t RUN = 256u;
    // 0 is a page that was never read back.
    const U64 commit = Mdss::CommitCount() + 1u;

    {
        // Pages from before a NextBin still name the command buffer that wrote them; this one delivers them.
        std::lock_guard<std::mutex> lock(mirrorMutex);

        for (const ReadbackPage& page : writtenPages) page.mirror->writeTicket = CurrentTicket();
    }

    for (std::size_t first = 0; first < writtenPages.size(); first += RUN)
    {
        const std::size_t count = std::min(RUN, writtenPages.size() - first);
        Slice slice = {};

        if (!ArenaAllocate(readbackArena, count * PAGE, PAGE, slice))
        {
            Refuse("no readback memory; GPU writes are lost");

            std::lock_guard<std::mutex> lock(mirrorMutex);

            // Drop these pages: their spans must not be copied from nowhere.
            for (std::size_t index = first; index < writtenPages.size(); ++index)
            {
                Mirror& mirror = *writtenPages[index].mirror;

                mirror.writeMask = 0u;
                mirror.writeTicket = 0u;
                mirror.known = false;
                // A page mapped twice may be among the copies recorded above, so nothing may be written over it yet.
                mirror.uploadTicket = CurrentTicket();
            }

            std::erase_if(writtenSpans, [first](const PageSpan& span) { return span.page >= first; });
            writtenPages.resize(first);

            break;
        }

        for (std::size_t index = 0; index < count; ++index)
        {
            ReadbackPage& page = writtenPages[first + index];

            page.data = slice.mapped + index * PAGE;
            page.version = page.mirror->version;
            if (page.mirror->readbackCommit != commit) uniqueReadbackBytes += PAGE;
            page.mirror->readbackCommit = commit;
            AddCopy(copies, page.mirror->buffer, page.mirror->offset, slice.buffer, slice.offset + index * PAGE, PAGE);
        }

        readbackBytes += count * PAGE;
    }

    if (!copies.empty()) RecordCopies(BeginOperation(Work::Readback), copies);

    completion.pages.swap(writtenPages);
    completion.spans.swap(writtenSpans);
    writtenPages.clear();
    writtenSpans.clear();
    ++writtenBatch;
}

static U64 StatsInterval()
{
    static const U64 seconds = std::clamp<U64>(EnvironmentNumber(GpuVulkan::STATS_SECONDS_ENV, 30u), 1u, 3600u);

    return seconds * 1000000000ull;
}

static StatsBase CurrentStats()
{
    StatsBase now = {};

    now.commits = Mdss::CommitCount();
    now.bins = GpuExec::Totals().bins;
    now.kicks = counters.kicks;
    now.submits = counters.flushes;
    now.readbackBytes = readbackBytes;
    now.uniqueReadbackBytes = uniqueReadbackBytes;
    now.scanoutGpuNanos = scanoutGpuNanos.load(std::memory_order_relaxed);

    for (U32 kind = 0; kind < WORK_KINDS; ++kind) now.workNanos[kind] = workNanos[kind].load(std::memory_order_relaxed);

    return now;
}

// Averages for one display commit since the last line.
static void LogHashes();

static std::string FrameLine()
{
    const StatsBase now = CurrentStats();
    const U64 commits = now.commits > statsBase.commits ? now.commits - statsBase.commits : 0u;
    const double each = 1.0 / static_cast<double>(std::max<U64>(commits, 1u));
    const auto share = [each](U64 to, U64 from) { return static_cast<double>(to >= from ? to - from : to) * each; };
    const auto work = [&](Work kind) { return share(now.workNanos[static_cast<U32>(kind)], statsBase.workNanos[static_cast<U32>(kind)]) / 1e6; };
    char text[512];
    char timing[160] = "not measured, the driver has no timestamps";

    if (vk.timestampMask != 0u)
        std::snprintf(timing, sizeof(timing), "draw=%.2f compute=%.2f copy=%.2f readback=%.2f upload=%.2f scanout=%.2f", work(Work::Draw),
                      work(Work::Compute), work(Work::Copy), work(Work::Readback), work(Work::Upload),
                      share(now.scanoutGpuNanos, statsBase.scanoutGpuNanos) / 1e6);

    std::snprintf(text, sizeof(text),
                  "per frame of %llu: bins=%.1f kicks=%.1f submits=%.1f readback_mb=%.2f unique_readback_mb=%.2f gpu ms: %s",
                  static_cast<unsigned long long>(commits), share(now.bins, statsBase.bins), share(now.kicks, statsBase.kicks),
                  share(now.submits, statsBase.submits), share(now.readbackBytes, statsBase.readbackBytes) / static_cast<double>(MIB),
                  share(now.uniqueReadbackBytes, statsBase.uniqueReadbackBytes) / static_cast<double>(MIB), timing);

    return text;
}

static U64 Commit(Completion& completion)
{
    const U64 ticket = CurrentTicket();

    completion.ticket = ticket;
    completion.queries = frame->queries;
    completion.stamps = frame->stamps;
    completion.marks = frame->marks;
    ClosePass();
    FullBarrier(frame->main, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);

    if (frame->queries != VK_NULL_HANDLE)
    {
        vkCmdWriteTimestamp2(frame->main, ALL_STAGES, frame->queries, 1u);
        CopyStamps(frame->main, frame->queries, QUERY_MARKS + static_cast<U32>(frame->marks.size()), frame->stamps);
    }

    if (uploadUsed != 0u && !vk.unified)
    {
        const VkBufferCopy region = { 0u, 0u, AlignUp(uploadUsed, 4u) };

        vkCmdCopyBuffer(frame->prelude, uploadRing[uploadSlot].handle, uploadDevice.handle, 1u, &region);
    }

    RecordCopies(frame->prelude, preludeCopies);
    preludeCopies.clear();
    FullBarrier(frame->prelude, ALL_STAGES, ALL_ACCESS);

    if (frame->queries != VK_NULL_HANDLE) vkCmdWriteTimestamp2(frame->prelude, ALL_STAGES, frame->queries, QUERY_UPLOADED);

    bool recorded = Check(vkEndCommandBuffer(frame->prelude), "vkEndCommandBuffer") && frame->recorded;

    recorded = Check(vkEndCommandBuffer(frame->main), "vkEndCommandBuffer") && recorded;

    // One batch for each segment. All of them are queued now, so this command buffer keeps its place before later submissions.
    const std::size_t steps = frame->hostSteps.size();
    std::vector<VkCommandBufferSubmitInfo> buffers(steps + 2u);
    std::vector<VkSemaphoreSubmitInfo> waits(steps + 1u);
    std::vector<VkSemaphoreSubmitInfo> signals(steps + 1u);
    std::vector<VkSubmitInfo2> submits(steps + 1u);

    for (std::size_t index = 0; index < buffers.size(); ++index)
    {
        buffers[index].sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
        buffers[index].commandBuffer = index == 0u ? frame->prelude : frame->segments[index - 1u];
    }

    for (std::size_t index = 0; index <= steps; ++index)
    {
        waits[index].sType = signals[index].sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO;
        waits[index].semaphore = hostFinished;
        waits[index].value = hostStepCount + index;
        waits[index].stageMask = ALL_STAGES;
        signals[index].semaphore = index < steps ? hostReached : timeline;
        signals[index].value = index < steps ? hostStepCount + index + 1u : ticket;
        signals[index].stageMask = ALL_STAGES;
        submits[index].sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
        submits[index].waitSemaphoreInfoCount = index == 0u ? 0u : 1u;
        submits[index].pWaitSemaphoreInfos = &waits[index];
        submits[index].commandBufferInfoCount = index == 0u ? 2u : 1u;
        submits[index].pCommandBufferInfos = &buffers[index == 0u ? 0u : index + 1u];
        submits[index].signalSemaphoreInfoCount = 1u;
        submits[index].pSignalSemaphoreInfos = &signals[index];
    }

    completion.hostSteps.swap(frame->hostSteps);
    completion.hostBase = hostStepCount;
    completion.hostPages = reinterpret_cast<const U64*>(uploadRing[uploadSlot].mapped);
    hostStepCount += steps;
    completion.committedNanos = HostNanos();

    {
        std::lock_guard<std::mutex> lock(queueMutex);

        // A failed submit would leave the timeline short of its value forever, so treat it like a lost device.
        if (!deviceLost && (!recorded || !Check(vkQueueSubmit2(vk.queue, static_cast<U32>(submits.size()), submits.data(), VK_NULL_HANDLE), "vkQueueSubmit2")))
            deviceLost = true;
    }

    frame->ticket = ticket;
    frame = nullptr;
    nextTicket = ticket;
    uploadTickets[uploadSlot] = ticket;
    uploadSlot = (uploadSlot + 1u) % GpuMetal::UPLOAD_RING;
    uploadUsed = 0u;
    pageRanges.clear();
    geometryUploads.clear();
    ++epoch;

    {
        std::lock_guard<std::mutex> lock(completionMutex);

        completions.push_back(std::move(completion));
        completionQueued.notify_one();
    }

    return ticket;
}

static bool Outstanding()
{
    if (frame != nullptr || uploadUsed != 0u || !writtenRanges.empty() || !deferredWrites.empty()) return true;

    return std::any_of(staged.begin(), staged.end(), [](const StagedTarget& target) { return target.loaded; });
}

static void Continue()
{
    if (frame == nullptr && uploadUsed == 0u) return;

    EnsureCommandBuffer();
    GpuMetal::Submit();
    CollectReadbacks();
    ++counters.continuations;
}

Types::U64 GpuMetal::Submit()
{
    if (!GpuMetal::Enabled() && frame == nullptr) return GpuMetal::Completed(nextTicket) ? 0u : nextTicket;
    if (!Outstanding() && !(gmemDownload && gmemDirty)) return GpuMetal::Completed(nextTicket) ? 0u : nextTicket;

    EnsureCommandBuffer();
    ClosePass();
    writingBack = true;
    WriteBackAll();
    writingBack = false;

    Completion completion = {};
    InFlight entry = {};

    EncodeReadback(completion);
    entry.ranges.swap(writtenRanges);

    for (const DeferredWrite& write : deferredWrites) entry.ranges.push_back(WrittenRange{ write.iova, write.bytes, 0u });

    for (StagedTarget& target : staged)
    {
        if (target.loaded) entry.ranges.push_back(WrittenRange{ target.address, target.bytes, 0u });

        target.loaded = false;
        target.dirty = false;
    }

    for (const DeferredWrite& write : deferredWrites) submittedWrites.emplace_back(CurrentTicket(), write);

    completion.writes.swap(deferredWrites);
    EvictGmemImages();
    EvictIdle();
    TrimStaged();
    entry.ticket = Commit(completion);

    while (!inflight.empty() && GpuMetal::Completed(inflight.front().ticket)) inflight.pop_front();

    const U64 ticket = entry.ticket;

    inflight.push_back(std::move(entry));
    ++counters.flushes;

    const U64 now = HostNanos();

    if (now - statsNanos >= StatsInterval())
    {
        if (statsNanos != 0u)
        {
            LOG_INFO(Log::Category::Device, "gpu vulkan: %s", GpuVulkan::StatsLine().c_str());
            LOG_INFO(Log::Category::Device, "gpu vulkan: %s", FrameLine().c_str());
            LogHashes();
        }

        statsBase = CurrentStats();
        statsNanos = now;
    }

    return ticket;
}

// The tiles of a render pass resolve into the same surface, so reading it back after each of them would copy it many times over. Fences,
// memory reads and the end of the submission all go through Submit or FlushGuest, which deliver everything put off here.
void GpuVulkan::NextBin()
{
    // Recording is ahead of the GPU, or something needs the full path.
    if (frame == nullptr || gmemDownload || !GpuMetal::Completed(nextTicket)) return;

    ClosePass();
    writingBack = true;
    WriteBackAll();
    writingBack = false;

    for (StagedTarget& target : staged)
    {
        if (target.loaded) RecordWrite(writtenRanges, target.address, target.bytes);

        target.loaded = false;
        target.dirty = false;
    }

    Completion completion = {};

    EvictGmemImages();
    EvictIdle();
    TrimStaged();
    Commit(completion);
    ++counters.kicks;
}

void GpuMetal::Kick()
{
    if (!Outstanding()) return;

    GpuMetal::Submit();
    ++counters.kicks;
}

static void FlushGuest()
{
    const U64 ticket = GpuMetal::Submit();

    GpuMetal::WaitForTicket(ticket != 0u ? ticket : nextTicket);
    inflight.clear();
    CollectReadbacks();
}

// Callers continue on the CPU afterwards and may use the GMEM shadow, so this brings it up to date as well.
void GpuMetal::Flush()
{
    gmemDownload = true;
    FlushGuest();
    gmemDownload = false;
    gmemCheck = gmemShadow != nullptr;
}

bool GpuMetal::Pending()
{
    return Outstanding();
}

static bool Overlaps(const std::vector<WrittenRange>& ranges, U64 iova, U64 bytes)
{
    return std::any_of(ranges.begin(), ranges.end(),
                       [iova, bytes](const WrittenRange& range) { return iova < range.address + range.bytes && range.address < iova + bytes; });
}

static bool WrittenByGpu(U64 iova, U64 bytes)
{
    if (Overlaps(writtenRanges, iova, bytes)) return true;

    return std::any_of(staged.begin(), staged.end(), [iova, bytes](const StagedTarget& target) {
        return target.loaded && iova < target.address + target.bytes && target.address < iova + bytes;
    });
}

static bool PendingGpuWrites(U64 iova, U64 bytes)
{
    if (WrittenByGpu(iova, bytes) || HasDeferredOverlap(iova, bytes)) return true;

    return std::any_of(inflight.begin(), inflight.end(),
                       [iova, bytes](const InFlight& entry) { return !GpuMetal::Completed(entry.ticket) && Overlaps(entry.ranges, iova, bytes); });
}

bool GpuMetal::PendingWrites(U64 iova, U64 bytes)
{
    return PendingGpuWrites(iova, bytes);
}

static void WaitForOverlappingTickets(U64 iova, U64 bytes)
{
    for (auto entry = inflight.rbegin(); entry != inflight.rend(); ++entry)
    {
        if (GpuMetal::Completed(entry->ticket)) break;
        if (!Overlaps(entry->ranges, iova, bytes)) continue;

        GpuMetal::WaitForTicket(entry->ticket);

        break;
    }

    while (!inflight.empty() && GpuMetal::Completed(inflight.front().ticket)) inflight.pop_front();
}

bool GpuMetal::Read(const GpuMemory::Space& space, U64 iova, void* data, U64 bytes)
{
    if (InGmem(iova, bytes)) GpuMetal::Flush();
    else if (WrittenByGpu(iova, bytes)) FlushGuest();

    WaitForOverlappingTickets(iova, bytes);

    if (!GpuMemory::Read(space, iova, data, bytes)) return false;

    U8* out = static_cast<U8*>(data);

    for (const DeferredWrite& write : deferredWrites)
    {
        const U64 first = std::max(iova, write.iova);
        const U64 end = std::min(iova + bytes, write.iova + write.bytes);

        if (first < end) std::memcpy(out + (first - iova), write.data + (first - write.iova), end - first);
    }

    return true;
}

bool GpuMetal::DeferWrite(const GpuMemory::Space& space, U64 iova, const void* data, U64 bytes)
{
    if (!GpuMetal::Enabled() || InGmem(iova, bytes)) return false;

    const bool busy = Outstanding() || !GpuMetal::Completed(nextTicket);

    if (!busy)
    {
        // Nothing to order the write after, so it goes straight to guest memory. GMEM stays in VRAM: whoever renders on the CPU calls Flush.
        // Finished deferred writes must go first, or a mirror would show their old values over this one.
        inflight.clear();
        CollectReadbacks();

        return GpuMemory::Write(space, iova, data, bytes);
    }

    const U8* source = static_cast<const U8*>(data);
    std::vector<DeferredWrite> pieces;

    for (U64 done = 0; done < bytes;)
    {
        const U64 address = iova + done;
        const U64 page = address & ~GpuMemory::PAGE_OFFSET_MASK;
        const U64 within = address - page;
        const U64 chunk = std::min<U64>(std::min<U64>(PAGE - within, bytes - done), DEFERRED_WRITE_BYTES);
        U8* host = space.page(space.opaque, page, true);

        if (host == nullptr) return false;

        DeferredWrite write = {};

        write.host = host + within;
        write.iova = address;
        write.bytes = static_cast<U32>(chunk);
        write.claim = GpuMemory::ClaimPage(space, page);
        std::memcpy(write.data, source + done, chunk);
        pieces.push_back(write);
        done += chunk;
    }

    EnsureCommandBuffer();
    ++gpuWriteGeneration;

    for (const DeferredWrite& write : pieces)
    {
        deferredWrites.push_back(write);
        ++DeferredPages(write.host);
        RecordHistory(write.iova, write.bytes);

        // Later draws of this command buffer must see the write, earlier ones must not.
        const U64 page = reinterpret_cast<U64>(write.host) & ~GpuMemory::PAGE_OFFSET_MASK;
        const auto mirror = mirrors.find(page);

        if (mirror == mirrors.end()) continue;

        // A page with GPU writes under way is not compared with guest RAM before its next use, so that one has to change here as well.
        if (mirror->second.usedEpoch != epoch && mirror->second.writeMask == 0u)
        {
            // No command has used the page yet, but GuestVersion may have compared it already. The next use has to do so again.
            mirror->second.checkedEpoch = 0u;

            continue;
        }

        const U64 within = reinterpret_cast<U64>(write.host) - page;
        Slice staging = {};

        if (!ArenaAllocate(stagingArena, write.bytes, 16u, staging))
        {
            mirror->second.checkedEpoch = 0u;

            continue;
        }

        // Its buffer must not go to another page while this command buffer changes it.
        mirror->second.usedEpoch = epoch;

        const VkBufferCopy region = { staging.offset, mirror->second.offset + within, write.bytes };

        std::memcpy(staging.mapped, write.data, write.bytes);
        vkCmdCopyBuffer(BeginOperation(Work::Upload), staging.buffer, mirror->second.buffer, 1u, &region);

        std::lock_guard<std::mutex> lock(mirrorMutex);

        mirror->second.known = mirror->second.known && mirror->second.writeMask != 0u;
        mirror->second.version = ++mirrorVersions;
    }

    return true;
}

void GpuMetal::ReleaseGuestResources()
{
    // Waits for the scanouts in progress and keeps the next one out until the mirrors are gone.
    std::lock_guard<std::mutex> scanouts(scanoutMutex);

    if (!deviceReady || timeline == VK_NULL_HANDLE) return;

    WaitForScanouts();

    FlushGuest();

    for (auto& entry : nativeTextures) RetireImage(entry.second.image);
    for (auto& entry : decodedTextures) RetireBuffer(entry.second.buffer);
    for (StagedTarget& target : staged) ReleaseStaged(target);
    for (auto& entry : gmemImages) RetireImage(entry.second.image);

    nativeTextures.clear();
    nativeBytes = 0u;
    decodedTextures.clear();
    decodedBytes = 0u;
    staged.clear();
    gmemImages.clear();
    gmemImageBytes = 0u;
    GpuMetal::ReleaseAllGeometry();

    writtenRanges.clear();
    writtenPages.clear();
    writtenSpans.clear();
    writeHistory.clear();
    writeHistoryFloor = 0u;
    inflight.clear();
    deferredWrites.clear();
    submittedWrites.clear();
    std::fill(std::begin(deferredPages), std::end(deferredPages), 0u);
    preludeCopies.clear();
    pageRanges.clear();
    geometryUploads.clear();
    lastVertexOutput = {};

    {
        std::lock_guard<std::mutex> lock(readbackMutex);

        readbackResults.clear();
    }

    {
        std::lock_guard<std::mutex> lock(mirrorMutex);

        mirrors.clear();
        ForgetMirrorSlots();
    }

    freeMirrors.clear();

    for (MirrorChunk& chunk : mirrorChunks) RetireBuffer(chunk.buffer);
    for (GeometryChunk& chunk : geometryChunks) RetireBuffer(chunk.buffer);

    mirrorChunks.clear();
    geometryChunks.clear();
    mirrorBytes = 0u;
    // A timeout is not proof the queue is idle. Leave its allocations to process teardown.
    if (deviceLost) return;
    // Nothing is in flight and no command buffer is open, so everything retired above goes now.
    CollectRetired();
    ArenaRelease(stagingArena);
    ArenaRelease(deviceArena);
    ArenaRelease(readbackArena);

    if (gmemShadow == nullptr) return;

    // Leave VRAM and `synced` agreeing on something, then let the usual comparison clear what differs from the zeroed shadow.
    if (gmemDirty)
    {
        vkCmdFillBuffer(BeginOperation(Work::Copy), gmemBuffer.handle, 0u, VK_WHOLE_SIZE, 0u);
        std::memset(gmemSynced, 0, gmemBytes);
        gmemDirty = false;
        FlushGuest();
    }

    std::memset(gmemShadow, 0, gmemBytes);
    gmemCheck = true;
}

const GpuMetal::Counters& GpuMetal::Totals()
{
    counters.gpuNanos = gpuNanos.load(std::memory_order_relaxed);
    counters.compileNanos = compileNanos.load(std::memory_order_relaxed);

    return counters;
}

void GpuMetal::ResetTotals()
{
    counters = {};
    gpuNanos.store(0u, std::memory_order_relaxed);
    longestGpuNanos.store(0u, std::memory_order_relaxed);
    buildWaitNanos.store(0u, std::memory_order_relaxed);
    longestBuildWaitNanos.store(0u, std::memory_order_relaxed);
    targetCopyBytes.store(0u, std::memory_order_relaxed);
    for (std::atomic<U64>& count : targetUses) count.store(0u, std::memory_order_relaxed);
    compileNanos.store(0u, std::memory_order_relaxed);
    longestBuildNanos.store(0u, std::memory_order_relaxed);
    for (std::atomic<U64>& nanos : stageNanos) nanos.store(0u, std::memory_order_relaxed);
    for (std::atomic<U64>* count : { &glslangRuns, &extendedWaits, &extendedWaitHits, &softwareDraws, &softwareDrawNanos })
        count->store(0u, std::memory_order_relaxed);
    refusalLog = 0u;
    drawRefusalLog = 0u;
    refusalReasons.clear();
}

std::string GpuVulkan::StatsLine()
{
    char text[2048];
    const auto targetUse = [](TargetUse use) { return static_cast<unsigned long long>(targetUses[static_cast<U32>(use)].load(std::memory_order_relaxed)); };
    const auto workMillis = [](Work kind) { return static_cast<double>(workNanos[static_cast<U32>(kind)].load(std::memory_order_relaxed)) / 1e6; };
    const U64 scanouts = scanoutFrames.load();
    const double scanoutAverage = scanouts != 0u ? static_cast<double>(scanoutNanos.load()) / static_cast<double>(scanouts) / 1e6 : 0.0;

    std::snprintf(text, sizeof(text),
                  "gpu_index=%u vram_mb=%llu gpu_wait_ms=%.1f gpu_run_ms=%.1f shaders_cached=%llu spirv_hits=%llu native_mb=%llu decoded_mb=%llu mirror_mb=%llu "
                  "geometry_mb=%llu upload_mb=%llu readback_mb=%llu submits=%llu draws=%llu refused=%llu "
                  "scanout_ok=%llu scanout_fallback=%llu scanout_avg_ms=%.2f scanout_mirror_pages=%llu scanout_upload_pages=%llu "
                  "bins=%llu kicks=%llu unique_readback_mb=%llu gmem_downloads=%llu disk_cache=%u "
                  "draw_ms=%.1f compute_ms=%.1f copy_ms=%.1f readback_ms=%.1f upload_ms=%.1f host_copies=%llu host_copy_ms=%.1f direct_mb=%llu "
                  "rt_direct=%llu rt_unchanged=%llu rt_copied=%llu (off=%llu feedback=%llu extent=%llu buffer=%llu format=%llu) rt_copy_mb=%llu "
                  "longest_submit_ms=%.1f build_wait_ms=%.1f longest_build_wait_ms=%.1f prewarmed=%llu prewarm_hits=%llu prewarm_ms=%.1f",
                  vk.index, static_cast<unsigned long long>(vramBytes.load() / MIB), static_cast<double>(counters.waitNanos) / 1e6,
                  static_cast<double>(gpuNanos.load()) / 1e6, static_cast<unsigned long long>(pipelinesBuilt.load()),
                  static_cast<unsigned long long>(spirvHits.load()), static_cast<unsigned long long>(nativeBytes.load() / MIB),
                  static_cast<unsigned long long>(decodedBytes.load() / MIB), static_cast<unsigned long long>(mirrorBytes / MIB),
                  static_cast<unsigned long long>(gpuGeometryBytes / MIB), static_cast<unsigned long long>(uploadedBytes / MIB),
                  static_cast<unsigned long long>(readbackBytes / MIB), static_cast<unsigned long long>(counters.flushes),
                  static_cast<unsigned long long>(counters.draws), static_cast<unsigned long long>(counters.drawRefusals),
                  static_cast<unsigned long long>(scanouts), static_cast<unsigned long long>(scanoutFallbacks.load()), scanoutAverage,
                  static_cast<unsigned long long>(scanoutMirrorPages.load()), static_cast<unsigned long long>(scanoutUploadPages.load()),
                  static_cast<unsigned long long>(GpuExec::Totals().bins), static_cast<unsigned long long>(counters.kicks),
                  static_cast<unsigned long long>(uniqueReadbackBytes / MIB), static_cast<unsigned long long>(gmemDownloads),
                  pipelineCachePath.empty() ? 0u : 1u, workMillis(Work::Draw), workMillis(Work::Compute), workMillis(Work::Copy),
                  workMillis(Work::Readback), workMillis(Work::Upload), static_cast<unsigned long long>(hostCopies.load()),
                  static_cast<double>(hostCopyNanos.load()) / 1e6, static_cast<unsigned long long>(directPages * PAGE / MIB),
                  targetUse(TargetUse::Direct), targetUse(TargetUse::Unchanged),
                  targetUse(TargetUse::Off) + targetUse(TargetUse::Feedback) + targetUse(TargetUse::Extent) + targetUse(TargetUse::Buffer) +
                      targetUse(TargetUse::Format),
                  targetUse(TargetUse::Off), targetUse(TargetUse::Feedback), targetUse(TargetUse::Extent), targetUse(TargetUse::Buffer),
                  targetUse(TargetUse::Format), static_cast<unsigned long long>(targetCopyBytes.load() / MIB),
                  static_cast<double>(longestGpuNanos.exchange(0u)) / 1e6, static_cast<double>(buildWaitNanos.load()) / 1e6,
                  static_cast<double>(longestBuildWaitNanos.exchange(0u)) / 1e6, static_cast<unsigned long long>(prewarmed.load()),
                  static_cast<unsigned long long>(prewarmHits.load()), static_cast<double>(prewarmNanos.load()) / 1e6);

    return text;
}

// Apart from StatsLine, which has little room left in a line of the log.
static void LogHashes()
{
    const auto megabytes = [](HashUse use) {
        return static_cast<unsigned long long>(hashedBytes[static_cast<U32>(use)].load(std::memory_order_relaxed) / MIB);
    };

    LOG_INFO(Log::Category::Device, "gpu vulkan: hash_check_mb=%llu hash_upload_mb=%llu hash_texture_mb=%llu hash_readback_mb=%llu hash_scanout_mb=%llu "
             "textures_kept=%llu textures_refreshed=%llu", megabytes(HashUse::Check), megabytes(HashUse::Upload), megabytes(HashUse::Texture),
             megabytes(HashUse::Readback), megabytes(HashUse::Scanout), static_cast<unsigned long long>(versionsKept),
             static_cast<unsigned long long>(versionsRefreshed));
}

// Where cold shaders spend their time, and what the draws that needed them did meanwhile. The stages are sums over all compile threads.
static void LogBuilds()
{
    const auto millis = [](Stage stage) { return static_cast<double>(stageNanos[static_cast<U32>(stage)].load(std::memory_order_relaxed)) / 1e6; };
    const auto count = [](const std::atomic<U64>& value) { return static_cast<unsigned long long>(value.load(std::memory_order_relaxed)); };

    LOG_INFO(Log::Category::Device, "gpu vulkan: builds requested=%llu glslang_runs=%llu ir3_ms=%.1f queue_ms=%.1f lookup_ms=%.1f glslang_ms=%.1f "
             "vk_module_ms=%.1f vk_pipe_ms=%.1f disk_ms=%.1f longest_build_ms=%.1f extended_waits=%llu extended_hits=%llu software_draws=%llu "
             "software_est_ms=%.1f", static_cast<unsigned long long>(counters.compiles), count(glslangRuns), millis(Stage::Ir3), millis(Stage::Queue),
             millis(Stage::Lookup), millis(Stage::Glslang), millis(Stage::Module), millis(Stage::Pipeline), millis(Stage::Store),
             static_cast<double>(longestBuildNanos.exchange(0u)) / 1e6, count(extendedWaits), count(extendedWaitHits), count(softwareDraws),
             static_cast<double>(softwareDrawNanos.load(std::memory_order_relaxed)) / 1e6);
}

void GpuMetal::ReportRefusals()
{
    if (deviceReady)
    {
        LOG_INFO(Log::Category::Device, "gpu vulkan: %s", GpuVulkan::StatsLine().c_str());
        LogHashes();
        LogBuilds();
    }

    for (const auto& reason : refusalReasons)
    {
        LOG_INFO(Log::Category::Device, "gpu vulkan: %llu draws left to software: %s", static_cast<unsigned long long>(reason.second), reason.first.c_str());
    }
}

// ---------------------------------------------------------------------------------------------------------------------------
// Start-up and shutdown
// ---------------------------------------------------------------------------------------------------------------------------

static bool Requested()
{
    static const bool requested = [] {
        const char* backend = std::getenv(GpuMetal::BACKEND_ENV);

        return backend == nullptr || std::strcmp(backend, "cpu") != 0;
    }();

    return requested;
}

static void Shutdown()
{
    {
        std::lock_guard<std::mutex> lock(buildMutex);

        buildStopping = true;
        buildReady.notify_all();
        buildDone.notify_all();
        prewarmTurn.notify_all();
    }

    for (std::thread& thread : buildThreads) thread.join();

    buildThreads.clear();
    StopSpirvStores(); // nothing compiles any more

    if (completionThread.joinable())
    {
        {
            std::lock_guard<std::mutex> lock(completionMutex);

            completionStopping = true;
            completionQueued.notify_all();
        }

        completionThread.join();
    }

    {
        std::lock_guard<std::mutex> lock(deliveryMutex);

        deliveryStopping = true;
        deliveryReady.notify_all();
    }

    for (std::thread& thread : deliveryThreads) thread.join();

    deliveryThreads.clear();

    SavePipelineCache();

    if (vk.prewarm)
    {
        std::unique_lock<std::mutex> lock(buildMutex);

        SaveRecipes(lock, 0u);
    }

    {
        // The control thread can still ask for a save; from here on the process is taking the cache apart.
        std::lock_guard<std::mutex> lock(saveMutex);

        pipelineCacheClosed = true;
    }

    std::lock_guard<std::mutex> scanouts(scanoutMutex);
    std::lock_guard<std::mutex> queue(queueMutex);

    scanoutStopping = true;

    // Nobody does host steps any more. If one was still submitted, the queue must not wait for it.
    if (hostFinished != VK_NULL_HANDLE && !deviceLost)
    {
        U64 finished = 0u;

        if (vkGetSemaphoreCounterValue(vk.device, hostFinished, &finished) == VK_SUCCESS && finished < hostStepCount) FinishHostStep(hostStepCount);
    }

    // Destroying the device is left to the process exit; the driver may already be unloading its own threads.
    if (vk.device != VK_NULL_HANDLE && !deviceLost) vkDeviceWaitIdle(vk.device);
}

static bool DeviceReady()
{
    std::call_once(deviceOnce, [] {
        if (!Requested() || !CreateInstance() || !SelectDevice() || !SelectQueueFamily() || !CreateDevice()) return;

        LOG_INFO(Log::Category::Device, "gpu vulkan: device %u is %s, Vulkan %u.%u.%u, driver 0x%x", vk.index, vk.properties.deviceName,
                 VK_API_VERSION_MAJOR(vk.properties.apiVersion), VK_API_VERSION_MINOR(vk.properties.apiVersion),
                 VK_API_VERSION_PATCH(vk.properties.apiVersion), vk.properties.driverVersion);
        if (vk.software)
            LOG_INFO(Log::Category::Device, "gpu vulkan: subgroups of %u", vk.subgroupSize);
        deviceReady = true;
        // Runs before the static destructors of this file and before the driver's own exit handlers.
        std::atexit(Shutdown);
    });

    return deviceReady && !deviceLost;
}

static VkPipeline BuiltinPipeline(const std::string& source, const char* name)
{
    const VkShaderModule module = CreateModule(GpuVulkanGlsl::Stage::Compute, source, name);
    const VkPipeline pipeline = CreateComputePipeline(module);

    if (module != VK_NULL_HANDLE) vkDestroyShaderModule(vk.device, module, nullptr);

    return pipeline;
}

// The CPUs this process's cgroup v2 quota allows, rounded down, or 0 without a quota. hardware_concurrency() ignores it.
static U32 QuotaCpus()
{
    std::FILE* file = std::fopen("/sys/fs/cgroup/cpu.max", "re");

    if (file == nullptr) return 0u;

    unsigned long long quota = 0u, period = 0u;
    const int fields = std::fscanf(file, "%llu %llu", &quota, &period);

    std::fclose(file);

    // An unlimited group reads "max", which matches no number.
    if (fields != 2 || period == 0u) return 0u;

    return static_cast<U32>(std::clamp(quota / period, 1ull, 4096ull));
}

// Builds share the CPU quota with the guest's cores. Going over it makes the kernel pause every thread, so leave the guest half.
static U32 CompileThreads()
{
    const U32 cpus = std::thread::hardware_concurrency();
    // The lower default was chosen on GPU hosts. Lavapipe keeps the one it was measured with.
    U32 threads = vk.software ? std::clamp(cpus / 8u, 2u, 8u) : std::clamp(cpus / 16u, 2u, 4u);
    const U32 quota = QuotaCpus();

    if (quota != 0u) threads = std::min(threads, std::max(quota / 2u, 1u));

    const U64 configured = EnvironmentNumber(GpuVulkan::COMPILE_THREADS_ENV, threads);

    if (configured >= 1u && configured <= MAX_COMPILE_THREADS) return static_cast<U32>(configured);

    LOG_WARN(Log::Category::Device, "gpu vulkan: %s must be 1 to %u, using %u", GpuVulkan::COMPILE_THREADS_ENV, MAX_COMPILE_THREADS, threads);

    return threads;
}

static bool CreateRenderer()
{
    maxInFlight = static_cast<U32>(std::clamp<U64>(EnvironmentNumber(GpuVulkan::IN_FLIGHT_ENV, 2u), 1u, GpuMetal::UPLOAD_RING));
    budgetBytes = std::clamp<U64>(EnvironmentNumber(GpuVulkan::BUDGET_ENV, 1024u), 256u, 65536u) * MIB;
    idleCommits = EnvironmentNumber(GpuVulkan::IDLE_ENV, vk.software ? SOFTWARE_IDLE_COMMITS : 0u);

    if (vk.properties.limits.maxStorageBufferRange < GpuMetal::UPLOAD_BYTES || STORAGE_ALIGNMENT % vk.properties.limits.minStorageBufferOffsetAlignment != 0u)
    {
        LOG_WARN(Log::Category::Device, "gpu vulkan: storage buffer limits are too small");

        return false;
    }

    if (!CreateLayouts() || !CreateFrames()) return false;

    OpenCaches();
    copyPipeline = BuiltinPipeline(GpuVulkanGlsl::CopyKernelSource(), "copy");
    fillPipeline = BuiltinPipeline(GpuVulkanGlsl::FillKernelSource(), "fill");
    setupPipeline = BuiltinPipeline(GpuVulkanGlsl::SetupKernelSource(), "setup");
    vertexModule = NewModule(GpuVulkanGlsl::Stage::Vertex, GpuVulkanGlsl::VertexShaderSource(), "vertex");

    if (copyPipeline == VK_NULL_HANDLE || fillPipeline == VK_NULL_HANDLE || ModuleHandle(*vertexModule) == VK_NULL_HANDLE) return false;

    for (Buffer& ring : uploadRing)
    {
        if (!CreateBuffer(GpuMetal::UPLOAD_BYTES, vk.unified ? MemoryKind::Buffer : MemoryKind::Upload, ring)) return false;
    }

    if (!vk.unified && !CreateBuffer(GpuMetal::UPLOAD_BYTES, MemoryKind::Buffer, uploadDevice)) return false;

    const U32 threads = CompileThreads();

    StartSpirvStores();

    for (U32 index = 0; index < threads; ++index) buildThreads.emplace_back(BuildWorker);

    if (vk.prewarm && !prewarmPath.empty()) buildThreads.emplace_back(PrewarmWorker);

    // The compiler's own tables take several times as long as a shader. On a thread of its own, so that no build waits behind it for a worker.
    buildThreads.emplace_back([] { GpuVulkanGlsl::WarmCompiler(); });

    // The panel's first frame waits for this one. Built then, it can keep a display driver waiting until the driver panics.
    buildThreads.emplace_back([] { GpuVulkan::ScanoutAvailable(); });

    for (U32 part = 0; part < DELIVERY_HELPERS; ++part) deliveryThreads.emplace_back(DeliveryWorker, part);

    completionThread = std::thread(CompletionWorker);
    LOG_INFO(Log::Category::Device, "gpu vulkan: budget %llu MiB, %u command buffers in flight, %u compile threads%s%s",
             static_cast<unsigned long long>(budgetBytes / MIB), maxInFlight, threads, vk.unified ? ", unified memory" : "",
             vk.hostCopies ? ", surface copies on the CPU" : "");

    return true;
}

bool GpuMetal::Enabled()
{
    if (!Requested()) return false;

    static const bool ready = DeviceReady() && CreateRenderer();

    return ready && !deviceLost.load(std::memory_order_relaxed);
}

// ---------------------------------------------------------------------------------------------------------------------------
// HostGpu
// ---------------------------------------------------------------------------------------------------------------------------

static const char* const SCALE_SHADER = R"GLSL(#version 460
layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, set = 0, binding = 0) readonly buffer Source { uint source[]; };
layout(std430, set = 0, binding = 1) writeonly buffer Destination { uint destination[]; };
layout(push_constant) uniform Scale
{
    uint sourceWidth;
    uint sourceHeight;
    uint width;
    uint height;
    float sourceX;
    float sourceY;
    float stepX;
    float stepY;
    uint filterMode;
} scale;

void main()
{
    uvec2 position = gl_GlobalInvocationID.xy;

    if (position.x >= scale.width || position.y >= scale.height) return;

    precise float u = scale.sourceX + (float(position.x) + 0.5f) * scale.stepX - 0.5f;
    precise float v = scale.sourceY + (float(position.y) + 0.5f) * scale.stepY - 0.5f;
    ivec2 limit = ivec2(scale.sourceWidth - 1u, scale.sourceHeight - 1u);
    uint target = position.y * scale.width + position.x;

    if (scale.filterMode == 0u)
    {
        ivec2 point = clamp(ivec2(floor(u + 0.5f), floor(v + 0.5f)), ivec2(0), limit);

        destination[target] = source[uint(point.y) * scale.sourceWidth + uint(point.x)];

        return;
    }

    precise float fx = floor(u);
    precise float fy = floor(v);
    precise float ax = u - fx;
    precise float ay = v - fy;
    precise vec4 rgba = vec4(0.0f);

    for (uint tap = 0u; tap < 4u; ++tap)
    {
        ivec2 point = clamp(ivec2(fx, fy) + ivec2(tap & 1u, tap >> 1u), ivec2(0), limit);
        float weight = ((tap & 1u) != 0u ? ax : 1.0f - ax) * ((tap >> 1u) != 0u ? ay : 1.0f - ay);
        uint texel = source[uint(point.y) * scale.sourceWidth + uint(point.x)];

        rgba += weight * (vec4((uvec4(texel) >> uvec4(0u, 8u, 16u, 24u)) & 255u) / 255.0f);
    }

    uvec4 packed = uvec4(floor(clamp(rgba, 0.0f, 1.0f) * 255.0f + 0.5f));

    destination[target] = packed.x | (packed.y << 8) | (packed.z << 16) | (packed.w << 24);
}
)GLSL";

struct KernelPipeline
{
    VkDescriptorSetLayout setLayout;
    VkPipelineLayout layout;
    VkPipeline pipeline;
};

// A compute kernel with its own command buffer and fence, usable from any thread that holds its owner's mutex.
struct HostKernel : KernelPipeline
{
    VkDescriptorPool descriptorPool;
    VkDescriptorSet set;
    VkCommandPool commandPool;
    VkCommandBuffer commands;
    VkFence fence;
};

struct ScalerState : HostKernel
{
    Buffer staging;
    Buffer input;
    Buffer output;
    Buffer readback;
};

static constexpr U32 HOST_KERNEL_BINDINGS = 3u;

static std::mutex scalerMutex;
static ScalerState scaler;

static bool CreateKernelPipeline(KernelPipeline& kernel, const char* source, const char* name, U32 bindingCount, U32 constantBytes)
{
    if (!DeviceReady()) return false;

    VkDescriptorSetLayoutBinding bindings[HOST_KERNEL_BINDINGS] = {};
    VkDescriptorSetLayoutCreateInfo setInfo = {};
    VkPipelineLayoutCreateInfo layoutInfo = {};
    VkComputePipelineCreateInfo pipelineInfo = {};
    const VkPushConstantRange constants = { VK_SHADER_STAGE_COMPUTE_BIT, 0u, constantBytes };

    for (U32 index = 0; index < bindingCount; ++index)
    {
        bindings[index] = { index, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr };
    }

    setInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    setInfo.bindingCount = bindingCount;
    setInfo.pBindings = bindings;

    if (!Check(vkCreateDescriptorSetLayout(vk.device, &setInfo, nullptr, &kernel.setLayout), "vkCreateDescriptorSetLayout")) return false;

    layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    layoutInfo.setLayoutCount = 1u;
    layoutInfo.pSetLayouts = &kernel.setLayout;
    layoutInfo.pushConstantRangeCount = 1u;
    layoutInfo.pPushConstantRanges = &constants;

    if (!Check(vkCreatePipelineLayout(vk.device, &layoutInfo, nullptr, &kernel.layout), "vkCreatePipelineLayout")) return false;

    const VkShaderModule module = CreateModule(GpuVulkanGlsl::Stage::Compute, source, name);

    if (module == VK_NULL_HANDLE) return false;

    pipelineInfo.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipelineInfo.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipelineInfo.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipelineInfo.stage.module = module;
    pipelineInfo.stage.pName = "main";
    pipelineInfo.layout = kernel.layout;
    pipelineInfo.basePipelineIndex = -1;

    const U64 start = HostNanos();
    const bool built = Check(vkCreateComputePipelines(vk.device, pipelineCache, 1u, &pipelineInfo, nullptr, &kernel.pipeline), "vkCreateComputePipelines");

    vkDestroyShaderModule(vk.device, module, nullptr);

    if (!built) return false;

    pipelinesBuilt.fetch_add(1u);
    LOG_INFO(Log::Category::Device, "gpu vulkan: %s pipeline took %.0f ms", name, static_cast<double>(HostNanos() - start) / 1e6);

    return true;
}

static bool CreateDescriptorSets(const VkDescriptorSetLayout* layouts, U32 count, VkDescriptorPool& pool, VkDescriptorSet* sets)
{
    const VkDescriptorPoolSize poolSize = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, count * HOST_KERNEL_BINDINGS };
    VkDescriptorPoolCreateInfo poolInfo = {};
    VkDescriptorSetAllocateInfo setAllocate = {};

    poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    poolInfo.maxSets = count;
    poolInfo.poolSizeCount = 1u;
    poolInfo.pPoolSizes = &poolSize;

    if (!Check(vkCreateDescriptorPool(vk.device, &poolInfo, nullptr, &pool), "vkCreateDescriptorPool")) return false;

    setAllocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    setAllocate.descriptorPool = pool;
    setAllocate.descriptorSetCount = count;
    setAllocate.pSetLayouts = layouts;

    return Check(vkAllocateDescriptorSets(vk.device, &setAllocate, sets), "vkAllocateDescriptorSets");
}

static bool CreateCommands(VkCommandPool& pool, VkCommandBuffer& commands, VkFence& fence)
{
    VkCommandPoolCreateInfo commandInfo = {};
    VkCommandBufferAllocateInfo commandAllocate = {};
    VkFenceCreateInfo fenceInfo = {};

    commandInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    commandInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    commandInfo.queueFamilyIndex = vk.family;

    if (!Check(vkCreateCommandPool(vk.device, &commandInfo, nullptr, &pool), "vkCreateCommandPool")) return false;

    commandAllocate.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    commandAllocate.commandPool = pool;
    commandAllocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commandAllocate.commandBufferCount = 1u;
    fenceInfo.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

    return Check(vkAllocateCommandBuffers(vk.device, &commandAllocate, &commands), "vkAllocateCommandBuffers") &&
           Check(vkCreateFence(vk.device, &fenceInfo, nullptr, &fence), "vkCreateFence");
}

static bool CreateHostKernel(HostKernel& kernel, const char* source, const char* name, U32 bindingCount, U32 constantBytes)
{
    return CreateKernelPipeline(kernel, source, name, bindingCount, constantBytes) &&
           CreateDescriptorSets(&kernel.setLayout, 1u, kernel.descriptorPool, &kernel.set) &&
           CreateCommands(kernel.commandPool, kernel.commands, kernel.fence);
}

static bool CreateScaler()
{
    return CreateHostKernel(scaler, SCALE_SHADER, "scale", 2u, sizeof(HostGpu::Scale));
}

bool HostGpu::Available()
{
    if (!Requested()) return false;

    static const bool ready = CreateScaler();

    return ready && !deviceLost;
}

static bool Reserve(Buffer& buffer, U64 bytes, MemoryKind kind)
{
    if (buffer.size >= bytes) return true;

    DestroyBuffer(buffer);

    return CreateBuffer(bytes, kind, buffer);
}

bool HostGpu::ScaleRgba(const U8* source, U8* destination, const Scale& scale)
{
    if (!source || !destination || !scale.width || !scale.height || !scale.sourceWidth || !scale.sourceHeight) return false;
    if (scale.width > Surface::MAX_DIMENSION || scale.height > Surface::MAX_DIMENSION) return false;
    if (scale.sourceWidth > Surface::MAX_DIMENSION || scale.sourceHeight > Surface::MAX_DIMENSION) return false;
    if (!std::isfinite(scale.sourceX) || !std::isfinite(scale.sourceY) || !std::isfinite(scale.stepX) || !std::isfinite(scale.stepY)) return false;
    if (!HostGpu::Available()) return false;

    std::lock_guard<std::mutex> lock(scalerMutex);
    const U64 inputBytes = static_cast<U64>(scale.sourceWidth) * scale.sourceHeight * 4u;
    const U64 outputBytes = static_cast<U64>(scale.width) * scale.height * 4u;

    if (inputBytes > vk.properties.limits.maxStorageBufferRange || outputBytes > vk.properties.limits.maxStorageBufferRange) return false;

    if (!Reserve(scaler.staging, inputBytes, MemoryKind::Upload) || !Reserve(scaler.input, inputBytes, MemoryKind::Buffer) ||
        !Reserve(scaler.output, outputBytes, MemoryKind::Buffer) || !Reserve(scaler.readback, outputBytes, MemoryKind::Readback))
    {
        return false;
    }

    const VkDescriptorBufferInfo buffers[2] = { { scaler.input.handle, 0u, inputBytes }, { scaler.output.handle, 0u, outputBytes } };
    VkWriteDescriptorSet writes[2] = {};

    for (U32 index = 0; index < 2u; ++index)
    {
        writes[index].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[index].dstSet = scaler.set;
        writes[index].dstBinding = index;
        writes[index].descriptorCount = 1u;
        writes[index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[index].pBufferInfo = &buffers[index];
    }

    vkUpdateDescriptorSets(vk.device, 2u, writes, 0u, nullptr);
    std::memcpy(scaler.staging.mapped, source, inputBytes);

    VkCommandBufferBeginInfo begin = {};
    const VkBufferCopy upload = { 0u, 0u, inputBytes };
    const VkBufferCopy download = { 0u, 0u, outputBytes };

    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    if (!Check(vkResetCommandPool(vk.device, scaler.commandPool, 0u), "vkResetCommandPool")) return false;
    if (!Check(vkBeginCommandBuffer(scaler.commands, &begin), "vkBeginCommandBuffer")) return false;

    vkCmdCopyBuffer(scaler.commands, scaler.staging.handle, scaler.input.handle, 1u, &upload);
    FullBarrier(scaler.commands, ALL_STAGES, ALL_ACCESS);
    vkCmdBindPipeline(scaler.commands, VK_PIPELINE_BIND_POINT_COMPUTE, scaler.pipeline);
    vkCmdBindDescriptorSets(scaler.commands, VK_PIPELINE_BIND_POINT_COMPUTE, scaler.layout, 0u, 1u, &scaler.set, 0u, nullptr);
    vkCmdPushConstants(scaler.commands, scaler.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(scale), &scale);
    vkCmdDispatch(scaler.commands, (scale.width + 15u) / 16u, (scale.height + 15u) / 16u, 1u);
    FullBarrier(scaler.commands, ALL_STAGES, ALL_ACCESS);
    vkCmdCopyBuffer(scaler.commands, scaler.output.handle, scaler.readback.handle, 1u, &download);
    FullBarrier(scaler.commands, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);

    if (!Check(vkEndCommandBuffer(scaler.commands), "vkEndCommandBuffer")) return false;

    VkCommandBufferSubmitInfo buffer = {};
    VkSubmitInfo2 submit = {};

    buffer.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    buffer.commandBuffer = scaler.commands;
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit.commandBufferInfoCount = 1u;
    submit.pCommandBufferInfos = &buffer;

    {
        std::lock_guard<std::mutex> queueLock(queueMutex);

        if (!Check(vkQueueSubmit2(vk.queue, 1u, &submit, scaler.fence), "vkQueueSubmit2")) return false;
    }

    if (!Check(vkWaitForFences(vk.device, 1u, &scaler.fence, VK_TRUE, ~0ull), "vkWaitForFences")) return false;

    vkResetFences(vk.device, 1u, &scaler.fence);
    std::memcpy(destination, scaler.readback.mapped, outputBytes);

    return true;
}

// ---------------------------------------------------------------------------------------------------------------------------
// Scanout: Scanout::Compose for the layers a phone normally shows, with identical pixels
// ---------------------------------------------------------------------------------------------------------------------------

// UBWC layers are read as plain tiled data, as Surface::ReadPixels does: this emulator never writes compressed blocks, and
// Surface::Open turns down the flag states whose data is not in the tiles.
static const char* const SCANOUT_SHADER = R"GLSL(#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#define LAYER_FILL 1u
#define LAYER_TILED 2u
#define LAYER_OPAQUE 4u
#define LAYER_FLIP_X 8u
#define LAYER_FLIP_Y 16u
#define LAYER_SCALED 32u
#define LAYER_FUSED 64u
#define MIXERS 6

layout(local_size_x = 16, local_size_y = 16) in;
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer Word { uint value; };

struct Layer
{
    uint left;
    uint top;
    uint right;
    uint bottom;
    uint sourceX;
    uint sourceY;
    uint flags;
    uint fill;
    uint pageIndex;
    uint baseOffset;
    uint pitch;
    uint bytesPerPixel;
    uint macrotileStride;
    uint bankMask;
    uint bankShift;
    uint shifts;
    uint widths;
    uint blendOp;
    uint foregroundConstant;
    uint backgroundConstant;
    uint foregroundValue;
    uint backgroundValue;
    uint columnIndex;
    uint rowIndex;
};

layout(std430, set = 0, binding = 0) readonly buffer Scene { uvec4 mixers[MIXERS]; Layer layers[]; } scene;
layout(std430, set = 0, binding = 1) readonly buffer Pages { uint64_t pages[]; };
layout(std430, set = 0, binding = 2) writeonly buffer Destination { uint destination[]; };
layout(push_constant) uniform Frame
{
    uint width;
    uint height;
    uint layerCount;
    uint mixerCount;
} frame;

uvec4 Unpack(uint rgba) { return (uvec4(rgba) >> uvec4(0u, 8u, 16u, 24u)) & 255u; }

// Surface.cpp OffsetOf for 4 bytes per pixel, 16x4 blocks and an 8-channel macrotile.
uint TiledOffset(uint index, uint x, uint y)
{
    uint blockX = x >> 4;
    uint blockY = y >> 2;
    uint inBlock = (x & 1u) | ((y & 1u) << 1) | ((x & 2u) << 1) | ((y & 2u) << 2) | ((x & 12u) << 2);
    uint xorX = (((blockX & 1u) * 7u) ^ (blockX & 6u) ^ ((blockX >> 1) << 3)) << 8;
    uint xorY = ((((blockY & 1u) * 6u) ^ (((blockY >> 1) & 1u) * 3u) ^ (blockY & 4u)) << 8) |
                ((blockY & scene.layers[index].bankMask) << scene.layers[index].bankShift);

    return (blockY >> 2) * scene.layers[index].macrotileStride * 4096u + (xorX ^ xorY) + inBlock * 4u;
}

uint Expand(uint value, uint width)
{
    if (width >= 8u) return value;
    if (width == 1u) return value != 0u ? 255u : 0u;

    uint expanded = value << (8u - width);

    return expanded | (expanded >> width);
}

uvec4 Texel(uint index, uint x, uint y)
{
    uint bytes = scene.layers[index].bytesPerPixel;
    uint offset = scene.layers[index].baseOffset +
                  ((scene.layers[index].flags & LAYER_TILED) != 0u ? TiledOffset(index, x, y) : y * scene.layers[index].pitch + x * bytes);
    uint64_t page = pages[scene.layers[index].pageIndex + (offset >> 12)];
    uint texel = Word(page + uint64_t(offset & 0xFFCu)).value;

    if (bytes == 2u) texel = (texel >> ((offset & 2u) * 8u)) & 0xFFFFu;

    uvec4 shifts = Unpack(scene.layers[index].shifts);
    uvec4 widths = Unpack(scene.layers[index].widths);
    uvec4 color = uvec4(0u, 0u, 0u, 255u);

    for (uint channel = 0u; channel < 4u; ++channel)
    {
        uint width = widths[channel];

        if (width != 0u) color[channel] = Expand((texel >> shifts[channel]) & ((1u << width) - 1u), width);
    }

    return color;
}

// The CPU scales with floats, whose rounding and fusing Vulkan leaves open. All its values are small multiples of a power of
// two, so 64-bit fixed point computes them exactly, and this rounds as a float does: to 24 significant bits, ties to even.
int64_t RoundToFloat(int64_t number)
{
    uint64_t value = uint64_t(number < int64_t(0) ? -number : number);
    uint high = uint(value >> 32);
    int top = high != 0u ? 32 + findMSB(high) : findMSB(uint(value));

    if (top < 24) return number;

    uint shift = uint(top) - 23u;

    value += (uint64_t(1u) << (shift - 1u)) - uint64_t(1u) + ((value >> shift) & uint64_t(1u));
    value = (value >> shift) << shift;

    return number < int64_t(0) ? -int64_t(value) : int64_t(value);
}

// start + (end - start) * fraction; the result has 24 more fraction bits than `start` and `end`.
int64_t Lerp(int64_t start, int64_t end, uint fraction, bool fused)
{
    int64_t product = RoundToFloat(end - start) * int64_t(fraction);

    return RoundToFloat((start << 24) + (fused ? product : RoundToFloat(product)));
}

// Scanout.cpp's ScaledPixel; a column or row holds the first source coordinate, whether the second differs, and the fraction.
uvec4 ScaledTexel(uint index, uint localX, uint localY)
{
    uint flags = scene.layers[index].flags;
    uint64_t column = pages[scene.layers[index].columnIndex + localX];
    uint64_t row = pages[scene.layers[index].rowIndex + localY];
    uint left = uint(column >> 32);
    uint top = uint(row >> 32);
    uint moveX = uint(column) >> 31;
    uint moveY = uint(row) >> 31;
    uint right = (flags & LAYER_FLIP_X) != 0u ? left - moveX : left + moveX;
    uint bottom = (flags & LAYER_FLIP_Y) != 0u ? top - moveY : top + moveY;
    uint fractionX = uint(column) & 0x7FFFFFFFu;
    uint fractionY = uint(row) & 0x7FFFFFFFu;
    bool fused = (flags & LAYER_FUSED) != 0u;
    uvec4 topLeft = Texel(index, left, top);
    uvec4 topRight = Texel(index, right, top);
    uvec4 bottomLeft = Texel(index, left, bottom);
    uvec4 bottomRight = Texel(index, right, bottom);
    uvec4 color;

    for (uint channel = 0u; channel < 4u; ++channel)
    {
        int64_t upper = Lerp(int64_t(topLeft[channel]), int64_t(topRight[channel]), fractionX, fused);
        int64_t lower = Lerp(int64_t(bottomLeft[channel]), int64_t(bottomRight[channel]), fractionX, fused);

        color[channel] = uint(RoundToFloat(Lerp(upper, lower, fractionY, fused) + (int64_t(1) << 47)) >> 48);
    }

    return color;
}

uvec4 Fetch(uint index, uvec2 position)
{
    uint flags = scene.layers[index].flags;

    if ((flags & LAYER_FILL) != 0u) return Unpack(scene.layers[index].fill);

    uint localX = position.x - scene.layers[index].left;
    uint localY = position.y - scene.layers[index].top;

    if ((flags & LAYER_SCALED) != 0u) return ScaledTexel(index, localX, localY);

    return Texel(index, (flags & LAYER_FLIP_X) != 0u ? scene.layers[index].sourceX - localX : scene.layers[index].sourceX + localX,
                 (flags & LAYER_FLIP_Y) != 0u ? scene.layers[index].sourceY - localY : scene.layers[index].sourceY + localY);
}

uint Alpha(uint operation, uint constant, uint value, uint foreground, uint background)
{
    uint selector = operation & 3u;

    if (selector < 2u) return value;

    uint alpha = selector == 2u ? foreground : background;

    if ((operation & 4u) != 0u) alpha = 255u - alpha;
    if ((operation & 8u) != 0u) alpha = (alpha * constant + 127u) / 255u;
    if ((operation & 16u) != 0u) alpha = 255u - alpha;

    return alpha;
}

bool Inside(uint index, uvec2 position)
{
    return position.x >= scene.layers[index].left && position.x < scene.layers[index].right && position.y >= scene.layers[index].top &&
           position.y < scene.layers[index].bottom;
}

void main()
{
    uvec2 position = gl_GlobalInvocationID.xy;

    if (position.x >= frame.width || position.y >= frame.height) return;

    uvec4 color = uvec4(0u);
    uint first = frame.layerCount;

    // Nothing below the topmost opaque layer shows.
    while (first > 0u && !(Inside(first - 1u, position) && (scene.layers[first - 1u].flags & LAYER_OPAQUE) != 0u)) --first;

    if (first > 0u)
    {
        color = Fetch(first - 1u, position);
    }
    else
    {
        for (uint mixer = 0u; mixer < frame.mixerCount; ++mixer)
        {
            uvec4 area = scene.mixers[mixer];

            if (position.x >= area.x && position.x < area.y && position.y < area.z) color = Unpack(area.w);
        }
    }

    for (uint index = first; index < frame.layerCount; ++index)
    {
        if (!Inside(index, position)) continue;

        uvec4 front = Fetch(index, position);
        uint operation = scene.layers[index].blendOp;
        uint foreground = Alpha(operation, scene.layers[index].foregroundConstant, scene.layers[index].foregroundValue, front.a, color.a);
        uint background = Alpha(operation >> 8, scene.layers[index].backgroundConstant, scene.layers[index].backgroundValue, front.a, color.a);

        color = min((front * foreground + color * background + 127u) / 255u, uvec4(255u));
    }

    destination[position.y * frame.width + position.x] = color.r | (color.g << 8) | (color.b << 16) | 0xFF000000u;
}
)GLSL";

// ShmFbConvertNv12, byte for byte. The chroma plane follows the luma plane without a gap.
static const char* const NV12_SHADER = R"GLSL(#version 460
layout(local_size_x = 8, local_size_y = 8) in;
layout(std430, set = 0, binding = 0) readonly buffer Source { uint source[]; };
layout(std430, set = 0, binding = 1) writeonly buffer Destination { uint destination[]; };
layout(push_constant) uniform Frame
{
    uint width;
    uint height;
    uint outWidth;
    uint outHeight;
} frame;

uvec3 BoxPixel(uint x, uint y)
{
    uint left = x * frame.width;
    uint right = left + frame.width;
    uint top = y * frame.height;
    uint bottom = top + frame.height;
    uint area = frame.width * frame.height;
    uvec3 sums = uvec3(area / 2u);

    for (uint row = top / frame.outHeight; row * frame.outHeight < bottom; ++row)
    {
        uint high = min((row + 1u) * frame.outHeight, bottom) - max(row * frame.outHeight, top);

        for (uint column = left / frame.outWidth; column * frame.outWidth < right; ++column)
        {
            uint wide = min((column + 1u) * frame.outWidth, right) - max(column * frame.outWidth, left);
            uint pixel = source[row * frame.width + column];

            sums += (high * wide) * ((uvec3(pixel) >> uvec3(0u, 8u, 16u)) & 255u);
        }
    }

    return sums / area;
}

void main()
{
    uint x = gl_GlobalInvocationID.x * 4u;
    uint y = gl_GlobalInvocationID.y * 2u;

    if (x >= frame.outWidth || y >= frame.outHeight) return;

    uvec2 luma = uvec2(0u);
    uint chroma = 0u;

    for (uint pair = 0u; pair < 2u; ++pair)
    {
        ivec3 sums = ivec3(0);

        for (uint corner = 0u; corner < 4u; ++corner)
        {
            uint column = pair * 2u + (corner & 1u);
            uint row = corner >> 1;
            uvec3 rgb = BoxPixel(x + column, y + row);

            luma[row] |= ((11966u * rgb.r + 40254u * rgb.g + 4064u * rgb.b + 1081344u) >> 16) << (column * 8u);
            sums += ivec3(rgb);
        }

        chroma |= uint((-6596 * sums.r - 22188 * sums.g + 28784 * sums.b + 33685504) >> 18) << (pair * 16u);
        chroma |= uint((28784 * sums.r - 26145 * sums.g - 2639 * sums.b + 33685504) >> 18) << (pair * 16u + 8u);
    }

    destination[(y * frame.outWidth + x) / 4u] = luma.x;
    destination[((y + 1u) * frame.outWidth + x) / 4u] = luma.y;
    destination[(frame.outHeight * frame.outWidth + y / 2u * frame.outWidth + x) / 4u] = chroma;
}
)GLSL";

static constexpr U32 SCANOUT_FILL = 1u << 0;
static constexpr U32 SCANOUT_TILED = 1u << 1;
static constexpr U32 SCANOUT_OPAQUE = 1u << 2;
static constexpr U32 SCANOUT_FLIP_X = 1u << 3;
static constexpr U32 SCANOUT_FLIP_Y = 1u << 4;
static constexpr U32 SCANOUT_SCALED = 1u << 5;
static constexpr U32 SCANOUT_FUSED = 1u << 6;
static constexpr U32 SCANOUT_GROUP = 16u;
static constexpr U32 SCANOUT_ATTEMPTS = 3u;
static constexpr U64 SCANOUT_SOURCE_LIMIT = 256ull * MIB;
static constexpr U64 SCANOUT_BUFFER_STEP = 4ull * MIB;

static_assert(Smmu::PAGE_BYTES == PAGE);
static_assert(Mdss::MDP_LM_COUNT == 6u, "MIXERS in SCANOUT_SHADER");
static_assert(Surface::A740_BANK_CONFIG.macrotile8Channel, "TiledOffset in SCANOUT_SHADER");

struct ScanoutConstants
{
    U32 width;
    U32 height;
    U32 layerCount;
    U32 mixerCount;
};

struct ScanoutLayer
{
    U32 left;
    U32 top;
    U32 right;
    U32 bottom;
    U32 sourceX;
    U32 sourceY;
    U32 flags;
    U32 fill;
    U32 pageIndex;
    U32 baseOffset;
    U32 pitch;
    U32 bytesPerPixel;
    U32 macrotileStride;
    U32 bankMask;
    U32 bankShift;
    U32 shifts;
    U32 widths;
    U32 blendOp;
    U32 foregroundConstant;
    U32 backgroundConstant;
    U32 foregroundValue;
    U32 backgroundValue;
    U32 columnIndex;
    U32 rowIndex;
};

struct ScanoutScene
{
    U32 mixers[Mdss::MDP_LM_COUNT][4];
    ScanoutLayer layers[Mdss::MAX_LAYERS];
};

struct ScanoutPage
{
    const U8* host;
    U64 hash;
    U64 address;    // In VRAM; 0 when no mirror shows what guest RAM holds.
    U32 entry;
};

// Where a scaled layer samples its source for one output column or row; lives in the page table.
struct ScanoutSample
{
    U32 entry;
    U64 value;
};

// What the next scanout reads; built and submitted under scanoutMutex.
struct ScanoutState
{
    KernelPipeline kernel;
    KernelPipeline nv12Kernel;
    ScanoutConstants constants;
    ScanoutScene scene;
    std::vector<ScanoutPage> pages;
    std::vector<ScanoutSample> samples;
    U32 entryCount;
};

struct Nv12Constants
{
    U32 width;
    U32 height;
    U32 outWidth;
    U32 outHeight;
};

// One picture from its submission until its pixels were used. Belongs to whoever submitted it.
struct ScanoutSlot
{
    VkDescriptorPool descriptorPool;
    VkDescriptorSet sets[2]; // scanout and NV12
    VkCommandPool commandPool;
    VkCommandBuffer commands;
    VkFence fence;
    VkQueryPool queries;
    Buffer stamps;
    // Scene, page table and the pages without a usable mirror, in this order; `source` is its copy in VRAM.
    Buffer staging;
    Buffer source;
    Buffer output;
    Buffer readback;
    Buffer nv12;
    Buffer nv12Readback;
    Mdss::PictureRequest request;
    U64 outputBytes;
    U64 startNanos;
    bool submitted; // Under scanoutMutex: the fence is, or will be, signalled.
    std::atomic<bool> readsMirrors;
};

static constexpr U32 SCANOUT_BLOCKING_SLOT = ScanoutRing::SLOTS;

static ScanoutState scanout;
static ScanoutSlot scanoutSlots[ScanoutRing::SLOTS + 1u];

static bool ScanoutUnsupported(const char* why)
{
    static std::vector<const char*> reported;

    // Under scanoutMutex; the reasons are literals.
    if (std::find(reported.begin(), reported.end(), why) == reported.end())
    {
        reported.push_back(why);
        LOG_INFO(Log::Category::Device, "gpu vulkan: scanout left to the CPU: %s", why);
    }

    return false;
}

static Types::Status ScanoutRead(void* context, U64 address, void* destination, U64 length)
{
    Mdss::ScanoutPageCache& cache = *static_cast<Mdss::ScanoutPageCache*>(context);
    Smmu::Mapping mapping = Smmu::Mapping::Faulted;
    Types::GuestPhys physical = 0u;

    return Mdss::FetchScanoutCached(cache, address, static_cast<U8*>(destination), length, nullptr, mapping, physical) == 0u ? Types::Status::Ok
                                                                                                                             : Types::Status::Unmapped;
}

static Types::Status ScanoutWriteDenied(void*, U64, const void*, U64)
{
    return Types::Status::Unsupported;
}

// Adds page `index` of the surface that starts at `address`.
static bool AddScanoutPage(Mdss::ScanoutPageCache& cache, U64 address, U32 index, Scanout::LayerReport& layerReport)
{
    const U64 page = (address & ~GpuMemory::PAGE_OFFSET_MASK) + static_cast<U64>(index) * PAGE;
    Smmu::Mapping mapping = Smmu::Mapping::Faulted;
    Types::GuestPhys physical = 0u;
    const U8* host = Mdss::MapScanout(&cache, page, PAGE, mapping, physical);

    if (host == nullptr) return ScanoutUnsupported("unreachable source page");

    if (layerReport.physical == 0u)
    {
        layerReport.mapping = mapping;
        layerReport.physical = physical;
    }

    scanout.pages.push_back(ScanoutPage{ host, 0u, 0u, scanout.entryCount + index });

    return true;
}

static bool PlanTiled(const Mdss::Layer& layer, U32 firstRow, U32 lastRow, bool covered, Mdss::ScanoutPageCache& cache, ScanoutLayer& out,
                      Scanout::LayerReport& layerReport)
{
    const Surface::Access access = { ScanoutRead, ScanoutWriteDenied, &cache, nullptr };
    Surface::Desc desc = {};
    Surface::View view = {};

    desc.address = layer.colorAddress;
    desc.flagAddress = layer.metaAddress;
    desc.pitch = layer.colorPitch;
    desc.flagPitch = layer.metaPitch;
    desc.width = layer.srcX + layer.srcWidth;
    desc.height = layer.srcY + layer.srcHeight;
    desc.format = Surface::FMT6_8_8_8_8_UNORM;
    desc.tileMode = Surface::TILE6_3;
    desc.ubwc = true;
    desc.samples = 1u;
    desc.bank = Surface::A740_BANK_CONFIG;
    desc.bank.highestBankBit = 14u + ((layer.fetchConfig >> 18) & 3u);

    if (!Types::IsOk(Surface::Open(desc, access, view))) return ScanoutUnsupported("UBWC flags or layout");

    out.flags |= SCANOUT_TILED;
    out.macrotileStride = view.macrotileStride;
    out.bankMask = view.bankMask;
    out.bankShift = view.bankShift;

    if (covered) return true;

    // A macrotile is 4x4 blocks and exactly one page; the bank swizzle moves whole macrotiles within their row.
    const U32 tileWidth = 4u * view.blockWidth;
    const U32 tileHeight = 4u * view.blockHeight;
    const U32 lastTileY = lastRow / tileHeight;

    if (static_cast<U64>(lastTileY + 1u) * view.macrotileStride * PAGE > SCANOUT_SOURCE_LIMIT) return ScanoutUnsupported("oversized source");

    for (U32 tileY = firstRow / tileHeight; tileY <= lastTileY; ++tileY)
    {
        for (U32 tileX = layer.srcX / tileWidth; tileX <= (desc.width - 1u) / tileWidth; ++tileX)
        {
            const U32 swizzle = static_cast<U32>((((tileY << 2) & view.bankMask) << view.bankShift) / PAGE);

            if (!AddScanoutPage(cache, desc.address, tileY * view.macrotileStride + (tileX ^ swizzle), layerReport)) return false;
        }
    }

    scanout.entryCount += (lastTileY + 1u) * view.macrotileStride;

    return true;
}

static bool PlanLinear(const Mdss::Layer& layer, U32 firstRow, U32 lastRow, bool covered, Mdss::ScanoutPageCache& cache, ScanoutLayer& out,
                       Scanout::LayerReport& layerReport)
{
    const U64 base = layer.colorAddress & GpuMemory::PAGE_OFFSET_MASK;

    if ((layer.colorAddress | layer.colorPitch) % out.bytesPerPixel != 0u) return ScanoutUnsupported("unaligned linear source");
    if (base + (static_cast<U64>(lastRow) + 1u) * layer.colorPitch > SCANOUT_SOURCE_LIMIT) return ScanoutUnsupported("oversized source");

    out.baseOffset = static_cast<U32>(base);

    if (covered) return true;

    U32 next = 0u;

    for (U32 row = firstRow; row <= lastRow; ++row)
    {
        const U64 start = base + static_cast<U64>(row) * layer.colorPitch + static_cast<U64>(layer.srcX) * out.bytesPerPixel;
        const U64 end = start + static_cast<U64>(layer.srcWidth) * out.bytesPerPixel;

        for (U32 page = std::max(next, static_cast<U32>(start / PAGE)); page <= (end - 1u) / PAGE; ++page)
        {
            if (!AddScanoutPage(cache, layer.colorAddress, page, layerReport)) return false;

            next = page + 1u;
        }
    }

    scanout.entryCount += next;

    return true;
}

static U32 PackRgba(U32 red, U32 green, U32 blue, U32 alpha)
{
    return red | (green << 8) | (blue << 16) | (alpha << 24);
}

// The registers hold 12-bit components; Scanout.cpp's BorderPixel and FillPixel.
static U32 PackMixerColor(U32 greenBlue, U32 redAlpha, U32 alpha)
{
    return PackRgba((redAlpha & 0xFFFu) >> 2 & 0xFFu, (greenBlue & 0xFFFu) >> 2 & 0xFFu, ((greenBlue >> 16) & 0xFFFu) >> 2 & 0xFFu, alpha);
}

// Scanout.cpp's ClipLayer, in frame coordinates.
static bool ClipScanoutLayer(const Mdss::Layer& layer, const Mdss::Mixer& mixer, ScanoutLayer& out)
{
    const bool split = layer.kind == Mdss::LayerKind::Pipe && (mixer.opMode & Mdss::LM_OP_MODE_RIGHT_MIXER) != 0u;
    const U64 start = split ? mixer.originX : 0u;
    const U64 origin = split ? 0u : mixer.originX;
    const U64 left = std::max<U64>(layer.outX, start);
    const U64 right = std::min<U64>(static_cast<U64>(layer.outX) + layer.outWidth, start + mixer.width);
    const U64 bottom = std::min<U64>(static_cast<U64>(layer.outY) + layer.outHeight, mixer.height);

    if (left >= right || layer.outY >= bottom) return false;

    out.left = static_cast<U32>(origin + left);
    out.top = layer.outY;
    out.right = static_cast<U32>(origin + right);
    out.bottom = static_cast<U32>(bottom);

    return true;
}

// Whether the compiler fuses the multiply-adds of Scanout.cpp's Interpolate: this is the same expression, built with the same
// flags. `volatile` keeps it from being evaluated at compile time.
static bool HostFusesInterpolation()
{
    volatile U8 leftValue = 255u;
    volatile U8 rightValue = 0u;
    volatile float fractionValue = 0x1.FFFFFEp-1f;
    const U8 left = leftValue;
    const U8 right = rightValue;
    const float fraction = fractionValue;
    const float mixed = left + (right - left) * fraction;

    // Rounding the product first gives 2^-16.
    return mixed == 0x1.FEp-17f;
}

// The coordinate half of Scanout.cpp's ScaledPixel and RotatedPixel for output pixels `first` to `first + count - 1` of one axis.
// The position is a multiple of 2^-24 wherever the fraction is taken, so 24 bits hold the fraction exactly; it can round up to 1.
static U32 PlanSamples(U32 first, U32 count, U32 sourceStart, U32 sourceSize, U32 outputSize, bool flip)
{
    const U32 start = scanout.entryCount;
    const I32 last = static_cast<I32>(sourceSize) - 1;

    for (U32 index = 0; index < count; ++index)
    {
        const float position = (static_cast<float>(first + index) + 0.5f) * static_cast<float>(sourceSize) / static_cast<float>(outputSize) - 0.5f;
        const float whole = std::floor(position);
        const I32 low = std::clamp(static_cast<I32>(whole), 0, last);
        const I32 high = std::clamp(static_cast<I32>(whole) + 1, 0, last);
        const U32 source = sourceStart + static_cast<U32>(flip ? last - low : low);
        const U32 fraction = static_cast<U32>((position - whole) * 0x1p24f);

        scanout.samples.push_back({ start + index, (static_cast<U64>(source) << 32) | (high != low ? 1u << 31 : 0u) | fraction });
    }

    scanout.entryCount += count;

    return start;
}

static bool PlanSource(const Mdss::Layer& layer, U32 originX, bool covered, Mdss::ScanoutPageCache& cache, ScanoutLayer& out,
                       Scanout::LayerReport& layerReport)
{
    Scanout::PixelFormat format;
    U32 shifts[4] = {};
    U32 widths[4] = {};
    U32 offset = 0u;

    Scanout::DescribeFormat(layer.format, layer.unpack, format);

    if (format.yuv) return ScanoutUnsupported("YUV layer");
    if ((layer.format & Scanout::FORMAT_ROTATE_90) != 0u) return ScanoutUnsupported("rotated layer");
    if (format.bytesPerPixel != 2u && format.bytesPerPixel != 4u) return ScanoutUnsupported("24-bit layer");

    // MDSS numbers the components green, blue, red, alpha.
    static constexpr U32 CHANNEL_OF[4] = { 1u, 2u, 0u, 3u };

    for (U32 index = 0; index < format.componentCount; ++index)
    {
        const U32 channel = CHANNEL_OF[format.componentOf[index]];

        shifts[channel] = offset;
        widths[channel] = channel == 3u && !format.alphaEnabled ? 0u : format.widthOf[index];
        offset += format.widthOf[index];
    }

    const bool flipX = (layer.opMode & Scanout::OP_MODE_FLIP_LR) != 0u;
    const bool flipY = (layer.opMode & Scanout::OP_MODE_FLIP_UD) != 0u;
    const bool scaled = layer.srcWidth != layer.outWidth || layer.srcHeight != layer.outHeight;
    const U32 skippedX = out.left - originX - layer.outX;
    const U32 rows = out.bottom - out.top;

    out.sourceX = layer.srcX + (flipX ? layer.srcWidth - 1u - skippedX : skippedX);
    out.sourceY = layer.srcY + (flipY ? layer.srcHeight - 1u : 0u);
    out.flags |= (flipX ? SCANOUT_FLIP_X : 0u) | (flipY ? SCANOUT_FLIP_Y : 0u);

    if (scaled)
    {
        static const bool fused = HostFusesInterpolation();

        out.flags |= SCANOUT_SCALED | (fused ? SCANOUT_FUSED : 0u);
    }

    if (scaled && !covered)
    {
        out.columnIndex = PlanSamples(skippedX, out.right - out.left, layer.srcX, layer.srcWidth, layer.outWidth, flipX);
        out.rowIndex = PlanSamples(0u, rows, layer.srcY, layer.srcHeight, layer.outHeight, flipY);
    }

    out.pageIndex = scanout.entryCount;
    out.pitch = layer.colorPitch;
    out.bytesPerPixel = format.bytesPerPixel;
    out.shifts = PackRgba(shifts[0], shifts[1], shifts[2], shifts[3]);
    out.widths = PackRgba(widths[0], widths[1], widths[2], widths[3]);

    // The CPU reads all of a scaled source, whatever the clip leaves visible, and reports what it cannot reach.
    const U32 firstRow = scaled ? layer.srcY : (flipY ? out.sourceY - (rows - 1u) : out.sourceY);
    const U32 lastRow = firstRow + (scaled ? layer.srcHeight : rows) - 1u;
    const bool tiled = (layer.format >> Scanout::FORMAT_FETCH_SHIFT) == Scanout::FETCH_UBWC;

    return tiled ? PlanTiled(layer, firstRow, lastRow, covered, cache, out, layerReport)
                 : PlanLinear(layer, firstRow, lastRow, covered, cache, out, layerReport);
}

// Fills the scene and the list of guest pages it reads. Anything Scanout::Compose would refuse or patch up is left to it.
static bool PlanScanout(const Mdss::Composition& composition, Scanout::Report& report)
{
    ScanoutLayer planned[Mdss::MAX_LAYERS] = {};
    bool visible[Mdss::MAX_LAYERS] = {};
    Mdss::ScanoutPageCache cache = {};

    if (composition.commitCount == 0u || composition.mixerCount == 0u || composition.mixerCount > Mdss::MDP_LM_COUNT ||
        composition.layerCount > Mdss::MAX_LAYERS || composition.width == 0u || composition.height == 0u ||
        composition.width > Scanout::MAX_WIDTH || composition.height > Scanout::MAX_HEIGHT)
    {
        return ScanoutUnsupported("no usable commit");
    }

    scanout.pages.clear();
    scanout.samples.clear();
    scanout.entryCount = 0u;
    scanout.constants = { composition.width, composition.height, 0u, composition.mixerCount };
    report = {};
    report.width = composition.width;
    report.height = composition.height;
    report.layerCount = composition.layerCount;

    for (U32 index = 0; index < composition.mixerCount; ++index)
    {
        const Mdss::Mixer& mixer = composition.mixers[index];
        U32* const area = scanout.scene.mixers[index];

        area[0] = mixer.originX;
        area[1] = mixer.originX + mixer.width;
        area[2] = mixer.height;
        area[3] = PackMixerColor(mixer.borderColor0, mixer.borderColor1, 0xFFu);
    }

    for (U32 index = 0; index < composition.layerCount; ++index)
    {
        const Mdss::Layer& layer = composition.layers[index];
        ScanoutLayer& out = planned[index];
        Scanout::BlendPlan blend;

        report.layers[index].mapping = Smmu::Mapping::NotAttached;

        if (layer.mixer >= composition.mixerCount) return ScanoutUnsupported("layer without a mixer");
        if (Scanout::CheckLayer(layer) != Scanout::Refusal::None) return ScanoutUnsupported("layer the CPU refuses too");

        visible[index] = ClipScanoutLayer(layer, composition.mixers[layer.mixer], out);

        if (!visible[index]) continue;

        Scanout::PlanBlend(layer.blendOp, layer.foregroundAlpha, layer.backgroundAlpha, layer.stage <= Mdss::BASE_STAGE, blend);
        out.flags = blend.opaque ? SCANOUT_OPAQUE : 0u;
        out.blendOp = layer.blendOp;
        out.foregroundConstant = layer.foregroundAlpha;
        out.backgroundConstant = layer.backgroundAlpha;
        out.foregroundValue = blend.foreground.value;
        out.backgroundValue = blend.background.value;
        report.layers[index].pixelsWritten = (out.right - out.left) * (out.bottom - out.top);
    }

    for (U32 index = 0; index < composition.layerCount; ++index)
    {
        const Mdss::Layer& layer = composition.layers[index];
        const Mdss::Mixer& mixer = composition.mixers[layer.mixer];
        ScanoutLayer& out = planned[index];
        bool covered = false;

        if (!visible[index]) continue;

        for (U32 later = index + 1u; later < composition.layerCount && !covered; ++later)
        {
            const ScanoutLayer& cover = planned[later];

            covered = visible[later] && (cover.flags & SCANOUT_OPAQUE) != 0u && cover.left <= out.left && cover.right >= out.right &&
                      cover.top <= out.top && cover.bottom >= out.bottom;
        }

        if (layer.kind == Mdss::LayerKind::ColorFill)
        {
            out.flags |= SCANOUT_FILL;
            out.fill = PackMixerColor(layer.fillColor0, layer.fillColor1, ((layer.fillColor1 >> 16) & 0xFFFu) >> 4);
        }
        else
        {
            const U32 originX = (mixer.opMode & Mdss::LM_OP_MODE_RIGHT_MIXER) != 0u ? 0u : mixer.originX;

            if (!PlanSource(layer, originX, covered, cache, out, report.layers[index])) return false;
        }

        if (!covered) scanout.scene.layers[scanout.constants.layerCount++] = out;
    }

    return true;
}

// Finds the pages whose mirror shows what guest RAM held when it was hashed. The caller holds mirrorMutex, and must submit before
// letting go of it: a command buffer that changes a mirror found here is then submitted later, and starts with a full barrier.
static void ResolveMirrors(std::vector<ScanoutPage>& pages)
{
    std::unordered_map<U64, ScanoutPage*> delivered;

    for (ScanoutPage& page : pages)
    {
        const auto found = mirrors.find(reinterpret_cast<U64>(page.host));

        page.address = 0u;

        if (found == mirrors.end()) continue;

        const Mirror& mirror = found->second;

        if (mirror.writeTicket != 0u)
        {
            if (GpuMetal::Completed(mirror.writeTicket)) delivered.emplace(found->first, &page);
        }
        else if (mirror.known && mirror.writeMask == 0u && mirror.hash == page.hash && GpuMetal::Completed(mirror.uploadTicket))
        {
            page.address = mirror.address;
        }
    }

    if (delivered.empty()) return;

    // Rendered and already in guest RAM, but the GPU worker has had no reason to collect the hashes yet.
    std::lock_guard<std::mutex> lock(readbackMutex);

    for (const auto& result : readbackResults)
    {
        const auto wanted = delivered.find(reinterpret_cast<U64>(result.second.host));

        if (wanted == delivered.end()) continue;

        const Mirror& mirror = mirrors.find(wanted->first)->second;

        if (mirror.writeTicket == result.first && mirror.version == result.second.version && result.second.hash == wanted->second->hash)
        {
            wanted->second->address = mirror.address;
        }
    }
}

static bool ReserveScanout(Buffer& buffer, U64 bytes, MemoryKind kind)
{
    return Reserve(buffer, AlignUp(bytes, SCANOUT_BUFFER_STEP), kind);
}

static void BindBuffers(VkDescriptorSet set, const VkDescriptorBufferInfo* buffers, U32 count)
{
    VkWriteDescriptorSet writes[HOST_KERNEL_BINDINGS] = {};

    for (U32 index = 0; index < count; ++index)
    {
        writes[index].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[index].dstSet = set;
        writes[index].dstBinding = index;
        writes[index].descriptorCount = 1u;
        writes[index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[index].pBufferInfo = &buffers[index];
    }

    vkUpdateDescriptorSets(vk.device, count, writes, 0u, nullptr);
}

static bool BeginScanout(ScanoutSlot& slot)
{
    VkCommandBufferBeginInfo begin = {};

    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;

    return Check(vkResetCommandPool(vk.device, slot.commandPool, 0u), "vkResetCommandPool") &&
           Check(vkBeginCommandBuffer(slot.commands, &begin), "vkBeginCommandBuffer");
}

static bool RecordScanout(ScanoutSlot& slot, U64 sceneBytes, U64 tableBytes, U64 sourceBytes, U64 nv12Bytes)
{
    const VkDescriptorBufferInfo buffers[3] = { { slot.source.handle, 0u, sceneBytes },
                                                { slot.source.handle, sceneBytes, tableBytes },
                                                { slot.output.handle, 0u, slot.outputBytes } };
    const VkBufferCopy upload = { 0u, 0u, sourceBytes };
    const VkCommandBuffer commands = slot.commands;

    BindBuffers(slot.sets[0], buffers, 3u);

    if (!BeginScanout(slot)) return false;

    if (slot.queries != VK_NULL_HANDLE) vkCmdResetQueryPool(commands, slot.queries, 0u, 2u);

    // Before anything else, so that the first timestamp comes after the guest's own drawing.
    FullBarrier(commands, ALL_STAGES, ALL_ACCESS);
    if (slot.queries != VK_NULL_HANDLE) vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, slot.queries, 0u);

    vkCmdCopyBuffer(commands, slot.staging.handle, slot.source.handle, 1u, &upload);
    // Also makes the mirrors, written by earlier command buffers, visible.
    FullBarrier(commands, ALL_STAGES, ALL_ACCESS);
    vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, scanout.kernel.pipeline);
    vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, scanout.kernel.layout, 0u, 1u, &slot.sets[0], 0u, nullptr);
    vkCmdPushConstants(commands, scanout.kernel.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(scanout.constants), &scanout.constants);
    vkCmdDispatch(commands, (scanout.constants.width + SCANOUT_GROUP - 1u) / SCANOUT_GROUP,
                  (scanout.constants.height + SCANOUT_GROUP - 1u) / SCANOUT_GROUP, 1u);
    FullBarrier(commands, ALL_STAGES, ALL_ACCESS);

    if (slot.request.rgba)
    {
        const VkBufferCopy download = { 0u, 0u, slot.outputBytes };

        vkCmdCopyBuffer(commands, slot.output.handle, slot.readback.handle, 1u, &download);
    }

    if (nv12Bytes != 0u)
    {
        const VkDescriptorBufferInfo planes[2] = { { slot.output.handle, 0u, slot.outputBytes }, { slot.nv12.handle, 0u, nv12Bytes } };
        const Nv12Constants constants = { scanout.constants.width, scanout.constants.height, slot.request.nv12Width, slot.request.nv12Height };
        const VkBufferCopy download = { 0u, 0u, nv12Bytes };

        BindBuffers(slot.sets[1], planes, 2u);
        vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, scanout.nv12Kernel.pipeline);
        vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, scanout.nv12Kernel.layout, 0u, 1u, &slot.sets[1], 0u, nullptr);
        vkCmdPushConstants(commands, scanout.nv12Kernel.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, sizeof(constants), &constants);
        // An invocation makes 4x2 pixels, a group 32x16.
        vkCmdDispatch(commands, (constants.outWidth + 31u) / 32u, (constants.outHeight + 15u) / 16u, 1u);
        FullBarrier(commands, ALL_STAGES, ALL_ACCESS);
        vkCmdCopyBuffer(commands, slot.nv12.handle, slot.nv12Readback.handle, 1u, &download);
    }

    FullBarrier(commands, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
    if (slot.queries != VK_NULL_HANDLE)
    {
        vkCmdWriteTimestamp2(commands, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, slot.queries, 1u);
        CopyStamps(commands, slot.queries, 2u, slot.stamps);
    }

    return Check(vkEndCommandBuffer(commands), "vkEndCommandBuffer");
}

// The slot's previous submission has finished.
static bool SubmitScanout(ScanoutSlot& slot)
{
    VkCommandBufferSubmitInfo buffer = {};
    VkSubmitInfo2 submit = {};

    buffer.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    buffer.commandBuffer = slot.commands;
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit.commandBufferInfoCount = 1u;
    submit.pCommandBufferInfos = &buffer;

    if (slot.submitted && !Check(vkResetFences(vk.device, 1u, &slot.fence), "vkResetFences")) return false;

    slot.submitted = false;

    std::lock_guard<std::mutex> lock(queueMutex);

    slot.submitted = !deviceLost && Check(vkQueueSubmit2(vk.queue, 1u, &submit, slot.fence), "vkQueueSubmit2");

    return slot.submitted;
}

// A GPU that does not finish in time counts as lost, which ends GPU scanout: the slot is never touched again.
static bool WaitScanout(ScanoutSlot& slot, U64 timeout)
{
    const U64 start = HostNanos();

    while (!deviceLost)
    {
        const VkResult result = vkWaitForFences(vk.device, 1u, &slot.fence, VK_TRUE, std::min(timeout, GPU_WAIT_STEP_NANOS));

        if (result == VK_SUCCESS)
        {
            if (slot.readsMirrors.exchange(false)) --mirrorScanouts;

            return true;
        }

        if (result != VK_TIMEOUT || HostNanos() - start >= timeout)
        {
            LOG_WARN(Log::Category::Device, "gpu vulkan: a scanout did not finish: %s", result == VK_TIMEOUT ? "timeout" : "error");
            deviceLost = true;
        }
    }

    return false;
}

// The caller holds scanoutMutex. Afterwards no scanout reads a mirror.
static bool WaitForScanouts()
{
    for (ScanoutSlot& slot : scanoutSlots)
    {
        if (slot.submitted && !WaitScanout(slot, ScanoutRing::FINISH_WAIT_NANOS)) return false;
    }

    return true;
}

// Submits the plan. Once this returns true, guest RAM is no longer needed: pages without a mirror were copied, and mirrors are read
// before any later command buffer can change them.
static bool RenderScanout(ScanoutSlot& slot, const Mdss::PictureRequest& request)
{
    const U64 sceneBytes = AlignUp(sizeof(ScanoutScene), STORAGE_ALIGNMENT);
    const U64 tableBytes = AlignUp(std::max(scanout.entryCount, 1u) * 8ull, PAGE);
    const U64 dataOffset = AlignUp(sceneBytes + tableBytes, PAGE);
    const U64 nv12Bytes = static_cast<U64>(request.nv12Width) * request.nv12Height * 3u / 2u;
    U64 staged = 0u;
    bool submitted = false;

    slot.request = request;
    slot.outputBytes = static_cast<U64>(scanout.constants.width) * scanout.constants.height * 4u;

    if (request.nv12Width % 4u != 0u || request.nv12Height % 2u != 0u) return ScanoutUnsupported("odd NV12 size");

    for (ScanoutPage& page : scanout.pages) page.hash = HashBlock(page.host, PAGE, 0u, HashUse::Scanout);

    // Pages are staged without mirrorMutex. When a mirror found before that is gone afterwards, start over; the last attempt
    // uses no mirrors, so it cannot fail that way.
    for (U32 attempt = 0; attempt < SCANOUT_ATTEMPTS && !submitted; ++attempt)
    {
        const bool useMirrors = attempt + 1u < SCANOUT_ATTEMPTS;
        std::vector<ScanoutPage*> resident;

        staged = 0u;

        if (useMirrors)
        {
            std::lock_guard<std::mutex> lock(mirrorMutex);

            ResolveMirrors(scanout.pages);
        }
        else
        {
            for (ScanoutPage& page : scanout.pages) page.address = 0u;
        }

        for (const ScanoutPage& page : scanout.pages) staged += page.address == 0u ? 1u : 0u;

        const U64 sourceBytes = dataOffset + staged * PAGE;

        if (sourceBytes > SCANOUT_SOURCE_LIMIT) return ScanoutUnsupported("too many pages without a mirror");

        if (!ReserveScanout(slot.staging, sourceBytes, MemoryKind::Upload) || !ReserveScanout(slot.source, sourceBytes, MemoryKind::Buffer) ||
            !ReserveScanout(slot.output, slot.outputBytes, MemoryKind::Buffer) ||
            (request.rgba && !ReserveScanout(slot.readback, slot.outputBytes, MemoryKind::Readback)) ||
            (nv12Bytes != 0u && (!ReserveScanout(slot.nv12, nv12Bytes, MemoryKind::Buffer) ||
                                 !ReserveScanout(slot.nv12Readback, nv12Bytes, MemoryKind::Readback))))
        {
            return ScanoutUnsupported("out of memory");
        }

        U64* const table = reinterpret_cast<U64*>(slot.staging.mapped + sceneBytes);
        U64 next = dataOffset;

        std::memcpy(slot.staging.mapped, &scanout.scene, sizeof(scanout.scene));

        for (const ScanoutSample& sample : scanout.samples) table[sample.entry] = sample.value;

        for (ScanoutPage& page : scanout.pages)
        {
            if (page.address != 0u)
            {
                resident.push_back(&page);
                continue;
            }

            std::memcpy(slot.staging.mapped + next, page.host, PAGE);
            table[page.entry] = slot.source.address + next;
            next += PAGE;
        }

        if (!RecordScanout(slot, sceneBytes, tableBytes, sourceBytes, nv12Bytes)) return ScanoutUnsupported("recording failed");

        std::unique_lock<std::mutex> lock(mirrorMutex, std::defer_lock);

        if (!resident.empty())
        {
            std::vector<U64> before;

            for (const ScanoutPage* page : resident) before.push_back(page->address);

            lock.lock();
            ResolveMirrors(scanout.pages);

            bool same = true;

            for (std::size_t index = 0; index < resident.size() && same; ++index)
            {
                same = resident[index]->address == before[index];
                table[resident[index]->entry] = before[index];
            }

            if (!same) continue;
        }

        if (!SubmitScanout(slot)) return ScanoutUnsupported("submission failed");
        if (!resident.empty() && !slot.readsMirrors.exchange(true)) ++mirrorScanouts;

        submitted = true;
    }

    scanoutUploadPages.fetch_add(staged, std::memory_order_relaxed);
    scanoutMirrorPages.fetch_add(scanout.pages.size() - staged, std::memory_order_relaxed);

    return true;
}

static bool StartScanout(ScanoutSlot& slot, const Mdss::Composition& composition, const Mdss::PictureRequest& request, Scanout::Report& report)
{
    slot.startNanos = HostNanos();

    if (!scanoutStopping && PlanScanout(composition, report) && RenderScanout(slot, request)) return true;

    scanoutFallbacks.fetch_add(1u, std::memory_order_relaxed);

    return false;
}

static bool FinishScanout(ScanoutSlot& slot, U64 timeout)
{
    static std::atomic<U32> slowFrames{ 0u };

    if (!WaitScanout(slot, timeout)) return false;

    const U64 elapsed = HostNanos() - slot.startNanos;
    U64 stamps[2] = {};

    if (elapsed >= SCANOUT_SLOW_NANOS && slowFrames.fetch_add(1u) < SCANOUT_SLOW_REPORTS)
    {
        LOG_WARN(Log::Category::Device, "gpu vulkan: composing a frame took %.0f ms", static_cast<double>(elapsed) / 1e6);
    }

    if (ReadStamps(slot.queries, 2u, slot.stamps, stamps))
    {
        scanoutGpuNanos.fetch_add(StampNanos(stamps[0], stamps[1]), std::memory_order_relaxed);
    }

    scanoutNanos.fetch_add(elapsed, std::memory_order_relaxed);
    scanoutFrames.fetch_add(1u, std::memory_order_relaxed);

    return true;
}

static bool CreateScanout()
{
    if (!CreateKernelPipeline(scanout.kernel, SCANOUT_SHADER, "scanout", 3u, sizeof(ScanoutConstants)) ||
        !CreateKernelPipeline(scanout.nv12Kernel, NV12_SHADER, "nv12", 2u, sizeof(Nv12Constants)))
    {
        return false;
    }

    const VkDescriptorSetLayout layouts[2] = { scanout.kernel.setLayout, scanout.nv12Kernel.setLayout };
    VkQueryPoolCreateInfo queries = {};

    queries.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    queries.queryType = VK_QUERY_TYPE_TIMESTAMP;
    queries.queryCount = 2u;

    for (ScanoutSlot& slot : scanoutSlots)
    {
        if (!CreateDescriptorSets(layouts, 2u, slot.descriptorPool, slot.sets) || !CreateCommands(slot.commandPool, slot.commands, slot.fence) ||
            (vk.timestampMask != 0u && (!Check(vkCreateQueryPool(vk.device, &queries, nullptr, &slot.queries), "vkCreateQueryPool") ||
                                        !CreateStamps(2u, slot.stamps))))
        {
            return false;
        }
    }

    return true;
}

bool GpuVulkan::ScanoutAvailable()
{
    static const std::string setting = [] {
        const char* text = std::getenv(GpuVulkan::SCANOUT_ENV);

        return std::string(text != nullptr ? text : "");
    }();

    // What is off on every device needs none.
    if (!ScanoutWanted(setting, false) || !Requested()) return false;

    // Only the device tells whether it is the CPU.
    static const bool ready = DeviceReady() && ScanoutWanted(setting, vk.software) && CreateScanout();

    return ready && !deviceLost;
}

Types::Status GpuVulkan::ComposeScanout(const Mdss::Composition& composition, U8* rgba, U64 capacity, Scanout::Report& report)
{
    if (!GpuVulkan::ScanoutAvailable()) return Types::Status::Unsupported;

    std::lock_guard<std::mutex> lock(scanoutMutex);
    ScanoutSlot& slot = scanoutSlots[SCANOUT_BLOCKING_SLOT];

    if (rgba == nullptr || capacity < Scanout::FrameBytes(composition) || !StartScanout(slot, composition, { true, 0u, 0u, 0u }, report) ||
        !FinishScanout(slot, ScanoutRing::FINISH_WAIT_NANOS))
    {
        return Types::Status::Unsupported;
    }

    std::memcpy(rgba, slot.readback.mapped, slot.outputBytes);

    return Types::Status::Ok;
}

#if defined(__linux__) && defined(DM2Q_ENABLE_VULKAN)
bool GpuVulkanScanout::Available()
{
    return GpuVulkan::ScanoutAvailable();
}

Types::Status GpuVulkanScanout::Compose(const Mdss::Composition& composition, U8* rgba, U64 capacity, Scanout::Report& report)
{
    return GpuVulkan::ComposeScanout(composition, rgba, capacity, report);
}

bool ScanoutRing::Submit(U32 slot, const Mdss::Composition& composition, const Mdss::PictureRequest& request, Scanout::Report& report)
{
    if (slot >= SLOTS || !GpuVulkan::ScanoutAvailable()) return false;

    std::lock_guard<std::mutex> lock(scanoutMutex);

    return StartScanout(scanoutSlots[slot], composition, request, report);
}

bool ScanoutRing::Finish(U32 slot, U64 timeoutNanos, Mdss::Picture& picture)
{
    // No lock: the slot is the caller's, and the next Submit has to go on meanwhile.
    ScanoutSlot& finished = scanoutSlots[slot];

    if (!FinishScanout(finished, timeoutNanos)) return false;

    picture.request = finished.request;
    picture.rgba = finished.request.rgba ? finished.readback.mapped : nullptr;
    picture.nv12 = finished.request.nv12Width != 0u ? finished.nv12Readback.mapped : nullptr;

    return true;
}

bool ScanoutRing::ReadRgba(U32 slot, U8* rgba, U64 bytes)
{
    std::lock_guard<std::mutex> lock(scanoutMutex);
    ScanoutSlot& finished = scanoutSlots[slot];

    if (bytes != finished.outputBytes) return false;

    if (!finished.request.rgba)
    {
        const VkBufferCopy download = { 0u, 0u, bytes };

        if (scanoutStopping || !ReserveScanout(finished.readback, bytes, MemoryKind::Readback) || !BeginScanout(finished)) return false;

        vkCmdCopyBuffer(finished.commands, finished.output.handle, finished.readback.handle, 1u, &download);
        FullBarrier(finished.commands, VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);

        if (!Check(vkEndCommandBuffer(finished.commands), "vkEndCommandBuffer") || !SubmitScanout(finished) ||
            !WaitScanout(finished, FINISH_WAIT_NANOS))
        {
            return false;
        }

        finished.request.rgba = true;
    }

    std::memcpy(rgba, finished.readback.mapped, bytes);

    return true;
}
#endif
