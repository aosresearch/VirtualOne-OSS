// COPY_KERNEL and FILL_KERNEL themselves, run on whatever Vulkan device there is, against GpuCpuCopy, which stands in for them on
// Lavapipe. Both sides get the same guest memory, the same page order and the same parameters, and all of memory has to come out
// the same. GpuCpuCopyTest.cpp compares the CPU's fast paths with its texel-by-texel port and needs no Vulkan.
//
// CopyKernelTest [rounds]. Exit code 77: there is no Vulkan 1.3 device that can run the kernels.
#include "GpuCpuCopy.hpp"
#include "GpuVulkanGlsl.hpp"

#include <vulkan/vulkan.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

using GpuMetalMsl::CopyParams;
using GpuMetalMsl::FillParams;
using GpuMetalMsl::SurfaceLayout;
using Types::U32;
using Types::U64;
using Types::U8;

static constexpr U64 PAGE = 4096u;
static constexpr U32 BLOCK_BYTES = 256u;
// The first half of the page table belongs to the source, the second to the destination.
static constexpr U32 SURFACE_PAGES = 96u;
static constexpr U32 PAGES = SURFACE_PAGES * 2u;
static constexpr U64 MEMORY_BYTES = PAGES * PAGE;
// With this many macrotiles in a row, all values of the bank bits below stay inside the row.
static constexpr U32 BANKED_STRIDE = 32u;
static constexpr U32 BANK_SHIFT = 13u;
static constexpr U64 TIMEOUT_NS = 20000000000ull;
static constexpr int SKIPPED = 77;

static std::mt19937 dice(740u);

static U32 Roll(U32 limit)
{
    return static_cast<U32>(dice() % limit);
}

// ---------------------------------------------------------------------------------------------------------------------------
// The device
// ---------------------------------------------------------------------------------------------------------------------------

[[noreturn]] static void Skip(const char* why)
{
    std::printf("SKIP copy kernels: %s\n", why);
    std::exit(SKIPPED);
}

static void Check(VkResult result, const char* what)
{
    if (result == VK_SUCCESS) return;

    std::fprintf(stderr, "FAIL %s: VkResult %d\n", what, static_cast<int>(result));
    std::exit(1);
}

static bool Has(const std::vector<VkExtensionProperties>& extensions, const char* name)
{
    for (const VkExtensionProperties& extension : extensions)
    {
        if (std::strcmp(extension.extensionName, name) == 0) return true;
    }

    return false;
}

struct Buffer
{
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    U8* host = nullptr;
    U64 address = 0u;
};

struct Gpu
{
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties properties = {};
    VkDevice device = VK_NULL_HANDLE;
    U32 family = 0u;
    VkQueue queue = VK_NULL_HANDLE;
    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkCommandBuffer commands = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkPipeline copy = VK_NULL_HANDLE;
    VkPipeline fill = VK_NULL_HANDLE;
    Buffer params;
    Buffer table;
    Buffer memory;
    // Where the first guest page is, at a 4 KiB boundary of the device's addresses.
    U8* pages = nullptr;
    U64 pagesAddress = 0u;
};

static void CreateInstance(Gpu& gpu)
{
    U32 version = VK_API_VERSION_1_0;
    U32 count = 0u;

    if (vkEnumerateInstanceVersion(&version) != VK_SUCCESS || version < VK_API_VERSION_1_3) Skip("no Vulkan 1.3 loader");
    if (vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr) != VK_SUCCESS) Skip("no Vulkan driver");

    std::vector<VkExtensionProperties> extensions(count);

    Check(vkEnumerateInstanceExtensionProperties(nullptr, &count, extensions.data()), "vkEnumerateInstanceExtensionProperties");

    const char* const portability = VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
    VkApplicationInfo application = {};
    VkInstanceCreateInfo info = {};

    application.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    application.pApplicationName = "CopyKernelTest";
    application.apiVersion = VK_API_VERSION_1_3;
    info.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    info.pApplicationInfo = &application;

    if (Has(extensions, portability))
    {
        info.flags = VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        info.enabledExtensionCount = 1u;
        info.ppEnabledExtensionNames = &portability;
    }

    if (vkCreateInstance(&info, nullptr, &gpu.instance) != VK_SUCCESS) Skip("no Vulkan instance");
}

// Opens `physical` if it can run the kernels.
static bool OpenDevice(Gpu& gpu, VkPhysicalDevice physical)
{
    vkGetPhysicalDeviceProperties(physical, &gpu.properties);

    if (gpu.properties.apiVersion < VK_API_VERSION_1_3) return false;

    VkPhysicalDeviceVulkan12Features supported12 = {};
    VkPhysicalDeviceFeatures2 supported = {};

    supported12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    supported.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    supported.pNext = &supported12;
    vkGetPhysicalDeviceFeatures2(physical, &supported);

    if (supported.features.shaderInt64 == VK_FALSE || supported12.bufferDeviceAddress == VK_FALSE) return false;

    U32 count = 0u;

    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);

    std::vector<VkQueueFamilyProperties> families(count);

    vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());

    for (gpu.family = 0u; gpu.family < count; ++gpu.family)
    {
        if ((families[gpu.family].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) break;
    }

    if (gpu.family == count) return false;

    Check(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr), "vkEnumerateDeviceExtensionProperties");

    std::vector<VkExtensionProperties> extensions(count);

    Check(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data()), "vkEnumerateDeviceExtensionProperties");

    const char* const subset = "VK_KHR_portability_subset";
    const float priority = 1.0f;
    VkPhysicalDeviceVulkan12Features enabled12 = {};
    VkPhysicalDeviceFeatures2 enabled = {};
    VkDeviceQueueCreateInfo queue = {};
    VkDeviceCreateInfo info = {};

    enabled12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    enabled12.bufferDeviceAddress = VK_TRUE;
    enabled12.vulkanMemoryModel = supported12.vulkanMemoryModel;
    enabled12.vulkanMemoryModelDeviceScope = supported12.vulkanMemoryModelDeviceScope;
    enabled.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    enabled.pNext = &enabled12;
    enabled.features.shaderInt64 = VK_TRUE;
    queue.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    queue.queueFamilyIndex = gpu.family;
    queue.queueCount = 1u;
    queue.pQueuePriorities = &priority;
    info.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    info.pNext = &enabled;
    info.queueCreateInfoCount = 1u;
    info.pQueueCreateInfos = &queue;
    info.enabledExtensionCount = Has(extensions, subset) ? 1u : 0u;
    info.ppEnabledExtensionNames = &subset;
    Check(vkCreateDevice(physical, &info, nullptr, &gpu.device), "vkCreateDevice");
    vkGetDeviceQueue(gpu.device, gpu.family, 0u, &gpu.queue);
    gpu.physical = physical;

    return true;
}

static Buffer CreateBuffer(const Gpu& gpu, U64 bytes)
{
    constexpr VkMemoryPropertyFlags COHERENT = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    constexpr VkMemoryPropertyFlags CACHED = COHERENT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    Buffer result;
    VkBufferCreateInfo info = {};
    VkMemoryRequirements needs = {};
    VkPhysicalDeviceMemoryProperties memory = {};
    U32 type = VK_MAX_MEMORY_TYPES;

    info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    info.size = bytes;
    info.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    Check(vkCreateBuffer(gpu.device, &info, nullptr, &result.buffer), "vkCreateBuffer");
    vkGetBufferMemoryRequirements(gpu.device, result.buffer, &needs);
    vkGetPhysicalDeviceMemoryProperties(gpu.physical, &memory);

    // The host reads everything back after every operation, so cached memory is much faster where there is some.
    for (const VkMemoryPropertyFlags wanted : { CACHED, COHERENT })
    {
        for (U32 index = 0; index < memory.memoryTypeCount && type == VK_MAX_MEMORY_TYPES; ++index)
        {
            if (((needs.memoryTypeBits >> index) & 1u) != 0u && (memory.memoryTypes[index].propertyFlags & wanted) == wanted) type = index;
        }
    }

    // Vulkan guarantees one for every buffer.
    if (type == VK_MAX_MEMORY_TYPES) Check(VK_ERROR_FEATURE_NOT_PRESENT, "host-coherent memory");

    VkMemoryAllocateFlagsInfo flags = {};
    VkMemoryAllocateInfo allocation = {};
    VkBufferDeviceAddressInfo address = {};
    void* host = nullptr;

    flags.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
    flags.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    allocation.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    allocation.pNext = &flags;
    allocation.allocationSize = needs.size;
    allocation.memoryTypeIndex = type;
    Check(vkAllocateMemory(gpu.device, &allocation, nullptr, &result.memory), "vkAllocateMemory");
    Check(vkBindBufferMemory(gpu.device, result.buffer, result.memory, 0u), "vkBindBufferMemory");
    Check(vkMapMemory(gpu.device, result.memory, 0u, VK_WHOLE_SIZE, 0u, &host), "vkMapMemory");
    address.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    address.buffer = result.buffer;
    result.address = vkGetBufferDeviceAddress(gpu.device, &address);
    result.host = static_cast<U8*>(host);

    return result;
}

static VkPipeline CreatePipeline(const Gpu& gpu, const std::string& source, const char* name)
{
    std::vector<U32> words;
    std::string error;

    if (!GpuVulkanGlsl::CompileSpirv(GpuVulkanGlsl::Stage::Compute, source, name, words, error))
    {
        std::fprintf(stderr, "FAIL compile %s: %s\n", name, error.c_str());
        std::exit(1);
    }

    VkShaderModuleCreateInfo module = {};
    VkComputePipelineCreateInfo info = {};
    VkPipeline pipeline = VK_NULL_HANDLE;

    module.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    module.codeSize = words.size() * sizeof(U32);
    module.pCode = words.data();
    info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    info.stage.pName = "main";
    info.layout = gpu.pipelineLayout;
    Check(vkCreateShaderModule(gpu.device, &module, nullptr, &info.stage.module), name);
    Check(vkCreateComputePipelines(gpu.device, VK_NULL_HANDLE, 1u, &info, nullptr, &pipeline), name);
    vkDestroyShaderModule(gpu.device, info.stage.module, nullptr);

    return pipeline;
}

static void CreateDescriptors(Gpu& gpu)
{
    const std::pair<U32, VkBuffer> buffers[2] = { { GpuVulkanGlsl::BINDING_PARAMS, gpu.params.buffer }, { GpuVulkanGlsl::BINDING_PAGES, gpu.table.buffer } };
    VkDescriptorSetLayoutBinding bindings[2] = {};
    VkDescriptorBufferInfo ranges[2] = {};
    VkWriteDescriptorSet writes[2] = {};
    VkDescriptorSetLayoutCreateInfo setLayout = {};
    VkPipelineLayoutCreateInfo pipelineLayout = {};
    VkDescriptorPoolSize size = {};
    VkDescriptorPoolCreateInfo pool = {};
    VkDescriptorSetAllocateInfo allocation = {};

    for (U32 index = 0; index < 2u; ++index)
    {
        bindings[index].binding = buffers[index].first;
        bindings[index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[index].descriptorCount = 1u;
        bindings[index].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    setLayout.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    setLayout.bindingCount = 2u;
    setLayout.pBindings = bindings;
    Check(vkCreateDescriptorSetLayout(gpu.device, &setLayout, nullptr, &gpu.setLayout), "vkCreateDescriptorSetLayout");
    pipelineLayout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pipelineLayout.setLayoutCount = 1u;
    pipelineLayout.pSetLayouts = &gpu.setLayout;
    Check(vkCreatePipelineLayout(gpu.device, &pipelineLayout, nullptr, &gpu.pipelineLayout), "vkCreatePipelineLayout");
    size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    size.descriptorCount = 2u;
    pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool.maxSets = 1u;
    pool.poolSizeCount = 1u;
    pool.pPoolSizes = &size;
    Check(vkCreateDescriptorPool(gpu.device, &pool, nullptr, &gpu.descriptorPool), "vkCreateDescriptorPool");
    allocation.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    allocation.descriptorPool = gpu.descriptorPool;
    allocation.descriptorSetCount = 1u;
    allocation.pSetLayouts = &gpu.setLayout;
    Check(vkAllocateDescriptorSets(gpu.device, &allocation, &gpu.set), "vkAllocateDescriptorSets");

    for (U32 index = 0; index < 2u; ++index)
    {
        ranges[index].buffer = buffers[index].second;
        ranges[index].range = VK_WHOLE_SIZE;
        writes[index].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[index].dstSet = gpu.set;
        writes[index].dstBinding = buffers[index].first;
        writes[index].descriptorCount = 1u;
        writes[index].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[index].pBufferInfo = &ranges[index];
    }

    vkUpdateDescriptorSets(gpu.device, 2u, writes, 0u, nullptr);
}

static void Open(Gpu& gpu)
{
    U32 count = 0u;

    CreateInstance(gpu);

    if (vkEnumeratePhysicalDevices(gpu.instance, &count, nullptr) != VK_SUCCESS || count == 0u) Skip("no Vulkan device");

    std::vector<VkPhysicalDevice> devices(count);

    Check(vkEnumeratePhysicalDevices(gpu.instance, &count, devices.data()), "vkEnumeratePhysicalDevices");

    for (const VkPhysicalDevice physical : devices)
    {
        if (OpenDevice(gpu, physical)) break;
    }

    if (gpu.device == VK_NULL_HANDLE) Skip("no Vulkan 1.3 device with shaderInt64 and bufferDeviceAddress");

    VkCommandPoolCreateInfo pool = {};
    VkCommandBufferAllocateInfo commands = {};
    VkFenceCreateInfo fence = {};

    pool.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool.queueFamilyIndex = gpu.family;
    Check(vkCreateCommandPool(gpu.device, &pool, nullptr, &gpu.commandPool), "vkCreateCommandPool");
    commands.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    commands.commandPool = gpu.commandPool;
    commands.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    commands.commandBufferCount = 1u;
    Check(vkAllocateCommandBuffers(gpu.device, &commands, &gpu.commands), "vkAllocateCommandBuffers");
    fence.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    Check(vkCreateFence(gpu.device, &fence, nullptr, &gpu.fence), "vkCreateFence");

    gpu.params = CreateBuffer(gpu, sizeof(CopyParams) > sizeof(FillParams) ? sizeof(CopyParams) : sizeof(FillParams));
    gpu.table = CreateBuffer(gpu, PAGES * sizeof(U64));
    gpu.memory = CreateBuffer(gpu, MEMORY_BYTES + PAGE);

    const U64 lead = (0u - gpu.memory.address) & (PAGE - 1u);

    gpu.pages = gpu.memory.host + lead;
    gpu.pagesAddress = gpu.memory.address + lead;

    CreateDescriptors(gpu);
    gpu.copy = CreatePipeline(gpu, GpuVulkanGlsl::CopyKernelSource(), "copy");
    gpu.fill = CreatePipeline(gpu, GpuVulkanGlsl::FillKernelSource(), "fill");
}

static void Close(Gpu& gpu)
{
    vkDestroyPipeline(gpu.device, gpu.copy, nullptr);
    vkDestroyPipeline(gpu.device, gpu.fill, nullptr);
    vkDestroyDescriptorPool(gpu.device, gpu.descriptorPool, nullptr);
    vkDestroyPipelineLayout(gpu.device, gpu.pipelineLayout, nullptr);
    vkDestroyDescriptorSetLayout(gpu.device, gpu.setLayout, nullptr);

    for (const Buffer& buffer : { gpu.params, gpu.table, gpu.memory })
    {
        vkDestroyBuffer(gpu.device, buffer.buffer, nullptr);
        vkFreeMemory(gpu.device, buffer.memory, nullptr);
    }

    vkDestroyFence(gpu.device, gpu.fence, nullptr);
    vkDestroyCommandPool(gpu.device, gpu.commandPool, nullptr);
    vkDestroyDevice(gpu.device, nullptr);
    vkDestroyInstance(gpu.instance, nullptr);
}

static void Dispatch(const Gpu& gpu, VkPipeline pipeline, U32 width, U32 height)
{
    constexpr U32 GROUP = GpuVulkanGlsl::SURFACE_GROUP;
    VkCommandBufferBeginInfo begin = {};
    VkMemoryBarrier barrier = {};
    VkSubmitInfo submit = {};

    begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    barrier.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    submit.commandBufferCount = 1u;
    submit.pCommandBuffers = &gpu.commands;

    Check(vkBeginCommandBuffer(gpu.commands, &begin), "vkBeginCommandBuffer");
    vkCmdBindPipeline(gpu.commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    vkCmdBindDescriptorSets(gpu.commands, VK_PIPELINE_BIND_POINT_COMPUTE, gpu.pipelineLayout, GpuVulkanGlsl::DESCRIPTOR_SET, 1u, &gpu.set, 0u, nullptr);
    vkCmdDispatch(gpu.commands, (width + GROUP - 1u) / GROUP, (height + GROUP - 1u) / GROUP, 1u);
    vkCmdPipelineBarrier(gpu.commands, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0u, 1u, &barrier, 0u, nullptr, 0u, nullptr);
    Check(vkEndCommandBuffer(gpu.commands), "vkEndCommandBuffer");
    Check(vkQueueSubmit(gpu.queue, 1u, &submit, gpu.fence), "vkQueueSubmit");
    Check(vkWaitForFences(gpu.device, 1u, &gpu.fence, VK_TRUE, TIMEOUT_NS), "vkWaitForFences");
    Check(vkResetFences(gpu.device, 1u, &gpu.fence), "vkResetFences");
}

// ---------------------------------------------------------------------------------------------------------------------------
// Guest memory
// ---------------------------------------------------------------------------------------------------------------------------

// Guest memory in the host's own RAM, with the page order of the device's copy.
struct HostMemory
{
    std::vector<U8> storage = std::vector<U8>(MEMORY_BYTES + PAGE);
    std::vector<U64> table = std::vector<U64>(PAGES);

    U8* Bytes()
    {
        return storage.data() + ((0u - reinterpret_cast<U64>(storage.data())) & (PAGE - 1u));
    }
};

// New contents and a new page order for both sides. One page in `holes` is unmapped, or none if that is 0.
static void Scatter(const Gpu& gpu, HostMemory& cpu, U32 holes)
{
    U32 order[PAGES];
    U8* const bytes = cpu.Bytes();
    U64* const table = reinterpret_cast<U64*>(gpu.table.host);

    for (U32 index = 0; index < PAGES; ++index)
    {
        const U32 other = Roll(index + 1u);

        order[index] = index;
        std::swap(order[index], order[other]);
    }

    for (U32 index = 0; index < PAGES; ++index)
    {
        const bool hole = holes != 0u && Roll(holes) == 0u;

        cpu.table[index] = hole ? 0u : reinterpret_cast<U64>(bytes + order[index] * PAGE);
        table[index] = hole ? 0u : gpu.pagesAddress + order[index] * PAGE;
    }

    for (U64 at = 0; at < MEMORY_BYTES; at += sizeof(U32))
    {
        const U32 word = static_cast<U32>(dice());

        std::memcpy(bytes + at, &word, sizeof(word));
    }

    std::memcpy(gpu.pages, bytes, MEMORY_BYTES);
}

// ---------------------------------------------------------------------------------------------------------------------------
// Random operations
// ---------------------------------------------------------------------------------------------------------------------------

// `columns` is how far the operation reaches. A destination shows no texel twice, because which write would win is undefined.
static SurfaceLayout RandomLayout(U32 bytes, U32 columns, bool odd, bool destination)
{
    SurfaceLayout layout = {};

    layout.pageIndex = destination ? SURFACE_PAGES : 0u;
    layout.pageCount = SURFACE_PAGES;
    layout.bytesPerPixel = bytes;
    layout.pitch = columns * bytes + 16u * Roll(8u);
    layout.blockWidth = layout.blockHeight = 1u;

    // Blocks of 3-byte texels reach into each other.
    if (Roll(2u) != 0u && !(destination && bytes == 3u))
    {
        const U32 height = bytes == 1u ? 8u : 4u;
        const U32 width = BLOCK_BYTES / height / bytes;

        layout.tiled = 1u;
        layout.blockWidth = width;
        layout.blockHeight = height;
        layout.macrotileStride = (columns + 4u * width - 1u) / (4u * width) + Roll(2u);
        layout.eightChannel = Roll(4u) != 0u ? 1u : 0u;
        layout.bankShift = BANK_SHIFT;

        const bool banked = Roll(2u) != 0u;

        // In narrower rows, the bank bits would make a destination show some texels twice.
        if (banked && layout.macrotileStride < BANKED_STRIDE && (destination || Roll(2u) != 0u)) layout.macrotileStride = BANKED_STRIDE;
        if (banked && (!destination || layout.macrotileStride == BANKED_STRIDE)) layout.bankMask = 4u * Roll(4u);

        layout.pitch = layout.macrotileStride * 4u * width * bytes;
    }

    layout.pageBase = 0x40000000ull + PAGE * Roll(8u);
    layout.address = layout.pageBase;

    if (!odd) return layout;

    // What no real surface has, but the kernels answer for.
    if (Roll(3u) == 0u) layout.address += Roll(PAGE);
    if (Roll(8u) == 0u) layout.address -= PAGE;
    // The entries past the end are good ones, and must not be used.
    if (Roll(3u) == 0u) layout.pageCount = 1u + Roll(SURFACE_PAGES);
    if (layout.tiled == 0u && Roll(3u) == 0u) layout.pitch = columns * bytes + Roll(50u);
    if (layout.tiled != 0u && !destination && Roll(6u) == 0u) layout.blockHeight = 8u;

    return layout;
}

static CopyParams RandomCopy(bool odd)
{
    static const U32 SIZES[5] = { 1u, 2u, 4u, 8u, 16u };
    const U32 bytes = odd && Roll(8u) == 0u ? 3u : SIZES[Roll(5u)];
    CopyParams params = {};

    params.width = 1u + Roll(150u);
    params.height = 1u + Roll(40u);
    params.sourceSamples = params.destinationSamples = 1u;
    params.mode = Roll(3u);

    // Half of the copies between tiled surfaces keep the blocks in step.
    params.sourceX = Roll(4u) == 0u ? 0u : Roll(80u);
    params.sourceY = Roll(4u) == 0u ? 0u : Roll(20u);
    params.destinationX = Roll(2u) != 0u ? params.sourceX : Roll(80u);
    params.destinationY = Roll(2u) != 0u ? params.sourceY : Roll(20u);

    // In the source, the samples are columns, or all in one wide pixel.
    const bool samples = Roll(3u) == 0u;
    const bool wide = samples && Roll(2u) != 0u;

    if (samples)
    {
        params.sourceSamples = 1u << Roll(3u);
        params.destinationSamples = 1u << Roll(3u);
    }

    params.source = RandomLayout(wide ? bytes * params.sourceSamples : bytes, (params.sourceX + params.width) * (wide ? 1u : params.sourceSamples), odd, false);
    params.destination = RandomLayout(bytes, (params.destinationX + params.width) * params.destinationSamples, odd, true);

    return params;
}

static FillParams RandomFill(const CopyParams& copy)
{
    FillParams params = {};

    params.destination = copy.destination;
    params.x = copy.destinationX;
    params.y = copy.destinationY;
    params.width = copy.width;
    params.height = copy.height;
    params.byteMask = Roll(2u) != 0u ? 0xFFFFu : static_cast<U32>(dice());

    for (U8& byte : params.packed) byte = static_cast<U8>(dice());

    return params;
}

// ---------------------------------------------------------------------------------------------------------------------------
// The comparison
// ---------------------------------------------------------------------------------------------------------------------------

static void Print(const char* name, const SurfaceLayout& surface)
{
    std::fprintf(stderr,
                 "  %s: address 0x%llx pageBase 0x%llx pageCount %u pageIndex %u pitch %u bytesPerPixel %u tiled %u block %ux%u "
                 "macrotileStride %u bankMask %u bankShift %u eightChannel %u\n",
                 name, static_cast<unsigned long long>(surface.address), static_cast<unsigned long long>(surface.pageBase), surface.pageCount,
                 surface.pageIndex, surface.pitch, surface.bytesPerPixel, surface.tiled, surface.blockWidth, surface.blockHeight,
                 surface.macrotileStride, surface.bankMask, surface.bankShift, surface.eightChannel);
}

static void Print(const CopyParams& params)
{
    Print("source", params.source);
    Print("destination", params.destination);
    std::fprintf(stderr, "  from (%u, %u) to (%u, %u) size %ux%u samples %u to %u mode %u\n", params.sourceX, params.sourceY, params.destinationX,
                 params.destinationY, params.width, params.height, params.sourceSamples, params.destinationSamples, params.mode);
}

static void Print(const FillParams& params)
{
    Print("destination", params.destination);
    std::fprintf(stderr, "  at (%u, %u) size %ux%u byteMask 0x%x packed", params.x, params.y, params.width, params.height, params.byteMask);

    for (const U8 byte : params.packed) std::fprintf(stderr, " %02x", byte);

    std::fprintf(stderr, "\n");
}

// How many bytes differ. `first` is the first of them.
static U64 Differences(const U8* left, const U8* right, U64& first)
{
    U64 count = 0u;

    for (U64 at = MEMORY_BYTES; at-- != 0u;)
    {
        if (left[at] == right[at]) continue;

        ++count;
        first = at;
    }

    return count;
}

template <typename Params>
using CpuVersion = void (*)(const Params& params, const U64* pages);

// Runs one operation on both sides, whose memories are equal. Returns whether it changed anything.
template <typename Params>
static bool Compare(const Gpu& gpu, HostMemory& cpu, VkPipeline pipeline, const Params& params, CpuVersion<Params> fast, CpuVersion<Params> texels,
                    const char* name, U32 round)
{
    static std::vector<U8> before(MEMORY_BYTES);
    U8* const bytes = cpu.Bytes();

    std::memcpy(before.data(), bytes, MEMORY_BYTES);
    std::memcpy(gpu.params.host, &params, sizeof(params));
    Dispatch(gpu, pipeline, params.width, params.height);
    fast(params, cpu.table.data());

    if (std::memcmp(gpu.pages, bytes, MEMORY_BYTES) == 0) return std::memcmp(before.data(), bytes, MEMORY_BYTES) != 0;

    U64 first = 0u;
    U64 ignored = 0u;
    const U64 count = Differences(gpu.pages, bytes, first);

    std::fprintf(stderr, "FAIL %s, round %u on %s: %llu bytes differ\n", name, round, gpu.properties.deviceName, static_cast<unsigned long long>(count));
    Print(params);

    for (U32 index = 0; index < PAGES; ++index)
    {
        if (cpu.table[index] != reinterpret_cast<U64>(bytes + (first & ~(PAGE - 1u)))) continue;

        std::fprintf(stderr, "  first: page table entry %u, offset 0x%llx: was %02x, kernel %02x, CPU %02x\n", index,
                     static_cast<unsigned long long>(first & (PAGE - 1u)), before[first], gpu.pages[first], bytes[first]);
    }

    // Is it a fast path, or the port of the kernel itself?
    std::memcpy(bytes, before.data(), MEMORY_BYTES);
    texels(params, cpu.table.data());
    std::fprintf(stderr, "  the CPU's texel-by-texel version %s the kernel\n", Differences(gpu.pages, bytes, ignored) == 0u ? "agrees with" : "also differs from");
    std::exit(1);
}

int main(int argc, char** argv)
{
    const U32 rounds = argc > 1 ? static_cast<U32>(std::strtoul(argv[1], nullptr, 10)) : 1500u;
    Gpu gpu;
    HostMemory cpu;
    U32 changed = 0u;

    // A path that is not absolute turns the cache off. The one that the emulators share is not a test's to write.
    ::setenv(GpuVulkanGlsl::SPIRV_CACHE_ENV, "off", 0);
    Open(gpu);

    for (U32 round = 0; round < rounds; ++round)
    {
        const CopyParams copy = RandomCopy(round % 3u == 0u);
        const FillParams fill = RandomFill(copy);

        Scatter(gpu, cpu, Roll(2u) != 0u ? 6u : 0u);
        changed += Compare<CopyParams>(gpu, cpu, gpu.copy, copy, [](const CopyParams& params, const U64* pages) { GpuCpuCopy::Copy(params, pages); }, GpuCpuCopy::CopyTexels, "copy", round) ? 1u : 0u;
        changed += Compare<FillParams>(gpu, cpu, gpu.fill, fill, [](const FillParams& params, const U64* pages) { GpuCpuCopy::Fill(params, pages); }, GpuCpuCopy::FillTexels, "fill", round) ? 1u : 0u;
    }

    // Two sides that do nothing agree as well.
    if (changed < rounds)
    {
        std::fprintf(stderr, "FAIL only %u of %u operations wrote anything\n", changed, rounds * 2u);
        std::exit(1);
    }

    std::printf("PASS copy kernels on %s: %u operations\n", gpu.properties.deviceName, rounds * 2u);
    Close(gpu);

    return 0;
}
