#pragma once

#include <atomic>
#include <mutex>
#include <string>
#include <unordered_map>

#include <dlfcn.h>
#include <vulkan/vulkan.h>

// Counts the Vulkan objects that are alive. The program's own definitions come before the loader's, so the backend needs no hooks. Only one
// source file of a program may include this.
namespace VulkanCounts
{
    enum Kind
    {
        Buffers = 0,
        Images,
        ImageViews,
        Samplers,
        ShaderModules,
        Pipelines,
        DescriptorPools,
        DescriptorSets,
        CommandBuffers,
        QueryPools,
        MemoryBlocks,
        MemoryBytes,
        KIND_COUNT
    };

    long long Live(Kind kind);
    const char* Name(Kind kind);
    std::string Line();
}

static std::atomic<long long> live[VulkanCounts::KIND_COUNT];
static std::mutex sizesMutex;
static std::unordered_map<VkDeviceMemory, VkDeviceSize> memorySizes;
static std::unordered_map<VkDescriptorPool, long long> poolSets;

long long VulkanCounts::Live(Kind kind)
{
    return live[kind].load();
}

const char* VulkanCounts::Name(Kind kind)
{
    static const char* const NAMES[KIND_COUNT] = { "buffers", "images", "views", "samplers", "modules", "pipelines", "desc_pools", "desc_sets",
                                                   "cmd_buffers", "query_pools", "memory_blocks", "memory_mb" };

    return NAMES[kind];
}

std::string VulkanCounts::Line()
{
    std::string text;

    for (int kind = 0; kind < KIND_COUNT; ++kind)
    {
        const long long value = kind == MemoryBytes ? live[kind].load() >> 20 : live[kind].load();

        text += (kind == 0 ? "" : " ") + std::string(Name(static_cast<Kind>(kind))) + "=" + std::to_string(value);
    }

    return text;
}

template <typename Function> static Function Real(const char* name)
{
    return reinterpret_cast<Function>(dlsym(RTLD_NEXT, name));
}

#define REAL(name) static const auto real = Real<PFN_##name>(#name)

#define COUNT_CREATE(name, Info, Handle, kind)                                                                                                            \
    extern "C" VKAPI_ATTR VkResult VKAPI_CALL name(VkDevice device, const Info* info, const VkAllocationCallbacks* allocator, Handle* handle)              \
    {                                                                                                                                                     \
        REAL(name);                                                                                                                                       \
        const VkResult result = real(device, info, allocator, handle);                                                                                    \
        if (result == VK_SUCCESS) ++live[VulkanCounts::kind];                                                                                             \
        return result;                                                                                                                                    \
    }

#define COUNT_DESTROY(name, Handle, kind)                                                                                                                  \
    extern "C" VKAPI_ATTR void VKAPI_CALL name(VkDevice device, Handle handle, const VkAllocationCallbacks* allocator)                                     \
    {                                                                                                                                                     \
        REAL(name);                                                                                                                                       \
        if (handle != VK_NULL_HANDLE) --live[VulkanCounts::kind];                                                                                         \
        real(device, handle, allocator);                                                                                                                  \
    }

COUNT_CREATE(vkCreateBuffer, VkBufferCreateInfo, VkBuffer, Buffers)
COUNT_DESTROY(vkDestroyBuffer, VkBuffer, Buffers)
COUNT_CREATE(vkCreateImage, VkImageCreateInfo, VkImage, Images)
COUNT_DESTROY(vkDestroyImage, VkImage, Images)
COUNT_CREATE(vkCreateImageView, VkImageViewCreateInfo, VkImageView, ImageViews)
COUNT_DESTROY(vkDestroyImageView, VkImageView, ImageViews)
COUNT_CREATE(vkCreateSampler, VkSamplerCreateInfo, VkSampler, Samplers)
COUNT_DESTROY(vkDestroySampler, VkSampler, Samplers)
COUNT_CREATE(vkCreateShaderModule, VkShaderModuleCreateInfo, VkShaderModule, ShaderModules)
COUNT_DESTROY(vkDestroyShaderModule, VkShaderModule, ShaderModules)
COUNT_CREATE(vkCreateQueryPool, VkQueryPoolCreateInfo, VkQueryPool, QueryPools)
COUNT_DESTROY(vkDestroyQueryPool, VkQueryPool, QueryPools)
COUNT_CREATE(vkCreateDescriptorPool, VkDescriptorPoolCreateInfo, VkDescriptorPool, DescriptorPools)
COUNT_DESTROY(vkDestroyPipeline, VkPipeline, Pipelines)

// Takes the sets of a pool out of the count.
static void ForgetSets(VkDescriptorPool pool)
{
    std::lock_guard<std::mutex> lock(sizesMutex);

    live[VulkanCounts::DescriptorSets] -= poolSets[pool];
    poolSets.erase(pool);
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkDestroyDescriptorPool(VkDevice device, VkDescriptorPool pool, const VkAllocationCallbacks* allocator)
{
    REAL(vkDestroyDescriptorPool);

    if (pool != VK_NULL_HANDLE)
    {
        --live[VulkanCounts::DescriptorPools];
        ForgetSets(pool);
    }

    real(device, pool, allocator);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkResetDescriptorPool(VkDevice device, VkDescriptorPool pool, VkDescriptorPoolResetFlags flags)
{
    REAL(vkResetDescriptorPool);
    ForgetSets(pool);

    return real(device, pool, flags);
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkAllocateDescriptorSets(VkDevice device, const VkDescriptorSetAllocateInfo* info, VkDescriptorSet* sets)
{
    REAL(vkAllocateDescriptorSets);
    const VkResult result = real(device, info, sets);

    if (result == VK_SUCCESS)
    {
        std::lock_guard<std::mutex> lock(sizesMutex);

        live[VulkanCounts::DescriptorSets] += info->descriptorSetCount;
        poolSets[info->descriptorPool] += info->descriptorSetCount;
    }

    return result;
}

// The backend never frees command buffers one by one, so there is nothing to take out again.
extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkAllocateCommandBuffers(VkDevice device, const VkCommandBufferAllocateInfo* info, VkCommandBuffer* buffers)
{
    REAL(vkAllocateCommandBuffers);
    const VkResult result = real(device, info, buffers);

    if (result == VK_SUCCESS) live[VulkanCounts::CommandBuffers] += info->commandBufferCount;

    return result;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateGraphicsPipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                                    const VkGraphicsPipelineCreateInfo* infos, const VkAllocationCallbacks* allocator,
                                                                    VkPipeline* pipelines)
{
    REAL(vkCreateGraphicsPipelines);
    const VkResult result = real(device, cache, count, infos, allocator, pipelines);

    if (result == VK_SUCCESS) live[VulkanCounts::Pipelines] += count;

    return result;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkCreateComputePipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                                                                   const VkComputePipelineCreateInfo* infos, const VkAllocationCallbacks* allocator,
                                                                   VkPipeline* pipelines)
{
    REAL(vkCreateComputePipelines);
    const VkResult result = real(device, cache, count, infos, allocator, pipelines);

    if (result == VK_SUCCESS) live[VulkanCounts::Pipelines] += count;

    return result;
}

extern "C" VKAPI_ATTR VkResult VKAPI_CALL vkAllocateMemory(VkDevice device, const VkMemoryAllocateInfo* info, const VkAllocationCallbacks* allocator,
                                                           VkDeviceMemory* memory)
{
    REAL(vkAllocateMemory);
    const VkResult result = real(device, info, allocator, memory);

    if (result == VK_SUCCESS)
    {
        std::lock_guard<std::mutex> lock(sizesMutex);

        ++live[VulkanCounts::MemoryBlocks];
        live[VulkanCounts::MemoryBytes] += static_cast<long long>(info->allocationSize);
        memorySizes[*memory] = info->allocationSize;
    }

    return result;
}

extern "C" VKAPI_ATTR void VKAPI_CALL vkFreeMemory(VkDevice device, VkDeviceMemory memory, const VkAllocationCallbacks* allocator)
{
    REAL(vkFreeMemory);

    if (memory != VK_NULL_HANDLE)
    {
        std::lock_guard<std::mutex> lock(sizesMutex);

        --live[VulkanCounts::MemoryBlocks];
        live[VulkanCounts::MemoryBytes] -= static_cast<long long>(memorySizes[memory]);
        memorySizes.erase(memory);
    }

    real(device, memory, allocator);
}
