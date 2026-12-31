#pragma once

#include <cstdint>
#include <cstring>

// Resolves how far a running ARM64 Linux kernel sits above its link address when KASLR is active.
namespace Kaslr
{
    constexpr uint64_t STEP = 0x200000ULL;
    constexpr uint64_t MAX_SLIDE = 0x4000000000ULL;
    constexpr uint64_t KERNEL_HALF = 0xFFFFFF8000000000ULL;

    template <typename Read>
    bool IsInitTask(uint64_t task, uint32_t commOffset, uint32_t tasksOffset, Read& read)
    {
        char comm[10] = {};
        uint64_t next = 0;
        return read(task + commOffset, comm, sizeof(comm)) && std::memcmp(comm, "swapper", 7) == 0 &&
               (comm[7] == '\0' || comm[7] == '/') &&
               read(task + tasksOffset, &next, sizeof(next)) && next >= KERNEL_HALF;
    }

    template <typename Read>
    bool FindSlide(uint64_t linkInitTask, uint32_t commOffset, uint32_t tasksOffset, uint64_t hint, Read read, uint64_t& slide)
    {
        if (linkInitTask < KERNEL_HALF || commOffset == 0 || tasksOffset == 0) return false;
        if (IsInitTask(linkInitTask + hint, commOffset, tasksOffset, read)) { slide = hint; return true; }
        for (uint64_t at = 0; at < MAX_SLIDE && linkInitTask + at >= linkInitTask; at += STEP)
        {
            if (IsInitTask(linkInitTask + at, commOffset, tasksOffset, read)) { slide = at; return true; }
        }
        return false;
    }
}
