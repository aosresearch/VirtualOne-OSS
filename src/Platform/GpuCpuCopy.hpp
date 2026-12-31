#pragma once

#include "GpuMetalMsl.hpp"
#include "Types.hpp"

// COPY_KERNEL and FILL_KERNEL of GpuVulkanGlsl.cpp on the host's CPU, for a Vulkan that runs there anyway (Lavapipe).
//
// `pages` is the table that the kernels read through binding 1: one entry for each 4 KiB page, 0 where nothing is mapped. The
// device addresses in it must be host pointers, which GpuVulkan.cpp checks for every buffer. The result is the kernels', byte
// for byte: an unreadable source texel copies as zeroes, and an unmapped destination is skipped.
//
// The kernels run their texels in no particular order, so a copy between overlapping rectangles is as undefined here as there.
namespace GpuCpuCopy
{
    static constexpr Types::U32 MAX_THREADS = 4u;

    // Threads that help the one that copies. Only one thread at a time may use a pool, and it must outlive the call.
    class Pool
    {
    public:
        // `threads` counts the caller, so 1 starts none.
        explicit Pool(Types::U32 threads);
        ~Pool();
        Pool(const Pool&) = delete;
        Pool& operator=(const Pool&) = delete;

        struct State;
        State* const state;
    };

    // At most MAX_THREADS, and at most half of the CPUs that the host and the cgroup give this process.
    Types::U32 DefaultThreads();

    // With a pool, large operations are cut into strips of rows. A copy whose surfaces share pages is not.
    void Copy(const GpuMetalMsl::CopyParams& params, const Types::U64* pages, Pool* pool = nullptr);
    void Fill(const GpuMetalMsl::FillParams& params, const Types::U64* pages, Pool* pool = nullptr);

    // One texel at a time, line for line what the kernels do. Copy() and Fill() use these where no fast path fits, and the
    // tests compare the fast paths with them.
    void CopyTexels(const GpuMetalMsl::CopyParams& params, const Types::U64* pages);
    void FillTexels(const GpuMetalMsl::FillParams& params, const Types::U64* pages);

    Types::U64 OffsetOf(const GpuMetalMsl::SurfaceLayout& surface, Types::U32 x, Types::U32 y);
}
