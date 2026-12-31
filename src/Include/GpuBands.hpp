#pragma once

#include "Types.hpp"

namespace GpuBands
{
    static constexpr Types::U32 MAX_THREADS = 16u;
    static constexpr Types::U32 RESERVED_HOST_THREADS = 4u;
    // Reserve 8 CPUs for the guest's 8-core CPU topology (not Types::NUM_CORES=16 max slot ceiling),
    // so a 12-CPU cgroup quota (DM2Q_CPU_MAX_PCT=1200 on dm2q) retains 4 shading threads instead of 1.
    static constexpr Types::U32 RESERVED_QUOTA_CPUS = 8u;
    static constexpr Types::U32 DEFAULT_THREADS = 8u;
    static constexpr const char* THREADS_ENV = "DM2Q_GPU_THREADS";

    using Job = void (*)(void* context, Types::U32 band);

    void Start();
    void Stop();
    Types::U32 Count();
    void Run(Types::U32 bands, Job job, void* context);
}
