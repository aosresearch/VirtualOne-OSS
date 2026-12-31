#pragma once

#include "Mdss.hpp"
#include "Scanout.hpp"
#include "Types.hpp"

namespace GpuVulkanScanout
{
#if defined(__linux__) && defined(DM2Q_ENABLE_VULKAN)
    bool Available();
    Types::Status Compose(const Mdss::Composition& composition, Types::U8* rgba, Types::U64 capacity, Scanout::Report& report);
#else
    inline bool Available() { return false; }
    inline Types::Status Compose(const Mdss::Composition&, Types::U8*, Types::U64, Scanout::Report&) { return Types::Status::Unsupported; }
#endif
}
