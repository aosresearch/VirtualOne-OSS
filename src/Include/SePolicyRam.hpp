#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

// Scoped in-RAM SELinux binary policy augmentation and hostlinkd guest-worker elevation.
// Leaves disk.img, system, vendor, boot, and vbmeta unmodified and keeps SELinux Enforcing.
namespace SePolicyRam
{
    static constexpr int DEBUG_HANDLER_PRIORITY = 30;

    void Register();

    bool ConfigurePolicy(const char* policyPath, const char* metaPath = nullptr);
    bool ConfigureProfile(const char* profileJsonPath);

    bool IsEnabled();
    bool IsSwapped();
    size_t StockBytes();
    size_t PolicyBytes();
    uint32_t DomainTypeVal();
    std::string DomainName();
    uint64_t ElevatedCount();

    // Control commands:
    //   `sepolicy-ram status`
    //   `elevate-pid <pid> [sid=<u32>]`
    std::string StatusReport();
    bool ElevatePid(uint32_t pid, uint32_t explicitSid, std::string& summary, std::string& error);
}
