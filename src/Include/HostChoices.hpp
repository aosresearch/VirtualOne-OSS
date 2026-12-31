#pragma once

#include "Types.hpp"

#include <cstring>

#include <unistd.h>

// Defaults that depend on the host the emulator runs on. The choices are functions of their arguments, so that a test can make them all.
namespace HostChoices
{
    static constexpr const char* HOSTLINK_FIFO_ENV = "DM2Q_HOSTLINK_PIO";

    struct HostLink
    {
        bool dma;
        const char* reason;
    };

    // How the devicetree of a cold boot describes hostlinkd's serial port. A setting of "0" or "1" always wins.
    // The reason must not name PIO or DMA: scripts look for these words in the log line.
    inline HostLink ChooseHostLink(const char* setting)
    {
        if (setting != nullptr && std::strcmp(setting, "1") == 0) return { false, "DM2Q_HOSTLINK_PIO=1" };
        if (setting != nullptr && std::strcmp(setting, "0") == 0) return { true, "DM2Q_HOSTLINK_PIO=0" };

        return { true, "the default" };
    }

    // The mode a cold boot's devicetree gives hostlinkd's port. Linux 5.15 on SM8550 has one driver for each mode.
    // AdbPipe says what the driver really chose.
    inline const char* HostLinkMode(bool treeHasDma)
    {
        return treeHasDma ? "DMA" : "PIO";
    }

    inline bool HasNvidiaDevice()
    {
        return access("/dev/nvidiactl", F_OK) == 0;
    }
}
