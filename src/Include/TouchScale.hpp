#pragma once

#include "Types.hpp"

// Maps the pixels a control client sees to the touch controller's 0..RANGE positions.
namespace TouchScale
{
    static constexpr Types::U32 RANGE = 4095;

    struct Size
    {
        Types::U32 width;
        Types::U32 height;
    };

    // A phone can drive its panel below the native size (a 1440x3200 panel at 1080x2400), and the framebuffer then has
    // that size. A frame of another shape is a partial update, not a mode, so the panel's own size applies.
    constexpr Size Space(Size frame, Size panel)
    {
        const bool wholePanel = frame.width != 0u && frame.width <= panel.width &&
                                static_cast<Types::U64>(frame.width) * panel.height == static_cast<Types::U64>(frame.height) * panel.width;
        return wholePanel ? frame : panel;
    }

    constexpr Types::U32 Position(int pixel, Types::U32 extent)
    {
        if (pixel <= 0) return 0;
        if (static_cast<Types::U32>(pixel) >= extent) return RANGE;
        return static_cast<Types::U32>(pixel) * RANGE / (extent - 1);
    }
}
