#pragma once

#include "Irq.hpp"
#include "Smmu.hpp"
#include "Types.hpp"

#include <atomic>
#include <mutex>
#include <string>
#include <vector>

namespace Scanout { struct Report; }

namespace Mdss
{
    static constexpr Types::U32 REGION_COUNT = 8u;

    static constexpr Types::U32 UNSECURE_STREAM_ID = 0x1C00u;
    static constexpr Types::U32 SECURE_STREAM_ID = 0x1C01u;
    static constexpr Types::U8 UNREACHABLE_FILL = 0x20u;

    static constexpr Types::U32 REFRESH_HZ = 60u;
    static constexpr Types::U64 VSYNC_PERIOD_NANOS = 1000000000ull / REFRESH_HZ;
    static constexpr Types::U32 HIGH_SPEED_REFRESH_HZ = 120u;
    static constexpr Types::U64 HIGH_SPEED_VSYNC_PERIOD_NANOS = 1000000000ull / HIGH_SPEED_REFRESH_HZ;
    static constexpr const char* DSI_TRACE_ENV = "DM2Q_DSI_TRACE";
    static constexpr const char* TIMING_TRACE_ENV = "DM2Q_MDSS_TRACE";
    static constexpr Types::U32 DSI_TRACE_BYTES = 24u;
    static constexpr Types::U8 PANEL_REFRESH_REGISTER = 0x60u;
    static constexpr Types::U8 PANEL_REFRESH_NORMAL = 0x08u;
    static constexpr Types::U8 PANEL_TE_REGISTER = 0xB9u;
    static constexpr Types::U32 PANEL_TE_GPIO = 86u;

    static constexpr Types::U32 PANEL_TE_SKIP_INDEX = 2u;
    static constexpr Types::U8 PANEL_TE_ENABLE = 0x01u;
    static constexpr Types::U8 PANEL_TE_SKIP_MASK = 0x7Fu;
    static constexpr Types::U32 VSYNC_CATCHUP_LIMIT = 4u;
    static constexpr Types::U64 STATS_INTERVAL_NANOS = 5000000000ull;
    static constexpr Types::U64 ENGINE_MAX_WAIT_NANOS = 4000000ull;
    static constexpr Types::U64 ENGINE_MIN_WAIT_NANOS = 200000ull;
    // How often the engine thread looks after the interrupts while every snapshot slot is taken.
    static constexpr Types::U64 ENGINE_SLOT_WAIT_NANOS = 1000000ull;
    static constexpr Types::U32 DEFERRED_TRANSFER_SLOTS = 4u;
    static constexpr Types::U64 COMPOSE_NOW_WAIT_NANOS = 1000000000ull;
    static constexpr Types::U64 COMPOSE_NOW_QUEUED_WAIT_NANOS = 100000000ull;
    static constexpr Types::U32 MIN_DIMENSION = 8u;
    static constexpr Types::U32 MAX_DIMENSION = 8192u;

    static constexpr Types::U32 SDE_HW_VERSION = 0x90000000u;
    static constexpr Types::U32 UBWC_DEC_HW_VERSION = 0x40000000u;


    static constexpr Types::U64 MDSS_HW_VERSION = 0x0000ull;
    static constexpr Types::U64 MDSS_HW_INTR_STATUS = 0x0010ull;
    static constexpr Types::U64 MDSS_UBWC_DEC_HW_VERSION = 0x0058ull;
    static constexpr Types::U32 IRQ_SOURCE_MDP = 1u << 0;
    static constexpr Types::U32 IRQ_SOURCE_DSI0 = 1u << 4;
    static constexpr Types::U32 IRQ_SOURCE_DSI1 = 1u << 5;

    static constexpr Types::U64 MDP_HW_VERSION = 0x0000ull;
    static constexpr Types::U64 MDP_DISP_INTF_SEL = 0x0004ull;
    static constexpr Types::U64 MDP_INTR2_EN = 0x0008ull;
    static constexpr Types::U64 MDP_INTR2_STATUS = 0x000Cull;
    static constexpr Types::U64 MDP_INTR_EN = 0x0010ull;
    static constexpr Types::U64 MDP_INTR_STATUS = 0x0014ull;
    static constexpr Types::U64 MDP_INTR_CLEAR = 0x0018ull;
    static constexpr Types::U64 MDP_HIST_INTR_EN = 0x001Cull;
    static constexpr Types::U64 MDP_HIST_INTR_STATUS = 0x0020ull;
    static constexpr Types::U64 MDP_HIST_INTR_CLEAR = 0x0024ull;
    static constexpr Types::U64 MDP_INTR2_CLEAR = 0x002Cull;
    static constexpr Types::U64 MDP_INTF_INTR_EN = 0x01C0ull;
    static constexpr Types::U64 MDP_INTF_INTR_STATUS = 0x01C4ull;
    static constexpr Types::U64 MDP_INTF_INTR_CLEAR = 0x01C8ull;
    static constexpr Types::U64 MDP_PERIPH_TOP0 = 0x0380ull;
    static constexpr Types::U64 MDP_TOP_WINDOW = 0x1000ull;
    static constexpr Types::U32 MDP_TOP_WORDS = 0x488u / 4u;

    static constexpr Types::U64 MDP_CTL0_OFFSET = 0x15000ull;
    static constexpr Types::U64 MDP_CTL_STRIDE = 0x1000ull;
    static constexpr Types::U32 MDP_CTL_COUNT = 6u;
    static constexpr Types::U32 MDP_CTL_WORDS = 0x1000u / 4u;
    static constexpr Types::U64 CTL_LAYER = 0x0000ull;
    static constexpr Types::U64 CTL_LAYER_LM5 = 0x0024ull;
    static constexpr Types::U64 CTL_TOP = 0x0014ull;
    static constexpr Types::U64 CTL_FLUSH = 0x0018ull;
    static constexpr Types::U64 CTL_START = 0x001Cull;
    static constexpr Types::U64 CTL_SW_RESET = 0x0030ull;
    static constexpr Types::U64 CTL_STATUS = 0x0064ull;
    static constexpr Types::U32 CTL_STATUS_IDLE = 1u << 0; // no frame is waiting or on the link
    static constexpr Types::U64 CTL_LAYER_EXT = 0x0040ull;
    static constexpr Types::U64 CTL_LAYER_EXT2 = 0x0070ull;
    static constexpr Types::U64 CTL_LAYER_EXT3 = 0x00A0ull;
    static constexpr Types::U64 CTL_LAYER_EXT4 = 0x00B8ull;
    static constexpr Types::U64 CTL_PREPARE = 0x00D0ull;
    static constexpr Types::U64 CTL_INTF_ACTIVE = 0x00F4ull;
    static constexpr Types::U64 CTL_FETCH_PIPE_ACTIVE = 0x00FCull;
    static constexpr Types::U32 CTL_TOP_COMMAND_MODE = 1u << 17;
    static constexpr Types::U32 CTL_MIXER_BORDER_OUT = 1u << 24;
    static constexpr Types::U32 CTL_LAYER_WORDS = 5u;

    static constexpr Types::U64 MDP_LM0_OFFSET = 0x44000ull;
    static constexpr Types::U64 MDP_LM_STRIDE = 0x1000ull;
    static constexpr Types::U32 MDP_LM_COUNT = 6u;
    static constexpr Types::U32 LM_WORDS = 0x400u / 4u;
    static constexpr Types::U64 LM_OP_MODE = 0x0000ull;
    static constexpr Types::U64 LM_OUT_SIZE = 0x0004ull;
    static constexpr Types::U64 LM_BORDER_COLOR_0 = 0x0008ull;
    static constexpr Types::U64 LM_BORDER_COLOR_1 = 0x0010ull;
    static constexpr Types::U32 LM_OP_MODE_RIGHT_MIXER = 1u << 31;
    static constexpr Types::U32 LM_BLEND_STAGES = 11u;
    static constexpr Types::U64 LM_BLEND_STAGE_BASES[LM_BLEND_STAGES] =
    {
        0x020ull, 0x038ull, 0x050ull, 0x068ull, 0x080ull, 0x098ull, 0x0B0ull, 0x0C8ull, 0x0E0ull, 0x0F8ull, 0x110ull
    };
    static constexpr Types::U64 LM_BLEND_OP = 0x00ull;
    static constexpr Types::U64 LM_BLEND_CONST_ALPHA = 0x04ull;
    static constexpr Types::U64 LM_FILL_COLOR_0 = 0x08ull;
    static constexpr Types::U64 LM_FILL_COLOR_1 = 0x0Cull;
    static constexpr Types::U64 LM_FILL_SIZE = 0x10ull;
    static constexpr Types::U64 LM_FILL_XY = 0x14ull;
    static constexpr Types::U32 LM_BLEND_COLOR_FILL = 1u << 16;

    static constexpr Types::U64 MDP_INTF0_OFFSET = 0x34000ull;
    static constexpr Types::U64 MDP_INTF_STRIDE = 0x1000ull;
    static constexpr Types::U32 MDP_INTF_COUNT = 4u;
    static constexpr Types::U32 MDP_INTF_WORDS = 0x1000u / 4u;
    static constexpr Types::U32 PRIMARY_INTF_INDEX = 1u;
    static constexpr Types::U32 VSYNC_BIT_BASE = 25u;
    static constexpr Types::U32 VSYNC_BIT_STEP = 2u;
    static constexpr Types::U64 INTF_TIMING_ENGINE_EN = 0x0000ull;
    static constexpr Types::U64 INTF_CONFIG = 0x0004ull;
    static constexpr Types::U64 INTF_HSYNC_CTL = 0x0008ull;
    static constexpr Types::U64 INTF_VSYNC_PERIOD_F0 = 0x000Cull;
    static constexpr Types::U64 INTF_DISPLAY_V_START_F0 = 0x001Cull;
    static constexpr Types::U64 INTF_DISPLAY_V_END_F0 = 0x0024ull;
    static constexpr Types::U64 INTF_ACTIVE_V_START_F0 = 0x002Cull;
    static constexpr Types::U64 INTF_ACTIVE_V_END_F0 = 0x0034ull;
    static constexpr Types::U64 INTF_DISPLAY_HCTL = 0x003Cull;
    static constexpr Types::U64 INTF_ACTIVE_HCTL = 0x0040ull;
    static constexpr Types::U64 INTF_POLARITY_CTL = 0x0050ull;
    static constexpr Types::U64 INTF_STATUS = 0x006Cull;
    static constexpr Types::U64 INTF_FRAME_LINE_COUNT_EN = 0x00A8ull;
    static constexpr Types::U64 INTF_FRAME_COUNT = 0x00ACull;
    static constexpr Types::U64 INTF_LINE_COUNT = 0x00B0ull;
    // SM8550 qcom,sde-intf-tear-irq-off: interface base + 0x800.
    static constexpr Types::U64 INTF_INTR_EN = 0x0800ull;
    static constexpr Types::U64 INTF_INTR_STATUS = 0x0804ull;
    static constexpr Types::U64 INTF_INTR_CLEAR = 0x0808ull;
    static constexpr Types::U64 INTF_MUX = 0x025Cull;
    static constexpr Types::U64 INTF_TEAR_CHECK_EN = 0x0284ull;
    static constexpr Types::U64 INTF_TEAR_SYNC_CONFIG_VSYNC = 0x0288ull;
    static constexpr Types::U64 INTF_TEAR_SYNC_CONFIG_HEIGHT = 0x028Cull;
    static constexpr Types::U64 INTF_TEAR_VSYNC_INIT_VAL = 0x0294ull;
    // How many lines past the start position a transfer may still begin in the running refresh (bits 15:0).
    static constexpr Types::U64 INTF_TEAR_SYNC_THRESH = 0x029Cull;
    static constexpr Types::U32 TEAR_LINE_MASK = 0xFFFFu;
    static constexpr Types::U32 TEAR_VSYNC_COUNT_MASK = 0x7FFFFu;
    static constexpr Types::U64 TEAR_VSYNC_CLOCK_HZ = 19200000ull;
    // The kernel's threshold is 4 lines, about 10 us. A phone answers the tear pulse within that; a guest whose vCPU threads share the host
    // needs a little longer, and would otherwise lose a whole refresh.
    static constexpr Types::U64 TEAR_START_SLACK_NANOS = 250000ull;

    static constexpr Types::U32 INTF_TEAR_WR_PTR = 1u << 1;
    static constexpr Types::U32 INTF_TEAR_RD_PTR = 1u << 2;
    static constexpr Types::U32 INTF_TEAR_DETECTED = 1u << 3;
    static constexpr Types::U64 INTF_VSYNC_TIMESTAMP_CTRL = 0x0210ull;
    static constexpr Types::U64 INTF_VSYNC_TIMESTAMP0 = 0x0214ull;
    static constexpr Types::U64 INTF_VSYNC_TIMESTAMP1 = 0x0218ull;
    static constexpr Types::U64 INTF_MDP_VSYNC_TIMESTAMP0 = 0x021Cull;
    static constexpr Types::U64 INTF_MDP_VSYNC_TIMESTAMP1 = 0x0220ull;
    static constexpr Types::U64 INTF_STATUS_V1 = 0x026Cull;
    static constexpr Types::U64 INTF_TEAR_LINE_COUNT = 0x02B0ull;
    static constexpr Types::U32 INTF_LINE_COUNT_STEP = 17u;

    static constexpr Types::U64 MDP_PP0_OFFSET = 0x69000ull;
    static constexpr Types::U64 MDP_PP_STRIDE = 0x1000ull;
    static constexpr Types::U32 MDP_PP_COUNT = 6u;
    static constexpr Types::U32 MDP_PP_WORDS = 0x1000u / 4u;


    static constexpr Types::U32 SSPP_COUNT = 10u;
    static constexpr Types::U64 SSPP_SPAN = 0x2000ull;
    static constexpr Types::U64 SSPP_SRC_SIZE = 0x0000ull;
    static constexpr Types::U64 SSPP_SRC_IMG_SIZE = 0x0004ull;
    static constexpr Types::U64 SSPP_SRC_XY = 0x0008ull;
    static constexpr Types::U64 SSPP_OUT_SIZE = 0x000Cull;
    static constexpr Types::U64 SSPP_OUT_XY = 0x0010ull;
    static constexpr Types::U64 SSPP_SRC0_ADDR = 0x0014ull;
    static constexpr Types::U64 SSPP_SRC1_ADDR = 0x0018ull;
    static constexpr Types::U64 SSPP_SRC2_ADDR = 0x001Cull;
    static constexpr Types::U64 SSPP_SRC3_ADDR = 0x0020ull;
    static constexpr Types::U64 SSPP_SRC_YSTRIDE0 = 0x0024ull;
    static constexpr Types::U64 SSPP_SRC_YSTRIDE1 = 0x0028ull;
    static constexpr Types::U64 SSPP_SRC_FORMAT = 0x0030ull;
    static constexpr Types::U64 SSPP_SRC_UNPACK_PATTERN = 0x0034ull;
    static constexpr Types::U64 SSPP_SRC_OP_MODE = 0x0038ull;
    static constexpr Types::U64 SSPP_SRC_CONSTANT_COLOR = 0x003Cull;
    static constexpr Types::U64 SSPP_UBWC_STATIC_CTRL = 0x0044ull;
    static constexpr Types::U64 SSPP_FETCH_CONFIG = 0x0048ull;
    static constexpr Types::U64 SSPP_SRC_ADDR_SW_STATUS = 0x0070ull;
    static constexpr Types::U64 SSPP_UBWC_STATS_DATA = 0x0080ull;
    static constexpr Types::U64 SSPP_DECIMATION_CONFIG = 0x00B4ull;
    static constexpr Types::U64 SSPP_UBWC_STATS_DATA_REC1 = 0x00B8ull;
    static constexpr Types::U64 SSPP_META_ERROR_STATUS = 0x012Cull;
    static constexpr Types::U64 SSPP_UBWC_ERROR_STATUS = 0x0138ull;
    static constexpr Types::U64 SSPP_OUT_SIZE_REC1 = 0x0160ull;
    static constexpr Types::U64 SSPP_OUT_XY_REC1 = 0x0164ull;
    static constexpr Types::U64 SSPP_SRC_XY_REC1 = 0x0168ull;
    static constexpr Types::U64 SSPP_SRC_SIZE_REC1 = 0x016Cull;
    static constexpr Types::U64 SSPP_MULTIRECT_OPMODE = 0x0170ull;
    static constexpr Types::U64 SSPP_SRC_FORMAT_REC1 = 0x0174ull;
    static constexpr Types::U64 SSPP_SRC_UNPACK_PATTERN_REC1 = 0x0178ull;
    static constexpr Types::U64 SSPP_SRC_OP_MODE_REC1 = 0x017Cull;
    static constexpr Types::U64 SSPP_SRC_CONSTANT_COLOR_REC1 = 0x0180ull;
    static constexpr Types::U64 SSPP_META_ERROR_STATUS_REC1 = 0x01C4ull;
    static constexpr Types::U64 SSPP_UBWC_ERROR_STATUS_REC1 = 0x01C8ull;
    static constexpr Types::U64 SSPP_CLK_STATUS = 0x0334ull;
    static constexpr Types::U64 SSPP_VIG_CSC_10BIT = 0x1A00ull;
    static constexpr Types::U32 SSPP_CSC_WORDS = 18u;
    static constexpr Types::U32 SSPP_WORDS = static_cast<Types::U32>(SSPP_SPAN / 4ull);
    static constexpr Types::U32 PIPE_REPORT_FIRST_WORD = 0x200u / 4u;
    static constexpr Types::U32 SSPP_VIG_COUNT = 4u;
    static constexpr Types::U32 SSPP_RECTS = 2u;

    static constexpr Types::U32 VBIF_WORDS = 0x2008u / 4u;
    static constexpr Types::U64 VBIF_XIN_HALT_CTRL0 = 0x0200ull;
    static constexpr Types::U64 VBIF_XIN_HALT_CTRL1 = 0x0204ull;
    static constexpr Types::U64 VBIF_AXI_HALT_CTRL0 = 0x0208ull;
    static constexpr Types::U64 VBIF_AXI_HALT_CTRL1 = 0x020Cull;
    static constexpr Types::U32 VBIF_XIN_HALT_ACK_SHIFT = 16u;

    static constexpr Types::U32 DSI_COUNT = 2u;
    static constexpr Types::U32 DSI_WORDS = 0x1000u / 4u;
    static constexpr Types::U64 DSI_HW_VERSION = 0x0000ull;
    static constexpr Types::U32 DSI_HW_VERSION_VALUE = 0x20040002u;
    static constexpr Types::U64 DSI_CTRL = 0x0004ull;
    static constexpr Types::U64 DSI_STATUS = 0x0008ull;
    static constexpr Types::U64 DSI_FIFO_STATUS = 0x000Cull;
    static constexpr Types::U32 DSI_FIFO_EMPTY_MASK = (1u << 12) | (1u << 16) | (1u << 20) | (1u << 24) | (1u << 28);
    static constexpr Types::U32 DSI_FIFO_STATUS_VALUE = DSI_FIFO_EMPTY_MASK;
    static constexpr Types::U64 DSI_READBACK_DATA = 0x006Cull;
    static constexpr Types::U64 DSI_READBACK_CTRL = 0x01D4ull;
    static constexpr Types::U64 DSI_COMMAND_MODE_MDP_CTRL = 0x0040ull;
    static constexpr Types::U64 DSI_COMMAND_MODE_MDP_CTRL2 = 0x01B4ull;
    static constexpr Types::U64 DSI_COMPRESSION_MODE_CTRL = 0x02A8ull;
    static constexpr Types::U64 DSI_COMPRESSION_MODE_CTRL2 = 0x02ACull;
    static constexpr Types::U32 DSI_COMPRESSION_ENABLE = 1u << 0;
    static constexpr Types::U32 DSI_COMPRESSION_PACKETS_SHIFT = 6u;
    static constexpr Types::U64 DSI_COMMAND_MODE_MDP_STREAM0_CTRL = 0x0058ull;
    static constexpr Types::U64 DSI_COMMAND_MODE_MDP_STREAM0_TOTAL = 0x005Cull;
    static constexpr Types::U32 DSI_CTRL_LANE_SHIFT = 4u;
    static constexpr Types::U32 DSI_CTRL_LANE_MASK = 0xFu;
    // The lane rate until the guest has set up the PHY.
    static constexpr Types::U64 DSI_LANE_BIT_RATE_HZ = 951080000ull;
    static constexpr Types::U64 DSI_LANE_BIT_RATE_MIN_HZ = 80000000ull;
    static constexpr Types::U64 DSI_LANE_BIT_RATE_MAX_HZ = 4500000000ull;
    static constexpr Types::U32 DSI_PIXEL_CLOCK_BYTES = 3u;
    static constexpr Types::U32 DSI_LONG_PACKET_OVERHEAD_BYTES = 6u;
    static constexpr Types::U64 DSI_ACK_ERR_STATUS = 0x0068ull;
    static constexpr Types::U64 DSI_CMD_MODE_DMA_SW_TRIGGER = 0x0090ull;
    static constexpr Types::U64 DSI_MISR_CMD_CTRL = 0x00A0ull;
    static constexpr Types::U64 DSI_MISR_VIDEO_CTRL = 0x00A4ull;
    static constexpr Types::U64 DSI_LANE_STATUS = 0x00A8ull;
    static constexpr Types::U32 DSI_LANE_STATUS_VALUE = 0x00001F00u;
    static constexpr Types::U64 DSI_LANE_SWAP_CTRL = 0x00B0ull;
    static constexpr Types::U64 DSI_DLN0_PHY_ERR = 0x00B4ull;
    static constexpr Types::U64 DSI_HS_TIMER_CTRL = 0x00BCull;
    static constexpr Types::U64 DSI_TIMEOUT_STATUS = 0x00C0ull;
    static constexpr Types::U64 DSI_INT_CTRL = 0x0110ull;
    static constexpr Types::U32 DSI_INT_DMA_DONE_STATUS = 1u << 0;
    static constexpr Types::U32 DSI_INT_DMA_DONE_ENABLE = 1u << 1;
    static constexpr Types::U64 DSI_SOFT_RESET = 0x0118ull;
    static constexpr Types::U64 DSI_PHY_SW_RESET = 0x012Cull;

    static constexpr Types::U32 DSI_PHY_WORDS = 0xA00u / 4u;
    static constexpr Types::U64 DSI_PHY_PLL_CNTRL = 0x003Cull;
    static constexpr Types::U64 DSI_PHY_ULPS_ENTRY = 0x00A4ull;
    static constexpr Types::U64 DSI_PHY_ULPS_EXIT = 0x00A8ull;
    static constexpr Types::U64 DSI_PHY_LANE_ULPS_STATUS = 0x0148ull;
    static constexpr Types::U64 DSI_PHY_LANE_STOP_STATUS = 0x014Cull;
    static constexpr Types::U32 DSI_PHY_LANE_MASK = 0x3Fu;
    static constexpr Types::U64 DSI_PHY_CMN_PHY_STATUS = 0x0140ull;
    static constexpr Types::U64 DSI_PHY_PLL_BASE = 0x0500ull;
    static constexpr Types::U64 DSI_PHY_PLL_COMMON_STATUS_ONE = 0x06B0ull;
    static constexpr Types::U64 DSI_PHY_PLL_COMMON_STATUS_TWO = 0x06B4ull;
    static constexpr Types::U32 DSI_PHY_READY = 1u << 0;

    // The PHY's PLL, which sets the lane rate: VCO = 38.4 MHz * (decimal + fraction / 2^18), divided by the output and bit clock dividers.
    static constexpr Types::U64 DSI_PHY_CLK_CFG0 = 0x0010ull;
    static constexpr Types::U64 DSI_PHY_PLL_DECIMAL = 0x05E0ull;
    static constexpr Types::U64 DSI_PHY_PLL_FRACTION_LOW = 0x05E4ull;
    static constexpr Types::U64 DSI_PHY_PLL_FRACTION_MID = 0x05E8ull;
    static constexpr Types::U64 DSI_PHY_PLL_FRACTION_HIGH = 0x05ECull;
    static constexpr Types::U64 DSI_PHY_PLL_OUTDIV_RATE = 0x0654ull;
    static constexpr Types::U64 DSI_PLL_REFERENCE_HZ = 38400000ull;
    static constexpr Types::U32 DSI_PLL_FRACTION_BITS = 18u;

    // Bits per second on one D-PHY lane. 0 while the PLL is not set up.
    constexpr Types::U64 PllLaneBitRate(Types::U32 decimal, Types::U32 fraction, Types::U32 outputDivider, Types::U32 clockConfig)
    {
        const Types::U64 bitDivider = (clockConfig & 0xFu) != 0u ? clockConfig & 0xFu : 1u;
        const Types::U64 multiplier = (static_cast<Types::U64>(decimal & 0xFFu) << DSI_PLL_FRACTION_BITS) + (fraction & 0x3FFFFu);
        const Types::U64 rate = ((DSI_PLL_REFERENCE_HZ * multiplier) >> DSI_PLL_FRACTION_BITS) / ((1ull << (outputDivider & 3u)) * bitDivider);

        return rate >= DSI_LANE_BIT_RATE_MIN_HZ && rate <= DSI_LANE_BIT_RATE_MAX_HZ ? rate : 0u;
    }

    // When a transfer kicked off at `now` starts: at once if the last tear pulse was at most `window` ago, else with the next pulse.
    constexpr Types::U64 TransferStart(Types::U64 now, Types::U64 lastTear, Types::U64 nextTear, Types::U64 window)
    {
        const bool inWindow = lastTear != 0u && now >= lastTear && now - lastTear <= window;

        return inWindow || nextTear <= now ? now : nextTear;
    }

    // A cap on the rate of the panel's vsync: 0 for none, else 1 to REFRESH_LIMIT_MAX_HZ. It belongs to the host, not to the guest, so a snapshot does not hold it.
    static constexpr Types::U32 REFRESH_LIMIT_MAX_HZ = 120u;
    inline std::atomic<Types::U32> refreshLimitHz{ 0u };

    // Display drivers give up on a vsync or a frame after about 84 ms, so no limit makes vsyncs rarer than this.
    static constexpr Types::U64 LIMITED_VSYNC_MAX_NANOS = 67000000ull;
    // From handing over a frame to its framedone interrupt, however low the limit.
    static constexpr Types::U64 LIMITED_FRAME_WINDOW_NANOS = 40000000ull;
    // While a limit is set, a late picture holds framedone back only this long, because the wait for the vsync comes on top.
    static constexpr Types::U64 LIMITED_DONE_HOLD_NANOS = 16000000ull;

    // The time between vsyncs under a limit: whole panel periods, so that they stay where the guest predicts them, and at most `longest`.
    constexpr Types::U64 LimitedPeriodNanos(Types::U64 native, Types::U32 limitHz, Types::U64 longest = LIMITED_VSYNC_MAX_NANOS)
    {
        if (limitHz == 0u || native == 0u) return native;

        const Types::U64 wanted = 1000000000ull / limitHz;
        const Types::U64 periods = (wanted + native - 1u - native / 16u) / native; // rounded up, but not for a rounding error
        const Types::U64 most = longest / native;
        const Types::U64 count = periods < most ? periods : most;

        return count > 1u ? native * count : native;
    }

    // The pulse a transfer handed over at `now` waits for: the next vsync if the frame is then done in time, else the last panel
    // period before it that still allows that. Without a limit the next vsync is never more than one period away.
    constexpr Types::U64 TransferPulse(Types::U64 now, Types::U64 nextVsync, Types::U64 native, Types::U64 transfer)
    {
        if (native == 0u || nextVsync <= now + native || nextVsync - now + transfer <= LIMITED_FRAME_WINDOW_NANOS) return nextVsync;

        const Types::U64 first = now + (nextVsync - now) % native;
        const Types::U64 spare = first - now + transfer;

        return spare >= LIMITED_FRAME_WINDOW_NANOS ? first : first + (LIMITED_FRAME_WINDOW_NANOS - spare) / native * native;
    }

    // A frame is done at its deadline, once the picture has been taken from its layers. The picture may be late (a busy host, or a
    // composition on the CPU), but a frame that is not done in about 84 ms makes the display driver of the S23+ panic. A torn picture is better.
    static constexpr Types::U64 FRAME_DONE_HOLD_NANOS = 40000000ull;
    // The same from the kickoff, where the driver's clock starts. The deadline alone is no bound: a frame that queued behind a late one
    // gets its own deadline only when that one is done, and two holds in a row are more than 84 ms.
    static constexpr Types::U64 FRAME_DONE_KICKOFF_NANOS = 40000000ull;

    // `kickoff` is 0 when it is not known.
    constexpr bool FrameDone(Types::U64 now, Types::U64 deadline, bool pictureTaken, Types::U64 kickoff = 0u)
    {
        return now >= deadline && (pictureTaken || now - deadline >= FRAME_DONE_HOLD_NANOS ||
                                   (kickoff != 0u && now >= kickoff && now - kickoff >= FRAME_DONE_KICKOFF_NANOS));
    }

    static constexpr Types::U32 RSC_WORDS = 0x4000u / 4u;
    static constexpr Types::U64 RSC_WRAPPER_CTRL = 0x0000ull;
    static constexpr Types::U32 RSC_MODE2_EN = 1u << 3;
    static constexpr Types::U64 RSC_PWR_CTRL = 0x0024ull;
    static constexpr Types::U32 RSC_PWR_COLLAPSED = 1u << 12;
    static constexpr Types::U64 RSC_WRAPPER_DEBUG_CTRL2 = 0x0050ull;
    static constexpr Types::U32 RSC_BWI_STATUS_DONE = 1u << 14;

    Types::Status RegisterAll();
    void Shutdown();

    bool IsRegistered();

    Types::U32 RegionCount();
    const char* RegionName(Types::U32 index);
    bool RegionExtent(Types::U32 index, Types::GuestPhys& base, Types::U64& size);

    Irq::Line InterruptLine();

    void ServiceVsync();
    void TriggerVsync();

    void StartEngine(std::mutex& deviceMutex);
    void StopEngine();
    bool EngineActive();
    Types::U64 TransferLineNanos();

    Types::U32 FrameCount();
    Types::U64 VsyncTimestamp();
    Types::U32 InterruptStatus();
    Types::U32 InterruptEnable();

    bool TimingEngineEnabled(Types::U32 intfIndex);
    bool IntfMode(Types::U32 intfIndex, Types::U32& width, Types::U32& height);
    void ScanoutGeometry(Types::U32& width, Types::U32& height);

    static constexpr Types::U32 MAX_LAYERS = SSPP_COUNT * SSPP_RECTS + MDP_LM_COUNT * LM_BLEND_STAGES;
    static constexpr Types::U32 BASE_STAGE = 1u;

    enum class LayerKind : Types::U8
    {
        Pipe = 0,
        ColorFill
    };

    struct Layer
    {
        LayerKind kind;
        Types::U32 mixer;
        Types::U32 pipe;
        Types::U32 rect;
        Types::U32 stage;
        Types::U64 colorAddress;
        Types::U64 metaAddress;
        Types::U32 colorPitch;
        Types::U32 metaPitch;
        Types::U64 chromaAddress;
        Types::U64 chromaMetaAddress;
        Types::U32 chromaPitch;
        Types::U32 chromaMetaPitch;
        Types::U32 csc[SSPP_CSC_WORDS];
        Types::U32 format;
        Types::U32 unpack;
        Types::U32 opMode;
        Types::U32 fetchConfig;
        Types::U32 srcX;
        Types::U32 srcY;
        Types::U32 srcWidth;
        Types::U32 srcHeight;
        Types::U32 outX;
        Types::U32 outY;
        Types::U32 outWidth;
        Types::U32 outHeight;
        Types::U32 constantColor;
        Types::U32 secureStatus;
        Types::U32 decimation;
        Types::U32 blendOp;
        Types::U32 foregroundAlpha;
        Types::U32 backgroundAlpha;
        Types::U32 fillColor0;
        Types::U32 fillColor1;
    };

    struct Mixer
    {
        Types::U32 index;
        Types::U32 opMode;
        Types::U32 width;
        Types::U32 height;
        Types::U32 originX;
        Types::U32 borderColor0;
        Types::U32 borderColor1;
        bool borderOut;
    };

    struct Composition
    {
        Types::U64 commitCount;
        Types::U64 commitNanos;
        Types::U32 ctl;
        Types::U32 ctlTop;
        Types::U32 width;
        Types::U32 height;
        Types::U32 mixerCount;
        Mixer mixers[MDP_LM_COUNT];
        Types::U32 layerCount;
        Layer layers[MAX_LAYERS];
    };

    Types::U64 CommitCount();
    Types::U64 LinkTransferNanos();
    // What the guest set the PHY's PLL to, else DSI_LANE_BIT_RATE_HZ.
    Types::U64 LaneBitRateHz();
    Types::U64 LastCommitNanos();
    std::string PanelPowerReport();
    std::string PipeRegisterReport(Types::U32 pipe);
    float PanelLuminance();
    Types::U64 QueuedSequence();
    Types::U64 ComposedSequence();
    Types::U64 ComposedCommit();

    Types::U64 WaitComposed(Types::U64 seenSequence, Types::U64 timeoutNanos);
    Types::Status ReadComposed(Composition& composition, Types::U8* rgba, Types::U64 capacity, Scanout::Report& report,
                               Types::U64& sequence);

    // Limits how often a viewer's frames are composed, so that a 120 Hz panel costs no more than the 60 fps a stream shows. Skipped commits
    // stay deferred, and the last one is composed once the guest has been quiet for a while. An interval of 0 is no limit.
    struct ComposePacer
    {
        static constexpr Types::U64 DEFAULT_INTERVAL_NANOS = 1000000000ull / 60u;

        Types::U64 interval;
        Types::U64 next;
        Types::U64 skipped = 0u; // when the last commit came that was not due

        // Asked once for each commit. One a little early still counts, or jitter would halve the rate of a 60 fps app.
        bool Due(Types::U64 now)
        {
            if (interval == 0u || now + interval / 8u >= next) return true;

            skipped = now;

            return false;
        }

        // Keeps the phase, so that 90 commits a second give 60 frames and not 45.
        void Take(Types::U64 now) { next = now > next + interval ? now + interval : next + interval; }

        // No commit has taken its place, so the last skipped one is what stays on screen. An app that draws at the full rate commits again one
        // interval after the skipped one: composing before that would push `next` past its commit, and then past every one that follows.
        bool Resting(Types::U64 now) const { return interval == 0u || now >= (next > skipped + interval ? next : skipped + interval) + interval / 2u; }
    };

    // What the viewers want of the next picture. A height of 0 is no NV12.
    struct PictureRequest
    {
        bool rgba;
        Types::U32 nv12Width;
        Types::U32 nv12Height;
        Types::U32 nv12RequestHeight; // for the viewer to tell that this is its picture
    };

    // A finished picture of the whole panel. Null pointers for what was not asked for. Only valid during the call.
    struct Picture
    {
        PictureRequest request;
        const Types::U8* rgba;
        const Types::U8* nv12;
        Types::U64 commitCount;
        Types::U64 sequence;
    };

    // Where finished pictures go, without a detour over the panel's own copy. Called without any of Mdss's locks but transferMutex.
    struct PictureSink
    {
        PictureRequest (*request)();
        void (*publish)(const Picture& picture);
        // A commit was put off because the GPU is too far behind; ComposeNow gets it.
        void (*deferred)();
        // ComposeNow(true) is done, for somebody who will look for the RGBA picture.
        void (*wanted)();
    };

    void SetPictureSink(const PictureSink* sink);

    // Lazy scanout. While `probe` returns false, commits complete normally but their pixels are not composed.
    // `onCommit` runs for every commit. Both run under the device lock and must not block. Null removes a hook.
    void SetScanoutDemandProbe(bool (*probe)(), void (*onCommit)(bool skipped));
    // Composes whatever was skipped and waits for it. True when the panel pixels match the latest commit.
    bool ComposeNow(bool publish = true);

    bool LatchedComposition(Composition& composition);
    bool DisplayComposition(Composition& composition);
    Types::Status ReadDisplay(const Composition& composition, Types::U8* rgba, Types::U64 capacity, Scanout::Report& report);

    // The S6E3FAC panel retains pixels outside a DCS update region.
    static constexpr Types::U32 DCS_PANEL_WIDTH = 1080u;
    static constexpr Types::U32 DCS_PANEL_HEIGHT = 2340u;
    // Line counter modulus until the guest programs a mode.
    static constexpr Types::U32 UNPROGRAMMED_LINES = 1920u;

    Types::U32 PanelWidth();
    Types::U32 PanelHeight();
    Types::U64 PanelBytes();

    static constexpr Types::U32 PANEL_SAMPLE_STRIDE_BYTES = 4u * 997u;
    static constexpr Types::U8 PANEL_POWER_LIT = 0x14u;
    static constexpr Types::U8 PANEL_HLPM_LEVEL_MASK = 0x07u;
    static constexpr Types::U32 PANEL_BRIGHTNESS_MAX = 0x7FFu;
    static constexpr Types::U32 PANEL_PEAK_NITS = 1000u;
    static constexpr Types::U32 PANEL_REFERENCE_NITS = 200u;
    static constexpr Types::U32 PANEL_HLPM_NITS = 30u;
    static constexpr Types::U32 DSI_COMMAND_BYTES = 4096u;
    // The panel's pixels are saved separately.
    struct PanelState
    {
        Types::U8 fifo[DSI_COUNT][DSI_COMMAND_BYTES];
        Types::U32 fifoLength[DSI_COUNT];
        Types::U8 registers[DSI_COUNT][256][256];
        Types::U16 registerOffset[DSI_COUNT][256];
        Types::U16 returnBytes[DSI_COUNT];
        Types::U32 x, y, width, height, roiMask;
        Types::U32 status;
        Types::U32 valid;
    };

    static constexpr Types::U32 SCANOUT_CACHE_PAGES = 256u;
    static constexpr Types::U32 SOURCE_SNAPSHOT_SLOTS = 3u;
    static constexpr Types::U32 SOURCE_SNAPSHOT_SPANS = 64u;
    static constexpr Types::U64 SOURCE_SNAPSHOT_MAX_SPAN_BYTES = 0x4000000ull;

    struct SourcePage
    {
        Smmu::Mapping mapping;
        Types::GuestPhys physical;
        bool readable;
    };

    struct SourceSpan
    {
        Types::U64 firstPage;
        Types::U64 pageCount;
        Types::U64 pageIndex;
    };

    struct SourceSnapshot
    {
        Types::U32 spanCount;
        SourceSpan spans[SOURCE_SNAPSHOT_SPANS];
        std::vector<SourcePage> pages;
        std::vector<Types::U8> bytes;
    };

    struct ScanoutPageCache
    {
        Types::U64 page[SCANOUT_CACHE_PAGES];
        Types::GuestPhys physical[SCANOUT_CACHE_PAGES];
        Smmu::Mapping mapping[SCANOUT_CACHE_PAGES];
        bool valid[SCANOUT_CACHE_PAGES];
        const SourceSnapshot* snapshot;
    };

    void ClearSourceSnapshot(SourceSnapshot& snapshot);
    bool CaptureSourceSpan(SourceSnapshot& snapshot, Types::U64 deviceAddress, Types::U64 length);
    Types::U64 SourceSnapshotBytes(const SourceSnapshot& snapshot);

    Smmu::Mapping ScanoutPhysical(Types::U64 deviceAddress, Types::GuestPhys& physical);
    const Types::U8* MapScanout(ScanoutPageCache* cache, Types::U64 deviceAddress, Types::U64 length, Smmu::Mapping& mapping,
                                Types::GuestPhys& physical);
    Types::U32 FetchScanout(Types::U64 deviceAddress, Types::U8* destination, Types::U64 length, Types::U8* reachable,
                            Smmu::Mapping& firstMapping, Types::GuestPhys& firstPhysical);
    Types::U32 FetchScanoutCached(ScanoutPageCache& cache, Types::U64 deviceAddress, Types::U8* destination, Types::U64 length,
                                  Types::U8* reachable, Smmu::Mapping& firstMapping, Types::GuestPhys& firstPhysical);

    Types::U32 TranslatedScanoutPages();
    Types::U32 UnreachableScanoutPages();

    bool RscCollapsed();
    Types::U32 DsiInterruptControl(Types::U32 controller);

    struct PendingTransfer
    {
        Types::U64 deadline;
        Types::U32 interfaces;
        Types::U32 pingpongs;
    };


    struct SavedState
    {
        PanelState panel;
        PendingTransfer transfers[MDP_CTL_COUNT];
        Types::U64 vsyncTimestamp;
        Types::U64 nextVsyncNanos;
        Types::U64 commitCount;
        Types::U64 commitNanos;
        Types::U32 mdpTopRegs[MDP_TOP_WORDS];
        Types::U32 ctlRegs[MDP_CTL_COUNT][MDP_CTL_WORDS];
        Types::U32 intfRegs[MDP_INTF_COUNT][MDP_INTF_WORDS];
        Types::U32 ppRegs[MDP_PP_COUNT][MDP_PP_WORDS];
        Types::U32 vbifRegs[VBIF_WORDS];
        Types::U32 dsiRegs[DSI_COUNT][DSI_WORDS];
        Types::U32 dsiPhyRegs[DSI_COUNT][DSI_PHY_WORDS];
        Types::U32 rscRegs[RSC_WORDS];
        Types::U32 ssppRegs[SSPP_COUNT][SSPP_WORDS];
        Types::U32 lmRegs[MDP_LM_COUNT][LM_WORDS];
        Types::U32 latchedSspp[SSPP_COUNT][SSPP_WORDS];
        Types::U32 latchedLm[MDP_LM_COUNT][LM_WORDS];
        Types::U32 latchedCtl[MDP_CTL_WORDS];
        Types::U32 latchedCtlIndex;
        Types::U32 intrEnable;
        Types::U32 intrStatus;
        Types::U32 intr2Enable;
        Types::U32 intr2Status;
        Types::U32 intfIntrEnable[MDP_INTF_COUNT];
        Types::U32 intfIntrStatus[MDP_INTF_COUNT];
        Types::U32 intfTimingEnable[MDP_INTF_COUNT];
        Types::U32 mdpIntfIntrEnable;
        Types::U32 frameCount;
        Types::U32 rscCollapsed;
        Types::U32 dsiPortIndex[DSI_COUNT];
        Types::U32 phyPortIndex[DSI_COUNT];
    };

    // A snapshot stores PanelBytes() of RGBA followed by SavedState. The panel keeps pixels outside a DCS update region,
    // so they cannot be recomposed. Both calls expect exactly PanelBytes() of pixels.
    void SaveState(SavedState& state, Types::U8* pixels, Types::U64 pixelBytes);
    bool RestoreState(const SavedState& state, const Types::U8* pixels, Types::U64 pixelBytes);
    // The field that makes RestoreState refuse the state, and its value. Empty if it takes the state. Changes nothing.
    std::string StateRefusal(const SavedState& state, const Types::U8* pixels, Types::U64 pixelBytes);
}

// The GPU's side of a picture that is still being made when the guest gets its layers back. Implemented by GpuVulkan.cpp.
namespace ScanoutRing
{
    static constexpr Types::U32 SLOTS = 3u;
    static constexpr Types::U32 NONE = ~0u;
    // How long to wait for a free slot, and for the GPU to finish one. A GPU that takes longer is given up on.
    static constexpr Types::U64 SLOT_WAIT_NANOS = 100000000ull;
    static constexpr Types::U64 FINISH_WAIT_NANOS = 10000000000ull;

#if defined(__linux__) && defined(DM2Q_ENABLE_VULKAN)
    // Composes on the GPU into `slot`, which must be free. On success the guest may reuse the layers at once: every page was either copied
    // here or is read by commands that run before any later ones.
    bool Submit(Types::U32 slot, const Mdss::Composition& composition, const Mdss::PictureRequest& request, Scanout::Report& report);
    // Waits for it and gives its pixels, which stay valid until the slot's next Submit.
    bool Finish(Types::U32 slot, Types::U64 timeoutNanos, Mdss::Picture& picture);
    // Copies the RGBA picture of a finished slot, from the GPU's memory if nobody had asked for it.
    bool ReadRgba(Types::U32 slot, Types::U8* rgba, Types::U64 bytes);
#else
    inline bool Submit(Types::U32, const Mdss::Composition&, const Mdss::PictureRequest&, Scanout::Report&) { return false; }
    inline bool Finish(Types::U32, Types::U64, Mdss::Picture&) { return false; }
    inline bool ReadRgba(Types::U32, Types::U8*, Types::U64) { return false; }
#endif
}
