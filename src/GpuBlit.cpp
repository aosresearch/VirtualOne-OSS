#include "GpuBlit.hpp"

#include "GpuMetal.hpp"
#include "GpuMetalMsl.hpp"
#include "GpuRegs.hpp"
#include "GpuSurface.hpp"
#include "HostGpu.hpp"
#include "Log.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

static GpuBlit::Counters counters;
static Types::U32 unsupportedLog;

static void Unsupported(const char* why, Types::U32 detail)
{
    ++counters.unsupported;

    if (unsupportedLog >= 16u) return;

    ++unsupportedLog;

    LOG_WARN(Log::Category::Device, "gpu: 2d blit not executed: %s (0x%x)", why, detail);
}

static Types::U64 Join(const Types::U32* regs, Types::U32 low)
{
    return static_cast<Types::U64>(regs[low]) | (static_cast<Types::U64>(regs[low + 1u]) << 32);
}

static float Fixed(Types::U32 value)
{
    const Types::I32 field = static_cast<Types::I32>((value >> 8) << 15) >> 15;

    return static_cast<float>(field) + static_cast<float>(value & 0xFFu) / 256.0f;
}

static bool DestinationView(const Types::U32* regs, const GpuMemory::Space& space, Types::U32 height, Surface::View& view)
{
    const Types::U32 info = regs[GpuRegs::RB_A2D_DEST_BUFFER_INFO];
    const Types::U32 format = info & 0xFFu;
    const Types::U32 bytes = GpuSurface::BytesPerPixel(format);
    const Types::U32 pitch = (regs[GpuRegs::RB_A2D_DEST_BUFFER_PITCH] & 0xFFFFu) << 6;

    if (bytes == 0u || pitch == 0u)
    {
        Unsupported("destination format", info);

        return false;
    }

    const GpuSurface::Target target = GpuSurface::SystemTarget(format, (info >> 8) & 3u, (info >> 10) & 3u, ((info >> 12) & 1u) != 0u,
                                                               (info >> 14) & 3u, Join(regs, GpuRegs::RB_A2D_DEST_BUFFER_BASE), pitch,
                                                               Join(regs, GpuRegs::RB_A2D_DEST_FLAG_BUFFER_BASE),
                                                               (regs[GpuRegs::RB_A2D_DEST_FLAG_BUFFER_PITCH] & 0x7FFu) << 6,
                                                               std::min(pitch / bytes, Surface::MAX_DIMENSION), height);

    return GpuSurface::Open(target, space, view, "2d blit destination");
}

static bool SourceIsGmem(const Types::U32* regs)
{
    const Types::U64 base = Join(regs, GpuRegs::TPL1_A2D_SRC_TEXTURE_BASE);

    return ((regs[GpuRegs::TPL1_A2D_SRC_TEXTURE_INFO] >> 8) & 3u) == GpuRegs::TILE6_2 && base < GpuExec::GMEM_BYTES;
}

static bool SourceView(const Types::U32* regs, const GpuMemory::Space& space, Surface::View& view)
{
    const Types::U32 info = regs[GpuRegs::TPL1_A2D_SRC_TEXTURE_INFO];
    const Types::U32 size = regs[GpuRegs::TPL1_A2D_SRC_TEXTURE_SIZE];
    const Types::U32 format = info & 0xFFu;

    if (SourceIsGmem(regs))
    {
        const Types::U32 bytes = GpuSurface::BytesPerPixel(format);
        const Types::U32 pitch = (regs[GpuRegs::TPL1_A2D_SRC_TEXTURE_PITCH] >> 3) & 0x1FFFFFu;
        const Types::U32 offset = regs[GpuRegs::TPL1_A2D_SRC_TEXTURE_BASE];
        const Types::U32 bin = regs[GpuRegs::GRAS_SC_BIN_CNTL];

        if (bytes == 0u || pitch == 0u || ((info >> 12) & 1u) != 0u)
        {
            Unsupported("gmem source format", info);

            return false;
        }

        const GpuSurface::Target target = GpuSurface::GmemTarget(format, offset, pitch / bytes, ((bin >> 8) & 0x7Fu) << 4);

        return GpuSurface::Open(target, space, view, "2d blit gmem source");
    }

    const Types::U32 tileMode = (info >> 8) & 3u;
    const bool ubwc = ((info >> 12) & 1u) != 0u;
    const Types::U32 startOffsetTexels = (tileMode == Surface::TILE6_LINEAR && !ubwc) ? ((regs[GpuRegs::TPL1_A2D_BLT_CNTL] >> 16) & 0x3Fu) : 0u;
    const Types::U64 srcBase = Join(regs, GpuRegs::TPL1_A2D_SRC_TEXTURE_BASE) +
                               static_cast<Types::U64>(startOffsetTexels) * GpuSurface::BytesPerPixel(format);
    const Types::U32 samples = 1u << ((info >> 14) & 3u);
    const Types::U32 wideFormat = samples > 1u ? GpuSurface::MultisampleFormat(format, samples) : format;

    if (wideFormat == 0u)
    {
        Unsupported("multisampled source format", info);

        return false;
    }

    const GpuSurface::Target target = GpuSurface::SystemTarget(wideFormat, tileMode, samples > 1u ? 0u : (info >> 10) & 3u, ubwc, 0u, srcBase,
                                                               (regs[GpuRegs::TPL1_A2D_SRC_TEXTURE_PITCH] >> 3) & 0x1FFFFFu,
                                                               Join(regs, GpuRegs::TPL1_A2D_SRC_TEXTURE_FLAG_BASE),
                                                               (regs[GpuRegs::TPL1_A2D_SRC_TEXTURE_FLAG_PITCH] & 0xFFu) << 6, size & 0x7FFFu,
                                                               (size >> 15) & 0x7FFFu);

    return GpuSurface::Open(target, space, view, "2d blit source");
}

static bool MetalCopy(const GpuMemory::Space& space, Surface::View& source, Types::U32 sourceX, Types::U32 sourceY, Surface::View& destination,
                      Types::U32 x, Types::U32 y, Types::U32 width, Types::U32 height, Types::U32 samples, Types::U32 mode)
{
    if (!GpuMetal::Enabled()) return false;
    const Types::U32 columns = source.bytesPerPixel == destination.bytesPerPixel ? samples : 1u;

    if (!Types::IsOk(Surface::BeginRead(source, sourceX * columns, sourceY, width * columns, height))) return false;
    if (!Types::IsOk(Surface::BeginWrite(destination, x, y, width, height))) return false;

    return GpuMetal::Copy(space, source, sourceX, sourceY, destination, x, y, width, height, samples, 1u, mode);
}

static bool MetalFill(const GpuMemory::Space& space, Surface::View& destination, Types::U32 x, Types::U32 y, Types::U32 width,
                      Types::U32 height, const float rgba[4])
{
    if (!GpuMetal::Enabled()) return false;
    if (!Types::IsOk(Surface::BeginWrite(destination, x, y, width, height))) return false;

    Types::U8 packed[16] = {};

    Surface::PackColor(destination.desc.format, rgba, packed);

    return GpuMetal::Fill(space, destination, x, y, width, height, packed, (1u << destination.bytesPerPixel) - 1u);
}

static bool Fill(const GpuMemory::Space& space, const Types::U32* regs, Surface::View& destination, Types::U32 x, Types::U32 y,
                 Types::U32 width, Types::U32 height, Types::U32 control)
{
    const Types::U32 inputFormat = (control >> 24) & 7u;

    if (inputFormat != 0u)
    {
        Unsupported("solid fill in a non-unorm8 intermediate format", control);

        return false;
    }

    float rgba[4];

    for (Types::U32 component = 0; component < 4u; ++component)
    {
        rgba[component] = static_cast<float>(regs[GpuRegs::RB_A2D_CLEAR_COLOR_DW0 + component] & 0xFFu) / 255.0f;
    }

    if (MetalFill(space, destination, x, y, width, height, rgba))
    {
        ++counters.fills;
        counters.pixels += static_cast<Types::U64>(width) * height;

        return true;
    }

    GpuMetal::Flush();

    if (!Types::IsOk(Surface::Fill(destination, x, y, width, height, rgba)))
    {
        ++counters.refused;
        Unsupported(Surface::LastError(), control);

        return false;
    }

    ++counters.fills;
    counters.pixels += static_cast<Types::U64>(width) * height;

    return true;
}

static bool Scaled(Surface::View& source, Surface::View& destination, float sourceX, float sourceY, float sourceWidth, float sourceHeight,
                   Types::U32 x, Types::U32 y, Types::U32 width, Types::U32 height, bool filter)
{
    const float stepX = sourceWidth / static_cast<float>(width);
    const float stepY = sourceHeight / static_cast<float>(height);
    const Types::U32 maxX = source.desc.width - 1u;
    const Types::U32 maxY = source.desc.height - 1u;

    const HostGpu::Scale scale = { source.desc.width, source.desc.height, width, height,
                                   sourceX, sourceY, stepX, stepY, filter ? 1u : 0u };
    Types::Status status = Types::Status::Ok;

    if (HostGpu::ScaleSurface(source, destination, scale, x, y, status)) return Types::IsOk(status);

    for (Types::U32 row = 0; row < height; ++row)
    {
        for (Types::U32 column = 0; column < width; ++column)
        {
            const float u = sourceX + (static_cast<float>(column) + 0.5f) * stepX - 0.5f;
            const float v = sourceY + (static_cast<float>(row) + 0.5f) * stepY - 0.5f;
            float rgba[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

            if (!filter)
            {
                Types::I32 sx = static_cast<Types::I32>(std::floor(u + 0.5f));
                Types::I32 sy = static_cast<Types::I32>(std::floor(v + 0.5f));

                sx = sx < 0 ? 0 : (sx > static_cast<Types::I32>(maxX) ? static_cast<Types::I32>(maxX) : sx);
                sy = sy < 0 ? 0 : (sy > static_cast<Types::I32>(maxY) ? static_cast<Types::I32>(maxY) : sy);

                Surface::Texel texel;

                if (!Types::IsOk(Surface::FetchTexel(source, static_cast<Types::U32>(sx), static_cast<Types::U32>(sy), texel))) return false;

                std::memcpy(rgba, texel.rgba, sizeof(rgba));
            }
            else
            {
                const float fx = std::floor(u);
                const float fy = std::floor(v);
                const float ax = u - fx;
                const float ay = v - fy;

                for (Types::U32 tap = 0; tap < 4u; ++tap)
                {
                    Types::I32 sx = static_cast<Types::I32>(fx) + static_cast<Types::I32>(tap & 1u);
                    Types::I32 sy = static_cast<Types::I32>(fy) + static_cast<Types::I32>(tap >> 1);

                    sx = sx < 0 ? 0 : (sx > static_cast<Types::I32>(maxX) ? static_cast<Types::I32>(maxX) : sx);
                    sy = sy < 0 ? 0 : (sy > static_cast<Types::I32>(maxY) ? static_cast<Types::I32>(maxY) : sy);

                    Surface::Texel texel;

                    if (!Types::IsOk(Surface::FetchTexel(source, static_cast<Types::U32>(sx), static_cast<Types::U32>(sy), texel))) return false;

                    const float weight = ((tap & 1u) != 0u ? ax : 1.0f - ax) * ((tap >> 1) != 0u ? ay : 1.0f - ay);

                    for (Types::U32 component = 0; component < 4u; ++component) rgba[component] += weight * texel.rgba[component];
                }
            }

            if (!Types::IsOk(Surface::StoreTexel(destination, x + column, y + row, rgba))) return false;
        }
    }

    return true;
}

// The samples of a pixel are columns of their own in GMEM, and one wide pixel in system memory.
static bool ResolveSamples(Surface::View& source, Surface::View& destination, Types::U32 sourceX, Types::U32 sourceY, Types::U32 x,
                           Types::U32 y, Types::U32 width, Types::U32 height, Types::U32 samples, bool average, bool flipY)
{
    const Types::U32 bytes = destination.bytesPerPixel;
    const Types::U32 columns = source.bytesPerPixel == bytes ? samples : 1u;
    std::vector<Types::U8> gathered(static_cast<std::size_t>(width) * samples * height * bytes);
    std::vector<Types::U8> reduced(static_cast<std::size_t>(width) * height * bytes);

    if (!Types::IsOk(Surface::ReadPixels(source, sourceX * columns, sourceY, width * columns, height, gathered.data(),
                                         static_cast<Types::U64>(width) * samples * bytes)))
    {
        return false;
    }

    for (Types::U32 row = 0; row < height; ++row)
    {
        const Types::U64 sourceRow = static_cast<Types::U64>(flipY ? height - 1u - row : row) * width;
        const Types::U64 destinationRow = static_cast<Types::U64>(row) * width;

        for (Types::U32 column = 0; column < width; ++column)
        {
            for (Types::U32 byte = 0; byte < bytes; ++byte)
            {
                Types::U32 sum = 0;

                for (Types::U32 sample = 0; sample < (average ? samples : 1u); ++sample)
                {
                    sum += gathered[((sourceRow + column) * samples + sample) * bytes + byte];
                }

                reduced[(destinationRow + column) * bytes + byte] = static_cast<Types::U8>(average ? (sum + samples / 2u) / samples : sum);
            }
        }
    }

    return Types::IsOk(Surface::WritePixels(destination, x, y, width, height, reduced.data(), static_cast<Types::U64>(width) * bytes));
}

static Types::U64 EndOf(const Surface::View& view)
{
    const Types::U64 tileRow = view.desc.tileMode != Surface::TILE6_LINEAR ? 4ull * view.blockHeight : 1ull;
    const Types::U64 rows = (view.desc.height + tileRow - 1ull) / tileRow * tileRow;

    return view.desc.address + rows * view.desc.pitch;
}

// The kernel reads and writes the rows in any order, so a flip within one piece of memory stays with CopyFlipped.
static bool FlipsOnMetal(const Surface::View& source, const Surface::View& destination)
{
    return source.desc.address >= EndOf(destination) || destination.desc.address >= EndOf(source);
}

// This path is slow, so the first few say why the GPU did not take them.
static void NoteCpuFlip(const char* why, const Surface::View& source, const Surface::View& destination, Types::U32 width, Types::U32 height)
{
    static Types::U32 logged;

    if (logged >= 16u) return;

    ++logged;

    LOG_INFO(Log::Category::Device, "gpu: flipped %ux%u copy done on the CPU: %s (format 0x%x, swap %u to %u)", width, height, why,
             source.desc.format, static_cast<Types::U32>(source.desc.swap), static_cast<Types::U32>(destination.desc.swap));
}

static Types::Status CopyFlipped(Surface::View& source, Types::U32 sourceX, Types::U32 sourceY, Surface::View& destination, Types::U32 x,
                                 Types::U32 y, Types::U32 width, Types::U32 height)
{
    for (Types::U32 row = 0; row < height; ++row)
    {
        const Types::Status status = Surface::CopyRect(source, sourceX, sourceY + height - 1u - row, destination, x, y + row, width, 1u);

        if (!Types::IsOk(status)) return status;
    }

    return Types::Status::Ok;
}

bool GpuBlit::Execute(GpuExec::Context& context, const GpuMemory::Space& space, const Types::U32* payload, Types::U32 count)
{
    const Types::U32* regs = context.regs;
    const Types::U32 control = regs[GpuRegs::RB_A2D_BLT_CNTL];
    const Types::U32 topLeft = regs[GpuRegs::GRAS_A2D_DEST_TL];
    const Types::U32 bottomRight = regs[GpuRegs::GRAS_A2D_DEST_BR];

    if (count < 1u || (payload[0] & 0xFu) != 3u)
    {
        Unsupported("CP_BLIT operation other than BLIT_OP_SCALE", count > 0u ? payload[0] : 0u);

        return false;
    }

    const Types::U32 rotation = control & 7u;
    const bool flipY = rotation == GpuRegs::ROTATE_VFLIP;

    if ((rotation != GpuRegs::ROTATE_0 && !flipY) || ((control >> 19) & 1u) != 0u || regs[GpuRegs::RB_A2D_PIXEL_CNTL] != 0u)
    {
        Unsupported("rotation, yuv or blending in a 2d blit", control);

        return false;
    }

    Types::I32 x1 = static_cast<Types::I32>(topLeft & 0x3FFFu);
    Types::I32 y1 = static_cast<Types::I32>((topLeft >> 16) & 0x3FFFu);
    Types::I32 x2 = static_cast<Types::I32>(bottomRight & 0x3FFFu);
    Types::I32 y2 = static_cast<Types::I32>((bottomRight >> 16) & 0x3FFFu);
    const Types::I32 fullX1 = x1;
    const Types::I32 fullY1 = y1;
    const Types::I32 fullWidth = x2 - x1 + 1;
    const Types::I32 fullHeight = y2 - y1 + 1;

    if (((control >> 16) & 1u) != 0u)
    {
        const Types::U32 scissorTopLeft = regs[GpuRegs::GRAS_A2D_SCISSOR_TL];
        const Types::U32 scissorBottomRight = regs[GpuRegs::GRAS_A2D_SCISSOR_BR];
        const Types::I32 sx1 = static_cast<Types::I32>(scissorTopLeft & 0x3FFFu);
        const Types::I32 sy1 = static_cast<Types::I32>((scissorTopLeft >> 16) & 0x3FFFu);
        const Types::I32 sx2 = static_cast<Types::I32>(scissorBottomRight & 0x3FFFu);
        const Types::I32 sy2 = static_cast<Types::I32>((scissorBottomRight >> 16) & 0x3FFFu);

        x1 = x1 > sx1 ? x1 : sx1;
        y1 = y1 > sy1 ? y1 : sy1;
        x2 = x2 < sx2 ? x2 : sx2;
        y2 = y2 < sy2 ? y2 : sy2;
    }

    if (x2 < x1 || y2 < y1 || fullWidth <= 0 || fullHeight <= 0) return true;

    const Types::U32 width = static_cast<Types::U32>(x2 - x1 + 1);
    const Types::U32 height = static_cast<Types::U32>(y2 - y1 + 1);

    Surface::View destination;

    if (!DestinationView(regs, space, static_cast<Types::U32>(fullY1 + fullHeight), destination))
    {
        ++counters.refused;

        return false;
    }

    if (((control >> 7) & 1u) != 0u) return Fill(space, regs, destination, static_cast<Types::U32>(x1), static_cast<Types::U32>(y1), width,
                                                  height, control);

    Surface::View source;

    if (!SourceView(regs, space, source))
    {
        ++counters.refused;

        return false;
    }

    const Types::U32 window = SourceIsGmem(regs) ? regs[GpuRegs::TPL1_A2D_WINDOW_OFFSET] : 0u;
    const float windowX = static_cast<float>(window & 0x3FFFu);
    const float windowY = static_cast<float>((window >> 16) & 0x3FFFu);
    const float sourceX1 = Fixed(regs[GpuRegs::GRAS_A2D_SRC_XMIN]) - windowX;
    const float sourceX2 = Fixed(regs[GpuRegs::GRAS_A2D_SRC_XMAX]) - windowX;
    const float sourceY1 = Fixed(regs[GpuRegs::GRAS_A2D_SRC_YMIN]) - windowY;
    const float sourceY2 = Fixed(regs[GpuRegs::GRAS_A2D_SRC_YMAX]) - windowY;
    const float sourceWidth = sourceX2 - sourceX1 + 1.0f;
    const float sourceHeight = sourceY2 - sourceY1 + 1.0f;
    const bool sameSize = sourceWidth == static_cast<float>(fullWidth) && sourceHeight == static_cast<float>(fullHeight);
    const bool integral = sourceX1 == std::floor(sourceX1) && sourceY1 == std::floor(sourceY1);

    const float firstX = sourceX1 + static_cast<float>(x1 - fullX1);
    const float firstY = sourceY1 + static_cast<float>(flipY ? fullY1 + fullHeight - 1 - y2 : y1 - fullY1);

    const Types::U32 sourceInfo = regs[GpuRegs::TPL1_A2D_SRC_TEXTURE_INFO];
    const Types::U32 sourceSamples = 1u << ((sourceInfo >> 14) & 3u);

    if (sourceSamples > 1u)
    {
        if (!sameSize || !integral || (sourceInfo & 0xFFu) != destination.desc.format || firstX < 0.0f || firstY < 0.0f)
        {
            Unsupported("scaled or converting multisample resolve", control);

            return false;
        }

        const bool average = ((sourceInfo >> 18) & 1u) != 0u;

        const Types::U32 mode = (average ? GpuMetalMsl::COPY_AVERAGE : GpuMetalMsl::COPY_FIRST_SAMPLE) | (flipY ? GpuMetalMsl::COPY_FLIP_Y : 0u);

        if ((!flipY || FlipsOnMetal(source, destination)) &&
            MetalCopy(space, source, static_cast<Types::U32>(firstX), static_cast<Types::U32>(firstY), destination,
                      static_cast<Types::U32>(x1), static_cast<Types::U32>(y1), width, height, sourceSamples, mode))
        {
            ++counters.copies;
            counters.pixels += static_cast<Types::U64>(width) * height;

            return true;
        }

        GpuMetal::Flush();

        if (!ResolveSamples(source, destination, static_cast<Types::U32>(firstX), static_cast<Types::U32>(firstY), static_cast<Types::U32>(x1),
                            static_cast<Types::U32>(y1), width, height, sourceSamples, average, flipY))
        {
            ++counters.refused;
            Unsupported(Surface::LastError(), control);

            return false;
        }

        ++counters.copies;
        counters.pixels += static_cast<Types::U64>(width) * height;

        return true;
    }

    if (sameSize && integral && source.desc.format == destination.desc.format && firstX >= 0.0f && firstY >= 0.0f)
    {
        const Types::U32 sx = static_cast<Types::U32>(firstX);
        const Types::U32 sy = static_cast<Types::U32>(firstY);

        // The kernel copies bytes; CopyFlipped also changes the component order.
        const bool reorders = source.desc.swap != destination.desc.swap && Surface::ComponentCount(source.desc.format) >= 3u;
        const Types::U32 mode = GpuMetalMsl::COPY_DUPLICATE | (flipY ? GpuMetalMsl::COPY_FLIP_Y : 0u);

        if ((!flipY || (!reorders && FlipsOnMetal(source, destination))) &&
            MetalCopy(space, source, sx, sy, destination, static_cast<Types::U32>(x1), static_cast<Types::U32>(y1), width, height, 1u, mode))
        {
            ++counters.copies;
            counters.pixels += static_cast<Types::U64>(width) * height;

            return true;
        }

        if (flipY) NoteCpuFlip(reorders ? "component order" : !FlipsOnMetal(source, destination) ? "overlap" : "refused", source, destination, width, height);

        GpuMetal::Flush();

        const Types::U32 dx = static_cast<Types::U32>(x1);
        const Types::U32 dy = static_cast<Types::U32>(y1);
        const Types::Status status = flipY ? CopyFlipped(source, sx, sy, destination, dx, dy, width, height)
                                           : Surface::CopyRect(source, sx, sy, destination, dx, dy, width, height);

        if (!Types::IsOk(status))
        {
            ++counters.refused;
            Unsupported(Surface::LastError(), control);

            return false;
        }

        ++counters.copies;
        counters.pixels += static_cast<Types::U64>(width) * height;

        return true;
    }

    const float stepX = sourceWidth / static_cast<float>(fullWidth);
    const float stepY = sourceHeight / static_cast<float>(fullHeight);
    const bool filter = ((regs[GpuRegs::TPL1_A2D_SRC_TEXTURE_INFO] >> 16) & 1u) != 0u;

    GpuMetal::Flush();

    const float rowsBefore = static_cast<float>(y1 - fullY1) * stepY;
    const float scaledY = flipY ? sourceY2 + 1.0f - rowsBefore : sourceY1 + rowsBefore;
    const float scaledHeight = static_cast<float>(height) * (flipY ? -stepY : stepY);

    if (!Scaled(source, destination, sourceX1 + static_cast<float>(x1 - fullX1) * stepX, scaledY,
                static_cast<float>(width) * stepX, scaledHeight, static_cast<Types::U32>(x1),
                static_cast<Types::U32>(y1), width, height, filter))
    {
        ++counters.refused;
        Unsupported(Surface::LastError(), control);

        return false;
    }

    ++counters.scaled;
    counters.pixels += static_cast<Types::U64>(width) * height;

    return true;
}

const GpuBlit::Counters& GpuBlit::Totals()
{
    return counters;
}

void GpuBlit::ResetTotals()
{
    counters = {};
    unsupportedLog = 0u;
}
