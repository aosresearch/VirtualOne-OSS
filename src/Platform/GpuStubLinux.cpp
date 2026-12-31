// GPU backend for -DDM2Q_ENABLE_VULKAN=OFF: every draw, blit and dispatch falls back to the CPU rasteriser.
//
// GpuExec, GpuDraw and Gpu call some of these without checking Enabled() first, so the functions below behave
// like GpuMetal.mm does when its backend is not selected: Read still reads guest memory, and every ticket is
// already complete. Returning false from either would fault command streams or stall submissions forever.

#include "GpuMetal.hpp"
#include "HostGpu.hpp"

bool GpuMetal::Enabled() { return false; }
Types::U8* GpuMetal::GmemStorage(Types::U64) { return nullptr; }

bool GpuMetal::Draw(const GpuMemory::Space&, const DrawRequest&) { return false; }
bool GpuMetal::Dispatch(const GpuMemory::Space&, const DispatchRequest&) { return false; }

bool GpuMetal::Fill(const GpuMemory::Space&, Surface::View&, Types::U32, Types::U32, Types::U32, Types::U32, const Types::U8*, Types::U32)
{
    return false;
}

bool GpuMetal::Copy(const GpuMemory::Space&, Surface::View&, Types::U32, Types::U32, Surface::View&, Types::U32, Types::U32, Types::U32,
                    Types::U32, Types::U32, Types::U32, Types::U32)
{
    return false;
}

bool GpuMetal::GeometrySupported() { return false; }
bool GpuMetal::BuildGeometry(const GpuMemory::Space&, const GeometryRequest&) { return false; }
bool GpuMetal::HasGeometry(Types::U64) { return false; }
Types::U64 GpuMetal::GeometryBytes() { return 0u; }
void GpuMetal::ReleaseGeometry(Types::U64) {}
void GpuMetal::ReleaseAllGeometry() {}

void GpuMetal::ReleaseGuestResources() {}
Types::U64 GpuMetal::NativeTextureBytes() { return 0u; }
Types::U64 GpuMetal::DecodedTextureBytes() { return 0u; }

bool GpuMetal::Pending() { return false; }
bool GpuMetal::PendingWrites(Types::U64, Types::U64) { return false; }
void GpuMetal::Flush() {}

bool GpuMetal::Read(const GpuMemory::Space& space, Types::U64 iova, void* data, Types::U64 bytes)
{
    return GpuMemory::Read(space, iova, data, bytes);
}

// Ticket 0 means "nothing was submitted" and always counts as complete.
void GpuMetal::SetCompletionNotifier(void (*)()) {}
Types::U64 GpuMetal::Submit() { return 0u; }
void GpuMetal::Kick() {}
bool GpuMetal::Completed(Types::U64) { return true; }
bool GpuMetal::Timing(Types::U64, TicketTiming&) { return false; }
void GpuMetal::WaitForTicket(Types::U64) {}

// false makes the caller write guest memory itself.
bool GpuMetal::DeferWrite(const GpuMemory::Space&, Types::U64, const void*, Types::U64) { return false; }

const GpuMetal::Counters& GpuMetal::Totals()
{
    static const Counters counters = {};

    return counters;
}

void GpuMetal::ResetTotals() {}
void GpuMetal::ReportRefusals() {}

// The rest of MetalGpu.mm. HostGpu::ScaleSurface is portable and falls back when Available() is false.
bool HostGpu::Available() { return false; }
bool HostGpu::ScaleRgba(const Types::U8*, Types::U8*, const Scale&) { return false; }
