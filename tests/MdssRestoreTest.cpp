// A display state that Mdss::SaveState wrote is one that Mdss::RestoreState takes, whatever the display was doing.
// Links the real Mdss.cpp and Irq.cpp and saves and loads the two in the order of Snapshot::Save and Snapshot::Load.

#include "Clock.hpp"
#include "FrameStats.hpp"
#include "Irq.hpp"
#include "Log.hpp"
#include "Mdss.hpp"
#include "Memory.hpp"
#include "Mmio.hpp"
#include "Pdc.hpp"
#include "Scanout.hpp"
#include "Smmu.hpp"
#include "Snapshot.hpp"
#include "Tlmm.hpp"

#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

static_assert(Snapshot::Module::Irq < Snapshot::Module::Mdss && Snapshot::Module::Gic < Snapshot::Module::Mdss,
              "Snapshot::Save writes the interrupt lines before the display");

static std::vector<Mmio::Region> gRegions;
static Types::U64 gNow = 1000000000ull;
static std::string gLog;
static bool gWire; // what the interrupt controller was told last

Types::U64 Clock::GuestNanos() { return gNow; }
Types::U64 Clock::CounterValue() { return 0; }
Clock::Mode Clock::CurrentMode() { return Clock::Mode::WallClock; }
void FrameStats::NoteCompose(Types::U64) {}
void FrameStats::NoteDone(Types::U64, Types::U64) {}
void FrameStats::NoteKickoff(Types::U64) {}
void FrameStats::NoteSkippedCompose() {}
void FrameStats::NoteSnapshot(Types::U64, Types::U64) {}
bool Log::IsEnabled(Log::Category, Log::Level) { return true; }
void Log::Emit(Log::Category, Log::Level, const char* format, ...)
{
    char line[1024];
    va_list arguments;
    va_start(arguments, format);
    std::vsnprintf(line, sizeof(line), format, arguments);
    va_end(arguments);
    gLog.append(line).append("\n");
}
Types::HostPtr Memory::HostPointer(Types::GuestPhys) { return nullptr; }
bool Memory::IsRam(Types::GuestPhys) { return false; }
Types::Status Memory::WriteBlock(Types::GuestPhys, const void*, Types::U64) { return Types::Status::Unmapped; }
Types::Status Memory::ReadBlock(Types::GuestPhys, void*, Types::U64) { return Types::Status::Unmapped; }
Types::Status Mmio::Register(const Mmio::Region& region) { gRegions.push_back(region); return Types::Status::Ok; }
void Scanout::CaptureSources(const Mdss::Composition&, Mdss::SourceSnapshot&) {}
Types::Status Scanout::Compose(const Mdss::Composition&, Types::U8*, Types::U64, Scanout::Report&) { return Types::Status::NotFound; }
Types::Status Scanout::Compose(const Mdss::Composition&, Types::U8*, Types::U64, Scanout::Report&, const Mdss::SourceSnapshot*)
{
    return Types::Status::NotFound;
}
const char* Scanout::RefusalName(Scanout::Refusal) { return ""; }
Smmu::Mapping Smmu::TranslateStream(Types::U32, Types::U64, Types::GuestPhys&) { return Smmu::Mapping::NotAttached; }
bool Tlmm::SetInput(Types::U32, bool) { return true; }
void Pdc::SetInput(Types::U32, bool) {}

static void Check(bool condition, const std::string& what)
{
    if (condition) return;
    std::printf("FAIL %s\n", what.c_str());
    std::exit(1);
}

static void Write(Types::U64 offset, Types::U32 value)
{
    for (const Mmio::Region& region : gRegions)
    {
        if (std::strcmp(region.name, "mdp") != 0) continue;
        Types::Status status = Types::Status::Ok;
        region.write(region.context, offset, value, Types::AccessSize::Word, status);
    }
}

static constexpr Types::U64 CTL = Mdss::MDP_CTL0_OFFSET;
static constexpr Types::U64 INTF = Mdss::MDP_INTF0_OFFSET + Mdss::MDP_INTF_STRIDE * Mdss::PRIMARY_INTF_INDEX;

static Irq::Line DisplayLine()
{
    return Irq::LineCount(); // the only one
}

static void ClearInterrupts()
{
    Write(Mdss::MDP_INTR2_CLEAR, ~0u);
    Write(Mdss::MDP_INTR_CLEAR, ~0u);
    Write(INTF + Mdss::INTF_INTR_CLEAR, ~0u);
}

struct Image
{
    std::vector<Irq::SavedLine> lines;
    std::vector<Types::U8> pixels;
    std::unique_ptr<Mdss::SavedState> display;
};

static Image Save()
{
    Image image = { std::vector<Irq::SavedLine>(Irq::LineCount()), std::vector<Types::U8>(Mdss::PanelBytes()),
                    std::make_unique<Mdss::SavedState>() };
    Check(Irq::SaveState(image.lines.data(), Irq::LineCount()), "the lines are saved");
    Mdss::SaveState(*image.display, image.pixels.data(), image.pixels.size());
    return image;
}

static bool Load(const Image& image)
{
    Check(Irq::RestoreState(image.lines.data(), static_cast<Types::U32>(image.lines.size())), "the lines are restored");
    // The platform loads the interrupt controller as it was when the lines were saved.
    gWire = Irq::CurrentLevel(DisplayLine());
    return Mdss::RestoreState(*image.display, image.pixels.data(), image.pixels.size());
}

// A command mode driver with one frame on the link and, if `queued`, the next one waiting for it.
static void Frames(bool queued)
{
    Write(CTL + Mdss::CTL_SW_RESET, 1u);
    ClearInterrupts();
    Write(Mdss::MDP_INTR2_EN, 1u); // CTL_0's frame is done
    Write(INTF + Mdss::INTF_INTR_EN, Mdss::INTF_TEAR_WR_PTR);
    Write(CTL + Mdss::CTL_TOP, Mdss::CTL_TOP_COMMAND_MODE);
    Write(CTL + Mdss::CTL_INTF_ACTIVE, 1u << Mdss::PRIMARY_INTF_INDEX);
    Write(CTL + Mdss::CTL_START, 1u);
    if (queued) Write(CTL + Mdss::CTL_START, 1u);
}

// SaveState ends the frame on the link to make room for the queued one, which raises a line that has been saved as low.
static void QueuedFrame()
{
    Frames(true);
    Check(!Irq::CurrentLevel(DisplayLine()), "no interrupt is pending when the snapshot starts");
    const Image image = Save();
    Check(image.lines[0].level == 0u && Irq::CurrentLevel(DisplayLine()), "saving the display raises the line after it was saved");

    ClearInterrupts();
    Check(!Irq::CurrentLevel(DisplayLine()), "the live phone goes on and clears it");
    Check(Load(image), "a snapshot with a frame queued behind another is restored");
    Check(Irq::CurrentLevel(DisplayLine()) && gWire, "the line follows the restored registers, for Irq and the interrupt controller");
    ClearInterrupts();
    Check(!Irq::CurrentLevel(DisplayLine()) && !gWire, "and falls when the guest clears them");
}

static void NothingQueued()
{
    Frames(false);
    const Image low = Save();
    Check(low.lines[0].level == 0u, "one frame alone does not raise the line");
    Write(CTL + Mdss::CTL_START, 1u);
    Save();
    const Image high = Save();
    Check(high.lines[0].level == 1u, "an interrupt is pending");
    Check(Load(low) && !Irq::CurrentLevel(DisplayLine()) && !gWire, "a low line stays low");
    Check(Load(high) && Irq::CurrentLevel(DisplayLine()) && gWire, "a high line stays high");

    // Not something SaveState writes, but the registers decide in this direction as well.
    Image stale = Save();
    stale.display->intr2Status = stale.display->intrStatus = 0u;
    std::memset(stale.display->intfIntrStatus, 0, sizeof(stale.display->intfIntrStatus));
    Check(Load(stale) && !Irq::CurrentLevel(DisplayLine()) && !gWire, "a line without a status bit falls");
}

static void Refused(const char* expected, const std::function<void(Mdss::SavedState&)>& corrupt)
{
    Frames(false);
    const Image before = Save();
    Image image = Save();
    corrupt(*image.display);
    image.display->frameCount += 1000u;
    image.pixels.assign(image.pixels.size(), 0x5Au);
    gLog.clear();
    Check(!Mdss::RestoreState(*image.display, image.pixels.data(), image.pixels.size()), std::string("refused: ") + expected);
    Check(gLog.find(expected) != std::string::npos, std::string("the log says \"") + expected + "\", not: " + gLog);

    const Image after = Save();
    Check(std::memcmp(before.display.get(), after.display.get(), sizeof(Mdss::SavedState)) == 0 && before.pixels == after.pixels,
          std::string("the live display is untouched: ") + expected);
    std::printf("%s", gLog.c_str());
}

static void Refusals()
{
    Frames(false);
    const Image image = Save();
    gLog.clear();
    Check(!Mdss::RestoreState(*image.display, image.pixels.data(), image.pixels.size() - 4u), "a picture of another size is refused");
    Check(gLog.find("pixelBytes " + std::to_string(image.pixels.size() - 4u)) != std::string::npos, "with its size: " + gLog);
    gLog.clear();
    Check(!Mdss::RestoreState(*image.display, nullptr, image.pixels.size()), "no picture is refused");
    Check(gLog.find("no pixels") != std::string::npos, "and named: " + gLog);

    const Types::U32 width = Mdss::PanelWidth(), height = Mdss::PanelHeight();
    const auto text = [](const char* name, Types::U32 value) { return std::string(name) + " " + std::to_string(value); };
    Refused("latchedCtlIndex 6", [](Mdss::SavedState& state) { state.latchedCtlIndex = Mdss::MDP_CTL_COUNT; });
    Refused("panel.roiMask 4", [](Mdss::SavedState& state) { state.panel.roiMask = 4u; });
    Refused("panel.valid 2", [](Mdss::SavedState& state) { state.panel.valid = 2u; });
    Refused("panel.status 10", [](Mdss::SavedState& state) { state.panel.status = 10u; });
    Refused(text("panel.x", width + 1u).c_str(), [=](Mdss::SavedState& state) { state.panel.x = width + 1u; });
    Refused(text("panel.width", width).c_str(), [=](Mdss::SavedState& state) { state.panel.x = 1u; state.panel.width = width; });
    Refused(text("panel.y", height + 1u).c_str(), [=](Mdss::SavedState& state) { state.panel.y = height + 1u; });
    Refused(text("panel.height", height).c_str(), [=](Mdss::SavedState& state) { state.panel.y = 1u; state.panel.height = height; });
    Refused("panel.fifoLength[1] 4097", [](Mdss::SavedState& state) { state.panel.fifoLength[1] = Mdss::DSI_COMMAND_BYTES + 1u; });
    Refused("transfers[5].interfaces 16", [](Mdss::SavedState& state) { state.transfers[5].interfaces = 1u << Mdss::MDP_INTF_COUNT; });
    Refused("transfers[2].pingpongs 64", [](Mdss::SavedState& state) { state.transfers[2].pingpongs = 64u; });

    // The largest values that the live display can hold.
    Image limits = Save();
    limits.display->latchedCtlIndex = Mdss::MDP_CTL_COUNT - 1u;
    limits.display->panel.roiMask = 3u;
    limits.display->panel.status = static_cast<Types::U32>(Types::Status::NotFound);
    limits.display->panel.x = width - 1u;
    limits.display->panel.width = 1u;
    limits.display->panel.y = height - 1u;
    limits.display->panel.height = 1u;
    limits.display->panel.fifoLength[0] = Mdss::DSI_COMMAND_BYTES;
    limits.display->transfers[0].interfaces = (1u << Mdss::MDP_INTF_COUNT) - 1u;
    limits.display->transfers[0].pingpongs = 63u;
    Check(Load(limits), "the limits themselves are valid");
}

int main(int argc, char** argv)
{
    Check(argc == 2, "usage: MdssRestoreTest CASE");
    Check(Types::IsOk(Irq::Initialise()) && Types::IsOk(Mdss::RegisterAll()) && Irq::LineCount() == 1u, "the display has a line");
    Check(Types::IsOk(Irq::SetSink([](void*, Types::U32, Types::U32, bool level) { gWire = level; }, nullptr)), "the sink");

    const std::string name = argv[1];
    if (name == "queued-frame") QueuedFrame();
    else if (name == "nothing-queued") NothingQueued();
    else if (name == "refusals") Refusals();
    else Check(false, "no such case: " + name);
    std::printf("PASS %s\n", name.c_str());
    return 0;
}
