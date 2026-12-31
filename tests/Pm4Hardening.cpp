// Exercise the packet walker with an in-memory IB and no host renderer.
// g++ -std=c++20 -ffunction-sections -Isrc -Isrc/Include tests/Pm4Hardening.cpp -Wl,--gc-sections
#include "../src/GpuExec.cpp"
#include <cassert>

using Types::U32;
using Types::U64;
static U32 chain[] = { 0x70000003u | (OP_INDIRECT_BUFFER_CHAIN << 16), 4096, 0, 4 };
static unsigned reads;

bool GpuMemory::Read(const Space&, U64 address, void* data, U64 bytes)
{
    assert(address == 4096 && bytes == sizeof(chain));
    ++reads;
    std::memcpy(data, chain, bytes);
    return true;
}

bool Log::IsEnabled(Category, Level) { return false; }
void Log::Emit(Category, Level, const char*, ...) {}
U64 Clock::CounterValue() { return 0; }
static U64 now = 1000;
U64 Clock::HostNanos() { return now; }
void GpuMetal::Kick() {}
void GpuMetal::Flush() {}
bool GpuMetal::Read(const GpuMemory::Space&, U64, void*, U64) { std::abort(); }
bool GpuMetal::DeferWrite(const GpuMemory::Space&, U64, const void*, U64) { std::abort(); }
bool GpuMemory::Write(const Space&, U64, const void*, U64) { std::abort(); }
bool GpuBlit::Execute(GpuExec::Context&, const GpuMemory::Space&, const U32*, U32) { std::abort(); }
bool GpuResolve::Execute(GpuExec::Context&, const GpuMemory::Space&, U32, U32) { std::abort(); }
bool GpuDraw::Execute(GpuExec::Context&, const GpuMemory::Space&, const GpuExec::Draw&) { std::abort(); }
bool GpuDraw::Dispatch(GpuExec::Context&, const GpuMemory::Space&, const GpuExec::Dispatch&) { std::abort(); }

int main()
{
    static GpuExec::Context context{};
    GpuMemory::Space space{};
    GpuExec::Result result{};
    Walker walker{};
    walker.context = &context;
    walker.space = &space;
    walker.result = &result;
    walker.threadMask = GpuExec::THREAD_BR;
    auto& malformed = result.issues[static_cast<U32>(GpuExec::Issue::MalformedPacket)];

    for (U32 opcode : { OP_LOAD_STATE6, OP_LOAD_STATE6_GEOM, OP_LOAD_STATE6_FRAG })
        for (U32 type : { STATE_TYPE_CONSTANTS, STATE_TYPE_UBO, STATE_TYPE_IBO })
            for (U32 count : { 1u, 2u })
            {
                const U32 block = type == STATE_TYPE_IBO ? STATE_BLOCK_IBO : 8u;
                std::vector<U32> packet(count + 1);
                packet[0] = 0x70000000u | (opcode << 16) | count;
                packet[1] = (1u << 22) | (block << 18) | (2u << 16) | (type << 14);
                RunWords(walker, packet.data(), packet.size(), 1);
            }
    assert(malformed == 18);
    U32 event[] = { 0x70000005u | (OP_EVENT_WRITE7 << 16), (1u << 27) | (4u << 20), 0, 0, 1, ~0u };
    RunWords(walker, event, 6, 1);
    assert(malformed == 19);
    RunBuffer(walker, 4096, 4, 1);
    assert(reads == GpuExec::MAX_DEPTH && result.maxDepth == reads);
    assert(result.issues[static_cast<U32>(GpuExec::Issue::DepthOverflow)] == 1);

    walker.stepsLeft = 4;
    RunBuffer(walker, 4096, 4, 1);
    RunBuffer(walker, 4096, 4, 1);
    assert(reads == GpuExec::MAX_DEPTH + 2);

    // A guest GPU reset ends the running submission at the next packet, and the next one runs.
    const unsigned before = reads;
    walker.stepsLeft = 4;
    GpuExec::SetStale();
    assert(GpuExec::Abandoned() && GpuExec::WaitLimit(5) == 0 && GpuExec::BudgetSpent());
    U32 buffer[] = { 0x70000003u | (OP_INDIRECT_BUFFER_CHAIN << 16), 4096, 0, 4 };
    RunWords(walker, buffer, 4, 1);
    assert(reads == before);
    GpuExec::BeginSubmission(0);
    assert(!GpuExec::Abandoned() && GpuExec::WaitLimit(~0ull) == ~0ull && !GpuExec::BudgetSpent());
    // Waits are cut to what is left of the submission's time.
    GpuExec::BeginSubmission(100);
    now += 60;
    assert(GpuExec::WaitLimit(5) == 5 && GpuExec::WaitLimit(~0ull) == 40 && !GpuExec::BudgetSpent());
    now += 40;
    assert(GpuExec::WaitLimit(5) == 0 && GpuExec::BudgetSpent() && !GpuExec::Abandoned());
}
