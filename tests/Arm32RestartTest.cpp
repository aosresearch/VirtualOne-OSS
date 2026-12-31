// A 32-bit load of several words whose last word faults. The guest's kernel maps the page and runs the instruction again, so until the
// last word is in, the instruction must not have changed its base register. Compilers write "ldrd r0, r1, [r0]" for a pair whose address
// is not needed any more; when that pair crosses into a page not yet in memory, a base overwritten too early makes the retry read
// somewhere else. The JIT (Apple silicon only) and the interpreter both run every case.
#include "Arm32.hpp"
#include "CpuState.hpp"
#include "Memory.hpp"
#include "Mmu.hpp"

#ifdef __APPLE__
#include "Arm32Jit.hpp"
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>

using namespace Types;

static constexpr U64 RAM = 0x80000000ull;
static constexpr U64 LEVEL1 = RAM, LEVEL2 = RAM + 0x1000, LEVEL3 = RAM + 0x2000;
static constexpr U64 CODE_FRAME = RAM + 0x3000, NEAR_FRAME = RAM + 0x4000, FAR_FRAME = RAM + 0x7000; // The data frames are not adjacent.
static constexpr U32 CODE = 0x10000, TARGET = CODE + 0x100, NEAR = 0x20000, FAR = NEAR + 0x1000;
static constexpr U32 EDGE = FAR - 4;
static constexpr U32 FIRST = 0x20F00; // A valid address: the retry of a broken load reads here instead of faulting.
static constexpr U32 SECOND = TARGET | 1;
static constexpr U32 WRONG = 0x676C61;
static constexpr U32 NONE = 16;
static constexpr U32 THUMB = 0x20;

struct Case
{
    const char* name;
    bool thumb;
    U32 instruction;
    U32 base, baseValue;
    U32 first, second; // where the two words go
    U32 after;         // what writeback leaves in the base, if it is not one of those
};

static const Case CASES[] = {
    { "T32 ldrd r0, r1, [r0]", true, 0xE9D00100, 0, EDGE, 0, 1, NONE },
    { "T32 ldrd r1, r0, [r0]", true, 0xE9D01000, 0, EDGE, 1, 0, NONE },
    { "T32 ldrd r0, r1, [r0, #8]", true, 0xE9D00102, 0, EDGE - 8, 0, 1, NONE },
    { "T32 ldrd r0, r1, [r2], #8", true, 0xE8F20102, 2, EDGE, 0, 1, EDGE + 8 },
    { "T32 ldm.w r0, {r0, r1}", true, 0xE8900003, 0, EDGE, 0, 1, NONE },
    { "T32 ldm.w r9, {r8, r9}", true, 0xE8990300, 9, EDGE, 8, 9, NONE },
    { "T32 ldmdb r2, {r2, r3}", true, 0xE912000C, 2, EDGE + 8, 2, 3, NONE },
    { "T32 ldm.w r0, {r0, pc}", true, 0xE8908001, 0, EDGE, 0, 15, NONE },
    { "T16 ldm r0, {r0, r1}", true, 0xC803, 0, EDGE, 0, 1, NONE },
    { "T16 ldm r2!, {r0, r1}", true, 0xCA03, 2, EDGE, 0, 1, EDGE + 8 },
    { "T16 pop {r0, r1}", true, 0xBC03, 13, EDGE, 0, 1, EDGE + 8 },
    { "A32 ldrd r0, r1, [r0]", false, 0xE1C000D0, 0, EDGE, 0, 1, NONE },
    { "A32 ldrd r0, r1, [r2], #8", false, 0xE0C200D8, 2, EDGE, 0, 1, EDGE + 8 },
    { "A32 ldm r0, {r0, r1}", false, 0xE8900003, 0, EDGE, 0, 1, NONE },
    { "A32 ldm r0, {r0, pc}", false, 0xE8908001, 0, EDGE, 0, 15, NONE },
    { "A32 ldm r2!, {r0, r1}", false, 0xE8B20003, 2, EDGE, 0, 1, EDGE + 8 },
};

static CpuState::Core gCore;
static Arm32::State gState;

static void Put32(U64 physical, U32 value) { std::memcpy(Memory::ResolveHost(physical, 4), &value, 4); }
static void Put64(U64 physical, U64 value) { std::memcpy(Memory::ResolveHost(physical, 8), &value, 8); }

static void Map(U32 page, U64 frame, bool present)
{
    // Valid, accessed, inner shareable, open to EL0.
    Put64(LEVEL3 + (page >> 12) * 8, present ? frame | (1u << 10) | (3u << 8) | (1u << 6) | 3u : 0);
    Mmu::InvalidateAll();
}

static Arm32::Result RunOne(bool jit)
{
#ifdef __APPLE__
    if (jit) return Arm32Jit::Run(gState, gCore, 1, ~0ull, nullptr);
#endif
    (void)jit;
    return Arm32::Step(gState, gCore);
}

static bool Expect(const Case& test, bool jit, const char* what, U64 actual, U64 expected)
{
    if (actual == expected) return true;
    std::fprintf(stderr, "FAIL %s, %s: %s is 0x%llx, not 0x%llx\n", test.name, jit ? "JIT" : "interpreter", what,
                 static_cast<unsigned long long>(actual), static_cast<unsigned long long>(expected));
    return false;
}

static bool Check(const Case& test, bool jit)
{
    if (!test.thumb) Put32(CODE_FRAME, test.instruction), Put32(CODE_FRAME + 4, 0xEAFFFFFE);
    else if (test.instruction < 0x10000) Put32(CODE_FRAME, test.instruction | 0xE7FE0000);
    else Put32(CODE_FRAME, (test.instruction << 16) | (test.instruction >> 16)), Put32(CODE_FRAME + 4, 0xE7FEE7FE);

    Map(FAR, FAR_FRAME, false);
    Arm32::Reset(gState);
    for (U32 index = 0; index < 15; ++index) gState.r[index] = 0xA0000000u + index;
    gState.r[test.base] = test.baseValue;
    gState.r[15] = CODE;
    gState.cpsr = 0x10u | (test.thumb ? THUMB : 0u);

    bool good = Expect(test, jit, "result with the page missing", static_cast<U32>(RunOne(jit)), static_cast<U32>(Arm32::Result::MemoryFault));
    good = Expect(test, jit, "fault address", gState.fault.address, FAR) && good;
    good = Expect(test, jit, "PC at the fault", gState.r[15], CODE) && good;
    good = Expect(test, jit, "base at the fault", gState.r[test.base], test.baseValue) && good;

    Map(FAR, FAR_FRAME, true);
    good = Expect(test, jit, "result of the retry", static_cast<U32>(RunOne(jit)), static_cast<U32>(Arm32::Result::Continue)) && good;
    good = Expect(test, jit, "first word", gState.r[test.first], FIRST) && good;
    good = Expect(test, jit, "second word", gState.r[test.second], test.second == 15 ? TARGET : SECOND) && good;
    if (test.second == 15) good = Expect(test, jit, "Thumb bit", gState.cpsr & THUMB, THUMB) && good;
    if (test.after != NONE) good = Expect(test, jit, "base after writeback", gState.r[test.base], test.after) && good;
    return good;
}

int main()
{
    if (!IsOk(Memory::Initialise({ RAM, 4ull << 20 })) || !IsOk(Mmu::Initialise()))
    {
        std::fprintf(stderr, "FAIL: no guest RAM\n");
        return 1;
    }
    Mmu::PrepareThread();

    Mmu::Context context = {};
    context.ttbr0 = LEVEL1;
    context.tcr = 25ull | (25ull << 16) | (2ull << 30); // 39-bit addresses, 4 KiB pages
    context.mair = 0xFF;
    context.sctlr = 1;
    context.enabled = true;
    Mmu::SetContext(0, context);

    Put64(LEVEL1, LEVEL2 | 3);
    Put64(LEVEL2, LEVEL3 | 3);
    Map(CODE, CODE_FRAME, true);
    Map(NEAR, NEAR_FRAME, true);
    Put32(NEAR_FRAME + (EDGE & 0xFFF), FIRST);
    Put32(FAR_FRAME, SECOND);
    Put32(NEAR_FRAME + (FIRST & 0xFFF), WRONG);
    Put32(NEAR_FRAME + (FIRST & 0xFFF) + 4, WRONG);
    Put32(CODE_FRAME + (TARGET - CODE), 0xE7FEE7FE);

    bool good = true;
    for (const Case& test : CASES)
    {
        good = Check(test, false) && good;
#ifdef __APPLE__
        good = Check(test, true) && good;
#endif
    }
#ifdef __APPLE__
    if (Arm32Jit::ThreadStats().blocksTranslated == 0) std::fprintf(stderr, "FAIL: the JIT did not run\n"), good = false;
#endif
    if (good) std::puts("PASS arm32 restart");
    return good ? 0 : 1;
}
