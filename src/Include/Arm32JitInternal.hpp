#pragma once

#include "A64Emitter.hpp"
#include "Arm32.hpp"
#include "CpuState.hpp"
#include "Mmu.hpp"
#include "Types.hpp"

#include <cstddef>

namespace Arm32JitInternal
{
    static constexpr Types::U32 STATE = 28;
    static constexpr Types::U32 CORE = 27;
    static constexpr Types::U32 EXIT_RESULT = 0;
    static constexpr Types::U32 EXIT_PC = 1;
    static constexpr Types::U32 EXIT_RETIRED = 2;
    static constexpr Types::U32 EXIT_MODE = 3;
    static constexpr Types::U32 TEMP0 = 4;
    static constexpr Types::U32 TEMP1 = 5;
    static constexpr Types::U32 TEMP2 = 6;
    static constexpr Types::U32 TEMP3 = 7;
    static constexpr Types::U32 TEMP4 = 8;
    static constexpr Types::U32 FLAGS_TEMP = 16;
    static constexpr Types::U32 CALL_TEMP = 17;
    static constexpr Types::U32 INLINE_CACHE = 29;
    static constexpr Types::U32 NO_REGISTER = 0xFFFFFFFFu;
    static constexpr Types::U32 SCRATCH0 = 0;
    static constexpr Types::U32 SCRATCH1 = 1;
    static constexpr Types::U32 FRAME_SLOT_OFFSET = 96;
    static constexpr Types::U32 BASE_SLOT_OFFSET = 104;
    static constexpr Types::U32 LINK_SLOT_OFFSET = 112;
    static constexpr Types::U32 HELD_SLOT_OFFSET = 120;
    static constexpr Types::U32 BLOCK_RESERVE_WORDS = 2048;

    static constexpr Types::U32 REGISTERS_OFFSET = static_cast<Types::U32>(offsetof(Arm32::State, r));
    static constexpr Types::U32 PC_OFFSET = REGISTERS_OFFSET + 15 * 4;
    static constexpr Types::U32 CPSR_OFFSET = static_cast<Types::U32>(offsetof(Arm32::State, cpsr));
    static constexpr Types::U32 TLS_OFFSET = static_cast<Types::U32>(offsetof(Arm32::State, tls));
    static constexpr Types::U32 RETIRED_OFFSET = static_cast<Types::U32>(offsetof(Arm32::State, retired));
    static constexpr Types::U32 IMMEDIATE_OFFSET = static_cast<Types::U32>(offsetof(Arm32::State, immediate));
    static constexpr Types::U32 INSTRUCTION_BYTES_OFFSET = static_cast<Types::U32>(offsetof(Arm32::State, instructionBytes));
    static constexpr Types::U32 INSTRUCTION_OFFSET = static_cast<Types::U32>(offsetof(Arm32::State, instruction));

    static constexpr Types::U32 EXCLUSIVE_BYTES_OFFSET = static_cast<Types::U32>(offsetof(Arm32::State, exclusiveBytes));

    static constexpr Types::U32 FLAGS_MASK = 0xF0000000u;
    static constexpr Types::U32 THUMB_BIT = 0x20u;
    static constexpr Types::U32 IT_MASK = 0x0600FC00u;
    static constexpr Types::U32 MODE_MASK = FLAGS_MASK | IT_MASK | THUMB_BIT;

    static constexpr Types::U32 LINE_BITS = 9;
    static constexpr Types::U32 LINE_COUNT = 1u << LINE_BITS;
    static constexpr Types::U32 JUMP_BITS = 13;
    static constexpr Types::U32 JUMP_COUNT = 1u << JUMP_BITS;
    static constexpr Types::U32 HEADER_BYTES = 4096;

    // Where a block goes next. `mode` holds the thumb and IT bits exactly as they appear in CPSR.
    struct JumpEntry
    {
        Types::U64 key;
        Types::U64 pageVersion;
        const void* code;
        Types::U64 unused;
    };

    // Per-thread data that generated code reaches through INLINE_CACHE. Each table starts on a multiple of 4096 bytes so one
    // add instruction can select it.
    struct InlineCache
    {
        union
        {
            struct
            {
                Types::U64 tagBase;
                Types::U64 blocksLeft;
                const void* leave;
                const void* leaveRaw;
                const void* spill;
                const void* fill;
                const void* load;
                const void* store;
            };
            Types::U8 header[HEADER_BYTES];
        };
        Mmu::InlineLine reads[LINE_COUNT];
        Mmu::InlineLine writes[LINE_COUNT];
        Mmu::InlineLine fetches[LINE_COUNT];
        JumpEntry jumps[JUMP_COUNT];
    };

    static_assert(sizeof(Mmu::InlineLine) == 64 && sizeof(JumpEntry) == 32);
    static_assert(offsetof(InlineCache, reads) == HEADER_BYTES && offsetof(InlineCache, writes) % 4096 == 0);
    static_assert(offsetof(InlineCache, fetches) % 4096 == 0 && offsetof(InlineCache, jumps) % 4096 == 0);

    struct Translation
    {
        A64Emitter::Buffer buffer;
        A64Emitter::Label rawEpilogue;
        A64Emitter::Label spill;
        A64Emitter::Label fill;
        A64Emitter::Label exit;
        Types::U32 pc;
        Types::U32 nextPc;
        Types::U32 bytes;
        Types::U32 instruction;
        Types::U32 index;
        Types::U32 retiredBase;
        Types::U32 itState;
        Types::U32 translated;
        Types::U32 fallbacks;
        bool thumb;
        bool floating;
        bool branched;
    };

    Types::U32 HostRegister(Types::U32 guest);
    Types::U32 ModeBits(bool thumb, Types::U32 itState);
    Types::U32 AdvanceIt(Types::U32 itState);
    Types::U32 ItAfter(const Translation& t);

    void EmitRecordInstruction(Translation& t);
    void EmitSupervisorCall(Translation& t, Types::U32 immediate);
    void EmitExit(Translation& t, Arm32::Result result, Types::U32 pc, Types::U32 retired, Types::U32 modeBits);
    void EmitExitDynamic(Translation& t, Arm32::Result result, Types::U32 retired);
    void EmitFallback(Translation& t);
    void EmitBranchExit(Translation& t, Types::U32 targetPc);
    void EmitRegisterBranchExit(Translation& t, Types::U32 targetRegister, bool interworking);
    void EmitCallPrepare(Translation& t);
    void EmitCallRestore(Translation& t);

    Types::U32 ReadGuest(Translation& t, Types::U32 guest, Types::U32 scratch);
    void WriteGuest(Translation& t, Types::U32 guest, Types::U32 source);

    void FillLine(const CpuState::Core& core, Types::U32 address, Types::AccessType accessType);
    void EmitFindLine(Translation& t, Types::U32 address, Types::U32 bytes, Types::U32 table, A64Emitter::Label& miss);
    void EmitLoad(Translation& t, Types::U32 destination, Types::U32 address, Types::U32 bytes, bool signExtend);
    void EmitStore(Translation& t, Types::U32 value, Types::U32 address, Types::U32 bytes);

    void EmitLogicalFlags(Translation& t, Types::U32 result, Types::U32 carrySource, bool carryKnown);
    bool EmitImmediateShift(Translation& t, Types::U32 destination, Types::U32 source, Types::U32 type, Types::U32 amount,
                            Types::U32 carryDestination);
    bool EmitDataProcessing(Translation& t, Types::U32 operation, bool setFlags, Types::U32 rd, Types::U32 rn, Types::U32 operand,
                            Types::U32 carry, bool carryKnown);
    bool EmitRegisterShift(Translation& t, Types::U32 destination, Types::U32 source, Types::U32 type, Types::U32 amountSource,
                           Types::U32 carryDestination);
    bool EmitTransfer(Translation& t, bool load, Types::U32 bytes, bool signExtend, Types::U32 rt, Types::U32 rn, Types::U32 address,
                      Types::U32 writebackValue);
    bool EmitMultiple(Translation& t, Types::U32 base, Types::U32 registers, bool load, bool before, bool up, bool writeback);
    void EmitWideFlags(Translation& t, Types::U32 result);

    bool TranslateVector(Translation& t);
    bool TranslateArm(Translation& t);
    bool TranslateThumb(Translation& t);
    bool TranslateThumbWide(Translation& t);
}
