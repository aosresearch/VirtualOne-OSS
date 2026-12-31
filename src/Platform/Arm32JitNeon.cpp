#include "Arm32JitInternal.hpp"

#include "Arm32Internal.hpp"
#include "Mmu.hpp"

#include <cstring>

#ifdef __linux__
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

using namespace Arm32JitInternal;

// Integer Advanced SIMD and crypto have an A64 form with the same lane semantics, so they run on the host unit.
// Anything that reads or writes FPSCR (floating point, saturating forms) stays with the interpreter.

static constexpr Types::U32 VECTOR_OFFSET = static_cast<Types::U32>(offsetof(Arm32::State, d));
static constexpr Types::U32 VD = 0;
static constexpr Types::U32 VN = 1;
static constexpr Types::U32 VM = 2;
static constexpr Types::U32 VR = 3;
static constexpr Types::U32 VTABLE = 4;
static constexpr Types::U32 QUAD = 1u << 30;
static constexpr Types::U32 UNSIGNED = 1u << 29;
// Longer transfers copy in the helper.
static constexpr Types::U32 INLINE_TRANSFER_BYTES = 64;

static_assert(VECTOR_OFFSET % 16 == 0, "Q registers are addressed with scaled 16-byte offsets");

static Types::U32 Bits(Types::U32 value, Types::U32 low, Types::U32 count)
{
    return (value >> low) & ((1u << count) - 1u);
}

static bool HostHasCrypto()
{
#ifdef __linux__
    static const bool present = [] {
        const unsigned long wanted = HWCAP_AES | HWCAP_PMULL | HWCAP_SHA1 | HWCAP_SHA2;

        return (getauxval(AT_HWCAP) & wanted) == wanted;
    }();

    return present;
#else
    return true;
#endif
}

static void LoadVector(Translation& t, Types::U32 host, Types::U32 guest, bool quad)
{
    const Types::U32 offset = VECTOR_OFFSET + guest * 8u;

    if (quad) A64Emitter::Emit(t.buffer, 0x3DC00000u | ((offset / 16u) << 10) | (STATE << 5) | host);
    else A64Emitter::Emit(t.buffer, 0xFD400000u | ((offset / 8u) << 10) | (STATE << 5) | host);
}

static void StoreVector(Translation& t, Types::U32 host, Types::U32 guest, bool quad)
{
    const Types::U32 offset = VECTOR_OFFSET + guest * 8u;

    if (quad) A64Emitter::Emit(t.buffer, 0x3D800000u | ((offset / 16u) << 10) | (STATE << 5) | host);
    else A64Emitter::Emit(t.buffer, 0xFD000000u | ((offset / 8u) << 10) | (STATE << 5) | host);
}

static Types::U32 Operands(Types::U32 rd, Types::U32 rn, Types::U32 rm)
{
    return (rm << 16) | (rn << 5) | rd;
}

static bool TranslateThreeSame(Translation& t, Types::U32 instruction, Types::U32 vd, Types::U32 vn, Types::U32 vm)
{
    const bool quad = (instruction & 64u) != 0;
    const bool variant = (instruction & 16u) != 0;
    const bool unsignedForm = (instruction & (1u << 24)) != 0;
    const Types::U32 size = Bits(instruction, 20, 2);
    const Types::U32 operation = (Bits(instruction, 8, 4) << 1) | (variant ? 1u : 0u);
    Types::U32 opcode = 0;
    bool swap = false, pairwise = false, wideLanes = false;

    switch (operation)
    {
        case 0x00: opcode = 0x00; break;                                       // VHADD
        case 0x02: opcode = 0x02; break;                                       // VRHADD
        case 0x03: opcode = 0x03; wideLanes = true; break;                     // VAND ... VBIF, chosen by size
        case 0x04: opcode = 0x04; break;                                       // VHSUB
        case 0x06: opcode = 0x06; break;                                       // VCGT
        case 0x07: opcode = 0x07; break;                                       // VCGE
        case 0x08: opcode = 0x08; swap = true; wideLanes = true; break;        // VSHL (register)
        case 0x0A: opcode = 0x0A; swap = true; wideLanes = true; break;        // VRSHL
        case 0x0C: opcode = 0x0C; break;                                       // VMAX
        case 0x0D: opcode = 0x0D; break;                                       // VMIN
        case 0x0E: opcode = 0x0E; break;                                       // VABD
        case 0x0F: opcode = 0x0F; break;                                       // VABA
        case 0x10: opcode = 0x10; wideLanes = true; break;                     // VADD, VSUB
        case 0x11: opcode = 0x11; break;                                       // VTST, VCEQ
        case 0x12: opcode = 0x12; break;                                       // VMLA, VMLS
        case 0x13:                                                             // VMUL
            if (unsignedForm && size != 0) return false;
            opcode = 0x13;
            break;
        case 0x14: opcode = 0x14; pairwise = true; break;                      // VPMAX
        case 0x15: opcode = 0x15; pairwise = true; break;                      // VPMIN
        case 0x17:                                                             // VPADD
            if (unsignedForm) return false;
            opcode = 0x17;
            pairwise = true;
            break;
        default: return false;
    }

    if (size == 3 && !wideLanes) return false;
    if (pairwise && quad) return false;
    if (quad && ((vd | vn | vm) & 1u) != 0) return false;

    // D forms run as Q forms over zero-extended inputs and keep the low half, which also covers 64-bit lanes.
    LoadVector(t, VD, vd, quad);
    LoadVector(t, VN, vn, quad);
    LoadVector(t, VM, vm, quad);
    A64Emitter::Emit(t.buffer, 0x0E200400u | (pairwise ? 0u : QUAD) | (unsignedForm ? UNSIGNED : 0u) | (size << 22) | (opcode << 11) |
                                   (swap ? Operands(VD, VM, VN) : Operands(VD, VN, VM)));
    StoreVector(t, VD, vd, quad);

    return true;
}

static bool TranslateModifiedImmediate(Translation& t, Types::U32 instruction, Types::U32 vd)
{
    const bool quad = (instruction & 64u) != 0;
    const bool invert = (instruction & 32u) != 0;
    const Types::U32 mode = Bits(instruction, 8, 4);
    const Types::U64 byte = (instruction & 15u) | ((instruction >> 12) & 0x70u) | ((instruction >> 17) & 0x80u);
    Types::U64 value = 0;

    if (quad && (vd & 1u) != 0) return false;
    if (mode == 15) return false;

    if (mode < 8) value = byte << ((mode >> 1) * 8u);
    else if (mode < 12) value = (byte << (((mode >> 1) & 1u) * 8u)) * 0x00010001u;
    else if (mode == 12) value = (byte << 8) | 255u;
    else if (mode == 13) value = (byte << 16) | 65535u;
    else if (!invert) value = byte * 0x01010101u;
    else
    {
        for (Types::U32 index = 0; index < 8; ++index)
            if ((byte & (1u << index)) != 0) value |= 255ull << (index * 8u);
    }

    if (mode != 14 || !invert) value |= value << 32;

    const bool merge = mode < 12 && (mode & 1u) != 0;

    if (!merge && invert && mode != 14) value = ~value;

    A64Emitter::MovImm64(t.buffer, TEMP0, value);

    for (Types::U32 index = 0; index < (quad ? 2u : 1u); ++index)
    {
        const Types::U32 offset = VECTOR_OFFSET + (vd + index) * 8u;

        if (merge)
        {
            A64Emitter::LoadImm(t.buffer, A64Emitter::Size::Double, TEMP1, STATE, offset);

            if (invert) A64Emitter::BicReg(t.buffer, true, false, TEMP1, TEMP1, TEMP0, A64Emitter::Shift::Lsl, 0);
            else A64Emitter::OrrReg(t.buffer, true, TEMP1, TEMP1, TEMP0, A64Emitter::Shift::Lsl, 0);
        }

        A64Emitter::StoreImm(t.buffer, A64Emitter::Size::Double, merge ? TEMP1 : TEMP0, STATE, offset);
    }

    return true;
}

static bool TranslateShiftImmediate(Translation& t, Types::U32 instruction, Types::U32 vd, Types::U32 vm)
{
    const bool bit6 = (instruction & 64u) != 0;
    const bool unsignedForm = (instruction & (1u << 24)) != 0;
    const Types::U32 operation = Bits(instruction, 8, 4);
    const Types::U32 amount = Bits(instruction, 16, 6) | ((instruction & 128u) >> 1);

    if ((amount & 0x78u) == 0) return TranslateModifiedImmediate(t, instruction, vd);

    if (operation == 8 || operation == 10)
    {
        if ((instruction & 128u) != 0) return false;

        const bool narrow = operation == 8;

        if (narrow && (unsignedForm || (vm & 1u) != 0)) return false;           // Unsigned narrows are VQSHRUN
        if (!narrow && (bit6 || (vd & 1u) != 0)) return false;

        const Types::U32 opcode = narrow ? (bit6 ? 0x11u : 0x10u) : 0x14u;

        LoadVector(t, VM, vm, narrow);
        A64Emitter::Emit(t.buffer, 0x0F000400u | (unsignedForm ? UNSIGNED : 0u) | (amount << 16) | (opcode << 11) | (VM << 5) | VD);
        StoreVector(t, VD, vd, !narrow);

        return true;
    }

    Types::U32 opcode = 0;

    switch (operation)
    {
        case 0: opcode = 0x00; break;                                          // VSHR
        case 1: opcode = 0x02; break;                                          // VSRA
        case 2: opcode = 0x04; break;                                          // VRSHR
        case 3: opcode = 0x06; break;                                          // VRSRA
        case 4:                                                                // VSRI
            if (!unsignedForm) return false;
            opcode = 0x08;
            break;
        case 5: opcode = 0x0A; break;                                          // VSHL, VSLI
        default: return false;
    }

    if (bit6 && ((vd | vm) & 1u) != 0) return false;

    LoadVector(t, VD, vd, bit6);
    LoadVector(t, VM, vm, bit6);
    A64Emitter::Emit(t.buffer, 0x0F000400u | QUAD | (unsignedForm ? UNSIGNED : 0u) | (amount << 16) | (opcode << 11) | (VM << 5) | VD);
    StoreVector(t, VD, vd, bit6);

    return true;
}

static bool TranslateExtract(Translation& t, Types::U32 instruction, Types::U32 vd, Types::U32 vn, Types::U32 vm)
{
    const bool quad = (instruction & 64u) != 0;
    const Types::U32 offset = Bits(instruction, 8, 4);

    if (quad ? ((vd | vn | vm) & 1u) != 0 : offset >= 8) return false;

    LoadVector(t, VN, vn, quad);
    LoadVector(t, VM, vm, quad);
    A64Emitter::Emit(t.buffer, 0x2E000000u | (quad ? QUAD : 0u) | (offset << 11) | Operands(VD, VN, VM));
    StoreVector(t, VD, vd, quad);

    return true;
}

static bool TranslateTable(Translation& t, Types::U32 instruction, Types::U32 vd, Types::U32 vn, Types::U32 vm)
{
    const Types::U32 count = Bits(instruction, 8, 2) + 1;
    const bool extend = (instruction & 64u) != 0;

    if (vn + count > 32) return false;
    if (extend && (count & 1u) != 0) return false;                             // The zero-filled half would not keep Vd

    for (Types::U32 index = 0; index < count; ++index) LoadVector(t, VTABLE + index / 2 + (index & 1u) * 2, vn + index, false);
    // Pair D registers up: ins vT.d[1], vHigh.d[0]
    for (Types::U32 index = 1; index < count; index += 2)
        A64Emitter::Emit(t.buffer, 0x6E180400u | ((VTABLE + 2 + index / 2) << 5) | (VTABLE + index / 2));

    LoadVector(t, VD, vd, false);
    LoadVector(t, VM, vm, false);
    A64Emitter::Emit(t.buffer, 0x0E000000u | (count > 2 ? 1u << 13 : 0u) | (extend ? 1u << 12 : 0u) | Operands(VD, VTABLE, VM));
    StoreVector(t, VD, vd, false);

    return true;
}

static bool TranslateDuplicateLane(Translation& t, Types::U32 instruction, Types::U32 vd, Types::U32 vm)
{
    const bool quad = (instruction & 64u) != 0;
    const Types::U32 lane = Bits(instruction, 16, 4);

    if ((lane & 7u) == 0 || (quad && (vd & 1u) != 0)) return false;

    LoadVector(t, VM, vm, false);
    A64Emitter::Emit(t.buffer, 0x0E000400u | QUAD | (lane << 16) | (VM << 5) | VD);
    StoreVector(t, VD, vd, quad);

    return true;
}

static bool TranslatePermute(Translation& t, Types::U32 operation, Types::U32 size, bool quad, Types::U32 vd, Types::U32 vm)
{
    if (quad && ((vd | vm) & 1u) != 0) return false;
    if (vd == vm) return false;

    LoadVector(t, VD, vd, quad);
    LoadVector(t, VM, vm, quad);

    if (operation == 0)
    {
        if (size != 0) return false;

        StoreVector(t, VM, vd, quad);
        StoreVector(t, VD, vm, quad);

        return true;
    }

    if (size == 3 || (operation != 1 && size == 2 && !quad)) return false;

    const Types::U32 opcode = operation == 1 ? 2u : operation == 2 ? 1u : 3u;   // TRN, UZP, ZIP
    const Types::U32 base = 0x0E000800u | (quad ? QUAD : 0u) | (size << 22);

    A64Emitter::Emit(t.buffer, base | (opcode << 12) | Operands(VR, VD, VM));
    A64Emitter::Emit(t.buffer, base | ((opcode | 4u) << 12) | Operands(VN, VD, VM));
    StoreVector(t, VR, vd, quad);
    StoreVector(t, VN, vm, quad);

    return true;
}

static bool TranslateTwoMisc(Translation& t, Types::U32 instruction, Types::U32 vd, Types::U32 vm)
{
    const bool quad = (instruction & 64u) != 0;
    const Types::U32 size = Bits(instruction, 18, 2);
    const Types::U32 group = Bits(instruction, 16, 2);
    const Types::U32 operation = Bits(instruction, 7, 4);
    Types::U32 word = 0;
    Types::U32 largest = 2;

    if (group == 2)
    {
        if (operation < 4) return TranslatePermute(t, operation, size, quad, vd, vm);
        if (quad || size == 3) return false;

        const bool narrow = operation == 4;                                    // VMOVN, else VSHLL by the lane width

        if (!narrow && operation != 6) return false;
        if (((narrow ? vm : vd) & 1u) != 0) return false;

        LoadVector(t, VM, vm, narrow);
        A64Emitter::Emit(t.buffer, (narrow ? 0x0E212800u : 0x2E213800u) | (size << 22) | (VM << 5) | VD);
        StoreVector(t, VD, vd, !narrow);

        return true;
    }

    if (group == 0)
    {
        switch (operation)
        {
            case 0: word = 0x0E200800u; break;                                 // VREV64
            case 1: word = 0x2E200800u; largest = 1; break;                    // VREV32
            case 2: word = 0x0E201800u; largest = 0; break;                    // VREV16
            case 4: word = 0x0E202800u; break;                                 // VPADDL.S
            case 5: word = 0x2E202800u; break;                                 // VPADDL.U
            case 8: word = 0x0E204800u; break;                                 // VCLS
            case 9: word = 0x2E204800u; break;                                 // VCLZ
            case 10: word = 0x0E205800u; largest = 0; break;                   // VCNT
            case 11: word = 0x2E205800u; largest = 0; break;                   // VMVN
            case 12: word = 0x0E206800u; break;                                // VPADAL.S
            case 13: word = 0x2E206800u; break;                                // VPADAL.U
            default: return false;
        }
    }
    else if (group == 1)
    {
        switch (operation)
        {
            case 0: word = 0x0E208800u; break;                                 // VCGT #0
            case 1: word = 0x2E208800u; break;                                 // VCGE #0
            case 2: word = 0x0E209800u; break;                                 // VCEQ #0
            case 3: word = 0x2E209800u; break;                                 // VCLE #0
            case 4: word = 0x0E20A800u; break;                                 // VCLT #0
            case 6: word = 0x0E20B800u; break;                                 // VABS
            case 7: word = 0x2E20B800u; break;                                 // VNEG
            default: return false;
        }
    }
    else return false;

    if (size > largest || (quad && ((vd | vm) & 1u) != 0)) return false;

    LoadVector(t, VD, vd, quad);
    LoadVector(t, VM, vm, quad);
    A64Emitter::Emit(t.buffer, word | QUAD | (size << 22) | (VM << 5) | VD);
    StoreVector(t, VD, vd, quad);

    return true;
}

static bool TranslateThreeDifferent(Translation& t, Types::U32 instruction, Types::U32 vd, Types::U32 vn, Types::U32 vm)
{
    const bool unsignedForm = (instruction & (1u << 24)) != 0;
    const Types::U32 operation = Bits(instruction, 8, 4);
    const Types::U32 size = Bits(instruction, 20, 2);
    const bool wideFirst = operation == 1 || operation == 3;
    const bool narrow = operation == 4 || operation == 6;

    if (operation == 9 || operation == 11 || operation == 13 || operation == 15) return false;
    if (operation == 14 && (unsignedForm || size != 0)) return false;
    if (!narrow && (vd & 1u) != 0) return false;
    if ((wideFirst || narrow) && (vn & 1u) != 0) return false;
    if (narrow && (vm & 1u) != 0) return false;

    if (!narrow) LoadVector(t, VD, vd, true);

    LoadVector(t, VN, vn, wideFirst || narrow);
    LoadVector(t, VM, vm, narrow);
    A64Emitter::Emit(t.buffer, 0x0E200000u | (unsignedForm ? UNSIGNED : 0u) | (size << 22) | (operation << 12) | Operands(VD, VN, VM));
    StoreVector(t, VD, vd, !narrow);

    return true;
}

static bool TranslateByScalar(Translation& t, Types::U32 instruction, Types::U32 vd, Types::U32 vn)
{
    const bool bit24 = (instruction & (1u << 24)) != 0;
    const Types::U32 operation = Bits(instruction, 8, 4);
    const Types::U32 size = Bits(instruction, 20, 2);
    const Types::U32 high = Bits(instruction, 5, 1);
    const bool isLong = (operation & 2u) != 0;
    Types::U32 word = 0;

    if (size != 1 && size != 2) return false;

    switch (operation)
    {
        case 0: word = 0x2F000000u; break;                                     // VMLA
        case 4: word = 0x2F004000u; break;                                     // VMLS
        case 8: word = 0x0F008000u; break;                                     // VMUL
        case 2: word = 0x0F002000u; break;                                     // VMLAL
        case 6: word = 0x0F006000u; break;                                     // VMLSL
        case 10: word = 0x0F00A000u; break;                                    // VMULL
        default: return false;
    }

    const bool quad = !isLong && bit24;

    if (isLong ? (vd & 1u) != 0 : (quad && ((vd | vn) & 1u) != 0)) return false;

    const Types::U32 vm = size == 1 ? Bits(instruction, 0, 3) : Bits(instruction, 0, 4);
    const Types::U32 lane = size == 1 ? (high << 1) | Bits(instruction, 3, 1) : high;
    const Types::U32 laneBits = size == 1 ? ((lane & 1u) << 20) | ((lane >> 1) << 21) : lane << 21;

    if (isLong && bit24) word |= UNSIGNED;
    if (!isLong) word |= QUAD;

    LoadVector(t, VD, vd, isLong || quad);
    LoadVector(t, VN, vn, quad);
    LoadVector(t, VM, vm, false);
    A64Emitter::Emit(t.buffer, word | (size << 22) | laneBits | Operands(VD, VN, VM));
    StoreVector(t, VD, vd, isLong || quad);

    return true;
}

static bool TranslateCrypto(Translation& t, Types::U32 instruction, Types::U32 vd, Types::U32 vn, Types::U32 vm)
{
    if (!HostHasCrypto() || (vd & 1u) != 0) return false;

    if ((instruction & 0xFFB00F50u) == 0xF2A00E00u)
    {
        LoadVector(t, VN, vn, false);
        LoadVector(t, VM, vm, false);
        A64Emitter::Emit(t.buffer, 0x0EE0E000u | Operands(VD, VN, VM));        // PMULL .1q, .1d, .1d
        StoreVector(t, VD, vd, true);

        return true;
    }

    if ((vm & 1u) != 0) return false;

    const bool threeRegisters = (instruction & 0x00B00000u) != 0x00B00000u || (instruction & 0x01000000u) == 0;
    Types::U32 word = 0;

    if (threeRegisters)
    {
        static constexpr Types::U32 SHA1_WORDS[4] = { 0x5E000000u, 0x5E001000u, 0x5E002000u, 0x5E003000u };
        static constexpr Types::U32 SHA256_WORDS[3] = { 0x5E004000u, 0x5E005000u, 0x5E006000u };
        const Types::U32 size = Bits(instruction, 20, 2);
        const bool sha256 = (instruction & (1u << 24)) != 0;

        if ((vn & 1u) != 0 || (sha256 && size == 3)) return false;

        word = (sha256 ? SHA256_WORDS[size] : SHA1_WORDS[size]) | Operands(VD, VN, VM);
        LoadVector(t, VN, vn, true);
    }
    else if ((instruction & 0xFFBF0F10u) == 0xF3B00300u)
    {
        word = 0x4E284800u | (Bits(instruction, 6, 2) << 12) | (VM << 5) | VD; // AESE, AESD, AESMC, AESIMC
    }
    else if ((instruction & 0xFFBF0FD0u) == 0xF3B902C0u) word = 0x5E280800u | (VM << 5) | VD;
    else if ((instruction & 0xFFBF0F90u) == 0xF3BA0380u)
    {
        word = ((instruction & 64u) != 0 ? 0x5E282800u : 0x5E281800u) | (VM << 5) | VD;
    }
    else return false;

    LoadVector(t, VD, vd, true);
    LoadVector(t, VM, vm, true);
    A64Emitter::Emit(t.buffer, word);
    StoreVector(t, VD, vd, true);

    return true;
}

static Types::U32 HelperVectorTransfer(Arm32::State* state, CpuState::Core* core, Types::U32 address, Types::U32 packed)
{
    const Types::U32 offset = packed & 0xFFFu;
    const Types::U32 bytes = (packed >> 12) & 0xFFFu;
    const bool load = (packed >> 31) != 0;
    Types::U8* registers = reinterpret_cast<Types::U8*>(state->d) + offset;

    if (!load) state->exclusiveBytes = 0;

    if (Types::U8* host = Mmu::CachedHost(*core, address, bytes, load ? Types::AccessType::Read : Types::AccessType::Write))
    {
        if (load) std::memcpy(registers, host, bytes);
        else std::memcpy(host, registers, bytes);

        FillLine(*core, address, load ? Types::AccessType::Read : Types::AccessType::Write);

        return 0;
    }

    Types::U8 staged[sizeof(state->d)];
    const Types::U32 step = (bytes & 7u) == 0 ? 8u : 4u;

    for (Types::U32 done = 0; done < bytes; done += step)
    {
        Types::Status status = Types::Status::Ok;
        Types::U64 value = 0;

        if (load)
        {
            value = Mmu::Read(*core, address + done, static_cast<Types::AccessSize>(step), status);
            std::memcpy(staged + done, &value, step);
        }
        else
        {
            std::memcpy(&value, registers + done, step);
            Mmu::Write(*core, address + done, value, static_cast<Types::AccessSize>(step), status);
        }

        if (Types::IsOk(status)) continue;

        state->fault = Mmu::LastFault(core->coreIndex);

        return 1;
    }

    if (load) std::memcpy(registers, staged, bytes);

    FillLine(*core, address, load ? Types::AccessType::Read : Types::AccessType::Write);

    return 0;
}

static void CopyPiece(Translation& t, bool load, Types::U32 memoryOffset, Types::U32 stateOffset, Types::U32 bytes)
{
    const Types::U32 from = load ? TEMP3 : STATE, to = load ? STATE : TEMP3;
    const Types::U32 fromOffset = load ? memoryOffset : stateOffset, toOffset = load ? stateOffset : memoryOffset;

    if (bytes == 16)
    {
        A64Emitter::LoadPair(t.buffer, true, A64Emitter::PairMode::Offset, TEMP1, TEMP2, from, static_cast<Types::I32>(fromOffset));
        A64Emitter::StorePair(t.buffer, true, A64Emitter::PairMode::Offset, TEMP1, TEMP2, to, static_cast<Types::I32>(toOffset));
        return;
    }

    const A64Emitter::Size size = bytes == 8 ? A64Emitter::Size::Double : A64Emitter::Size::Word;

    A64Emitter::LoadImm(t.buffer, size, TEMP1, from, fromOffset);
    A64Emitter::StoreImm(t.buffer, size, TEMP1, to, toOffset);
}

static void EmitVectorTransfer(Translation& t, bool load, Types::U32 address, Types::U32 registerOffset, Types::U32 bytes)
{
    A64Emitter::Label miss;
    A64Emitter::Label done;

    A64Emitter::InitLabel(miss);
    A64Emitter::InitLabel(done);
    A64Emitter::MovReg(t.buffer, false, 2, address);

    if (bytes <= INLINE_TRANSFER_BYTES)
    {
        const Types::U32 widest = ((registerOffset | bytes) & 7u) != 0 ? 4u : 16u;

        EmitFindLine(t, 2, bytes, load ? offsetof(InlineCache, reads) : offsetof(InlineCache, writes), miss);
        A64Emitter::AddReg(t.buffer, true, false, TEMP3, TEMP3, 2, A64Emitter::Shift::Lsl, 0);

        for (Types::U32 at = 0; at < bytes;)
        {
            const Types::U32 piece = bytes - at < widest ? bytes - at : widest;

            CopyPiece(t, load, at, VECTOR_OFFSET + registerOffset + at, piece);
            at += piece;
        }

        if (!load) A64Emitter::StoreImm(t.buffer, A64Emitter::Size::Word, A64Emitter::ZR, STATE, EXCLUSIVE_BYTES_OFFSET);

        A64Emitter::B(t.buffer, done);
    }

    A64Emitter::Bind(t.buffer, miss);
    EmitCallPrepare(t);
    A64Emitter::MovReg(t.buffer, true, 0, STATE);
    A64Emitter::MovReg(t.buffer, true, 1, CORE);
    A64Emitter::MovImm32(t.buffer, 3, registerOffset | (bytes << 12) | (load ? 1u << 31 : 0u));
    A64Emitter::MovImm64(t.buffer, CALL_TEMP, reinterpret_cast<Types::U64>(&HelperVectorTransfer));
    A64Emitter::Blr(t.buffer, CALL_TEMP);
    EmitCallRestore(t);

    A64Emitter::Cbz(t.buffer, false, 0, done);
    EmitRecordInstruction(t);
    EmitExit(t, Arm32::Result::MemoryFault, t.pc, t.index - t.retiredBase, ModeBits(t.thumb, t.itState));
    A64Emitter::Bind(t.buffer, done);
}

static bool TranslateStructure(Translation& t, Types::U32 instruction, Types::U32 vd)
{
    const Types::U32 kind = Bits(instruction, 8, 4);
    const Types::U32 count = kind == 7 ? 1u : kind == 10 ? 2u : kind == 6 ? 3u : kind == 2 ? 4u : 0u;
    const Types::U32 rn = Bits(instruction, 16, 4);
    const Types::U32 rm = Bits(instruction, 0, 4);

    if (count == 0 || rn == 15 || vd + count > 32) return false;               // VLD2-VLD4 de-interleave

    EmitVectorTransfer(t, (instruction & (1u << 21)) != 0, HostRegister(rn), vd * 8u, count * 8u);

    if (rm == 13) A64Emitter::AddImm(t.buffer, false, false, HostRegister(rn), HostRegister(rn), count * 8u, false);
    else if (rm != 15)
        A64Emitter::AddReg(t.buffer, false, false, HostRegister(rn), HostRegister(rn), HostRegister(rm), A64Emitter::Shift::Lsl, 0);

    return true;
}

static bool TranslateVectorMultiple(Translation& t, Types::U32 instruction)
{
    const bool wide = (instruction & 0x100u) != 0;
    const bool before = (instruction & (1u << 24)) != 0;
    const bool up = (instruction & (1u << 23)) != 0;
    const bool writeback = (instruction & (1u << 21)) != 0;
    const bool load = (instruction & (1u << 20)) != 0;
    const Types::U32 rn = Bits(instruction, 16, 4);
    const Types::U32 offset = Bits(instruction, 0, 8) * 4u;
    const bool single = before && !writeback;
    const Types::U32 lane = wide ? 8u : 4u;
    const Types::U32 count = single ? 1u : offset / lane;
    const Types::U32 first = wide ? Bits(instruction, 12, 4) | ((instruction >> 18) & 16u)
                                  : Bits(instruction, 12, 4) * 2u + Bits(instruction, 22, 1);

    if (!before && !up) return false;                                          // Two-register transfers and unallocated forms
    if (before && writeback && up) return false;
    if (count == 0 || first + count > 32 || (!single && wide && (offset & 7u) != 0)) return false;
    if (writeback && rn == 15) return false;

    Types::U32 base = TEMP0;

    if (rn == 15) A64Emitter::MovImm32(t.buffer, TEMP0, (t.pc + (t.thumb ? 4u : 8u)) & ~3u);
    else base = HostRegister(rn);

    if (single ? offset == 0 : up) {}
    else if (up) A64Emitter::AddImm(t.buffer, false, false, TEMP0, base, offset, false);
    else A64Emitter::SubImm(t.buffer, false, false, TEMP0, base, offset, false);

    EmitVectorTransfer(t, load, (single ? offset == 0 : up) ? base : TEMP0, first * lane, count * lane);

    if (writeback && up) A64Emitter::AddImm(t.buffer, false, false, HostRegister(rn), HostRegister(rn), offset, false);
    if (writeback && !up) A64Emitter::SubImm(t.buffer, false, false, HostRegister(rn), HostRegister(rn), offset, false);

    return true;
}

static bool TranslateVectorMove(Translation& t, Types::U32 bits)
{
    const Types::U32 rn = Bits(bits, 16, 4);
    const Types::U32 rt = Bits(bits, 12, 4);
    const bool load = (bits & (1u << 20)) != 0;

    if ((bits & 0x0FE00FD0u) == 0x0C400B10u)                                   // VMOV Dm, Rt, Rn
    {
        const Types::U32 offset = VECTOR_OFFSET + (Bits(bits, 0, 4) | ((bits >> 1) & 16u)) * 8u;

        if (rt == 15 || rn == 15 || (load && rt == rn)) return false;

        if (load) A64Emitter::LoadPair(t.buffer, false, A64Emitter::PairMode::Offset, HostRegister(rt), HostRegister(rn), STATE,
                                       static_cast<Types::I32>(offset));
        else A64Emitter::StorePair(t.buffer, false, A64Emitter::PairMode::Offset, HostRegister(rt), HostRegister(rn), STATE,
                                   static_cast<Types::I32>(offset));

        return true;
    }

    if ((bits & 0x0FE00F7Fu) == 0x0E000A10u)                                   // VMOV Sn, Rt
    {
        const Types::U32 offset = VECTOR_OFFSET + (rn * 2u + Bits(bits, 7, 1)) * 4u;

        if (rt == 15) return false;

        if (load) A64Emitter::LoadImm(t.buffer, A64Emitter::Size::Word, HostRegister(rt), STATE, offset);
        else A64Emitter::StoreImm(t.buffer, A64Emitter::Size::Word, HostRegister(rt), STATE, offset);

        return true;
    }

    if ((bits & 0x0F000F1Fu) != 0x0E000B10u || rt == 15) return false;

    const Types::U32 reg = rn | ((bits >> 3) & 16u);

    if (!load && (bits & (1u << 23)) != 0)                                     // VDUP Rt
    {
        const bool quad = (bits & (1u << 21)) != 0;
        const Types::U32 lane = (bits & (1u << 22)) != 0 ? 1u : (bits & 32u) != 0 ? 2u : 4u;

        if ((bits & 64u) != 0 || (lane == 1 && (bits & 32u) != 0) || (quad && (reg & 1u) != 0)) return false;

        A64Emitter::Emit(t.buffer, 0x4E000C00u | (lane << 16) | (HostRegister(rt) << 5) | VD);
        StoreVector(t, VD, reg, quad);

        return true;
    }

    if ((bits & (1u << 22)) != 0 || (bits & 0x60u) != 0 || (bits & (1u << 23)) != 0) return false;

    const Types::U32 offset = VECTOR_OFFSET + reg * 8u + Bits(bits, 21, 1) * 4u;   // VMOV.32 Dn[x], Rt

    if (load) A64Emitter::LoadImm(t.buffer, A64Emitter::Size::Word, HostRegister(rt), STATE, offset);
    else A64Emitter::StoreImm(t.buffer, A64Emitter::Size::Word, HostRegister(rt), STATE, offset);

    return true;
}

static bool TranslateNeonData(Translation& t, Types::U32 instruction)
{
    const Types::U32 vd = Bits(instruction, 12, 4) | ((instruction >> 18) & 16u);
    const Types::U32 vn = Bits(instruction, 16, 4) | ((instruction >> 3) & 16u);
    const Types::U32 vm = Bits(instruction, 0, 4) | ((instruction >> 1) & 16u);

    if (Arm32Internal::IsCrypto(instruction)) return TranslateCrypto(t, instruction, vd, vn, vm);
    if ((instruction & 0x00800000u) == 0) return TranslateThreeSame(t, instruction, vd, vn, vm);
    if ((instruction & 0x10u) != 0) return TranslateShiftImmediate(t, instruction, vd, vm);

    if ((instruction & 0x00300000u) == 0x00300000u)
    {
        if ((instruction & 0x01000000u) == 0) return TranslateExtract(t, instruction, vd, vn, vm);
        if ((instruction & 0x800u) == 0) return TranslateTwoMisc(t, instruction, vd, vm);
        if ((instruction & 0xC00u) == 0x800u) return TranslateTable(t, instruction, vd, vn, vm);
        if ((instruction & 0xF80u) == 0xC00u) return TranslateDuplicateLane(t, instruction, vd, vm);

        return false;
    }

    if ((instruction & 0x40u) == 0) return TranslateThreeDifferent(t, instruction, vd, vn, vm);

    return TranslateByScalar(t, instruction, vd, vn);
}

bool Arm32JitInternal::TranslateVector(Translation& t)
{
    // The CPACR check is part of the block key, so a block is only built for one setting.
    if (!t.floating) return false;

    Types::U32 instruction = t.instruction;
    const Types::U32 prefix = instruction >> 24;

    if (t.thumb)
    {
        if (prefix == 0xEFu || prefix == 0xFFu) instruction = (instruction & 0xFFFFFFu) | 0xF2000000u | ((instruction >> 4) & 0x1000000u);
        else if (prefix == 0xF9u) instruction = (instruction & 0xFFFFFFu) | 0xF4000000u;
        else if (prefix != 0xECu && prefix != 0xEDu && prefix != 0xEEu) return false;
    }
    else if ((prefix & 0xF0u) == 0xF0u && prefix != 0xF2u && prefix != 0xF3u && prefix != 0xF4u) return false;

    if ((instruction & 0xFE000000u) == 0xF2000000u) return TranslateNeonData(t, instruction);

    if ((instruction & 0xFF000000u) == 0xF4000000u)
    {
        const Types::U32 vd = Bits(instruction, 12, 4) | ((instruction >> 18) & 16u);

        return (instruction & 0x00900000u) == 0 && TranslateStructure(t, instruction, vd);
    }

    const Types::U32 bits = instruction & 0x0FFFFFFFu;

    if ((bits & 0x0F000E00u) == 0x0E000A00u || (bits & 0x0FE00E00u) == 0x0C400A00u) return TranslateVectorMove(t, bits);
    if ((bits & 0x0E000E00u) == 0x0C000A00u) return TranslateVectorMultiple(t, bits);

    return false;
}
