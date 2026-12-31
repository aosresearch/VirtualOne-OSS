#pragma once

#include "Types.hpp"

#include <cstring>

// A small x86-64 assembler. It writes straight into the code region and never checks space itself: X86Jit reserves the
// largest block it can produce before it starts one.
namespace X86
{
    using Reg = Types::U8;

    static constexpr Reg RAX = 0, RCX = 1, RDX = 2, RBX = 3, RSP = 4, RBP = 5, RSI = 6, RDI = 7;
    static constexpr Reg R8 = 8, R9 = 9, R10 = 10, R11 = 11, R12 = 12, R13 = 13, R14 = 14, R15 = 15;
    static constexpr Reg NO_REG = 0xFF;

    enum Cond : Types::U8
    {
        CC_O = 0, CC_NO, CC_B, CC_AE, CC_E, CC_NE, CC_BE, CC_A, CC_S, CC_NS, CC_P, CC_NP, CC_L, CC_GE, CC_LE, CC_G
    };

    // The /digit of the 81/83 and C1/D3 instruction groups.
    enum Alu : Types::U8 { ADD = 0, OR = 1, ADC = 2, SBB = 3, AND = 4, SUB = 5, XOR = 6, CMP = 7 };
    enum Shift : Types::U8 { ROL = 0, ROR = 1, SHL = 4, SHR = 5, SAR = 7 };

    struct Mem
    {
        Reg base;
        Types::I32 disp;
        Reg index = NO_REG;
        Types::U8 scale = 0; // log2
    };

    // Opcode maps
    static constexpr Types::U8 M0 = 0, M0F = 1, M38 = 2, M3A = 3;

    struct Label
    {
        static constexpr Types::U32 MAX_USES = 12;
        Types::U8* target = nullptr;
        Types::U8* uses[MAX_USES]; // address just past each rel32
        Types::U32 count = 0;
    };

    class Emitter
    {
    public:
        Types::U8* p = nullptr;

        void B(Types::U8 v) { *p++ = v; }
        void D(Types::U32 v) { std::memcpy(p, &v, 4); p += 4; }
        void Q(Types::U64 v) { std::memcpy(p, &v, 8); p += 8; }

        // reg, rm both registers. `prefix` is a mandatory prefix (66/F2/F3) or 0. byteRegs forces REX for SIL/DIL/BPL.
        void RR(Types::U8 prefix, bool w, Types::U8 map, Types::U8 op, Reg reg, Reg rm, bool byteRegs = false)
        {
            if (prefix) B(prefix);
            const Types::U8 rex = static_cast<Types::U8>(0x40 | (w ? 8 : 0) | (reg >= 8 ? 4 : 0) | (rm >= 8 ? 1 : 0));
            if (rex != 0x40 || (byteRegs && (NeedsRex(reg) || NeedsRex(rm)))) B(rex);
            Opcode(map, op);
            B(static_cast<Types::U8>(0xC0 | ((reg & 7) << 3) | (rm & 7)));
        }

        void RM(Types::U8 prefix, bool w, Types::U8 map, Types::U8 op, Reg reg, const Mem& m, bool byteReg = false)
        {
            if (prefix) B(prefix);
            const bool hasIndex = m.index != NO_REG;
            const Types::U8 rex = static_cast<Types::U8>(0x40 | (w ? 8 : 0) | (reg >= 8 ? 4 : 0) | (hasIndex && m.index >= 8 ? 2 : 0) |
                                                         (m.base >= 8 ? 1 : 0));
            if (rex != 0x40 || (byteReg && NeedsRex(reg))) B(rex);
            Opcode(map, op);

            const Types::U8 r = static_cast<Types::U8>((reg & 7) << 3);
            const bool sib = hasIndex || (m.base & 7) == RSP;
            Types::U8 mod = 2;
            if (m.disp == 0 && (m.base & 7) != RBP) mod = 0;
            else if (m.disp >= -128 && m.disp <= 127) mod = 1;

            B(static_cast<Types::U8>((mod << 6) | r | (sib ? 4 : (m.base & 7))));
            if (sib) B(static_cast<Types::U8>((m.scale << 6) | ((hasIndex ? (m.index & 7) : 4) << 3) | (m.base & 7)));
            if (mod == 1) B(static_cast<Types::U8>(m.disp));
            if (mod == 2) D(static_cast<Types::U32>(m.disp));
        }

        // ---- moves
        void Mov(bool w, Reg d, Reg s) { RR(0, w, M0, 0x8B, d, s); }
        void Load64(Reg d, const Mem& m) { RM(0, true, M0, 0x8B, d, m); }
        void Load32(Reg d, const Mem& m) { RM(0, false, M0, 0x8B, d, m); }
        void Store64(const Mem& m, Reg s) { RM(0, true, M0, 0x89, s, m); }
        void Store32(const Mem& m, Reg s) { RM(0, false, M0, 0x89, s, m); }
        void Store8(const Mem& m, Reg s) { RM(0, false, M0, 0x88, s, m, true); }

        void LoadZx(Reg d, const Mem& m, Types::U32 bytes)
        {
            if (bytes == 8) Load64(d, m);
            else if (bytes == 4) Load32(d, m);
            else RM(0, false, M0F, bytes == 2 ? 0xB7 : 0xB6, d, m);
        }

        void LoadSx(bool w, Reg d, const Mem& m, Types::U32 bytes)
        {
            if (bytes == 4) RM(0, true, M0, 0x63, d, m);
            else RM(0, w, M0F, bytes == 2 ? 0xBF : 0xBE, d, m);
        }

        void Store(const Mem& m, Reg s, Types::U32 bytes)
        {
            if (bytes == 8) Store64(m, s);
            else if (bytes == 4) Store32(m, s);
            else if (bytes == 2) RM(0x66, false, M0, 0x89, s, m);
            else Store8(m, s);
        }

        void StoreImm(const Mem& m, Types::I32 imm, Types::U32 bytes)
        {
            RM(bytes == 2 ? 0x66 : 0, bytes == 8, M0, bytes == 1 ? 0xC6 : 0xC7, 0, m);
            if (bytes == 1) B(static_cast<Types::U8>(imm));
            else if (bytes == 2) { B(static_cast<Types::U8>(imm)); B(static_cast<Types::U8>(imm >> 8)); }
            else D(static_cast<Types::U32>(imm));
        }

        // Never touches the flags.
        void MovImm(Reg d, Types::U64 v)
        {
            if (v <= 0xFFFFFFFFull)
            {
                if (d >= 8) B(0x41);
                B(static_cast<Types::U8>(0xB8 | (d & 7)));
                D(static_cast<Types::U32>(v));
                return;
            }
            B(static_cast<Types::U8>(0x48 | (d >= 8 ? 1 : 0)));
            if (static_cast<Types::I64>(v) == static_cast<Types::I32>(v))
            {
                B(0xC7);
                B(static_cast<Types::U8>(0xC0 | (d & 7)));
                D(static_cast<Types::U32>(v));
                return;
            }
            B(static_cast<Types::U8>(0xB8 | (d & 7)));
            Q(v);
        }

        void Lea(bool w, Reg d, const Mem& m) { RM(0, w, M0, 0x8D, d, m); }
        void MovZxReg(Reg d, Reg s, Types::U32 bytes)
        {
            if (bytes == 8) Mov(true, d, s);
            else if (bytes == 4) Mov(false, d, s);
            else RR(0, false, M0F, bytes == 2 ? 0xB7 : 0xB6, d, s, bytes == 1);
        }
        void MovSxReg(bool w, Reg d, Reg s, Types::U32 bytes)
        {
            if (bytes == 8) Mov(true, d, s);
            else if (bytes == 4) RR(0, w, M0, 0x63, d, s);
            else RR(0, w, M0F, bytes == 2 ? 0xBF : 0xBE, d, s, bytes == 1);
        }

        // ---- integer
        void AluRR(Alu op, bool w, Reg d, Reg s) { RR(0, w, M0, static_cast<Types::U8>((op << 3) | 3), d, s); }
        void AluRM(Alu op, bool w, Reg d, const Mem& m) { RM(0, w, M0, static_cast<Types::U8>((op << 3) | 3), d, m); }
        void AluRI(Alu op, bool w, Reg d, Types::I32 imm)
        {
            const bool small = imm >= -128 && imm <= 127;
            RR(0, w, M0, small ? 0x83 : 0x81, op, d);
            if (small) B(static_cast<Types::U8>(imm)); else D(static_cast<Types::U32>(imm));
        }
        void AluMI(Alu op, bool w, const Mem& m, Types::I32 imm)
        {
            const bool small = imm >= -128 && imm <= 127;
            RM(0, w, M0, small ? 0x83 : 0x81, op, m);
            if (small) B(static_cast<Types::U8>(imm)); else D(static_cast<Types::U32>(imm));
        }
        void AluMI8(Alu op, const Mem& m, Types::U8 imm) { RM(0, false, M0, 0x80, op, m); B(imm); }
        void AluR8M(Alu op, Reg d, const Mem& m) { RM(0, false, M0, static_cast<Types::U8>((op << 3) | 2), d, m, true); }
        void Test(bool w, Reg a, Reg b) { RR(0, w, M0, 0x85, b, a); }
        void TestImm8(Reg a, Types::U8 imm) { RR(0, false, M0, 0xF6, 0, a, true); B(imm); }
        void Not(bool w, Reg d) { RR(0, w, M0, 0xF7, 2, d); }
        void Neg(bool w, Reg d) { RR(0, w, M0, 0xF7, 3, d); }
        void MulRax(bool w, Reg s) { RR(0, w, M0, 0xF7, 4, s); }
        void ImulRax(bool w, Reg s) { RR(0, w, M0, 0xF7, 5, s); }
        void DivRax(bool w, Reg s) { RR(0, w, M0, 0xF7, 6, s); }
        void IdivRax(bool w, Reg s) { RR(0, w, M0, 0xF7, 7, s); }
        void SignExtendRax(bool w) { if (w) B(0x48); B(0x99); }
        void Imul(bool w, Reg d, Reg s) { RR(0, w, M0F, 0xAF, d, s); }
        void ShiftImm(Shift op, bool w, Reg d, Types::U8 n) { if (n == 0) return; RR(0, w, M0, 0xC1, op, d); B(n); }
        void ShiftCl(Shift op, bool w, Reg d) { RR(0, w, M0, 0xD3, op, d); }
        void Shrd(bool w, Reg d, Reg s, Types::U8 n) { RR(0, w, M0F, 0xAC, s, d); B(n); }
        void Bsr(bool w, Reg d, Reg s) { RR(0, w, M0F, 0xBD, d, s); }
        void BtImm(bool w, Reg r, Types::U8 bit) { RR(0, w, M0F, 0xBA, 4, r); B(bit); }
        void Bswap(bool w, Reg r)
        {
            const Types::U8 rex = static_cast<Types::U8>(0x40 | (w ? 8 : 0) | (r >= 8 ? 1 : 0));
            if (rex != 0x40) B(rex);
            B(0x0F);
            B(static_cast<Types::U8>(0xC8 | (r & 7)));
        }
        void Cmov(Cond c, bool w, Reg d, Reg s) { RR(0, w, M0F, static_cast<Types::U8>(0x40 | c), d, s); }
        void SetReg(Cond c, Reg d) { RR(0, false, M0F, static_cast<Types::U8>(0x90 | c), 0, d, true); }
        void SetMem(Cond c, const Mem& m) { RM(0, false, M0F, static_cast<Types::U8>(0x90 | c), 0, m); }
        void Cmc() { B(0xF5); }
        void Mfence() { B(0x0F); B(0xAE); B(0xF0); }
        void Pause() { B(0xF3); B(0x90); }

        // ---- atomics
        void SizedLocked(Types::U32 bytes, Types::U8 map, Types::U8 op8, Reg reg, const Mem& m, bool lock)
        {
            if (lock) B(0xF0);
            RM(bytes == 2 ? 0x66 : 0, bytes == 8, map, static_cast<Types::U8>(bytes == 1 ? op8 : op8 + 1), reg, m, bytes == 1);
        }
        void Xchg(Types::U32 bytes, const Mem& m, Reg r) { SizedLocked(bytes, M0, 0x86, r, m, false); }
        void LockXadd(Types::U32 bytes, const Mem& m, Reg r) { SizedLocked(bytes, M0F, 0xC0, r, m, true); }
        void LockCmpxchg(Types::U32 bytes, const Mem& m, Reg r) { SizedLocked(bytes, M0F, 0xB0, r, m, true); }

        // ---- SSE
        void Sse(Types::U8 prefix, Types::U8 map, Types::U8 op, Reg d, Reg s) { RR(prefix, false, map, op, d, s); }
        void SseM(Types::U8 prefix, Types::U8 map, Types::U8 op, Reg d, const Mem& m) { RM(prefix, false, map, op, d, m); }
        void SseI(Types::U8 prefix, Types::U8 map, Types::U8 op, Reg d, Reg s, Types::U8 imm) { RR(prefix, false, map, op, d, s); B(imm); }
        void LoadU(Reg x, const Mem& m) { SseM(0, M0F, 0x10, x, m); }
        void StoreU(const Mem& m, Reg x) { SseM(0, M0F, 0x11, x, m); }
        void LoadXmm(Reg x, const Mem& m, Types::U32 bytes) // zero-extends to 128 bits; 4, 8 or 16
        {
            if (bytes == 16) LoadU(x, m);
            else if (bytes == 8) SseM(0xF3, M0F, 0x7E, x, m);
            else SseM(0x66, M0F, 0x6E, x, m);
        }
        void MovdToXmm(bool w, Reg x, Reg r) { RR(0x66, w, M0F, 0x6E, x, r); }
        void MovdFromXmm(bool w, Reg r, Reg x) { RR(0x66, w, M0F, 0x7E, x, r); }

        // ---- control flow
        void Jcc(Cond c, Label& l) { B(0x0F); B(static_cast<Types::U8>(0x80 | c)); Use(l); }
        void Jmp(Label& l) { B(0xE9); Use(l); }
        void JmpTo(const Types::U8* target) { B(0xE9); D(static_cast<Types::U32>(target - (p + 4))); }
        void JccTo(Cond c, const Types::U8* target)
        {
            B(0x0F);
            B(static_cast<Types::U8>(0x80 | c));
            D(static_cast<Types::U32>(target - (p + 4)));
        }
        void JmpMem(const Mem& m) { RM(0, false, M0, 0xFF, 4, m); }
        void CallReg(Reg r) { RR(0, false, M0, 0xFF, 2, r); }

        void Bind(Label& l)
        {
            l.target = p;
            for (Types::U32 i = 0; i < l.count; ++i) Patch(l.uses[i], p);
            l.count = 0;
        }

        static void Patch(Types::U8* afterRel32, const Types::U8* target)
        {
            const Types::I32 rel = static_cast<Types::I32>(target - afterRel32);
            std::memcpy(afterRel32 - 4, &rel, 4);
        }

    private:
        static bool NeedsRex(Reg r) { return r >= 4 && r < 8; }

        void Opcode(Types::U8 map, Types::U8 op)
        {
            if (map != M0) B(0x0F);
            if (map == M38) B(0x38);
            if (map == M3A) B(0x3A);
            B(op);
        }

        void Use(Label& l)
        {
            D(0);
            if (l.target) { Patch(p, l.target); return; }
            if (l.count >= Label::MAX_USES) __builtin_trap();
            l.uses[l.count++] = p;
        }
    };
}
