#include "Arm32.hpp"
#include "Arm32Internal.hpp"
#include "Mmu.hpp"
#include "Memory.hpp"
#include "Timer.hpp"

#include <bit>
#include <cmath>
#include <cstring>

void Arm32::Reset(Arm32::State& state)
{
    state = {};
    state.cpsr = 0x10;
    state.floatingEnabled = true;
}

static Types::GuestPhys Arm32BusAddress(const Arm32::State& state, Types::U32 address)
{
    if (address < state.localAliasSize) return state.localAliasBase + address;
    return address;
}

bool Arm32Internal::Condition(Types::U32 cpsr, Types::U32 condition)
{
    const bool n = (cpsr & FLAG_N) != 0;
    const bool z = (cpsr & FLAG_Z) != 0;
    const bool c = (cpsr & FLAG_C) != 0;
    const bool v = (cpsr & FLAG_V) != 0;
    bool pass = true;
    switch (condition >> 1)
    {
        case 0: pass = z; break;
        case 1: pass = c; break;
        case 2: pass = n; break;
        case 3: pass = v; break;
        case 4: pass = c && !z; break;
        case 5: pass = n == v; break;
        case 6: pass = !z && n == v; break;
        case 7: return condition == 14;
    }
    return condition & 1 ? !pass : pass;
}

Types::U32 Arm32Internal::ReadRegister(const Arm32Internal::Context& context, Types::U32 index)
{
    return index == 15 ? context.pc + ((context.state.cpsr & FLAG_T) ? 4 : 8) : context.state.r[index];
}

void Arm32Internal::WriteRegister(Arm32Internal::Context& context, Types::U32 index, Types::U32 value, bool exchange)
{
    if (index != 15)
    {
        context.state.r[index] = value;
        return;
    }
    if (exchange) context.state.cpsr = (context.state.cpsr & ~FLAG_T) | ((value & 1) ? FLAG_T : 0);
    context.nextPc = value & ((context.state.cpsr & FLAG_T) ? ~1U : ~3U);
}

void Arm32Internal::SetNz(Arm32::State& state, Types::U32 value)
{
    state.cpsr = (state.cpsr & ~(FLAG_N | FLAG_Z)) | (value & FLAG_N) | (value ? 0 : FLAG_Z);
}

Types::U32 Arm32Internal::Add(Arm32::State& state, Types::U32 left, Types::U32 right, bool carry, bool flags)
{
    const Types::U64 sum = Types::U64(left) + right + carry;
    const Types::U32 result = static_cast<Types::U32>(sum);
    if (flags)
    {
        SetNz(state, result);
        const bool overflow = ((~(left ^ right) & (left ^ result)) >> 31) != 0;
        state.cpsr = (state.cpsr & ~(FLAG_C | FLAG_V)) | ((sum >> 32) ? FLAG_C : 0) | (overflow ? FLAG_V : 0);
    }
    return result;
}

Types::U32 Arm32Internal::Shift(Arm32::State& state, Types::U32 value, Types::U32 kind, Types::U32 amount, bool immediate, bool flags)
{
    bool carry = (state.cpsr & FLAG_C) != 0;
    Types::U32 result = value;
    if (immediate && !amount && (kind == 1 || kind == 2)) amount = 32;
    if (immediate && !amount && kind == 3)
    {
        result = (Types::U32(carry) << 31) | (value >> 1);
        carry = value & 1;
    }
    else if (amount)
    {
        if (kind == 0)
        {
            carry = amount <= 32 && ((value >> (32 - amount)) & 1);
            result = amount < 32 ? value << amount : 0;
        }
        if (kind == 1)
        {
            carry = amount <= 32 && ((value >> (amount - 1)) & 1);
            result = amount < 32 ? value >> amount : 0;
        }
        if (kind == 2)
        {
            const Types::U32 shift = amount < 32 ? amount : 32;
            carry = (value >> (shift - 1)) & 1;
            result = static_cast<Types::U32>(static_cast<Types::I32>(value) >> (shift < 32 ? shift : 31));
        }
        if (kind == 3)
        {
            result = std::rotr(value, static_cast<int>(amount & 31));
            carry = result >> 31;
        }
    }
    if (flags) state.cpsr = (state.cpsr & ~FLAG_C) | (carry ? FLAG_C : 0);
    return result;
}

Types::U32 Arm32Internal::PackHalfwords(Arm32::State& state, Types::U32 first, Types::U32 second, Types::U32 amount, bool top)
{
    const Types::U32 shifted = Shift(state, second, top ? 2 : 0, amount, true, false);
    if (top) return (first & 0xFFFF0000U) | (shifted & 0xFFFFU);
    return (first & 0xFFFFU) | (shifted & 0xFFFF0000U);
}

bool Arm32Internal::ParallelAddSub(Arm32::State& state, Types::U32 rd, Types::U32 rn, Types::U32 rm,
                                   Types::U32 kind, Types::U32 op, bool unsignedLanes)
{
    if (kind > 2 || (op > 4 && op != 7) || rd == 15 || rn == 15 || rm == 15) return false;
    const Types::U32 width = (op == 4 || op == 7) ? 8 : 16;
    const Types::U32 mask = (1U << width) - 1;
    const bool exchange = op == 1 || op == 2;
    const Types::U32 rightWord = exchange ? std::rotr(state.r[rm], 16) : state.r[rm];
    Types::U32 value = 0, ge = 0;
    for (Types::U32 shift = 0; shift < 32; shift += width)
    {
        Types::I32 left = (state.r[rn] >> shift) & mask;
        Types::I32 right = (rightWord >> shift) & mask;
        if (!unsignedLanes)
        {
            left = static_cast<Types::I32>(Types::U32(left) << (32 - width)) >> (32 - width);
            right = static_cast<Types::I32>(Types::U32(right) << (32 - width)) >> (32 - width);
        }
        const bool subtract = (op == 3 || op == 7) || (op == 1 && shift == 0) || (op == 2 && shift == 16);
        Types::I32 lane = subtract ? left - right : left + right;
        if (kind == 1)
        {
            const Types::I32 minimum = unsignedLanes ? 0 : -(1 << (width - 1));
            const Types::I32 maximum = unsignedLanes ? static_cast<Types::I32>(mask) : (1 << (width - 1)) - 1;
            lane = lane < minimum ? minimum : lane > maximum ? maximum : lane;
        }
        if (kind == 2) lane >>= 1;
        value |= (static_cast<Types::U32>(lane) & mask) << shift;
        const bool pass = (unsignedLanes && !subtract) ? lane > static_cast<Types::I32>(mask) : lane >= 0;
        if (pass) ge |= (width == 16 ? 3U : 1U) << (shift / 8);
    }
    state.r[rd] = value;
    if (kind == 0) state.cpsr = (state.cpsr & ~0xF0000U) | (ge << 16);
    return true;
}

float Arm32Internal::HalfToFloat(Arm32::State& state, Types::U16 bits, bool ahp, bool neonMode)
{
    const Types::U32 sign = (bits >> 15) & 1U;
    const Types::U32 exp = (bits >> 10) & 31U;
    const Types::U32 frac = bits & 0x3FFU;
    if (exp == 0)
    {
        if (frac == 0) return std::bit_cast<float>(sign << 31);
        const float value = std::ldexp(static_cast<float>(frac), -24);
        return sign ? -value : value;
    }
    if (exp == 31)
    {
        if (ahp)
        {
            const float value = std::ldexp(static_cast<float>(1024U + frac), 6);
            return sign ? -value : value;
        }
        if (frac == 0) return std::bit_cast<float>((sign << 31) | 0x7F800000U);
        if (!(frac & 0x200U)) state.fpscr |= 1;
        if (neonMode || (state.fpscr & (1U << 25))) return std::bit_cast<float>(0x7FC00000U);
        return std::bit_cast<float>((sign << 31) | 0x7FC00000U | (frac << 13));
    }
    return std::bit_cast<float>((sign << 31) | ((exp + 112U) << 23) | (frac << 13));
}

Types::U16 Arm32Internal::DoubleToHalf(Arm32::State& state, double value, bool ahp, bool neonMode)
{
    const Types::U64 dbits = std::bit_cast<Types::U64>(value);
    const Types::U16 sign = static_cast<Types::U16>((dbits >> 63) & 1U);
    const Types::U32 rawExp = static_cast<Types::U32>((dbits >> 52) & 0x7FFU);
    const Types::U64 dfrac = dbits & 0x000FFFFFFFFFFFFFULL;
    if (rawExp == 0x7FFU)
    {
        if (dfrac != 0)
        {
            if (!(dfrac & 0x0008000000000000ULL)) state.fpscr |= 1;
            if (ahp)
            {
                state.fpscr |= 1;
                return static_cast<Types::U16>(sign << 15);
            }
            if (neonMode || (state.fpscr & (1U << 25))) return 0x7E00U;
            return static_cast<Types::U16>((sign << 15) | 0x7E00U | ((dfrac >> 42) & 0x3FFU));
        }
        if (ahp)
        {
            state.fpscr |= 1;
            return static_cast<Types::U16>((sign << 15) | 0x7FFFU);
        }
        return static_cast<Types::U16>((sign << 15) | 0x7C00U);
    }
    if (rawExp == 0 && dfrac == 0) return static_cast<Types::U16>(sign << 15);
    const Types::U32 rmode = neonMode ? 0U : ((state.fpscr >> 22) & 3U);
    const int dexp = rawExp == 0 ? -1023 : static_cast<int>(rawExp) - 1023;
    const Types::U64 mant = rawExp == 0 ? 1ULL : ((1ULL << 52) | dfrac);
    int biasedExp = dexp >= -14 ? dexp + 15 : 0;
    const int shift = dexp >= -14 ? 42 : (28 - dexp);
    Types::U32 sig = 0;
    bool roundBit = false;
    bool sticky = false;
    if (shift >= 54) sticky = true;
    else
    {
        sig = static_cast<Types::U32>(mant >> shift);
        roundBit = ((mant >> (shift - 1)) & 1ULL) != 0;
        sticky = (mant & ((1ULL << (shift - 1)) - 1ULL)) != 0;
    }
    const bool inexact = roundBit || sticky;
    bool increment = false;
    if (rmode == 0) increment = roundBit && (sticky || (sig & 1U));
    else if (rmode == 1) increment = !sign && inexact;
    else if (rmode == 2) increment = sign && inexact;
    if (increment) ++sig;
    if (biasedExp == 0)
    {
        if (sig == 0x400U)
        {
            biasedExp = 1;
            sig = 0;
        }
        else
        {
            if (inexact) state.fpscr |= 8 | 16;
            return static_cast<Types::U16>((sign << 15) | (sig & 0x3FFU));
        }
    }
    else if (sig == 0x800U)
    {
        sig = 0x400U;
        ++biasedExp;
    }
    if (ahp)
    {
        if (biasedExp > 31)
        {
            state.fpscr |= 1;
            return static_cast<Types::U16>((sign << 15) | 0x7FFFU);
        }
    }
    else if (biasedExp >= 31)
    {
        state.fpscr |= 4 | 16;
        const bool maxFinite = rmode == 3 || (rmode == 1 && sign) || (rmode == 2 && !sign);
        return static_cast<Types::U16>((sign << 15) | (maxFinite ? 0x7BFFU : 0x7C00U));
    }
    if (inexact) state.fpscr |= 16;
    return static_cast<Types::U16>((sign << 15) | (static_cast<Types::U32>(biasedExp) << 10) | (sig & 0x3FFU));
}

bool Arm32Internal::Load(Arm32Internal::Context& context, Types::U32 address, Types::U32 bytes, Types::U64& value)
{
    Types::Status status = Types::Status::Ok;
    if (context.state.physicalBus)
    {
        value = Memory::ReadPhys(Arm32BusAddress(context.state, address), static_cast<Types::AccessSize>(bytes), status);
        if (Types::IsOk(status)) return true;
        context.state.fault = {address, 0x10, Types::AccessType::Read, 0};
        context.result = Arm32::Result::MemoryFault;
        return false;
    }
    value = Mmu::Read(context.core, address, static_cast<Types::AccessSize>(bytes), status);
    if (Types::IsOk(status)) return true;
    context.state.fault = Mmu::LastFault(context.core.coreIndex);
    context.result = Arm32::Result::MemoryFault;
    return false;
}

bool Arm32Internal::Store(Arm32Internal::Context& context, Types::U32 address, Types::U32 bytes, Types::U64 value)
{
    Types::Status status = Types::Status::Ok;
    if (context.state.physicalBus)
    {
        Memory::WritePhys(Arm32BusAddress(context.state, address), value, static_cast<Types::AccessSize>(bytes), status);
        context.state.exclusiveBytes = 0;
        if (Types::IsOk(status)) return true;
        context.state.fault = {address, 0x10, Types::AccessType::Write, 0};
        context.result = Arm32::Result::MemoryFault;
        return false;
    }
    Mmu::Write(context.core, address, value, static_cast<Types::AccessSize>(bytes), status);
    context.state.exclusiveBytes = 0;
    if (Types::IsOk(status)) return true;
    context.state.fault = Mmu::LastFault(context.core.coreIndex);
    context.result = Arm32::Result::MemoryFault;
    return false;
}

bool Arm32Internal::StoreExclusive(Arm32Internal::Context& context, Types::U32 address, Types::U32 bytes,
                                   Types::U64 value, bool& success)
{
    auto& state = context.state;
    const bool reserved = state.exclusiveBytes == bytes && state.exclusiveAddress == address;
    state.exclusiveBytes = 0;
    success = false;
    if (!reserved) return true;
    Mmu::TranslationResult translation = {};
    Mmu::FaultInfo fault = {};
    if (address & (bytes - 1))
    {
        state.fault = {address, 0x21, Types::AccessType::Write, 0};
        context.result = Arm32::Result::MemoryFault;
        return false;
    }
    if (state.physicalBus)
    {
        translation.physicalAddress = Arm32BusAddress(state, address);
        translation.device = !Memory::IsRam(translation.physicalAddress);
    }
    else if (!Types::IsOk(Mmu::Translate(context.core, address, Types::AccessType::Write, translation, fault)))
    {
        state.fault = fault;
        context.result = Arm32::Result::MemoryFault;
        return false;
    }
    void* host = translation.device ? nullptr : Memory::ResolveHost(translation.physicalAddress, bytes);
    if (!host) return true;
    if (bytes == 1)
    {
        auto expected = static_cast<Types::U8>(state.exclusiveValue);
        success = __atomic_compare_exchange_n(static_cast<Types::U8*>(host), &expected, static_cast<Types::U8>(value),
                                              false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    }
    else if (bytes == 2)
    {
        auto expected = static_cast<Types::U16>(state.exclusiveValue);
        success = __atomic_compare_exchange_n(static_cast<Types::U16*>(host), &expected, static_cast<Types::U16>(value),
                                              false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    }
    else if (bytes == 4)
    {
        auto expected = static_cast<Types::U32>(state.exclusiveValue);
        success = __atomic_compare_exchange_n(static_cast<Types::U32*>(host), &expected, static_cast<Types::U32>(value),
                                              false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    }
    else
    {
        auto expected = state.exclusiveValue;
        success = __atomic_compare_exchange_n(static_cast<Types::U64*>(host), &expected, value,
                                              false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    }
    return true;
}

bool Arm32Internal::Transfer(Arm32Internal::Context& context, Types::U32 address, Types::U32 target,
                            Types::U32 bytes, bool load, bool sign)
{
    if (!load) return Store(context, address, bytes, ReadRegister(context, target));
    Types::U64 value = 0;
    if (!Load(context, address, bytes, value)) return false;
    if (sign && bytes == 1) value = static_cast<Types::I32>(static_cast<Types::I8>(value));
    if (sign && bytes == 2) value = static_cast<Types::I32>(static_cast<Types::I16>(value));
    WriteRegister(context, target, static_cast<Types::U32>(value), target == 15);
    return true;
}

bool Arm32Internal::TransferPair(Arm32Internal::Context& context, Types::U32 address, Types::U32 first,
                                Types::U32 second, bool load)
{
    if (!load) return Transfer(context, address, first, 4, false) && Transfer(context, address + 4, second, 4, false);
    Types::U64 low = 0, high = 0;
    if (!Load(context, address, 4, low) || !Load(context, address + 4, 4, high)) return false;
    WriteRegister(context, first, static_cast<Types::U32>(low), first == 15);
    WriteRegister(context, second, static_cast<Types::U32>(high), second == 15);
    return true;
}

bool Arm32Internal::Multiple(Arm32Internal::Context& context, Types::U32 base, Types::U32 registers,
                            bool load, bool before, bool up, bool writeback)
{
    if (!registers || base == 15) return false;
    const Types::U32 initial = context.state.r[base];
    const Types::U32 bytes = std::popcount(registers) * 4;
    Types::U32 address = up ? initial + (before ? 4 : 0) : initial - bytes + (before ? 0 : 4);
    Types::U32 loaded[16] = {};
    for (Types::U32 reg = 0; reg < 16; ++reg)
    {
        if (!(registers & (1U << reg))) continue;
        Types::U64 value = 0;
        if (load ? !Load(context, address, 4, value) : !Transfer(context, address, reg, 4, false)) return true;
        loaded[reg] = static_cast<Types::U32>(value);
        address += 4;
    }
    // Only now can nothing fault any more. The base may be in the list, and a retry needs its old value.
    for (Types::U32 reg = 0; load && reg < 16; ++reg)
        if (registers & (1U << reg)) WriteRegister(context, reg, loaded[reg], reg == 15);
    if (writeback && !(load && (registers & (1U << base)))) context.state.r[base] = up ? initial + bytes : initial - bytes;
    return true;
}

bool Arm32Internal::Data(Arm32Internal::Context& context, Types::U32 op, Types::U32 target,
                        Types::U32 left, Types::U32 right, bool flags)
{
    auto& state = context.state;
    const bool carry = (state.cpsr & FLAG_C) != 0;
    Types::U32 result = 0;
    bool logical = false;
    switch (op)
    {
        case 0: case 8: result = left & right; logical = true; break;
        case 1: case 9: result = left ^ right; logical = true; break;
        case 2: case 10: result = Add(state, left, ~right, true, flags); break;
        case 3: result = Add(state, right, ~left, true, flags); break;
        case 4: case 11: result = Add(state, left, right, false, flags); break;
        case 5: result = Add(state, left, right, carry, flags); break;
        case 6: result = Add(state, left, ~right, carry, flags); break;
        case 7: result = Add(state, right, ~left, carry, flags); break;
        case 12: result = left | right; logical = true; break;
        case 13: result = right; logical = true; break;
        case 14: result = left & ~right; logical = true; break;
        case 15: result = ~right; logical = true; break;
        default: return false;
    }
    if (flags && logical) SetNz(state, result);
    if (op < 8 || op > 11) WriteRegister(context, target, result, target == 15 && !(state.cpsr & FLAG_T));
    return true;
}

static bool Fetch(Arm32::State& state, CpuState::Core& core, Types::U32 address, Types::U32 bytes, Types::U32& value)
{
    if (state.physicalBus)
    {
        const auto* host = Memory::ResolveHost(Arm32BusAddress(state, address), bytes);
        if (!host)
        {
            state.fault = {address, 0x10, Types::AccessType::Execute, 0};
            return false;
        }
        value = 0;
        std::memcpy(&value, host, bytes);
        return true;
    }
    Mmu::FetchWindow& window = state.fetchWindow;
    const Types::U32 offset = address & static_cast<Types::U32>(Types::PAGE_MASK);

    if (offset + bytes <= Types::PAGE_SIZE)
    {
        if (!window.valid || window.page != (address >> Types::PAGE_SHIFT))
        {
            if (!Mmu::OpenFetchWindow(core, address, window, state.fault)) return false;
        }

        if (window.valid)
        {
            value = 0;
            std::memcpy(&value, window.host + offset, bytes);
            return true;
        }
    }

    Mmu::TranslationResult translation = {};
    if (!Types::IsOk(Mmu::Translate(core, address, Types::AccessType::Execute, translation, state.fault))) return false;
    const auto* host = Memory::ResolveHost(translation.physicalAddress, bytes);
    if (!host)
    {
        state.fault = {address, 0x10, Types::AccessType::Execute, 0};
        return false;
    }
    value = 0;
    std::memcpy(&value, host, bytes);
    return true;
}

bool Arm32Internal::ExecuteCounter(Arm32Internal::Context& context, Types::U32 instruction)
{
    if ((instruction & 0x0FF00FFFu) != 0x0C500F1Eu) return false;
    const Types::U32 low = (instruction >> 12) & 15u;
    const Types::U32 high = (instruction >> 16) & 15u;
    if (low == 15u || high == 15u || low == high) return false;
    const Types::U64 value = context.counter ? context.counter() : Timer::VirtualCount(context.core.coreIndex);
    context.state.r[low] = static_cast<Types::U32>(value);
    context.state.r[high] = static_cast<Types::U32>(value >> 32);
    return true;
}

Arm32::Result Arm32::Step(Arm32::State& state, CpuState::Core& core, Arm32::CounterSource counter)
{
    const Types::U32 pc = state.r[15];
    const bool thumb = (state.cpsr & Arm32Internal::FLAG_T) != 0;
    core.currentEl = 0;
    state.instructionBytes = thumb ? 2 : 4;
    if (pc & (thumb ? 1U : 3U))
    {
        state.fault = {pc, 0x21, Types::AccessType::Execute, 0};
        return Result::MemoryFault;
    }
    Arm32Internal::Context context = {state, core, pc, pc + (thumb ? 2U : 4U), Result::Continue, counter};
    Types::U32 fetched = 0;
    if (!Fetch(state, core, pc, thumb ? 2 : 4, fetched)) return Result::MemoryFault;
    state.instruction = static_cast<Types::U32>(fetched);
    state.instructionBytes = thumb ? 2 : 4;
    if (thumb && (fetched & 0xF800) >= 0xE800)
    {
        Types::U32 second = 0;
        state.instructionBytes = 4;
        if (!Fetch(state, core, pc + 2, 2, second)) return Result::MemoryFault;
        state.instruction = (state.instruction << 16) | static_cast<Types::U32>(second);
        state.instructionBytes = 4;
        context.nextPc = pc + 4;
    }
    const Types::U32 it = ((state.cpsr >> 25) & 3) | ((state.cpsr >> 8) & 0xFC);
    const bool execute = !thumb || !it || Arm32Internal::Condition(state.cpsr, it >> 4);
    bool recognized = true;
    if (execute)
    {
        if (!thumb) recognized = Arm32Internal::ExecuteArm(context, state.instruction);
        else if (state.instructionBytes == 2) recognized = Arm32Internal::ExecuteThumb(context, state.instruction);
        else recognized = Arm32Internal::ExecuteThumbWide(context, state.instruction);
    }
    if (!recognized) return Result::Undefined;
    if (context.result == Result::MemoryFault || context.result == Result::FloatingTrap) return context.result;
    if (thumb && it)
    {
        const Types::U32 next = (it & 7) ? (it & 0xE0) | ((it << 1) & 0x1F) : 0;
        state.cpsr = (state.cpsr & ~0x0600FC00U) | ((next & 3) << 25) | ((next & 0xFC) << 8);
    }
    state.r[15] = context.nextPc;
    ++state.retired;
    return context.result;
}

Types::U32 Arm32Internal::Crc(Types::U32 accumulator, Types::U32 value, Types::U32 bytes, bool castagnoli)
{
    const Types::U32 polynomial = castagnoli ? 0x82F63B78U : 0xEDB88320U;
    for (Types::U32 index = 0; index < bytes; ++index)
    {
        accumulator ^= value & 255;
        value >>= 8;
        for (Types::U32 bit = 0; bit < 8; ++bit) accumulator = (accumulator >> 1) ^ (accumulator & 1 ? polynomial : 0);
    }
    return accumulator;
}
