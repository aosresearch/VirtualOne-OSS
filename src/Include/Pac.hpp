#pragma once

#include "Types.hpp"
#include "CpuState.hpp"

namespace Pac
{
    enum class Key : Types::U8
    {
        Ia = 0,
        Ib,
        Da,
        Db,
        Ga
    };

    Types::Status Initialise();

    // SCTLR_ELx.{EnIA,EnIB,EnDA,EnDB}: while a key is off, signing and authenticating with it leave the pointer alone.
    static constexpr Types::U64 SCTLR_ENABLE_MASK = (1ull << 31) | (1ull << 30) | (1ull << 27) | (1ull << 13);
    Types::U64 EnableBit(Key key);

    Types::U64 Sign(const CpuState::Core& core, Types::U64 pointer, Types::U64 modifier, Key key);

    Types::U64 Authenticate(const CpuState::Core& core, Types::U64 pointer, Types::U64 modifier, Key key, bool& valid);

    Types::U64 Strip(Types::U64 pointer, bool isData);

    Types::U64 ComputeGeneric(const CpuState::Core& core, Types::U64 value, Types::U64 modifier);
}
