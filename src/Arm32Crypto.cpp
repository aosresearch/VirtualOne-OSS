#include "Arm32Internal.hpp"

#include <array>
#include <bit>

// The ARMv8 cryptographic extension in its AArch32 encodings: AES, SHA-1, SHA-256 and the 64-bit polynomial multiply.
// Portable on purpose: this runs on hosts whose own cores have no AArch32 state to borrow it from.

using Words = std::array<Types::U32, 4>;
using Block = std::array<Types::U8, 16>;

struct AesTables
{
    Types::U8 forward[256];
    Types::U8 inverse[256];
};

static constexpr Types::U8 Xtime(Types::U8 value)
{
    return static_cast<Types::U8>((value << 1) ^ ((value & 0x80u) != 0u ? 0x1Bu : 0u));
}

static constexpr Types::U8 GfMultiply(Types::U8 left, Types::U8 right)
{
    Types::U8 product = 0;

    for (; right != 0u; right = static_cast<Types::U8>(right >> 1))
    {
        if ((right & 1u) != 0u) product = static_cast<Types::U8>(product ^ left);

        left = Xtime(left);
    }

    return product;
}

static constexpr AesTables BuildAesTables()
{
    AesTables tables = {};
    Types::U8 value = 1;
    Types::U8 reciprocal = 1;

    // 3 generates the field and 0xF6 is its inverse, so the pair walks every element next to its reciprocal.
    do
    {
        value = static_cast<Types::U8>(value ^ Xtime(value));
        reciprocal = GfMultiply(reciprocal, 0xF6u);

        const Types::U8 substituted = static_cast<Types::U8>(
            reciprocal ^ std::rotl(reciprocal, 1) ^ std::rotl(reciprocal, 2) ^ std::rotl(reciprocal, 3) ^
            std::rotl(reciprocal, 4) ^ 0x63u);

        tables.forward[value] = substituted;
        tables.inverse[substituted] = value;
    } while (value != 1u);

    tables.forward[0] = 0x63u;
    tables.inverse[0x63] = 0u;

    return tables;
}

static constexpr AesTables AES = BuildAesTables();
static_assert(AES.forward[0x53] == 0xEDu && AES.inverse[0xED] == 0x53u);

static Words ReadWords(const Arm32::State& state, Types::U32 reg)
{
    return { static_cast<Types::U32>(state.d[reg]), static_cast<Types::U32>(state.d[reg] >> 32),
             static_cast<Types::U32>(state.d[reg + 1u]), static_cast<Types::U32>(state.d[reg + 1u] >> 32) };
}

static void WriteWords(Arm32::State& state, Types::U32 reg, const Words& words)
{
    state.d[reg] = words[0] | (static_cast<Types::U64>(words[1]) << 32);
    state.d[reg + 1u] = words[2] | (static_cast<Types::U64>(words[3]) << 32);
}

static Block ReadBlock(const Arm32::State& state, Types::U32 reg)
{
    Block block = {};

    for (Types::U32 index = 0; index < 16u; ++index)
    {
        block[index] = static_cast<Types::U8>(state.d[reg + index / 8u] >> ((index % 8u) * 8u));
    }

    return block;
}

static void WriteBlock(Arm32::State& state, Types::U32 reg, const Block& block)
{
    Types::U64 halves[2] = {};

    for (Types::U32 index = 0; index < 16u; ++index)
    {
        halves[index / 8u] |= static_cast<Types::U64>(block[index]) << ((index % 8u) * 8u);
    }

    state.d[reg] = halves[0];
    state.d[reg + 1u] = halves[1];
}

static Types::U32 Choose(Types::U32 x, Types::U32 y, Types::U32 z)
{
    return ((y ^ z) & x) ^ z;
}

static Types::U32 Majority(Types::U32 x, Types::U32 y, Types::U32 z)
{
    return (x & y) | ((x | y) & z);
}

static void Sha256Rounds(Words& abcd, Words& efgh, const Words& schedule)
{
    for (const Types::U32 word : schedule)
    {
        const Types::U32 first = efgh[3] + (std::rotr(efgh[0], 6) ^ std::rotr(efgh[0], 11) ^ std::rotr(efgh[0], 25)) +
                                 Choose(efgh[0], efgh[1], efgh[2]) + word;
        const Types::U32 second = (std::rotr(abcd[0], 2) ^ std::rotr(abcd[0], 13) ^ std::rotr(abcd[0], 22)) +
                                  Majority(abcd[0], abcd[1], abcd[2]);

        efgh = { abcd[3] + first, efgh[0], efgh[1], efgh[2] };
        abcd = { first + second, abcd[0], abcd[1], abcd[2] };
    }
}

static Types::U32 Sha256Schedule0(Types::U32 value)
{
    return std::rotr(value, 7) ^ std::rotr(value, 18) ^ (value >> 3);
}

static Types::U32 Sha256Schedule1(Types::U32 value)
{
    return std::rotr(value, 17) ^ std::rotr(value, 19) ^ (value >> 10);
}

static Words Sha1Rounds(Words x, Types::U32 y, const Words& schedule, Types::U32 kind)
{
    for (const Types::U32 word : schedule)
    {
        const Types::U32 mixed = kind == 0u ? Choose(x[1], x[2], x[3]) :
                                 kind == 1u ? x[1] ^ x[2] ^ x[3] : Majority(x[1], x[2], x[3]);
        const Types::U32 sum = y + std::rotl(x[0], 5) + mixed + word;

        y = x[3];
        x = { sum, x[0], std::rotl(x[1], 30), x[2] };
    }

    return x;
}

static Block AesRound(const Block& state, bool decrypt)
{
    Block result = {};

    for (Types::U32 column = 0; column < 4u; ++column)
    {
        for (Types::U32 row = 0; row < 4u; ++row)
        {
            const Types::U32 source = ((decrypt ? column + 4u - row : column + row) % 4u) * 4u + row;

            result[column * 4u + row] = decrypt ? AES.inverse[state[source]] : AES.forward[state[source]];
        }
    }

    return result;
}

static Block AesMix(const Block& state, bool decrypt)
{
    static constexpr Types::U8 FORWARD[4] = { 2, 3, 1, 1 };
    static constexpr Types::U8 INVERSE[4] = { 14, 11, 13, 9 };
    const Types::U8* factors = decrypt ? INVERSE : FORWARD;
    Block result = {};

    for (Types::U32 index = 0; index < 16u; ++index)
    {
        for (Types::U32 term = 0; term < 4u; ++term)
        {
            result[index] ^= GfMultiply(state[(index & ~3u) + ((index + term) & 3u)], factors[term]);
        }
    }

    return result;
}

bool Arm32Internal::IsCrypto(Types::U32 instruction)
{
    return (instruction & 0xFFBF0F10u) == 0xF3B00300u ||                                                // AESE, AESD, AESMC, AESIMC
           (instruction & 0xFFBF0FD0u) == 0xF3B902C0u ||                                                // SHA1H
           (instruction & 0xFFBF0F90u) == 0xF3BA0380u ||                                                // SHA1SU1, SHA256SU0
           (instruction & 0xFF800F50u) == 0xF2000C40u ||                                                // SHA1C, SHA1P, SHA1M, SHA1SU0
           ((instruction & 0xFF800F50u) == 0xF3000C40u && (instruction & 0x00300000u) != 0x00300000u) || // SHA256H, SHA256H2, SHA256SU1
           (instruction & 0xFFB00F50u) == 0xF2A00E00u;                                                  // VMULL.P64
}

bool Arm32Internal::ExecuteCrypto(Arm32::State& state, Types::U32 instruction)
{
    const Types::U32 vd = ((instruction >> 12) & 15u) | ((instruction >> 18) & 16u);
    const Types::U32 vn = ((instruction >> 16) & 15u) | ((instruction >> 3) & 16u);
    const Types::U32 vm = (instruction & 15u) | ((instruction >> 1) & 16u);

    if ((vd & 1u) != 0u) return false;

    if ((instruction & 0xFFB00F50u) == 0xF2A00E00u)
    {
        const Types::U64 left = state.d[vn];
        const Types::U64 right = state.d[vm];
        Types::U64 low = 0;
        Types::U64 high = 0;

        for (Types::U32 bit = 0; bit < 64u; ++bit)
        {
            if (((right >> bit) & 1u) == 0u) continue;

            low ^= left << bit;
            if (bit != 0u) high ^= left >> (64u - bit);
        }

        state.d[vd] = low;
        state.d[vd + 1u] = high;

        return true;
    }

    if ((vm & 1u) != 0u) return false;

    if ((instruction & 0xFFBF0F10u) == 0xF3B00300u)
    {
        const bool decrypt = (instruction & 0x40u) != 0u;
        Block block = ReadBlock(state, vm);

        if ((instruction & 0x80u) != 0u)
        {
            WriteBlock(state, vd, AesMix(block, decrypt));
            return true;
        }

        const Block destination = ReadBlock(state, vd);

        for (Types::U32 index = 0; index < 16u; ++index) block[index] ^= destination[index];

        WriteBlock(state, vd, AesRound(block, decrypt));

        return true;
    }

    const Words m = ReadWords(state, vm);
    Words d = ReadWords(state, vd);

    if ((instruction & 0xFFBF0FD0u) == 0xF3B902C0u)
    {
        WriteWords(state, vd, { std::rotl(m[0], 30), 0u, 0u, 0u });
        return true;
    }

    if ((instruction & 0xFFBF0F90u) == 0xF3BA0380u)
    {
        if ((instruction & 0x40u) != 0u)
        {
            WriteWords(state, vd, { d[0] + Sha256Schedule0(d[1]), d[1] + Sha256Schedule0(d[2]),
                                    d[2] + Sha256Schedule0(d[3]), d[3] + Sha256Schedule0(m[0]) });
            return true;
        }

        const Words mixed = { d[0] ^ m[1], d[1] ^ m[2], d[2] ^ m[3], d[3] };

        WriteWords(state, vd, { std::rotl(mixed[0], 1), std::rotl(mixed[1], 1), std::rotl(mixed[2], 1),
                                std::rotl(mixed[3], 1) ^ std::rotl(mixed[0], 2) });

        return true;
    }

    if ((vn & 1u) != 0u) return false;

    Words n = ReadWords(state, vn);
    const Types::U32 kind = (instruction >> 20) & 3u;

    if ((instruction & 0x01000000u) == 0u)
    {
        if (kind == 3u) WriteWords(state, vd, { d[0] ^ d[2] ^ m[0], d[1] ^ d[3] ^ m[1], d[2] ^ n[0] ^ m[2], d[3] ^ n[1] ^ m[3] });
        else WriteWords(state, vd, Sha1Rounds(d, n[0], m, kind));

        return true;
    }

    if (kind == 0u)
    {
        Sha256Rounds(d, n, m);
        WriteWords(state, vd, d);
    }
    else if (kind == 1u)
    {
        // SHA256H2 names the halves the other way around: Qd holds efgh and Qn the abcd from before SHA256H.
        Sha256Rounds(n, d, m);
        WriteWords(state, vd, d);
    }
    else
    {
        const Types::U32 first = d[0] + n[1] + Sha256Schedule1(m[2]);
        const Types::U32 second = d[1] + n[2] + Sha256Schedule1(m[3]);

        WriteWords(state, vd, { first, second, d[2] + n[3] + Sha256Schedule1(first), d[3] + m[0] + Sha256Schedule1(second) });
    }

    return true;
}
