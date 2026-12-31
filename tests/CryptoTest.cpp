// AES against FIPS-197 and against a digest of many random blocks. Built once with the host's AES instructions and once without: both
// builds have to agree with the same numbers.
#include "Crypto.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

static void Check(bool ok, const char* what)
{
    if (ok) return;
    std::fprintf(stderr, "FAIL crypto: %s\n", what);
    std::exit(1);
}

int main()
{
    // FIPS-197 appendix C: key 00 01 02 .., plaintext 00 11 22 ..
    static constexpr Types::U8 CIPHERTEXTS[3][16] = {
        { 0x69, 0xC4, 0xE0, 0xD8, 0x6A, 0x7B, 0x04, 0x30, 0xD8, 0xCD, 0xB7, 0x80, 0x70, 0xB4, 0xC5, 0x5A },
        { 0xDD, 0xA9, 0x7C, 0xA4, 0x86, 0x4C, 0xDF, 0xE0, 0x6E, 0xAF, 0x70, 0xA0, 0xEC, 0x0D, 0x71, 0x91 },
        { 0x8E, 0xA2, 0xB7, 0xCA, 0x51, 0x67, 0x45, 0xBF, 0xEA, 0xFC, 0x49, 0x90, 0x4B, 0x49, 0x60, 0x89 },
    };
    Types::U8 key[32], plain[16], block[16];

    for (Types::U32 index = 0; index < 32; ++index) key[index] = static_cast<Types::U8>(index);
    for (Types::U32 index = 0; index < 16; ++index) plain[index] = static_cast<Types::U8>(index * 0x11u);

    Crypto::HashContext digest;
    Check(Crypto::HashInit(digest, Crypto::Digest::Sha256), "SHA-256");

    for (Types::U32 size = 0; size < 3; ++size)
    {
        Crypto::AesKeySchedule schedule;

        Check(Crypto::AesExpandKey(key, 16u + size * 8u, schedule), "key expansion");
        Crypto::AesEncryptBlock(schedule, plain, block);
        Check(std::memcmp(block, CIPHERTEXTS[size], 16) == 0, "FIPS-197 encryption");
        Crypto::AesDecryptBlock(schedule, block, block); // in place
        Check(std::memcmp(block, plain, 16) == 0, "FIPS-197 decryption");

        // Each block is the encryption of the one before; the decryption of the same input goes into the digest as well.
        for (Types::U32 count = 0; count < 4096; ++count)
        {
            Types::U8 encrypted[16], decrypted[16], back[16];

            Crypto::AesEncryptBlock(schedule, block, encrypted);
            Crypto::AesDecryptBlock(schedule, block, decrypted);
            Crypto::AesEncryptBlock(schedule, decrypted, back);
            Check(std::memcmp(back, block, 16) == 0, "decryption is the inverse");
            Crypto::HashUpdate(digest, encrypted, 16);
            Crypto::HashUpdate(digest, decrypted, 16);
            std::memcpy(block, encrypted, 16);
        }
    }

    static constexpr const char* EXPECTED = "8278be53b967bc69914b4eb2999e4b1457e945e3974cfcf3d031d879d1ad5e82";
    Types::U8 bytes[32];
    char text[65] = {};

    Crypto::HashFinal(digest, bytes);
    for (Types::U32 index = 0; index < 32; ++index) std::snprintf(text + index * 2u, 3, "%02x", bytes[index]);
    if (std::strcmp(text, EXPECTED) != 0) std::fprintf(stderr, "digest %s\n", text);
    Check(std::strcmp(text, EXPECTED) == 0, "digest of 12288 blocks");

    // SHA-256 of "abc".
    Check(Crypto::Hash(Crypto::Digest::Sha256, reinterpret_cast<const Types::U8*>("abc"), 3, bytes) && bytes[0] == 0xBA && bytes[1] == 0x78 &&
              bytes[31] == 0xAD, "SHA-256 of abc");

    std::puts("PASS crypto");
}
