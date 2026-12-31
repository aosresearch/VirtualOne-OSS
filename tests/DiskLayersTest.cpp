// A layered disk against a plain array: random reads, writes and discards, a second layer on top of the first, and copies of a layer.
#include "DiskLayers.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

using Types::U64;
using Types::U8;

static constexpr U64 DISK = 4096 * 700; // not a multiple of 64 blocks
static std::mt19937_64 gRandom(7);

static void Require(bool ok, const char* what)
{
    if (ok) return;
    std::fprintf(stderr, "FAIL %s (%s)\n", what, DiskLayers::LastError());
    std::exit(1);
}

static U64 Below(U64 n) { return gRandom() % n; }

static void Change(int fd, std::vector<U8>& model)
{
    const bool aligned = Below(3) != 0;
    U64 offset = Below(DISK), length = 1 + Below(5 * 4096);
    if (aligned) { offset &= ~4095ull; length = (length + 4095) & ~4095ull; }
    length = std::min(length, DISK - offset);
    std::vector<U8> data(length, static_cast<U8>(Below(4) == 0 ? 0 : 1 + Below(255)));
    Require(DiskLayers::PrepareWrite(offset, length), "prepare");
#ifdef __linux__
    if (aligned && data[0] == 0)
        Require(fallocate(fd, FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE, static_cast<off_t>(offset), static_cast<off_t>(length)) == 0, "punch");
    else
#endif
    Require(pwrite(fd, data.data(), length, static_cast<off_t>(offset)) == static_cast<ssize_t>(length), "write");
    DiskLayers::Written(offset, length);
    std::memcpy(model.data() + offset, data.data(), length);
}

static void Check(const std::vector<U8>& model, const char* what)
{
    std::vector<U8> all(DISK);
    Require(DiskLayers::Read(0, all.data(), DISK) && all == model, what);
    for (int i = 0; i < 200; ++i)
    {
        const U64 offset = Below(DISK), length = 1 + Below(std::min<U64>(DISK - offset, 40000));
        std::vector<U8> part(length);
        Require(DiskLayers::Read(offset, part.data(), length) && std::memcmp(part.data(), model.data() + offset, length) == 0, what);
    }
}

int main()
{
    char directory[] = "/tmp/disk-layers-XXXXXX";
    Require(mkdtemp(directory) != nullptr, "mkdtemp");
    const std::string root = directory, base = root + "/base", first = root + "/first", second = root + "/second";

    std::vector<U8> model(DISK);
    for (U8& byte : model) byte = static_cast<U8>(gRandom());
    std::ofstream(base, std::ios::binary).write(reinterpret_cast<const char*>(model.data()), static_cast<std::streamsize>(DISK));

    const auto openTop = [](const std::string& path) { return open(path.c_str(), O_RDWR | O_CREAT, 0600); };

    DiskLayers::AddBase(base.c_str());
    int fd = openTop(first);
    Require(DiskLayers::Open(fd, false) && DiskLayers::DiskBytes() == DISK, "a new layer");
    Check(model, "an empty layer shows its base");
    for (int i = 0; i < 300; ++i) Change(fd, model);
    Check(model, "one layer");
    Require(!DiskLayers::PrepareWrite(DISK - 4096, 8192), "a write past the end of the disk is refused");
    U8 past[8192];
    std::memset(past, 0xAA, sizeof(past));
    Require(DiskLayers::Read(DISK - 4096, past, sizeof(past)) && std::memcmp(past, model.data() + DISK - 4096, 4096) == 0 && past[4096] == 0, "a read past the end gives zeros");
    DiskLayers::Close();
    close(fd);

    fd = openTop(first);
    Require(DiskLayers::Open(fd, false), "open again");
    Check(model, "a layer survives being closed");
    DiskLayers::Close();
    close(fd);

    const std::vector<U8> frozen = model;
    DiskLayers::AddBase(first.c_str());
    fd = openTop(second);
    Require(DiskLayers::Open(fd, false), "a second layer");
    Check(model, "an empty second layer");
    for (int i = 0; i < 300; ++i) Change(fd, model);
    Check(model, "two layers");
    DiskLayers::Close();
    close(fd);

    unlink(second.c_str());
    fd = openTop(second);
    Require(DiskLayers::Open(fd, false), "a fresh top layer");
    Check(frozen, "a fresh top layer brings back what is below");
    DiskLayers::Close();
    close(fd);

    DiskLayers::ClearBases();
    DiskLayers::AddBase(first.c_str());
    fd = openTop(second);
    Require(!DiskLayers::Open(fd, false) && !DiskLayers::Active(), "a layer cannot be the lowest");
    DiskLayers::ClearBases();
    DiskLayers::AddBase(base.c_str());
    DiskLayers::AddBase(base.c_str());
    Require(!DiskLayers::Open(fd, false), "a raw image cannot be in the middle");
    close(fd);

    for (const std::string& path : { base, first, second }) unlink(path.c_str());
    rmdir(directory);
    std::puts("ok");
    return 0;
}
