#include "DiskLayers.hpp"

#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using Types::U64;
using Types::U8;

namespace
{
    constexpr U64 BLOCK = DiskLayers::BLOCK_BYTES;
    constexpr U64 WORD_BLOCKS = 64;

    struct Footer
    {
        char magic[8];
        U64 diskBytes;
        U64 blockBytes;
        U8 reserved[BLOCK - 24];
    };
    static_assert(sizeof(Footer) == BLOCK);
    constexpr char MAGIC[8] = { 'D', 'M', '2', 'Q', 'L', 'A', 'Y', '1' };

    struct Layer
    {
        int fd = -1;
        U64* bits = nullptr; // null: a raw image, which has every block
    };

    std::vector<std::string> gBases;
    std::vector<Layer> gLayers; // lowest first; the top layer's fd is the caller's
    U64 gDiskBytes = 0;
    std::string gError;

    U64 BitmapBytes(U64 diskBytes) { return (diskBytes / BLOCK / 8 + BLOCK) & ~(BLOCK - 1); }
    U64 LayerBytes(U64 diskBytes) { return diskBytes + BitmapBytes(diskBytes) + BLOCK; }

    bool Fail(const std::string& message)
    {
        gError = message;
        DiskLayers::Close();
        return false;
    }

    bool ReadAll(int fd, void* destination, U64 length, U64 offset)
    {
        for (U64 done = 0; done < length;)
        {
            const ssize_t got = pread(fd, static_cast<U8*>(destination) + done, length - done, static_cast<off_t>(offset + done));
            if (got <= 0) return false;
            done += static_cast<U64>(got);
        }
        return true;
    }

    bool WriteAll(int fd, const void* source, U64 length, U64 offset)
    {
        for (U64 done = 0; done < length;)
        {
            const ssize_t put = pwrite(fd, static_cast<const U8*>(source) + done, length - done, static_cast<off_t>(offset + done));
            if (put <= 0) return false;
            done += static_cast<U64>(put);
        }
        return true;
    }

    U64 FileBytes(int fd)
    {
        struct stat info = {};
        return fstat(fd, &info) == 0 && S_ISREG(info.st_mode) ? static_cast<U64>(info.st_size) : 0;
    }

    bool ReadFooter(int fd, Footer& footer)
    {
        const U64 bytes = FileBytes(fd);
        return bytes > BLOCK && ReadAll(fd, &footer, BLOCK, bytes - BLOCK) && std::memcmp(footer.magic, MAGIC, sizeof(MAGIC)) == 0;
    }

    // The bitmap is written, not left as a hole: a copy that skips holes must not skip bits that are still only in the mapping.
    bool Create(int fd, U64 diskBytes)
    {
        const std::vector<U8> zeros(BitmapBytes(diskBytes));
        Footer footer = {};
        std::memcpy(footer.magic, MAGIC, sizeof(MAGIC));
        footer.diskBytes = diskBytes;
        footer.blockBytes = BLOCK;
        return WriteAll(fd, zeros.data(), zeros.size(), diskBytes) && WriteAll(fd, &footer, BLOCK, diskBytes + zeros.size());
    }

    bool Map(Layer& layer, bool writable)
    {
        Footer footer = {};
        if (!ReadFooter(layer.fd, footer) || footer.diskBytes != gDiskBytes || footer.blockBytes != BLOCK || FileBytes(layer.fd) != LayerBytes(gDiskBytes)) return false;
        void* bits = mmap(nullptr, BitmapBytes(gDiskBytes), writable ? PROT_READ | PROT_WRITE : PROT_READ, MAP_SHARED, layer.fd, static_cast<off_t>(gDiskBytes));
        if (bits == MAP_FAILED) return false;
        layer.bits = static_cast<U64*>(bits);
        return true;
    }

    bool Holds(const Layer& layer, U64 block)
    {
        return !layer.bits || ((__atomic_load_n(&layer.bits[block / WORD_BLOCKS], __ATOMIC_ACQUIRE) >> (block % WORD_BLOCKS)) & 1) != 0;
    }

    const Layer& LayerOf(U64 block)
    {
        size_t index = gLayers.size() - 1;
        while (index != 0 && !Holds(gLayers[index], block)) --index;
        return gLayers[index];
    }

    bool BringUp(U64 block)
    {
        if (Holds(gLayers.back(), block)) return true;
        U8 data[BLOCK];
        if (!DiskLayers::Read(block * BLOCK, data, BLOCK) || !WriteAll(gLayers.back().fd, data, BLOCK, block * BLOCK)) return false;
        DiskLayers::Written(block * BLOCK, BLOCK);
        return true;
    }
}

void DiskLayers::AddBase(const char* path) { gBases.emplace_back(path); }
void DiskLayers::ClearBases() { gBases.clear(); }
bool DiskLayers::Configured() { return !gBases.empty(); }
bool DiskLayers::Active() { return !gLayers.empty(); }
const char* DiskLayers::LastError() { return gError.c_str(); }
U64 DiskLayers::DiskBytes() { return gDiskBytes; }

bool DiskLayers::Open(int top, bool readOnly)
{
    Close();
    gError.clear();

    for (const std::string& path : gBases)
    {
        Layer layer;
        layer.fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (layer.fd < 0) return Fail("cannot open " + path);
        gLayers.push_back(layer);

        Footer footer = {};
        const bool lowest = gLayers.size() == 1;
        if (lowest)
        {
            if (ReadFooter(layer.fd, footer)) return Fail(path + " is a layer; the lowest --disk-base has to be a raw image");
            gDiskBytes = FileBytes(layer.fd);
            if (gDiskBytes == 0 || gDiskBytes % BLOCK != 0) return Fail(path + " is not a disk image");
        }
        else if (!Map(gLayers.back(), false)) return Fail(path + " is not a layer over " + gBases.front());
    }

    Layer layer;
    layer.fd = top;
    if (FileBytes(top) == 0 && (readOnly || !Create(top, gDiskBytes))) return Fail("cannot make the new top layer");
    if (!Map(layer, !readOnly)) return Fail("--disk is not a layer over " + gBases.front());
    gLayers.push_back(layer);
    return true;
}

void DiskLayers::Close()
{
    for (size_t index = 0; index < gLayers.size(); ++index)
    {
        if (gLayers[index].bits) munmap(gLayers[index].bits, BitmapBytes(gDiskBytes));
        if (index < gBases.size()) close(gLayers[index].fd);
    }
    gLayers.clear();
    gDiskBytes = 0;
}

bool DiskLayers::Read(U64 offset, void* destination, U64 length)
{
    U8* out = static_cast<U8*>(destination);
    if (gLayers.empty()) return false;
    if (offset >= gDiskBytes || length > gDiskBytes - offset) // as from the end of a raw image: zeros
    {
        const U64 inside = offset < gDiskBytes ? gDiskBytes - offset : 0;
        std::memset(out + inside, 0, length - inside);
        length = inside;
    }

    while (length != 0)
    {
        U64 block = offset / BLOCK;
        const Layer& layer = LayerOf(block);
        U64 run = BLOCK - offset % BLOCK;
        while (run < length && &LayerOf(++block) == &layer) run += BLOCK;
        run = std::min(run, length);
        if (!ReadAll(layer.fd, out, run, offset)) return false;
        out += run;
        offset += run;
        length -= run;
    }
    return true;
}

bool DiskLayers::PrepareWrite(U64 offset, U64 length)
{
    if (gLayers.empty() || offset > gDiskBytes || length > gDiskBytes - offset) return false; // the bitmap is right behind the disk
    if (length == 0) return true;
    const U64 end = offset + length;
    if (offset % BLOCK != 0 && !BringUp(offset / BLOCK)) return false;
    return end % BLOCK == 0 || BringUp(end / BLOCK);
}

void DiskLayers::Written(U64 offset, U64 length)
{
    if (gLayers.empty() || length == 0) return;
    U64* bits = gLayers.back().bits;
    const U64 last = (offset + length - 1) / BLOCK;
    for (U64 block = offset / BLOCK; block <= last;)
    {
        const U64 first = block % WORD_BLOCKS;
        const U64 count = std::min(WORD_BLOCKS - first, last - block + 1);
        const U64 mask = (count == WORD_BLOCKS ? ~U64(0) : (U64(1) << count) - 1) << first;
        U64* const word = &bits[block / WORD_BLOCKS];
        if ((__atomic_load_n(word, __ATOMIC_RELAXED) & mask) != mask) __atomic_fetch_or(word, mask, __ATOMIC_RELEASE);
        block += count;
    }
}
