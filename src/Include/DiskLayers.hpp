#pragma once

#include "Types.hpp"

// A disk made of layers. The lowest layer is a raw image; every layer above holds only the blocks that were written to it. The phone
// writes to the top layer (--disk) and never to the ones below (--disk-base), so many phones, or many runs of one, can share them, and
// starting over means an empty top layer instead of a copy of the whole disk.
//
// A layer file is the disk's size, sparse, followed by one bit for each block that it holds and a footer. Snapshots copy the top layer as
// they would copy a raw disk.
namespace DiskLayers
{
    static constexpr Types::U64 BLOCK_BYTES = 4096;

    // From the command line, lowest first. Without any, the disk is a plain image and nothing here is used.
    void AddBase(const char* path);
    void ClearBases();
    bool Configured();

    // |top| stays the caller's. An empty file becomes an empty layer.
    bool Open(int top, bool readOnly);
    void Close();
    bool Active();
    const char* LastError();
    Types::U64 DiskBytes();

    bool Read(Types::U64 offset, void* destination, Types::U64 length);

    // Around a change of the top layer. PrepareWrite() brings up the blocks that the change covers only partly, and Written() says that the
    // top layer now has all blocks it touches.
    bool PrepareWrite(Types::U64 offset, Types::U64 length);
    void Written(Types::U64 offset, Types::U64 length);
}
