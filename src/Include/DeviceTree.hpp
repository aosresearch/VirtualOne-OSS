#pragma once

#include "Types.hpp"

#include <vector>

// In-place edits of a flattened devicetree, for what a phone's bootloader would add before it starts the kernel. A path is a list of
// full node names below the root, which is the empty path itself. The blob must be laid out as dtc writes it: the structure block, then the strings.
namespace DeviceTree
{
    using Path = std::vector<const char*>;

    struct Property
    {
        const char* name;
        std::vector<Types::U8> value;
    };

    std::vector<Types::U8> Cells(const std::vector<Types::U32>& words); // a normal property: big-endian cells
    std::vector<Types::U8> Text(const char* text);

    // Edits the node at path and updates length. With a child name it gains that child holding the properties, otherwise the
    // properties themselves.
    Types::Status Insert(Types::U8* blob, Types::U64& length, Types::U64 capacity, const Path& path, const char* child,
                         const std::vector<Property>& added);
    Types::Status AddProperties(Types::U8* blob, Types::U64& length, Types::U64 capacity, const Path& path,
                                const std::vector<Property>& added);

    // Overwrites the named properties of the node with no-ops; the ones it does not have are not an error.
    Types::Status RemoveProperties(Types::U8* blob, Types::U64 length, const Path& path, const std::vector<const char*>& names);

    // The first cell of a property of the node at path. False without the node, the property or a whole cell.
    bool FindCell(const Types::U8* blob, Types::U64 length, const Path& path, const char* name, Types::U32& value);
}
