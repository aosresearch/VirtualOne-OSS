#include "DeviceTree.hpp"

#include <cstring>

static constexpr Types::U32 FDT_MAGIC = 0xD00DFEED;
static constexpr Types::U32 FDT_BEGIN_NODE = 1;
static constexpr Types::U32 FDT_END_NODE = 2;
static constexpr Types::U32 FDT_PROP = 3;
static constexpr Types::U32 FDT_NOP = 4;
static constexpr Types::U64 FDT_HEADER_BYTES = 40;

static Types::U32 LoadBig(const Types::U8* from)
{
    return Types::U32(from[0]) << 24 | Types::U32(from[1]) << 16 | Types::U32(from[2]) << 8 | from[3];
}

static void StoreBig(Types::U8* to, Types::U32 value)
{
    for (int index = 0; index < 4; ++index) to[index] = static_cast<Types::U8>(value >> (24 - 8 * index));
}

static void AppendBig(std::vector<Types::U8>& out, Types::U32 value)
{
    Types::U8 bytes[4];
    StoreBig(bytes, value);
    out.insert(out.end(), bytes, bytes + 4);
}

static Types::U64 AlignWord(Types::U64 value)
{
    return (value + 3) & ~Types::U64(3);
}

// Returns the offset in the structure block where the node's properties start, or 0.
static Types::U64 FindNode(const Types::U8* structure, Types::U64 size, const DeviceTree::Path& path)
{
    Types::U64 depth = 0;
    Types::U64 matched = 0; // path entries matched by the open nodes
    Types::U64 at = 0;

    while (at + 4 <= size)
    {
        const Types::U32 token = LoadBig(structure + at);
        at += 4;

        if (token == FDT_BEGIN_NODE)
        {
            const char* name = reinterpret_cast<const char*>(structure + at);
            const Types::U64 length = strnlen(name, size - at);
            if (length == size - at) return 0;
            at = AlignWord(at + length + 1);
            ++depth;
            if (path.empty()) return at;
            if (depth < 2 || matched != depth - 2 || std::strcmp(name, path[matched]) != 0) continue;
            if (++matched == path.size()) return at;
        }
        else if (token == FDT_END_NODE)
        {
            if (depth == 0) return 0;
            --depth;
            if (depth > 0 && matched > depth - 1) matched = depth - 1;
        }
        else if (token == FDT_PROP)
        {
            if (at + 8 > size) return 0;
            at = AlignWord(at + 8 + LoadBig(structure + at));
        }
        else if (token != FDT_NOP)
        {
            return 0;
        }
    }

    return 0;
}

std::vector<Types::U8> DeviceTree::Cells(const std::vector<Types::U32>& words)
{
    std::vector<Types::U8> bytes;
    for (const Types::U32 word : words) AppendBig(bytes, word);
    return bytes;
}

std::vector<Types::U8> DeviceTree::Text(const char* text)
{
    return { text, text + std::strlen(text) + 1 };
}

Types::Status DeviceTree::Insert(Types::U8* blob, Types::U64& length, Types::U64 capacity, const Path& path, const char* child,
                                 const std::vector<Property>& added)
{
    if (length < FDT_HEADER_BYTES || LoadBig(blob) != FDT_MAGIC) return Types::Status::InvalidArgument;

    const Types::U64 total = LoadBig(blob + 4);
    const Types::U64 structOffset = LoadBig(blob + 8);
    const Types::U64 stringsOffset = LoadBig(blob + 12);
    const Types::U64 stringsSize = LoadBig(blob + 32);
    const Types::U64 structSize = LoadBig(blob + 36);

    // dtc writes the structure block, then the strings block, then nothing. The in-place edit relies on that order.
    if (total > length || structOffset + structSize > stringsOffset || stringsOffset + stringsSize > total)
        return Types::Status::Unsupported;

    const Types::U8* const structure = blob + structOffset;
    Types::U64 node = FindNode(structure, structSize, path);
    if (node == 0) return Types::Status::NotFound;

    std::vector<Types::U8> tokens;
    std::vector<Types::U8> names;

    if (child != nullptr)
    {
        // A node's properties come before its children.
        while (node + 12 <= structSize)
        {
            const Types::U32 token = LoadBig(structure + node);
            if (token == FDT_NOP) node += 4;
            else if (token == FDT_PROP) node = AlignWord(node + 12 + LoadBig(structure + node + 4));
            else break;
        }
        if (node > structSize) return Types::Status::InvalidArgument;

        AppendBig(tokens, FDT_BEGIN_NODE);
        tokens.insert(tokens.end(), child, child + std::strlen(child) + 1);
        tokens.resize(AlignWord(tokens.size()));
    }

    for (const Property& property : added)
    {
        AppendBig(tokens, FDT_PROP);
        AppendBig(tokens, static_cast<Types::U32>(property.value.size()));
        AppendBig(tokens, static_cast<Types::U32>(stringsSize + names.size()));
        tokens.insert(tokens.end(), property.value.begin(), property.value.end());
        tokens.resize(AlignWord(tokens.size()));
        names.insert(names.end(), property.name, property.name + std::strlen(property.name) + 1);
    }

    if (child != nullptr) AppendBig(tokens, FDT_END_NODE);

    const Types::U64 newTotal = stringsOffset + stringsSize + tokens.size() + names.size();
    if (newTotal > capacity) return Types::Status::OutOfMemory;

    const Types::U64 insertAt = structOffset + node;
    std::memmove(blob + insertAt + tokens.size(), blob + insertAt, stringsOffset + stringsSize - insertAt);
    std::memcpy(blob + insertAt, tokens.data(), tokens.size());
    std::memcpy(blob + newTotal - names.size(), names.data(), names.size());

    StoreBig(blob + 4, static_cast<Types::U32>(newTotal));
    StoreBig(blob + 12, static_cast<Types::U32>(stringsOffset + tokens.size()));
    StoreBig(blob + 32, static_cast<Types::U32>(stringsSize + names.size()));
    StoreBig(blob + 36, static_cast<Types::U32>(structSize + tokens.size()));
    length = newTotal;

    return Types::Status::Ok;
}

Types::Status DeviceTree::AddProperties(Types::U8* blob, Types::U64& length, Types::U64 capacity, const Path& path,
                                        const std::vector<Property>& added)
{
    return Insert(blob, length, capacity, path, nullptr, added);
}

namespace
{
    // The structure block and the names of a blob whose blocks lie within length.
    struct View
    {
        Types::U64 structure = 0, structureBytes = 0, strings = 0, stringsBytes = 0;
        bool valid = false;

        View(const Types::U8* blob, Types::U64 length)
        {
            if (length < FDT_HEADER_BYTES || LoadBig(blob) != FDT_MAGIC) return;
            structure = LoadBig(blob + 8);
            strings = LoadBig(blob + 12);
            stringsBytes = LoadBig(blob + 32);
            structureBytes = LoadBig(blob + 36);
            valid = structure + structureBytes <= length && strings + stringsBytes <= length;
        }
    };

    // One property of a node. value and next are offsets in the structure block.
    struct Entry
    {
        const char* name;
        Types::U64 at, value, bytes, next;
    };
}

// The first property at or after at, which is where a node's properties start or where one of them ended. False after the last.
static bool NextProperty(const Types::U8* blob, const View& view, Types::U64 at, Entry& entry)
{
    const Types::U8* const structure = blob + view.structure;
    while (at + 4 <= view.structureBytes && LoadBig(structure + at) == FDT_NOP) at += 4;
    if (at + 12 > view.structureBytes || LoadBig(structure + at) != FDT_PROP) return false;

    const Types::U64 bytes = LoadBig(structure + at + 4), name = LoadBig(structure + at + 8);
    if (at + 12 + bytes > view.structureBytes || name >= view.stringsBytes) return false;
    const char* const text = reinterpret_cast<const char*>(blob + view.strings + name);
    if (strnlen(text, view.stringsBytes - name) == view.stringsBytes - name) return false;
    entry = { text, at, at + 12, bytes, AlignWord(at + 12 + bytes) };
    return true;
}

Types::Status DeviceTree::RemoveProperties(Types::U8* blob, Types::U64 length, const Path& path, const std::vector<const char*>& names)
{
    const View view(blob, length);
    if (!view.valid) return Types::Status::InvalidArgument;
    Types::U64 at = FindNode(blob + view.structure, view.structureBytes, path);
    if (at == 0) return Types::Status::NotFound;

    for (Entry entry = {}; NextProperty(blob, view, at, entry); at = entry.next)
        for (const char* name : names)
            if (std::strcmp(entry.name, name) == 0)
                for (Types::U64 word = entry.at; word < entry.next; word += 4) StoreBig(blob + view.structure + word, FDT_NOP);
    return Types::Status::Ok;
}

bool DeviceTree::FindCell(const Types::U8* blob, Types::U64 length, const Path& path, const char* name, Types::U32& value)
{
    const View view(blob, length);
    if (!view.valid) return false;
    Types::U64 at = FindNode(blob + view.structure, view.structureBytes, path);
    if (at == 0) return false;

    for (Entry entry = {}; NextProperty(blob, view, at, entry); at = entry.next)
        if (std::strcmp(entry.name, name) == 0)
        {
            if (entry.bytes < 4) return false;
            value = LoadBig(blob + view.structure + entry.value);
            return true;
        }
    return false;
}
