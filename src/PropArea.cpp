#include "PropArea.hpp"

#include "Memory.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace
{
    using namespace PropArea;
    using Types::U8;
    using Types::U32;
    using Types::U64;

    static constexpr Types::U32 PAGE_BYTES = 4096u;
    static constexpr Types::U32 AREA_PAGES = AREA_SIZE / PAGE_BYTES;
    static constexpr Types::U32 PROP_BT_HEADER_BYTES = 20u;
    static constexpr Types::U32 PROP_INFO_HEADER_BYTES = 96u;
    static constexpr Types::U32 PROP_INFO_NAME_OFFSET = 96u;
    static constexpr Types::U32 PROP_INFO_VALUE_OFFSET = 4u;
    static constexpr Types::U32 LONG_ERROR_BUFFER_BYTES = 56u;
    static constexpr Types::U32 LONG_OFFSET_OFFSET = 60u;
    static constexpr Types::U32 K_LONG_FLAG = 0x10000u;
    static constexpr Types::U32 K_SERIAL_MASK = 0x0000fffeu;
    static constexpr Types::U64 OA_MASK = 0x0000fffffffff000ull;
    static constexpr Types::U64 PT_AF = 1ull << 10;

    static constexpr char LONG_ERROR_MESSAGE[] = "Must use __system_property_read_callback() to read";
    static constexpr Types::U32 LONG_ERROR_MESSAGE_LEN = sizeof(LONG_ERROR_MESSAGE) - 1;

    static Types::U32 ReadLe32(const Types::U8* source)
    {
        Types::U32 value = 0;
        std::memcpy(&value, source, sizeof(value));
        return value;
    }

    static void WriteLe32(Types::U8* destination, Types::U32 value)
    {
        std::memcpy(destination, &value, sizeof(value));
    }

    static Types::U64 Align4(Types::U64 value)
    {
        return (value + 3ull) & ~3ull;
    }

    static Types::U64 DataSizeFor(Types::U64 areaBytes)
    {
        return areaBytes > HEADER_SIZE ? areaBytes - HEADER_SIZE : 0;
    }

    static int CmpPropName(const char* one, Types::U32 oneLength, const char* two, Types::U32 twoLength)
    {
        if (oneLength < twoLength) return -1;
        if (oneLength > twoLength) return 1;
        if (oneLength == 0) return 0;
        return std::memcmp(one, two, oneLength);
    }

    static bool HasPrefix(const std::string& value, const char* prefix)
    {
        const size_t length = std::strlen(prefix);
        return value.size() >= length && value.compare(0, length, prefix) == 0;
    }

    static std::string Trim(const std::string& text)
    {
        size_t begin = 0;
        size_t end = text.size();
        while (begin < end && (text[begin] == ' ' || text[begin] == '\t' || text[begin] == '\r' || text[begin] == '\n')) ++begin;
        while (end > begin && (text[end - 1] == ' ' || text[end - 1] == '\t' || text[end - 1] == '\r' || text[end - 1] == '\n')) --end;
        return text.substr(begin, end - begin);
    }

    static bool NodeBoundsOkay(const Types::U8* data, Types::U64 dataSize, Types::U64 bytesUsed, Types::U32 offset,
                               Types::U32& nameLength)
    {
        if (offset == 0) return false;
        if (U64(offset) + PROP_BT_HEADER_BYTES > bytesUsed) return false;
        if (U64(offset) + PROP_BT_HEADER_BYTES > dataSize) return false;
        nameLength = ReadLe32(data + offset);
        if (nameLength == 0) return false;
        const U64 nameOffset = U64(offset) + PROP_BT_HEADER_BYTES;
        if (nameOffset >= bytesUsed) return false;
        if (U64(nameLength) >= bytesUsed - nameOffset) return false;
        if (nameOffset + U64(nameLength) >= dataSize) return false;
        if (data[nameOffset + nameLength] != 0) return false;
        return true;
    }

    static bool FindPropBt(const Types::U8* data, Types::U64 dataSize, Types::U64 bytesUsed, Types::U32 rootOffset,
                           const char* name, Types::U32 nameLength, Types::U32& foundOffset)
    {
        Types::U32 current = rootOffset;
        Types::U64 steps = 0;
        const Types::U64 limit = bytesUsed / PROP_BT_HEADER_BYTES + 4u;

        while (current != 0)
        {
            if (++steps > limit) return false;

            Types::U32 currentLength = 0;
            if (!NodeBoundsOkay(data, dataSize, bytesUsed, current, currentLength)) return false;

            const char* currentName = reinterpret_cast<const char*>(data + current + PROP_BT_HEADER_BYTES);
            const int comparison = CmpPropName(name, nameLength, currentName, currentLength);

            if (comparison == 0)
            {
                foundOffset = current;
                return true;
            }

            if (comparison < 0) current = ReadLe32(data + current + 8);
            else current = ReadLe32(data + current + 12);
        }

        return false;
    }

    static bool FindPropInfoOffset(const Types::U8* data, Types::U64 dataSize, Types::U64 bytesUsed, const char* name,
                                   Types::U32& propInfoOffset)
    {
        if (!name || name[0] == '\0') return false;
        if (bytesUsed < PROP_BT_HEADER_BYTES || bytesUsed > dataSize) return false;

        const char* remaining = name;
        Types::U32 currentNode = 0;

        while (true)
        {
            const char* separator = std::strchr(remaining, '.');
            const bool wantSubtree = separator != nullptr;
            const size_t segmentLength = wantSubtree ? static_cast<size_t>(separator - remaining) : std::strlen(remaining);

            if (segmentLength == 0 || segmentLength > 0xffffffffull) return false;

            Types::U64 nodeHeaderEnd = U64(currentNode) + PROP_BT_HEADER_BYTES;
            if (nodeHeaderEnd > bytesUsed || nodeHeaderEnd > dataSize) return false;

            const Types::U32 childrenOffset = ReadLe32(data + currentNode + 16);
            if (childrenOffset == 0) return false;

            Types::U32 foundNode = 0;
            if (!FindPropBt(data, dataSize, bytesUsed, childrenOffset, remaining,
                            static_cast<Types::U32>(segmentLength), foundNode))
            {
                return false;
            }

            currentNode = foundNode;

            if (!wantSubtree) break;

            remaining = separator + 1;
        }

        const Types::U64 nodeHeaderEnd = U64(currentNode) + PROP_BT_HEADER_BYTES;
        if (nodeHeaderEnd > bytesUsed || nodeHeaderEnd > dataSize) return false;

        const Types::U32 propOffset = ReadLe32(data + currentNode + 4);
        if (propOffset == 0) return false;
        if (U64(propOffset) + PROP_INFO_HEADER_BYTES > bytesUsed) return false;
        if (U64(propOffset) + PROP_INFO_HEADER_BYTES > dataSize) return false;

        propInfoOffset = propOffset;
        return true;
    }

    static bool ReadPropInfoValue(const Types::U8* data, Types::U64 bytesUsed, Types::U32 propOffset,
                                  std::string& outValue)
    {
        if (U64(propOffset) + PROP_INFO_HEADER_BYTES > bytesUsed) return false;

        const Types::U32 serial = ReadLe32(data + propOffset);

        if ((serial & K_LONG_FLAG) != 0)
        {
            const Types::U32 longOffset = ReadLe32(data + propOffset + LONG_OFFSET_OFFSET);
            const Types::U64 target = U64(propOffset) + U64(longOffset);
            if (target >= bytesUsed) return false;

            const void* terminator = std::memchr(data + target, 0, static_cast<size_t>(bytesUsed - target));
            if (!terminator) return false;

            const size_t length = static_cast<const Types::U8*>(terminator) - (data + target);
            outValue.assign(reinterpret_cast<const char*>(data + target), length);
            return true;
        }

        const Types::U32 length = serial >> 24;
        if (length >= PROPERTY_VALUE_MAX) return false;

        const Types::U64 valueOffset = U64(propOffset) + PROP_INFO_VALUE_OFFSET;
        if (valueOffset + length >= bytesUsed) return false;
        if (data[valueOffset + length] != 0) return false;

        outValue.assign(reinterpret_cast<const char*>(data + valueOffset), length);
        return true;
    }

    static bool PropInfoNameMatches(const Types::U8* data, Types::U64 bytesUsed, Types::U32 propOffset,
                                    const char* name)
    {
        const Types::U64 nameOffset = U64(propOffset) + PROP_INFO_NAME_OFFSET;
        if (nameOffset >= bytesUsed || !name) return false;

        const void* terminator = std::memchr(data + nameOffset, 0, static_cast<size_t>(bytesUsed - nameOffset));
        if (!terminator) return false;

        const size_t storedLength = static_cast<const Types::U8*>(terminator) - (data + nameOffset);
        const size_t expectedLength = std::strlen(name);
        if (storedLength != expectedLength) return false;

        return storedLength == 0 || std::memcmp(data + nameOffset, name, storedLength) == 0;
    }

    static bool PropInfoNameString(const Types::U8* data, Types::U64 bytesUsed, Types::U32 propOffset,
                                   std::string& outName)
    {
        const Types::U64 nameOffset = U64(propOffset) + PROP_INFO_NAME_OFFSET;
        if (nameOffset >= bytesUsed) return false;

        const void* terminator = std::memchr(data + nameOffset, 0, static_cast<size_t>(bytesUsed - nameOffset));
        if (!terminator) return false;

        const size_t length = static_cast<const Types::U8*>(terminator) - (data + nameOffset);
        outName.assign(reinterpret_cast<const char*>(data + nameOffset), length);
        return true;
    }

    struct AreaValidator
    {
        const Types::U8* data = nullptr;
        Types::U64 dataSize = 0;
        Types::U64 bytesUsed = 0;
        std::vector<Types::U8> visited;
        Types::U32 nodeCount = 0;

        bool ValidatePropInfo(Types::U32 propOffset, const std::string& fullName)
        {
            if (U64(propOffset) + PROP_INFO_HEADER_BYTES > bytesUsed) return false;

            std::string storedName;
            if (!PropInfoNameString(data, bytesUsed, propOffset, storedName)) return false;
            if (storedName != fullName) return false;

            const Types::U32 serial = ReadLe32(data + propOffset);
            if ((serial & K_LONG_FLAG) != 0)
            {
                const Types::U32 longOffset = ReadLe32(data + propOffset + LONG_OFFSET_OFFSET);
                const Types::U64 target = U64(propOffset) + U64(longOffset);
                if (target >= bytesUsed) return false;

                const void* terminator = std::memchr(data + target, 0, static_cast<size_t>(bytesUsed - target));
                if (!terminator) return false;
                return true;
            }

            const Types::U32 length = serial >> 24;
            if (length >= PROPERTY_VALUE_MAX) return false;

            const Types::U64 valueOffset = U64(propOffset) + PROP_INFO_VALUE_OFFSET;
            if (valueOffset + length >= bytesUsed) return false;
            if (data[valueOffset + length] != 0) return false;
            return true;
        }

        bool WalkBst(Types::U32 offset, const std::string& prefix, Types::U32 depth)
        {
            if (offset == 0) return true;
            if (depth > 64u) return false;

            Types::U32 nameLength = 0;
            if (!NodeBoundsOkay(data, dataSize, bytesUsed, offset, nameLength)) return false;
            if (offset >= visited.size()) return false;
            if (visited[offset] != 0) return false;
            visited[offset] = 1;

            if (++nodeCount > bytesUsed / PROP_BT_HEADER_BYTES + 8u) return false;

            const char* segment = reinterpret_cast<const char*>(data + offset + PROP_BT_HEADER_BYTES);
            for (Types::U32 index = 0; index < nameLength; ++index)
            {
                if (segment[index] == 0) return false;
            }

            std::string fullName;
            if (prefix.empty()) fullName.assign(segment, nameLength);
            else
            {
                fullName = prefix;
                fullName.push_back('.');
                fullName.append(segment, nameLength);
            }

            const Types::U32 propOffset = ReadLe32(data + offset + 4);
            const Types::U32 leftOffset = ReadLe32(data + offset + 8);
            const Types::U32 rightOffset = ReadLe32(data + offset + 12);
            const Types::U32 childrenOffset = ReadLe32(data + offset + 16);
            if (propOffset == 0 && childrenOffset == 0) return false;

            if (leftOffset != 0)
            {
                Types::U32 leftLength = 0;
                if (!NodeBoundsOkay(data, dataSize, bytesUsed, leftOffset, leftLength)) return false;
                const char* leftName = reinterpret_cast<const char*>(data + leftOffset + PROP_BT_HEADER_BYTES);
                if (CmpPropName(leftName, leftLength, segment, nameLength) >= 0) return false;
                if (!WalkBst(leftOffset, prefix, depth)) return false;
            }

            if (rightOffset != 0)
            {
                Types::U32 rightLength = 0;
                if (!NodeBoundsOkay(data, dataSize, bytesUsed, rightOffset, rightLength)) return false;
                const char* rightName = reinterpret_cast<const char*>(data + rightOffset + PROP_BT_HEADER_BYTES);
                if (CmpPropName(rightName, rightLength, segment, nameLength) <= 0) return false;
                if (!WalkBst(rightOffset, prefix, depth)) return false;
            }

            if (propOffset != 0)
            {
                if (!ValidatePropInfo(propOffset, fullName)) return false;
            }

            if (childrenOffset != 0)
            {
                if (!WalkBst(childrenOffset, fullName, depth + 1)) return false;
            }

            return true;
        }
    };

    static bool ValidateAreaFull(const Types::U8* area, Types::U64 areaBytes)
    {
        if (!IsValidHeader(area, areaBytes)) return false;

        const Types::U64 dataSize = DataSizeFor(areaBytes);
        const Types::U32 bytesUsed = ReadLe32(area);
        if (bytesUsed < PROP_BT_HEADER_BYTES) return false;
        if (U64(bytesUsed) > dataSize) return false;

        const Types::U8* data = area + HEADER_SIZE;
        if (ReadLe32(data + 0) != 0) return false;
        if (ReadLe32(data + 4) != 0) return false;
        if (ReadLe32(data + 8) != 0) return false;
        if (ReadLe32(data + 12) != 0) return false;

        const Types::U32 childrenOffset = ReadLe32(data + 16);

        AreaValidator validator;
        validator.data = data;
        validator.dataSize = dataSize;
        validator.bytesUsed = bytesUsed;
        validator.visited.assign(static_cast<size_t>(bytesUsed), 0);

        return validator.WalkBst(childrenOffset, std::string(), 0);
    }

    struct AreaLister
    {
        const Types::U8* data = nullptr;
        Types::U64 dataSize = 0;
        Types::U64 bytesUsed = 0;
        std::vector<Types::U8> visited;
        std::vector<PropArea::Override>* out = nullptr;

        bool WalkBst(Types::U32 offset, const std::string& prefix, Types::U32 depth)
        {
            if (offset == 0) return true;
            if (depth > 64u) return false;

            Types::U32 nameLength = 0;
            if (!NodeBoundsOkay(data, dataSize, bytesUsed, offset, nameLength)) return false;
            if (offset >= visited.size() || visited[offset] != 0) return false;
            visited[offset] = 1;

            const char* segment = reinterpret_cast<const char*>(data + offset + PROP_BT_HEADER_BYTES);
            std::string fullName;
            if (prefix.empty()) fullName.assign(segment, nameLength);
            else
            {
                fullName = prefix;
                fullName.push_back('.');
                fullName.append(segment, nameLength);
            }

            const Types::U32 propOffset = ReadLe32(data + offset + 4);
            const Types::U32 leftOffset = ReadLe32(data + offset + 8);
            const Types::U32 rightOffset = ReadLe32(data + offset + 12);
            const Types::U32 childrenOffset = ReadLe32(data + offset + 16);
            if (propOffset == 0 && childrenOffset == 0) return false;

            if (leftOffset != 0 && !WalkBst(leftOffset, prefix, depth)) return false;

            if (propOffset != 0)
            {
                std::string storedName;
                if (!PropInfoNameString(data, bytesUsed, propOffset, storedName)) return false;
                std::string value;
                if (!ReadPropInfoValue(data, bytesUsed, propOffset, value)) return false;

                PropArea::Override entry;
                entry.name = storedName;
                entry.value = value;
                out->push_back(entry);
            }

            if (childrenOffset != 0 && !WalkBst(childrenOffset, fullName, depth + 1)) return false;
            if (rightOffset != 0 && !WalkBst(rightOffset, prefix, depth)) return false;

            return true;
        }
    };

    static void SetOrUpdateOverride(std::vector<PropArea::Override>& list, const std::string& name,
                                    const std::string& value)
    {
        for (PropArea::Override& entry : list)
        {
            if (entry.name != name) continue;
            entry.value = value;
            return;
        }

        PropArea::Override entry;
        entry.name = name;
        entry.value = value;
        list.push_back(entry);
    }

    static void AddDerived(std::vector<PropArea::Override>& list, const char* value,
                           std::initializer_list<const char*> names)
    {
        for (const char* name : names)
        {
            SetOrUpdateOverride(list, name, value);
        }
    }

    static bool IsPifControlKey(const std::string& key)
    {
        static const char* const KEYS[] =
        {
            "spoofBuild",
            "spoofProps",
            "spoofProvider",
            "spoofSignature",
            "spoofVendingFinger",
            "spoofVendingSdk",
            "verboseLogs",
        };

        for (const char* candidate : KEYS)
        {
            if (key == candidate) return true;
        }

        return false;
    }

    static bool IsDirectPropertyKey(const std::string& key)
    {
        return HasPrefix(key, "ro.") || HasPrefix(key, "persist.") || HasPrefix(key, "sys.") || HasPrefix(key, "vendor.");
    }

    static bool IsNumericRelease(const std::string& value)
    {
        if (value.empty()) return false;
        bool dotSeen = false;
        bool digitBeforeDot = false;
        bool digitAfterDot = false;
        for (char c : value)
        {
            if (c >= '0' && c <= '9')
            {
                if (dotSeen) digitAfterDot = true;
                else digitBeforeDot = true;
                continue;
            }
            if (c == '.' && !dotSeen && digitBeforeDot)
            {
                dotSeen = true;
                continue;
            }
            return false;
        }
        if (!digitBeforeDot) return false;
        if (dotSeen && !digitAfterDot) return false;
        return true;
    }

    static bool IsSecurityPatchWildcard(const std::string& key)
    {
        static constexpr char SUFFIX[] = "security_patch";
        static constexpr size_t SUFFIX_LEN = sizeof(SUFFIX) - 1;
        if (key.size() <= SUFFIX_LEN + 1) return false;
        if (key[0] != '*' || key[1] != '.') return false;
        for (size_t index = 0; index < SUFFIX_LEN; ++index)
        {
            char c = key[key.size() - SUFFIX_LEN + index];
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (c != SUFFIX[index]) return false;
        }
        if (key[key.size() - SUFFIX_LEN - 1] != '.') return false;
        const size_t middleEnd = key.size() - SUFFIX_LEN - 1;
        for (size_t index = 1; index < middleEnd; ++index)
        {
            const char c = key[index];
            const bool okay = c == '.' || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                              (c >= '0' && c <= '9') || c == '_';
            if (!okay) return false;
        }
        return true;
    }

    static bool IsReleaseProperty(const std::string& name)
    {
        return name == "ro.build.version.release" || name == "ro.build.version.release_or_codename";
    }

    static bool IsMinimalPifProperty(const std::string& name)
    {
        static const char* const PROPS[] =
        {
            "ro.build.version.security_patch",
            "ro.vendor.build.security_patch",
            "ro.boot.security_patch",
            "ro.build.fingerprint",
            "ro.build.id",
            "ro.product.first_api_level",
            "ro.board.first_api_level",
        };
        for (const char* candidate : PROPS)
        {
            if (name == candidate) return true;
        }
        return false;
    }

    static bool IsSamsungSafePifProperty(const std::string& name)
    {
        static const char* const PROPS[] =
        {
            "ro.build.fingerprint",
            "ro.system.build.fingerprint",
            "ro.vendor.build.fingerprint",
            "ro.odm.build.fingerprint",
            "ro.bootimage.build.fingerprint",
            "ro.product.build.fingerprint",
            "ro.system_ext.build.fingerprint",
            "ro.build.id",
            "ro.system.build.id",
            "ro.build.version.incremental",
            "ro.build.version.security_patch",
            "ro.vendor.build.security_patch",
            "ro.boot.security_patch",
            "ro.product.first_api_level",
            "ro.board.first_api_level",
        };
        for (const char* candidate : PROPS)
        {
            if (name == candidate) return true;
        }
        return false;
    }

    static bool LoadWaiterFile(const char* path, std::string& content)
    {
        if (!path) return false;

        std::FILE* file = std::fopen(path, "rb");
        if (!file) return false;

        content.clear();
        char buffer[8192];
        bool okay = true;

        while (true)
        {
            const size_t got = std::fread(buffer, 1, sizeof(buffer), file);
            if (got != 0) content.append(buffer, got);
            if (got < sizeof(buffer))
            {
                if (std::ferror(file)) okay = false;
                break;
            }
        }

        std::fclose(file);
        return okay;
    }

    struct BankInfo
    {
        Types::U64 base = 0;
        Types::U64 size = 0;
    };

    static std::vector<BankInfo> ListBanks()
    {
        std::vector<BankInfo> banks;
        const Types::U32 count = Memory::BankCount();

        for (Types::U32 index = 0; index < count; ++index)
        {
            Types::U64 base = 0;
            Types::U64 size = 0;
            if (!Memory::BankAt(index, base, size)) continue;
            if (size < PAGE_BYTES) continue;

            BankInfo bank;
            bank.base = base;
            bank.size = size;
            banks.push_back(bank);
        }

        return banks;
    }

    static bool ReadPhysBytes(Types::GuestPhys address, void* destination, Types::U64 length)
    {
        if (length == 0) return true;
        if (!destination) return false;

        if (const void* host = Memory::ResolveHost(address, length))
        {
            std::memcpy(destination, host, static_cast<size_t>(length));
            return true;
        }

        return Types::IsOk(Memory::ReadBlock(address, destination, length));
    }

    static bool WritePhysBytes(Types::GuestPhys address, const void* source, Types::U64 length)
    {
        if (length == 0) return true;
        if (!source) return false;

        if (void* host = Memory::ResolveHost(address, length))
        {
            std::memcpy(host, source, static_cast<size_t>(length));
            return true;
        }

        return Types::IsOk(Memory::WriteBlock(address, source, length));
    }

    static bool ReadPhysU64(Types::GuestPhys address, Types::U64& value)
    {
        return ReadPhysBytes(address, &value, sizeof(value));
    }

    static Types::U32 UsedPages(Types::U32 bytesUsed)
    {
        const Types::U64 total = U64(HEADER_SIZE) + U64(bytesUsed);
        Types::U64 pages = (total + PAGE_BYTES - 1u) / PAGE_BYTES;
        if (pages < 1) pages = 1;
        if (pages > AREA_PAGES) pages = AREA_PAGES;
        return static_cast<Types::U32>(pages);
    }

    struct RawArea
    {
        Types::U64 page0Address = 0;
        Types::U32 bytesUsed = 0;
    };

    static std::vector<RawArea> DiscoverGuestAreas(const std::vector<BankInfo>& banks)
    {
        std::vector<RawArea> areas;
        Types::U8 header[16] = {};

        for (const BankInfo& bank : banks)
        {
            const Types::U8* host = static_cast<const Types::U8*>(Memory::ResolveHost(bank.base, bank.size));

            for (Types::U64 offset = 0; offset + PAGE_BYTES <= bank.size; offset += PAGE_BYTES)
            {
                bool read = false;
                if (host != nullptr)
                {
                    std::memcpy(header, host + offset, sizeof(header));
                    read = true;
                }
                else
                {
                    read = ReadPhysBytes(bank.base + offset, header, sizeof(header));
                }

                if (!read) continue;
                if (ReadLe32(header + 8) != PROP_AREA_MAGIC) continue;
                if (ReadLe32(header + 12) != PROP_AREA_VERSION) continue;

                const Types::U32 bytesUsed = ReadLe32(header + 0);
                if (bytesUsed == 0 || bytesUsed > DATA_SIZE) continue;

                const Types::U64 pageAddress = bank.base + offset;
                bool duplicate = false;
                for (const RawArea& existing : areas)
                {
                    if (existing.page0Address == pageAddress)
                    {
                        duplicate = true;
                        break;
                    }
                }
                if (duplicate) continue;

                RawArea area;
                area.page0Address = pageAddress;
                area.bytesUsed = bytesUsed;
                areas.push_back(area);
            }
        }

        return areas;
    }

    struct LoadedArea
    {
        RawArea raw;
        std::vector<Types::U8> area;
        Types::U64 pageAddress[AREA_PAGES] = {};
        Types::U8 original[AREA_SIZE] = {};
        bool hasOriginal = false;
        bool valid = false;
        bool modified = false;
        bool namesLoaded = false;
        std::vector<std::string> names;
    };

    static void ResetShadow(LoadedArea& area)
    {
        area.area.assign(AREA_SIZE, 0);
        std::memset(area.pageAddress, 0, sizeof(area.pageAddress));
        area.valid = false;
        area.modified = false;
        area.namesLoaded = false;
        area.names.clear();
        area.hasOriginal = false;
    }

    static bool LoadContiguous(LoadedArea& area)
    {
        ResetShadow(area);
        const Types::U32 neededPages = UsedPages(area.raw.bytesUsed);

        for (Types::U32 page = 0; page < AREA_PAGES; ++page)
        {
            const Types::U64 address = area.raw.page0Address + U64(page) * PAGE_BYTES;
            if (address < area.raw.page0Address) return false;

            const void* host = Memory::ResolveHost(address, PAGE_BYTES);
            if (host != nullptr)
            {
                std::memcpy(area.area.data() + page * PAGE_BYTES, host, PAGE_BYTES);
                area.pageAddress[page] = address;
                continue;
            }

            if (page < neededPages)
            {
                if (!ReadPhysBytes(address, area.area.data() + page * PAGE_BYTES, PAGE_BYTES))
                {
                    ResetShadow(area);
                    return false;
                }
                area.pageAddress[page] = address;
            }
        }

        if (area.pageAddress[0] == 0)
        {
            ResetShadow(area);
            return false;
        }

        if (!ValidateAreaFull(area.area.data(), AREA_SIZE))
        {
            ResetShadow(area);
            return false;
        }

        area.valid = true;
        return true;
    }

    struct PteCandidate
    {
        Types::U32 areaIndex = 0;
        Types::U32 entryIndex = 0;
        Types::U64 entryAddress = 0;
        Types::U64 tableAddress = 0;
        bool crossesTable = false;
    };

    static bool IsRamPage(Types::U64 address, const std::vector<BankInfo>& banks)
    {
        for (const BankInfo& bank : banks)
        {
            if (address < bank.base) continue;
            if (U64(PAGE_BYTES) > bank.size) continue;
            if (address - bank.base > bank.size - PAGE_BYTES) continue;
            return true;
        }

        return false;
    }

    static bool DescriptorIsLeaf(Types::U64 descriptor)
    {
        if ((descriptor & 0x3ull) != 0x3ull) return false;
        if ((descriptor & PT_AF) == 0) return false;
        if ((descriptor >> 57) != 0) return false;
        return true;
    }

    static bool ReadPteDescriptor(const PteCandidate& candidate, Types::U32 pageOffset,
                                  const std::vector<BankInfo>& banks, Types::U64& nextTable,
                                  bool& nextTableKnown, Types::U64& descriptor)
    {
        Types::U32 relativeIndex = candidate.entryIndex + pageOffset;
        Types::U64 tableAddress = candidate.tableAddress;

        if (relativeIndex >= 512u)
        {
            if (!nextTableKnown)
            {
                nextTableKnown = true;
                nextTable = 0;

                for (const BankInfo& bank : banks)
                {
                    const Types::U8* host = static_cast<const Types::U8*>(Memory::ResolveHost(bank.base, bank.size));
                    if (!host) continue;

                    const Types::U64* words = reinterpret_cast<const Types::U64*>(host);
                    const Types::U64 count = bank.size / sizeof(Types::U64);

                    for (Types::U64 index = 0; index < count; ++index)
                    {
                        const Types::U64 word = words[index];
                        if ((word & 0x3ull) != 0x3ull) continue;
                        if ((word & 0xFFCull) != 0) continue;
                        if ((word & OA_MASK) != candidate.tableAddress) continue;

                        const Types::U64 parentEntry = bank.base + index * sizeof(Types::U64);
                        const Types::U32 parentIndex = static_cast<Types::U32>((parentEntry & (PAGE_BYTES - 1u)) / sizeof(Types::U64));
                        if (parentIndex + 1u >= 512u) return false;

                        Types::U64 nextDescriptor = 0;
                        if (!ReadPhysU64(parentEntry + sizeof(Types::U64), nextDescriptor)) return false;

                        if ((nextDescriptor & 0x3ull) != 0x3ull) return false;
                        if ((nextDescriptor & 0xFFCull) != 0) return false;

                        const Types::U64 nextTableAddress = nextDescriptor & OA_MASK;
                        if (!IsRamPage(nextTableAddress, banks)) return false;

                        nextTable = nextTableAddress;
                        break;
                    }
                }
            }

            if (nextTable == 0) return false;

            relativeIndex -= 512u;
            tableAddress = nextTable;
        }

        if (relativeIndex >= 512u) return false;

        const Types::U64 entryAddress = tableAddress + Types::U64(relativeIndex) * sizeof(Types::U64);
        if (!ReadPhysU64(entryAddress, descriptor)) return false;

        if (!DescriptorIsLeaf(descriptor)) return false;

        const Types::U64 physical = descriptor & OA_MASK;
        if (!IsRamPage(physical, banks)) return false;
        return true;
    }

    static bool GatherCandidate(LoadedArea& area, const PteCandidate& candidate,
                                const std::vector<BankInfo>& banks)
    {
        ResetShadow(area);

        const Types::U32 neededPages = UsedPages(area.raw.bytesUsed);
        Types::U64 nextTable = 0;
        bool nextTableKnown = false;

        for (Types::U32 page = 0; page < AREA_PAGES; ++page)
        {
            if (page >= neededPages && candidate.entryIndex + page >= 512u) break;

            Types::U64 descriptor = 0;
            if (!ReadPteDescriptor(candidate, page, banks, nextTable, nextTableKnown, descriptor))
            {
                if (page < neededPages)
                {
                    ResetShadow(area);
                    return false;
                }
                break;
            }

            const Types::U64 physical = descriptor & OA_MASK;
            if (page == 0 && physical != area.raw.page0Address)
            {
                ResetShadow(area);
                return false;
            }

            if (!ReadPhysBytes(physical, area.area.data() + page * PAGE_BYTES, PAGE_BYTES))
            {
                ResetShadow(area);
                return false;
            }

            area.pageAddress[page] = physical;
        }

        if (area.pageAddress[0] == 0)
        {
            ResetShadow(area);
            return false;
        }

        if (!ValidateAreaFull(area.area.data(), AREA_SIZE))
        {
            ResetShadow(area);
            return false;
        }

        area.valid = true;
        return true;
    }

    static void CollectPteCandidates(std::vector<LoadedArea>& areas, const std::vector<Types::U32>& pending,
                                     const std::vector<BankInfo>& banks,
                                     std::vector<std::vector<PteCandidate>>& candidates)
    {
        struct PendingMatch
        {
            Types::U64 page0 = 0;
            Types::U32 pendingSlot = 0;
        };

        std::vector<PendingMatch> matches;
        for (Types::U32 slot = 0; slot < pending.size(); ++slot)
        {
            PendingMatch match;
            match.page0 = areas[pending[slot]].raw.page0Address;
            match.pendingSlot = slot;
            matches.push_back(match);
        }

        if (matches.empty()) return;

        static constexpr Types::U32 BLOOM_BITS = 1u << 16;
        static constexpr Types::U32 BLOOM_WORDS = BLOOM_BITS / 64u;
        Types::U64 bloom[BLOOM_WORDS] = {};

        auto bloomSlot = [](Types::U64 pageAddress) -> Types::U32
        {
            const Types::U64 mixed = (pageAddress >> 12) * 0x9e3779b97f4a7c15ull;
            return static_cast<Types::U32>(mixed >> 48) & (BLOOM_BITS - 1u);
        };

        for (const PendingMatch& match : matches)
        {
            const Types::U32 slot = bloomSlot(match.page0);
            bloom[slot >> 6] |= 1ull << (slot & 63u);
        }

        for (const BankInfo& bank : banks)
        {
            const Types::U8* host = static_cast<const Types::U8*>(Memory::ResolveHost(bank.base, bank.size));
            if (!host) continue;

            const Types::U64* words = reinterpret_cast<const Types::U64*>(host);
            const Types::U64 count = bank.size / sizeof(Types::U64);

            for (Types::U64 index = 0; index < count; ++index)
            {
                const Types::U64 descriptor = words[index];
                if ((descriptor & 0x3ull) != 0x3ull) continue;
                if ((descriptor & PT_AF) == 0) continue;
                if ((descriptor >> 57) != 0) continue;

                const Types::U64 physical = descriptor & OA_MASK;
                const Types::U32 slot = bloomSlot(physical);
                if ((bloom[slot >> 6] & (1ull << (slot & 63u))) == 0) continue;

                for (const PendingMatch& match : matches)
                {
                    if (match.page0 != physical) continue;
                    if (candidates[match.pendingSlot].size() >= 512u) break;

                    PteCandidate candidate;
                    candidate.areaIndex = pending[match.pendingSlot];
                    candidate.entryAddress = bank.base + index * sizeof(Types::U64);
                    candidate.tableAddress = candidate.entryAddress & ~Types::U64(PAGE_BYTES - 1u);
                    candidate.entryIndex = static_cast<Types::U32>((candidate.entryAddress & (PAGE_BYTES - 1u)) /
                                                                   sizeof(Types::U64));
                    candidate.crossesTable = candidate.entryIndex + UsedPages(areas[candidate.areaIndex].raw.bytesUsed) > 512u;
                    candidates[match.pendingSlot].push_back(candidate);
                    break;
                }
            }
        }
    }

    static void LoadAreas(std::vector<LoadedArea>& areas, const std::vector<BankInfo>& banks)
    {
        std::vector<Types::U32> pending;

        for (Types::U32 index = 0; index < areas.size(); ++index)
        {
            LoadedArea& area = areas[index];
            ResetShadow(area);

            if (!ReadPhysBytes(area.raw.page0Address, area.area.data(), PAGE_BYTES)) continue;
            area.pageAddress[0] = area.raw.page0Address;

            if (UsedPages(area.raw.bytesUsed) == 1)
            {
                if (ValidateAreaFull(area.area.data(), AREA_SIZE)) area.valid = true;
                continue;
            }

            if (LoadContiguous(area)) continue;

            area.area.assign(AREA_SIZE, 0);
            std::memset(area.pageAddress, 0, sizeof(area.pageAddress));
            if (!ReadPhysBytes(area.raw.page0Address, area.area.data(), PAGE_BYTES)) continue;
            area.pageAddress[0] = area.raw.page0Address;
            pending.push_back(index);
        }

        if (pending.empty()) return;

        std::vector<std::vector<PteCandidate>> candidates(pending.size());
        CollectPteCandidates(areas, pending, banks, candidates);

        for (Types::U32 slot = 0; slot < pending.size(); ++slot)
        {
            LoadedArea& area = areas[pending[slot]];

            std::vector<PteCandidate> ordered = candidates[slot];
            std::stable_partition(ordered.begin(), ordered.end(),
                                  [](const PteCandidate& candidate) { return !candidate.crossesTable; });

            for (const PteCandidate& candidate : ordered)
            {
                if (GatherCandidate(area, candidate, banks))
                {
                    area.valid = true;
                    break;
                }
            }
        }
    }

    struct CachedArea
    {
        Types::U64 page0Address = 0;
        Types::U32 bytesUsed = 0;
        Types::U64 pageAddress[AREA_PAGES] = {};
    };

    struct AreaCacheState
    {
        Types::U32 bankCount = 0;
        std::vector<CachedArea> areas;
    };

    static std::mutex gAreaCacheMutex;
    static AreaCacheState gAreaCache;
    static bool gAreaCachePopulated = false;

    static void InvalidateAreaCacheLocked()
    {
        gAreaCache.bankCount = 0;
        gAreaCache.areas.clear();
        gAreaCachePopulated = false;
    }

    static void SyncCacheFromLoadedAreasLocked(const std::vector<LoadedArea>& areas)
    {
        AreaCacheState next;
        next.bankCount = Memory::BankCount();
        next.areas.reserve(areas.size());

        for (const LoadedArea& area : areas)
        {
            if (!area.valid) continue;
            CachedArea entry;
            entry.page0Address = area.raw.page0Address;
            entry.bytesUsed = ReadLe32(area.area.data());
            std::memcpy(entry.pageAddress, area.pageAddress, sizeof(entry.pageAddress));
            next.areas.push_back(entry);
        }

        if (next.areas.empty())
        {
            InvalidateAreaCacheLocked();
            return;
        }

        gAreaCache = std::move(next);
        gAreaCachePopulated = true;
    }

    static bool TryLoadCachedAreasLocked(const std::vector<BankInfo>& banks,
                                         std::vector<LoadedArea>& outAreas,
                                         Types::U32& outAreasScanned)
    {
        (void)banks;
        if (!gAreaCachePopulated || gAreaCache.areas.empty()) return false;
        if (gAreaCache.bankCount != Memory::BankCount())
        {
            InvalidateAreaCacheLocked();
            return false;
        }

        std::vector<LoadedArea> loaded(gAreaCache.areas.size());

        for (size_t index = 0; index < gAreaCache.areas.size(); ++index)
        {
            CachedArea& cached = gAreaCache.areas[index];
            Types::U8 header[HEADER_SIZE] = {};
            if (!ReadPhysBytes(cached.page0Address, header, HEADER_SIZE))
            {
                InvalidateAreaCacheLocked();
                return false;
            }
            if (ReadLe32(header + 8) != PROP_AREA_MAGIC || ReadLe32(header + 12) != PROP_AREA_VERSION)
            {
                InvalidateAreaCacheLocked();
                return false;
            }

            const Types::U32 bytesUsed = ReadLe32(header + 0);
            if (bytesUsed < PROP_BT_HEADER_BYTES || bytesUsed > DATA_SIZE)
            {
                InvalidateAreaCacheLocked();
                return false;
            }

            const Types::U32 neededPages = UsedPages(bytesUsed);
            if (cached.pageAddress[0] != cached.page0Address)
            {
                InvalidateAreaCacheLocked();
                return false;
            }
            for (Types::U32 page = 0; page < neededPages; ++page)
            {
                if (cached.pageAddress[page] == 0)
                {
                    InvalidateAreaCacheLocked();
                    return false;
                }
            }

            LoadedArea& area = loaded[index];
            area.raw.page0Address = cached.page0Address;
            area.raw.bytesUsed = bytesUsed;
            area.area.assign(AREA_SIZE, 0);

            for (Types::U32 page = 0; page < AREA_PAGES; ++page)
            {
                if (cached.pageAddress[page] == 0) continue;
                if (!ReadPhysBytes(cached.pageAddress[page], area.area.data() + page * PAGE_BYTES, PAGE_BYTES))
                {
                    if (page < neededPages)
                    {
                        InvalidateAreaCacheLocked();
                        return false;
                    }
                    continue;
                }
                area.pageAddress[page] = cached.pageAddress[page];
            }

            if (!ValidateAreaFull(area.area.data(), AREA_SIZE))
            {
                InvalidateAreaCacheLocked();
                return false;
            }

            area.valid = true;
            cached.bytesUsed = bytesUsed;
        }

        outAreas = std::move(loaded);
        outAreasScanned = static_cast<Types::U32>(outAreas.size());
        return true;
    }

    static bool LoadFreshAreasLocked(const std::vector<BankInfo>& banks,
                                     std::vector<LoadedArea>& outAreas,
                                     Types::U32& outAreasScanned)
    {
        const std::vector<RawArea> rawAreas = DiscoverGuestAreas(banks);
        outAreasScanned = static_cast<Types::U32>(rawAreas.size());
        outAreas.clear();
        if (rawAreas.empty())
        {
            InvalidateAreaCacheLocked();
            return false;
        }

        outAreas.resize(rawAreas.size());
        for (Types::U32 index = 0; index < rawAreas.size(); ++index)
        {
            outAreas[index].raw = rawAreas[index];
        }

        LoadAreas(outAreas, banks);
        SyncCacheFromLoadedAreasLocked(outAreas);
        return true;
    }

    static bool AcquireAreasLocked(const std::vector<BankInfo>& banks,
                                   std::vector<LoadedArea>& outAreas,
                                   Types::U32& outAreasScanned)
    {
        if (TryLoadCachedAreasLocked(banks, outAreas, outAreasScanned)) return true;
        return LoadFreshAreasLocked(banks, outAreas, outAreasScanned);
    }

    static PropArea::GuestReadResult ReadGuestRamLocked(const char* name)
    {
        PropArea::GuestReadResult result;
        if (!name || name[0] == '\0') return result;

        const std::vector<BankInfo> banks = ListBanks();
        if (banks.empty()) return result;

        std::vector<LoadedArea> areas;
        if (!AcquireAreasLocked(banks, areas, result.areasScanned)) return result;

        for (const LoadedArea& area : areas)
        {
            if (!area.valid) continue;
            if (PropArea::ReadProperty(area.area.data(), AREA_SIZE, name, result.value))
            {
                result.found = true;
                break;
            }
        }

        return result;
    }

    static PropArea::GuestListResult ListGuestRamLocked(const char* prefixText, Types::U32 limit)
    {
        PropArea::GuestListResult result;
        const std::string prefix = prefixText ? prefixText : "";

        const std::vector<BankInfo> banks = ListBanks();
        if (banks.empty()) return result;

        std::vector<LoadedArea> areas;
        if (!AcquireAreasLocked(banks, areas, result.areasScanned)) return result;
        if (limit == 0) return result;

        for (const LoadedArea& area : areas)
        {
            if (!area.valid) continue;
            std::vector<PropArea::Override> properties;
            if (!PropArea::ListProperties(area.area.data(), AREA_SIZE, properties)) continue;

            for (const PropArea::Override& property : properties)
            {
                if (!prefix.empty() && property.name.compare(0, prefix.size(), prefix) != 0) continue;
                result.properties.push_back(property);
                if (result.properties.size() >= limit) return result;
            }
        }

        return result;
    }

    static void EnsureOriginal(LoadedArea& area)
    {
        if (area.hasOriginal) return;
        std::memcpy(area.original, area.area.data(), AREA_SIZE);
        area.hasOriginal = true;
    }

    static bool FlushArea(LoadedArea& area)
    {
        if (!area.valid || !area.modified) return true;
        if (!area.hasOriginal) return true;

        for (Types::U32 page = 0; page < AREA_PAGES; ++page)
        {
            const Types::U8* current = area.area.data() + page * PAGE_BYTES;
            const Types::U8* original = area.original + page * PAGE_BYTES;
            if (std::memcmp(current, original, PAGE_BYTES) == 0) continue;

            if (area.pageAddress[page] == 0) return false;
            if (!WritePhysBytes(area.pageAddress[page], current, PAGE_BYTES)) return false;
        }

        return true;
    }

    static bool ApplyOverrideToArea(LoadedArea& area, const char* name, const char* value)
    {
        if (!area.valid) return false;

        const size_t valueLength = std::strlen(value);

        if (valueLength < PROPERTY_VALUE_MAX)
        {
            EnsureOriginal(area);
            if (!WriteProperty(area.area.data(), AREA_SIZE, name, value, nullptr)) return false;
            area.modified = true;
            return true;
        }

        std::vector<Types::U8> trial = area.area;
        if (!WriteProperty(trial.data(), AREA_SIZE, name, value, nullptr)) return false;

        const Types::U32 bytesUsed = ReadLe32(trial.data());
        const Types::U32 neededPages = UsedPages(bytesUsed);
        for (Types::U32 page = 0; page < neededPages; ++page)
        {
            if (area.pageAddress[page] == 0) return false;
        }

        EnsureOriginal(area);
        area.area.swap(trial);
        area.modified = true;
        return true;
    }

    static const std::vector<std::string>& AreaNames(LoadedArea& area)
    {
        if (area.namesLoaded) return area.names;

        area.namesLoaded = true;
        std::vector<PropArea::Override> properties;
        if (!ListProperties(area.area.data(), AREA_SIZE, properties)) return area.names;

        for (const PropArea::Override& property : properties)
        {
            area.names.push_back(property.name);
        }

        return area.names;
    }
}

bool PropArea::IsValidHeader(const Types::U8* area, Types::U64 areaBytes)
{
    if (!area) return false;
    if (areaBytes < HEADER_SIZE) return false;
    if (ReadLe32(area + 8) != PROP_AREA_MAGIC) return false;
    if (ReadLe32(area + 12) != PROP_AREA_VERSION) return false;

    const Types::U32 bytesUsed = ReadLe32(area + 0);
    if (U64(bytesUsed) > DataSizeFor(areaBytes)) return false;

    return true;
}

bool PropArea::ReadProperty(const Types::U8* area, Types::U64 areaBytes, const char* name, std::string& outValue)
{
    if (!IsValidHeader(area, areaBytes)) return false;
    if (!name || name[0] == '\0') return false;

    const Types::U64 dataSize = DataSizeFor(areaBytes);
    const Types::U32 bytesUsed = ReadLe32(area);
    if (U64(bytesUsed) > dataSize) return false;
    if (bytesUsed < PROP_BT_HEADER_BYTES) return false;

    const Types::U8* data = area + HEADER_SIZE;

    Types::U32 propOffset = 0;
    if (!FindPropInfoOffset(data, dataSize, bytesUsed, name, propOffset)) return false;
    if (!PropInfoNameMatches(data, bytesUsed, propOffset, name)) return false;

    return ReadPropInfoValue(data, bytesUsed, propOffset, outValue);
}

bool PropArea::WriteProperty(Types::U8* area, Types::U64 areaBytes, const char* name, const char* value,
                             std::string* previousOut)
{
    if (!IsValidHeader(area, areaBytes)) return false;
    if (!name || name[0] == '\0' || !value) return false;

    const Types::U64 dataSize = DataSizeFor(areaBytes);
    Types::U32 bytesUsed = ReadLe32(area);
    if (U64(bytesUsed) > dataSize) return false;
    if (bytesUsed < PROP_BT_HEADER_BYTES) return false;

    Types::U8* data = area + HEADER_SIZE;

    Types::U32 propOffset = 0;
    if (!FindPropInfoOffset(data, dataSize, bytesUsed, name, propOffset)) return false;
    if (!PropInfoNameMatches(data, bytesUsed, propOffset, name)) return false;

    std::string previous;
    const bool hadPrevious = ReadPropInfoValue(data, bytesUsed, propOffset, previous);

    const Types::U64 valueLength = std::strlen(value);
    const Types::U32 oldSerial = ReadLe32(data + propOffset);
    const Types::U32 nextCounter = ((oldSerial & K_SERIAL_MASK) + 2u) & K_SERIAL_MASK;

    if (valueLength < PROPERTY_VALUE_MAX)
    {
        std::memset(data + propOffset + PROP_INFO_VALUE_OFFSET, 0, PROPERTY_VALUE_MAX);
        if (valueLength != 0)
        {
            std::memcpy(data + propOffset + PROP_INFO_VALUE_OFFSET, value, static_cast<size_t>(valueLength));
        }

        const Types::U32 newSerial = (static_cast<Types::U32>(valueLength) << 24) | nextCounter;
        WriteLe32(data + propOffset, newSerial);
    }
    else
    {
        if (valueLength > 0xffffffffull) return false;

        const bool oldWasLong = (oldSerial & K_LONG_FLAG) != 0;
        bool reused = false;

        if (oldWasLong)
        {
            const Types::U32 oldLongOffset = ReadLe32(data + propOffset + LONG_OFFSET_OFFSET);
            const Types::U64 oldLongAddress = U64(propOffset) + U64(oldLongOffset);

            if (oldLongAddress < bytesUsed)
            {
                const void* terminator = std::memchr(data + oldLongAddress, 0, static_cast<size_t>(bytesUsed - oldLongAddress));
                if (terminator)
                {
                    const Types::U64 oldLength = static_cast<const Types::U8*>(terminator) - (data + oldLongAddress);
                    if (valueLength <= oldLength)
                    {
                        std::memcpy(data + oldLongAddress, value, static_cast<size_t>(valueLength));
                        data[oldLongAddress + valueLength] = 0;
                        if (oldLength > valueLength)
                        {
                            std::memset(data + oldLongAddress + valueLength + 1, 0,
                                        static_cast<size_t>(oldLength - valueLength));
                        }
                        reused = true;
                    }
                }
            }
        }

        Types::U32 longOffsetField = 0;

        if (reused)
        {
            longOffsetField = ReadLe32(data + propOffset + LONG_OFFSET_OFFSET);
        }
        else
        {
            const Types::U64 newOffset = Align4(bytesUsed);
            const Types::U64 newUsed = Align4(newOffset + valueLength + 1);
            if (newUsed > dataSize) return false;
            if (newOffset < U64(propOffset)) return false;

            if (newOffset > bytesUsed)
            {
                std::memset(data + bytesUsed, 0, static_cast<size_t>(newOffset - bytesUsed));
            }
            std::memcpy(data + newOffset, value, static_cast<size_t>(valueLength));
            data[newOffset + valueLength] = 0;
            if (newUsed > newOffset + valueLength + 1)
            {
                std::memset(data + newOffset + valueLength + 1, 0,
                            static_cast<size_t>(newUsed - newOffset - valueLength - 1));
            }

            bytesUsed = static_cast<Types::U32>(newUsed);
            WriteLe32(area + 0, bytesUsed);

            const Types::U64 relative = newOffset - U64(propOffset);
            if (relative > 0xffffffffull) return false;
            longOffsetField = static_cast<Types::U32>(relative);
        }

        std::memset(data + propOffset + PROP_INFO_VALUE_OFFSET, 0, LONG_ERROR_BUFFER_BYTES);
        std::memcpy(data + propOffset + PROP_INFO_VALUE_OFFSET, LONG_ERROR_MESSAGE,
                    std::min<size_t>(LONG_ERROR_MESSAGE_LEN, LONG_ERROR_BUFFER_BYTES - 1));
        WriteLe32(data + propOffset + LONG_OFFSET_OFFSET, longOffsetField);

        const Types::U32 newSerial = (LONG_ERROR_MESSAGE_LEN << 24) | K_LONG_FLAG | nextCounter;
        WriteLe32(data + propOffset, newSerial);
    }

    const Types::U32 areaSerial = ReadLe32(area + 4);
    WriteLe32(area + 4, areaSerial + 1);
    if (previousOut && hadPrevious) *previousOut = previous;

    return true;
}

bool PropArea::ListProperties(const Types::U8* area, Types::U64 areaBytes,
                              std::vector<PropArea::Override>& outProperties)
{
    if (!ValidateAreaFull(area, areaBytes)) return false;

    const Types::U64 dataSize = DataSizeFor(areaBytes);
    const Types::U32 bytesUsed = ReadLe32(area);
    const Types::U8* data = area + HEADER_SIZE;
    const Types::U32 childrenOffset = ReadLe32(data + 16);

    AreaLister lister;
    lister.data = data;
    lister.dataSize = dataSize;
    lister.bytesUsed = bytesUsed;
    lister.visited.assign(static_cast<size_t>(bytesUsed), 0);
    lister.out = &outProperties;

    return lister.WalkBst(childrenOffset, std::string(), 0);
}

bool PropArea::ParseSecurityPatch(const char* date, Types::U32& osPatch, Types::U32& fullPatch)
{
    if (!date) return false;

    unsigned int year = 0;
    unsigned int month = 0;
    unsigned int day = 0;

    if (std::strlen(date) != 10 || date[4] != '-' || date[7] != '-') return false;
    if (std::sscanf(date, "%4u-%2u-%2u", &year, &month, &day) != 3) return false;
    if (year < 2015 || year > 2099) return false;
    if (month < 1 || month > 12) return false;
    if (day < 1 || day > 31) return false;

    osPatch = static_cast<Types::U32>(year * 100u + month);
    fullPatch = static_cast<Types::U32>(year * 10000u + month * 100u + day);
    return true;
}

bool PropArea::ParsePifMode(const char* text, PifMode& out)
{
    if (!text) return false;
    if (std::strcmp(text, "full") == 0)
    {
        out = PifMode::Full;
        return true;
    }
    if (std::strcmp(text, "minimal") == 0)
    {
        out = PifMode::Minimal;
        return true;
    }
    if (std::strcmp(text, "samsung-safe") == 0)
    {
        out = PifMode::SamsungSafe;
        return true;
    }
    if (std::strcmp(text, "numeric-pif") == 0)
    {
        out = PifMode::NumericPif;
        return true;
    }
    return false;
}

const char* PropArea::PifModeName(PifMode mode)
{
    switch (mode)
    {
        case PifMode::Full: return "full";
        case PifMode::Minimal: return "minimal";
        case PifMode::SamsungSafe: return "samsung-safe";
        case PifMode::NumericPif: return "numeric-pif";
    }
    return "full";
}

bool PropArea::ParsePifPropFile(const char* path, std::vector<PropArea::Override>& outOverrides,
                                std::string* securityPatchOut, PifMode mode)
{
    outOverrides.clear();
    if (securityPatchOut) securityPatchOut->clear();

    std::string content;
    if (!LoadWaiterFile(path, content)) return false;

    std::vector<PropArea::Override> derived;
    std::vector<PropArea::Override> wildcards;
    std::vector<PropArea::Override> direct;
    bool hasReleaseField = false;
    std::string releaseFieldValue;

    size_t lineStart = 0;
    while (lineStart <= content.size())
    {
        size_t lineEnd = content.find('\n', lineStart);
        if (lineEnd == std::string::npos) lineEnd = content.size();

        const std::string rawLine = content.substr(lineStart, lineEnd - lineStart);
        lineStart = lineEnd + 1;

        const std::string line = Trim(rawLine);
        if (line.empty() || line[0] == '#') continue;

        const size_t equals = line.find('=');
        if (equals == std::string::npos) continue;

        const std::string key = Trim(line.substr(0, equals));
        const std::string value = Trim(line.substr(equals + 1));
        if (key.empty()) continue;
        if (IsPifControlKey(key)) continue;

        if (key == "MANUFACTURER")
        {
            AddDerived(derived, value.c_str(), { "ro.product.manufacturer", "ro.product.system.manufacturer",
                                                 "ro.product.vendor.manufacturer", "ro.product.odm.manufacturer" });
            continue;
        }
        if (key == "MODEL")
        {
            AddDerived(derived, value.c_str(), { "ro.product.model", "ro.product.system.model",
                                                 "ro.product.vendor.model", "ro.product.odm.model" });
            continue;
        }
        if (key == "BRAND")
        {
            AddDerived(derived, value.c_str(), { "ro.product.brand", "ro.product.system.brand",
                                                 "ro.product.vendor.brand", "ro.product.odm.brand" });
            continue;
        }
        if (key == "PRODUCT")
        {
            AddDerived(derived, value.c_str(), { "ro.product.name", "ro.product.system.name",
                                                 "ro.product.vendor.name", "ro.product.odm.name" });
            continue;
        }
        if (key == "DEVICE")
        {
            AddDerived(derived, value.c_str(), { "ro.product.device", "ro.product.system.device",
                                                 "ro.product.vendor.device", "ro.product.odm.device" });
            continue;
        }
        if (key == "FINGERPRINT")
        {
            AddDerived(derived, value.c_str(), { "ro.build.fingerprint", "ro.system.build.fingerprint",
                                                 "ro.vendor.build.fingerprint", "ro.odm.build.fingerprint",
                                                 "ro.bootimage.build.fingerprint", "ro.product.build.fingerprint",
                                                 "ro.system_ext.build.fingerprint" });
            continue;
        }
        if (key == "ID")
        {
            AddDerived(derived, value.c_str(), { "ro.build.id", "ro.system.build.id" });
            continue;
        }
        if (key == "RELEASE")
        {
            hasReleaseField = true;
            releaseFieldValue = value;
            AddDerived(derived, value.c_str(), { "ro.build.version.release", "ro.build.version.release_or_codename" });
            continue;
        }
        if (key == "INCREMENTAL")
        {
            AddDerived(derived, value.c_str(), { "ro.build.version.incremental" });
            continue;
        }
        if (key == "SECURITY_PATCH")
        {
            if (securityPatchOut && !value.empty()) *securityPatchOut = value;
            AddDerived(derived, value.c_str(), { "ro.build.version.security_patch", "ro.vendor.build.security_patch",
                                                 "ro.boot.security_patch" });
            continue;
        }
        if (key == "DEVICE_INITIAL_SDK_INT")
        {
            AddDerived(derived, value.c_str(), { "ro.product.first_api_level", "ro.board.first_api_level" });
            continue;
        }

        if (key.size() >= 2 && key[0] == '*' && key[1] == '.')
        {
            SetOrUpdateOverride(wildcards, key, value);
            continue;
        }

        if (IsDirectPropertyKey(key))
        {
            SetOrUpdateOverride(direct, key, value);
            continue;
        }
    }

    const bool releaseFieldNumeric = !hasReleaseField || IsNumericRelease(releaseFieldValue);

    auto directAllowed = [&](const PropArea::Override& entry) -> bool
    {
        switch (mode)
        {
            case PifMode::Full:
                return true;
            case PifMode::Minimal:
                return IsMinimalPifProperty(entry.name);
            case PifMode::SamsungSafe:
                if (IsSamsungSafePifProperty(entry.name)) return true;
                if (IsReleaseProperty(entry.name)) return IsNumericRelease(entry.value);
                return false;
            case PifMode::NumericPif:
                if (IsReleaseProperty(entry.name))
                {
                    return releaseFieldNumeric && IsNumericRelease(entry.value);
                }
                return true;
        }
        return false;
    };

    auto derivedAllowed = [&](const PropArea::Override& entry) -> bool
    {
        switch (mode)
        {
            case PifMode::Full:
                return true;
            case PifMode::Minimal:
                return IsMinimalPifProperty(entry.name);
            case PifMode::SamsungSafe:
                if (IsSamsungSafePifProperty(entry.name)) return true;
                if (IsReleaseProperty(entry.name)) return IsNumericRelease(entry.value);
                return false;
            case PifMode::NumericPif:
                if (IsReleaseProperty(entry.name))
                {
                    return releaseFieldNumeric && IsNumericRelease(entry.value);
                }
                return true;
        }
        return false;
    };

    auto wildcardAllowed = [&](const PropArea::Override& entry) -> bool
    {
        switch (mode)
        {
            case PifMode::Full:
            case PifMode::NumericPif:
                return true;
            case PifMode::Minimal:
            case PifMode::SamsungSafe:
                return IsSecurityPatchWildcard(entry.name);
        }
        return false;
    };

    std::vector<PropArea::Override> allowedDirect;
    for (const PropArea::Override& entry : direct)
    {
        if (directAllowed(entry)) allowedDirect.push_back(entry);
    }

    // Explicit direct ro.*/persist.*/sys.*/vendor.* lines take precedence over
    // any derived mapping. Apply wildcards before direct exact entries so an
    // explicit property line wins over both derived and wildcard mappings.
    for (const PropArea::Override& entry : derived)
    {
        if (!derivedAllowed(entry)) continue;
        bool overridden = false;
        for (const PropArea::Override& explicitEntry : allowedDirect)
        {
            if (explicitEntry.name == entry.name)
            {
                overridden = true;
                break;
            }
        }
        if (!overridden) outOverrides.push_back(entry);
    }

    for (const PropArea::Override& entry : wildcards)
    {
        if (wildcardAllowed(entry)) outOverrides.push_back(entry);
    }

    for (const PropArea::Override& entry : allowedDirect)
    {
        outOverrides.push_back(entry);
    }

    return true;
}

PropArea::GuestReadResult PropArea::ReadGuestRam(const char* name)
{
    std::lock_guard<std::mutex> lock(gAreaCacheMutex);
    return ReadGuestRamLocked(name);
}

bool PropArea::ReadGuestRam(const char* name, std::string& outValue, Types::U32* areasScanned)
{
    std::lock_guard<std::mutex> lock(gAreaCacheMutex);
    const GuestReadResult result = ReadGuestRamLocked(name);
    if (areasScanned) *areasScanned = result.areasScanned;
    if (!result.found) return false;
    outValue = result.value;
    return true;
}

bool PropArea::ReadGuestRam(const char* name, std::string& outValue, Types::U32& areasScanned)
{
    return ReadGuestRam(name, outValue, &areasScanned);
}

PropArea::GuestListResult PropArea::ListGuestRam(const char* prefix, Types::U32 limit)
{
    std::lock_guard<std::mutex> lock(gAreaCacheMutex);
    return ListGuestRamLocked(prefix, limit);
}

bool PropArea::ListGuestRam(const char* prefix, std::vector<PropArea::Override>& outProperties,
                            Types::U32* areasScanned, Types::U32 limit)
{
    const GuestListResult result = ListGuestRam(prefix, limit);
    if (areasScanned) *areasScanned = result.areasScanned;
    outProperties = result.properties;
    return result.areasScanned != 0;
}

bool PropArea::ListGuestRam(const char* prefix, std::vector<PropArea::Override>& outProperties,
                            Types::U32& areasScanned, Types::U32 limit)
{
    return ListGuestRam(prefix, outProperties, &areasScanned, limit);
}

void PropArea::InvalidateCache()
{
    std::lock_guard<std::mutex> lock(gAreaCacheMutex);
    InvalidateAreaCacheLocked();
}

PropArea::GuestPatchResult PropArea::PatchGuestRam(const std::vector<PropArea::Override>& overrides)
{
    std::lock_guard<std::mutex> lock(gAreaCacheMutex);

    GuestPatchResult result;
    const std::vector<BankInfo> banks = ListBanks();
    if (banks.empty())
    {
        InvalidateAreaCacheLocked();
        for (const PropArea::Override& entry : overrides) result.notFound.push_back(entry.name);
        return result;
    }

    std::vector<LoadedArea> areas;
    if (!AcquireAreasLocked(banks, areas, result.areasScanned))
    {
        InvalidateAreaCacheLocked();
        for (const PropArea::Override& entry : overrides) result.notFound.push_back(entry.name);
        return result;
    }

    struct OverrideState
    {
        bool found = false;
        bool patched = false;
        Types::U32 properties = 0;
        std::vector<Types::U32> touchedAreas;
    };

    std::vector<OverrideState> states(overrides.size());

    for (size_t overrideIndex = 0; overrideIndex < overrides.size(); ++overrideIndex)
    {
        const PropArea::Override& entry = overrides[overrideIndex];
        if (entry.name.empty()) continue;

        OverrideState& state = states[overrideIndex];

        if (entry.name.size() >= 2 && entry.name[0] == '*' && entry.name[1] == '.')
        {
            const std::string suffix = entry.name.substr(1); // includes leading '.'

            for (Types::U32 areaIndex = 0; areaIndex < areas.size(); ++areaIndex)
            {
                LoadedArea& area = areas[areaIndex];
                if (!area.valid) continue;

                const std::vector<std::string>& names = AreaNames(area);
                std::vector<std::string> matching;
                for (const std::string& propertyName : names)
                {
                    if (propertyName.size() <= suffix.size()) continue;
                    if (propertyName.compare(propertyName.size() - suffix.size(), suffix.size(), suffix) != 0) continue;
                    matching.push_back(propertyName);
                }

                for (const std::string& propertyName : matching)
                {
                    state.found = true;
                    if (ApplyOverrideToArea(area, propertyName.c_str(), entry.value.c_str()))
                    {
                        state.patched = true;
                        ++state.properties;
                        if (std::find(state.touchedAreas.begin(), state.touchedAreas.end(), areaIndex) ==
                            state.touchedAreas.end())
                        {
                            state.touchedAreas.push_back(areaIndex);
                        }
                    }
                }
            }
        }
        else
        {
            for (Types::U32 areaIndex = 0; areaIndex < areas.size(); ++areaIndex)
            {
                LoadedArea& area = areas[areaIndex];
                if (!area.valid) continue;

                std::string existing;
                if (!ReadProperty(area.area.data(), AREA_SIZE, entry.name.c_str(), existing)) continue;

                state.found = true;
                if (ApplyOverrideToArea(area, entry.name.c_str(), entry.value.c_str()))
                {
                    state.patched = true;
                    ++state.properties;
                    if (std::find(state.touchedAreas.begin(), state.touchedAreas.end(), areaIndex) ==
                        state.touchedAreas.end())
                    {
                        state.touchedAreas.push_back(areaIndex);
                    }
                }
            }
        }
    }

    std::vector<bool> flushOkay(areas.size(), true);
    bool anyFailed = false;

    for (Types::U32 areaIndex = 0; areaIndex < areas.size(); ++areaIndex)
    {
        LoadedArea& area = areas[areaIndex];
        if (!area.valid || !area.modified) continue;
        if (!FlushArea(area))
        {
            flushOkay[areaIndex] = false;
            anyFailed = true;
        }
    }

    for (size_t overrideIndex = 0; overrideIndex < overrides.size(); ++overrideIndex)
    {
        const PropArea::Override& entry = overrides[overrideIndex];
        OverrideState& state = states[overrideIndex];

        if (anyFailed && state.patched)
        {
            bool allTouchedFailed = !state.touchedAreas.empty();
            for (Types::U32 areaIndex : state.touchedAreas)
            {
                if (flushOkay[areaIndex])
                {
                    allTouchedFailed = false;
                    break;
                }
            }
            if (allTouchedFailed) state.patched = false;
        }

        if (state.patched)
        {
            result.patched.push_back(entry.name);
            result.propertiesPatched += state.properties;
        }
        else if (!state.found)
        {
            result.notFound.push_back(entry.name);
        }
        else
        {
            result.failed.push_back(entry.name);
        }
    }

    if (!result.notFound.empty())
    {
        InvalidateAreaCacheLocked();
    }
    else
    {
        SyncCacheFromLoadedAreasLocked(areas);
    }

    return result;
}

bool PropArea::PatchGuestRam(const char* name, const char* value, Types::U32* areasScanned)
{
    PropArea::Override entry;
    if (name) entry.name = name;
    if (value) entry.value = value;

    std::vector<PropArea::Override> overrides;
    overrides.push_back(entry);

    const GuestPatchResult result = PatchGuestRam(overrides);
    if (areasScanned) *areasScanned = result.areasScanned;

    return result.failed.empty() && result.notFound.empty() && !result.patched.empty();
}

bool PropArea::PatchGuestRam(const char* name, const char* value, Types::U32& areasScanned)
{
    return PatchGuestRam(name, value, &areasScanned);
}

bool PropArea::GuestHasPropertyAreas(Types::U32* areasScanned)
{
    std::lock_guard<std::mutex> lock(gAreaCacheMutex);
    const std::vector<BankInfo> banks = ListBanks();
    if (banks.empty())
    {
        InvalidateAreaCacheLocked();
        return false;
    }

    std::vector<LoadedArea> areas;
    Types::U32 scanned = 0;
    if (!AcquireAreasLocked(banks, areas, scanned))
    {
        if (areasScanned) *areasScanned = scanned;
        return false;
    }
    if (areasScanned) *areasScanned = scanned;
    return !areas.empty();
}
