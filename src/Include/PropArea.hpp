#pragma once

#include "Types.hpp"

#include <string>
#include <vector>

namespace PropArea
{
    static constexpr Types::U32 AREA_SIZE = 128u * 1024u;
    static constexpr Types::U32 HEADER_SIZE = 128u;
    static constexpr Types::U32 DATA_SIZE = AREA_SIZE - HEADER_SIZE;
    static constexpr Types::U32 PROPERTY_VALUE_MAX = 92u;
    static constexpr Types::U32 PROP_AREA_MAGIC = 0x504f5250u;
    static constexpr Types::U32 PROP_AREA_VERSION = 0xfc6ed0abu;

    struct Override
    {
        std::string name;
        std::string value;
    };

    struct GuestReadResult
    {
        bool found = false;
        std::string value;
        Types::U32 areasScanned = 0;
    };

    struct GuestPatchResult
    {
        std::vector<std::string> patched;
        std::vector<std::string> notFound;
        std::vector<std::string> failed;
        Types::U32 areasScanned = 0;
        Types::U32 propertiesPatched = 0;
    };

    struct GuestListResult
    {
        std::vector<Override> properties;
        Types::U32 areasScanned = 0;
    };

    enum class PifMode
    {
        Full,
        Minimal,
        SamsungSafe,
        NumericPif,
    };

    bool ParsePifMode(const char* text, PifMode& out);
    const char* PifModeName(PifMode mode);

    bool IsValidHeader(const Types::U8* area, Types::U64 areaBytes);

    bool ReadProperty(const Types::U8* area, Types::U64 areaBytes, const char* name, std::string& outValue);

    bool WriteProperty(Types::U8* area, Types::U64 areaBytes, const char* name, const char* value,
                       std::string* previousOut = nullptr);

    bool ListProperties(const Types::U8* area, Types::U64 areaBytes, std::vector<Override>& outProperties);

    bool ParsePifPropFile(const char* path, std::vector<Override>& outOverrides,
                          std::string* securityPatchOut = nullptr, PifMode mode = PifMode::Full);

    bool ParseSecurityPatch(const char* date, Types::U32& osPatch, Types::U32& fullPatch);

    void InvalidateCache();

    GuestReadResult ReadGuestRam(const char* name);
    bool ReadGuestRam(const char* name, std::string& outValue, Types::U32* areasScanned = nullptr);
    bool ReadGuestRam(const char* name, std::string& outValue, Types::U32& areasScanned);

    GuestListResult ListGuestRam(const char* prefix, Types::U32 limit = 512u);
    bool ListGuestRam(const char* prefix, std::vector<Override>& outProperties,
                      Types::U32* areasScanned = nullptr, Types::U32 limit = 512u);
    bool ListGuestRam(const char* prefix, std::vector<Override>& outProperties,
                      Types::U32& areasScanned, Types::U32 limit = 512u);

    GuestPatchResult PatchGuestRam(const std::vector<Override>& overrides);
    bool PatchGuestRam(const char* name, const char* value, Types::U32* areasScanned = nullptr);
    bool PatchGuestRam(const char* name, const char* value, Types::U32& areasScanned);

    bool GuestHasPropertyAreas(Types::U32* areasScanned = nullptr);
}
