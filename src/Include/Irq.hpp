#pragma once

#include "Types.hpp"

namespace Irq
{
    using Line = Types::U32;

    static constexpr Line INVALID_LINE = 0;
    static constexpr Types::U32 SHARED_CORE = ~Types::U32(0);

    using Sink = void (*)(void* context, Types::U32 coreIndex, Types::U32 interruptId, bool level);
    using Verify = void (*)(void* context, Types::U32 interruptId);

    Types::Status Initialise();
    void Shutdown();

    Types::Status SetSink(Sink sink, void* context);

    // Re-checks every shared line whose cached level is high. The callback runs
    // under the same serialisation as Sink notifications so a level cannot be
    // changed concurrently, and can repair a level assertion the backend lost.
    void ReconcileLevels(Verify verify, void* context);

    Line Allocate(Types::U32 interruptId, const char* name);
    Line AllocatePrivate(Types::U32 coreIndex, Types::U32 interruptId, const char* name);

    void SetLevel(Line line, bool level);
    void Pulse(Line line);

    bool CurrentLevel(Line line);
    Types::U32 InterruptIdOf(Line line);
    Types::U32 CoreIndexOf(Line line);

    Types::U32 LineCount();

    // Lines allocated from here on belong to devices that older snapshots do not have. Call it once, after all lines that they do have.
    void BeginNewerLines();

    struct SavedLine
    {
        Types::U32 interruptId;
        Types::U32 coreIndex;
        Types::U32 level;
        Types::U32 reserved;
    };

    bool SaveState(SavedLine* destination, Types::U32 capacity);
    // Takes all lines, or all but the newer ones, which are then low. Every saved line has to be the one at its place here.
    bool RestoreState(const SavedLine* source, Types::U32 count);
}
