#pragma once

#include "Machine.hpp"

#include <string>

namespace Hvf
{
    bool Available();
    Types::U64 VirtualCounter();
    Types::U64 DistributorBase();
    Types::U64 RedistributorBase();
    bool PatchDeviceTree(void* bytes, Types::U64 length);
    Types::Status Initialise(Types::U32 coreCount);
    void Shutdown();
    void RequestStop();
    Machine::RunResult Run(Types::U64 instructionBudget, Machine::SliceHook hook, void* context);
    void RegisterSnapshot();
    bool RequestSnapshot(const char* path, bool pagesOnly = false);
    bool UnmapRam();
    bool RemapRam();
    bool RequestRewind(const char* path);
    bool RewindAndWait(const char* path, Types::U64& elapsedMs, char* errorOut, Types::U64 errorCap);
    void SetLastSnapshotPath(const char* path);
    const char* LastSnapshotPath();
    Types::U64 LastRewindMs();
    // Stops an idle guest and its counter until ThawGuest(). From any thread but a vCPU's or the one in Run(). False when it could not be done in
    // `timeoutMs`; the guest then runs on. A snapshot or rewind request thaws the guest. No backend here can do this yet.
#ifdef __linux__
    bool FreezeGuest(Types::U32 timeoutMs = 1000);
    bool ThawGuest();
    bool GuestFrozen();
#else
    inline bool FreezeGuest(Types::U32 = 1000) { return false; }
    inline bool ThawGuest() { return false; }
    inline bool GuestFrozen() { return false; }
#endif
    const char* LastError();
    void StatsLine(std::string& out);
}
