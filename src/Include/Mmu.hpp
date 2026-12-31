#pragma once

#include "Types.hpp"
#include "CpuState.hpp"

#include <mutex>

namespace Mmu
{
    static constexpr Types::U32 FAST_SLOTS = 2048;
    static constexpr Types::U32 FAST_SLOT_MASK = FAST_SLOTS - 1;
    static constexpr Types::U32 FAST_KIND_COUNT = 6;
    static constexpr Types::U32 FAST_HASH_SHIFT = 12;
    static constexpr Types::U64 FAST_CONTEXT_STATE_MASK = 0x00FFFF0000000003ull;

    struct FastEntry
    {
        Types::U64 page;
        Types::U64 context;
        Types::U64 hostDelta;
        Types::U64 packed;
    };

    struct FastTable
    {
        Types::U64 coreWords[FAST_KIND_COUNT][Types::NUM_CORES];
        FastEntry entries[FAST_KIND_COUNT][FAST_SLOTS];
    };

    struct TranslationResult
    {
        Types::GuestPhys physicalAddress;
        bool writable;
        bool executable;
        bool device;
        Types::U8 memoryAttributes;
        bool global;
        Types::HostPtr host;
    };

    struct FaultInfo
    {
        Types::GuestVirt address;
        Types::U32 faultStatusCode;
        Types::AccessType accessType;
        Types::U8 level;
    };

    struct FetchWindow
    {
        Types::U64 page;
        Types::GuestPhys physicalPage;
        const Types::U8* host;
        const Types::U64* leaf;
        const Types::U64* parent;
        Types::U64 leafValue;
        Types::U64 parentValue;
        bool valid;
    };

    // One page as generated code can use it: a host pointer (or, for fetches, the physical page) that stays valid while
    // both guarded descriptors keep their values.
    struct InlineLine
    {
        Types::U64 tag;
        Types::U64 target;
        const Types::U64* leaf;
        Types::U64 leafValue;
        const Types::U64* parent;
        Types::U64 parentValue;
        Types::U64 unused[2];
    };

    static constexpr Types::U8 REGIME_LEGACY = 0;
    static constexpr Types::U8 REGIME_TWO_RANGES = 1;
    static constexpr Types::U8 REGIME_SINGLE_RANGE = 2;

    struct Context
    {
        Types::U64 ttbr0;
        Types::U64 ttbr1;
        Types::U64 tcr;
        Types::U64 mair;
        Types::U64 sctlr;
        Types::U16 asid;
        bool enabled;
        Types::U8 regime;
        bool secure;
    };

    Types::Status Initialise();
    void Shutdown();

    void SetValidatedCaching(bool enabled);
    bool ValidatedCaching();
    void SetThreadDeviceLock(std::mutex* deviceLock);
    bool ThreadAccessSecure();
    void PrepareThread();

    bool OpenFetchWindow(CpuState::Core& core, Types::GuestVirt address, FetchWindow& window, FaultInfo& fault);

    // Fill everything but the tag, after an access to the page succeeded. False if accesses must keep taking the slow path.
    bool FillInlineLine(const CpuState::Core& core, Types::GuestVirt address, Types::AccessType accessType, InlineLine& line);
    bool FillInlineLine(const FetchWindow& window, InlineLine& line);

    // The caller applies every TLBI of every core to this thread, so a change of tables alone need not drop anything.
    void SetExactInvalidation(bool enabled);
    // True when this thread may hold a translation from a block descriptor that covers the address. One TLBI by address
    // ends all of the block, not just the page.
    bool MayHoldBlock(Types::GuestVirt address);

    void SetContext(Types::U32 coreIndex, const Context& context);
    const Context& GetContext(Types::U32 coreIndex);

    Types::Status Translate(CpuState::Core& core, Types::GuestVirt address, Types::AccessType accessType,
        TranslationResult& result, FaultInfo& fault);
    Types::Status TranslateCoherent(CpuState::Core& core, Types::GuestVirt address, Types::AccessType accessType,
        TranslationResult& result, FaultInfo& fault);
    void SetMonitorContext(Types::U32 coreIndex, const Context& context);

    Types::U64 Read(CpuState::Core& core, Types::GuestVirt address, Types::AccessSize size, Types::Status& status);
    void Write(CpuState::Core& core, Types::GuestVirt address, Types::U64 value, Types::AccessSize size, Types::Status& status);

    // Host address of a cached, still valid translation covering the whole range, or null.
    Types::U8* CachedHost(const CpuState::Core& core, Types::GuestVirt address, Types::U64 length, Types::AccessType accessType);

    Types::GuestVirt StripTag(Types::GuestVirt address);

    void InvalidateAll();
    void InvalidateAsid(Types::U16 asid);
    void InvalidateVa(Types::GuestVirt address);
    void InvalidateRange(Types::GuestVirt start, Types::U64 length);
    void InvalidateByOperand(Types::U32 crm, Types::U32 op2, Types::U64 operand);

    bool IsRangeMaintenance(Types::U32 crm);
    Types::GuestVirt AddressFromOperand(Types::U64 operand);
    Types::GuestVirt AddressFromRangeOperand(Types::U64 operand);
    Types::U64 PageCountFromRangeOperand(Types::U64 operand);

    const FaultInfo& LastFault(Types::U32 coreIndex);

    Types::Status TranslateUnprivileged(CpuState::Core& core, Types::GuestVirt address, Types::AccessType accessType,
        TranslationResult& result, FaultInfo& fault);

    Types::U64 ReadUnprivileged(CpuState::Core& core, Types::GuestVirt address, Types::AccessSize size, Types::Status& status);
    void WriteUnprivileged(CpuState::Core& core, Types::GuestVirt address, Types::U64 value, Types::AccessSize size, Types::Status& status);
}
