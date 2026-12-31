#pragma once

#include "Types.hpp"

namespace Memory
{
    struct Config
    {
        Types::U64 ramBase;
        Types::U64 ramSize;
    };

    Config DefaultConfig();

    Types::Status Initialise(const Config& config);
    void Shutdown();

    bool IsRam(Types::GuestPhys address);

    Types::HostPtr HostPointer(Types::GuestPhys address);

    Types::U64 ReadPhys(Types::GuestPhys address, Types::AccessSize size, Types::Status& status);
    void WritePhys(Types::GuestPhys address, Types::U64 value, Types::AccessSize size, Types::Status& status);

    Types::Status ReadBlock(Types::GuestPhys address, void* destination, Types::U64 length);
    Types::Status WriteBlock(Types::GuestPhys address, const void* source, Types::U64 length);
    void SetWriteWatch(Types::GuestPhys address);

    Types::Status LoadImage(const char* path, Types::GuestPhys address);

    static constexpr Types::U32 MAX_BANKS = 9;

    Types::Status AddBank(Types::U64 base, Types::U64 size);
    Types::Status DiscardBank(Types::U64 base);
    Types::Status MapBankFromFile(Types::U32 index, int fd, Types::U64 fileOffset, Types::U64 size, const char* backingPath = nullptr);

    // What the MapBankFromFile() calls since BeginRestore() did. A bank that already shows the same file is a rewind.
    struct RestoreReport
    {
        Types::U64 pagesPrivate;   // pages the guest or a device had written, before the rewind
        Types::U64 pagesCopied;    // changed since the last rewind: got the file's contents back in place
        Types::U64 pagesUnchanged; // still equal to the file
        Types::U64 pagesDropped;   // of those, given back to the file (and swapped pages, which are always given back)
        Types::U64 bytesRead;      // originals that were not in the page cache
        Types::U64 scanNanos;
        Types::U64 copyNanos;
        Types::U64 readNanos;
        Types::U64 dropNanos;
        Types::U32 banksMapped;    // mapped anew: a first restore
        Types::U32 banksCopied;
        Types::U32 banksRemapped;  // a rewind that mapped the file again

        const char* Path() const;
    };

    // The caller has stopped everything that writes to guest RAM. Environment:
    //   DM2Q_REWIND_DROP_PAGES  how many unchanged pages a rewind may give back (default 8192, about 20 ms)
    //   DM2Q_REWIND_PATH        "copy" or "remap" instead of the cheaper one
    void BeginRestore();
    const RestoreReport& LastRestore();

    // A bank mapped from a file reads each page from the disk when it is first used. Prefault() does that now, so that the caller can do it
    // before it takes a lock. It remembers the pages, and costs little for those it has seen. Addresses outside RAM are ignored.
    bool NeedsPrefault();
    void Prefault(Types::GuestPhys address, Types::U64 length);
    // The host may have reclaimed pages.
    void ForgetPrefaulted();

    bool BankBacking(Types::U32 index, int& fd, Types::U64& fileOffset);
    const char* BankBackingPath(Types::U32 index);
    Types::U32 BankCount();
    bool BankAt(Types::U32 index, Types::U64& base, Types::U64& size);

    Types::HostPtr ResolveHost(Types::GuestPhys address, Types::U64 length);
}
