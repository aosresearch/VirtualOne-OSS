#pragma once

#include "Types.hpp"

// Decides whether the GPU may still write to guest RAM. The guest hands a page back to its kernel after it cleared the page table entry
// and invalidated the GPU's TLB, or after it reset the GPU, so both return only once every write that began before them has finished.
namespace GpuWriteGate
{
    // Surrounds one copy to guest RAM, from the check that it may go there to its last byte. Scopes do not nest. The guest's cores wait for
    // them with the device lock held, so keep them to a page and never wait for a device or another GPU thread inside one.
    class Scope
    {
    public:
        Scope();
        ~Scope();

        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
    };

    // Changes with every TLB invalidation. A translation made under an older number has to be made again.
    Types::U64 Translations();
    void InvalidateTranslations();

    // Changes with every GPU reset, and is never 0. Submissions queued under an older number are cancelled.
    Types::U64 Submissions();
    void CancelSubmissions();
}
