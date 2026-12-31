#include "JitMemory.hpp"

#include <sys/mman.h>

// Linux has no per-thread MAP_JIT write toggle. BeginWrite/EndWrite carry no region, so the mapping stays
// RWX (the same page permissions the macOS build requests). x86-64 keeps its instruction cache coherent by itself, so
// EndWrite only stops the compiler from moving the stores past it.
bool JitMemory::Create(JitMemory::Region& region, Types::U64 bytes)
{
    region.base = nullptr;
    region.bytes = 0;
    region.used = 0;

    void* mapping = mmap(nullptr, bytes, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

    if (mapping == MAP_FAILED) return false;

    region.base = static_cast<Types::U8*>(mapping);
    region.bytes = bytes;

    return true;
}

void JitMemory::Destroy(JitMemory::Region& region)
{
    if (region.base != nullptr) munmap(region.base, region.bytes);

    region.base = nullptr;
    region.bytes = 0;
    region.used = 0;
}

void JitMemory::BeginWrite()
{
}

void JitMemory::EndWrite(void* start, Types::U64 bytes)
{
    if (bytes == 0) return;

    char* begin = static_cast<char*>(start);
    __builtin___clear_cache(begin, begin + bytes);
}
