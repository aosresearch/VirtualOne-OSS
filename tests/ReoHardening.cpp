#include "../src/WlanDp.cpp"
#include <cassert>

using Types::U32;
static U32 reads, head, sizeWords, stride;
static bool fail;

bool Log::IsEnabled(Category, Level) { return false; }
void Log::Emit(Category, Level, const char*, ...) {}
Types::Status Memory::ReadBlock(Types::GuestPhys, void*, Types::U64)
{
    ++reads;
    return fail ? Types::Status::Fault : Types::Status::Ok;
}
Types::Status Memory::WriteBlock(Types::GuestPhys, const void*, Types::U64) { return Types::Status::Ok; }

int main()
{
    gRuntime.read = [](void*, U32 address) -> U32 {
        if (address == REO_CMD_R0 + BASE_LSB) return 4096;
        if (address == REO_CMD_R0 + BASE_MSB) return sizeWords << 8;
        if (address == REO_CMD_R0 + RING_ID) return stride;
        if (address == REO_CMD_R2 + R2_HEAD) return head;
        return 0;
    };
    stride = 2;
    head = 6;
    for (U32 invalid : { 0u, 1u, 7u, 6u })
    {
        sizeWords = invalid;
        ServiceReoCommands();
    }
    sizeWords = 1024;
    head = 3;
    ServiceReoCommands();
    head = 600;
    gState.reoCommandTail = 1;
    ServiceReoCommands();
    assert(reads == 0);
    gState.reoCommandTail = 0;
    fail = true;
    ServiceReoCommands();
    assert(reads == 256 && gState.reoCommandTail == 512);
    fail = false;
    ServiceReoCommands();
    assert(reads == 300 && gState.reoCommandTail == head && gState.stats.reoCommands == 44);
}
