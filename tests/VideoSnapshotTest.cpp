// Saving the video engine must not touch guest RAM or the interrupt line: Snapshot::Save has written both by then. A reply that the decoder
// has ready before the save goes out with Video::Poll(), a later one stays queued until the guest runs again.
#include "Irq.hpp"
#include "IrisCodec.hpp"
#include "Memory.hpp"
#include "Mmio.hpp"
#include "SocMap.hpp"
#include "Video.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

using Types::U32;
using Types::U64;

static constexpr U64 RAM = 0x80000000ull, RAM_BYTES = 0x100000ull, TABLE = RAM + 0x1000ull, PAYLOAD = RAM + 0x10000ull;
static constexpr U32 QUEUE_WORDS = 1024u, SESSION = 7u;

static void Check(bool condition, const char* what)
{
    if (condition) return;
    std::printf("FAIL %s\n", what);
    std::fflush(stdout);
    std::_Exit(1); // the codec's worker still runs
}

static void Write(U64 address, U32 value)
{
    Types::Status status = Types::Status::Ok;
    Mmio::Write(address, value, Types::AccessSize::Word, status);
    Check(Types::IsOk(status), "register write");
}

static U32* Words(U64 address) { return reinterpret_cast<U32*>(Memory::HostPointer(address)); }
static U32* Header(U32 queue) { return Words(TABLE + Video::QUEUE_TABLE_HEADER_BYTES + queue * Video::QUEUE_HEADER_BYTES); }
static U64 Payload(U32 queue) { return PAYLOAD + queue * QUEUE_WORDS * 4ull; }

// The guest opens a decoder session. The codec's worker answers.
static void Open(U32 packetId)
{
    U32* header = Header(Video::QUEUE_CMD);
    U32 command[Video::HFI_HEADER_WORDS + Video::HFI_PACKET_WORDS + 1] = {};
    command[Video::HFI_HEADER_WORD_SIZE] = sizeof(command);
    command[Video::HFI_HEADER_WORD_NUM_PACKETS] = 1u;
    U32* packet = command + Video::HFI_HEADER_WORDS;
    packet[Video::HFI_PACKET_WORD_SIZE] = sizeof(command) - Video::HFI_HEADER_WORDS * 4u;
    packet[Video::HFI_PACKET_WORD_TYPE] = Video::HFI_CMD_OPEN;
    packet[Video::HFI_PACKET_WORD_PACKET_ID] = packetId;
    packet[Video::HFI_PACKET_WORDS] = SESSION;

    std::memcpy(Words(Payload(Video::QUEUE_CMD)) + header[Video::QHDR_WORD_WRITE_IDX], command, sizeof(command));
    header[Video::QHDR_WORD_WRITE_IDX] += sizeof(command) / 4u;
    Write(SocMap::IRIS3_BASE + Video::CPU_IC_SOFTINT, Video::SOFTINT_H2A);
}

static std::vector<U32> Ram()
{
    return std::vector<U32>(Words(RAM), Words(RAM) + RAM_BYTES / 4u);
}

int main()
{
    Check(Types::IsOk(Memory::Initialise({ RAM, RAM_BYTES })) && Types::IsOk(Mmio::Initialise()) && Types::IsOk(Irq::Initialise()), "setup");
    Check(Types::IsOk(Video::RegisterAll()) && Types::IsOk(Mmio::Freeze()), "the engine registers");
    const Irq::Line line = Video::InterruptLine();

    Words(TABLE)[Video::QTBL_WORD_QHDR0_OFFSET] = Video::QUEUE_TABLE_HEADER_BYTES;
    Words(TABLE)[Video::QTBL_WORD_QHDR_SIZE] = Video::QUEUE_HEADER_BYTES;
    for (U32 queue = 0; queue < Video::QUEUE_COUNT; ++queue)
    {
        Header(queue)[Video::QHDR_WORD_START_ADDR] = static_cast<U32>(Payload(queue));
        Header(queue)[Video::QHDR_WORD_Q_SIZE] = QUEUE_WORDS;
    }
    Write(SocMap::IRIS3_BASE + Video::CPU_CS_QTBL_ADDR, static_cast<U32>(TABLE));
    Write(SocMap::IRIS3_BASE + Video::CPU_CS_H2XSOFTINTEN, 1u);
    Video::StartWorker([] {});

    // Ready before the save: in RAM and on the line, as the platform's TakeSnapshot does it.
    Open(1u);
    IrisCodec::Drain();
    Video::Poll();
    const U32 posted = Video::MessagesPosted();
    Check(posted != 0 && Irq::CurrentLevel(line), "Poll posts a reply that is ready and raises the line");
    Write(SocMap::IRIS3_BASE + Video::CPU_CS_A2HSOFTINTCLR, 1u);
    Check(!Irq::CurrentLevel(line), "the guest clears the line");

    // Ready between the interrupt lines and the video engine. The doorbell itself may post the reply if the worker is fast.
    U32 late = 0;
    for (U32 attempt = 0; attempt < 100 && late == 0; ++attempt)
    {
        const U32 before = Video::MessagesPosted();
        Open(2u + attempt);
        IrisCodec::Drain();
        if (Video::MessagesPosted() == before) late = 2u + attempt;
        else Write(SocMap::IRIS3_BASE + Video::CPU_CS_A2HSOFTINTCLR, 1u);
        if (Header(Video::QUEUE_CMD)[Video::QHDR_WORD_READ_IDX] > QUEUE_WORDS / 2u)
            for (const U32 queue : { Video::QUEUE_CMD, Video::QUEUE_MSG })
                Header(queue)[Video::QHDR_WORD_READ_IDX] = Header(queue)[Video::QHDR_WORD_WRITE_IDX] = 0u;
    }
    Check(late != 0, "a reply is waiting");

    std::vector<Irq::SavedLine> lines(Irq::LineCount());
    Check(Irq::SaveState(lines.data(), Irq::LineCount()), "the lines are saved");
    const std::vector<U32> ram = Ram();
    const auto saved = std::make_unique<Video::SavedState>();
    Video::SaveState(*saved);
    Check(ram == Ram(), "saving the engine leaves guest RAM alone");
    Check(!Irq::CurrentLevel(line) && saved->iris.interruptAsserted == 0u, "and the interrupt line");

    // The live phone goes on and gets the reply.
    Video::Poll();
    const U32 end = Header(Video::QUEUE_MSG)[Video::QHDR_WORD_WRITE_IDX];
    Check(ram != Ram() && Irq::CurrentLevel(line), "the reply is posted after the save");
    Check(Words(Payload(Video::QUEUE_MSG))[end - Video::HFI_PACKET_WORDS + Video::HFI_PACKET_WORD_PACKET_ID] == late, "and it is the one");

    Check(Irq::RestoreState(lines.data(), static_cast<U32>(lines.size())) && Video::RestoreState(*saved), "the snapshot is not refused");

    Video::StopWorker();
    Video::Shutdown();
    std::printf("PASS video snapshot\n");
    return 0;
}
