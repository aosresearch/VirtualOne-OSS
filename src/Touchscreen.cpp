#include "Touchscreen.hpp"

#include "FrameStats.hpp"
#include "Gic.hpp"
#include "Irq.hpp"
#include "Log.hpp"
#include "Memory.hpp"
#include "Pdc.hpp"
#include "Mmio.hpp"
#include "SocMap.hpp"
#include "Tlmm.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <deque>
#include <mutex>

static Touchscreen::SavedState state;
static Irq::Line interruptLine;
static bool initialised;
static std::mutex inputMutex;
static std::atomic<void (*)()> wakeHandler{nullptr};

struct Contact
{
    Types::U32 x;
    Types::U32 y;
    bool down;
};

static std::deque<Contact> contacts;
static Types::U32 touchSequence = 0;
static Types::U64 lastEmitNanos = 0;
static Types::U64 activeTouchStartNanos = 0;
static Types::U32 activeTouchSamples = 0;
static Types::U32 synthMovesEmitted = 0;
static constexpr Types::U32 COMMAND_DONE = 1u;
static constexpr Types::U32 RX_LAST = 1u << 27u;
static constexpr Types::U32 TX_WATERMARK = 1u << 30u;
static constexpr Types::U64 MIN_REPORT_INTERVAL_NANOS = 14000000ull;
static constexpr Types::U64 MIN_TOUCH_DURATION_NANOS = 60000000ull;
static constexpr Types::U32 MIN_PRE_RELEASE_SAMPLES = 4u; // DOWN + 3 MOVEs + UP >= 5 events
static constexpr Types::U32 MAX_SYNTH_MOVES = 8u;
static constexpr std::size_t MAX_QUEUED_CONTACTS = 128u;


static Types::U32 TouchHash(Types::U32 x, Types::U32 y, Types::U32 sequence)
{
    Types::U32 hash = (x * 0x9E3779B1u) ^ (y * 0x85EBCA77u) ^ (sequence * 0xC2B2AE3Du);
    hash ^= hash >> 16u;
    hash *= 0x7FEB352Du;
    hash ^= hash >> 15u;
    hash *= 0x846CA68Bu;
    hash ^= hash >> 16u;
    return hash;
}

static void UpdateInterrupt()
{
    const bool pending = (state.regs[0x610 / 4] & state.regs[0x614 / 4]) != 0u
        || (state.regs[0xC40 / 4] & state.regs[0xC48 / 4]) != 0u
        || (state.regs[0xD40 / 4] & state.regs[0xD48 / 4]) != 0u;
    Irq::SetLevel(interruptLine, pending);

    // Level triggered.
    const bool idle = state.eventCount == 0u;
    Tlmm::SetInput(Touchscreen::IRQ_GPIO, idle);
    Pdc::SetInput(Touchscreen::IRQ_PDC_PIN, idle);
}

static void QueueEvent(const Types::U8* event)
{
    if (state.eventCount == Touchscreen::EVENT_CAPACITY) return;

    const auto index = (state.eventHead + state.eventCount) % Touchscreen::EVENT_CAPACITY;
    std::memcpy(state.events[index], event, Touchscreen::EVENT_BYTES);
    ++state.eventCount;
}

static Types::U64 TouchNowNanos()
{
    return static_cast<Types::U64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
}

static void ResetPacing()
{
    lastEmitNanos = 0;
    activeTouchStartNanos = 0;
    activeTouchSamples = 0;
    synthMovesEmitted = 0;
}

static void EnqueueTouchEvent(Types::U8 action, Types::U32 x, Types::U32 y)
{
    const Types::U32 cx = std::min(x, 4095u);
    const Types::U32 cy = std::min(y, 4095u);
    const Types::U32 jitter = TouchHash(cx, cy, ++touchSequence);
    Types::U32 major = 10u;
    Types::U32 minor = 8u;
    Types::U32 pressure = 0u;

    if (action == 1u)
    {
        major = 11u + (jitter % 3u);
        minor = 8u + ((jitter >> 4u) % 3u);
        pressure = 36u + ((jitter >> 8u) % 10u);
    }
    else if (action == 2u)
    {
        major = 12u + (jitter % 4u);
        minor = 8u + ((jitter >> 4u) % 4u);
        pressure = 44u + ((jitter >> 8u) % 15u);
    }
    else
    {
        major = 10u + (jitter % 3u);
        minor = 7u + ((jitter >> 4u) % 3u);
        pressure = 0u;
    }

    if (minor >= major) minor = major > 1u ? major - 1u : 1u;

    Types::U8 event[Touchscreen::EVENT_BYTES] = {};
    event[0] = (action << 6u) | (1u << 2u);
    event[1] = cx >> 4u;
    event[2] = cy >> 4u;
    event[3] = ((cx & 15u) << 4u) | (cy & 15u);
    event[4] = static_cast<Types::U8>(major);
    event[5] = static_cast<Types::U8>(minor);
    event[6] = static_cast<Types::U8>(pressure);
    QueueEvent(event);
}

static void ReadEvents(Types::U8* destination, Types::U32 bytes)
{
    while (bytes >= Touchscreen::EVENT_BYTES && state.eventCount)
    {
        std::memcpy(destination, state.events[state.eventHead], Touchscreen::EVENT_BYTES);
        state.eventHead = (state.eventHead + 1u) % Touchscreen::EVENT_CAPACITY;
        --state.eventCount;
        destination[7] = (destination[7] & 0xE0u) | std::min(state.eventCount, 31u);
        bytes -= Touchscreen::EVENT_BYTES;
        destination += Touchscreen::EVENT_BYTES;
    }
}

static void ReadRegister(Types::U8* destination, Types::U32 bytes)
{
    static constexpr Types::U8 DEVICE_ID[] = { 'S', 'T', 0x36, 0x40, 0x01 };
    static constexpr Types::U8 VERSION[] = { 0x01, 0x34, 0x00, 0x19, 0x19, 0x22, 0x22, 0x07, 0x00 };
    static constexpr Types::U8 PANEL[] = { 0x0F, 0xFF, 0x0F, 0xFF, 0, 0, 0, 0, 32, 18, 0 };
    const Types::U8* value = state.registers[state.selected];
    Types::U32 length = sizeof(state.registers[0]);

    if (state.selected == 0x22) { value = DEVICE_ID; length = sizeof(DEVICE_ID); }
    if (state.selected == 0x23) { value = PANEL; length = sizeof(PANEL); }
    if (state.selected == 0x24) { value = VERSION; length = sizeof(VERSION); }
    if (value) std::memcpy(destination, value, std::min(bytes, length));
}

static void FinishExchange(Types::U32 length, Types::U32 receiveLength)
{
    state.active = false;
    state.regs[0x40 / 4] = 0;
    state.regs[0x610 / 4] &= ~TX_WATERMARK;
    state.regs[0x610 / 4] |= COMMAND_DONE | (receiveLength ? RX_LAST : 0u);
    LOG_DEBUG(Log::Category::Device, "touch: SPI %02x %02x bytes %u rx %u events %u", state.transmit[0], state.transmit[1],
        length, receiveLength, state.eventCount);

    UpdateInterrupt();
}

static void Exchange()
{

    const auto* transmit = state.transmit;
    auto* receive = state.receive;
    const auto length = state.transmitted;
    const auto receiveLength = std::min(state.regs[0x270 / 4], Touchscreen::TRANSFER_BYTES);
    std::memset(receive, 0, receiveLength);
    state.received = 0;
    state.receiveLength = receiveLength;

    if (length && transmit[0] == 0x87 && receiveLength > 2u) ReadEvents(receive + 2u, receiveLength - 2u);
    if (length && transmit[0] == 0xD1 && receiveLength > 4u) ReadRegister(receive + 4u, receiveLength - 4u);
    if (length >= 3u && (transmit[0] == 0xD0 || (transmit[0] == 0xD1 && state.selected == 0xAA)))
    {
        const auto address = (static_cast<Types::U32>(transmit[1]) << 8u) | transmit[2];
        if (address < sizeof(state.sponge))
        {
            if (transmit[0] == 0xD0)
                std::memcpy(state.sponge + address, transmit + 3, std::min<std::size_t>(length - 3u, sizeof(state.sponge) - address));
            else if (receiveLength > 4u)
                std::memcpy(receive + 4, state.sponge + address, std::min<std::size_t>(receiveLength - 4u, sizeof(state.sponge) - address));
        }
    }

    if (length >= 3u && transmit[0] == 0xA7 && receiveLength >= 6u)
    {
        const auto address = (static_cast<Types::U32>(transmit[1]) << 8u) | transmit[2];
        if (address == 0u)
        {
            receive[4] = 0xA5;
            receive[5] = state.frameType;
        }

        if (address == 0x88u || address == 0x8Cu) receive[5] = 1u;
    }

    if (length >= 6u && transmit[0] == 0xFA && transmit[1] == 0x20 && transmit[4] == 0x24 && (transmit[5] & 0x80u))
    {
        state.eventHead = state.eventCount = 0;
        state.pressed = false;
        const Types::U8 ready[Touchscreen::EVENT_BYTES] = { 0x0B, 0x00 };
        QueueEvent(ready);
    }

    if (length >= 2u && transmit[0] == 0xC0)
    {
        state.selected = transmit[1];
        if (length > 2u) std::memcpy(state.registers[state.selected], transmit + 2u, std::min(length - 2u, 32u));
        if (transmit[1] == 0x62) state.eventHead = state.eventCount = 0;
        if (length > 2u || transmit[1] == 0x13 || transmit[1] == 0x62)
        {
            Types::U8 echo[Touchscreen::EVENT_BYTES] = { 0x43, 0x01 };
            std::memcpy(echo + 2, transmit + 1, std::min(length - 1u, 4u));
            QueueEvent(echo);
        }
    }

    if (length >= 2u && (transmit[0] == 0xA0 || transmit[0] == 0xA2 || transmit[0] == 0xA4))
    {
        if (length >= 3u && transmit[0] == 0xA4 && transmit[1] == 0x06) state.frameType = transmit[2];
        Types::U8 echo[Touchscreen::EVENT_BYTES] = { 0x43, 0x01 };
        std::memcpy(echo + 2, transmit, std::min(length, 4u));
        QueueEvent(echo);
    }

    FinishExchange(length, receiveLength);
}

static void TransferDma()
{
    if (!state.active || !(state.regs[0x258 / 4] & 1u)) return;
    const auto length = state.regs[0xC3C / 4];
    const auto receiveLength = state.regs[0x270 / 4];
    if (!length || (receiveLength && !state.regs[0xD3C / 4])) return;

    const auto source = state.regs[0xC30 / 4] | (static_cast<Types::U64>(state.regs[0xC34 / 4]) << 32u);
    const auto destination = state.regs[0xD30 / 4] | (static_cast<Types::U64>(state.regs[0xD34 / 4]) << 32u);
    if (length > Touchscreen::TRANSFER_BYTES || !Types::IsOk(Memory::ReadBlock(source, state.transmit, length)))
    {
        state.regs[0xC40 / 4] |= 4u;
        state.active = false;
        UpdateInterrupt();
        return;
    }

    state.transmitted = length;
    Exchange();
    state.regs[0xC40 / 4] |= 3u;
    state.regs[0xC54 / 4] = length;
    if (receiveLength)
    {
        const bool valid = receiveLength <= state.regs[0xD3C / 4] && receiveLength <= Touchscreen::TRANSFER_BYTES;
        const bool written = valid && Types::IsOk(Memory::WriteBlock(destination, state.receive, receiveLength));
        state.regs[0xD40 / 4] |= written ? 3u : 4u;
        state.regs[0xD54 / 4] = written ? receiveLength : 0u;
    }

    state.receiveLength = state.received = 0;
    state.regs[0x610 / 4] &= ~RX_LAST;
    UpdateInterrupt();
}

static Types::U64 ReadMmio(void* context, Types::U64 offset, Types::AccessSize size, Types::Status& status)
{
    return Touchscreen::Read(offset, size, status);
}

static void WriteMmio(void* context, Types::U64 offset, Types::U64 value, Types::AccessSize size, Types::Status& status)
{
    Touchscreen::Write(offset, value, size, status);
}

Types::Status Touchscreen::Initialise()
{
    state = {};
    touchSequence = 0;
    ResetPacing();
    interruptLine = Irq::Allocate(Gic::SPI_BASE + Touchscreen::SPI_IRQ, "touch-spi");
    if (interruptLine == Irq::INVALID_LINE) return Types::Status::OutOfMemory;

    state.regs[0x68 / 4] = 0x101u;
    state.regs[0x6C / 4] = 0x101u;
    state.regs[0xE24 / 4] = (32u << 24u) | (16u << 16u);
    state.regs[0xE28 / 4] = 16u << 16u;
    Tlmm::SetInputIdle(Touchscreen::IRQ_GPIO, true);
    Tlmm::SetInput(Touchscreen::IRQ_GPIO, true);
    const Mmio::Region region = { SocMap::SPI_SE4_TOUCH_BASE, SocMap::SPI_SE4_TOUCH_SIZE, ReadMmio, WriteMmio, nullptr, "touch-spi" };
    const auto status = Mmio::Register(region);
    initialised = Types::IsOk(status);
    return status;
}

void Touchscreen::Shutdown()
{
    initialised = false;
    std::lock_guard<std::mutex> lock(inputMutex);
    contacts.clear();
    ResetPacing();
}

void Touchscreen::Contact(Types::U32 x, Types::U32 y, bool down)
{
    if (down) FrameStats::NoteTouch();
    {
        std::lock_guard<std::mutex> lock(inputMutex);
        if (contacts.size() >= MAX_QUEUED_CONTACTS)
        {
            // Never discard a pending release event (which would leave a finger stuck down).
            auto oldestMove = std::find_if(contacts.begin(), contacts.end(), [](const struct Contact& c) { return c.down; });
            if (oldestMove != contacts.end()) contacts.erase(oldestMove);
            else if (down) return;
        }
        contacts.push_back({ std::min(x, 4095u), std::min(y, 4095u), down });
    }
    void (*wake)() = wakeHandler.load();
    if (wake) wake();
}

void Touchscreen::SetWakeHandler(void (*handler)())
{
    wakeHandler = handler;
}

void Touchscreen::Poll()
{
    if (!initialised) return;
    std::lock_guard<std::mutex> lock(inputMutex);
    const Types::U64 now = TouchNowNanos();
    while (!contacts.empty() && state.eventCount < EVENT_CAPACITY)
    {
        const struct Contact next = contacts.front();
        if (!next.down && !state.pressed)
        {
            contacts.pop_front();
            continue;
        }

        if (lastEmitNanos != 0u && now < lastEmitNanos + MIN_REPORT_INTERVAL_NANOS) break;

        if (!state.pressed)
        {
            contacts.pop_front();
            state.pressed = true;
            activeTouchStartNanos = now;
            activeTouchSamples = 1u;
            synthMovesEmitted = 0u;
            lastEmitNanos = now;
            EnqueueTouchEvent(1u, next.x, next.y);
            FrameStats::NoteTouchIrq();
            break;
        }

        if (next.down)
        {
            contacts.pop_front();
            ++activeTouchSamples;
            lastEmitNanos = now;
            EnqueueTouchEvent(2u, next.x, next.y);
            FrameStats::NoteTouchIrq();
            break;
        }

        const bool needSamples = activeTouchSamples < MIN_PRE_RELEASE_SAMPLES;
        const bool needDuration = activeTouchStartNanos != 0u && now >= activeTouchStartNanos &&
                                  (now - activeTouchStartNanos) < MIN_TOUCH_DURATION_NANOS;
        if ((needSamples || needDuration) && synthMovesEmitted < MAX_SYNTH_MOVES)
        {
            // Keep the release queued while emitting a few MOVE samples, as a scanning panel does, so rapid taps
            // never collapse into a 2-event same-millisecond tap on the ST36 SPI stream.
            const Types::U32 driftSeed = TouchHash(next.x, next.y, touchSequence + 1u);
            const int dx = static_cast<int>(driftSeed % 3u) - 1;
            const int dy = static_cast<int>((driftSeed >> 4u) % 3u) - 1;
            const Types::U32 mx = static_cast<Types::U32>(std::clamp(static_cast<int>(next.x) + dx, 0, 4095));
            const Types::U32 my = static_cast<Types::U32>(std::clamp(static_cast<int>(next.y) + dy, 0, 4095));
            ++synthMovesEmitted;
            ++activeTouchSamples;
            lastEmitNanos = now;
            EnqueueTouchEvent(2u, mx, my);
            FrameStats::NoteTouchIrq();
            break;
        }

        contacts.pop_front();
        state.pressed = false;
        activeTouchStartNanos = 0u;
        activeTouchSamples = 0u;
        synthMovesEmitted = 0u;
        lastEmitNanos = now;
        EnqueueTouchEvent(3u, next.x, next.y);
        FrameStats::NoteTouchIrq();
        break;
    }
    UpdateInterrupt();
}

Types::U64 Touchscreen::Read(Types::U64 offset, Types::AccessSize size, Types::Status& status)
{
    status = Types::Status::Ok;
    if (offset >= sizeof(state.regs) || (offset & 3u)) return 0;
    if (offset >= 0x780 && offset < 0x800)
    {
        Types::U32 value = 0;
        for (Types::U32 byte = 0; byte < 4u && state.received < state.receiveLength; ++byte)
            value |= static_cast<Types::U32>(state.receive[state.received++]) << (byte * 8u);
        if (state.received == state.receiveLength) state.regs[0x610 / 4] &= ~RX_LAST;
        UpdateInterrupt();
        return value;
    }

    if (offset == 0x800) return 0;
    if (offset == 0x804)
    {
        const auto remaining = state.receiveLength - state.received;
        return remaining ? ((remaining + 3u) / 4u) | (1u << 31u) | ((remaining & 3u) << 28u) : 0u;
    }
    return state.regs[offset / 4u];
}

void Touchscreen::Write(Types::U64 offset, Types::U64 value, Types::AccessSize size, Types::Status& status)
{
    status = Types::Status::Ok;
    if (offset >= sizeof(state.regs) || (offset & 3u)) return;
    if (offset >= 0x700 && offset < 0x780)
    {
        const auto length = std::min(state.regs[0x26C / 4], TRANSFER_BYTES);
        for (Types::U32 byte = 0; byte < 4u && state.transmitted < length; ++byte)
            state.transmit[state.transmitted++] = value >> (byte * 8u);
        if (state.active && state.transmitted == length) Exchange();
        return;
    }

    if (offset == 0x618) state.regs[0x610 / 4] &= ~static_cast<Types::U32>(value);
    else if (offset == 0xC44 || offset == 0xD44) state.regs[(offset - 4u) / 4u] &= ~static_cast<Types::U32>(value);
    else if (offset == 0xC4C || offset == 0xD4C) state.regs[(offset - 4u) / 4u] |= value;
    else if (offset == 0xC50 || offset == 0xD50) state.regs[(offset - 8u) / 4u] &= ~static_cast<Types::U32>(value);
    else state.regs[offset / 4u] = value;
    if (offset == 0xC58 || offset == 0xD58)
    {
        state.regs[(offset - 0x18u) / 4u] |= 8u;
        state.active = false;
        state.regs[0x40 / 4] = 0;
    }

    if (offset == 0x600)
    {
        const auto command = (value >> 27u) & 31u;
        state.transmitted = state.received = state.receiveLength = 0;
        state.regs[0xC3C / 4] = state.regs[0xD3C / 4] = 0;
        state.active = command == 1u || command == 3u;
        state.regs[0x40 / 4] = state.active ? 1u : 0u;
        if (command == 1u) state.regs[0x270 / 4] = 0;
        state.regs[0x610 / 4] |= state.active ? TX_WATERMARK : COMMAND_DONE;
    }

    if (offset == 0x604)
    {
        state.active = false;
        state.regs[0x40 / 4] = 0;
        state.regs[0x610 / 4] |= (value & 2u) ? (1u << 5u) : (1u << 4u);
    }

    if (state.active && state.regs[0x80C / 4]) state.regs[0x610 / 4] |= TX_WATERMARK;
    if (offset == 0xC3C || offset == 0xD3C) TransferDma();
    UpdateInterrupt();
}

void Touchscreen::SaveState(SavedState& destination)
{
    destination = state;
}

bool Touchscreen::RestoreState(const SavedState& source)
{
    if (source.eventHead >= EVENT_CAPACITY || source.eventCount > EVENT_CAPACITY) return false;
    if (source.transmitted > TRANSFER_BYTES || source.received > source.receiveLength || source.receiveLength > TRANSFER_BYTES) return false;
    state = source;
    ResetPacing();
    UpdateInterrupt();
    return true;
}

