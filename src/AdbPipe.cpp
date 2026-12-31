#include "AdbPipe.hpp"

#include "Clock.hpp"
#include "Gic.hpp"
#include "Log.hpp"
#include "Memory.hpp"
#include "Mmio.hpp"
#include "Smmu.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace
{
    constexpr int INVALID_SOCKET = -1;
    // macOS suppresses SIGPIPE per socket with SO_NOSIGPIPE; Linux does it per send.
#ifdef __APPLE__
    constexpr int SEND_FLAGS = 0;
#else
    constexpr int SEND_FLAGS = MSG_NOSIGNAL;
#endif
    constexpr int POLL_TIMEOUT_MILLISECONDS = 2;
    // With a wake pipe the worker sleeps until something happens. These are only a safety net.
    constexpr int WAKE_POLL_TIMEOUT_MILLISECONDS = 250;
    constexpr int WAKE_BLOCKED_TIMEOUT_MILLISECONDS = 5;
    constexpr Types::U32 TRANSFER_CHUNK_BYTES = 4096;

    // A real line refills the 64-byte FIFO at its baud rate. This one is full again at once, so while an app installs, the
    // CPU that takes the interrupt does nothing else and the phone panics after half a minute. After this many bytes the
    // FIFO reads empty for a moment.
    constexpr Types::U32 RECEIVE_BURST_BYTES = 2048;
    constexpr Types::U64 RECEIVE_GAP_NANOS = 1000000ull;

    struct Runtime
    {
        AdbPipe::PortState ports[AdbPipe::PORT_COUNT];
        AdbPipe::DmaState dma[AdbPipe::PORT_COUNT];
        Irq::Line lines[AdbPipe::PORT_COUNT];
        int listeners[AdbPipe::PORT_COUNT];
        bool listenerIsUnix[AdbPipe::PORT_COUNT];
        std::atomic<int> connections[AdbPipe::PORT_COUNT];
        Types::U32 hostPorts[AdbPipe::PORT_COUNT];
        Types::U8 hostOutBuf[AdbPipe::PORT_COUNT][AdbPipe::RING_BYTES];
        Types::U32 hostOutOffset[AdbPipe::PORT_COUNT];
        Types::U32 hostOutLen[AdbPipe::PORT_COUNT];
        int txWakePipe[2];
        Types::U8 promptWindow[AdbPipe::PROMPT_WINDOW_BYTES];
        Types::U32 promptLength;
        Types::U32 bootstrapInjections;
        char bootstrap[AdbPipe::BOOTSTRAP_BYTES];
        Types::U32 bootstrapLength;
    };

    Runtime runtime;
    AdbPipe::Config activeConfig;
    bool initialised = false;
    std::atomic<bool> guard{false};
    std::atomic<bool> workerRunning{false};
    std::atomic<bool> workerPaused{false};
    std::atomic<bool> workerInPause{false};
    std::atomic<bool> txWakePending{false};
    // The host's bytes wait for room in this port's receive ring.
    std::atomic<bool> receiveBlocked[AdbPipe::PORT_COUNT] = {};
    // Bytes the guest took from the FIFO since the last gap, and the host time at which the current gap ends (0: none).
    Types::U32 receiveBurst[AdbPipe::PORT_COUNT] = {};
    std::atomic<Types::U64> receiveGapEnd[AdbPipe::PORT_COUNT] = {};
    std::thread* worker = nullptr;

    void Acquire()
    {
        while (guard.exchange(true, std::memory_order_acquire))
        {
            while (guard.load(std::memory_order_relaxed))
            {
            }
        }
    }

    void Release()
    {
        guard.store(false, std::memory_order_release);
    }

    bool ValidPort(Types::U32 port)
    {
        return port < AdbPipe::PORT_COUNT;
    }

    void ClearPort(AdbPipe::PortState& state)
    {
        state.bytesToGuest = 0;
        state.bytesFromGuest = 0;
        state.geniStatus = 0;
        state.mIrqStatus = AdbPipe::M_CMD_DONE_EN;
        state.mIrqEnable = 0;
        state.sIrqStatus = 0;
        state.sIrqEnable = 0;
        state.txRemaining = 0;
        state.txWatermark = 0;
        state.rxWatermark = 0;
        state.rxRfrWatermark = 0;
        state.clkCfg = 0;
        state.outputCtrl = 0;
        state.clkSel = 0;
        state.dmaModeEnable = 0;
        state.mCmd0 = 0;
        state.sCmd0 = 0;
        state.rxHead = 0;
        state.rxTail = 0;
        state.rxCount = 0;
        state.txHead = 0;
        state.txTail = 0;
        state.txCount = 0;
        state.interruptLevel = 0;

        std::memset(state.rxRing, 0, sizeof(state.rxRing));
        std::memset(state.txRing, 0, sizeof(state.txRing));
    }

    bool streamModeLogged = false; // since the guest started

    void ClearAllLocked()
    {
        for (Types::U32 index = 0; index < AdbPipe::PORT_COUNT; ++index)
        {
            ClearPort(runtime.ports[index]);
            runtime.dma[index] = {};
            receiveBurst[index] = 0;
            receiveGapEnd[index].store(0u);
        }

        std::memset(runtime.promptWindow, 0, sizeof(runtime.promptWindow));
        runtime.promptLength = 0;
        runtime.bootstrapInjections = 0;
        streamModeLogged = false;
    }

    void RefreshLevelsLocked(Types::U32 port)
    {
        AdbPipe::PortState& state = runtime.ports[port];

        state.mIrqStatus |= AdbPipe::M_TX_FIFO_WATERMARK_EN;

        if (state.rxCount != 0 && receiveGapEnd[port].load(std::memory_order_relaxed) == 0u)
        {
            state.sIrqStatus |= AdbPipe::S_RX_FIFO_WATERMARK_EN | AdbPipe::S_RX_FIFO_LAST_EN;
        }
        else
        {
            state.sIrqStatus &= ~(AdbPipe::S_RX_FIFO_WATERMARK_EN | AdbPipe::S_RX_FIFO_LAST_EN);
        }
    }

    void UpdateInterruptLocked(Types::U32 port)
    {
        AdbPipe::PortState& state = runtime.ports[port];

        RefreshLevelsLocked(port);

        const bool pending = ((state.mIrqStatus & state.mIrqEnable) != 0) ||
                             ((state.sIrqStatus & state.sIrqEnable) != 0) ||
                             ((runtime.dma[port].txStatus & runtime.dma[port].txEnable) != 0) ||
                             ((runtime.dma[port].rxStatus & runtime.dma[port].rxEnable) != 0);

        state.interruptLevel = pending ? 1u : 0u;

        if (runtime.lines[port] != Irq::INVALID_LINE) Irq::SetLevel(runtime.lines[port], pending);
    }

    // Rings are copied in spans, at most two of them per call.
    Types::U32 PushSpan(Types::U8* ring, Types::U32& tail, Types::U32& used, const Types::U8* bytes, Types::U32 count)
    {
        count = std::min(count, AdbPipe::RING_BYTES - used);
        const Types::U32 first = std::min(count, AdbPipe::RING_BYTES - tail);

        std::memcpy(ring + tail, bytes, first);
        std::memcpy(ring, bytes + first, count - first);
        tail = (tail + count) % AdbPipe::RING_BYTES;
        used += count;

        return count;
    }

    Types::U32 PopSpan(const Types::U8* ring, Types::U32& head, Types::U32& used, Types::U8* bytes, Types::U32 capacity)
    {
        const Types::U32 count = std::min(capacity, used);
        const Types::U32 first = std::min(count, AdbPipe::RING_BYTES - head);

        std::memcpy(bytes, ring + head, first);
        std::memcpy(bytes + first, ring, count - first);
        head = (head + count) % AdbPipe::RING_BYTES;
        used -= count;

        return count;
    }

    Types::U32 PushReceiveLocked(AdbPipe::PortState& state, const Types::U8* bytes, Types::U32 count)
    {
        const Types::U32 accepted = PushSpan(state.rxRing, state.rxTail, state.rxCount, bytes, count);
        state.bytesToGuest += accepted;

        return accepted;
    }

    Types::U32 PushTransmitLocked(AdbPipe::PortState& state, const Types::U8* bytes, Types::U32 count)
    {
        const Types::U32 accepted = PushSpan(state.txRing, state.txTail, state.txCount, bytes, count);
        state.bytesFromGuest += accepted;

        return accepted;
    }

    Types::U32 PopTransmitLocked(AdbPipe::PortState& state, Types::U8* bytes, Types::U32 capacity)
    {
        return PopSpan(state.txRing, state.txHead, state.txCount, bytes, capacity);
    }

    void InjectBootstrapLocked()
    {
        AdbPipe::PortState& state = runtime.ports[AdbPipe::SHELL_PORT];

        PushReceiveLocked(state, reinterpret_cast<const Types::U8*>(runtime.bootstrap), runtime.bootstrapLength);
        ++runtime.bootstrapInjections;

        UpdateInterruptLocked(AdbPipe::SHELL_PORT);
    }

    void ObserveShellOutputLocked(Types::U8 value)
    {
        if (!activeConfig.injectBootstrap) return;
        if (runtime.bootstrapLength == 0) return;
        if (runtime.bootstrapInjections >= AdbPipe::BOOTSTRAP_MAX_INJECTIONS) return;

        if (runtime.promptLength < AdbPipe::PROMPT_WINDOW_BYTES)
        {
            runtime.promptWindow[runtime.promptLength] = value;
            ++runtime.promptLength;
        }
        else
        {
            for (Types::U32 index = 1; index < AdbPipe::PROMPT_WINDOW_BYTES; ++index)
            {
                runtime.promptWindow[index - 1] = runtime.promptWindow[index];
            }

            runtime.promptWindow[AdbPipe::PROMPT_WINDOW_BYTES - 1] = value;
        }

        if (runtime.promptLength < 2) return;

        const Types::U8 last = runtime.promptWindow[runtime.promptLength - 1];
        const Types::U8 previous = runtime.promptWindow[runtime.promptLength - 2];

        if (last != ' ') return;
        if (previous != '$' && previous != '#') return;

        InjectBootstrapLocked();

        runtime.promptLength = 0;
    }

    void EmitLocked(Types::U32 port, const Types::U8* bytes, Types::U32 count)
    {
        PushTransmitLocked(runtime.ports[port], bytes, count);

        for (Types::U32 index = 0; port == AdbPipe::SHELL_PORT && index < count; ++index) ObserveShellOutputLocked(bytes[index]);
    }

    Types::U32 streamTxZeroLenLogs = 0;
    Types::U32 streamTxLenLogs = 0;

    void WriteTxFifoLocked(Types::U32 port, Types::U32 value)
    {
        AdbPipe::PortState& state = runtime.ports[port];
        const bool binaryStream = (port == AdbPipe::STREAM_PORT && activeConfig.listenHostlinkd);

        if (state.txRemaining != 0)
        {
            for (Types::U32 index = 0; index < AdbPipe::BYTES_PER_FIFO_WORD && state.txRemaining != 0; ++index)
            {
                const Types::U8 byte = static_cast<Types::U8>((value >> (index * 8)) & 0xFFu);
                --state.txRemaining;
                EmitLocked(port, &byte, 1);
            }

            if (state.txRemaining == 0)
            {
                state.geniStatus &= ~AdbPipe::M_GENI_CMD_ACTIVE;
                state.mIrqStatus |= AdbPipe::M_CMD_DONE_EN | AdbPipe::M_TX_FIFO_WATERMARK_EN;
            }
            else
            {
                state.mIrqStatus |= AdbPipe::M_TX_FIFO_WATERMARK_EN;
            }
        }
        else
        {
            if (binaryStream && streamTxZeroLenLogs < 8u)
            {
                ++streamTxZeroLenLogs;
                LOG_INFO(Log::Category::Device,
                         "adbpipe: port %u tx fifo write with txRemaining=0 val=0x%08x mCmd0=0x%08x mIrqEn=0x%08x dma=0x%x",
                         port, value, state.mCmd0, state.mIrqEnable, state.dmaModeEnable);
            }

            for (Types::U32 index = 0; index < AdbPipe::BYTES_PER_FIFO_WORD; ++index)
            {
                const Types::U8 byte = static_cast<Types::U8>((value >> (index * 8)) & 0xFFu);
                if (!binaryStream && byte == 0) continue;
                EmitLocked(port, &byte, 1);
            }

            state.geniStatus &= ~AdbPipe::M_GENI_CMD_ACTIVE;
            state.mIrqStatus |= AdbPipe::M_CMD_DONE_EN | AdbPipe::M_TX_FIFO_WATERMARK_EN;
        }

        UpdateInterruptLocked(port);
    }

    bool DmaAccess(Types::U64 address, Types::U8* buffer, Types::U32 length, bool write)
    {
        while (length != 0)
        {
            const Types::U32 room = static_cast<Types::U32>(Types::PAGE_SIZE - (address & Types::PAGE_MASK));
            const Types::U32 chunk = std::min(length, room);
            Types::GuestPhys physical = address;
            Types::GuestPhys translated = 0;
            const Smmu::Mapping mapping = Smmu::TranslateStream(AdbPipe::DMA_STREAM_ID, address, translated);

            if (mapping == Smmu::Mapping::Faulted) return false;
            if (mapping == Smmu::Mapping::Translated) physical = translated;
            if (!Types::IsOk(write ? Memory::WriteBlock(physical, buffer, chunk) : Memory::ReadBlock(physical, buffer, chunk))) return false;

            address += chunk;
            buffer += chunk;
            length -= chunk;
        }

        return true;
    }

    // Takes a transfer the guest has started, once the transmit ring has room for all of it.
    void ServiceTransmitDmaLocked(Types::U32 port)
    {
        AdbPipe::PortState& state = runtime.ports[port];
        AdbPipe::DmaState& dma = runtime.dma[port];

        if (dma.txLength == 0 || AdbPipe::RING_BYTES - state.txCount < dma.txLength) return;

        Types::U8 buffer[TRANSFER_CHUNK_BYTES];
        bool ok = true;

        for (Types::U32 done = 0; done < dma.txLength && ok;)
        {
            const Types::U32 chunk = std::min(dma.txLength - done, TRANSFER_CHUNK_BYTES);

            ok = DmaAccess(dma.txAddress + done, buffer, chunk, false);
            if (ok) EmitLocked(port, buffer, chunk);
            done += chunk;
        }

        if (!ok)
            LOG_WARN(Log::Category::Device, "adbpipe: port %u tx dma from 0x%llx faulted", port, static_cast<unsigned long long>(dma.txAddress));

        dma.txLength = 0;
        dma.txStatus |= ok ? AdbPipe::DMA_DONE | AdbPipe::DMA_EOT : AdbPipe::DMA_DONE | AdbPipe::DMA_BUS_ERROR;
        state.txRemaining = 0;
        state.geniStatus &= ~AdbPipe::M_GENI_CMD_ACTIVE;
        state.mIrqStatus |= AdbPipe::M_CMD_DONE_EN;
        UpdateInterruptLocked(port);
    }

    // Hands bytes from the host to the buffer the guest has given, if there are both.
    void ServiceReceiveDmaLocked(Types::U32 port)
    {
        AdbPipe::PortState& state = runtime.ports[port];
        AdbPipe::DmaState& dma = runtime.dma[port];

        if (dma.rxLength == 0 || state.rxCount == 0 || (state.geniStatus & AdbPipe::S_GENI_CMD_ACTIVE) == 0) return;

        Types::U8 buffer[TRANSFER_CHUNK_BYTES];
        Types::U32 head = state.rxHead;
        Types::U32 left = state.rxCount;
        const Types::U32 length = PopSpan(state.rxRing, head, left, buffer, std::min(dma.rxLength, TRANSFER_CHUNK_BYTES));
        const bool ok = DmaAccess(dma.rxAddress, buffer, length, true);

        if (ok)
        {
            state.rxHead = head;
            state.rxCount = left;
        }
        else
        {
            LOG_WARN(Log::Category::Device, "adbpipe: port %u rx dma to 0x%llx faulted", port, static_cast<unsigned long long>(dma.rxAddress));
        }

        dma.rxLength = 0;
        dma.rxLengthIn = ok ? length : 0;
        dma.rxStatus |= ok ? AdbPipe::DMA_DONE | AdbPipe::DMA_EOT : AdbPipe::DMA_DONE | AdbPipe::DMA_BUS_ERROR;
        UpdateInterruptLocked(port);
    }

    bool WriteDmaRegisterLocked(Types::U32 port, Types::U64 offset, Types::U32 value)
    {
        AdbPipe::DmaState& dma = runtime.dma[port];
        const auto low = [value](Types::U64& address) { address = (address & ~0xFFFFFFFFull) | value; };
        const auto high = [value](Types::U64& address) { address = (address & 0xFFFFFFFFull) | (static_cast<Types::U64>(value) << 32); };

        switch (offset)
        {
            case AdbPipe::SE_DMA_TX_PTR_L: low(dma.txAddress); return true;
            case AdbPipe::SE_DMA_TX_PTR_H: high(dma.txAddress); return true;
            case AdbPipe::SE_DMA_RX_PTR_L: low(dma.rxAddress); return true;
            case AdbPipe::SE_DMA_RX_PTR_H: high(dma.rxAddress); return true;
            case AdbPipe::SE_DMA_TX_LEN:
                dma.txLength = std::min(value & AdbPipe::TX_TRANS_LEN_MASK, AdbPipe::RING_BYTES);
                ServiceTransmitDmaLocked(port);
                return true;
            case AdbPipe::SE_DMA_RX_LEN:
                dma.rxLength = value & AdbPipe::TX_TRANS_LEN_MASK;
                dma.rxLengthIn = 0;
                ServiceReceiveDmaLocked(port);
                return true;
            case AdbPipe::SE_DMA_TX_IRQ_CLR: dma.txStatus &= ~value; break;
            case AdbPipe::SE_DMA_TX_IRQ_EN: dma.txEnable = value; break;
            case AdbPipe::SE_DMA_TX_IRQ_EN_SET: dma.txEnable |= value; break;
            case AdbPipe::SE_DMA_TX_IRQ_EN_CLR: dma.txEnable &= ~value; break;
            case AdbPipe::SE_DMA_RX_IRQ_CLR: dma.rxStatus &= ~value; break;
            case AdbPipe::SE_DMA_RX_IRQ_EN: dma.rxEnable = value; break;
            case AdbPipe::SE_DMA_RX_IRQ_EN_SET: dma.rxEnable |= value; break;
            case AdbPipe::SE_DMA_RX_IRQ_EN_CLR: dma.rxEnable &= ~value; break;
            case AdbPipe::SE_DMA_TX_FSM_RST:
                dma.txLength = 0;
                dma.txStatus |= AdbPipe::DMA_RESET_DONE;
                break;
            case AdbPipe::SE_DMA_RX_FSM_RST:
                dma.rxLength = 0;
                dma.rxStatus |= AdbPipe::DMA_RESET_DONE;
                break;
            default: return false;
        }

        UpdateInterruptLocked(port);

        return true;
    }

    Types::U32 ReadRxFifoLocked(Types::U32 port)
    {
        AdbPipe::PortState& state = runtime.ports[port];
        Types::U32 value = 0;

        for (Types::U32 index = 0; index < AdbPipe::BYTES_PER_FIFO_WORD && state.rxCount != 0; ++index)
        {
            value |= static_cast<Types::U32>(state.rxRing[state.rxHead]) << (index * 8);
            state.rxHead = (state.rxHead + 1) % AdbPipe::RING_BYTES;
            --state.rxCount;
            ++receiveBurst[port];
        }

        // Only the status and the interrupt go quiet: the driver may still be reading words it has been promised. The worker
        // ends the gap.
        if (receiveBurst[port] >= RECEIVE_BURST_BYTES && workerRunning.load(std::memory_order_relaxed))
        {
            receiveBurst[port] = 0;
            receiveGapEnd[port].store(Clock::HostNanos() + RECEIVE_GAP_NANOS);
        }

        UpdateInterruptLocked(port);

        return value;
    }

    Types::U32 RxFifoStatusLocked(Types::U32 port)
    {
        const AdbPipe::PortState& state = runtime.ports[port];

        if (state.rxCount == 0 || receiveGapEnd[port].load(std::memory_order_relaxed) != 0u) return 0;

        Types::U32 visible = state.rxCount;

        if (visible > AdbPipe::RX_FIFO_VISIBLE_BYTES) visible = AdbPipe::RX_FIFO_VISIBLE_BYTES;

        const Types::U32 fullWords = visible / AdbPipe::BYTES_PER_FIFO_WORD;
        const Types::U32 partial = visible % AdbPipe::BYTES_PER_FIFO_WORD;

        if (partial == 0) return fullWords & AdbPipe::RX_FIFO_WC_MASK;

        Types::U32 result = (fullWords + 1) & AdbPipe::RX_FIFO_WC_MASK;

        result |= AdbPipe::RX_LAST;
        result |= (partial << AdbPipe::RX_LAST_BYTE_VALID_SHIFT) & AdbPipe::RX_LAST_BYTE_VALID_MASK;

        return result;
    }

    Types::U64 ReadLocked(Types::U32 port, Types::U64 offset)
    {
        AdbPipe::PortState& state = runtime.ports[port];

        if (offset >= AdbPipe::SE_GENI_TX_FIFO && offset < AdbPipe::SE_GENI_TX_FIFO_END) return 0;
        if (offset >= AdbPipe::SE_GENI_RX_FIFO && offset < AdbPipe::SE_GENI_RX_FIFO_END) return ReadRxFifoLocked(port);

        switch (offset)
        {
            case AdbPipe::SE_GENI_STATUS: return state.geniStatus;
            case AdbPipe::SE_GENI_M_IRQ_STATUS: return state.mIrqStatus | AdbPipe::M_TX_FIFO_WATERMARK_EN;
            case AdbPipe::SE_GENI_M_IRQ_EN: return state.mIrqEnable;
            case AdbPipe::SE_GENI_M_CMD0: return state.mCmd0;
            case AdbPipe::SE_GENI_M_CMD_CTRL_REG: return 0;
            case AdbPipe::SE_GENI_S_IRQ_STATUS: return state.sIrqStatus;
            case AdbPipe::SE_GENI_S_IRQ_EN: return state.sIrqEnable;
            case AdbPipe::SE_GENI_S_CMD0: return state.sCmd0;
            case AdbPipe::SE_GENI_S_CMD_CTRL_REG: return 0;
            case AdbPipe::SE_GENI_TX_FIFO_STATUS: return 0;
            case AdbPipe::SE_GENI_RX_FIFO_STATUS: return RxFifoStatusLocked(port);
            case AdbPipe::SE_GENI_TX_WATERMARK_REG: return state.txWatermark;
            case AdbPipe::SE_GENI_RX_WATERMARK_REG: return state.rxWatermark;
            case AdbPipe::SE_GENI_RX_RFR_WATERMARK_REG: return state.rxRfrWatermark;
            case AdbPipe::GENI_FW_REVISION_RO: return AdbPipe::FW_REVISION_VALUE;
            case AdbPipe::GENI_IF_DISABLE_RO: return 0;
            case AdbPipe::SE_HW_PARAM_0: return AdbPipe::HW_PARAM_0_VALUE;
            case AdbPipe::SE_HW_PARAM_1: return AdbPipe::HW_PARAM_1_VALUE;
            case AdbPipe::GENI_SER_M_CLK_CFG:
            case AdbPipe::GENI_SER_S_CLK_CFG: return state.clkCfg;
            case AdbPipe::GENI_OUTPUT_CTRL: return state.outputCtrl;
            case AdbPipe::SE_GENI_CLK_SEL: return state.clkSel;
            case AdbPipe::SE_GENI_DMA_MODE_EN: return state.dmaModeEnable;
            case AdbPipe::SE_GENI_IOS:
            case AdbPipe::SE_GENI_M_GP_LENGTH:
            case AdbPipe::GENI_FORCE_DEFAULT_REG:
            case AdbPipe::SE_UART_IO_MACRO_CTRL: return 0;
            case AdbPipe::SE_DMA_TX_IRQ_STAT: return runtime.dma[port].txStatus;
            case AdbPipe::SE_DMA_RX_IRQ_STAT: return runtime.dma[port].rxStatus;
            case AdbPipe::SE_DMA_TX_IRQ_EN: return runtime.dma[port].txEnable;
            case AdbPipe::SE_DMA_RX_IRQ_EN: return runtime.dma[port].rxEnable;
            case AdbPipe::SE_DMA_RX_LEN_IN: return runtime.dma[port].rxLengthIn;
            default: break;
        }

        return 0;
    }

    void WriteLocked(Types::U32 port, Types::U64 offset, Types::U32 value)
    {
        AdbPipe::PortState& state = runtime.ports[port];

        if (offset >= AdbPipe::SE_GENI_TX_FIFO && offset < AdbPipe::SE_GENI_TX_FIFO_END)
        {
            WriteTxFifoLocked(port, value);
            return;
        }

        if (offset >= AdbPipe::SE_GENI_RX_FIFO && offset < AdbPipe::SE_GENI_RX_FIFO_END) return;
        if (WriteDmaRegisterLocked(port, offset, value)) return;

        switch (offset)
        {
            case AdbPipe::SE_GENI_M_CMD0:
                state.mCmd0 = value;
                // The first bytes hostlinkd sends. By now its driver has chosen, on a restored phone too.
                if (port == AdbPipe::STREAM_PORT && activeConfig.listenHostlinkd && !streamModeLogged)
                {
                    streamModeLogged = true;
                    LOG_INFO(Log::Category::General, "adbpipe: hostlinkd uses %s: the phone's driver chose it",
                             state.dmaModeEnable != 0 ? "DMA" : "PIO");
                }
                state.geniStatus |= AdbPipe::M_GENI_CMD_ACTIVE;
                state.mIrqStatus &= ~AdbPipe::M_CMD_DONE_EN;
                UpdateInterruptLocked(port);
                return;
            case AdbPipe::SE_GENI_M_CMD_CTRL_REG:
                if ((value & (AdbPipe::GENI_CMD_CANCEL | AdbPipe::GENI_CMD_ABORT)) != 0) runtime.dma[port].txLength = 0;
                if ((value & AdbPipe::GENI_CMD_CANCEL) != 0)
                {
                    state.geniStatus &= ~AdbPipe::M_GENI_CMD_ACTIVE;
                    state.txRemaining = 0;
                    state.mIrqStatus |= AdbPipe::M_CMD_CANCEL_EN;
                }
                if ((value & AdbPipe::GENI_CMD_ABORT) != 0)
                {
                    state.geniStatus &= ~AdbPipe::M_GENI_CMD_ACTIVE;
                    state.txRemaining = 0;
                    state.mIrqStatus |= AdbPipe::M_CMD_ABORT_EN;
                }
                if ((value & AdbPipe::GENI_CMD_DISABLE) != 0)
                {
                    state.geniStatus &= ~AdbPipe::M_GENI_CMD_ACTIVE;
                    state.txRemaining = 0;
                }
                UpdateInterruptLocked(port);
                return;
            case AdbPipe::SE_GENI_S_CMD0:
                state.sCmd0 = value;
                state.geniStatus |= AdbPipe::S_GENI_CMD_ACTIVE;
                // msm_geni_serial hands over its buffer before it starts the receiver. Bytes may be waiting already.
                ServiceReceiveDmaLocked(port);
                UpdateInterruptLocked(port);
                return;
            case AdbPipe::SE_GENI_S_CMD_CTRL_REG:
                if ((value & (AdbPipe::GENI_CMD_CANCEL | AdbPipe::GENI_CMD_ABORT)) != 0 && runtime.dma[port].rxLength != 0)
                {
                    // The engine closes the buffer it was filling, and the driver waits for that.
                    runtime.dma[port].rxLength = 0;
                    runtime.dma[port].rxLengthIn = 0;
                    runtime.dma[port].rxStatus |= AdbPipe::DMA_EOT;
                }
                if ((value & AdbPipe::GENI_CMD_CANCEL) != 0)
                {
                    state.geniStatus &= ~AdbPipe::S_GENI_CMD_ACTIVE;
                    state.sIrqStatus |= AdbPipe::S_CMD_CANCEL_EN;
                }
                if ((value & AdbPipe::GENI_CMD_ABORT) != 0)
                {
                    state.geniStatus &= ~AdbPipe::S_GENI_CMD_ACTIVE;
                    state.sIrqStatus |= AdbPipe::S_CMD_ABORT_EN;
                }
                if ((value & AdbPipe::GENI_CMD_DISABLE) != 0) state.geniStatus &= ~AdbPipe::S_GENI_CMD_ACTIVE;
                UpdateInterruptLocked(port);
                return;
            case AdbPipe::SE_GENI_M_IRQ_EN:
                state.mIrqEnable = value;
                UpdateInterruptLocked(port);
                return;
            case AdbPipe::SE_GENI_M_IRQ_CLEAR:
                state.mIrqStatus &= ~value;
                UpdateInterruptLocked(port);
                return;
            case AdbPipe::SE_GENI_S_IRQ_EN:
                state.sIrqEnable = value;
                UpdateInterruptLocked(port);
                return;
            case AdbPipe::SE_GENI_S_IRQ_CLEAR:
                state.sIrqStatus &= ~value;
                UpdateInterruptLocked(port);
                return;
            case AdbPipe::SE_UART_TX_TRANS_LEN:
                state.txRemaining = value & AdbPipe::TX_TRANS_LEN_MASK;
                if (port == AdbPipe::STREAM_PORT && activeConfig.listenHostlinkd && streamTxLenLogs < 8u)
                {
                    ++streamTxLenLogs;
                    LOG_INFO(Log::Category::Device, "adbpipe: port %u tx trans len=%u", port, state.txRemaining);
                }
                return;
            case AdbPipe::SE_GENI_TX_WATERMARK_REG:
                state.txWatermark = value;
                return;
            case AdbPipe::SE_GENI_RX_WATERMARK_REG:
                state.rxWatermark = value;
                return;
            case AdbPipe::SE_GENI_RX_RFR_WATERMARK_REG:
                state.rxRfrWatermark = value;
                return;
            case AdbPipe::GENI_SER_M_CLK_CFG:
            case AdbPipe::GENI_SER_S_CLK_CFG:
                state.clkCfg = value;
                return;
            case AdbPipe::GENI_OUTPUT_CTRL:
                state.outputCtrl = value;
                return;
            case AdbPipe::SE_GENI_CLK_SEL:
                state.clkSel = value;
                return;
            case AdbPipe::SE_GENI_DMA_MODE_EN:
                state.dmaModeEnable = value;
                return;
            default:
                return;
        }
    }

    Types::U64 MmioRead(void* context, Types::U64 offset, Types::AccessSize size, Types::Status& status)
    {
        const Types::U32 port = static_cast<Types::U32>(reinterpret_cast<Types::U64>(context));

        return AdbPipe::Read(port, offset, size, status);
    }

    void MmioWrite(void* context, Types::U64 offset, Types::U64 value, Types::AccessSize size, Types::Status& status)
    {
        const Types::U32 port = static_cast<Types::U32>(reinterpret_cast<Types::U64>(context));

        AdbPipe::Write(port, offset, value, size, status);
    }

    void CloseSocket(int& handle)
    {
        if (handle == INVALID_SOCKET) return;

        ::close(handle);
        handle = INVALID_SOCKET;
    }

    void DropConnection(Types::U32 port)
    {
        int handle = runtime.connections[port].exchange(INVALID_SOCKET, std::memory_order_acq_rel);

        CloseSocket(handle);
    }

    int OpenUnixListener(const char* path)
    {
        if (!path || path[0] == '\0') return INVALID_SOCKET;

        sockaddr_un address;
        std::memset(&address, 0, sizeof(address));
        if (std::strlen(path) >= sizeof(address.sun_path)) return INVALID_SOCKET;

        struct stat st = {};
        if (::lstat(path, &st) == 0)
        {
            if (!S_ISSOCK(st.st_mode)) return INVALID_SOCKET;
            if (::unlink(path) != 0 && errno != ENOENT) return INVALID_SOCKET;
        }

        const int handle = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (handle < 0) return INVALID_SOCKET;

        ::fcntl(handle, F_SETFD, FD_CLOEXEC);
        address.sun_family = AF_UNIX;
        std::snprintf(address.sun_path, sizeof(address.sun_path), "%s", path);

        int local = handle;
        if (::bind(handle, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0 ||
            ::chmod(path, 0700) != 0 ||
            ::listen(handle, 4) != 0)
        {
            CloseSocket(local);
            ::unlink(path);
            return INVALID_SOCKET;
        }

        const int flags = ::fcntl(handle, F_GETFL, 0);
        if (flags >= 0) ::fcntl(handle, F_SETFL, flags | O_NONBLOCK);
        return handle;
    }

    void CloseListener(Types::U32 port)
    {
        if (runtime.listenerIsUnix[port])
        {
            CloseSocket(runtime.listeners[port]);
            if (port == AdbPipe::STREAM_PORT && activeConfig.hostlinkdSocketPath[0] != '\0')
            {
                struct stat st = {};
                if (::lstat(activeConfig.hostlinkdSocketPath, &st) == 0 && S_ISSOCK(st.st_mode))
                {
                    ::unlink(activeConfig.hostlinkdSocketPath);
                }
            }
            runtime.listenerIsUnix[port] = false;
            return;
        }

        CloseSocket(runtime.listeners[port]);
    }

    void SignalTxWake()
    {
        if (runtime.txWakePipe[1] == INVALID_SOCKET) return;
        if (txWakePending.exchange(true, std::memory_order_acq_rel)) return;

        const char byte = 1;
        const ssize_t written = ::write(runtime.txWakePipe[1], &byte, 1);
        (void)written;
    }

    void DrainTxWake()
    {
        if (runtime.txWakePipe[0] == INVALID_SOCKET) return;

        char sink[64];
        while (::read(runtime.txWakePipe[0], sink, sizeof(sink)) > 0)
        {
        }
    }

    // After the guest has taken bytes. Half a ring of room is worth a wake; the worker's timeout covers less than that.
    bool ReceiveUnblockedLocked(Types::U32 port)
    {
        return receiveBlocked[port].load(std::memory_order_relaxed) && runtime.ports[port].rxCount <= AdbPipe::RING_BYTES / 2;
    }

    // Returns whether the port is still in a gap.
    bool ServiceReceiveGap(Types::U32 port)
    {
        const Types::U64 end = receiveGapEnd[port].load(std::memory_order_relaxed);

        if (end == 0u) return false;
        if (Clock::HostNanos() < end) return true;

        Acquire();
        receiveGapEnd[port].store(0u);
        UpdateInterruptLocked(port);
        Release();

        return false;
    }

    int OpenListener(Types::U32 hostPort)
    {
        const int handle = ::socket(AF_INET, SOCK_STREAM, 0);

        if (handle < 0) return INVALID_SOCKET;

        int reuse = 1;
        ::setsockopt(handle, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

        sockaddr_in address;
        std::memset(&address, 0, sizeof(address));
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(static_cast<Types::U16>(hostPort));

        int local = handle;

        if (::bind(handle, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0)
        {
            CloseSocket(local);
            return INVALID_SOCKET;
        }

        if (::listen(handle, 1) != 0)
        {
            CloseSocket(local);
            return INVALID_SOCKET;
        }

        const int flags = ::fcntl(handle, F_GETFL, 0);
        ::fcntl(handle, F_SETFL, flags | O_NONBLOCK);

        return handle;
    }

    void ServiceAccept(Types::U32 port)
    {
        if (runtime.listeners[port] == INVALID_SOCKET) return;

        const int accepted = ::accept(runtime.listeners[port], nullptr, nullptr);

        if (accepted < 0) return;

        const bool isUnix = runtime.listenerIsUnix[port];
        ::fcntl(accepted, F_SETFD, FD_CLOEXEC);
#ifdef SO_NOSIGPIPE
        const int enabled = 1;
        ::setsockopt(accepted, SOL_SOCKET, SO_NOSIGPIPE, &enabled, sizeof(enabled));
#endif

        const int flags = ::fcntl(accepted, F_GETFL, 0);
        if (flags >= 0) ::fcntl(accepted, F_SETFL, flags | O_NONBLOCK);

        if (!isUnix)
        {
            int nodelay = 1;
            ::setsockopt(accepted, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
        }

        runtime.hostOutOffset[port] = 0;
        runtime.hostOutLen[port] = 0;
        receiveBlocked[port].store(false, std::memory_order_relaxed);
        int previous = runtime.connections[port].exchange(accepted, std::memory_order_acq_rel);

        CloseSocket(previous);

        if (isUnix)
        {
            LOG_INFO(Log::Category::Device, "adbpipe: hostlinkd connected to port %u (unix %s)", port,
                     activeConfig.hostlinkdSocketPath);
        }
        else
        {
            LOG_INFO(Log::Category::Device, "adbpipe: host connected to port %u (tcp %u)", port, runtime.hostPorts[port]);
        }
    }

    void ServiceReceive(Types::U32 port)
    {
        const int handle = runtime.connections[port].load(std::memory_order_acquire);

        if (handle == INVALID_SOCKET) return;

        Types::U8 buffer[TRANSFER_CHUNK_BYTES];

        Acquire();
        Types::U32 space = AdbPipe::RING_BYTES - runtime.ports[port].rxCount;
        receiveBlocked[port].store(space == 0, std::memory_order_relaxed);
        Release();

        if (space == 0) return;
        if (space > TRANSFER_CHUNK_BYTES) space = TRANSFER_CHUNK_BYTES;

        const ssize_t received = ::recv(handle, buffer, space, 0);

        if (received == 0)
        {
            DropConnection(port);
            LOG_INFO(Log::Category::Device, "adbpipe: host closed port %u", port);
            return;
        }

        if (received < 0)
        {
            if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)
            {
                DropConnection(port);
                LOG_INFO(Log::Category::Device, "adbpipe: host read error on port %u (errno=%d)", port, errno);
            }
            return;
        }

        Acquire();

        PushReceiveLocked(runtime.ports[port], buffer, static_cast<Types::U32>(received));
        ServiceReceiveDmaLocked(port);
        UpdateInterruptLocked(port);
        Release();
    }

    void ServiceTransmit(Types::U32 port, int& lastHandle)
    {
        const int handle = runtime.connections[port].load(std::memory_order_acquire);
        if (handle != lastHandle)
        {
            runtime.hostOutOffset[port] = 0;
            runtime.hostOutLen[port] = 0;
            lastHandle = handle;
        }

        if (handle == INVALID_SOCKET)
        {
            runtime.hostOutOffset[port] = 0;
            runtime.hostOutLen[port] = 0;
            Types::U8 discard[TRANSFER_CHUNK_BYTES];
            for (;;)
            {
                Acquire();
                const Types::U32 count = PopTransmitLocked(runtime.ports[port], discard, TRANSFER_CHUNK_BYTES);
                ServiceTransmitDmaLocked(port);
                Release();
                if (count == 0) break;
            }
            return;
        }

        // First flush any unsent remainder buffered from a previous EAGAIN/partial send.
        while (runtime.hostOutOffset[port] < runtime.hostOutLen[port])
        {
            const Types::U32 remaining = runtime.hostOutLen[port] - runtime.hostOutOffset[port];
            const ssize_t sent = ::send(handle, runtime.hostOutBuf[port] + runtime.hostOutOffset[port], remaining, SEND_FLAGS);
            if (sent > 0)
            {
                runtime.hostOutOffset[port] += static_cast<Types::U32>(sent);
                continue;
            }
            if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR))
            {
                return;
            }
            DropConnection(port);
            return;
        }

        runtime.hostOutOffset[port] = 0;
        runtime.hostOutLen[port] = 0;

        // Drain the guest TX ring completely (or until the host socket backpressures via EAGAIN).
        for (;;)
        {
            Acquire();
            const Types::U32 count = PopTransmitLocked(runtime.ports[port], runtime.hostOutBuf[port], AdbPipe::RING_BYTES);
            ServiceTransmitDmaLocked(port);
            Release();

            if (count == 0) return;

            Types::U32 offset = 0;
            while (offset < count)
            {
                const ssize_t sent = ::send(handle, runtime.hostOutBuf[port] + offset, count - offset, SEND_FLAGS);
                if (sent > 0)
                {
                    offset += static_cast<Types::U32>(sent);
                    continue;
                }
                if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR))
                {
                    runtime.hostOutOffset[port] = offset;
                    runtime.hostOutLen[port] = count;
                    return;
                }
                DropConnection(port);
                return;
            }
        }
    }

    void WorkerMain()
    {
        const bool hasWakePipe = runtime.txWakePipe[0] != INVALID_SOCKET;
        bool resumed = false;
        int lastTxHandle[AdbPipe::PORT_COUNT] = { INVALID_SOCKET, INVALID_SOCKET };

        while (workerRunning.load(std::memory_order_acquire))
        {
            if (workerPaused.load(std::memory_order_acquire))
            {
                workerInPause.store(true, std::memory_order_release);
                while (workerPaused.load(std::memory_order_acquire) &&
                       workerRunning.load(std::memory_order_acquire))
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                workerInPause.store(false, std::memory_order_release);
                resumed = true; // a restore may have left work in the rings
                continue;
            }

            pollfd waiters[AdbPipe::PORT_COUNT * 2 + 1];
            Types::U32 waiterCount = 0;
            Types::U32 listenerIndex[AdbPipe::PORT_COUNT];
            Types::U32 connectionIndex[AdbPipe::PORT_COUNT];
            Types::U32 wakeIndex = AdbPipe::PORT_COUNT * 2 + 1;
            int pollTimeout = hasWakePipe ? WAKE_POLL_TIMEOUT_MILLISECONDS : POLL_TIMEOUT_MILLISECONDS;

            for (Types::U32 port = 0; port < AdbPipe::PORT_COUNT; ++port)
            {
                if (ServiceReceiveGap(port)) pollTimeout = std::min(pollTimeout, 1);

                listenerIndex[port] = AdbPipe::PORT_COUNT * 2 + 1;
                connectionIndex[port] = AdbPipe::PORT_COUNT * 2 + 1;

                if (runtime.listeners[port] != INVALID_SOCKET)
                {
                    waiters[waiterCount].fd = runtime.listeners[port];
                    waiters[waiterCount].events = POLLIN;
                    waiters[waiterCount].revents = 0;
                    listenerIndex[port] = waiterCount;
                    ++waiterCount;
                }

                const int handle = runtime.connections[port].load(std::memory_order_acquire);

                if (handle != INVALID_SOCKET)
                {
                    waiters[waiterCount].fd = handle;
                    // Without room in the ring, waiting bytes would end every poll at once.
                    const bool blocked = receiveBlocked[port].load(std::memory_order_relaxed);
                    waiters[waiterCount].events = blocked ? 0 : POLLIN;
                    if (blocked) pollTimeout = std::min(pollTimeout, WAKE_BLOCKED_TIMEOUT_MILLISECONDS);
                    if (runtime.hostOutOffset[port] < runtime.hostOutLen[port])
                    {
                        waiters[waiterCount].events |= POLLOUT;
                    }
                    waiters[waiterCount].revents = 0;
                    connectionIndex[port] = waiterCount;
                    ++waiterCount;
                }
            }

            if (runtime.txWakePipe[0] != INVALID_SOCKET)
            {
                waiters[waiterCount].fd = runtime.txWakePipe[0];
                waiters[waiterCount].events = POLLIN;
                waiters[waiterCount].revents = 0;
                wakeIndex = waiterCount;
                ++waiterCount;
            }

            if (resumed) pollTimeout = 0;
            resumed = false;

            if (waiterCount != 0) ::poll(waiters, waiterCount, pollTimeout);
            else std::this_thread::sleep_for(std::chrono::milliseconds(pollTimeout));

            if (wakeIndex < waiterCount && (waiters[wakeIndex].revents & POLLIN) != 0)
            {
                DrainTxWake();
            }
            txWakePending.store(false, std::memory_order_release);

            for (Types::U32 port = 0; port < AdbPipe::PORT_COUNT; ++port)
            {
                if (listenerIndex[port] < waiterCount && (waiters[listenerIndex[port]].revents & POLLIN) != 0)
                {
                    ServiceAccept(port);
                }

                if (connectionIndex[port] < waiterCount)
                {
                    const short revents = waiters[connectionIndex[port]].revents;

                    if ((revents & (POLLHUP | POLLERR | POLLNVAL)) != 0)
                    {
                        DropConnection(port);
                    }
                    else if ((revents & POLLIN) != 0 || receiveBlocked[port].load(std::memory_order_relaxed))
                    {
                        ServiceReceive(port);
                    }
                }

                ServiceTransmit(port, lastTxHandle[port]);
            }
        }
    }

    const char* const GUEST_DEBUG_PROP =
        "ro.adb.secure=0\n"
        "ro.console.enable=1\n"
        "ro.debuggable=1\n";

    struct OverlayFile
    {
        const char* name;
        const char* text;
        Types::U32 mode;
    };

    Types::U8 hostKey[AdbPipe::ADB_KEY_MAX_BYTES + 1];
    Types::U32 hostKeyLength = 0;
    bool hostKeyLoaded = false;
    bool hostTransportRequested = false;
    bool hostlinkdRequested = false;
    char hostlinkdSocketConfigured[AdbPipe::HOSTLINKD_SOCKET_PATH_MAX] = {};

    void LoadHostKey()
    {
        hostKeyLoaded = true;
        hostKeyLength = 0;
        hostKey[0] = 0;

        char path[512];

        if (!AdbPipe::HostKeyPath(path, sizeof(path))) return;

        const int descriptor = ::open(path, O_RDONLY);

        if (descriptor < 0) return;

        const ssize_t read = ::read(descriptor, hostKey, AdbPipe::ADB_KEY_MAX_BYTES);

        ::close(descriptor);

        if (read <= 0) return;

        hostKeyLength = static_cast<Types::U32>(read);
        hostKey[hostKeyLength] = 0;
    }

    const Types::U8* HostKeyBytes(Types::U32& length)
    {
        if (!hostKeyLoaded) LoadHostKey();

        length = hostKeyLength;

        return hostKey;
    }

    void WriteHexField(Types::U8* destination, Types::U32 value)
    {
        static const char DIGITS[] = "0123456789ABCDEF";

        for (Types::U32 index = 0; index < AdbPipe::CPIO_FIELD_DIGITS; ++index)
        {
            const Types::U32 shift = (AdbPipe::CPIO_FIELD_DIGITS - 1 - index) * 4;

            destination[index] = static_cast<Types::U8>(DIGITS[(value >> shift) & 0xFu]);
        }
    }

    Types::U32 AlignUpTo4(Types::U32 value)
    {
        return (value + 3u) & ~3u;
    }

    Types::U32 EmitCpioEntry(Types::U8* destination, Types::U32 capacity, Types::U32 offset, const char* name, Types::U32 mode,
                             Types::U32 inode, const Types::U8* body, Types::U32 bodyLength)
    {
        const Types::U32 nameLength = static_cast<Types::U32>(std::strlen(name)) + 1;
        const Types::U32 headerSpan = AlignUpTo4(AdbPipe::CPIO_HEADER_BYTES + nameLength);
        const Types::U32 bodySpan = AlignUpTo4(bodyLength);

        if (offset + headerSpan + bodySpan > capacity) return 0;

        Types::U8* entry = destination + offset;

        std::memset(entry, 0, headerSpan + bodySpan);
        std::memcpy(entry, AdbPipe::CPIO_MAGIC, 6);

        const Types::U32 fields[13] = { inode, mode, 0, 0, 1, 0, bodyLength, 0, 0, 0, 0, nameLength, 0 };

        for (Types::U32 index = 0; index < 13; ++index)
        {
            WriteHexField(entry + 6 + index * AdbPipe::CPIO_FIELD_DIGITS, fields[index]);
        }

        std::memcpy(entry + AdbPipe::CPIO_HEADER_BYTES, name, nameLength);

        if (bodyLength != 0) std::memcpy(entry + headerSpan, body, bodyLength);

        return headerSpan + bodySpan;
    }

    Types::U32 EnvironmentPortBase()
    {
        const char* text = std::getenv(AdbPipe::HOST_PORT_ENV);

        if (!text || text[0] == 0) return AdbPipe::DEFAULT_HOST_PORT_BASE;

        char* end = nullptr;
        const unsigned long parsed = std::strtoul(text, &end, 10);

        if (end == text || parsed == 0 || parsed > 65000) return AdbPipe::DEFAULT_HOST_PORT_BASE;

        return static_cast<Types::U32>(parsed);
    }

    bool EnvironmentEnabled()
    {
        const char* text = std::getenv(AdbPipe::ENABLE_ENV);

        if (!text || text[0] == 0) return hostTransportRequested;

        return !(text[0] == '0' && text[1] == 0);
    }

    bool EnvironmentBootstrapRequested()
    {
        const char* text = std::getenv(AdbPipe::BOOTSTRAP_ENV);

        return text != nullptr && text[0] != 0;
    }

    void LoadBootstrap()
    {
        const char* text = std::getenv(AdbPipe::BOOTSTRAP_ENV);

        if (!text || text[0] == 0) text = AdbPipe::DEFAULT_BOOTSTRAP;

        Types::U32 length = 0;

        while (text[length] != 0 && length < AdbPipe::BOOTSTRAP_BYTES - 2) ++length;

        std::memcpy(runtime.bootstrap, text, length);

        if (length == 0 || runtime.bootstrap[length - 1] != '\n')
        {
            runtime.bootstrap[length] = '\n';
            ++length;
        }

        runtime.bootstrap[length] = 0;
        runtime.bootstrapLength = length;
    }
}

AdbPipe::Config AdbPipe::DefaultConfig()
{
    AdbPipe::Config config;

    config.base[AdbPipe::SHELL_PORT] = AdbPipe::PORT0_BASE;
    config.base[AdbPipe::STREAM_PORT] = AdbPipe::PORT1_BASE;
    config.interruptId[AdbPipe::SHELL_PORT] = AdbPipe::PORT0_INTERRUPT;
    config.interruptId[AdbPipe::STREAM_PORT] = AdbPipe::PORT1_INTERRUPT;
    config.hostPortBase = EnvironmentPortBase();
    config.listenOnHost = EnvironmentEnabled();
    config.injectBootstrap = EnvironmentEnabled() && EnvironmentBootstrapRequested();
    const char* hlEnv = std::getenv(AdbPipe::HOSTLINKD_SOCKET_ENV);
    const char* hlPath = (hostlinkdSocketConfigured[0] != '\0') ? hostlinkdSocketConfigured : hlEnv;
    config.listenHostlinkd = hostlinkdRequested || (hlPath != nullptr && hlPath[0] != '\0');
    std::memset(config.hostlinkdSocketPath, 0, sizeof(config.hostlinkdSocketPath));
    if (hlPath && hlPath[0] != '\0')
    {
        std::snprintf(config.hostlinkdSocketPath, sizeof(config.hostlinkdSocketPath), "%s", hlPath);
    }

    return config;
}

void AdbPipe::SetHostTransport(bool enabled)
{
    hostTransportRequested = enabled;
}

bool AdbPipe::HostTransportEnabled()
{
    return hostTransportRequested;
}

void AdbPipe::SetHostlinkdTransport(bool enabled, const char* socketPath)
{
    hostlinkdRequested = enabled;
    std::memset(hostlinkdSocketConfigured, 0, sizeof(hostlinkdSocketConfigured));
    if (enabled && socketPath && socketPath[0] != '\0')
    {
        std::snprintf(hostlinkdSocketConfigured, sizeof(hostlinkdSocketConfigured), "%s", socketPath);
    }
}

bool AdbPipe::HostlinkdTransportEnabled()
{
    return hostlinkdRequested;
}

const char* AdbPipe::HostlinkdSocketPath()
{
    if (hostlinkdSocketConfigured[0] != '\0') return hostlinkdSocketConfigured;
    const char* hlEnv = std::getenv(AdbPipe::HOSTLINKD_SOCKET_ENV);
    return (hlEnv && hlEnv[0] != '\0') ? hlEnv : nullptr;
}

bool AdbPipe::HostKeyPath(char* destination, Types::U32 capacity)
{
    if (!destination || capacity == 0) return false;

    destination[0] = 0;

    const char* home = std::getenv("HOME");

    if (!home || home[0] == 0) return false;

    const Types::U32 homeLength = static_cast<Types::U32>(std::strlen(home));
    const Types::U32 tailLength = static_cast<Types::U32>(std::strlen(AdbPipe::HOST_KEY_RELATIVE_PATH));

    if (homeLength + tailLength + 1 > capacity) return false;

    std::memcpy(destination, home, homeLength);
    std::memcpy(destination + homeLength, AdbPipe::HOST_KEY_RELATIVE_PATH, tailLength + 1);

    return true;
}

Types::U32 AdbPipe::BuildRamdiskOverlay(Types::U8* destination, Types::U32 capacity)
{
    if (!destination || capacity == 0) return 0;

    Types::U32 keyLength = 0;
    const Types::U8* key = HostKeyBytes(keyLength);

    const OverlayFile files[AdbPipe::RAMDISK_OVERLAY_FILE_COUNT] = {
        { "adb_debug.prop", GUEST_DEBUG_PROP, AdbPipe::CPIO_MODE_FILE },
        { "adb_keys", nullptr, AdbPipe::CPIO_MODE_FILE },
        { "force_debuggable", "", AdbPipe::CPIO_MODE_FILE }
    };

    const Types::U32 prefixLength = static_cast<Types::U32>(std::strlen(AdbPipe::FIRST_STAGE_PREFIX));
    Types::U32 offset = 0;
    Types::U32 inode = 1;

    for (Types::U32 pass = 0; pass < 2; ++pass)
    {
        for (Types::U32 index = 0; index < AdbPipe::RAMDISK_OVERLAY_FILE_COUNT; ++index)
        {
            char name[128];
            Types::U32 nameLength = 0;

            if (pass == 1)
            {
                std::memcpy(name, AdbPipe::FIRST_STAGE_PREFIX, prefixLength);
                nameLength = prefixLength;
            }

            const Types::U32 leaf = static_cast<Types::U32>(std::strlen(files[index].name));

            if (nameLength + leaf + 1 > sizeof(name)) return 0;

            std::memcpy(name + nameLength, files[index].name, leaf + 1);

            const Types::U8* body = files[index].text ? reinterpret_cast<const Types::U8*>(files[index].text) : key;
            const Types::U32 bodyLength =
                files[index].text ? static_cast<Types::U32>(std::strlen(files[index].text)) : keyLength;

            const Types::U32 written =
                EmitCpioEntry(destination, capacity, offset, name, files[index].mode, inode, body, bodyLength);

            if (written == 0) return 0;

            offset = offset + written;
            inode = inode + 1;
        }
    }

    const Types::U32 trailer =
        EmitCpioEntry(destination, capacity, offset, AdbPipe::CPIO_TRAILER_NAME, 0, 0, nullptr, 0);

    if (trailer == 0) return 0;

    return offset + trailer;
}

Types::Status AdbPipe::Initialise(const AdbPipe::Config& config)
{
    if (initialised || worker) AdbPipe::Shutdown();

    activeConfig = config;

    for (Types::U32 port = 0; port < AdbPipe::PORT_COUNT; ++port)
    {
        runtime.lines[port] = Irq::INVALID_LINE;
        runtime.listeners[port] = INVALID_SOCKET;
        runtime.listenerIsUnix[port] = false;
        runtime.connections[port].store(INVALID_SOCKET, std::memory_order_release);
        runtime.hostPorts[port] = config.hostPortBase + port;
        runtime.hostOutOffset[port] = 0;
        runtime.hostOutLen[port] = 0;
    }
    runtime.txWakePipe[0] = INVALID_SOCKET;
    runtime.txWakePipe[1] = INVALID_SOCKET;
    txWakePending.store(false, std::memory_order_release);

    LoadBootstrap();

    Acquire();
    ClearAllLocked();
    Release();

    for (Types::U32 port = 0; port < AdbPipe::PORT_COUNT; ++port)
    {
        runtime.lines[port] = Irq::Allocate(Gic::SPI_BASE + config.interruptId[port],
                                            port == AdbPipe::SHELL_PORT ? "adbpipe0" : "adbpipe1");

        if (runtime.lines[port] == Irq::INVALID_LINE)
        {
            LOG_WARN(Log::Category::Device, "adbpipe: no interrupt line available for port %u", port);
        }
    }

    {
        for (Types::U32 port = 0; port < AdbPipe::PORT_COUNT; ++port)
        {
            Mmio::Region region;
            region.base = config.base[port];
            region.size = AdbPipe::REGION_SIZE;
            region.read = MmioRead;
            region.write = MmioWrite;
            region.context = reinterpret_cast<void*>(static_cast<Types::U64>(port));
            region.name = port == AdbPipe::SHELL_PORT ? "adbpipe0" : "adbpipe1";

            const Types::Status status = Mmio::Register(region);

            if (!Types::IsOk(status))
            {
                LOG_ERROR(Log::Category::Device, "adbpipe: mmio registration failed for port %u (%s)", port,
                          Types::StatusName(status));
                return status;
            }
        }
    }

    if (config.listenOnHost || config.listenHostlinkd)
    {
        if (config.listenHostlinkd)
        {
            if (config.hostlinkdSocketPath[0] == '\0')
            {
                LOG_ERROR(Log::Category::Device, "adbpipe: --hostlinkd requires a private Unix socket path");
                return Types::Status::InvalidArgument;
            }
            runtime.listeners[AdbPipe::STREAM_PORT] = OpenUnixListener(config.hostlinkdSocketPath);
            if (runtime.listeners[AdbPipe::STREAM_PORT] == INVALID_SOCKET)
            {
                LOG_ERROR(Log::Category::Device, "adbpipe: failed to bind private hostlinkd socket %s",
                          config.hostlinkdSocketPath);
                return Types::Status::Fault;
            }
            runtime.listenerIsUnix[AdbPipe::STREAM_PORT] = true;
            if (::pipe(runtime.txWakePipe) == 0)
            {
                for (int i = 0; i < 2; ++i)
                {
                    ::fcntl(runtime.txWakePipe[i], F_SETFD, FD_CLOEXEC);
                    const int flags = ::fcntl(runtime.txWakePipe[i], F_GETFL, 0);
                    if (flags >= 0) ::fcntl(runtime.txWakePipe[i], F_SETFL, flags | O_NONBLOCK);
                }
            }
            else
            {
                runtime.txWakePipe[0] = INVALID_SOCKET;
                runtime.txWakePipe[1] = INVALID_SOCKET;
            }
            LOG_INFO(Log::Category::Device, "adbpipe: port %u (hostlinkd) listening on unix %s (mode 0700)",
                     AdbPipe::STREAM_PORT, config.hostlinkdSocketPath);
        }

        if (config.listenOnHost)
        {
            for (Types::U32 port = 0; port < AdbPipe::PORT_COUNT; ++port)
            {
                if (config.listenHostlinkd && port == AdbPipe::STREAM_PORT) continue;

                runtime.listeners[port] = OpenListener(runtime.hostPorts[port]);

                if (runtime.listeners[port] == INVALID_SOCKET)
                {
                    LOG_WARN(Log::Category::Device, "adbpipe: could not listen on 127.0.0.1:%u, port %u is guest only",
                             runtime.hostPorts[port], port);
                }
                else
                {
                    LOG_INFO(Log::Category::Device, "adbpipe: port %u listening on 127.0.0.1:%u", port,
                             runtime.hostPorts[port]);
                }
            }
        }

        workerRunning.store(true, std::memory_order_release);
        worker = new std::thread(WorkerMain);
    }

    initialised = true;

    LOG_INFO(Log::Category::Device, "adbpipe: geni uart at 0x%llx irq %u and 0x%llx irq %u",
             static_cast<unsigned long long>(config.base[0]), config.interruptId[0],
             static_cast<unsigned long long>(config.base[1]), config.interruptId[1]);

    return Types::Status::Ok;
}

void AdbPipe::Shutdown()
{
    workerRunning.store(false, std::memory_order_release);
    workerPaused.store(false, std::memory_order_release);
    SignalTxWake();

    if (worker)
    {
        if (worker->joinable()) worker->join();

        delete worker;
        worker = nullptr;
    }

    for (Types::U32 port = 0; port < AdbPipe::PORT_COUNT; ++port)
    {
        DropConnection(port);
        CloseListener(port);

        if (runtime.lines[port] != Irq::INVALID_LINE) Irq::SetLevel(runtime.lines[port], false);

        runtime.lines[port] = Irq::INVALID_LINE;
    }

    CloseSocket(runtime.txWakePipe[0]);
    CloseSocket(runtime.txWakePipe[1]);
    txWakePending.store(false, std::memory_order_release);

    Acquire();
    ClearAllLocked();
    Release();

    initialised = false;
}

void AdbPipe::Reset()
{
    Acquire();
    ClearAllLocked();

    for (Types::U32 port = 0; port < AdbPipe::PORT_COUNT; ++port)
    {
        UpdateInterruptLocked(port);
    }

    Release();
}

bool AdbPipe::IsInitialised()
{
    return initialised;
}

Types::U32 AdbPipe::RegionCount()
{
    return AdbPipe::PORT_COUNT;
}

Irq::Line AdbPipe::InterruptLine(Types::U32 port)
{
    if (!ValidPort(port)) return Irq::INVALID_LINE;

    return runtime.lines[port];
}

bool AdbPipe::InterruptPending(Types::U32 port)
{
    if (!ValidPort(port)) return false;
    if (runtime.lines[port] == Irq::INVALID_LINE) return false;

    return Irq::CurrentLevel(runtime.lines[port]);
}

Types::U64 AdbPipe::Read(Types::U32 port, Types::U64 offset, Types::AccessSize size, Types::Status& status)
{
    status = Types::Status::Ok;

    if (!ValidPort(port) || offset >= AdbPipe::REGION_SIZE)
    {
        status = Types::Status::Unmapped;
        return 0;
    }

    const Types::U64 aligned = offset & ~static_cast<Types::U64>(3);

    Acquire();
    const bool wasInGap = receiveGapEnd[port].load(std::memory_order_relaxed) != 0u;
    const Types::U64 value = ReadLocked(port, aligned);
    const bool shouldWake = ReceiveUnblockedLocked(port) || (!wasInGap && receiveGapEnd[port].load(std::memory_order_relaxed) != 0u);
    Release();

    if (shouldWake) SignalTxWake();

    return value;
}

void AdbPipe::Write(Types::U32 port, Types::U64 offset, Types::U64 value, Types::AccessSize size,
                    Types::Status& status)
{
    status = Types::Status::Ok;

    if (!ValidPort(port) || offset >= AdbPipe::REGION_SIZE)
    {
        status = Types::Status::Unmapped;
        return;
    }

    const Types::U64 aligned = offset & ~static_cast<Types::U64>(3);

    Acquire();
    WriteLocked(port, aligned, static_cast<Types::U32>(value & 0xFFFFFFFFull));
    // The driver announces a length and then fills the FIFO word by word. Wake for the whole transfer, not for its first word.
    const AdbPipe::PortState& state = runtime.ports[port];
    const bool shouldWake = (state.txCount != 0 && (state.txRemaining == 0 || state.txCount >= AdbPipe::RING_BYTES / 2)) ||
                            ReceiveUnblockedLocked(port);
    Release();

    if (shouldWake) SignalTxWake();
}

Types::U32 AdbPipe::PushReceive(Types::U32 port, const Types::U8* bytes, Types::U32 count)
{
    if (!ValidPort(port) || !bytes) return 0;

    Acquire();
    const Types::U32 accepted = PushReceiveLocked(runtime.ports[port], bytes, count);
    ServiceReceiveDmaLocked(port);
    UpdateInterruptLocked(port);
    Release();

    return accepted;
}

Types::U32 AdbPipe::PopTransmit(Types::U32 port, Types::U8* bytes, Types::U32 capacity)
{
    if (!ValidPort(port) || !bytes) return 0;

    Acquire();
    const Types::U32 produced = PopTransmitLocked(runtime.ports[port], bytes, capacity);
    ServiceTransmitDmaLocked(port);
    Release();

    return produced;
}

Types::U32 AdbPipe::ReceiveCount(Types::U32 port)
{
    if (!ValidPort(port)) return 0;

    Acquire();
    const Types::U32 count = runtime.ports[port].rxCount;
    Release();

    return count;
}

Types::U32 AdbPipe::ReceiveSpace(Types::U32 port)
{
    if (!ValidPort(port)) return 0;

    Acquire();
    const Types::U32 count = AdbPipe::RING_BYTES - runtime.ports[port].rxCount;
    Release();

    return count;
}

Types::U32 AdbPipe::TransmitCount(Types::U32 port)
{
    if (!ValidPort(port)) return 0;

    Acquire();
    const Types::U32 count = runtime.ports[port].txCount;
    Release();

    return count;
}

Types::U64 AdbPipe::BytesToGuest(Types::U32 port)
{
    if (!ValidPort(port)) return 0;

    return runtime.ports[port].bytesToGuest;
}

Types::U64 AdbPipe::BytesFromGuest(Types::U32 port)
{
    if (!ValidPort(port)) return 0;

    return runtime.ports[port].bytesFromGuest;
}

Types::U32 AdbPipe::BootstrapInjections()
{
    return runtime.bootstrapInjections;
}

const char* AdbPipe::BootstrapCommand()
{
    return runtime.bootstrap;
}

Types::U32 AdbPipe::HostPort(Types::U32 port)
{
    if (!ValidPort(port)) return 0;

    return runtime.hostPorts[port];
}

bool AdbPipe::HostConnected(Types::U32 port)
{
    if (!ValidPort(port)) return false;

    return runtime.connections[port].load(std::memory_order_acquire) != INVALID_SOCKET;
}

void AdbPipe::SaveState(AdbPipe::SavedState& state)
{
    Acquire();

    state.portCount = AdbPipe::PORT_COUNT;
    state.bootstrapInjections = runtime.bootstrapInjections;
    state.promptLength = runtime.promptLength;
    state.reserved = 0;

    std::memcpy(state.promptWindow, runtime.promptWindow, sizeof(state.promptWindow));

    for (Types::U32 port = 0; port < AdbPipe::PORT_COUNT; ++port)
    {
        state.ports[port] = runtime.ports[port];
    }

    Release();
}

bool AdbPipe::RestoreState(const AdbPipe::SavedState& state)
{
    if (state.portCount != AdbPipe::PORT_COUNT) return false;
    if (state.promptLength > AdbPipe::PROMPT_WINDOW_BYTES) return false;
    if (state.bootstrapInjections > AdbPipe::BOOTSTRAP_MAX_INJECTIONS) return false;

    for (Types::U32 port = 0; port < AdbPipe::PORT_COUNT; ++port)
    {
        const AdbPipe::PortState& saved = state.ports[port];

        if (saved.rxHead >= AdbPipe::RING_BYTES) return false;
        if (saved.rxTail >= AdbPipe::RING_BYTES) return false;
        if (saved.txHead >= AdbPipe::RING_BYTES) return false;
        if (saved.txTail >= AdbPipe::RING_BYTES) return false;
        if (saved.rxCount > AdbPipe::RING_BYTES) return false;
        if (saved.txCount > AdbPipe::RING_BYTES) return false;
        if (saved.interruptLevel > 1) return false;
    }

    Acquire();

    runtime.bootstrapInjections = state.bootstrapInjections;
    runtime.promptLength = state.promptLength;

    std::memcpy(runtime.promptWindow, state.promptWindow, sizeof(runtime.promptWindow));

    for (Types::U32 port = 0; port < AdbPipe::PORT_COUNT; ++port)
    {
        runtime.ports[port] = state.ports[port];
        runtime.dma[port] = {};
        receiveBurst[port] = 0;
        receiveGapEnd[port].store(0u);
        runtime.hostOutOffset[port] = 0;
        runtime.hostOutLen[port] = 0;
        UpdateInterruptLocked(port);
    }

    Release();

    for (Types::U32 port = 0; port < AdbPipe::PORT_COUNT; ++port)
    {
        DropConnection(port);
    }

    return true;
}

bool AdbPipe::UsesDma()
{
    for (const AdbPipe::PortState& port : runtime.ports)
    {
        if (port.dmaModeEnable != 0) return true;
    }

    return false;
}

void AdbPipe::SaveDmaState(AdbPipe::SavedDmaState& state)
{
    Acquire();
    std::copy(std::begin(runtime.dma), std::end(runtime.dma), state.ports);
    Release();
}

void AdbPipe::RestoreDmaState(const AdbPipe::SavedDmaState& state)
{
    Acquire();
    for (Types::U32 port = 0; port < AdbPipe::PORT_COUNT; ++port)
    {
        runtime.dma[port] = state.ports[port];
        runtime.dma[port].txLength = std::min(runtime.dma[port].txLength, AdbPipe::RING_BYTES);
        UpdateInterruptLocked(port);
    }
    Release();
}

void AdbPipe::PauseWorker(bool paused)
{
    workerPaused.store(paused, std::memory_order_release);
    if (!paused) return;

    SignalTxWake();
    if (!worker || !workerRunning.load(std::memory_order_acquire)) return;

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (!workerInPause.load(std::memory_order_acquire) &&
           workerRunning.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
}
