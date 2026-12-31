#include "Log.hpp"

#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <unistd.h>

static constexpr Types::U32 LINE_CAPACITY = 1024;
static constexpr Types::U32 BUFFER_CAPACITY = PIPE_BUF < 2048 ? 2048 : static_cast<Types::U32>(PIPE_BUF);
static pthread_mutex_t writeLock = PTHREAD_MUTEX_INITIALIZER;
static constexpr Types::U32 LEVEL_COUNT = 5;
static constexpr Types::U32 CATEGORY_COUNT = static_cast<Types::U32>(Log::Category::Count);
static constexpr Types::U32 CATEGORY_NAME_WIDTH = 10;
static constexpr Types::U32 WRITE_STALL_LIMIT = 400;
static constexpr int WRITE_STALL_TIMEOUT_MS = 25;
static constexpr int INVALID_DESCRIPTOR = -1;
static constexpr Types::U32 QUEUE_CAPACITY = 1u << 20;
static constexpr Types::U32 QUEUE_WAIT_SLICE_MS = 20;
static constexpr Types::U64 FLUSH_LIMIT_MS = 250; // callers may hold the device lock while the guest runs
static constexpr Types::U64 NO_LIMIT = ~Types::U64(0);

static constexpr const char* UNKNOWN_NAME = "Unknown";
static constexpr const char TRUNCATION_MARKER[] = "[TRUNCATED]";
static constexpr Types::U32 TRUNCATION_MARKER_LENGTH = sizeof(TRUNCATION_MARKER) - 1;
static constexpr const char WRITE_FAILURE_NOTICE[] = "Log: output descriptor rejected a write, log data was dropped\n";

static constexpr const char* LEVEL_NAMES[] =
{
    "ERROR",
    "WARN ",
    "INFO ",
    "DEBUG",
    "TRACE"
};

static constexpr const char* CATEGORY_NAMES[] =
{
    "General",
    "Cpu",
    "Decoder",
    "Mmu",
    "Memory",
    "Mmio",
    "Irq",
    "Gic",
    "Timer",
    "Smc",
    "Device",
    "Diff",
    "Machine"
};

static_assert(sizeof(LEVEL_NAMES) / sizeof(LEVEL_NAMES[0]) == LEVEL_COUNT, "LEVEL_NAMES must name every Log::Level");
static_assert(sizeof(CATEGORY_NAMES) / sizeof(CATEGORY_NAMES[0]) == CATEGORY_COUNT, "CATEGORY_NAMES must name every Log::Category");
static_assert(CATEGORY_COUNT <= 32, "Config::enabledCategories is a 32 bit mask and cannot address more categories");
static_assert(BUFFER_CAPACITY >= LINE_CAPACITY * 2, "BUFFER_CAPACITY must hold more than one whole line");
static_assert(LINE_CAPACITY > TRUNCATION_MARKER_LENGTH + 1, "LINE_CAPACITY must leave room for the truncation marker");

static std::atomic<Types::U32> activeCategoryMask { 0 };
static std::atomic<Types::U32> activeMaxLevel { 0 };
static std::atomic<Types::U32> nextThreadOrdinal { 0 };
static std::atomic<Types::U64> droppedByteCount { 0 };
static std::atomic<bool> reportedWriteFailure { false };

static pthread_rwlock_t descriptorLock = PTHREAD_RWLOCK_INITIALIZER;
static int outputDescriptor = STDERR_FILENO;
static bool ownsDescriptor = false;

struct LogThreadBuffer
{
    char data[BUFFER_CAPACITY];
    Types::U32 used;
    Types::U32 ordinal;
    bool hasOrdinal;
    bool registered;
    LogThreadBuffer* next;
    LogThreadBuffer* previous;
    pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;

    LogThreadBuffer();
    ~LogThreadBuffer();
};

static pthread_mutex_t registryLock = PTHREAD_MUTEX_INITIALIZER;
static LogThreadBuffer* registryHead = nullptr;

static thread_local LogThreadBuffer threadBuffer;

static void ReportWriteFailure(int descriptor, Types::U32 length)
{
    droppedByteCount.fetch_add(length, std::memory_order_relaxed);

    if (reportedWriteFailure.exchange(true, std::memory_order_relaxed)) return;
    if (descriptor == STDERR_FILENO) return;

    ssize_t ignored = ::write(STDERR_FILENO, WRITE_FAILURE_NOTICE, sizeof(WRITE_FAILURE_NOTICE) - 1);
    static_cast<void>(ignored);
}

static bool WaitForWritable(int descriptor)
{
    pollfd waiter;
    waiter.fd = descriptor;
    waiter.events = POLLOUT;
    waiter.revents = 0;

    int ready = ::poll(&waiter, 1, WRITE_STALL_TIMEOUT_MS);
    if (ready < 0 && errno != EINTR) return false;
    if (ready > 0 && (waiter.revents & (POLLERR | POLLNVAL)) != 0) return false;

    return true;
}

static bool WriteAllUnlocked(int descriptor, const char* data, Types::U32 length)
{
    Types::U32 written = 0;
    Types::U32 stalls = 0;

    while (written < length)
    {
        ssize_t result = ::write(descriptor, data + written, static_cast<size_t>(length - written));
        if (result > 0)
        {
            written += static_cast<Types::U32>(result);
            stalls = 0;
            continue;
        }

        if (result == 0)
        {
            if (++stalls > WRITE_STALL_LIMIT) return false;
            continue;
        }

        if (errno == EINTR) continue;

        if (errno == EAGAIN || errno == EWOULDBLOCK)
        {
            if (++stalls > WRITE_STALL_LIMIT) return false;
            if (!WaitForWritable(descriptor)) return false;
            continue;
        }

        return false;
    }

    return true;
}

static bool WriteAll(int descriptor, const char* data, Types::U32 length)
{
    // Darwin's PIPE_BUF is smaller than a complete log line. Serialize complete writes.
    pthread_mutex_lock(&writeLock);
    const bool ok = WriteAllUnlocked(descriptor, data, length);
    pthread_mutex_unlock(&writeLock);
    return ok;
}

static void Deliver(const char* data, Types::U32 length)
{
    ::pthread_rwlock_rdlock(&descriptorLock);

    int descriptor = outputDescriptor;
    bool delivered = descriptor != INVALID_DESCRIPTOR && WriteAll(descriptor, data, length);

    ::pthread_rwlock_unlock(&descriptorLock);

    if (!delivered) ReportWriteFailure(descriptor, length);
}

// A write to a log file can block for as long as the disk is busy, half a minute after a snapshot. Threads that log may hold the device
// lock, so only the writer thread writes. It takes one half of the queue while the others fill the other half. Static storage without
// destructors: the log still runs while the process exits.
static pthread_mutex_t queueLock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t queueFilled = PTHREAD_COND_INITIALIZER;
static pthread_cond_t queueWritten = PTHREAD_COND_INITIALIZER;
static char queueHalves[2][QUEUE_CAPACITY];
static Types::U32 queueHalf = 0;
static Types::U32 queueUsed = 0;
static Types::U64 queueDroppedLines = 0;
static Types::U64 queueTaken = 0;   // halves the writer has taken
static Types::U64 queueDone = 0;    // halves the writer has finished with
static bool writerStarted = false;
static bool writesDirectly = false; // without a writer thread, or once the process exits

static void* RunWriter(void*)
{
    ::pthread_mutex_lock(&queueLock);
    for (;;)
    {
        while (queueUsed == 0 && queueDroppedLines == 0) ::pthread_cond_wait(&queueFilled, &queueLock);

        const char* data = queueHalves[queueHalf];
        const Types::U32 length = queueUsed;
        const Types::U64 dropped = queueDroppedLines;
        queueHalf ^= 1u;
        queueUsed = 0;
        queueDroppedLines = 0;
        ++queueTaken;
        ::pthread_mutex_unlock(&queueLock);

        if (length != 0) Deliver(data, length);
        if (dropped != 0)
        {
            char notice[96];
            const int size = std::snprintf(notice, sizeof(notice), "Log: %llu lines were dropped here, the output was too slow\n",
                                           static_cast<unsigned long long>(dropped));
            Deliver(notice, static_cast<Types::U32>(size));
        }

        ::pthread_mutex_lock(&queueLock);
        ++queueDone;
        ::pthread_cond_broadcast(&queueWritten);
    }
    return nullptr;
}

static Types::U64 MonotonicMillis()
{
    timespec now;
    ::clock_gettime(CLOCK_MONOTONIC, &now);
    return static_cast<Types::U64>(now.tv_sec) * 1000u + static_cast<Types::U64>(now.tv_nsec) / 1000000u;
}

// Waits until all that was in the queue at the time of the call has been written.
static void WaitForWriter(Types::U64 limitMs)
{
    const Types::U64 started = MonotonicMillis();

    ::pthread_mutex_lock(&queueLock);
    const Types::U64 target = queueTaken + (queueUsed != 0 || queueDroppedLines != 0 ? 1 : 0);
    while (writerStarted && queueDone < target && (limitMs == NO_LIMIT || MonotonicMillis() - started < limitMs))
    {
        timespec wake;
        ::clock_gettime(CLOCK_REALTIME, &wake);
        wake.tv_nsec += static_cast<long>(QUEUE_WAIT_SLICE_MS) * 1000000;
        if (wake.tv_nsec >= 1000000000)
        {
            ++wake.tv_sec;
            wake.tv_nsec -= 1000000000;
        }
        ::pthread_cond_timedwait(&queueWritten, &queueLock, &wake);
    }
    ::pthread_mutex_unlock(&queueLock);
}

static void FinishAtExit()
{
    WaitForWriter(NO_LIMIT);

    ::pthread_mutex_lock(&queueLock);
    writesDirectly = true;
    ::pthread_mutex_unlock(&queueLock);
    WaitForWriter(NO_LIMIT);
}

// A forked child has no writer thread, and the lines in the queue are the parent's. It starts its own writer when it logs.
static void BeforeFork() { ::pthread_mutex_lock(&queueLock); }
static void AfterForkInParent() { ::pthread_mutex_unlock(&queueLock); }
static void AfterForkInChild()
{
    ::pthread_mutex_init(&writeLock, nullptr);
    ::pthread_rwlock_init(&descriptorLock, nullptr);
    ::pthread_cond_init(&queueFilled, nullptr);
    ::pthread_cond_init(&queueWritten, nullptr);
    queueUsed = 0;
    queueDroppedLines = 0;
    queueTaken = queueDone;
    writerStarted = false;
    ::pthread_mutex_unlock(&queueLock);
}

static void StartWriterLocked()
{
    sigset_t all, previous;
    sigfillset(&all); // a macro on macOS
    ::pthread_sigmask(SIG_SETMASK, &all, &previous); // signals are for the other threads

    static bool registered = false;
    if (!registered) registered = std::atexit(FinishAtExit) == 0 && ::pthread_atfork(BeforeFork, AfterForkInParent, AfterForkInChild) == 0;

    pthread_t writer;
    writerStarted = registered && ::pthread_create(&writer, nullptr, RunWriter, nullptr) == 0;
    if (writerStarted) ::pthread_detach(writer);
    else writesDirectly = true;

    ::pthread_sigmask(SIG_SETMASK, &previous, nullptr);
}

// Takes whole lines and never waits for the output.
static void Enqueue(const char* data, Types::U32 length)
{
    ::pthread_mutex_lock(&queueLock);
    if (!writerStarted && !writesDirectly) StartWriterLocked();
    const bool directly = writesDirectly;
    if (!directly)
    {
        // Once a line is gone, the later ones go too until the writer has room, so that its notice stands where they are missing.
        if (queueDroppedLines == 0 && length <= QUEUE_CAPACITY - queueUsed)
        {
            std::memcpy(queueHalves[queueHalf] + queueUsed, data, length);
            queueUsed += length;
        }
        else
        {
            for (Types::U32 index = 0; index < length; ++index) queueDroppedLines += data[index] == '\n' ? 1u : 0u;
            droppedByteCount.fetch_add(length, std::memory_order_relaxed);
        }
        ::pthread_cond_signal(&queueFilled);
    }
    ::pthread_mutex_unlock(&queueLock);

    if (directly) Deliver(data, length);
}

static void FlushBufferLocked(LogThreadBuffer& buffer)
{
    if (buffer.used == 0) return;

    Enqueue(buffer.data, buffer.used);
    buffer.used = 0;
}

static void FlushEveryBuffer(Types::U64 limitMs)
{
    ::pthread_mutex_lock(&registryLock);

    for (LogThreadBuffer* node = registryHead; node != nullptr; node = node->next)
    {
        ::pthread_mutex_lock(&node->lock);
        FlushBufferLocked(*node);
        ::pthread_mutex_unlock(&node->lock);
    }

    ::pthread_mutex_unlock(&registryLock);

    WaitForWriter(limitMs);
}

LogThreadBuffer::LogThreadBuffer() : used(0), ordinal(0), hasOrdinal(false), registered(false), next(nullptr), previous(nullptr)
{
    ::pthread_mutex_lock(&registryLock);

    next = registryHead;
    previous = nullptr;
    if (registryHead != nullptr) registryHead->previous = this;
    registryHead = this;
    registered = true;

    ::pthread_mutex_unlock(&registryLock);
}

LogThreadBuffer::~LogThreadBuffer()
{
    ::pthread_mutex_lock(&registryLock);

    if (registered)
    {
        if (previous != nullptr) previous->next = next;
        if (next != nullptr) next->previous = previous;
        if (registryHead == this) registryHead = next;
        registered = false;
        next = nullptr;
        previous = nullptr;
    }

    ::pthread_mutex_unlock(&registryLock);

    ::pthread_mutex_lock(&lock);
    FlushBufferLocked(*this);
    ::pthread_mutex_unlock(&lock);
}

static Types::U32 AppendDecimal(char* destination, Types::U64 value, Types::U32 minimumDigits)
{
    char scratch[24];
    Types::U32 count = 0;

    while (value > 0)
    {
        scratch[count++] = static_cast<char>('0' + static_cast<Types::U32>(value % 10));
        value /= 10;
    }
    while (count < minimumDigits) scratch[count++] = '0';
    if (count == 0) scratch[count++] = '0';

    for (Types::U32 index = 0; index < count; ++index) destination[index] = scratch[count - 1 - index];

    return count;
}

static Types::U32 AppendText(char* destination, const char* text, Types::U32 minimumWidth)
{
    if (text == nullptr) text = UNKNOWN_NAME;

    Types::U32 length = 0;
    while (text[length] != '\0')
    {
        destination[length] = text[length];
        ++length;
    }
    while (length < minimumWidth) destination[length++] = ' ';

    return length;
}

static Types::U32 ThreadOrdinal(LogThreadBuffer& buffer)
{
    if (buffer.hasOrdinal) return buffer.ordinal;

    buffer.ordinal = nextThreadOrdinal.fetch_add(1, std::memory_order_relaxed);
    buffer.hasOrdinal = true;

    return buffer.ordinal;
}

static Types::U32 AppendPrefix(char* destination, LogThreadBuffer& buffer, Log::Category category, Log::Level level)
{
    timespec now;
    ::clock_gettime(CLOCK_MONOTONIC, &now);

    Types::U32 length = 0;
    destination[length++] = '[';
    length += AppendDecimal(destination + length, static_cast<Types::U64>(now.tv_sec), 1);
    destination[length++] = '.';
    length += AppendDecimal(destination + length, static_cast<Types::U64>(now.tv_nsec) / 1000u, 6);
    destination[length++] = ']';
    destination[length++] = ' ';

    destination[length++] = 'T';
    length += AppendDecimal(destination + length, ThreadOrdinal(buffer), 2);
    destination[length++] = ' ';

    Types::U32 levelIndex = static_cast<Types::U32>(level);
    if (levelIndex >= LEVEL_COUNT) levelIndex = 0;
    length += AppendText(destination + length, LEVEL_NAMES[levelIndex], 0);
    destination[length++] = ' ';

    Types::U32 categoryIndex = static_cast<Types::U32>(category);
    if (categoryIndex >= CATEGORY_COUNT) categoryIndex = 0;
    length += AppendText(destination + length, CATEGORY_NAMES[categoryIndex], CATEGORY_NAME_WIDTH);

    destination[length++] = '|';
    destination[length++] = ' ';

    return length;
}

Log::Config Log::DefaultConfig()
{
    Config config;
    config.maxLevel = Level::Info;
    config.enabledCategories = Types::U32(1) << static_cast<Types::U32>(Category::General);
    config.filePath = nullptr;

    return config;
}

Types::Status Log::Initialise(const Config& config)
{
    if (static_cast<Types::U32>(config.maxLevel) >= LEVEL_COUNT) return Types::Status::InvalidArgument;

    int descriptor = STDERR_FILENO;
    bool owned = false;

    if (config.filePath != nullptr)
    {
        descriptor = ::open(config.filePath, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
        if (descriptor < 0) return errno == EACCES ? Types::Status::Permission : Types::Status::NotFound;
        owned = true;
    }

    FlushEveryBuffer(NO_LIMIT);

    ::pthread_rwlock_wrlock(&descriptorLock);

    int previousDescriptor = outputDescriptor;
    bool previousOwned = ownsDescriptor;
    outputDescriptor = descriptor;
    ownsDescriptor = owned;

    ::pthread_rwlock_unlock(&descriptorLock);

    if (previousOwned && previousDescriptor >= 0) ::close(previousDescriptor);

    activeMaxLevel.store(static_cast<Types::U32>(config.maxLevel), std::memory_order_relaxed);
    activeCategoryMask.store(config.enabledCategories, std::memory_order_release);

    return Types::Status::Ok;
}

void Log::Shutdown()
{
    activeCategoryMask.store(0, std::memory_order_release);

    FlushEveryBuffer(NO_LIMIT);

    ::pthread_rwlock_wrlock(&descriptorLock);

    int descriptor = outputDescriptor;
    bool owned = ownsDescriptor;
    outputDescriptor = INVALID_DESCRIPTOR;
    ownsDescriptor = false;

    ::pthread_rwlock_unlock(&descriptorLock);

    if (owned && descriptor >= 0) ::close(descriptor);
}

bool Log::IsEnabled(Category category, Level level)
{
    if (static_cast<Types::U32>(level) > activeMaxLevel.load(std::memory_order_relaxed)) return false;

    Types::U32 categoryIndex = static_cast<Types::U32>(category);
    if (categoryIndex >= CATEGORY_COUNT) return false;

    Types::U32 bit = Types::U32(1) << categoryIndex;

    return (activeCategoryMask.load(std::memory_order_relaxed) & bit) != 0;
}

void Log::Emit(Category category, Level level, const char* format, ...)
{
    if (!IsEnabled(category, level)) return;
    if (format == nullptr) return;

    LogThreadBuffer& buffer = threadBuffer;

    ::pthread_mutex_lock(&buffer.lock);

    if (buffer.used + LINE_CAPACITY > BUFFER_CAPACITY) FlushBufferLocked(buffer);

    char* cursor = buffer.data + buffer.used;
    Types::U32 length = AppendPrefix(cursor, buffer, category, level);

    va_list arguments;
    va_start(arguments, format);
    int formatted = ::vsnprintf(cursor + length, LINE_CAPACITY - length, format, arguments);
    va_end(arguments);

    if (formatted < 0) formatted = 0;
    if (static_cast<Types::U32>(formatted) >= LINE_CAPACITY - length)
    {
        Types::U32 markerStart = LINE_CAPACITY - 1 - TRUNCATION_MARKER_LENGTH;
        if (markerStart < length) markerStart = length;

        length = markerStart;
        while (length < LINE_CAPACITY - 1)
        {
            cursor[length] = TRUNCATION_MARKER[length - markerStart];
            ++length;
        }
    }
    else
    {
        length += static_cast<Types::U32>(formatted);
    }

    cursor[length++] = '\n';
    buffer.used += length;

    if (level <= Level::Warn) FlushBufferLocked(buffer);

    ::pthread_mutex_unlock(&buffer.lock);
}

void Log::Flush()
{
    FlushEveryBuffer(FLUSH_LIMIT_MS);
}
