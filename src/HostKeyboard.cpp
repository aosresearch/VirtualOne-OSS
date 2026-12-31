#include "HostKeyboard.hpp"

#include "Log.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <mutex>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace
{
#ifdef __APPLE__
    constexpr int SEND_FLAGS = 0;
#else
    constexpr int SEND_FLAGS = MSG_NOSIGNAL;
#endif

    constexpr std::uint32_t ADB_CNXN = 0x4E584E43u;
    constexpr std::uint32_t ADB_OPEN = 0x4E45504Fu;
    constexpr std::uint32_t ADB_OKAY = 0x59414B4Fu;
    constexpr std::uint32_t ADB_CLSE = 0x45534C43u;
    constexpr std::uint32_t ADB_WRTE = 0x45545257u;
    constexpr std::uint32_t ADB_VERSION = 0x01000000u;
    constexpr std::uint32_t ADB_MAXDATA = 65536u;
    constexpr std::uint32_t LOCAL_STREAM_ID = 1u;

    constexpr size_t MAX_QUEUED_EVENTS = 512;
    constexpr size_t MAX_TEXT_COALESCE = 512;
    constexpr size_t MAX_TEXT_BYTES = 4000;
    constexpr int CONNECT_TIMEOUT_MS = 1200;
    constexpr int IO_TIMEOUT_MS = 2500;
    constexpr int RECONNECT_BACKOFF_MS = 1500;

    enum class EventKind
    {
        KeyEvent,
        Text
    };

    struct Event
    {
        EventKind kind;
        int keyCode;
        std::string text;
    };

    struct AdbHeader
    {
        std::uint32_t command;
        std::uint32_t arg0;
        std::uint32_t arg1;
        std::uint32_t dataLength;
        std::uint32_t dataCheck;
        std::uint32_t magic;
    };

    static_assert(sizeof(AdbHeader) == 24, "ADB header must be 24 bytes");

    std::mutex gMutex;
    std::condition_variable gReady;
    std::deque<Event> gQueue;
    std::thread gWorker;
    bool gStarted = false;
    bool gStopping = false;

    std::mutex gTransportMutex;
    int gSocket = -1;
    std::uint32_t gRemoteId = 0;
    int gAdbPipeFd = -1;
    pid_t gAdbPid = -1;

    std::uint32_t Checksum(const void* data, std::uint32_t length)
    {
        const auto* bytes = static_cast<const std::uint8_t*>(data);
        std::uint32_t sum = 0;
        for (std::uint32_t i = 0; i < length; ++i) sum += bytes[i];
        return sum;
    }

    bool WaitFd(int fd, short events, int timeoutMs)
    {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
        while (true)
        {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) return false;
            const int remaining = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
            pollfd pfd = { fd, events, 0 };
            const int rc = ::poll(&pfd, 1, remaining > 0 ? remaining : 1);
            if (rc > 0) return (pfd.revents & (events | POLLERR | POLLHUP | POLLNVAL)) != 0;
            if (rc == 0) return false;
            if (errno != EINTR) return false;
        }
    }

    bool SendAll(int fd, const void* data, size_t length, int timeoutMs)
    {
        const auto* cursor = static_cast<const std::uint8_t*>(data);
        size_t sent = 0;
        while (sent < length)
        {
            if (!WaitFd(fd, POLLOUT, timeoutMs)) return false;
            const ssize_t n = ::send(fd, cursor + sent, length - sent, SEND_FLAGS);
            if (n > 0)
            {
                sent += static_cast<size_t>(n);
                continue;
            }
            if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            return false;
        }
        return true;
    }

    bool RecvAll(int fd, void* data, size_t length, int timeoutMs)
    {
        auto* cursor = static_cast<std::uint8_t*>(data);
        size_t got = 0;
        while (got < length)
        {
            if (!WaitFd(fd, POLLIN, timeoutMs)) return false;
            const ssize_t n = ::recv(fd, cursor + got, length - got, 0);
            if (n > 0)
            {
                got += static_cast<size_t>(n);
                continue;
            }
            if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) continue;
            return false;
        }
        return true;
    }

    bool SendPacket(int fd, std::uint32_t command, std::uint32_t arg0, std::uint32_t arg1, const void* data, std::uint32_t length)
    {
        AdbHeader header = {};
        header.command = command;
        header.arg0 = arg0;
        header.arg1 = arg1;
        header.dataLength = length;
        header.dataCheck = data && length ? Checksum(data, length) : 0u;
        header.magic = command ^ 0xFFFFFFFFu;

        if (!SendAll(fd, &header, sizeof(header), IO_TIMEOUT_MS)) return false;
        if (length > 0 && !SendAll(fd, data, length, IO_TIMEOUT_MS)) return false;
        return true;
    }

    bool ReadPacket(int fd, AdbHeader& header, std::vector<std::uint8_t>& payload, int timeoutMs)
    {
        if (!RecvAll(fd, &header, sizeof(header), timeoutMs)) return false;
        if (header.magic != (header.command ^ 0xFFFFFFFFu) || header.dataLength > ADB_MAXDATA) return false;
        payload.resize(header.dataLength);
        if (header.dataLength > 0 && !RecvAll(fd, payload.data(), header.dataLength, timeoutMs)) return false;
        return true;
    }

    void CloseTransport()
    {
        std::lock_guard<std::mutex> lock(gTransportMutex);
        if (gSocket >= 0)
        {
            ::shutdown(gSocket, SHUT_RDWR);
            ::close(gSocket);
            gSocket = -1;
            gRemoteId = 0;
        }
        if (gAdbPipeFd >= 0)
        {
            ::close(gAdbPipeFd);
            gAdbPipeFd = -1;
        }
        if (gAdbPid > 0)
        {
            int status = 0;
            if (::waitpid(gAdbPid, &status, WNOHANG) == 0)
            {
                ::kill(gAdbPid, SIGTERM);
                ::waitpid(gAdbPid, &status, 0);
            }
            gAdbPid = -1;
        }
    }

    bool ParseHostPort(const char* text, std::string& host, std::uint16_t& port)
    {
        if (!text || text[0] == '\0') return false;
        const char* colon = std::strrchr(text, ':');
        if (!colon || colon == text || colon[1] == '\0') return false;
        char* end = nullptr;
        const long parsed = std::strtol(colon + 1, &end, 10);
        if (!end || *end != '\0' || parsed < 1 || parsed > 65535) return false;
        host.assign(text, static_cast<size_t>(colon - text));
        if (host == "localhost") host = "127.0.0.1";
        port = static_cast<std::uint16_t>(parsed);
        return true;
    }

    bool ConnectHostlinkd()
    {
        const char* envAddr = std::getenv("DM2Q_HOSTLINKD_ADDR");
        std::string host = "127.0.0.1";
        std::uint16_t port = 15555;
        if (envAddr && envAddr[0] != '\0') ParseHostPort(envAddr, host, port);

        sockaddr_in addr = {};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(port);
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) return false;

        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) return false;

        ::fcntl(fd, F_SETFD, FD_CLOEXEC);
#ifdef __APPLE__
        int nosig = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &nosig, sizeof(nosig));
#endif
        int nodelay = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));

        const int flags = ::fcntl(fd, F_GETFL, 0);
        if (flags >= 0) ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);

        int rc = ::connect(fd, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
        if (rc < 0 && errno == EINPROGRESS)
        {
            if (!WaitFd(fd, POLLOUT, CONNECT_TIMEOUT_MS))
            {
                ::close(fd);
                return false;
            }
            int soErr = 0;
            socklen_t len = sizeof(soErr);
            if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &soErr, &len) != 0 || soErr != 0)
            {
                ::close(fd);
                return false;
            }
            rc = 0;
        }
        if (rc != 0)
        {
            ::close(fd);
            return false;
        }

        static constexpr char CNXN_BANNER[] = "host::";
        if (!SendPacket(fd, ADB_CNXN, ADB_VERSION, ADB_MAXDATA, CNXN_BANNER, sizeof(CNXN_BANNER)))
        {
            ::close(fd);
            return false;
        }

        AdbHeader header = {};
        std::vector<std::uint8_t> payload;
        if (!ReadPacket(fd, header, payload, IO_TIMEOUT_MS) || header.command != ADB_CNXN)
        {
            ::close(fd);
            return false;
        }

        static constexpr char SHELL_SERVICE[] = "shell,raw:sh";
        if (!SendPacket(fd, ADB_OPEN, LOCAL_STREAM_ID, 0u, SHELL_SERVICE, sizeof(SHELL_SERVICE)))
        {
            ::close(fd);
            return false;
        }

        if (!ReadPacket(fd, header, payload, IO_TIMEOUT_MS) || header.command != ADB_OKAY || header.arg1 != LOCAL_STREAM_ID || header.arg0 == 0)
        {
            ::close(fd);
            return false;
        }

        {
            std::lock_guard<std::mutex> lock(gTransportMutex);
            gSocket = fd;
            gRemoteId = header.arg0;
        }
        LOG_INFO(Log::Category::Device, "keyboard: connected to hostlinkd %s:%u", host.c_str(), static_cast<unsigned>(port));
        return true;
    }

    bool ConnectAdbFallback()
    {
        const char* serial = std::getenv("DM2Q_ADB_SERIAL");
        if (!serial || serial[0] == '\0') serial = "127.0.0.1:5555";

        int fds[2];
        if (::pipe(fds) != 0) return false;
        ::fcntl(fds[0], F_SETFD, FD_CLOEXEC);
        ::fcntl(fds[1], F_SETFD, FD_CLOEXEC);

        const pid_t pid = ::fork();
        if (pid < 0)
        {
            ::close(fds[0]);
            ::close(fds[1]);
            return false;
        }
        if (pid == 0)
        {
            ::dup2(fds[0], STDIN_FILENO);
            ::close(fds[0]);
            ::close(fds[1]);
            const int nullFd = ::open("/dev/null", O_WRONLY);
            if (nullFd >= 0)
            {
                ::dup2(nullFd, STDOUT_FILENO);
                ::dup2(nullFd, STDERR_FILENO);
                if (nullFd > 2) ::close(nullFd);
            }
            const char* envAdb = std::getenv("DM2Q_ADB");
            const char* argv[] = { "adb", "-s", serial, "shell", "sh", nullptr };
            if (envAdb && envAdb[0] != '\0') ::execv(envAdb, const_cast<char* const*>(argv));
            ::execvp("adb", const_cast<char* const*>(argv));
            ::execv("/opt/homebrew/bin/adb", const_cast<char* const*>(argv));
            ::execv("/usr/local/bin/adb", const_cast<char* const*>(argv));
            ::_exit(127);
        }

        ::close(fds[0]);
        {
            std::lock_guard<std::mutex> lock(gTransportMutex);
            gAdbPipeFd = fds[1];
            gAdbPid = pid;
        }
        LOG_INFO(Log::Category::Device, "keyboard: connected via adb fallback (%s)", serial);
        return true;
    }

    bool DrainPendingHostlinkd(int fd, std::uint32_t remoteId)
    {
        while (true)
        {
            pollfd pfd = { fd, POLLIN, 0 };
            const int rc = ::poll(&pfd, 1, 0);
            if (rc == 0) return true;
            if (rc < 0)
            {
                if (errno == EINTR) continue;
                return false;
            }
            if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0 && (pfd.revents & POLLIN) == 0) return false;

            AdbHeader header = {};
            std::vector<std::uint8_t> payload;
            if (!ReadPacket(fd, header, payload, IO_TIMEOUT_MS)) return false;
            if (header.command == ADB_CLSE) return false;
            if (header.command == ADB_WRTE)
            {
                if (!SendPacket(fd, ADB_OKAY, LOCAL_STREAM_ID, remoteId, nullptr, 0u)) return false;
            }
        }
    }

    bool WriteHostlinkdLine(const std::string& line)
    {
        int fd = -1;
        std::uint32_t remoteId = 0;
        {
            std::lock_guard<std::mutex> lock(gTransportMutex);
            fd = gSocket;
            remoteId = gRemoteId;
        }
        if (fd < 0 || remoteId == 0) return false;
        if (!DrainPendingHostlinkd(fd, remoteId)) return false;

        if (!SendPacket(fd, ADB_WRTE, LOCAL_STREAM_ID, remoteId, line.data(), static_cast<std::uint32_t>(line.size()))) return false;

        while (true)
        {
            AdbHeader header = {};
            std::vector<std::uint8_t> payload;
            if (!ReadPacket(fd, header, payload, IO_TIMEOUT_MS)) return false;
            if (header.command == ADB_OKAY && header.arg1 == LOCAL_STREAM_ID) return true;
            if (header.command == ADB_WRTE)
            {
                if (!SendPacket(fd, ADB_OKAY, LOCAL_STREAM_ID, remoteId, nullptr, 0u)) return false;
                continue;
            }
            if (header.command == ADB_CLSE) return false;
        }
    }

    bool WriteAdbPipeLine(const std::string& line)
    {
        int fd = -1;
        pid_t pid = -1;
        {
            std::lock_guard<std::mutex> lock(gTransportMutex);
            fd = gAdbPipeFd;
            pid = gAdbPid;
        }
        if (fd < 0 || pid <= 0) return false;

        int status = 0;
        if (::waitpid(pid, &status, WNOHANG) != 0)
        {
            std::lock_guard<std::mutex> lock(gTransportMutex);
            gAdbPid = -1;
            return false;
        }

        const char* cursor = line.data();
        size_t remaining = line.size();
        while (remaining > 0)
        {
            const ssize_t n = ::write(fd, cursor, remaining);
            if (n > 0)
            {
                cursor += n;
                remaining -= static_cast<size_t>(n);
                continue;
            }
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        return true;
    }

    bool EnsureConnected()
    {
        {
            std::lock_guard<std::mutex> lock(gTransportMutex);
            if (gSocket >= 0 || gAdbPipeFd >= 0) return true;
        }
        if (ConnectHostlinkd()) return true;
        return ConnectAdbFallback();
    }

    bool DeliverLine(const std::string& line)
    {
        for (int attempt = 0; attempt < 2; ++attempt)
        {
            if (!EnsureConnected()) return false;
            bool isHostlinkd = false;
            {
                std::lock_guard<std::mutex> lock(gTransportMutex);
                isHostlinkd = gSocket >= 0;
            }
            const bool ok = isHostlinkd ? WriteHostlinkdLine(line) : WriteAdbPipeLine(line);
            if (ok) return true;
            CloseTransport();
        }
        return false;
    }

    std::string ShellQuote(const std::string& value)
    {
        std::string quoted;
        quoted.reserve(value.size() + 2);
        quoted.push_back('\'');
        for (const char ch : value)
        {
            if (ch == '\'') quoted.append("'\\''");
            else quoted.push_back(ch);
        }
        quoted.push_back('\'');
        return quoted;
    }

    void AppendTextPiece(std::string& commands, const std::string& piece)
    {
        if (piece.empty()) return;
        std::string encoded;
        encoded.reserve(piece.size() + 8);
        for (const char ch : piece)
        {
            if (ch == ' ') encoded.append("%s");
            else encoded.push_back(ch);
        }
        commands.append("cmd input text ");
        commands.append(ShellQuote(encoded));
        commands.push_back('\n');
    }

    std::string BuildTextCommands(const std::string& text)
    {
        std::string commands;
        std::string run;
        const auto flushRun = [&]()
        {
            if (run.empty()) return;
            size_t start = 0;
            for (size_t i = 0; i + 1 < run.size(); ++i)
            {
                if (run[i] == '%' && run[i + 1] == 's')
                {
                    AppendTextPiece(commands, run.substr(start, i - start + 1));
                    start = i + 1;
                }
            }
            AppendTextPiece(commands, run.substr(start));
            run.clear();
        };

        for (size_t i = 0; i < text.size(); ++i)
        {
            const unsigned char ch = static_cast<unsigned char>(text[i]);
            if (ch == '\r')
            {
                flushRun();
                if (i + 1 < text.size() && text[i + 1] == '\n') ++i;
                commands.append("cmd input keyevent --async 66\n");
            }
            else if (ch == '\n')
            {
                flushRun();
                commands.append("cmd input keyevent --async 66\n");
            }
            else if (ch == '\t')
            {
                flushRun();
                commands.append("cmd input keyevent --async 61\n");
            }
            else if (ch >= 0x20u && ch <= 0x7Eu)
            {
                run.push_back(static_cast<char>(ch));
            }
        }
        flushRun();
        return commands;
    }

    void WorkerLoop()
    {
        auto backoffUntil = std::chrono::steady_clock::time_point::min();

        while (true)
        {
            Event next = {};
            {
                std::unique_lock<std::mutex> lock(gMutex);
                gReady.wait(lock, [] { return gStopping || !gQueue.empty(); });
                if (gStopping) break;

                next = std::move(gQueue.front());
                gQueue.pop_front();

                if (next.kind == EventKind::Text)
                {
                    while (!gQueue.empty() && gQueue.front().kind == EventKind::Text &&
                           next.text.size() + gQueue.front().text.size() <= MAX_TEXT_COALESCE)
                    {
                        next.text.append(gQueue.front().text);
                        gQueue.pop_front();
                    }
                }
            }

            if (std::chrono::steady_clock::now() < backoffUntil) continue;

            std::string commands;
            if (next.kind == EventKind::KeyEvent)
            {
                commands = "cmd input keyevent --async " + std::to_string(next.keyCode) + "\n";
            }
            else
            {
                commands = BuildTextCommands(next.text);
            }
            if (commands.empty()) continue;

            if (!DeliverLine(commands))
            {
                backoffUntil = std::chrono::steady_clock::now() + std::chrono::milliseconds(RECONNECT_BACKOFF_MS);
            }
        }

        CloseTransport();
    }

    void Enqueue(Event&& event)
    {
        std::lock_guard<std::mutex> lock(gMutex);
        if (gStopping) return;
        if (!gStarted)
        {
            gStarted = true;
            gWorker = std::thread(WorkerLoop);
        }
        if (gQueue.size() >= MAX_QUEUED_EVENTS) gQueue.pop_front();
        gQueue.push_back(std::move(event));
        gReady.notify_one();
    }
}

void HostKeyboard::SendKeyEvent(int androidKeyCode)
{
    if (androidKeyCode < 1 || androidKeyCode > 999) return;
    Enqueue(Event{ EventKind::KeyEvent, androidKeyCode, {} });
}

void HostKeyboard::SendText(const char* text)
{
    if (!text || text[0] == '\0') return;
    const size_t length = ::strnlen(text, MAX_TEXT_BYTES);
    if (length == 0) return;
    Enqueue(Event{ EventKind::Text, 0, std::string(text, length) });
}

void HostKeyboard::Shutdown()
{
    {
        std::lock_guard<std::mutex> lock(gMutex);
        if (!gStarted) return;
        gStopping = true;
        gQueue.clear();
    }
    gReady.notify_all();
    CloseTransport();
    if (gWorker.joinable()) gWorker.join();
    {
        std::lock_guard<std::mutex> lock(gMutex);
        gStarted = false;
        gStopping = false;
    }
}
