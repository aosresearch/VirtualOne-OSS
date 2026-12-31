#include "ControlInput.hpp"

#include "DebugBridge.hpp"
#include "FrameStats.hpp"
#include "Gpu.hpp"
#ifdef DM2Q_ENABLE_VULKAN
#include "GpuMetal.hpp"
#endif
#include "HostDisplay.hpp"
#include "HostKeyboard.hpp"
#include "Hvf.hpp"
#include "Log.hpp"
#include "Mdss.hpp"
#include "RamDump.hpp"
#include "ResetGate.hpp"
#include "Scanout.hpp"
#ifdef __linux__
#include "ShmFb.hpp"
#endif
#include "Spmi.hpp"
#include "Ssc.hpp"
#include "TouchScale.hpp"
#include "Touchscreen.hpp"
#include "Types.hpp"
#include "UsbHost.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <poll.h>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

static constexpr int POLL_INTERVAL_MS = 50;
static constexpr int SOCKET_BACKLOG = 4;
// macOS suppresses SIGPIPE per socket with SO_NOSIGPIPE; Linux does it per send.
#ifdef __APPLE__
static constexpr int SEND_FLAGS = 0;
#else
static constexpr int SEND_FLAGS = MSG_NOSIGNAL;
#endif
static constexpr Types::U32 READ_CHUNK_BYTES = 256;
static constexpr size_t MAX_SOCKET_LINE_BYTES = 65536;
static constexpr Types::U32 TAP_MS = 80;
static constexpr Types::U32 POWER_TAP_MS = 150;
static constexpr Types::U32 SWIPE_STEP_MS = 16;
static constexpr Types::U32 DEFAULT_SWIPE_MS = 300;
static constexpr const char* SNAPSHOT_COMMAND = "snapshot ";
static constexpr const char* SNAPSHOT_PAGES_COMMAND = "snapshot-pages "; // see Snapshot::SaveOptions::pagesOnly
static constexpr const char* REWIND_COMMAND = "rewind ";
static constexpr const char* REWIND_BARE_COMMAND = "rewind";
static constexpr const char* GPU_RECORD_COMMAND = "gpu-record ";
static constexpr const char* GPU_RECORD_STOP_COMMAND = "gpu-record-stop";
static constexpr const char* RAM_DUMP_COMMAND = "ram-dump ";
static constexpr const char* CONNECT_USB_COMMAND = "connect-usb";
static constexpr const char* DISCONNECT_USB_COMMAND = "disconnect-usb";
static constexpr const char* SCREENSHOT_COMMAND = "screenshot ";
static constexpr const char* COMPOSE_NOW_COMMAND = "compose-now";
static constexpr const char* STATS_COMMAND = "stats";
static constexpr const char* PANEL_COMMAND = "panel";
static constexpr const char* SAVE_SHADER_CACHE_COMMAND = "save-shader-cache";
static constexpr const char* REFRESH_LIMIT_COMMAND = "refresh-limit";
static constexpr const char* LAYER_DUMP_COMMAND = "layer-dump ";
// How long a phone counts as in use after the last input, for `refresh-limit HZ idle`.
static constexpr auto INPUT_HOLD = std::chrono::seconds(5);
static constexpr float GRAVITY = 9.80665f;

struct Orientation
{
    const char* name;
    float gravity[3];
};

static constexpr Orientation ORIENTATIONS[] = {
    { "portrait", { 0.0f, GRAVITY, 0.0f } },
    { "reverse-portrait", { 0.0f, -GRAVITY, 0.0f } },
    { "landscape", { GRAVITY, 0.0f, 0.0f } },
    { "reverse-landscape", { -GRAVITY, 0.0f, 0.0f } },
    { "flat", { 0.0f, 0.0f, GRAVITY } },
};

struct Client
{
    int descriptor;
    std::string pending;
};

static std::atomic<bool> running{false};
static std::thread worker;
static int descriptor = -1;
static int listener = -1;
static std::string socketFile;
// Pump owns the pending buffers. Serialize descriptor changes with Stop's shutdown loop.
static std::mutex clientsMutex;
static std::vector<Client> clients;
static Types::U64 dumpBase = 0;
static Types::U64 dumpSize = 0;
// Only the worker uses these, and only it writes Mdss::refreshLimitHz.
static Types::U32 idleLimitHz = 0; // the limit while nobody uses the phone, 0 for none
static std::chrono::steady_clock::time_point inUseUntil;

static void Pause(Types::U32 milliseconds)
{
    std::this_thread::sleep_for(std::chrono::milliseconds(milliseconds));
}

// The limit of `refresh-limit HZ idle` ends before the input reaches the guest.
static void NoteInput()
{
    inUseUntil = std::chrono::steady_clock::now() + INPUT_HOLD;
    if (idleLimitHz != 0) Mdss::refreshLimitHz.store(0, std::memory_order_relaxed);
}

static bool Watched()
{
#ifdef __linux__
    return HostDisplay::Watched();
#else
    return HostDisplay::Active(); // a window
#endif
}

static void ApplyIdleLimit()
{
    if (idleLimitHz == 0) return;

    const bool used = std::chrono::steady_clock::now() < inUseUntil || Watched();

    Mdss::refreshLimitHz.store(used ? 0 : idleLimitHz, std::memory_order_relaxed);
}

static void Touch(int x, int y, bool down)
{
    NoteInput();

    // The framebuffer takes its size from the same composition.
    Mdss::Composition shown = {};
    (void)Mdss::DisplayComposition(shown);
    const TouchScale::Size space = TouchScale::Space({ shown.width, shown.height }, { Mdss::PanelWidth(), Mdss::PanelHeight() });

    Touchscreen::Contact(TouchScale::Position(x, space.width), TouchScale::Position(y, space.height), down);
}

static void Swipe(int fromX, int fromY, int toX, int toY, Types::U32 milliseconds)
{
    const Types::U32 steps = milliseconds / SWIPE_STEP_MS == 0 ? 1 : milliseconds / SWIPE_STEP_MS;

    Touch(fromX, fromY, true);

    for (Types::U32 step = 1; step <= steps; ++step)
    {
        Pause(SWIPE_STEP_MS);
        Touch(fromX + (toX - fromX) * static_cast<int>(step) / static_cast<int>(steps),
              fromY + (toY - fromY) * static_cast<int>(step) / static_cast<int>(steps), true);
    }

    Touch(toX, toY, false);
}

static void Press(void (*key)(bool), Types::U32 milliseconds)
{
    NoteInput();
    key(true);
    Pause(milliseconds);
    key(false);
    NoteInput();
}

static bool KeyCommand(const char* line, const char* name, void (*key)(bool))
{
    const size_t length = std::strlen(name);
    int milliseconds = 0;

    if (std::strncmp(line, name, length) != 0) return false;
    if (line[length] == 0)
    {
        Press(key, POWER_TAP_MS);
        return true;
    }

    if (line[length] != ' ' || std::sscanf(line + length, "%d", &milliseconds) != 1 || milliseconds <= 0) return false;

    Press(key, static_cast<Types::U32>(milliseconds));
    return true;
}

static const char* Argument(const char* line, const char* command)
{
    const size_t length = std::strlen(command);

    if (std::strncmp(line, command, length) != 0 || line[length] == 0) return nullptr;

    return line + length;
}

// `refresh-limit HZ [idle]`: 0 for the panel's own rate, else the most vsyncs a second the guest gets. With `idle` that holds only while
// nobody watches or touches the phone, whoever set it: the full rate comes back with the first viewer or input, and not a poll later.
static std::string RefreshLimit(const char* argument, std::string& output)
{
    char* end = nullptr;
    const long hertz = argument != nullptr && argument[0] >= '0' && argument[0] <= '9' ? std::strtol(argument, &end, 10) : -1;

    const bool idle = hertz >= 0 && std::strcmp(end, " idle") == 0;

    if (hertz < 0 || (*end != '\0' && !idle) || hertz > static_cast<long>(Mdss::REFRESH_LIMIT_MAX_HZ))
        return "refresh-limit expects 0 (no limit) or 1 to 120 Hz, and idle if it is only for when nobody uses the phone";

    idleLimitHz = idle ? static_cast<Types::U32>(hertz) : 0;
    if (idleLimitHz != 0) ApplyIdleLimit();
    else Mdss::refreshLimitHz.store(static_cast<Types::U32>(hertz), std::memory_order_relaxed);
    output = "{\"ok\":true,\"hz\":" + std::to_string(hertz) + (idle ? ",\"idle\":true}" : "}");
    return "";
}

#ifdef __linux__
// `nv12-lease HEIGHT [MS]`: NV12 pictures of HEIGHT rows (0: the panel's own) for the next MS, or no longer if MS is 0.
static std::string LeaseNv12(const char* arguments)
{
    static constexpr const char* USAGE = "nv12-lease expects a height from 0 to 16384, and milliseconds";
    const auto number = [](const char*& text, long& value)
    {
        if (text[0] < '0' || text[0] > '9') return false;

        char* end = nullptr;

        value = std::strtol(text, &end, 10);
        text = end;
        return true;
    };
    long height = 0;
    long milliseconds = 2000;

    if (!number(arguments, height) || height > 16384) return USAGE;
    if (*arguments == ' ' && !number(++arguments, milliseconds)) return USAGE;
    if (*arguments != '\0') return USAGE;
    if (milliseconds != 0) milliseconds = std::clamp(milliseconds, 50L, 10000L);

    const char* refusal = HostDisplay::LeaseNv12(static_cast<Types::U32>(height), static_cast<Types::U32>(milliseconds));

    return refusal != nullptr ? refusal : "";
}
#endif

static bool SetVector(const char* line, const char* format, float* target)
{
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    if (std::sscanf(line, format, &x, &y, &z) != 3) return false;

    target[0] = x;
    target[1] = y;
    target[2] = z;
    return true;
}

static bool SetOrientation(const char* name, Ssc::Environment& environment)
{
    for (const Orientation& orientation : ORIENTATIONS)
    {
        if (std::strcmp(name, orientation.name) != 0) continue;

        std::memcpy(environment.acceleration, orientation.gravity, sizeof(environment.acceleration));
        return true;
    }

    return false;
}

static bool SensorCommand(const char* line)
{
    Ssc::Environment environment = Ssc::CurrentEnvironment();
    char word[32] = {};
    float value = 0.0f;
    bool changed = SetVector(line, "accel %f %f %f", environment.acceleration) || SetVector(line, "gyro %f %f %f", environment.rotation)
        || SetVector(line, "mag %f %f %f", environment.magnetic);

    if (!changed && std::sscanf(line, "pressure %f", &value) == 1)
    {
        environment.pressure = value;
        changed = true;
    }

    if (!changed && std::sscanf(line, "light %f", &value) == 1)
    {
        environment.light = value;
        changed = true;
    }

    if (!changed && std::sscanf(line, "temperature %f", &value) == 1)
    {
        environment.temperature = value;
        changed = true;
    }

    if (!changed && std::sscanf(line, "proximity %31s", word) == 1 && (std::strcmp(word, "near") == 0 || std::strcmp(word, "far") == 0))
    {
        environment.near = std::strcmp(word, "near") == 0;
        changed = true;
    }

    if (!changed && std::sscanf(line, "orientation %31s", word) == 1) changed = SetOrientation(word, environment);
    if (!changed) return false;

    Ssc::SetEnvironment(environment);
    return true;
}

// `save-shader-cache`: write the pipelines built so far to the cache directory now, so that a copy of the directory has all of them.
// A line before the `ok` names the renderer that saved.
static std::string SaveShaderCache(std::string& output)
{
#ifdef DM2Q_ENABLE_VULKAN
    if (GpuMetal::SavePipelineCacheNow())
    {
        output = "saved: adreno";
        return "";
    }
#else
    static_cast<void>(output);
#endif
    return "no pipeline cache was saved: no Vulkan renderer is running, or its cache directory cannot be written";
}

static std::string Execute(const char* line, std::string& output, std::string& success)
{
    success = "ok";
    if (line[0] == 0 || std::strcmp(line, "ping") == 0) return "";
    if (std::strcmp(line, STATS_COMMAND) == 0)
    {
        output = FrameStats::Report();
        return "";
    }
    if (std::strcmp(line, PANEL_COMMAND) == 0)
    {
        output = Mdss::PanelPowerReport();
        return "";
    }
    if (std::strcmp(line, SAVE_SHADER_CACHE_COMMAND) == 0) return SaveShaderCache(output);
    if (std::strcmp(line, REFRESH_LIMIT_COMMAND) == 0) return RefreshLimit(nullptr, output);
    if (const char* hertz = Argument(line, "refresh-limit ")) return RefreshLimit(hertz, output);
    if (std::strcmp(line, COMPOSE_NOW_COMMAND) == 0)
    {
        return Mdss::ComposeNow() ? "" : "the display did not compose in time";
    }
#ifdef __linux__
    const char* duration = Argument(line, "fb-demand ");
    if (duration || std::strcmp(line, "fb-demand") == 0)
    {
        Types::U32 milliseconds = 2000;
        if (duration)
        {
            char* end = nullptr;
            const long value = std::strtol(duration, &end, 10);
            if (end == duration || *end != '\0') return "fb-demand expects milliseconds";
            milliseconds = static_cast<Types::U32>(std::clamp(value, 50L, 10000L));
        }

        if (!ShmFb::DemandWake(milliseconds)) return "framebuffer unavailable";
        success += " fb-demand=" + std::to_string(milliseconds);
        return "";
    }

    if (const char* lease = Argument(line, "nv12-lease ")) return LeaseNv12(lease);
#endif
    if (SensorCommand(line)) return "";
    if (KeyCommand(line, "power", Spmi::SetPowerKey)) return "";
    if (KeyCommand(line, "volup", Spmi::SetVolumeUpKey)) return "";
    if (KeyCommand(line, "voldown", Spmi::SetVolumeDownKey)) return "";

    {
        int keyCode = 0;
        char extra = 0;
        if (std::sscanf(line, "keyevent %d%c", &keyCode, &extra) == 1)
        {
            if (keyCode < 1 || keyCode > 999) return "keyevent expects an Android keycode from 1 to 999";
            NoteInput();
            HostKeyboard::SendKeyEvent(keyCode);
            return "";
        }
    }

    if (const char* text = Argument(line, "text "))
    {
        const size_t length = std::strlen(text);
        if (length == 0 || length > 4000) return "text expects 1 to 4000 printable ASCII characters";
        for (size_t i = 0; i < length; ++i)
        {
            const unsigned char ch = static_cast<unsigned char>(text[i]);
            if (ch < 0x20u || ch > 0x7Eu) return "text expects printable ASCII characters";
        }
        NoteInput();
        HostKeyboard::SendText(text);
        return "";
    }

    int a = 0;
    int b = 0;
    int c = 0;
    int d = 0;
    int e = 0;

    if (std::sscanf(line, "tap %d %d", &a, &b) == 2)
    {
        Touch(a, b, true);
        Pause(TAP_MS);
        Touch(a, b, false);
        return "";
    }

    if (std::sscanf(line, "hold %d %d %d", &a, &b, &c) == 3)
    {
        Touch(a, b, true);
        Pause(static_cast<Types::U32>(c));
        Touch(a, b, false);
        return "";
    }

    const int swipeFields = std::sscanf(line, "swipe %d %d %d %d %d", &a, &b, &c, &d, &e);

    if (swipeFields >= 4)
    {
        Swipe(a, b, c, d, swipeFields == 5 && e > 0 ? static_cast<Types::U32>(e) : DEFAULT_SWIPE_MS);
        return "";
    }

    if (std::sscanf(line, "down %d %d", &a, &b) == 2)
    {
        Touch(a, b, true);
        return "";
    }

    if (std::sscanf(line, "up %d %d", &a, &b) == 2)
    {
        Touch(a, b, false);
        return "";
    }

    if (std::sscanf(line, "sleep %d", &a) == 1 && a > 0)
    {
        Pause(static_cast<Types::U32>(a));
        return "";
    }

    if (std::strcmp(line, CONNECT_USB_COMMAND) == 0 || std::strcmp(line, DISCONNECT_USB_COMMAND) == 0)
    {
        if (!UsbHost::IsInitialised()) return "the usb controller is not running";
        UsbHost::RequestCable(std::strcmp(line, CONNECT_USB_COMMAND) == 0);
        return "";
    }

    if (std::strcmp(line, GPU_RECORD_STOP_COMMAND) == 0)
    {
        Gpu::RequestRecordingStop();
        return "";
    }

    if (const char* path = Argument(line, GPU_RECORD_COMMAND))
    {
        Gpu::RequestRecording(path);
        return "";
    }

    if (const char* path = Argument(line, SNAPSHOT_COMMAND))
    {
        if (!Hvf::RequestSnapshot(path)) return "snapshot unavailable: backend busy or stopped, or output path invalid or already in use";
        return "";
    }

    if (const char* path = Argument(line, SNAPSHOT_PAGES_COMMAND))
    {
        if (!Hvf::RequestSnapshot(path, true)) return "snapshot unavailable: backend busy or stopped, or output path invalid or already in use";
        return "";
    }

    if (std::strcmp(line, REWIND_BARE_COMMAND) == 0)
    {
        Types::U64 elapsedMs = 0;
        char err[256] = {};
        ResetGate::Leave();
        const bool ok = Hvf::RewindAndWait(nullptr, elapsedMs, err, sizeof(err));
        ResetGate::Enter();
        if (!ok)
        {
            static thread_local std::string errBuf;
            errBuf = err[0] ? err : "rewind failed";
            return errBuf.c_str();
        }
        output = "elapsed_ms=" + std::to_string(elapsedMs);
        return "";
    }

    if (const char* path = Argument(line, REWIND_COMMAND))
    {
        Types::U64 elapsedMs = 0;
        char err[256] = {};
        ResetGate::Leave();
        const bool ok = Hvf::RewindAndWait(path, elapsedMs, err, sizeof(err));
        ResetGate::Enter();
        if (!ok)
        {
            static thread_local std::string errBuf;
            errBuf = err[0] ? err : "rewind failed";
            return errBuf.c_str();
        }
        output = "elapsed_ms=" + std::to_string(elapsedMs);
        return "";
    }

    if (const char* prefix = Argument(line, LAYER_DUMP_COMMAND))
    {
        Mdss::Composition composition = {};
        if (!Mdss::LatchedComposition(composition)) return "no display commit is latched";
        output = "commit=" + std::to_string(composition.commitCount) + " layers=" + std::to_string(composition.layerCount);
        for (Types::U32 index = 0; index < composition.layerCount && index < Mdss::MAX_LAYERS; ++index)
        {
            const std::string summary = Scanout::DumpLayer(composition.layers[index], std::string(prefix) + "-L" + std::to_string(index));
            output += "\nL" + std::to_string(index) + " " + summary + " pipe_regs=" + Mdss::PipeRegisterReport(composition.layers[index].pipe);
            LOG_INFO(Log::Category::Device, "control: layer dump L%u %s", index, summary.c_str());
        }
        return "";
    }

    if (const char* path = Argument(line, RAM_DUMP_COMMAND))
    {
        if (dumpSize == 0) return "no guest ram is mapped";
        if (!RamDump::Write(path, dumpBase, dumpSize)) return "cannot write the ram dump (does the file already exist?)";
        return "";
    }

    if (const char* path = Argument(line, SCREENSHOT_COMMAND))
    {
        if (!HostDisplay::Active()) return "screenshot needs --display window";
        // With lazy scanout the panel pixels may be older than the latest commit.
        Mdss::ComposeNow();
        LOG_INFO(Log::Category::Device, "control: screenshot %s panel %s", path, Mdss::PanelPowerReport().c_str());
        HostDisplay::SetSnapshotPath(path);
        HostDisplay::RequestSnapshot();
        return "";
    }

    {
        std::string bridgeError;
        if (DebugBridge::DispatchControlCommand(line, output, bridgeError))
        {
            return bridgeError;
        }
    }

    return "unknown command";
}

static void SendReply(int reply, std::string_view answer)
{
    while (!answer.empty())
    {
        const ssize_t n = send(reply, answer.data(), answer.size(), SEND_FLAGS);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        answer.remove_prefix(static_cast<size_t>(n));
    }
}

static void Run(const std::string& line, int reply)
{
    std::string output;
    std::string success;
    ResetGate::Enter();
    const std::string error = Execute(line.c_str(), output, success);
    ResetGate::Leave();

    if (!error.empty()) LOG_WARN(Log::Category::Device, "control: \"%s\": %s", line.c_str(), error.c_str());
    if (!output.empty() && output.size() <= 512) LOG_INFO(Log::Category::Device, "control: %s", output.c_str());
    if (reply < 0) return;

    SendReply(reply, error.empty() ? (output.empty() ? "" : output + "\n") + success + "\n" : "error: " + error + "\n");
}

static bool Consume(int source, std::string& pending, int reply)
{
    char buffer[READ_CHUNK_BYTES];
    const ssize_t length = read(source, buffer, sizeof(buffer));

    if (length <= 0) return false;

    std::string_view chunk(buffer, static_cast<size_t>(length));
    while (!chunk.empty() && running.load())
    {
        const size_t end = chunk.find('\n');
        const std::string_view part = chunk.substr(0, end);
        if (reply >= 0 && pending.size() + part.size() > MAX_SOCKET_LINE_BYTES)
        {
            SendReply(reply, "error: control line too long\n");
            // Unread data on a UNIX socket can turn close into a reset after the error.
            if (shutdown(source, SHUT_RD) == 0)
            {
                while (recv(source, buffer, sizeof(buffer), MSG_DONTWAIT) > 0) {}
            }
            return false;
        }

        pending.append(part);
        if (end == std::string_view::npos) break;

        if (!pending.empty() && pending.back() == '\r') pending.pop_back();
        Run(pending, reply);
        pending.clear();
        chunk.remove_prefix(end + 1);
    }

    return true;
}

static bool Listen(const char* path)
{
    sockaddr_un address = {};

    if (std::strlen(path) >= sizeof(address.sun_path)) return false;

    address.sun_family = AF_UNIX;
    std::snprintf(address.sun_path, sizeof(address.sun_path), "%s", path);
    unlink(path);

    listener = socket(AF_UNIX, SOCK_STREAM, 0);

    if (listener < 0) return false;

    fcntl(listener, F_SETFD, FD_CLOEXEC);

    if (bind(listener, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0 || listen(listener, SOCKET_BACKLOG) != 0)
    {
        close(listener);
        listener = -1;
        return false;
    }

    socketFile = path;
    return true;
}

static void Accept()
{
    const int client = accept(listener, nullptr, nullptr);

    if (client < 0) return;

    fcntl(client, F_SETFD, FD_CLOEXEC);

#ifdef __APPLE__
    int quiet = 1;

    setsockopt(client, SOL_SOCKET, SO_NOSIGPIPE, &quiet, sizeof(quiet));
#endif
    std::lock_guard<std::mutex> lock(clientsMutex);
    if (running.load()) clients.push_back({ client, std::string() });
    else close(client);
}

static void Pump()
{
    std::string pending;

    while (running.load())
    {
        std::vector<pollfd> requests;

        ApplyIdleLimit();

        if (descriptor >= 0) requests.push_back({ descriptor, POLLIN, 0 });
        if (listener >= 0) requests.push_back({ listener, POLLIN, 0 });
        for (const Client& client : clients) requests.push_back({ client.descriptor, POLLIN, 0 });

        if (poll(requests.data(), static_cast<nfds_t>(requests.size()), POLL_INTERVAL_MS) <= 0) continue;

        size_t index = 0;

        if (descriptor >= 0 && (requests[index++].revents & POLLIN) != 0) Consume(descriptor, pending, -1);
        if (listener >= 0 && (requests[index++].revents & POLLIN) != 0) Accept();

        for (size_t slot = 0; slot < clients.size() && index < requests.size(); ++index)
        {
            const short events = requests[index].revents;
            Client& client = clients[slot];

            if (events == 0)
            {
                ++slot;
                continue;
            }

            if ((events & POLLIN) != 0 && Consume(client.descriptor, client.pending, client.descriptor) && (events & POLLHUP) == 0)
            {
                ++slot;
                continue;
            }

            std::lock_guard<std::mutex> lock(clientsMutex);
            close(client.descriptor);
            clients.erase(clients.begin() + static_cast<std::ptrdiff_t>(slot));
        }
    }
}

bool ControlInput::Start(const char* fifoPath, const char* socketPath, Types::U64 ramBase, Types::U64 ramSize)
{
    if (running.load() || (!fifoPath && !socketPath)) return false;

    dumpBase = ramBase;
    dumpSize = ramSize;
    FrameStats::Reset();

    if (fifoPath)
    {
        descriptor = open(fifoPath, O_RDWR | O_NONBLOCK | O_CLOEXEC);

        if (descriptor < 0) return false;
    }

    if (socketPath && !Listen(socketPath))
    {
        if (descriptor >= 0) close(descriptor);
        descriptor = -1;
        return false;
    }

    running.store(true);
    worker = std::thread(Pump);

    return true;
}

void ControlInput::Stop()
{
    if (!running.exchange(false)) return;
    if (listener >= 0) shutdown(listener, SHUT_RDWR);
    {
        // Wake a blocked read or send before joining. Pump may still close a client.
        std::lock_guard<std::mutex> lock(clientsMutex);
        for (const Client& client : clients) shutdown(client.descriptor, SHUT_RDWR);
    }
    if (worker.joinable()) worker.join();

    for (const Client& client : clients) close(client.descriptor);
    clients.clear();

    if (descriptor >= 0) close(descriptor);
    descriptor = -1;

    if (listener >= 0) close(listener);
    listener = -1;

    if (!socketFile.empty()) unlink(socketFile.c_str());
    socketFile.clear();
}
