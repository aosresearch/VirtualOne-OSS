// Damaged snapshot files, and the queue of save and rewind requests.
#include "SnapshotHarness.hpp"

#include "Platform/SnapshotRequests.hpp"

#include <fstream>
#include <future>
#include <iterator>
#include <vector>

static bool Exists(const std::string& path) { return access(path.c_str(), F_OK) == 0; }

static void CheckRequests(const std::string& dir)
{
    using Kind = SnapshotRequests::Kind;
    using namespace std::chrono_literals;
    SnapshotRequests requests;
    std::atomic<bool> stopped{false};
    const std::string path = dir + "/queued.dm2q";
    auto token = requests.Submit(Kind::Rewind, path.c_str(), stopped, 0ms);
    requests.Wait(token);
    Check(token->done && !token->ok && !requests.Start(), "timeout atomically cancels a queued rewind");

    auto active = requests.Submit(Kind::Rewind, path.c_str(), stopped);
    Check(active && requests.Start() == active, "claim rewind");
    active->deadline = SnapshotRequests::Clock::now(); // expire immediately after claim
    auto waiter = std::async(std::launch::async, [&] { requests.Wait(active); });
    requests.CancelQueued();
    Check(!requests.Submit(Kind::Save, path.c_str(), stopped) && !requests.Submit(Kind::Rewind, path.c_str(), stopped),
          "active rewind is exclusive");
    Check(waiter.wait_for(20ms) == std::future_status::timeout, "no early reply during active rewind");
    requests.Complete(active, false, "reopen failed", 123);
    auto next = requests.Submit(Kind::Save, path.c_str(), stopped, 0ms);
    waiter.get();
    Check(active->error == "reopen failed" && active->elapsedMs == 123, "per-request result survives next generation");
    Check(next && Exists(path) && !requests.Start() && !Exists(path), "expired save releases its reservation");

    token = requests.Submit(Kind::Save, path.c_str(), stopped);
    Check(token && unlink(path.c_str()) == 0, "caller cancels staged save");
    std::ofstream(path) << "new owner";
    Check(!requests.Start() && Exists(path) && !Exists(path + ".ram"), "old token cannot write to a reused path");
    Check(unlink(path.c_str()) == 0, "remove replacement");
    token = requests.Submit(Kind::Save, path.c_str(), stopped);
    Check(token && requests.Start() == token && unlink(path.c_str()) == 0, "cancel while parking");
    Check(!Types::IsOk(Snapshot::Save({ path.c_str(), nullptr, false, false, token->output })), "cancelled save refused");
    requests.Complete(token, false);
    Check(!Exists(path) && !Exists(path + ".ram"), "no orphan state or RAM");

    unsetenv("DM2Q_SNAPSHOT_LEGACY_LZ4");
    token = requests.Submit(Kind::Save, path.c_str(), stopped);
    Check(token && requests.Start() == token, "claim asynchronous save");
    static const char* cancelPath;
    cancelPath = path.c_str();
    Snapshot::RegisterModule(Snapshot::Module::Cpu, 1, 8, [](Snapshot::Writer& writer) {
        Check(Exists(std::string(cancelPath) + ".ram.tmp"), "RAM written before CPU save");
        Check(unlink(cancelPath) == 0, "cancel while writing snapshot");
        return SaveCpu(writer);
    }, LoadCpu);
    Check(!Types::IsOk(Snapshot::Save({ path.c_str(), nullptr, false, false, token->output })), "mid-save cancellation");
    requests.Complete(token, false);
    Check(!Exists(path) && !Exists(path + ".ram") && !Exists(path + ".ram.tmp"), "cancelled RAM output removed");
    Snapshot::RegisterModule(Snapshot::Module::Cpu, 1, 8, SaveCpu, LoadCpu);
    std::puts("PASS snapshot/rewind request cancellation and exclusive completion");
}

static void CheckRewind(const std::string& dir, Types::U64 base)
{
    const std::string path = dir + "/transaction.dm2q", disk = dir + "/live.img", clone = path + ".disk";
    const char* const sidecars[] = { ".k250a", ".hwvault", ".efs-overlay" };
    const auto writeFile = [](const std::string& file, char value) {
        Check(bool(std::ofstream(file, std::ios::binary) << std::string(16384, value)), "write snapshot fixture");
    };
    const auto first = [](const std::string& file) { return std::ifstream(file, std::ios::binary).get(); };
    unsetenv("DM2Q_SNAPSHOT_LEGACY_LZ4");
    FillPage(base, 0x11);
    gCpuMagic = 42;
    const Snapshot::SaveOptions save{path.c_str(), disk.c_str(), false, true};
    Check(!Types::IsOk(Snapshot::Save(save)) && !Exists(path), "missing required disk is fatal");
    writeFile(disk, 'd');
    for (const char* suffix : sidecars) writeFile(disk + suffix, 's');
    for (const char* suffix : {"", ".k250a", ".hwvault", ".efs-overlay"}) Check(chmod((disk + suffix).c_str(), 0600) == 0, "private live files");
    const auto mode = [](const std::string& file) {
        struct stat info = {};
        return stat(file.c_str(), &info) == 0 ? info.st_mode & 07777 : 0;
    };
    for (const char* suffix : {"", ".k250a", ".hwvault", ".efs-overlay"})
    {
        const std::string blocked = clone + suffix;
        Check(mkdir(blocked.c_str(), 0700) == 0, "block clone destination");
        Check(!Types::IsOk(Snapshot::Save(save)), "disk or required sidecar clone failure is fatal");
        Check(rmdir(blocked.c_str()) == 0, "remove clone obstacle");
        Check(!Exists(path) && !Exists(clone) && !Exists(path + ".ram") && !Exists(path + ".ram.tmp"), "no partial snapshot");
        for (const char* name : sidecars) Check(!Exists(clone + name), "no partial sidecars");
    }

    Check(Types::IsOk(Snapshot::Save(save)), "save disk and sidecars");
    // A manager process belongs to the group of these files, or has an ACL entry that the group bits limit. The phone's own files stay private.
    for (const char* suffix : {"", ".k250a", ".hwvault", ".efs-overlay"})
        Check(mode(clone + suffix) == 0640 && mode(disk + suffix) == 0600, "a snapshot's files are group-readable, the phone's are not");
    Check((mode(path) & 0440) == 0440 && (mode(path + ".ram") & 0440) == 0440, "header and RAM are group-readable");
    writeFile(disk, 'L');
    for (const char* suffix : sidecars) writeFile(disk + suffix, 'V');
    FillPage(base, 0xCD);
    gCpuMagic = 0;
    int begun = 0, reopened = 0, halted = 0;
    bool reopenOk = true;
    Snapshot::RewindHooks hooks{
        [&] { ++begun; return true; },
        [&] { ++reopened; return reopenOk; },
        [&](const char* error) { Check(error && *error, "terminal rewind error"); ++halted; }
    };
    const Snapshot::LoadOptions load{path.c_str(), disk.c_str(), false, false, &hooks};
    const auto reject = [&] {
        Check(!Types::IsOk(Snapshot::Load(load)) && !begun && !reopened && !halted, "preflight refusal before mutation");
        Check(first(disk) == 'L' && !Exists(disk + ".rewind.tmp") && !gCpuMagic, "live disk and CPU untouched");
        for (const char* suffix : sidecars)
            Check(first(disk + suffix) == 'V' && !Exists(disk + suffix + ".rewind.tmp"), "live sidecar untouched");
        VerifyPage(base, 0xCD, "preflight leaves RAM untouched");
    };
    for (const auto& file : {path + ".ram", clone, clone + ".k250a", clone + ".hwvault", clone + ".efs-overlay"})
    {
        const std::string backup = file + ".backup";
        Check(rename(file.c_str(), backup.c_str()) == 0, "hide companion");
        reject();
        Check(rename(backup.c_str(), file.c_str()) == 0, "restore companion");
    }
    // The saved manifest, not just the current vault's presence, must make this file mandatory.
    Check(unlink((disk + ".hwvault").c_str()) == 0 && unlink((clone + ".hwvault").c_str()) == 0, "hide both vaults");
    Check(!Types::IsOk(Snapshot::Load(load)) && !begun && first(disk) == 'L', "saved vault remains required");
    writeFile(disk + ".hwvault", 'V');
    writeFile(clone + ".hwvault", 's');
    for (const off_t offset : {0, 56, 128}) // magic, stored size, body digest
    {
        const int fd = open(path.c_str(), O_RDWR);
        char original = 0;
        Check(fd >= 0 && pread(fd, &original, 1, offset) == 1, "read header or body");
        const char changed = original ^ 1;
        Check(pwrite(fd, &changed, 1, offset) == 1, "corrupt snapshot");
        reject();
        Check(pwrite(fd, &original, 1, offset) == 1 && close(fd) == 0, "restore byte");
    }
    writeFile(clone, 'X');
    reject();
    writeFile(clone, 'd');

    // Simulate a rename failure after the live disk is replaced, then a reopen failure.
    hooks.begin = [&] { ++begun; return unlink((disk + ".hwvault.rewind.tmp").c_str()) == 0; };
    Check(!Types::IsOk(Snapshot::Load(load)) && first(disk) == 'd' && !reopened && halted == 1, "sidecar failure halts");
    hooks.begin = [&] { ++begun; return true; };
    reopenOk = false;
    Check(!Types::IsOk(Snapshot::Load(load)) && reopened == 1 && halted == 2 && !gCpuMagic, "reopen failure halts");
    reopenOk = true;
    Snapshot::RegisterModule(Snapshot::Module::Cpu, 1, 8, SaveCpu, [](Snapshot::Reader&) { return false; });
    Check(!Types::IsOk(Snapshot::Load(load)) && reopened == 2 && halted == 3, "partial module restore halts");
    VerifyPage(base, 0x11, "RAM had already changed before CPU failure");
    Snapshot::RegisterModule(Snapshot::Module::Cpu, 1, 8, SaveCpu, LoadCpu);
    hooks.begin = [&] { return unlink((path + ".ram").c_str()) == 0; };
    Check(Types::IsOk(Snapshot::Load(load)) && gCpuMagic == 42 && halted == 3, "load uses pinned RAM after unlink");
    for (const char* suffix : sidecars) Check(first(disk + suffix) == 's', "sidecar restored");
    for (const char* suffix : {"", ".k250a", ".hwvault", ".efs-overlay"})
        Check(mode(disk + suffix) == 0600 && (mode(clone + suffix) & 0040) != 0, "a rewind does not make the phone's files readable for the group");
    std::puts("PASS disk/sidecar publication, rewind preflight and fail-stop");
}

int main()
{
    const std::string& dir = TestDirectory();
    RunSnapshotTests(dir);

    constexpr Types::U64 base = 0x80000000ull;
    Check(Types::IsOk(Memory::Initialise({ base, Types::PAGE_SIZE })), "initialise RAM");
    Check(Types::IsOk(Snapshot::Initialise()), "initialise snapshots");
    Check(Types::IsOk(Snapshot::RegisterModule(Snapshot::Module::Cpu, 1, 8, SaveCpu, LoadCpu)), "register CPU");
    const std::string path = dir + "/bounds.dm2q";
    FillPage(base, 0x11);
    gCpuMagic = 42;
    setenv("DM2Q_SNAPSHOT_LEGACY_LZ4", "1", 1);
    Check(Types::IsOk(Snapshot::Save({ path.c_str(), nullptr, false, false })), "save legacy snapshot");
    std::ifstream input(path, std::ios::binary);
    const std::vector<char> saved(std::istreambuf_iterator<char>(input), {});
    auto bytes = saved;
    auto get = [&](size_t offset) {
        Types::U64 value;
        std::memcpy(&value, &bytes.at(offset), sizeof(value));
        return value;
    };
    auto put = [&](size_t offset, Types::U64 value) {
        std::memcpy(&bytes.at(offset), &value, sizeof(value));
    };

    FillPage(base, 0xCD);
    gCpuMagic = 0;
    auto reject = [&]() {
        // Recompute the body digest so a corrupt record reaches the parser.
        put(48, Snapshot::HashBytes(1469598103934665603ULL, bytes.data() + 128, bytes.size() - 128));
        std::ofstream(path, std::ios::binary).write(bytes.data(), bytes.size());
        Check(!Types::IsOk(Snapshot::Load({ path.c_str(), nullptr, false, true })), "reject malformed snapshot");
        Check(gCpuMagic == 0, "CPU untouched");
        VerifyPage(base, 0xCD, "RAM untouched");
        bytes = saved;
    };

    put(72, ~0ULL); // Disk marker, even when disk comparison is disabled.
    reject();
    put(16, ~0ULL); // Directory.
    reject();
    put(get(16) + (get(24) - 1) * 40 + 16, ~0ULL); // Last module payload length.
    reject();

    size_t row = get(16);
    while (static_cast<Types::U32>(get(row)) != static_cast<Types::U32>(Snapshot::Module::Memory)) row += 40;
    const size_t page = get(row + 8) + 32; // Bank count and first bank header.
    put(page, get(page) | (1ULL << 52));
    reject();
    Check(!Types::IsOk(Snapshot::ConvertToExternalRam(path.c_str(), (path + ".converted").c_str())), "reject overflowing page");

    CheckRequests(dir);
    CheckRewind(dir, base);
    Memory::Shutdown();
    Snapshot::Shutdown();
    std::puts("PASS snapshot bounds");
}
