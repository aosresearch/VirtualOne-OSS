// The renderer itself on Lavapipe, with command buffers in flight that wait for host steps. Exit code 77: this host has no Lavapipe.
#include "../src/Platform/GpuVulkan.cpp"

#include <filesystem>

#include <sys/time.h>

static constexpr U32 TICKETS = 200u;
static constexpr U32 SURFACE_PAGES = 64u;
static constexpr U32 GIVE_UP_SECONDS = 20u;

[[noreturn]] static void Fail(const char* what)
{
    std::fprintf(stderr, "FAIL %s\n", what);
    std::_Exit(1);
}

static U64 Uses(TargetUse use)
{
    return targetUses[static_cast<U32>(use)];
}

static StagedTarget& RenderedTarget(GpuState::TargetPlan& plan, U64 address, U32 swap, bool image)
{
    plan = {};
    plan.enabled = plan.sysmem = true;
    plan.format = Surface::FMT6_8_8_8_8_UNORM;
    plan.swap = swap;
    plan.target.desc.address = address;
    plan.target.desc.format = plan.format;
    plan.target.desc.swap = swap;
    plan.target.desc.width = plan.target.desc.height = 64u;
    plan.target.desc.pitch = 256u;

    StagedTarget target = {};

    target.key = StageKey(plan.target.desc, swap);
    target.address = address;
    target.format = plan.format;
    target.width = target.height = 64u;
    target.pitch = 256u;
    target.view.desc = plan.target.desc;
    target.loaded = true;
    target.serial = ++stagedSerial;
    if (!PixelFormat(plan.format, swap, target.pixelFormat) || !CreateBuffer(64u * 256u, MemoryKind::Buffer, target.buffer)) Fail("no render target");

    staged.push_back(target);

    if (StagedRaster(staged.back()) == nullptr) Fail("no image for a render target");
    if (image) LoadRaster(staged.back().raster);

    return staged.back();
}

// Which draws sample a render target itself, and which a copy of it.
static void SampleTargets()
{
    static GpuTexture::Bound bound;
    const GpuMemory::Space space = {};
    GpuState::TargetPlan plan;
    BoundTexture texture = {};
    StagedTarget& target = RenderedTarget(plan, 0x10000000ull, Surface::SWAP_WXYZ, true);
    static GpuMetal::DrawRequest request;

    request.submission = 1u;
    request.targetCount = 1u;

    // Binds `from` as a texture of a draw, which renders to `plan` if there is feedback and to nothing otherwise. Tells whether the counter for
    // `use`, and no other, moved.
    const auto sample = [&](StagedTarget& from, bool feedback, TargetUse use) {
        static GpuMetalMsl::FragmentInterface face;
        TextureBindings bindings = {};
        U32 nextLevel = 0u;

        U64 before = 0u;
        U64 after = 0u;
        const U64 expected = Uses(use) + 1u;

        for (const std::atomic<U64>& count : targetUses) before += count;
        ++request.submission;
        request.targets[0] = plan;
        request.targets[0].enabled = feedback;
        bound.levels[0].view = bound.view;
        if (RenderedSource(bound) != &from) Fail("the render target was not found");
        if (!BindSurface(space, bound, 0u, request, face, nextLevel, bindings) || face.textures[0].native == 0u) Fail("a render target cannot be sampled");
        texture = bindings.textures[0];
        for (const std::atomic<U64>& count : targetUses) after += count;

        return Uses(use) == expected && after == before + 1u;
    };
    const auto own = [&](const StagedTarget& from) {
        for (const VkImageView view : from.raster.image.sampledViews)
        {
            if (view != VK_NULL_HANDLE && view == texture.view) return true;
        }

        return false;
    };

    bound.descriptor.desc = bound.view.desc = plan.target.desc;
    bound.levelCount = bound.layers = 1u;

    if (!sample(target, false, TargetUse::Direct) || !own(target)) Fail("a finished render target was copied");

    const VkImageView linear = texture.view;

    bound.descriptor.srgb = true;
    if (!sample(target, false, TargetUse::Direct) || !own(target) || texture.view == linear) Fail("no sRGB view of a render target");
    bound.descriptor.srgb = false;
    if (!sample(target, false, TargetUse::Direct) || texture.view != linear) Fail("the view of a render target was not kept");

    // The draw writes to what it samples, so it has to see a copy, which stays good until the target changes.
    if (!sample(target, true, TargetUse::Feedback) || own(target)) Fail("a draw samples the target that it draws to");
    if (!sample(target, true, TargetUse::Unchanged) || own(target)) Fail("the same contents were copied again");
    target.serial = ++stagedSerial;
    if (!sample(target, true, TargetUse::Feedback) || own(target)) Fail("a stale copy of a render target");

    bound.descriptor.desc.width = 32u;
    if (!sample(target, false, TargetUse::Extent) || own(target)) Fail("part of a render target was taken for all of it");
    bound.descriptor.desc.width = 64u;

    GpuState::TargetPlan other;
    StagedTarget& stale = RenderedTarget(other, 0x20000000ull, Surface::SWAP_WZYX, false);

    bound.descriptor.desc = bound.view.desc = other.target.desc;
    if (!sample(stale, false, TargetUse::Buffer) || own(stale)) Fail("a render target was sampled while its latest contents were in the buffer");

    request.targets[0] = plan;
    if (!DrawsTo(request, target) || DrawsTo(request, stale)) Fail("wrong colour target");
    request.targets[0].enabled = false;
    if (DrawsTo(request, target)) Fail("a target that is switched off");
    request.depthStencilPlan = plan;
    request.depth = request.depthSysmem = true;
    if (!DrawsTo(request, target)) Fail("a depth target is not a target");

    // Switched off, everything is as it was: the image cannot be sampled at all, and draws get copies.
    vk.directTargets = false;

    StagedTarget& plain = RenderedTarget(other, 0x30000000ull, Surface::SWAP_WZYX, true);

    if (plain.raster.image.sampled) Fail("a render target can be sampled although nobody asked for it");
    bound.descriptor.desc = bound.view.desc = other.target.desc;
    if (!sample(plain, false, TargetUse::Off) || own(plain)) Fail("DM2Q_GPU_DIRECT_RT_SAMPLE=0 does nothing");
    vk.directTargets = true;
}

// A new directory that the renderer accepts as its cache: nobody else may write to it or to any above it. Empty if there is no such place.
static std::string CacheForTest()
{
    char here[4096] = {};
    const char* const home = std::getenv("HOME");

    for (const std::string& parent : { std::string(::getcwd(here, sizeof(here)) != nullptr ? here : ""), std::string(home != nullptr ? home : "") })
    {
        bool good = !parent.empty() && parent.front() == '/';

        for (std::size_t end = parent.size(); good && end != 0u && end != std::string::npos; end = parent.rfind('/', end - 1u))
        {
            struct stat info = {};

            good = ::lstat(parent.substr(0u, end).c_str(), &info) == 0 && S_ISDIR(info.st_mode) && (info.st_uid == ::geteuid() || info.st_uid == 0u) &&
                   (info.st_mode & (S_IWGRP | S_IWOTH)) == 0;
        }

        std::string path = parent + "/dm2q-prewarm-test-XXXXXX";

        if (good && ::mkdtemp(path.data()) != nullptr) return path;
    }

    return std::string();
}

static constexpr U32 WARM_PIPELINES = 48u;

static std::string WarmSource(U32 index)
{
    std::string source = "#version 460\nlayout(local_size_x = 1) in;\nlayout(std430, set = 0, binding = 0) buffer Data { uint data[]; };\nvoid main()\n{\n";

    // Enough that all of them are not done at once.
    for (U32 line = 0; line < 400u; ++line) source += "    data[" + std::to_string(line) + "] = data[" + std::to_string(line + index + 1u) + "] * 3u + " + std::to_string(line) + "u;\n";

    return source + "}\n";
}

// As in a new process: only the files are left. Nothing may be building.
static void ForgetPipelines()
{
    std::lock_guard<std::mutex> lock(buildMutex);

    if (!prewarmQueue.empty() || !buildJobs.empty()) Fail("builds left over");
    // Draws of the "old process" may still point there, so these are never freed.
    for (auto& entry : warmPipelines) static_cast<void>(entry.second.release());
    warmPipelines.clear();
    prewarmContext.clear();
    prewarmed = prewarmHits = 0u;
    prewarmSpirvBytes = savedWarm = 0u;
}

// What a killed process leaves behind must not stop later saves, and what another one is writing must not be touched.
static void SaveOverLeftovers(const std::string& directory)
{
    const std::string path = directory + "/leftover.bin";
    const std::string young = path + "." + std::to_string(::getpid()) + ".1.0.tmp";
    const std::string stale = path + "." + std::to_string(::getpid()) + ".tmp";
    const std::string link = path + ".7.tmp";
    const std::string other = directory + "/other.bin.7.tmp";
    const std::string victim = directory + "/victim";
    const std::vector<U8> old(3u, 1u);
    const std::vector<U8> fresh(5u, 2u);
    const timeval longAgo[2] = { { ::time(nullptr) - 7200, 0 }, { ::time(nullptr) - 7200, 0 } };
    const auto put = [](const std::string& name, const std::vector<U8>& data) {
        const int file = ::open(name.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0600);

        if (file < 0 || ::write(file, data.data(), data.size()) != static_cast<ssize_t>(data.size()) || ::close(file) != 0) Fail("no file for the test");
    };
    const auto missing = [](const std::string& name) {
        struct stat info = {};

        return ::lstat(name.c_str(), &info) != 0;
    };

    for (const std::string& name : { young, stale, other, victim }) put(name, old);
    if (::symlink(victim.c_str(), link.c_str()) != 0 || ::lutimes(link.c_str(), longAgo) != 0) Fail("symlink");
    if (::utimes(stale.c_str(), longAgo) != 0 || ::utimes(other.c_str(), longAgo) != 0) Fail("utimes");

    if (!WriteWhole(path, fresh) || ReadWhole(path) != fresh) Fail("a leftover file stops every save");
    if (ReadWhole(young) != old || ReadWhole(stale) != old) Fail("a save touched the file of another process");

    RemoveLeftovers(path);
    if (!missing(stale) || !missing(link)) Fail("leftovers stay forever");
    if (ReadWhole(young) != old || ReadWhole(other) != old || ReadWhole(victim) != old || ReadWhole(path) != fresh) Fail("removed what is no leftover");

    for (const std::string& name : { young, other, victim, path }) ::unlink(name.c_str());
}

static void AskForAll()
{
    auto* const pipelines = new Pipeline[WARM_PIPELINES];
    std::vector<std::shared_ptr<Module>> modules;

    for (U32 index = 0; index < WARM_PIPELINES; ++index)
    {
        modules.push_back(NewModule(GpuVulkanGlsl::Stage::Compute, WarmSource(index), "warm"));
        EnqueueCompute(modules.back(), pipelines[index]);
    }

    for (U32 index = 0; index < WARM_PIPELINES; ++index)
    {
        if (Await(pipelines[index], ~0ull) != BuildState::Ready || pipelines[index].handle == VK_NULL_HANDLE) Fail("a pipeline was not built");

        for (U32 other = 0; other < index; ++other)
        {
            if (pipelines[index].handle == pipelines[other].handle) Fail("two different pipelines are the same");
        }
    }

    // The worker frees the text after it has handed out the pipeline.
    for (const std::shared_ptr<Module>& module : modules)
    {
        while (module.use_count() > 1) std::this_thread::yield();
        std::atomic_thread_fence(std::memory_order_acquire);
        if (!module->source.empty()) Fail("the text of a shader was kept");
    }

    // Prewarming reads the SPIR-V from disk, where another thread writes it.
    if (!DrainSpirvStores(10000000000ull)) Fail("the SPIR-V was not written");
}

static std::vector<Recipe> SavedList()
{
    return ParseRecipes(ReadWhole(prewarmPath, PREWARM_FILE_BYTES), PrewarmContext());
}

static void Prewarm()
{
    // The list was garbage when the renderer started, which must not have hurt.
    for (bool read = false; !read; std::this_thread::sleep_for(std::chrono::milliseconds(1)))
    {
        std::lock_guard<std::mutex> lock(buildMutex);

        read = !prewarmContext.empty();
    }

    if (prewarmed != 0u || !SavedList().empty()) Fail("garbage was taken for a list");

    SaveOverLeftovers(GpuVulkanGlsl::CacheDirectory());
    AskForAll();
    {
        std::unique_lock<std::mutex> lock(buildMutex);
        const std::string place = std::exchange(prewarmPath, GpuVulkanGlsl::CacheDirectory() + "/missing/prewarm.bin");
        const U64 before = savedWarm;

        SaveRecipes(lock, 0u);
        if (savedWarm != before || !savingWarmFailed) Fail("a save that failed counts as done");
        prewarmPath = place;
        SaveRecipes(lock, 0u);
        if (savedWarm == before || savingWarmFailed) Fail("the list was not saved");
    }

    std::vector<Recipe> list = SavedList();

    if (list.size() != WARM_PIPELINES) Fail("the list does not have all pipelines");
    if (std::string(list[0].key, PREWARM_KEY_BYTES) != GpuVulkanGlsl::SpirvCacheKey(GpuVulkanGlsl::Stage::Compute, AdaptGlslForDevice(WarmSource(WARM_PIPELINES - 1u))))
        Fail("the pipeline used last is not the first on the list");

    // The next run has them all before anybody asks.
    ForgetPipelines();
    PrewarmWorker();
    if (prewarmed != WARM_PIPELINES) Fail("not everything on the list was built");
    AskForAll();
    if (prewarmHits != WARM_PIPELINES) Fail("a prewarmed pipeline was built again");

    // Draws ask while it is still going on, and the SPIR-V of one pipeline is gone.
    ForgetPipelines();
    ::unlink((GpuVulkanGlsl::CacheDirectory() + "/" + std::string(list[0].key, PREWARM_KEY_BYTES) + ".spv").c_str());

    std::thread racing(PrewarmWorker);

    AskForAll();
    racing.join();
    if (prewarmed >= WARM_PIPELINES || prewarmHits > WARM_PIPELINES || warmPipelines.size() != WARM_PIPELINES) Fail("pipelines were built twice");

    // While draws have as many builds going on as there may be, prewarming does not start.
    ForgetPipelines();
    {
        std::lock_guard<std::mutex> lock(buildMutex);

        drawBuilds += PREWARM_BUILDS;
    }

    std::thread held(PrewarmWorker);

    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    {
        std::lock_guard<std::mutex> lock(buildMutex);

        if (prewarmContext.empty() || prewarmed != 0u || prewarmQueue.size() != WARM_PIPELINES) Fail("prewarming took cores from a draw");
        EndDrawBuild();
    }
    held.join();
    if (prewarmed != WARM_PIPELINES || warmBuilds != 0u) Fail("prewarming did not go on after the draw's build");
    drawBuilds = 0u;

    // The phone is switched off in the middle of it.
    ForgetPipelines();
    buildThreads.emplace_back(PrewarmWorker);

    while (prewarmed == 0u) std::this_thread::yield();

    Shutdown();
    if (prewarmQueue.empty()) Fail("everything was prewarmed before the shutdown, so this proves nothing");
    if (!buildThreads.empty() || SavedList().size() != WARM_PIPELINES) Fail("the shutdown lost what was not built yet");
}

int main()
{
    const std::string cache = CacheForTest();

    setenv(GpuVulkanGlsl::SPIRV_CACHE_ENV, cache.empty() ? "off" : cache.c_str(), 1);
    unsetenv(PREWARM_ENV);

    if (!cache.empty() && !WriteWhole(cache + PREWARM_FILE, std::vector<U8>(1000u, 0x55u))) Fail("the cache directory cannot be written to");
    setenv(CPU_COPY_ENV, "1", 1);
    unsetenv(GpuVulkan::SCANOUT_ENV);
    unsetenv(DIRECT_TARGETS_ENV);

    if (!GpuMetal::Enabled() || !vk.software)
    {
        std::puts("SKIP no Vulkan device of type CPU");
        return 77;
    }

    if (GpuVulkan::ScanoutAvailable()) Fail("Lavapipe composes the display without being asked to");
    if (!vk.hostCopies) Fail("Lavapipe copies surfaces on the GPU");
    if (!vk.directTargets) Fail("Lavapipe copies render targets to sample them");

    std::atomic<bool> done{ false };
    std::thread watchdog([&] {
        for (U32 tenth = 0u; tenth < GIVE_UP_SECONDS * 10u && !done; ++tenth) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (!done) Fail("a ticket never finished: the completion thread and the queue wait for each other");
    });

    U8* const surface = static_cast<U8*>(std::aligned_alloc(PAGE, SURFACE_PAGES * PAGE));
    Buffer work = {};
    U32 overlapping = 0u;

    if (!CreateBuffer(4u * MIB, MemoryKind::Buffer, work)) Fail("no memory");

    for (U32 ticket = 1u; ticket <= TICKETS; ++ticket)
    {
        HostOperation operation = {};
        U64 offset = 0u;

        EnsureCommandBuffer();
        if (!Upload(SURFACE_PAGES * 8u, 8u, offset)) Fail("no upload memory");
        for (U32 page = 0u; page < SURFACE_PAGES; ++page) reinterpret_cast<U64*>(UploadPointer(offset))[page] = reinterpret_cast<U64>(surface + page * PAGE);

        // GPU work before and after the step.
        vkCmdFillBuffer(BeginOperation(Work::Compute), work.handle, 0u, VK_WHOLE_SIZE, ticket);
        operation.fill = true;
        operation.filling.destination.pageIndex = static_cast<U32>(offset / 8u);
        operation.filling.destination.pageCount = SURFACE_PAGES;
        operation.filling.destination.pitch = 1024u;
        operation.filling.destination.bytesPerPixel = 4u;
        operation.filling.destination.blockWidth = operation.filling.destination.blockHeight = 1u;
        operation.filling.width = 256u;
        operation.filling.height = SURFACE_PAGES * 4u;
        operation.filling.byteMask = 0xFu;
        std::memset(operation.filling.packed, static_cast<int>(ticket & 0xFFu), sizeof(operation.filling.packed));
        if (!QueueHostOperation(operation)) Fail("the step was not queued");
        vkCmdFillBuffer(BeginOperation(Work::Readback), work.handle, 0u, VK_WHOLE_SIZE, ~ticket);
        if (GpuMetal::Submit() != ticket) Fail("unexpected ticket");
        overlapping += GpuMetal::Completed(ticket - 1u) ? 0u : 1u;
    }

    GpuMetal::WaitForTicket(TICKETS);
    done = true;
    watchdog.join();

    if (deviceLost) Fail("the device was lost");
    if (surface[0] != (TICKETS & 0xFFu) || surface[SURFACE_PAGES * PAGE - 1u] != (TICKETS & 0xFFu)) Fail("the last fill is not there");
    if (overlapping < TICKETS / 4u) Fail("the tickets hardly overlapped, so this proves nothing");
    // The stamps came with the submissions, so the statistics still say how long each kind of work took.
    if (gpuNanos == 0u || workNanos[static_cast<U32>(Work::Compute)] == 0u || workNanos[static_cast<U32>(Work::Readback)] == 0u)
        Fail("no GPU times were measured");

    if (longestGpuNanos == 0u || longestGpuNanos > gpuNanos) Fail("the longest submission is not one of them");

    SampleTargets();

    const auto longest = [] {
        const std::string line = GpuVulkan::StatsLine();

        return std::strtod(line.c_str() + line.find("longest_submit_ms=") + std::strlen("longest_submit_ms="), nullptr);
    };

    if (longest() <= 0.0 || longest() != 0.0) Fail("the longest submission is not that since the last line");
    GpuMetal::WaitForTicket(GpuMetal::Submit());
    if (deviceLost) Fail("sampling render targets lost the device");

    const double gpuMillis = static_cast<double>(gpuNanos) / 1e6;

    GpuMetal::ResetTotals();
    for (const std::atomic<U64>& count : targetUses)
    {
        if (count != 0u) Fail("a counter of sampled render targets was not reset");
    }

    if (!vk.prewarm) Fail("Lavapipe does not prewarm its pipelines");
    if (!cache.empty())
    {
        Prewarm();
        std::error_code ignored;
        std::filesystem::remove_all(cache, ignored);
    }

    std::printf("%s", cache.empty() ? "SKIPPED prewarming: no directory that only this user can write to\n" : "");
    std::printf("PASS %u tickets with a host step, %u queued behind another, gpu %.1f ms: compute %.1f, readback %.1f, copies %.1f\n", TICKETS,
                overlapping, gpuMillis, static_cast<double>(workNanos[static_cast<U32>(Work::Compute)]) / 1e6,
                static_cast<double>(workNanos[static_cast<U32>(Work::Readback)]) / 1e6,
                static_cast<double>(workNanos[static_cast<U32>(Work::Copy)]) / 1e6);
    std::fflush(stdout);
    std::_Exit(0);
}
