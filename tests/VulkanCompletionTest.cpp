// Exercise the real ticket queue with a simulated timeline, without a Vulkan device.
#include "../src/Platform/GpuVulkan.cpp"
#include <cassert>

static std::atomic<U64> now;
static std::atomic<U32> clockReads;
static U32 successfulWaits;
static U32 stalledWaits;
static U64 stalledNanos;
static U32 notifications;

bool Log::IsEnabled(Category, Level) { return false; }
void Log::Emit(Category, Level, const char*, ...) {}
U64 Clock::HostNanos()
{
    ++clockReads;
    return now.load();
}

// Stands in for GpuMemory.cpp: a claim with a page table no longer holds.
static U32 refusedWrites;

bool GpuMemory::WriteClaimed(const GpuMemory::Claim& claim, U8* host, U64 offset, const void* data, U64 bytes)
{
    if (claim.pageTable != 0u)
    {
        ++refusedWrites;
        return false;
    }

    std::memcpy(host + offset, data, bytes);

    return true;
}

VkResult vkGetQueryPoolResults(VkDevice, VkQueryPool, U32, U32, std::size_t, void*, VkDeviceSize, VkQueryResultFlags)
{
    std::abort();
}

// What the completion thread does with the semaphores of host steps, in order: R1 is a wait for the queue to reach step 1, F1 ends it.
static std::string hostEvents;
static U8 surface[2 * PAGE];

static VkSemaphore FakeSemaphore(U64 value)
{
    return reinterpret_cast<VkSemaphore>(value);
}

VkResult vkSignalSemaphore(VkDevice, const VkSemaphoreSignalInfo* info)
{
    assert(info->semaphore == hostFinished);
    hostEvents += "F" + std::to_string(info->value);

    // The queue goes on from here, so the step's copies have to be complete, and later ones must not have begun.
    if (info->value == 1u) assert(surface[0] == 7u && surface[PAGE - 1u] == 7u && surface[PAGE] == 0u);
    if (info->value == 2u) assert(surface[PAGE] == 7u && surface[2u * PAGE - 1u] == 7u);

    return VK_SUCCESS;
}

VkResult vkWaitSemaphores(VkDevice, const VkSemaphoreWaitInfo* info, U64 timeout)
{
    assert(info->semaphoreCount == 1u && timeout > 0u);

    if (*info->pSemaphores == hostReached)
    {
        hostEvents += "R" + std::to_string(*info->pValues);

        return VK_SUCCESS;
    }

    assert(*info->pSemaphores == timeline);
    if (*info->pValues == 1u)
    {
        // A transient timeout must not disable a healthy device.
        now += timeout;
        return ++successfulWaits == 1u ? VK_TIMEOUT : VK_SUCCESS;
    }

    assert(*info->pValues == 2u && !deviceLost);
    assert(stalledNanos + timeout <= 10000000000ull);
    // First wait returns a little late. The last wait must use only the remaining budget.
    const U64 elapsed = timeout + (++stalledWaits == 1u ? 250000000u : 0u);
    stalledNanos += elapsed;
    now += elapsed;
    return VK_TIMEOUT;
}

static GpuMetalMsl::SurfaceLayout SurfacePage(U32 page)
{
    GpuMetalMsl::SurfaceLayout layout = {};

    layout.pageIndex = page;
    layout.pageCount = 1u;
    layout.pitch = 256u;
    layout.bytesPerPixel = 4u;
    layout.blockWidth = layout.blockHeight = 1u;

    return layout;
}

static HostOperation FillPage(U32 page, U8 value)
{
    HostOperation operation = {};

    operation.fill = true;
    operation.filling.destination = SurfacePage(page);
    operation.filling.width = 64u;
    operation.filling.height = 16u;
    operation.filling.byteMask = 0xFu;
    std::memset(operation.filling.packed, value, sizeof(operation.filling.packed));

    return operation;
}

static HostOperation CopyPage(U32 from, U32 to)
{
    HostOperation operation = {};

    operation.copy.source = SurfacePage(from);
    operation.copy.destination = SurfacePage(to);
    operation.copy.width = 64u;
    operation.copy.height = 16u;
    operation.copy.sourceSamples = operation.copy.destinationSamples = 1u;

    return operation;
}

// Lavapipe takes far longer to compose the display than the CPU code does, so there it has to be asked for. A GPU keeps its default.
static_assert(!GpuVulkan::ScanoutWanted("", true) && !GpuVulkan::ScanoutWanted("0", true) && !GpuVulkan::ScanoutWanted("yes", true));
static_assert(GpuVulkan::ScanoutWanted("1", true));
static_assert(GpuVulkan::ScanoutWanted("", false) && GpuVulkan::ScanoutWanted("1", false) && GpuVulkan::ScanoutWanted("yes", false));
static_assert(!GpuVulkan::ScanoutWanted("0", false));

static Recipe GraphicsRecipe(char digit)
{
    Recipe recipe = {};
    VkPipelineColorBlendAttachmentState blend = {};

    std::memset(recipe.key, digit, sizeof(recipe.key));
    recipe.attachmentCount = 1u;
    recipe.formats[0] = VK_FORMAT_R8G8B8A8_UNORM;
    blend.colorWriteMask = 0xFu;
    std::memcpy(recipe.blend[0], &blend, sizeof(blend));

    return recipe;
}

// The list of pipelines to prewarm is a file that may hold anything: it is taken as a whole or not at all.
static void TestPrewarmList()
{
    const std::string context(PREWARM_KEY_BYTES, 'c');
    const std::vector<Recipe> recipes = { GraphicsRecipe('1'), GraphicsRecipe('2'), GraphicsRecipe('3') };
    const std::vector<U8> good = PackRecipes(recipes, context);
    const auto count = [&](const std::vector<U8>& data) { return ParseRecipes(data, context).size(); };
    // One change to a recipe, in a list whose checksum is right.
    const auto accepts = [&](auto change) {
        Recipe recipe = GraphicsRecipe('1');

        change(recipe);

        return count(PackRecipes({ recipe }, context)) == 1u;
    };

    assert(count(good) == 3u && std::memcmp(ParseRecipes(good, context).data(), recipes.data(), 3u * sizeof(Recipe)) == 0);
    assert(count(PackRecipes({}, context)) == 0u && count({}) == 0u);

    // Cut off anywhere, too long, or with any byte changed.
    for (std::size_t bytes = 0u; bytes < good.size(); ++bytes)
    {
        assert(count(std::vector<U8>(good.begin(), good.begin() + static_cast<std::ptrdiff_t>(bytes))) == 0u);

        std::vector<U8> bad = good;

        bad[bytes] ^= 0x10u;
        assert(count(bad) == 0u);
    }

    std::vector<U8> longer = good;

    longer.push_back(0u);
    assert(count(longer) == 0u);
    assert(count(std::vector<U8>(PREWARM_FILE_BYTES + 1u, 0u)) == 0u);
    // More entries than allowed are not written, and a count that says so is not believed.
    assert(count(PackRecipes(std::vector<Recipe>(PREWARM_ENTRIES + 10u, recipes[0]), context)) == PREWARM_ENTRIES);

    // For another driver or generator, or in another format.
    assert(ParseRecipes(good, std::string(PREWARM_KEY_BYTES, 'd')).empty() && ParseRecipes(good, std::string()).empty());

    std::vector<U8> old = good;
    PrewarmHeader header = {};

    std::memcpy(&header, old.data(), sizeof(header));
    header.version = PREWARM_VERSION + 1u;
    header.checksum = 0u;
    std::memcpy(old.data(), &header, sizeof(header));
    header.checksum = PrewarmChecksum(old.data(), old.size());
    std::memcpy(old.data(), &header, sizeof(header));
    assert(count(old) == 0u);

    assert(accepts([](Recipe&) {}));
    assert(accepts([](Recipe& recipe) { recipe = Recipe{}; std::memset(recipe.key, 'a', sizeof(recipe.key)); recipe.compute = 1u; }));
    assert(!accepts([](Recipe& recipe) { recipe.key[5] = '/'; }));
    assert(!accepts([](Recipe& recipe) { recipe.compute = 1u; }));
    assert(!accepts([](Recipe& recipe) { recipe.nativeOnly = 2u; }));
    assert(!accepts([](Recipe& recipe) { recipe.attachmentCount = GpuDraw::MAX_TARGETS + 1u; }));
    assert(!accepts([](Recipe& recipe) { recipe.attachmentCount = 2u; }));
    assert(!accepts([](Recipe& recipe) { recipe.attachmentCount = 0u; }));
    assert(!accepts([](Recipe& recipe) { recipe.formats[0] = VK_FORMAT_D32_SFLOAT; }));
    assert(!accepts([](Recipe& recipe) { recipe.blend[0][0] = 2u; }));
    assert(!accepts([](Recipe& recipe) { recipe.blend[0][1] = 1000u; }));
    assert(!accepts([](Recipe& recipe) { recipe.blend[0][3] = 1000148000u; }));
    assert(!accepts([](Recipe& recipe) { recipe.blend[7][0] = 1u; }));
    assert(!accepts([](Recipe& recipe) { recipe.formats[0] = 0xFFFFFFFFu; }));
    assert(!accepts([](Recipe& recipe) { std::memset(recipe.blend[0], 0xFF, sizeof(recipe.blend[0])); }));

    // A guest can make this one: only its second target blends with a second source. It must not cost the others their place.
    Recipe dual = GraphicsRecipe('7');

    dual.attachmentCount = 2u;
    dual.formats[1] = dual.formats[0];
    std::memcpy(dual.blend[1], dual.blend[0], sizeof(dual.blend[0]));
    dual.blend[1][0] = VK_TRUE;
    assert(ValidRecipe(dual));
    dual.blend[1][2] = VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    assert(!ValidRecipe(dual));

    const std::vector<Recipe> rest = ParseRecipes(PackRecipes({ recipes[0], dual, recipes[1] }, context), context);

    assert(rest.size() == 2u && rest[0].key[0] == '1' && rest[1].key[0] == '2');

    // A module for another stage would crash the driver.
    const std::vector<U32> compute = { 0x07230203u, 0x10600u, 0u, 9u, 0u, (5u << 16) | 15u, 5u, 1u, 0x6E69616Du, 0u };

    assert(SpirvIsFor(compute, true) && !SpirvIsFor(compute, false));
    assert(!SpirvIsFor(std::vector<U32>(compute.begin(), compute.begin() + 5), true) && !SpirvIsFor(std::vector<U32>(compute.begin(), compute.end() - 1), true));
}

// Who builds a pipeline that both a draw and the prewarming threads want.
static void TestPrewarmJoin()
{
    const VkPipeline handle = reinterpret_cast<VkPipeline>(0x1234u);
    const Recipe recipe = GraphicsRecipe('4');
    Pipeline draws[4];
    WarmPipeline* warm = nullptr;
    const auto ask = [&](Pipeline& pipeline) {
        BuildJob job = {};

        job.pipeline = &pipeline;
        warm = nullptr;

        return TakeWarm(job, recipe, warm);
    };

    // Being prewarmed: the draws wait for that build, and get its pipeline.
    WarmPipeline& entry = NewWarm(RecipeIdentity(recipe), recipe, WarmState::Building);

    entry.listed = entry.prewarmed = true;
    assert(ask(draws[0]) && ask(draws[1]) && draws[0].state == BuildState::Pending && prewarmHits == 2u);
    FinishWarm(entry, handle);
    assert(draws[0].state == BuildState::Ready && draws[0].handle == handle && draws[1].handle == handle && buildJobs.empty());
    assert(ask(draws[2]) && draws[2].state == BuildState::Ready && draws[2].handle == handle && prewarmHits == 3u);

    // It fails: the draws build it themselves, once.
    entry.state = WarmState::Building;
    draws[0].state = draws[1].state = BuildState::Pending;
    assert(ask(draws[0]) && ask(draws[1]));
    FinishWarm(entry, VK_NULL_HANDLE);
    assert(draws[0].state == BuildState::Pending && buildJobs.size() == 2u);
    buildJobs.clear();
    assert(!ask(draws[0]) && warm == &entry && entry.state == WarmState::Building && ask(draws[1]));
    FinishWarm(entry, VK_NULL_HANDLE);
    assert(!ask(draws[1]) && warm == nullptr);

    // Not started yet: the draw does not wait for its turn.
    entry.state = WarmState::Queued;
    assert(!ask(draws[3]) && warm == &entry && entry.state == WarmState::Building && !entry.prewarmed);
    FinishWarm(entry, handle);

    // The list for the next run: what was used last, then what nobody used, and that not forever.
    const Recipe second = GraphicsRecipe('5');
    const Recipe third = GraphicsRecipe('6');
    WarmPipeline& unused = NewWarm(RecipeIdentity(second), second, WarmState::Queued);
    WarmPipeline& newest = NewWarm(RecipeIdentity(third), third, WarmState::Ready);

    unused.listed = true;
    entry.lastUsed = 1u;
    newest.lastUsed = 2u;

    std::vector<Recipe> next = CurrentRecipes();

    assert(next.size() == 3u && next[0].key[0] == '6' && next[1].key[0] == '4' && next[2].key[0] == '5');

    // One that no list may have is left out.
    Recipe dual = GraphicsRecipe('7');

    dual.attachmentCount = 2u;
    dual.formats[1] = dual.formats[0];
    dual.blend[1][1] = VK_BLEND_FACTOR_SRC1_COLOR;
    NewWarm(RecipeIdentity(dual), dual, WarmState::Ready).lastUsed = 3u;
    next = CurrentRecipes();
    assert(next.size() == 3u && next[0].key[0] == '6');

    // What had no use stays as long as there is room, and is the first to go when there is none.
    for (U32 index = 0; index < PREWARM_ENTRIES - 2u; ++index)
    {
        Recipe more = GraphicsRecipe('8');

        std::snprintf(more.key, sizeof(more.key), "%063x", index);
        more.key[sizeof(more.key) - 1u] = '0';
        NewWarm(RecipeIdentity(more), more, WarmState::Ready).lastUsed = 10u + index;
        next = CurrentRecipes();
        assert(next.size() == std::min<std::size_t>(4u + index, PREWARM_ENTRIES));
        assert((next.back().key[0] == '5') == (index + 1u < PREWARM_ENTRIES - 2u));
    }

    buildJobs.clear();
}

int main()
{
    TestPrewarmList();
    TestPrewarmJoin();
    timeline = FakeSemaphore(1u);
    hostReached = FakeSemaphore(2u);
    hostFinished = FakeSemaphore(3u);

    const U64 surfacePages[2] = { reinterpret_cast<U64>(surface), reinterpret_cast<U64>(surface + PAGE) };
    U8 fences[3] = {};
    U8 guest[3] = {};
    U8 readback[PAGE] = { 42u };
    U8 unmapped[2] = {};
    GpuMetal::SetCompletionNotifier([] { ++notifications; });
    for (U32 i = 0u; i < 3u; ++i)
    {
        Completion item = {};
        item.ticket = i + 1u;
        item.writes.push_back({ &fences[i], 0u, 1u, { 1u } });
        item.pages.push_back({ nullptr, &guest[i], readback, 0u, 0u });
        item.spans.push_back({ 0u, 0u, 1u });
        if (i != 1u)
        {
            // The first ticket completes and the last one is lost with the device. Neither may deliver to memory that was unmapped.
            const GpuMemory::Claim gone = { 1u, 0u, 1u };

            item.writes.push_back({ &unmapped[0], 0u, 1u, { 1u }, gone });
            item.pages.push_back({ nullptr, &unmapped[1], readback, 0u, 0u, gone });
            item.spans.push_back({ 1u, 0u, 1u });
        }
        // The first ticket's steps run in order. Those of the last one do not, as the device is lost by then, but the queue is let go.
        if (i == 0u) item.hostSteps = { { FillPage(0u, 7u) }, { CopyPage(0u, 1u) } };
        if (i == 2u) item.hostSteps = { { FillPage(0u, 9u) }, { FillPage(1u, 9u) } };

        item.hostBase = i == 0u ? 0u : 2u;
        item.hostPages = surfacePages;
        completions.push_back(std::move(item));
    }
    completionStopping = true;

    std::thread tail([&] {
        GpuMetal::WaitForTicket(3u);
        assert(fences[2] == 1u);
    });
    std::thread terminal([&] {
        GpuMetal::WaitForTicket(4u);
        assert(deviceLost && fences[2] == 1u);
    });
    while (clockReads < 2u) std::this_thread::yield();
    CompletionWorker();
    tail.join();
    terminal.join();

    assert(successfulWaits == 2u && stalledWaits == 5u && stalledNanos == 10000000000ull);
    assert(notifications == 3u && GpuMetal::Completed(3u) && !GpuMetal::Completed(4u));
    assert(fences[0] == 1u && fences[1] == 1u && fences[2] == 1u);
    assert(guest[0] == 42u && guest[1] == 0u && guest[2] == 0u);
    assert(unmapped[0] == 0u && unmapped[1] == 0u && refusedWrites == 3u);
    assert(!Reusable(2u));
    assert(hostEvents == "R1F1R2F2F4" && surface[0] == 7u && surface[PAGE] == 7u);
}
