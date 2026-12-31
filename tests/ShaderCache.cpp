// Run with HOME on a trusted absolute path. Each child gets a fresh cache decision.
#include "GpuVulkanGlsl.hpp"

#include <cassert>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace fs = std::filesystem;
namespace Shader = GpuVulkanGlsl;

static const std::string key(64, 'a');
static const std::vector<Types::U32> words = { 0x07230203u, 0u, 0u, 0u, 0u, 0x10038u };

static void CheckDisabled(const fs::path& path)
{
    const pid_t child = fork();
    assert(child >= 0);
    if (child == 0)
    {
        assert(setenv(Shader::SPIRV_CACHE_ENV, path.c_str(), 1) == 0);
        std::vector<Types::U32> loaded;
        assert(!Shader::LoadCachedSpirv(key, loaded));
        assert(!Shader::StoreCachedSpirv(key, words));
        _exit(0);
    }
    int status = 0;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
}

int main()
{
    umask(0077); // the files below start out trusted, whatever the shell's mask is
    std::string pattern = std::string(std::getenv("HOME")) + "/.dm2q-test-XXXXXX";
    assert(mkdtemp(pattern.data()));
    const fs::path root(pattern);
    const fs::path directory = root / "cache";
    const fs::path file = directory / (key + ".spv");
    fs::create_directory(directory);
    std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char*>(words.data()), words.size() * 4);
    fs::create_directory_symlink(directory, root / "link");
    CheckDisabled(root / "link");
    assert(chmod(root.c_str(), 0770) == 0);
    CheckDisabled(directory);
    assert(chmod(root.c_str(), 0700) == 0);
    assert(chmod(directory.c_str(), 0777) == 0);
    CheckDisabled(directory);
    assert(chmod(directory.c_str(), 0700) == 0);

    assert(setenv(Shader::SPIRV_CACHE_ENV, directory.c_str(), 1) == 0);
    std::vector<Types::U32> loaded;
    assert(Shader::LoadCachedSpirv(key, loaded) && loaded == words);
    assert(chmod(file.c_str(), 0660) == 0);
    assert(!Shader::LoadCachedSpirv(key, loaded));
    fs::rename(file, root / "target");
    assert(chmod((root / "target").c_str(), 0600) == 0);
    fs::create_symlink(root / "target", file);
    assert(!Shader::LoadCachedSpirv(key, loaded));
    fs::remove(file);
    assert(mkfifo(file.c_str(), 0600) == 0);
    assert(!Shader::LoadCachedSpirv(key, loaded));
    assert(Shader::StoreCachedSpirv(key, words));
    assert(Shader::LoadCachedSpirv(key, loaded) && loaded == words);
    fs::remove_all(root);
}
