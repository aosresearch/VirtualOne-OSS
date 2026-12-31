#include "SePolicyRam.hpp"

#include "DebugBridge.hpp"
#include "Kaslr.hpp"
#include "Log.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace
{
    constexpr uint64_t HIGH_MASK = 0xFFFF000000000000ULL;
    constexpr uint32_t SELINUX_POLICY_MAGIC = 0xF97CFF8CU;
    constexpr uint32_t SELINUX_POLICY_MIN_BYTES = 64u;
    constexpr uint32_t SELINUX_POLICY_MAX_BYTES = 32u * 1024u * 1024u;
    constexpr uint32_t MAX_TASK_WALK = 8192u;
    constexpr uint32_t MAX_THREAD_WALK = 1024u;
    constexpr uint32_t MAX_DENTRY_DEPTH = 32u;
    constexpr uint32_t SECINITSID_NUM = 27u;
    constexpr uint32_t SIDTAB_LEAF_ENTRIES = 39u;
    constexpr uint32_t SIDTAB_INNER_ENTRIES = 512u;
    constexpr uint32_t SIDTAB_MAX_LEVELS = 4u;
    // Linux 5.15 CAP_LAST_CAP = 40: grants hostlinkd-dm2q-guest its required service capabilities.
    constexpr uint64_t WORKER_CAP_MASK = 0x000001FFFFFFFFFFULL;

    struct KernelOffsets
    {
        uint64_t initTask = 0;
        uint64_t selWriteLoad = 0;
        uint64_t selWriteLoadVmallocCall = 0;
        uint64_t securityLoadPolicy = 0;
        uint64_t selinuxState = 0;
        uint64_t selinuxBlobSizes = 0;
        uint64_t defexCredsFastHash = 0;
        uint64_t defexCredsOverflowHash = 0;

        // task_struct
        uint32_t offTaskTasks = 1232u;
        uint32_t offTaskMm = 1312u;
        uint32_t offTaskPid = 1496u;
        uint32_t offTaskTgid = 1500u;
        uint32_t offTaskThreadNode = 1688u;
        uint32_t offTaskRealCred = 1936u;
        uint32_t offTaskCred = 1944u;
        uint32_t offTaskComm = 1960u;
        uint32_t offTaskSignal = 2032u;

        // signal_struct
        uint32_t offSignalThreadHead = 16u;

        // cred
        uint32_t offCredUid = 4u;
        uint32_t offCredGid = 8u;
        uint32_t offCredSuid = 12u;
        uint32_t offCredSgid = 16u;
        uint32_t offCredEuid = 20u;
        uint32_t offCredEgid = 24u;
        uint32_t offCredFsuid = 28u;
        uint32_t offCredFsgid = 32u;
        uint32_t offCredCapInh = 40u;
        uint32_t offCredCapPrm = 48u;
        uint32_t offCredCapEff = 56u;
        uint32_t offCredCapBset = 64u;
        uint32_t offCredCapAmb = 72u;
        uint32_t offCredSecurity = 120u;

        // task_security_struct
        uint32_t offTsecOsid = 0u;
        uint32_t offTsecSid = 4u;
        uint32_t offTsecExecSid = 8u;

        // mm_struct / file / path / dentry / qstr
        uint32_t offMmExeFile = 856u;
        uint32_t offFilePath = 16u;
        uint32_t offPathDentry = 8u;
        uint32_t offDentryParent = 24u;
        uint32_t offDentryName = 32u;
        uint32_t offQstrLen = 4u;
        uint32_t offQstrName = 8u;

        // selinux_state / selinux_policy / sidtab / sidtab_entry / context
        uint32_t offSeEnforcing = 0u;
        uint32_t offSeInitialized = 2u;
        uint32_t offSePolicy = 80u;
        uint32_t offPolicySidtab = 0u;
        uint32_t offSidtabRoots = 0u;
        uint32_t offSidtabCount = 32u;
        uint32_t offSidtabIsids = 88u;
        uint32_t sizeSidtabIsidEntry = 112u;
        uint32_t offSidtabIsidSet = 0u;
        uint32_t offSidtabIsidEntry = 8u;
        uint32_t sizeSidtabEntry = 104u;
        uint32_t offSidtabEntrySid = 0u;
        uint32_t offSidtabEntryCtx = 8u;
        uint32_t offCtxUser = 0u;
        uint32_t offCtxRole = 4u;
        uint32_t offCtxType = 8u;

        bool profileLoaded = false;
        std::string profilePath;
    };

    struct VcpuBpState
    {
        uint32_t armedMask = 0;
        int8_t slotVmalloc = -1;
        int8_t slotLoadPolicy = -1;
        bool rearming = false;
        uint32_t rearmSlot = 0;
        uint64_t rearmPc = 0;
        uint64_t savedCpsr = 0;
    };

    struct PauseGuard
    {
        bool active = false;
        explicit PauseGuard(uint32_t timeoutMs)
        {
            active = DebugBridge::PauseAll(timeoutMs);
        }
        ~PauseGuard()
        {
            if (active) DebugBridge::ResumeAll();
        }
        PauseGuard(const PauseGuard&) = delete;
        PauseGuard& operator=(const PauseGuard&) = delete;
    };

    std::mutex gMutex;
    std::string gPolicyPath;
    std::string gMetaPath;
    std::string gProfilePath;
    std::string gDumpPath;
    std::string gDomainName = "hl_guest_worker";
    uint32_t gDomainTypeVal = 0;
    uint32_t gDomainUserVal = 1u;
    uint32_t gDomainRoleVal = 4u;
    std::vector<uint8_t> gPolicyBytes;
    KernelOffsets gOff;

    constexpr uint32_t SLIDE_PASSES = 200u;
    constexpr uint32_t SLIDE_PASS_MILLIS = 50u;
    std::atomic<uint64_t> gSlide{0};
    std::atomic<bool> gSlideKnown{false};
    std::atomic<bool> gSlideSearch{false};
    std::thread* gSlideThread = nullptr;

    std::atomic<bool> gEnabled{false};
    std::atomic<bool> gDumpOnly{false};
    std::atomic<bool> gDumped{false};
    std::atomic<bool> gBpsArmed{false};
    std::atomic<bool> gSwapped{false};
    std::atomic<uint32_t> gSwapCount{0};
    std::atomic<bool> gDebugRefHeld{false};
    std::atomic<size_t> gStockBytes{0};
    std::atomic<uint64_t> gElevatedCount{0};
    std::atomic<uint32_t> gLastResolvedSid{0};
    std::atomic<uint64_t> gKernelTtbr1{0};
    std::atomic<uint64_t> gKernelTcr{0};
    std::atomic<bool> gRegistered{false};

    VcpuBpState gVcpu[DebugBridge::MAX_CORES];

    bool IsKernelPtr(uint64_t va)
    {
        return (va & HIGH_MASK) == HIGH_MASK;
    }

    bool ResolveSlide(uint64_t ttbr1, uint64_t tcr)
    {
        uint64_t slide = 0;
        if (ttbr1 == 0 || tcr == 0 ||
            !Kaslr::FindSlide(gOff.initTask, gOff.offTaskComm, gOff.offTaskTasks, gSlide,
                              [&](uint64_t va, void* out, size_t size) { return DebugBridge::ReadKernelVa(ttbr1, tcr, va, out, size); },
                              slide))
            return false;
        if (gSlide.exchange(slide) != slide)
        {
            LOG_INFO(Log::Category::Cpu, "sepolicy-ram: kernel KASLR slide 0x%llx", static_cast<unsigned long long>(slide));
        }
        gSlideKnown.store(true, std::memory_order_release);
        return true;
    }

    void SearchSlide()
    {
        for (uint32_t pass = 0; pass < SLIDE_PASSES && gSlideSearch.load(std::memory_order_acquire); ++pass)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(SLIDE_PASS_MILLIS));
            if (gSlideKnown.load(std::memory_order_acquire)) return;
            DebugBridge::RequestDebugSync();
        }
    }

    void StopSlideSearch()
    {
        gSlideSearch.store(false, std::memory_order_release);
        if (!gSlideThread) return;
        gSlideThread->join();
        delete gSlideThread;
        gSlideThread = nullptr;
    }

    bool WriteKernelVa(uint64_t ttbr1, uint64_t tcr, uint64_t va, const void* in, size_t len)
    {
        return DebugBridge::WriteVa(ttbr1, tcr, true, va, in, len);
    }

    bool FileExists(const std::string& path)
    {
        if (path.empty()) return false;
        struct stat st = {};
        return ::stat(path.c_str(), &st) == 0 && S_ISREG(st.st_mode);
    }

    bool ReadFileBytes(const std::string& path, std::vector<uint8_t>& out, size_t maxBytes, std::string& error)
    {
        out.clear();
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp)
        {
            error = "cannot open file: " + path;
            return false;
        }
        if (std::fseek(fp, 0, SEEK_END) != 0)
        {
            std::fclose(fp);
            error = "fseek failed: " + path;
            return false;
        }
        const long sz = std::ftell(fp);
        if (sz <= 0 || static_cast<size_t>(sz) > maxBytes)
        {
            std::fclose(fp);
            error = "invalid file size: " + path;
            return false;
        }
        std::rewind(fp);
        out.resize(static_cast<size_t>(sz));
        const size_t nread = std::fread(out.data(), 1, out.size(), fp);
        std::fclose(fp);
        if (nread != out.size())
        {
            out.clear();
            error = "short read on file: " + path;
            return false;
        }
        return true;
    }

    bool ParseU64Auto(const std::string& text, uint64_t& out)
    {
        if (text.empty()) return false;
        if (text[0] == '+' || text[0] == '-') return false;
        int base = 10;
        const char* p = text.c_str();
        if (text.size() > 2 && text[0] == '0' && (text[1] == 'x' || text[1] == 'X'))
        {
            base = 16;
            p += 2;
        }
        if (*p == '\0') return false;
        for (const char* q = p; *q != '\0'; ++q)
        {
            const unsigned char c = static_cast<unsigned char>(*q);
            if (base == 16 ? !std::isxdigit(c) : !std::isdigit(c)) return false;
        }
        errno = 0;
        char* end = nullptr;
        const unsigned long long v = std::strtoull(p, &end, base);
        if (errno != 0 || end == p || *end != '\0') return false;
        out = static_cast<uint64_t>(v);
        return true;
    }

    class JsonWalker
    {
    public:
        explicit JsonWalker(const std::string& src) : mSrc(src), mPos(0) {}

        template <typename Fn>
        bool Walk(Fn&& onLeaf)
        {
            SkipWs();
            return WalkValue("", onLeaf);
        }

    private:
        const std::string& mSrc;
        size_t mPos;

        void SkipWs()
        {
            while (mPos < mSrc.size())
            {
                const char c = mSrc[mPos];
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++mPos;
                else break;
            }
        }

        bool ReadString(std::string& out)
        {
            SkipWs();
            if (mPos >= mSrc.size() || mSrc[mPos] != '"') return false;
            ++mPos;
            out.clear();
            while (mPos < mSrc.size())
            {
                const char c = mSrc[mPos++];
                if (c == '"') return true;
                if (c == '\\')
                {
                    if (mPos >= mSrc.size()) return false;
                    const char esc = mSrc[mPos++];
                    switch (esc)
                    {
                        case '"': out.push_back('"'); break;
                        case '\\': out.push_back('\\'); break;
                        case '/': out.push_back('/'); break;
                        case 'n': out.push_back('\n'); break;
                        case 'r': out.push_back('\r'); break;
                        case 't': out.push_back('\t'); break;
                        default: out.push_back(esc); break;
                    }
                }
                else
                {
                    out.push_back(c);
                }
            }
            return false;
        }

        bool ReadScalar(std::string& out, bool& isString)
        {
            SkipWs();
            if (mPos >= mSrc.size()) return false;
            if (mSrc[mPos] == '"')
            {
                isString = true;
                return ReadString(out);
            }
            isString = false;
            const size_t start = mPos;
            while (mPos < mSrc.size())
            {
                const char c = mSrc[mPos];
                if (c == ',' || c == '}' || c == ']' || c == ' ' || c == '\t' || c == '\r' || c == '\n') break;
                ++mPos;
            }
            if (mPos == start) return false;
            out.assign(mSrc, start, mPos - start);
            return true;
        }

        template <typename Fn>
        bool WalkValue(const std::string& path, Fn&& onLeaf)
        {
            SkipWs();
            if (mPos >= mSrc.size()) return false;
            const char c = mSrc[mPos];
            if (c == '{')
            {
                ++mPos;
                SkipWs();
                if (mPos < mSrc.size() && mSrc[mPos] == '}')
                {
                    ++mPos;
                    return true;
                }
                while (mPos < mSrc.size())
                {
                    std::string key;
                    if (!ReadString(key)) return false;
                    SkipWs();
                    if (mPos >= mSrc.size() || mSrc[mPos] != ':') return false;
                    ++mPos;
                    const std::string child = path.empty() ? key : (path + "." + key);
                    if (!WalkValue(child, onLeaf)) return false;
                    SkipWs();
                    if (mPos >= mSrc.size()) return false;
                    if (mSrc[mPos] == ',')
                    {
                        ++mPos;
                        continue;
                    }
                    if (mSrc[mPos] == '}')
                    {
                        ++mPos;
                        return true;
                    }
                    return false;
                }
                return false;
            }
            if (c == '[')
            {
                ++mPos;
                SkipWs();
                if (mPos < mSrc.size() && mSrc[mPos] == ']')
                {
                    ++mPos;
                    return true;
                }
                size_t idx = 0;
                while (mPos < mSrc.size())
                {
                    char idxBuf[32];
                    std::snprintf(idxBuf, sizeof(idxBuf), "[%zu]", idx++);
                    if (!WalkValue(path + idxBuf, onLeaf)) return false;
                    SkipWs();
                    if (mPos >= mSrc.size()) return false;
                    if (mSrc[mPos] == ',')
                    {
                        ++mPos;
                        continue;
                    }
                    if (mSrc[mPos] == ']')
                    {
                        ++mPos;
                        return true;
                    }
                    return false;
                }
                return false;
            }
            std::string val;
            bool isStr = false;
            if (!ReadScalar(val, isStr)) return false;
            onLeaf(path, val, isStr);
            return true;
        }
    };

    bool LoadMetadataJsonLocked(const std::string& path, std::string& error)
    {
        std::vector<uint8_t> raw;
        if (!ReadFileBytes(path, raw, 2u * 1024u * 1024u, error)) return false;
        const std::string text(reinterpret_cast<const char*>(raw.data()), raw.size());
        JsonWalker walker(text);
        if (!walker.Walk([&](const std::string& key, const std::string& val, bool isStr) {
                uint64_t num = 0;
                if ((key == "domainName" || key == "qaDomainName") && isStr && !val.empty())
                {
                    gDomainName = val;
                }
                else if ((key == "domainTypeVal" || key == "qaDomainTypeVal") && ParseU64Auto(val, num) && num > 0 && num <= 0xFFFFULL)
                {
                    gDomainTypeVal = static_cast<uint32_t>(num);
                }
                else if ((key == "domainUserVal" || key == "qaDomainUserVal") && ParseU64Auto(val, num) && num > 0 && num <= 0xFFFFULL)
                {
                    gDomainUserVal = static_cast<uint32_t>(num);
                }
                else if ((key == "domainRoleVal" || key == "qaDomainRoleVal") && ParseU64Auto(val, num) && num > 0 && num <= 0xFFFFULL)
                {
                    gDomainRoleVal = static_cast<uint32_t>(num);
                }
                else if (key == "stockSize" && ParseU64Auto(val, num) && num > 0)
                {
                    if (gStockBytes.load(std::memory_order_relaxed) == 0)
                    {
                        gStockBytes.store(static_cast<size_t>(num), std::memory_order_relaxed);
                    }
                }
            }))
        {
            error = "invalid JSON in metadata file: " + path;
            return false;
        }
        return true;
    }

    bool LoadProfileJsonLocked(const std::string& path, std::string& error)
    {
        std::vector<uint8_t> raw;
        if (!ReadFileBytes(path, raw, 8u * 1024u * 1024u, error)) return false;
        const std::string text(reinterpret_cast<const char*>(raw.data()), raw.size());
        KernelOffsets next = gOff;
        uint32_t matched = 0;
        JsonWalker walker(text);
        if (!walker.Walk([&](const std::string& key, const std::string& val, bool /*isStr*/) {
                uint64_t num = 0;
                if (!ParseU64Auto(val, num)) return;

                if (key == "symbols.init_task.addr") { next.initTask = num; ++matched; }
                else if (key == "symbols.sel_write_load.addr") { next.selWriteLoad = num; ++matched; }
                else if (key == "symbols.security_load_policy.addr") { next.securityLoadPolicy = num; ++matched; }
                else if (key == "symbols.selinux_state.addr") { next.selinuxState = num; ++matched; }
                else if (key == "symbols.selinux_blob_sizes.addr") { next.selinuxBlobSizes = num; ++matched; }
                else if (key == "symbols.creds_fast_hash.addr") { next.defexCredsFastHash = num; ++matched; }
                else if (key == "symbols.creds_hash.addr") { next.defexCredsOverflowHash = num; ++matched; }
                else if (key == "derivedSites.sel_write_load_vmalloc_calls[0].callAddr") { next.selWriteLoadVmallocCall = num; ++matched; }
                else if (key == "structs.task_struct.offsets.tasks") { next.offTaskTasks = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.task_struct.offsets.mm") { next.offTaskMm = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.task_struct.offsets.pid") { next.offTaskPid = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.task_struct.offsets.tgid") { next.offTaskTgid = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.task_struct.offsets.thread_node") { next.offTaskThreadNode = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.task_struct.offsets.real_cred") { next.offTaskRealCred = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.task_struct.offsets.cred") { next.offTaskCred = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.task_struct.offsets.comm") { next.offTaskComm = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.task_struct.offsets.signal") { next.offTaskSignal = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.signal_struct.offsets.thread_head") { next.offSignalThreadHead = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.cred.offsets.uid") { next.offCredUid = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.cred.offsets.gid") { next.offCredGid = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.cred.offsets.suid") { next.offCredSuid = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.cred.offsets.sgid") { next.offCredSgid = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.cred.offsets.euid") { next.offCredEuid = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.cred.offsets.egid") { next.offCredEgid = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.cred.offsets.fsuid") { next.offCredFsuid = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.cred.offsets.fsgid") { next.offCredFsgid = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.cred.offsets.cap_inheritable") { next.offCredCapInh = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.cred.offsets.cap_permitted") { next.offCredCapPrm = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.cred.offsets.cap_effective") { next.offCredCapEff = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.cred.offsets.cap_bset") { next.offCredCapBset = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.cred.offsets.cap_ambient") { next.offCredCapAmb = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.cred.offsets.security") { next.offCredSecurity = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.task_security_struct.offsets.osid") { next.offTsecOsid = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.task_security_struct.offsets.sid") { next.offTsecSid = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.task_security_struct.offsets.exec_sid") { next.offTsecExecSid = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.mm_struct.offsets.exe_file") { next.offMmExeFile = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.file.offsets.f_path") { next.offFilePath = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.path.offsets.dentry") { next.offPathDentry = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.dentry.offsets.d_parent") { next.offDentryParent = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.dentry.offsets.d_name") { next.offDentryName = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.qstr.offsets.len") { next.offQstrLen = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.qstr.offsets.name") { next.offQstrName = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.selinux_state.offsets.enforcing") { next.offSeEnforcing = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.selinux_state.offsets.initialized") { next.offSeInitialized = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.selinux_state.offsets.policy") { next.offSePolicy = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.selinux_policy.offsets.sidtab") { next.offPolicySidtab = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.sidtab.offsets.roots") { next.offSidtabRoots = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.sidtab.offsets.count") { next.offSidtabCount = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.sidtab.offsets.isids") { next.offSidtabIsids = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.sidtab_isid_entry.size") { next.sizeSidtabIsidEntry = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.sidtab_isid_entry.offsets.set") { next.offSidtabIsidSet = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.sidtab_isid_entry.offsets.entry") { next.offSidtabIsidEntry = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.sidtab_entry.size") { next.sizeSidtabEntry = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.sidtab_entry.offsets.sid") { next.offSidtabEntrySid = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.sidtab_entry.offsets.context") { next.offSidtabEntryCtx = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.context.offsets.user") { next.offCtxUser = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.context.offsets.role") { next.offCtxRole = static_cast<uint32_t>(num); ++matched; }
                else if (key == "structs.context.offsets.type") { next.offCtxType = static_cast<uint32_t>(num); ++matched; }
            }))
        {
            error = "invalid JSON in kernel offsets profile: " + path;
            return false;
        }
        if (matched < 5u || next.initTask == 0 || next.securityLoadPolicy == 0 || next.selinuxState == 0)
        {
            error = "kernel offsets profile missing required SELinux/task symbols: " + path;
            return false;
        }
        next.profileLoaded = true;
        next.profilePath = path;
        gOff = next;
        LOG_INFO(Log::Category::Cpu, "sepolicy-ram: loaded kernel offsets profile %s (%u fields)", path.c_str(), matched);
        return true;
    }

    bool ValidateBinaryPolicy(const std::vector<uint8_t>& buf, std::string& error)
    {
        if (buf.size() < SELINUX_POLICY_MIN_BYTES || buf.size() > SELINUX_POLICY_MAX_BYTES)
        {
            error = "SELinux policy size out of range";
            return false;
        }
        uint32_t magic = 0;
        uint32_t strLen = 0;
        std::memcpy(&magic, buf.data(), 4);
        std::memcpy(&strLen, buf.data() + 4, 4);
        if (magic != SELINUX_POLICY_MAGIC || strLen == 0 || strLen > 32u || 8u + strLen + 16u > buf.size())
        {
            error = "invalid SELinux binary policy magic/header";
            return false;
        }
        uint32_t ver = 0;
        std::memcpy(&ver, buf.data() + 8u + strLen, 4);
        if (ver != 30u)
        {
            char msg[96];
            std::snprintf(msg, sizeof(msg), "unsupported SELinux binary policy version %u (expected 30)", ver);
            error = msg;
            return false;
        }
        return true;
    }

    void DisarmCoreSlots(uint32_t coreIndex, VcpuHandle vcpu)
    {
        if (coreIndex >= DebugBridge::MAX_CORES) return;
        VcpuBpState& vc = gVcpu[coreIndex];
        if (vc.rearming)
        {
            (void)DebugBridge::ClearSingleStepOnVcpu(vcpu, true, vc.savedCpsr);
            vc.rearming = false;
        }
        uint32_t mask = vc.armedMask;
        for (uint32_t slot = 0; slot < DebugBridge::MAX_HW_BPS && mask != 0; ++slot)
        {
            if ((mask & (1u << slot)) != 0u)
            {
                (void)DebugBridge::SetHwBreakpointOnVcpu(vcpu, slot, 0, false);
                mask &= ~(1u << slot);
            }
        }
        vc.armedMask = 0;
        vc.slotVmalloc = -1;
        vc.slotLoadPolicy = -1;
    }

    void OnVcpuStart(uint32_t coreIndex, VcpuHandle /*vcpu*/)
    {
        if (coreIndex >= DebugBridge::MAX_CORES) return;
        gVcpu[coreIndex] = VcpuBpState{};
    }

    void OnSyncDebug(uint32_t coreIndex, VcpuHandle vcpu)
    {
        if (coreIndex >= DebugBridge::MAX_CORES) return;
        if (!gEnabled.load(std::memory_order_acquire) || !gBpsArmed.load(std::memory_order_acquire))
        {
            if (gVcpu[coreIndex].armedMask != 0 || gVcpu[coreIndex].rearming)
            {
                DisarmCoreSlots(coreIndex, vcpu);
            }
            return;
        }

        if (coreIndex == 0 && !gSlideKnown.load(std::memory_order_acquire))
        {
            uint64_t ttbr1 = 0;
            uint64_t tcr = 0;
            (void)DebugBridge::GetSysReg(vcpu, DebugBridge::SYS_REG_TTBR1_EL1, ttbr1);
            (void)DebugBridge::GetSysReg(vcpu, DebugBridge::SYS_REG_TCR_EL1, tcr);
            if (ResolveSlide(ttbr1, tcr) && gSlide != 0) DebugBridge::RequestDebugSync();
        }

        VcpuBpState& vc = gVcpu[coreIndex];
        const uint32_t firstSlot = DebugBridge::Arm32ReservedBreakpoints(coreIndex);
        const uint32_t maxSlots = std::min(DebugBridge::HwBreakpointCount(), DebugBridge::MAX_HW_BPS);
        const bool dumpOnly = gDumpOnly.load(std::memory_order_acquire);
        const uint32_t neededSlots = dumpOnly ? 1u : 2u;
        if (firstSlot + neededSlots > maxSlots)
        {
            LOG_ERROR(Log::Category::Cpu,
                      "sepolicy-ram: insufficient HWBP slots on core %u (reserved=%u max=%u)",
                      coreIndex, firstSlot, maxSlots);
            return;
        }

        const uint64_t vmallocPc = (gOff.selWriteLoadVmallocCall != 0 ? gOff.selWriteLoadVmallocCall : gOff.selWriteLoad) +
                                   gSlide;
        const uint64_t loadPolPc = gOff.securityLoadPolicy + gSlide;

        if (dumpOnly)
        {
            if (DebugBridge::SetHwBreakpointOnVcpu(vcpu, firstSlot, loadPolPc, true, false, true))
            {
                vc.armedMask |= (1u << firstSlot);
                vc.slotLoadPolicy = static_cast<int8_t>(firstSlot);
            }
            return;
        }

        const uint32_t slot0 = firstSlot;
        const uint32_t slot1 = firstSlot + 1u;

        if (DebugBridge::SetHwBreakpointOnVcpu(vcpu, slot0, vmallocPc, true, false, true))
        {
            vc.armedMask |= (1u << slot0);
            vc.slotVmalloc = static_cast<int8_t>(slot0);
        }
        if (DebugBridge::SetHwBreakpointOnVcpu(vcpu, slot1, loadPolPc, true, false, true))
        {
            vc.armedMask |= (1u << slot1);
            vc.slotLoadPolicy = static_cast<int8_t>(slot1);
        }
    }

    bool OnBreakpoint(uint32_t coreIndex, VcpuHandle vcpu, uint64_t pc, uint64_t /*syndrome*/)
    {
        if (coreIndex >= DebugBridge::MAX_CORES) return false;
        if (!gEnabled.load(std::memory_order_acquire) || !gBpsArmed.load(std::memory_order_acquire)) return false;

        VcpuBpState& vc = gVcpu[coreIndex];
        const bool dumpOnly = gDumpOnly.load(std::memory_order_acquire);
        const uint64_t vmallocPc = (gOff.selWriteLoadVmallocCall != 0 ? gOff.selWriteLoadVmallocCall : gOff.selWriteLoad) +
                                   gSlide;
        const uint64_t loadPolPc = gOff.securityLoadPolicy + gSlide;

        if (dumpOnly ? (pc != loadPolPc) : (pc != vmallocPc && pc != loadPolPc)) return false;

        uint64_t ttbr1 = 0;
        uint64_t tcr = 0;
        (void)DebugBridge::GetSysReg(vcpu, DebugBridge::SYS_REG_TTBR1_EL1, ttbr1);
        (void)DebugBridge::GetSysReg(vcpu, DebugBridge::SYS_REG_TCR_EL1, tcr);
        if (ttbr1 != 0 && tcr != 0)
        {
            gKernelTtbr1.store(ttbr1, std::memory_order_release);
            gKernelTcr.store(tcr, std::memory_order_release);
        }

        if (!dumpOnly && pc == vmallocPc)
        {
            const uint32_t slot = (vc.slotVmalloc >= 0) ? static_cast<uint32_t>(vc.slotVmalloc) : 0u;
            if (gOff.selWriteLoadVmallocCall != 0)
            {
                uint64_t reqSize = 0;
                (void)DebugBridge::GetReg(vcpu, DebugBridge::X0, reqSize);
                if (reqSize >= SELINUX_POLICY_MIN_BYTES && reqSize <= SELINUX_POLICY_MAX_BYTES)
                {
                    gStockBytes.store(static_cast<size_t>(reqSize), std::memory_order_release);
                    if (gPolicyBytes.size() > reqSize)
                    {
                        (void)DebugBridge::SetReg(vcpu, DebugBridge::X0, static_cast<uint64_t>(gPolicyBytes.size()));
                        LOG_INFO(Log::Category::Cpu,
                                 "sepolicy-ram: core %u expanded sel_write_load vmalloc (%llu -> %zu bytes)",
                                 coreIndex, static_cast<unsigned long long>(reqSize), gPolicyBytes.size());
                    }
                }
            }
            else
            {
                uint64_t count = 0;
                (void)DebugBridge::GetReg(vcpu, DebugBridge::X2, count);
                if (count >= SELINUX_POLICY_MIN_BYTES && count <= SELINUX_POLICY_MAX_BYTES)
                {
                    gStockBytes.store(static_cast<size_t>(count), std::memory_order_release);
                    const uint64_t pageCeil = (count + 4095ULL) & ~4095ULL;
                    if (gPolicyBytes.size() > count && gPolicyBytes.size() <= pageCeil)
                    {
                        (void)DebugBridge::SetReg(vcpu, DebugBridge::X2, static_cast<uint64_t>(gPolicyBytes.size()));
                    }
                }
            }

            uint64_t cpsr = 0;
            (void)DebugBridge::GetReg(vcpu, DebugBridge::CPSR, cpsr);
            vc.savedCpsr = cpsr;
            vc.rearmSlot = slot;
            vc.rearmPc = pc;
            vc.rearming = true;
            (void)DebugBridge::SetHwBreakpointOnVcpu(vcpu, slot, 0, false);
            (void)DebugBridge::SetSingleStepOnVcpu(vcpu, true, true);
            return true;
        }

        uint64_t dataVa = 0;
        uint64_t len = 0;
        (void)DebugBridge::GetReg(vcpu, DebugBridge::X1, dataVa);
        (void)DebugBridge::GetReg(vcpu, DebugBridge::X2, len);

        if (len >= SELINUX_POLICY_MIN_BYTES && gStockBytes.load(std::memory_order_acquire) == 0)
        {
            gStockBytes.store(static_cast<size_t>(len), std::memory_order_release);
        }

        bool swappedOk = false;
        if (ttbr1 != 0 && tcr != 0 && IsKernelPtr(dataVa) && len >= SELINUX_POLICY_MIN_BYTES && len <= SELINUX_POLICY_MAX_BYTES)
        {
            std::string dumpTarget;
            if (!gDumpPath.empty())
            {
                dumpTarget = gDumpPath;
            }
            else if (const char* envDump = std::getenv("DM2Q_DUMP_STOCK_SEPOLICY"); envDump && envDump[0] != '\0')
            {
                dumpTarget = envDump;
            }

            if (!dumpTarget.empty() && !gDumped.load(std::memory_order_acquire))
            {
                std::vector<uint8_t> stockBuf(static_cast<size_t>(len));
                if (DebugBridge::ReadKernelVa(ttbr1, tcr, dataVa, stockBuf.data(), stockBuf.size()))
                {
                    const std::string tmpPath = dumpTarget + ".tmp";
                    if (FILE* df = std::fopen(tmpPath.c_str(), "wb"))
                    {
                        const size_t written = std::fwrite(stockBuf.data(), 1, stockBuf.size(), df);
                        std::fclose(df);
                        if (written == stockBuf.size() && std::rename(tmpPath.c_str(), dumpTarget.c_str()) == 0)
                        {
                            gDumped.store(true, std::memory_order_release);
                            LOG_INFO(Log::Category::Cpu, "sepolicy-ram: dumped live stock policy (%zu bytes) to %s",
                                     stockBuf.size(), dumpTarget.c_str());
                        }
                        else
                        {
                            std::remove(tmpPath.c_str());
                        }
                    }
                }
            }

            if (dumpOnly)
            {
                if (gDumped.load(std::memory_order_acquire))
                {
                    gBpsArmed.store(false, std::memory_order_release);
                    DisarmCoreSlots(coreIndex, vcpu);
                    if (gDebugRefHeld.exchange(false, std::memory_order_acq_rel))
                    {
                        DebugBridge::SetDebugActive(false);
                    }
                    return true;
                }
            }
            else if (WriteKernelVa(ttbr1, tcr, dataVa, gPolicyBytes.data(), gPolicyBytes.size()))
            {
                (void)DebugBridge::SetReg(vcpu, DebugBridge::X2, static_cast<uint64_t>(gPolicyBytes.size()));
                swappedOk = true;
            }
            else
            {
                LOG_ERROR(Log::Category::Cpu,
                          "sepolicy-ram: WriteKernelVa failed at dataVa=0x%llx policy_bytes=%zu (stock_len=%llu)",
                          static_cast<unsigned long long>(dataVa), gPolicyBytes.size(),
                          static_cast<unsigned long long>(len));
            }
        }
        else
        {
            LOG_WARN(Log::Category::Cpu,
                     "sepolicy-ram: unexpected security_load_policy args (dataVa=0x%llx len=%llu ttbr1=0x%llx)",
                     static_cast<unsigned long long>(dataVa), static_cast<unsigned long long>(len),
                     static_cast<unsigned long long>(ttbr1));
        }

        if (swappedOk)
        {
            const uint32_t swaps = gSwapCount.fetch_add(1u, std::memory_order_acq_rel) + 1u;
            gSwapped.store(true, std::memory_order_release);
            gBpsArmed.store(false, std::memory_order_release);
            DisarmCoreSlots(coreIndex, vcpu);
            if (gDebugRefHeld.exchange(false, std::memory_order_acq_rel))
            {
                DebugBridge::SetDebugActive(false);
            }
            LOG_INFO(Log::Category::Cpu,
                     "sepolicy-ram: swapped in-RAM policy #%u and disarmed (stock=%zu policy=%zu bytes, domain=%s type_val=%u, enforcing preserved)",
                     swaps, gStockBytes.load(std::memory_order_acquire), gPolicyBytes.size(),
                     gDomainName.c_str(), gDomainTypeVal);
            return true;
        }

        const uint32_t slot = (vc.slotLoadPolicy >= 0) ? static_cast<uint32_t>(vc.slotLoadPolicy) : 0u;
        uint64_t cpsr = 0;
        (void)DebugBridge::GetReg(vcpu, DebugBridge::CPSR, cpsr);
        vc.savedCpsr = cpsr;
        vc.rearmSlot = slot;
        vc.rearmPc = pc;
        vc.rearming = true;
        (void)DebugBridge::SetHwBreakpointOnVcpu(vcpu, slot, 0, false);
        (void)DebugBridge::SetSingleStepOnVcpu(vcpu, true, true);
        return true;
    }

    bool OnSingleStep(uint32_t coreIndex, VcpuHandle vcpu, uint64_t /*pc*/, uint64_t /*syndrome*/)
    {
        if (coreIndex >= DebugBridge::MAX_CORES) return false;
        VcpuBpState& vc = gVcpu[coreIndex];
        if (!vc.rearming) return false;

        (void)DebugBridge::ClearSingleStepOnVcpu(vcpu, true, vc.savedCpsr);
        vc.rearming = false;
        if (gEnabled.load(std::memory_order_acquire) && gBpsArmed.load(std::memory_order_acquire))
        {
            (void)DebugBridge::SetHwBreakpointOnVcpu(vcpu, vc.rearmSlot, vc.rearmPc, true, false, true);
        }
        return true;
    }

    void OnShutdown()
    {
        StopSlideSearch();
        gBpsArmed.store(false, std::memory_order_release);
        if (gDebugRefHeld.exchange(false, std::memory_order_acq_rel))
        {
            DebugBridge::SetDebugActive(false);
        }
    }

    bool FetchLiveKernelPaging(uint64_t& ttbr1Out, uint64_t& tcrOut)
    {
        const uint32_t ncores = DebugBridge::CoreCount();
        for (uint32_t c = 0; c < ncores && c < DebugBridge::MAX_CORES; ++c)
        {
            DebugBridge::CoreState st = {};
            if (DebugBridge::ReadParkedCore(c, st) && st.valid && ResolveSlide(st.ttbr1El1, st.tcrEl1))
            {
                ttbr1Out = st.ttbr1El1;
                tcrOut = st.tcrEl1;
                gKernelTtbr1.store(ttbr1Out, std::memory_order_release);
                gKernelTcr.store(tcrOut, std::memory_order_release);
                return true;
            }
        }
        ttbr1Out = gKernelTtbr1.load(std::memory_order_acquire);
        tcrOut = gKernelTcr.load(std::memory_order_acquire);
        return ResolveSlide(ttbr1Out, tcrOut);
    }

    int ReadSelinuxEnforcingState(uint64_t ttbr1, uint64_t tcr)
    {
        if (ttbr1 == 0 || tcr == 0 || gOff.selinuxState == 0) return -1;
        uint8_t enforcing = 0;
        if (!DebugBridge::ReadKernelVa(ttbr1, tcr, gOff.selinuxState + gSlide + gOff.offSeEnforcing,
                                       &enforcing, sizeof(enforcing)))
        {
            return -1;
        }
        return enforcing ? 1 : 0;
    }

    bool ReadTaskExePath(uint64_t ttbr1, uint64_t tcr, uint64_t taskVa, std::string& pathOut)
    {
        pathOut.clear();
        uint64_t mmVa = 0;
        if (!DebugBridge::ReadKernelVa(ttbr1, tcr, taskVa + gOff.offTaskMm, &mmVa, sizeof(mmVa)) || !IsKernelPtr(mmVa))
        {
            return false;
        }
        uint64_t fileVa = 0;
        if (!DebugBridge::ReadKernelVa(ttbr1, tcr, mmVa + gOff.offMmExeFile, &fileVa, sizeof(fileVa)) || !IsKernelPtr(fileVa))
        {
            return false;
        }
        uint64_t dentryVa = 0;
        if (!DebugBridge::ReadKernelVa(ttbr1, tcr, fileVa + gOff.offFilePath + gOff.offPathDentry,
                                       &dentryVa, sizeof(dentryVa)) ||
            !IsKernelPtr(dentryVa))
        {
            return false;
        }

        std::vector<std::string> parts;
        uint64_t cur = dentryVa;
        for (uint32_t depth = 0; depth < MAX_DENTRY_DEPTH && IsKernelPtr(cur); ++depth)
        {
            uint64_t parent = 0;
            uint32_t nameLen = 0;
            uint64_t namePtr = 0;
            if (!DebugBridge::ReadKernelVa(ttbr1, tcr, cur + gOff.offDentryParent, &parent, sizeof(parent))) break;
            if (!DebugBridge::ReadKernelVa(ttbr1, tcr, cur + gOff.offDentryName + gOff.offQstrLen, &nameLen, sizeof(nameLen))) break;
            if (!DebugBridge::ReadKernelVa(ttbr1, tcr, cur + gOff.offDentryName + gOff.offQstrName, &namePtr, sizeof(namePtr))) break;

            if (cur == parent) break;
            if (IsKernelPtr(namePtr) && nameLen > 0 && nameLen < 256u)
            {
                char seg[256] = {};
                if (DebugBridge::ReadKernelVa(ttbr1, tcr, namePtr, seg, nameLen))
                {
                    seg[nameLen] = '\0';
                    if (seg[0] != '\0' && std::strcmp(seg, "/") != 0)
                    {
                        parts.emplace_back(seg);
                    }
                }
            }
            cur = parent;
        }
        if (parts.empty()) return false;
        for (auto it = parts.rbegin(); it != parts.rend(); ++it)
        {
            pathOut.push_back('/');
            pathOut.append(*it);
        }
        return true;
    }

    bool StartsWith(const std::string& s, const char* prefix)
    {
        const size_t n = std::strlen(prefix);
        return s.size() >= n && std::memcmp(s.data(), prefix, n) == 0;
    }

    // Strictly scoped to hostlinkd's guest worker binary only.
    bool IsAllowedHostlinkWorker(const std::string& comm, const std::string& exePath)
    {
        auto isHostlinkName = [](const std::string& name) -> bool {
            return StartsWith(name, "hostlinkd-dm2q") ||
                   StartsWith(name, "hl-guest-worker") ||
                   StartsWith(name, "hl_guest_worker");
        };

        if (exePath.find("..") != std::string::npos) return false;

        if (!exePath.empty())
        {
            const size_t slash = exePath.rfind('/');
            const std::string base = (slash == std::string::npos) ? exePath : exePath.substr(slash + 1);
            if (!isHostlinkName(base)) return false;
            return StartsWith(exePath, "/data/local/tmp/") || StartsWith(exePath, "/local/tmp/");
        }

        return isHostlinkName(comm);
    }

    bool FindTaskByPid(uint64_t ttbr1, uint64_t tcr, uint32_t targetPid, uint64_t& taskVaOut)
    {
        taskVaOut = 0;
        const uint64_t initTaskVa = gOff.initTask + gSlide;
        if (!IsKernelPtr(initTaskVa)) return false;

        uint64_t cur = initTaskVa;
        for (uint32_t i = 0; i < MAX_TASK_WALK; ++i)
        {
            uint32_t pid = 0;
            uint32_t tgid = 0;
            if (!DebugBridge::ReadKernelVa(ttbr1, tcr, cur + gOff.offTaskPid, &pid, sizeof(pid)) ||
                !DebugBridge::ReadKernelVa(ttbr1, tcr, cur + gOff.offTaskTgid, &tgid, sizeof(tgid)))
            {
                return false;
            }
            if (pid == targetPid || tgid == targetPid)
            {
                taskVaOut = cur;
                return true;
            }

            uint64_t sigVa = 0;
            if (DebugBridge::ReadKernelVa(ttbr1, tcr, cur + gOff.offTaskSignal, &sigVa, sizeof(sigVa)) && IsKernelPtr(sigVa))
            {
                const uint64_t headVa = sigVa + gOff.offSignalThreadHead;
                uint64_t nodeVa = 0;
                if (DebugBridge::ReadKernelVa(ttbr1, tcr, headVa, &nodeVa, sizeof(nodeVa)) && IsKernelPtr(nodeVa))
                {
                    for (uint32_t ti = 0; ti < MAX_THREAD_WALK && nodeVa != headVa && IsKernelPtr(nodeVa); ++ti)
                    {
                        const uint64_t threadTaskVa = nodeVa - gOff.offTaskThreadNode;
                        uint32_t tpid = 0;
                        if (DebugBridge::ReadKernelVa(ttbr1, tcr, threadTaskVa + gOff.offTaskPid, &tpid, sizeof(tpid)) &&
                            tpid == targetPid)
                        {
                            taskVaOut = threadTaskVa;
                            return true;
                        }
                        uint64_t nextNode = 0;
                        if (!DebugBridge::ReadKernelVa(ttbr1, tcr, nodeVa, &nextNode, sizeof(nextNode))) break;
                        nodeVa = nextNode;
                    }
                }
            }

            uint64_t nextList = 0;
            if (!DebugBridge::ReadKernelVa(ttbr1, tcr, cur + gOff.offTaskTasks, &nextList, sizeof(nextList)) ||
                !IsKernelPtr(nextList))
            {
                return false;
            }
            const uint64_t nextTask = nextList - gOff.offTaskTasks;
            if (nextTask == initTaskVa || nextTask == cur) break;
            cur = nextTask;
        }
        return false;
    }

    bool CheckSidtabEntryMatches(const uint8_t* entryBuf, uint32_t wantUser, uint32_t wantRole, uint32_t wantType,
                                 uint32_t expectedSid, uint32_t& sidOut)
    {
        uint32_t sid = 0;
        uint32_t user = 0;
        uint32_t role = 0;
        uint32_t type = 0;
        std::memcpy(&sid, entryBuf + gOff.offSidtabEntrySid, sizeof(sid));
        const uint8_t* ctx = entryBuf + gOff.offSidtabEntryCtx;
        std::memcpy(&user, ctx + gOff.offCtxUser, sizeof(user));
        std::memcpy(&role, ctx + gOff.offCtxRole, sizeof(role));
        std::memcpy(&type, ctx + gOff.offCtxType, sizeof(type));

        if (expectedSid != 0 && sid != expectedSid) return false;
        if (sid != 0 && type == wantType && role == wantRole && user == wantUser)
        {
            sidOut = sid;
            return true;
        }
        return false;
    }

    bool ScanSidtabNode(uint64_t ttbr1, uint64_t tcr, uint64_t nodeVa, uint32_t level, uint32_t baseIndex,
                        uint32_t totalCount, uint32_t wantUser, uint32_t wantRole, uint32_t wantType,
                        uint32_t& sidOut)
    {
        if (!IsKernelPtr(nodeVa) || baseIndex >= totalCount) return false;

        if (level == 0)
        {
            const uint32_t remain = totalCount - baseIndex;
            const uint32_t n = std::min(remain, SIDTAB_LEAF_ENTRIES);
            const size_t entrySize = gOff.sizeSidtabEntry;
            std::vector<uint8_t> leaf(n * entrySize);
            if (!DebugBridge::ReadKernelVa(ttbr1, tcr, nodeVa, leaf.data(), leaf.size())) return false;
            for (uint32_t i = 0; i < n; ++i)
            {
                const uint32_t expectedSid = SECINITSID_NUM + 1u + baseIndex + i;
                if (CheckSidtabEntryMatches(leaf.data() + i * entrySize, wantUser, wantRole, wantType,
                                            expectedSid, sidOut))
                {
                    return true;
                }
            }
            return false;
        }

        uint64_t childCap = SIDTAB_LEAF_ENTRIES;
        for (uint32_t l = 1; l < level; ++l) childCap *= SIDTAB_INNER_ENTRIES;

        uint64_t children[SIDTAB_INNER_ENTRIES] = {};
        if (!DebugBridge::ReadKernelVa(ttbr1, tcr, nodeVa, children, sizeof(children))) return false;
        for (uint32_t i = 0; i < SIDTAB_INNER_ENTRIES; ++i)
        {
            const uint64_t childBase = static_cast<uint64_t>(baseIndex) + static_cast<uint64_t>(i) * childCap;
            if (childBase >= totalCount) break;
            if (IsKernelPtr(children[i]))
            {
                if (ScanSidtabNode(ttbr1, tcr, children[i], level - 1u, static_cast<uint32_t>(childBase),
                                   totalCount, wantUser, wantRole, wantType, sidOut))
                {
                    return true;
                }
            }
        }
        return false;
    }

    bool ResolveDomainSid(uint64_t ttbr1, uint64_t tcr, uint32_t& sidOut, uint32_t& sidtabCountOut,
                          std::string& error)
    {
        sidOut = 0;
        sidtabCountOut = 0;
        if (gDomainTypeVal == 0)
        {
            error = "domainTypeVal is 0 (missing policy metadata JSON)";
            return false;
        }

        uint64_t policyVa = 0;
        if (!DebugBridge::ReadKernelVa(ttbr1, tcr, gOff.selinuxState + gSlide + gOff.offSePolicy,
                                       &policyVa, sizeof(policyVa)) ||
            !IsKernelPtr(policyVa))
        {
            error = "selinux_state.policy is null or unreadable";
            return false;
        }

        uint64_t sidtabVa = 0;
        if (!DebugBridge::ReadKernelVa(ttbr1, tcr, policyVa + gOff.offPolicySidtab, &sidtabVa, sizeof(sidtabVa)) ||
            !IsKernelPtr(sidtabVa))
        {
            error = "selinux_policy.sidtab is null or unreadable";
            return false;
        }

        uint64_t roots[SIDTAB_MAX_LEVELS] = {};
        uint32_t count = 0;
        if (!DebugBridge::ReadKernelVa(ttbr1, tcr, sidtabVa + gOff.offSidtabRoots, roots, sizeof(roots)) ||
            !DebugBridge::ReadKernelVa(ttbr1, tcr, sidtabVa + gOff.offSidtabCount, &count, sizeof(count)))
        {
            error = "failed reading sidtab header";
            return false;
        }
        sidtabCountOut = count;

        const size_t isidEntrySz = gOff.sizeSidtabIsidEntry;
        std::vector<uint8_t> isidBuf(SECINITSID_NUM * isidEntrySz);
        if (DebugBridge::ReadKernelVa(ttbr1, tcr, sidtabVa + gOff.offSidtabIsids, isidBuf.data(), isidBuf.size()))
        {
            for (uint32_t i = 0; i < SECINITSID_NUM; ++i)
            {
                const uint8_t* slot = isidBuf.data() + i * isidEntrySz;
                int32_t isSet = 0;
                std::memcpy(&isSet, slot + gOff.offSidtabIsidSet, sizeof(isSet));
                if (!isSet) continue;
                if (CheckSidtabEntryMatches(slot + gOff.offSidtabIsidEntry,
                                            gDomainUserVal, gDomainRoleVal, gDomainTypeVal, 0, sidOut))
                {
                    return true;
                }
            }
        }

        if (count > 0 && count <= 524288u)
        {
            uint32_t rootLevel = 0;
            uint64_t cap = SIDTAB_LEAF_ENTRIES;
            while (rootLevel + 1u < SIDTAB_MAX_LEVELS && count > cap)
            {
                cap *= SIDTAB_INNER_ENTRIES;
                ++rootLevel;
            }
            if (IsKernelPtr(roots[rootLevel]))
            {
                if (ScanSidtabNode(ttbr1, tcr, roots[rootLevel], rootLevel, 0, count,
                                   gDomainUserVal, gDomainRoleVal, gDomainTypeVal, sidOut))
                {
                    return true;
                }
            }
        }

        char msg[256];
        std::snprintf(msg, sizeof(msg),
                      "domain '%s' (type=%u) not materialized in sidtab (count=%u); "
                      "prime via: echo -n 'u:r:%s:s0' > /sys/fs/selinux/context",
                      gDomainName.c_str(), gDomainTypeVal, count, gDomainName.c_str());
        error = msg;
        return false;
    }

    bool HandleCliArg(int& index, int argc, char** argv)
    {
        if (std::strcmp(argv[index], "--sepolicy-ram") == 0 && index + 1 < argc)
        {
            std::lock_guard<std::mutex> lock(gMutex);
            gPolicyPath = argv[++index];
            gEnabled.store(true, std::memory_order_release);
            return true;
        }
        if (std::strcmp(argv[index], "--sepolicy-meta") == 0 && index + 1 < argc)
        {
            std::lock_guard<std::mutex> lock(gMutex);
            gMetaPath = argv[++index];
            return true;
        }
        if (std::strcmp(argv[index], "--sepolicy-profile") == 0 && index + 1 < argc)
        {
            std::lock_guard<std::mutex> lock(gMutex);
            gProfilePath = argv[++index];
            return true;
        }
        if (std::strcmp(argv[index], "--sepolicy-dump") == 0 && index + 1 < argc)
        {
            std::lock_guard<std::mutex> lock(gMutex);
            gDumpPath = argv[++index];
            gEnabled.store(true, std::memory_order_release);
            return true;
        }
        return false;
    }

    bool HandleStartup()
    {
        std::lock_guard<std::mutex> lock(gMutex);
        if (!gEnabled.load(std::memory_order_acquire))
        {
            return true;
        }

        if (DebugBridge::CoreCount() == 0)
        {
            LOG_ERROR(Log::Category::Cpu, "sepolicy-ram: the interpreter backend has no breakpoints for --sepolicy-ram and --sepolicy-dump");
            gEnabled.store(false, std::memory_order_release);
            return false;
        }

        std::string err;
        const bool dumpOnly = gPolicyPath.empty() && !gDumpPath.empty();
        gDumpOnly.store(dumpOnly, std::memory_order_release);
        gDumped.store(false, std::memory_order_release);

        if (!dumpOnly)
        {
            if (!ReadFileBytes(gPolicyPath, gPolicyBytes, SELINUX_POLICY_MAX_BYTES, err) ||
                !ValidateBinaryPolicy(gPolicyBytes, err))
            {
                LOG_ERROR(Log::Category::Cpu, "sepolicy-ram: failed loading %s: %s", gPolicyPath.c_str(), err.c_str());
                gEnabled.store(false, std::memory_order_release);
                return false;
            }

            std::string metaCandidate = gMetaPath;
            if (metaCandidate.empty())
            {
                const std::string sidecar = gPolicyPath + ".json";
                if (FileExists(sidecar)) metaCandidate = sidecar;
            }
            if (!metaCandidate.empty())
            {
                if (!LoadMetadataJsonLocked(metaCandidate, err))
                {
                    LOG_WARN(Log::Category::Cpu, "sepolicy-ram: metadata load warning (%s): %s",
                             metaCandidate.c_str(), err.c_str());
                }
            }
        }

        if (gProfilePath.empty() || !FileExists(gProfilePath))
        {
            LOG_ERROR(Log::Category::Cpu, "sepolicy-ram: --sepolicy-profile <kernel-offsets.json> is required");
            gEnabled.store(false, std::memory_order_release);
            return false;
        }
        if (!LoadProfileJsonLocked(gProfilePath, err))
        {
            LOG_ERROR(Log::Category::Cpu, "sepolicy-ram: profile load failed (%s): %s",
                      gProfilePath.c_str(), err.c_str());
            gEnabled.store(false, std::memory_order_release);
            return false;
        }

        if (DebugBridge::IsSnapshotRestored())
        {
            gSwapped.store(true, std::memory_order_release);
            gBpsArmed.store(false, std::memory_order_release);
            LOG_INFO(Log::Category::Cpu,
                     "sepolicy-ram: snapshot restore mode (path=%s domain=%s type_val=%u; boot HWBPs disarmed)",
                     gPolicyPath.c_str(), gDomainName.c_str(), gDomainTypeVal);
            return true;
        }

        gSwapped.store(false, std::memory_order_release);
        gBpsArmed.store(true, std::memory_order_release);
        if (!gDebugRefHeld.exchange(true, std::memory_order_acq_rel))
        {
            DebugBridge::SetDebugActive(true);
        }
        gSlideKnown.store(false, std::memory_order_release);
        gSlideSearch.store(true, std::memory_order_release);
        if (!gSlideThread) gSlideThread = new std::thread(SearchSlide);

        LOG_INFO(Log::Category::Cpu,
                 "sepolicy-ram: armed in-RAM policy swap (path=%s bytes=%zu domain=%s type_val=%u "
                 "vmalloc_call=0x%llx load_policy=0x%llx)",
                 gPolicyPath.c_str(), gPolicyBytes.size(), gDomainName.c_str(), gDomainTypeVal,
                 static_cast<unsigned long long>(gOff.selWriteLoadVmallocCall),
                 static_cast<unsigned long long>(gOff.securityLoadPolicy));
        return true;
    }

    bool HandleStatusControl(const char* line, std::string& output, std::string& error)
    {
        const char* rest = line + std::strlen("sepolicy-ram");
        while (*rest == ' ' || *rest == '\t') ++rest;
        if (*rest == '\0' || std::strcmp(rest, "status") == 0)
        {
            output = SePolicyRam::StatusReport();
            return true;
        }
        error = "usage: sepolicy-ram status";
        return true;
    }

    bool HandleElevatePidControl(const char* line, std::string& output, std::string& error)
    {
        const char* p = line + std::strlen("elevate-pid");
        std::vector<std::string> toks;
        while (*p != '\0')
        {
            while (*p == ' ' || *p == '\t') ++p;
            if (*p == '\0') break;
            const char* start = p;
            while (*p != '\0' && *p != ' ' && *p != '\t') ++p;
            toks.emplace_back(start, static_cast<size_t>(p - start));
        }

        if (toks.empty() || toks.size() > 2)
        {
            error = "usage: elevate-pid <pid> [sid=<u32>]";
            return true;
        }

        uint64_t pidVal = 0;
        if (!ParseU64Auto(toks[0], pidVal) || pidVal <= 1ULL || pidVal > 0x7FFFFFFFULL)
        {
            error = "invalid pid (expected integer > 1): " + toks[0];
            return true;
        }

        uint32_t explicitSid = 0;
        if (toks.size() == 2)
        {
            const std::string& arg = toks[1];
            if (!StartsWith(arg, "sid="))
            {
                error = "usage: elevate-pid <pid> [sid=<u32>]";
                return true;
            }
            uint64_t sidVal = 0;
            if (!ParseU64Auto(arg.substr(4), sidVal) || sidVal == 0 || sidVal > 0xFFFFFFFFULL)
            {
                error = "invalid sid value: " + arg;
                return true;
            }
            explicitSid = static_cast<uint32_t>(sidVal);
        }

        (void)SePolicyRam::ElevatePid(static_cast<uint32_t>(pidVal), explicitSid, output, error);
        return true;
    }

    constexpr uint32_t DEFEX_FAST_HASH_LIMIT = 0x8000u;

    uint64_t LookupDefexCredEntry(uint64_t ttbr1, uint64_t tcr, uint32_t id)
    {
        if (gOff.defexCredsFastHash == 0 || gOff.defexCredsOverflowHash == 0) return 0;
        if (id == 0 || (id & 0x80000000u) != 0) return 0;
        const uint64_t slide = gSlide;
        if (id <= DEFEX_FAST_HASH_LIMIT)
        {
            uint64_t entry = 0;
            const uint64_t slotVa = gOff.defexCredsFastHash + slide + static_cast<uint64_t>(id) * 8ULL;
            if (!DebugBridge::ReadKernelVa(ttbr1, tcr, slotVa, &entry, sizeof(entry))) return 0;
            return IsKernelPtr(entry) ? entry : 0;
        }
        const uint32_t bucket = static_cast<uint32_t>(id * 0x61c88647U) >> 17;
        uint64_t node = 0;
        const uint64_t headVa = gOff.defexCredsOverflowHash + slide + static_cast<uint64_t>(bucket) * 8ULL;
        if (!DebugBridge::ReadKernelVa(ttbr1, tcr, headVa, &node, sizeof(node))) return 0;
        for (uint32_t step = 0; step < 64u && IsKernelPtr(node); ++step)
        {
            uint32_t key = 0;
            if (!DebugBridge::ReadKernelVa(ttbr1, tcr, node + 0x18u, &key, sizeof(key))) break;
            if (key == id)
            {
                uint64_t entry = 0;
                if (!DebugBridge::ReadKernelVa(ttbr1, tcr, node + 0x10u, &entry, sizeof(entry))) return 0;
                return IsKernelPtr(entry) ? entry : 0;
            }
            uint64_t next = 0;
            if (!DebugBridge::ReadKernelVa(ttbr1, tcr, node, &next, sizeof(next))) break;
            node = next;
        }
        return 0;
    }

    uint32_t SyncDefexStoredCredsToRoot(uint64_t ttbr1, uint64_t tcr, const std::vector<uint64_t>& tasks)
    {
        std::vector<uint64_t> seenEntries;
        uint32_t updated = 0;
        const uint32_t defexRootSentinel[3] = {1u, 1u, 1u};

        for (uint64_t tva : tasks)
        {
            uint32_t ids[2] = {0u, 0u};
            (void)DebugBridge::ReadKernelVa(ttbr1, tcr, tva + gOff.offTaskPid, &ids[0], sizeof(ids[0]));
            (void)DebugBridge::ReadKernelVa(ttbr1, tcr, tva + gOff.offTaskTgid, &ids[1], sizeof(ids[1]));
            for (uint32_t id : ids)
            {
                const uint64_t entry = LookupDefexCredEntry(ttbr1, tcr, id);
                if (!entry || std::find(seenEntries.begin(), seenEntries.end(), entry) != seenEntries.end())
                {
                    continue;
                }
                seenEntries.push_back(entry);
                uint16_t flags = 0;
                if (!DebugBridge::ReadKernelVa(ttbr1, tcr, entry, &flags, sizeof(flags))) continue;
                const uint64_t tripletOff = (flags & 0x2u) ? 0x10u : 0x04u;
                if (WriteKernelVa(ttbr1, tcr, entry + tripletOff, defexRootSentinel, sizeof(defexRootSentinel)))
                {
                    ++updated;
                }
            }
        }
        return updated;
    }
} // namespace

namespace SePolicyRam
{
    void Register()
    {
        if (gRegistered.exchange(true, std::memory_order_acq_rel)) return;
        for (uint32_t c = 0; c < DebugBridge::MAX_CORES; ++c)
        {
            gVcpu[c] = VcpuBpState{};
        }

        DebugBridge::DebugHandler handler = {};
        handler.name = "SePolicyRam";
        handler.priority = DEBUG_HANDLER_PRIORITY;
        handler.onBreakpoint = &OnBreakpoint;
        handler.onSingleStep = &OnSingleStep;
        handler.onBrk = nullptr;
        handler.onSyncDebug = &OnSyncDebug;
        handler.onVcpuStart = &OnVcpuStart;
        handler.onShutdown = &OnShutdown;

        DebugBridge::RegisterDebugHandler(handler);
        DebugBridge::RegisterCliHandler(&HandleCliArg);
        DebugBridge::RegisterStartupHandler(&HandleStartup);
        DebugBridge::RegisterShutdownHandler(&OnShutdown);
        DebugBridge::RegisterControlHandler("sepolicy-ram", &HandleStatusControl);
        DebugBridge::RegisterControlHandler("elevate-pid", &HandleElevatePidControl);
    }

    bool ConfigurePolicy(const char* policyPath, const char* metaPath)
    {
        if (!policyPath || policyPath[0] == '\0') return false;
        std::lock_guard<std::mutex> lock(gMutex);
        gPolicyPath = policyPath;
        if (metaPath && metaPath[0] != '\0') gMetaPath = metaPath;
        gEnabled.store(true, std::memory_order_release);
        return true;
    }

    bool ConfigureProfile(const char* profileJsonPath)
    {
        if (!profileJsonPath || profileJsonPath[0] == '\0') return false;
        std::lock_guard<std::mutex> lock(gMutex);
        gProfilePath = profileJsonPath;
        std::string err;
        return LoadProfileJsonLocked(gProfilePath, err);
    }

    bool IsEnabled()
    {
        return gEnabled.load(std::memory_order_acquire);
    }

    bool IsSwapped()
    {
        return gSwapped.load(std::memory_order_acquire);
    }

    size_t StockBytes()
    {
        return gStockBytes.load(std::memory_order_acquire);
    }

    size_t PolicyBytes()
    {
        std::lock_guard<std::mutex> lock(gMutex);
        return gPolicyBytes.size();
    }

    uint32_t DomainTypeVal()
    {
        std::lock_guard<std::mutex> lock(gMutex);
        return gDomainTypeVal;
    }

    std::string DomainName()
    {
        std::lock_guard<std::mutex> lock(gMutex);
        return gDomainName;
    }

    uint64_t ElevatedCount()
    {
        return gElevatedCount.load(std::memory_order_acquire);
    }

    std::string StatusReport()
    {
        std::lock_guard<std::mutex> lock(gMutex);
        const uint64_t ttbr1 = gKernelTtbr1.load(std::memory_order_acquire);
        const uint64_t tcr = gKernelTcr.load(std::memory_order_acquire);
        const int enf = ReadSelinuxEnforcingState(ttbr1, tcr);
        const char* enfStr = (enf == 1) ? "1" : (enf == 0 ? "0" : "unknown");

        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "enabled=%u swapped=%u dumped=%u bps_armed=%u stock_bytes=%zu policy_bytes=%zu enforcing=%s "
                      "domain=%s type_val=%u last_sid=%u elevated_count=%llu",
                      gEnabled.load(std::memory_order_acquire) ? 1u : 0u,
                      gSwapped.load(std::memory_order_acquire) ? 1u : 0u,
                      gDumped.load(std::memory_order_acquire) ? 1u : 0u,
                      gBpsArmed.load(std::memory_order_acquire) ? 1u : 0u,
                      gStockBytes.load(std::memory_order_acquire),
                      gPolicyBytes.size(),
                      enfStr,
                      gDomainName.c_str(),
                      gDomainTypeVal,
                      gLastResolvedSid.load(std::memory_order_acquire),
                      static_cast<unsigned long long>(gElevatedCount.load(std::memory_order_acquire)));
        return std::string(buf);
    }

    bool ElevatePid(uint32_t pid, uint32_t explicitSid, std::string& summary, std::string& error)
    {
        std::lock_guard<std::mutex> lock(gMutex);
        if (!gEnabled.load(std::memory_order_acquire))
        {
            error = "elevate-pid disabled: launch dm2q-emu with --sepolicy-ram <path>";
            return false;
        }
        if (!gSwapped.load(std::memory_order_acquire))
        {
            error = "elevate-pid refused: in-RAM SELinux policy has not been swapped yet";
            return false;
        }
        if (pid <= 1u)
        {
            error = "elevate-pid refused: pid must be > 1";
            return false;
        }
        if (gBpsArmed.exchange(false, std::memory_order_acq_rel))
        {
            if (gDebugRefHeld.exchange(false, std::memory_order_acq_rel))
            {
                DebugBridge::SetDebugActive(false);
            }
        }

        PauseGuard pause(2000u);
        if (!pause.active)
        {
            error = "elevate-pid failed: timed out pausing guest vCPUs";
            return false;
        }

        uint64_t ttbr1 = 0;
        uint64_t tcr = 0;
        if (!FetchLiveKernelPaging(ttbr1, tcr))
        {
            error = "elevate-pid failed: guest TTBR1_EL1/TCR_EL1 unavailable";
            return false;
        }

        uint64_t taskVa = 0;
        if (!FindTaskByPid(ttbr1, tcr, pid, taskVa))
        {
            char msg[128];
            std::snprintf(msg, sizeof(msg), "elevate-pid failed: pid %u not found in kernel task list", pid);
            error = msg;
            return false;
        }

        char commBuf[17] = {};
        if (!DebugBridge::ReadKernelVa(ttbr1, tcr, taskVa + gOff.offTaskComm, commBuf, 16u))
        {
            error = "elevate-pid failed: unable to read task->comm";
            return false;
        }
        commBuf[16] = '\0';
        const std::string comm(commBuf);

        std::string exePath;
        (void)ReadTaskExePath(ttbr1, tcr, taskVa, exePath);

        if (!IsAllowedHostlinkWorker(comm, exePath))
        {
            error = "elevate-pid refused by allowlist (comm=" + comm +
                    " exe=" + (exePath.empty() ? std::string("<none>") : exePath) + ")";
            LOG_WARN(Log::Category::Cpu, "%s", error.c_str());
            return false;
        }

        uint32_t targetSid = explicitSid;
        uint32_t sidtabCount = 0;
        if (targetSid == 0)
        {
            if (!ResolveDomainSid(ttbr1, tcr, targetSid, sidtabCount, error))
            {
                return false;
            }
        }

        int32_t lbsCred = 0;
        if (gOff.selinuxBlobSizes != 0)
        {
            if (!DebugBridge::ReadKernelVa(ttbr1, tcr, gOff.selinuxBlobSizes + gSlide, &lbsCred, sizeof(lbsCred)) ||
                lbsCred < 0 || lbsCred > 4096)
            {
                error = "elevate-pid failed: invalid selinux_blob_sizes.lbs_cred";
                return false;
            }
        }

        std::vector<uint64_t> tasks;
        tasks.push_back(taskVa);
        uint64_t sigVa = 0;
        if (DebugBridge::ReadKernelVa(ttbr1, tcr, taskVa + gOff.offTaskSignal, &sigVa, sizeof(sigVa)) && IsKernelPtr(sigVa))
        {
            const uint64_t headVa = sigVa + gOff.offSignalThreadHead;
            uint64_t nodeVa = 0;
            if (DebugBridge::ReadKernelVa(ttbr1, tcr, headVa, &nodeVa, sizeof(nodeVa)) && IsKernelPtr(nodeVa))
            {
                for (uint32_t ti = 0; ti < MAX_THREAD_WALK && nodeVa != headVa && IsKernelPtr(nodeVa); ++ti)
                {
                    const uint64_t tva = nodeVa - gOff.offTaskThreadNode;
                    if (std::find(tasks.begin(), tasks.end(), tva) == tasks.end())
                    {
                        tasks.push_back(tva);
                    }
                    uint64_t nextNode = 0;
                    if (!DebugBridge::ReadKernelVa(ttbr1, tcr, nodeVa, &nextNode, sizeof(nextNode))) break;
                    nodeVa = nextNode;
                }
            }
        }

        std::vector<uint64_t> credVas;
        for (uint64_t tva : tasks)
        {
            uint64_t realCred = 0;
            uint64_t cred = 0;
            if (DebugBridge::ReadKernelVa(ttbr1, tcr, tva + gOff.offTaskRealCred, &realCred, sizeof(realCred)) &&
                IsKernelPtr(realCred) && std::find(credVas.begin(), credVas.end(), realCred) == credVas.end())
            {
                credVas.push_back(realCred);
            }
            if (DebugBridge::ReadKernelVa(ttbr1, tcr, tva + gOff.offTaskCred, &cred, sizeof(cred)) &&
                IsKernelPtr(cred) && std::find(credVas.begin(), credVas.end(), cred) == credVas.end())
            {
                credVas.push_back(cred);
            }
        }
        if (credVas.empty())
        {
            error = "elevate-pid failed: no valid cred/real_cred pointers found";
            return false;
        }

        uint32_t firstOldUid = 0;
        uint32_t firstOldSid = 0;
        uint32_t credsUpdated = 0;
        const uint32_t zero32 = 0u;
        const uint64_t fullCaps = WORKER_CAP_MASK;

        for (uint64_t credVa : credVas)
        {
            uint32_t oldUid = 0;
            uint64_t secVa = 0;
            if (!DebugBridge::ReadKernelVa(ttbr1, tcr, credVa + gOff.offCredUid, &oldUid, sizeof(oldUid)) ||
                !DebugBridge::ReadKernelVa(ttbr1, tcr, credVa + gOff.offCredSecurity, &secVa, sizeof(secVa)) ||
                !IsKernelPtr(secVa))
            {
                error = "elevate-pid failed: unreadable cred or cred->security";
                return false;
            }
            const uint64_t tsecVa = secVa + static_cast<uint64_t>(lbsCred);
            uint32_t oldOsid = 0;
            uint32_t oldSid = 0;
            if (!DebugBridge::ReadKernelVa(ttbr1, tcr, tsecVa + gOff.offTsecOsid, &oldOsid, sizeof(oldOsid)) ||
                !DebugBridge::ReadKernelVa(ttbr1, tcr, tsecVa + gOff.offTsecSid, &oldSid, sizeof(oldSid)) ||
                oldSid == 0)
            {
                error = "elevate-pid failed: unreadable or invalid task_security_struct";
                return false;
            }
            if (credsUpdated == 0)
            {
                firstOldUid = oldUid;
                firstOldSid = oldSid;
            }

            bool ok = true;
            ok = ok && WriteKernelVa(ttbr1, tcr, credVa + gOff.offCredUid, &zero32, sizeof(zero32));
            ok = ok && WriteKernelVa(ttbr1, tcr, credVa + gOff.offCredGid, &zero32, sizeof(zero32));
            ok = ok && WriteKernelVa(ttbr1, tcr, credVa + gOff.offCredSuid, &zero32, sizeof(zero32));
            ok = ok && WriteKernelVa(ttbr1, tcr, credVa + gOff.offCredSgid, &zero32, sizeof(zero32));
            ok = ok && WriteKernelVa(ttbr1, tcr, credVa + gOff.offCredEuid, &zero32, sizeof(zero32));
            ok = ok && WriteKernelVa(ttbr1, tcr, credVa + gOff.offCredEgid, &zero32, sizeof(zero32));
            ok = ok && WriteKernelVa(ttbr1, tcr, credVa + gOff.offCredFsuid, &zero32, sizeof(zero32));
            ok = ok && WriteKernelVa(ttbr1, tcr, credVa + gOff.offCredFsgid, &zero32, sizeof(zero32));
            ok = ok && WriteKernelVa(ttbr1, tcr, credVa + gOff.offCredCapInh, &fullCaps, sizeof(fullCaps));
            ok = ok && WriteKernelVa(ttbr1, tcr, credVa + gOff.offCredCapPrm, &fullCaps, sizeof(fullCaps));
            ok = ok && WriteKernelVa(ttbr1, tcr, credVa + gOff.offCredCapEff, &fullCaps, sizeof(fullCaps));
            ok = ok && WriteKernelVa(ttbr1, tcr, credVa + gOff.offCredCapBset, &fullCaps, sizeof(fullCaps));
            ok = ok && WriteKernelVa(ttbr1, tcr, credVa + gOff.offCredCapAmb, &fullCaps, sizeof(fullCaps));
            ok = ok && WriteKernelVa(ttbr1, tcr, tsecVa + gOff.offTsecOsid, &targetSid, sizeof(targetSid));
            ok = ok && WriteKernelVa(ttbr1, tcr, tsecVa + gOff.offTsecSid, &targetSid, sizeof(targetSid));
            ok = ok && WriteKernelVa(ttbr1, tcr, tsecVa + gOff.offTsecExecSid, &zero32, sizeof(zero32));
            if (!ok)
            {
                error = "elevate-pid failed: WriteKernelVa error updating cred/task_security_struct";
                return false;
            }
            ++credsUpdated;
        }

        const uint32_t defexUpdated = SyncDefexStoredCredsToRoot(ttbr1, tcr, tasks);
        const int enf = ReadSelinuxEnforcingState(ttbr1, tcr);
        gLastResolvedSid.store(targetSid, std::memory_order_release);
        gElevatedCount.fetch_add(1u, std::memory_order_acq_rel);

        char buf[512];
        std::snprintf(buf, sizeof(buf),
                      "pid=%u comm=%s exe=%s threads=%zu creds_updated=%u defex_updated=%u old_uid=%u new_uid=0 "
                      "old_sid=%u new_sid=%u domain=%s lbs_cred=%d enforcing=%d",
                      pid, comm.c_str(), exePath.empty() ? "<none>" : exePath.c_str(),
                      tasks.size(), credsUpdated, defexUpdated, firstOldUid, firstOldSid, targetSid,
                      gDomainName.c_str(), lbsCred, enf);
        summary = buf;
        LOG_INFO(Log::Category::Cpu, "sepolicy-ram: elevated hostlinkd worker (%s)", summary.c_str());
        return true;
    }
} // namespace SePolicyRam
