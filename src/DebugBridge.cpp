#include "DebugBridge.hpp"

#include "Memory.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>

#ifdef __APPLE__
#include <Hypervisor/Hypervisor.h>
#endif

namespace DebugBridge
{
    namespace
    {
        constexpr size_t MAX_HANDLERS = 16;
        constexpr uint64_t PA_MASK = 0x0000FFFFFFFFF000ULL;
        constexpr uint64_t HIGH_MASK = 0xFFFF000000000000ULL;

        struct ControlEntry
        {
            const char* prefix;
            ControlHandlerFn fn;
        };

        std::mutex gRegMutex;
        DebugHandler gDebugHandlers[MAX_HANDLERS];
        size_t gDebugHandlerCount = 0;

        ControlEntry gControlHandlers[MAX_HANDLERS];
        size_t gControlHandlerCount = 0;

        CliHandlerFn gCliHandlers[MAX_HANDLERS];
        size_t gCliHandlerCount = 0;

        LifecycleFn gStartupHandlers[MAX_HANDLERS];
        size_t gStartupHandlerCount = 0;

        ShutdownFn gShutdownHandlers[MAX_HANDLERS];
        size_t gShutdownHandlerCount = 0;

        BackendOps gOps = {};
        std::atomic<bool> gBackendBound{false};
        std::atomic<uint64_t> gDebugGen{1};
        std::atomic<uint32_t> gDebugActiveCount{0};
        std::atomic<uint32_t> gHwBpCount{6};
        std::atomic<bool> gSnapshotRestored{false};

        struct GuestDebugShadow
        {
            uint64_t mdscr;
            uint64_t bp[MAX_HW_BPS][2];
            uint64_t wp[MAX_HW_BPS][2];
        };
        GuestDebugShadow gGuestDebug[MAX_CORES];

        uint32_t DbgBvrReg(uint32_t slot)
        {
            return SYS_REG_DBGBVR0_EL1 + slot * 8u;
        }

        uint32_t DbgBcrReg(uint32_t slot)
        {
            return SYS_REG_DBGBCR0_EL1 + slot * 8u;
        }

#ifdef __APPLE__
        bool ToHvReg(uint32_t regId, hv_reg_t& out)
        {
            if (regId <= X30) out = static_cast<hv_reg_t>(HV_REG_X0 + regId);
            else if (regId == PC) out = HV_REG_PC;
            else if (regId == CPSR) out = HV_REG_CPSR;
            else if (regId == FPCR) out = HV_REG_FPCR;
            else if (regId == FPSR) out = HV_REG_FPSR;
            else return false;
            return true;
        }
#endif
    } // namespace

    void BindBackend(const BackendOps& ops)
    {
        gOps = ops;
        std::memset(gGuestDebug, 0, sizeof(gGuestDebug));
        gBackendBound.store(true, std::memory_order_release);
    }

    void UnbindBackend()
    {
        gBackendBound.store(false, std::memory_order_release);
        BackendOps drained = {};
        drained.getReg = gOps.getReg;
        drained.setReg = gOps.setReg;
        drained.getSysReg = gOps.getSysReg;
        drained.setSysReg = gOps.setSysReg;
        drained.setTrapDebugExceptions = gOps.setTrapDebugExceptions;
        drained.setTrapDebugRegAccesses = gOps.setTrapDebugRegAccesses;
        gOps = drained;
    }

    void RegisterDebugHandler(const DebugHandler& handler)
    {
        std::lock_guard<std::mutex> lock(gRegMutex);
        if (gDebugHandlerCount >= MAX_HANDLERS) return;
        for (size_t i = 0; i < gDebugHandlerCount; ++i)
        {
            if (gDebugHandlers[i].name && handler.name && std::strcmp(gDebugHandlers[i].name, handler.name) == 0)
            {
                gDebugHandlers[i] = handler;
                return;
            }
        }
        gDebugHandlers[gDebugHandlerCount++] = handler;
        std::sort(gDebugHandlers, gDebugHandlers + gDebugHandlerCount,
                  [](const DebugHandler& a, const DebugHandler& b) { return a.priority < b.priority; });
    }

    void RegisterControlHandler(const char* prefix, ControlHandlerFn fn)
    {
        std::lock_guard<std::mutex> lock(gRegMutex);
        if (!prefix || !fn || gControlHandlerCount >= MAX_HANDLERS) return;
        for (size_t i = 0; i < gControlHandlerCount; ++i)
        {
            if (std::strcmp(gControlHandlers[i].prefix, prefix) == 0)
            {
                gControlHandlers[i].fn = fn;
                return;
            }
        }
        gControlHandlers[gControlHandlerCount++] = { prefix, fn };
    }

    void RegisterCliHandler(CliHandlerFn fn)
    {
        std::lock_guard<std::mutex> lock(gRegMutex);
        if (!fn || gCliHandlerCount >= MAX_HANDLERS) return;
        for (size_t i = 0; i < gCliHandlerCount; ++i)
        {
            if (gCliHandlers[i] == fn) return;
        }
        gCliHandlers[gCliHandlerCount++] = fn;
    }

    void RegisterStartupHandler(LifecycleFn fn)
    {
        std::lock_guard<std::mutex> lock(gRegMutex);
        if (!fn || gStartupHandlerCount >= MAX_HANDLERS) return;
        for (size_t i = 0; i < gStartupHandlerCount; ++i)
        {
            if (gStartupHandlers[i] == fn) return;
        }
        gStartupHandlers[gStartupHandlerCount++] = fn;
    }

    void RegisterShutdownHandler(ShutdownFn fn)
    {
        std::lock_guard<std::mutex> lock(gRegMutex);
        if (!fn || gShutdownHandlerCount >= MAX_HANDLERS) return;
        for (size_t i = 0; i < gShutdownHandlerCount; ++i)
        {
            if (gShutdownHandlers[i] == fn) return;
        }
        gShutdownHandlers[gShutdownHandlerCount++] = fn;
    }

    bool DispatchCliArg(int& index, int argc, char** argv)
    {
        for (size_t i = 0; i < gCliHandlerCount; ++i)
        {
            if (gCliHandlers[i](index, argc, argv)) return true;
        }
        return false;
    }

    bool DispatchStartup()
    {
        for (size_t i = 0; i < gStartupHandlerCount; ++i)
        {
            if (!gStartupHandlers[i]()) return false;
        }
        return true;
    }

    void DispatchShutdown()
    {
        for (size_t i = 0; i < gDebugHandlerCount; ++i)
        {
            if (gDebugHandlers[i].onShutdown) gDebugHandlers[i].onShutdown();
        }
        for (size_t i = 0; i < gShutdownHandlerCount; ++i)
        {
            gShutdownHandlers[i]();
        }
    }

    bool DispatchControlCommand(const char* line, std::string& output, std::string& error)
    {
        if (!line) return false;
        for (size_t i = 0; i < gControlHandlerCount; ++i)
        {
            const char* pfx = gControlHandlers[i].prefix;
            const size_t len = std::strlen(pfx);
            if (std::strncmp(line, pfx, len) == 0 && (line[len] == '\0' || line[len] == ' '))
            {
                return gControlHandlers[i].fn(line, output, error);
            }
        }
        return false;
    }

    bool HasActiveDebugHandlers()
    {
        return gDebugHandlerCount > 0;
    }

    void SetDebugActive(bool active)
    {
        if (active)
        {
            gDebugActiveCount.fetch_add(1u, std::memory_order_acq_rel);
        }
        else
        {
            uint32_t cur = gDebugActiveCount.load(std::memory_order_acquire);
            while (cur > 0 && !gDebugActiveCount.compare_exchange_weak(cur, cur - 1u, std::memory_order_acq_rel)) {}
        }
        RequestDebugSync();
    }

    bool IsDebugActive()
    {
        return gDebugActiveCount.load(std::memory_order_acquire) > 0;
    }

    uint64_t DebugGeneration()
    {
        return gDebugGen.load(std::memory_order_acquire);
    }

    void RequestDebugSync()
    {
        gDebugGen.fetch_add(1u, std::memory_order_acq_rel);
        KickAllCores();
    }

    void NotifyVcpuStart(uint32_t coreIndex, VcpuHandle vcpu)
    {
        uint64_t dfr0 = 0;
        if (GetSysReg(vcpu, SYS_REG_ID_AA64DFR0_EL1, dfr0))
        {
            const uint32_t brps = static_cast<uint32_t>(((dfr0 >> 12) & 0xFu) + 1u);
            if (brps >= 2 && brps <= MAX_HW_BPS) NoteHwBreakpointCount(brps);
        }
        for (size_t i = 0; i < gDebugHandlerCount; ++i)
        {
            if (gDebugHandlers[i].onVcpuStart) gDebugHandlers[i].onVcpuStart(coreIndex, vcpu);
        }
    }

    void SyncCoreDebug(uint32_t coreIndex, VcpuHandle vcpu)
    {
        const bool active = IsDebugActive();
        if (Arm32ReservedBreakpoints(coreIndex) == 0)
        {
            EnableDebugTrapsOnVcpu(vcpu, active);
        }
        else if (active)
        {
            uint64_t mdscr = 0;
            if (GetSysReg(vcpu, SYS_REG_MDSCR_EL1, mdscr))
            {
                SetSysReg(vcpu, SYS_REG_MDSCR_EL1, mdscr | 0xA000ULL);
            }
        }
        for (size_t i = 0; i < gDebugHandlerCount; ++i)
        {
            if (gDebugHandlers[i].onSyncDebug) gDebugHandlers[i].onSyncDebug(coreIndex, vcpu);
        }
    }

    bool DispatchBreakpoint(uint32_t coreIndex, VcpuHandle vcpu, uint64_t pc, uint64_t syndrome)
    {
        for (size_t i = 0; i < gDebugHandlerCount; ++i)
        {
            if (gDebugHandlers[i].onBreakpoint && gDebugHandlers[i].onBreakpoint(coreIndex, vcpu, pc, syndrome))
            {
                return true;
            }
        }
        return false;
    }

    bool DispatchSingleStep(uint32_t coreIndex, VcpuHandle vcpu, uint64_t pc, uint64_t syndrome)
    {
        for (size_t i = 0; i < gDebugHandlerCount; ++i)
        {
            if (gDebugHandlers[i].onSingleStep && gDebugHandlers[i].onSingleStep(coreIndex, vcpu, pc, syndrome))
            {
                return true;
            }
        }
        return false;
    }

    bool DispatchBrk(uint32_t coreIndex, VcpuHandle vcpu, uint64_t pc, uint64_t syndrome)
    {
        for (size_t i = 0; i < gDebugHandlerCount; ++i)
        {
            if (gDebugHandlers[i].onBrk && gDebugHandlers[i].onBrk(coreIndex, vcpu, pc, syndrome))
            {
                return true;
            }
        }
        return false;
    }

    bool VirtualizeGuestDebugSysReg(uint32_t coreIndex, uint32_t encoding, bool read, uint64_t& value)
    {
        if (coreIndex >= MAX_CORES) return false;
        GuestDebugShadow& sh = gGuestDebug[coreIndex];
        if (encoding == SYS_REG_MDSCR_EL1)
        {
            if (read) value = sh.mdscr;
            else sh.mdscr = value;
            return true;
        }
        if ((encoding & ~0x79U) == SYS_REG_DBGBVR0_EL1)
        {
            const uint32_t slot = (encoding >> 3) & 15u;
            const uint32_t isCtl = encoding & 1u;
            if (read) value = sh.bp[slot][isCtl];
            else sh.bp[slot][isCtl] = value;
            return true;
        }
        if ((encoding & ~0x79U) == SYS_REG_DBGWVR0_EL1)
        {
            const uint32_t slot = (encoding >> 3) & 15u;
            const uint32_t isCtl = encoding & 1u;
            if (read) value = sh.wp[slot][isCtl];
            else sh.wp[slot][isCtl] = value;
            return true;
        }
        if (((encoding >> 14) & 3u) == 2u)
        {
            if (read) value = 0;
            return true;
        }
        return false;
    }

    uint32_t CoreCount()
    {
        return gBackendBound.load(std::memory_order_acquire) && gOps.coreCount ? gOps.coreCount() : 0;
    }

    uint64_t KernelOffset()
    {
        return gBackendBound.load(std::memory_order_acquire) && gOps.kernelOffset ? gOps.kernelOffset() : 0;
    }

    uint32_t HwBreakpointCount()
    {
        return gHwBpCount.load(std::memory_order_acquire);
    }

    void NoteHwBreakpointCount(uint32_t count)
    {
        if (count >= 2 && count <= MAX_HW_BPS)
        {
            gHwBpCount.store(count, std::memory_order_release);
        }
    }

    uint32_t Arm32ReservedBreakpoints(uint32_t coreIndex)
    {
        return gBackendBound.load(std::memory_order_acquire) && gOps.arm32ReservedBps
                   ? gOps.arm32ReservedBps(coreIndex)
                   : 0;
    }

    bool PauseAll(uint32_t timeoutMs)
    {
        return gBackendBound.load(std::memory_order_acquire) && gOps.pauseAll ? gOps.pauseAll(timeoutMs) : false;
    }

    void ResumeAll()
    {
        if (gBackendBound.load(std::memory_order_acquire) && gOps.resumeAll) gOps.resumeAll();
    }

    bool IsPaused()
    {
        return gBackendBound.load(std::memory_order_acquire) && gOps.isPaused ? gOps.isPaused() : false;
    }

    bool ReadParkedCore(uint32_t coreIndex, CoreState& out)
    {
        return gBackendBound.load(std::memory_order_acquire) && gOps.readParkedCore
                   ? gOps.readParkedCore(coreIndex, out)
                   : false;
    }

    bool WriteParkedCore(uint32_t coreIndex, const CoreState& state)
    {
        return gBackendBound.load(std::memory_order_acquire) && gOps.writeParkedCore
                   ? gOps.writeParkedCore(coreIndex, state)
                   : false;
    }

    void KickAllCores()
    {
        if (gBackendBound.load(std::memory_order_acquire) && gOps.kickAllCores) gOps.kickAllCores();
    }

    void KickCore(uint32_t coreIndex)
    {
        if (gBackendBound.load(std::memory_order_acquire) && gOps.kickCore) gOps.kickCore(coreIndex);
    }

    bool GetReg(VcpuHandle vcpu, uint32_t regId, uint64_t& val)
    {
        if (gOps.getReg) return gOps.getReg(vcpu, regId, val);
#ifdef __APPLE__
        hv_reg_t reg = HV_REG_X0;
        return ToHvReg(regId, reg) && hv_vcpu_get_reg(vcpu, reg, &val) == HV_SUCCESS;
#else
        (void)vcpu;
        (void)regId;
        (void)val;
        return false;
#endif
    }

    bool SetReg(VcpuHandle vcpu, uint32_t regId, uint64_t val)
    {
        if (gOps.setReg) return gOps.setReg(vcpu, regId, val);
#ifdef __APPLE__
        hv_reg_t reg = HV_REG_X0;
        return ToHvReg(regId, reg) && hv_vcpu_set_reg(vcpu, reg, val) == HV_SUCCESS;
#else
        (void)vcpu;
        (void)regId;
        (void)val;
        return false;
#endif
    }

    bool GetSysReg(VcpuHandle vcpu, uint32_t sysRegEncoding, uint64_t& val)
    {
        if (gOps.getSysReg) return gOps.getSysReg(vcpu, sysRegEncoding, val);
#ifdef __APPLE__
        return hv_vcpu_get_sys_reg(vcpu, static_cast<hv_sys_reg_t>(sysRegEncoding), &val) == HV_SUCCESS;
#else
        (void)vcpu;
        (void)sysRegEncoding;
        (void)val;
        return false;
#endif
    }

    bool SetSysReg(VcpuHandle vcpu, uint32_t sysRegEncoding, uint64_t val)
    {
        if (gOps.setSysReg) return gOps.setSysReg(vcpu, sysRegEncoding, val);
#ifdef __APPLE__
        return hv_vcpu_set_sys_reg(vcpu, static_cast<hv_sys_reg_t>(sysRegEncoding), val) == HV_SUCCESS;
#else
        (void)vcpu;
        (void)sysRegEncoding;
        (void)val;
        return false;
#endif
    }

    bool SetTrapDebugExceptions(VcpuHandle vcpu, bool enable)
    {
        if (gOps.setTrapDebugExceptions) return gOps.setTrapDebugExceptions(vcpu, enable);
#ifdef __APPLE__
        return hv_vcpu_set_trap_debug_exceptions(vcpu, enable) == HV_SUCCESS;
#else
        (void)vcpu;
        (void)enable;
        return false;
#endif
    }

    bool SetTrapDebugRegAccesses(VcpuHandle vcpu, bool enable)
    {
        if (gOps.setTrapDebugRegAccesses) return gOps.setTrapDebugRegAccesses(vcpu, enable);
#ifdef __APPLE__
        return hv_vcpu_set_trap_debug_reg_accesses(vcpu, enable) == HV_SUCCESS;
#else
        (void)vcpu;
        (void)enable;
        return false;
#endif
    }

    void CaptureCoreStateOnVcpu(VcpuHandle vcpu, CoreState& out)
    {
        std::memset(&out, 0, sizeof(out));
        for (unsigned i = 0; i < 31; ++i)
        {
            GetReg(vcpu, X0 + i, out.x[i]);
        }
        GetReg(vcpu, PC, out.pc);
        GetReg(vcpu, CPSR, out.cpsr);
        GetSysReg(vcpu, SYS_REG_SP_EL0, out.spEl0);
        GetSysReg(vcpu, SYS_REG_SP_EL1, out.spEl1);
        out.sp = ((out.cpsr & 0xFu) == 0u || (out.cpsr & 1u) == 0u) ? out.spEl0 : out.spEl1;
        GetSysReg(vcpu, SYS_REG_TTBR0_EL1, out.ttbr0El1);
        GetSysReg(vcpu, SYS_REG_TTBR1_EL1, out.ttbr1El1);
        GetSysReg(vcpu, SYS_REG_TCR_EL1, out.tcrEl1);
        GetSysReg(vcpu, SYS_REG_SCTLR_EL1, out.sctlrEl1);
        GetSysReg(vcpu, SYS_REG_CONTEXTIDR_EL1, out.contextidrEl1);
        GetSysReg(vcpu, SYS_REG_TPIDR_EL0, out.tpidrEl0);
        GetSysReg(vcpu, SYS_REG_TPIDR_EL1, out.tpidrEl1);
        GetSysReg(vcpu, SYS_REG_ELR_EL1, out.elrEl1);
        GetSysReg(vcpu, SYS_REG_SPSR_EL1, out.spsrEl1);
        GetSysReg(vcpu, SYS_REG_MDSCR_EL1, out.mdscrEl1);
        GetSysReg(vcpu, SYS_REG_ID_AA64DFR0_EL1, out.dfr0El1);
        out.valid = true;
        out.dirty = false;
    }

    void ApplyCoreStateOnVcpu(VcpuHandle vcpu, const CoreState& state)
    {
        if (!state.valid || !state.dirty) return;
        for (unsigned i = 0; i < 31; ++i)
        {
            SetReg(vcpu, X0 + i, state.x[i]);
        }
        SetReg(vcpu, PC, state.pc);
        SetReg(vcpu, CPSR, state.cpsr);
        SetSysReg(vcpu, SYS_REG_SP_EL0, state.spEl0);
        SetSysReg(vcpu, SYS_REG_SP_EL1, state.spEl1);
    }

    bool EnableDebugTrapsOnVcpu(VcpuHandle vcpu, bool enable)
    {
        if (!SetTrapDebugExceptions(vcpu, enable)) return false;
        if (!SetTrapDebugRegAccesses(vcpu, enable)) return false;
        uint64_t mdscr = 0;
        if (!GetSysReg(vcpu, SYS_REG_MDSCR_EL1, mdscr)) return false;
        if (enable) mdscr |= 0xA000ULL;
        else mdscr &= ~0xA001ULL;
        return SetSysReg(vcpu, SYS_REG_MDSCR_EL1, mdscr);
    }

    bool SetHwBreakpointOnVcpu(VcpuHandle vcpu, uint32_t slot, uint64_t addr, bool enable,
                               bool el0Only, bool el1Only)
    {
        if (slot >= HwBreakpointCount() || slot >= MAX_HW_BPS) return false;
        if (!enable)
        {
            return SetSysReg(vcpu, DbgBcrReg(slot), 0ULL);
        }
        uint64_t pmc = 0x3ULL;
        if (el0Only && !el1Only) pmc = 0x2ULL;
        else if (el1Only && !el0Only) pmc = 0x1ULL;
        const uint64_t bcr = (0xFULL << 5) | (pmc << 1) | 1ULL;
        if (!SetSysReg(vcpu, DbgBvrReg(slot), addr & ~3ULL)) return false;
        return SetSysReg(vcpu, DbgBcrReg(slot), bcr);
    }

    bool SetSingleStepOnVcpu(VcpuHandle vcpu, bool enable, bool maskIrq)
    {
        uint64_t mdscr = 0;
        uint64_t cpsr = 0;
        if (!GetSysReg(vcpu, SYS_REG_MDSCR_EL1, mdscr)) return false;
        if (!GetReg(vcpu, CPSR, cpsr)) return false;
        if (enable)
        {
            mdscr |= 0xA001ULL;
            cpsr |= (1ULL << 21);
            cpsr &= ~(1ULL << 9);
            if (maskIrq) cpsr |= (1ULL << 7);
        }
        else
        {
            mdscr &= ~1ULL;
            cpsr &= ~(1ULL << 21);
        }
        return SetSysReg(vcpu, SYS_REG_MDSCR_EL1, mdscr) &&
               SetReg(vcpu, CPSR, cpsr);
    }

    bool ClearSingleStepOnVcpu(VcpuHandle vcpu, bool restoreIrq, uint64_t savedDaif)
    {
        uint64_t mdscr = 0;
        uint64_t cpsr = 0;
        if (!GetSysReg(vcpu, SYS_REG_MDSCR_EL1, mdscr)) return false;
        if (!GetReg(vcpu, CPSR, cpsr)) return false;
        mdscr &= ~1ULL;
        cpsr &= ~(1ULL << 21);
        if (restoreIrq)
        {
            cpsr = (cpsr & ~(0xFULL << 6)) | (savedDaif & (0xFULL << 6));
        }
        return SetSysReg(vcpu, SYS_REG_MDSCR_EL1, mdscr) &&
               SetReg(vcpu, CPSR, cpsr);
    }

    bool ReadPhysical(uint64_t pa, void* out, size_t len)
    {
        if (!out || len == 0) return len == 0;
        const void* host = Memory::ResolveHost(pa, len);
        if (!host) return false;
        std::memcpy(out, host, len);
        return true;
    }

    bool WritePhysical(uint64_t pa, const void* in, size_t len)
    {
        if (!in || len == 0) return len == 0;
        void* host = Memory::ResolveHost(pa, len);
        if (!host) return false;
        std::memcpy(host, in, len);
        return true;
    }

    bool TranslateVa(uint64_t ttbr, uint64_t tcr, bool isTtbr1, uint64_t va, uint64_t& paOut)
    {
        const unsigned tsz = isTtbr1 ? static_cast<unsigned>((tcr >> 16) & 63u)
                                     : static_cast<unsigned>(tcr & 63u);
        if (tsz < 16u || tsz > 39u) return false;
        const unsigned vaBits = 64u - tsz;
        const uint64_t vaMask = (vaBits == 64u) ? ~0ULL : ((1ULL << vaBits) - 1ULL);
        if (isTtbr1)
        {
            if ((va & HIGH_MASK) != HIGH_MASK || (va & ~vaMask) != ~vaMask) return false;
        }
        else
        {
            const bool tbi0 = ((tcr >> 37) & 1ULL) != 0;
            if (tbi0) va &= 0x00FFFFFFFFFFFFFFULL;
            if ((va & ~vaMask) != 0) return false;
        }

        const int firstShift = 12 + 9 * static_cast<int>((vaBits - 13u) / 9u);
        const unsigned rootBits = vaBits - static_cast<unsigned>(firstShift);
        const unsigned alignShift = (rootBits + 3u > 6u) ? (rootBits + 3u) : 6u;
        const uint64_t rootMask = (1ULL << alignShift) - 1ULL;
        uint64_t table = ttbr & 0x0000FFFFFFFFFFFFULL & ~rootMask;

        for (int shift = firstShift; shift >= 12; shift -= 9)
        {
            const uint64_t offsetMask = (1ULL << shift) - 1ULL;
            const uint64_t idx = ((va & vaMask) >> shift) & 511ULL;
            uint64_t desc = 0;
            if (!ReadPhysical(table + idx * 8ULL, &desc, sizeof(desc))) return false;
            const unsigned type = static_cast<unsigned>(desc & 3ULL);
            const uint64_t next = desc & PA_MASK;
            if ((type == 3u && shift == 12) || (type == 1u && (shift == 30 || shift == 21)))
            {
                if ((next & offsetMask) != 0) return false;
                paOut = next | (va & offsetMask);
                return true;
            }
            if (type != 3u) return false;
            table = next;
        }
        return false;
    }

    bool ReadVa(uint64_t ttbr, uint64_t tcr, bool isTtbr1, uint64_t va, void* out, size_t len)
    {
        uint8_t* dst = static_cast<uint8_t*>(out);
        size_t done = 0;
        while (done < len)
        {
            const uint64_t curVa = va + done;
            uint64_t pa = 0;
            if (!TranslateVa(ttbr, tcr, isTtbr1, curVa, pa)) return false;
            const size_t pageRem = 4096u - static_cast<size_t>(curVa & 4095ULL);
            const size_t chunk = (len - done < pageRem) ? (len - done) : pageRem;
            if (!ReadPhysical(pa, dst + done, chunk)) return false;
            done += chunk;
        }
        return true;
    }

    bool WriteVa(uint64_t ttbr, uint64_t tcr, bool isTtbr1, uint64_t va, const void* in, size_t len)
    {
        const uint8_t* src = static_cast<const uint8_t*>(in);
        size_t done = 0;
        while (done < len)
        {
            const uint64_t curVa = va + done;
            uint64_t pa = 0;
            if (!TranslateVa(ttbr, tcr, isTtbr1, curVa, pa)) return false;
            const size_t pageRem = 4096u - static_cast<size_t>(curVa & 4095ULL);
            const size_t chunk = (len - done < pageRem) ? (len - done) : pageRem;
            if (!WritePhysical(pa, src + done, chunk)) return false;
            done += chunk;
        }
        return true;
    }

    bool ReadKernelVa(uint64_t ttbr1, uint64_t tcr, uint64_t va, void* out, size_t len)
    {
        return ReadVa(ttbr1, tcr, true, va, out, len);
    }

    void SetSnapshotRestored(bool restored)
    {
        gSnapshotRestored.store(restored, std::memory_order_release);
    }

    bool IsSnapshotRestored()
    {
        return gSnapshotRestored.load(std::memory_order_acquire);
    }
}
