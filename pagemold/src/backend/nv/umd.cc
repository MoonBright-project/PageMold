#include "umd_api.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <vector>

#include <dlfcn.h>
#include <unistd.h>

#include "cuda.h"
#include "cuda_runtime.h"
#include "logger/logger.h"
#include "backend/nv/hal.h"
#include "backend/nv/transfer.h"
#include "custom/primitives.cuh"
#include "core/allocator/trace.h"

namespace moonbright {
namespace pagemold {
namespace umd {

namespace {

#ifdef PAGEMOLD_USE_HIP
#define UMD_HIP_NOT_IMPLEMENTED() return Status::kNotImplemented
#else
#define UMD_HIP_NOT_IMPLEMENTED()
#endif

thread_local ErrorInfo g_last_error;
thread_local MapProfileInfo g_last_map_profile;
thread_local bool g_runtime_compat_context = false;
thread_local bool g_runtime_compat_notice_emitted = false;
std::mutex g_mode_mutex;
ApiMode g_api_mode = ApiMode::kAuto;

Status SetError(Status code, const char* message) {
    g_last_error.code = code;
    g_last_error.message = message;
    return code;
}

#ifndef PAGEMOLD_STRICT_MODE_CHECK
#define PAGEMOLD_STRICT_MODE_CHECK 1
#endif


const char* ApiModeName(ApiMode mode)
{
    switch (mode) {
        case ApiMode::kAuto:
            return "auto";
        case ApiMode::kRaw:
            return "raw";
        case ApiMode::kRuntimeCompatible:
            return "runtime-compatible";
        default:
            return "unknown";
    }
}

ApiMode EffectiveCallMode()
{
    return g_runtime_compat_context ? ApiMode::kRuntimeCompatible : ApiMode::kRaw;
}

Status EnsureApiMode(const char* op_name)
{
#if PAGEMOLD_STRICT_MODE_CHECK
    const ApiMode call_mode = EffectiveCallMode();
    std::lock_guard<std::mutex> lock(g_mode_mutex);
    if (g_api_mode == ApiMode::kAuto) {
        // Default to runtime-compatible unless caller explicitly locked raw mode.
        g_api_mode = (call_mode == ApiMode::kRaw) ? ApiMode::kRuntimeCompatible : call_mode;
        return Status::kSuccess;
    }
    if (g_api_mode == ApiMode::kRuntimeCompatible) {
        return Status::kSuccess;
    }
    if (g_api_mode != call_mode) {
        LOG_ERROR("%s rejected: api mode mismatch (current=%s caller=%s)",
                  op_name,
                  ApiModeName(g_api_mode),
                  ApiModeName(call_mode));
        return SetError(Status::kInvalidParam,
                        "API mode mismatch: raw/runtime-compatible mixed usage");
    }
#else
    (void)op_name;
#endif
    return Status::kSuccess;
}

#define UMD_API_ENTRY(op_name)              \
    do {                                    \
        ClearLastError();                   \
        Status _mode_st = EnsureApiMode(op_name); \
        if (_mode_st != Status::kSuccess) { \
            return _mode_st;                \
        }                                   \
    } while (0)

bool PteProfileEnabled()
{
    static int enabled = -1;
    if (enabled < 0) {
        const char* e = std::getenv("PAGEMOLD_PROFILE_PTEPOP");
        enabled = (e && e[0] != '\0' && e[0] != '0') ? 1 : 0;
    }
    return enabled == 1;
}

bool PteProfileEventEnabled()
{
    static int enabled = -1;
    if (enabled < 0) {
        const char* e = std::getenv("PAGEMOLD_PROFILE_PTEPOP_EVENT");
        enabled = (e && e[0] != '\0' && e[0] != '0') ? 1 : 0;
    }
    return enabled == 1;
}

bool PteProfileUseDedicatedStream()
{
    static int enabled = -1;
    if (enabled < 0) {
        const char* e = std::getenv("PAGEMOLD_PROFILE_PTEPOP_STREAM");
        enabled = (e && e[0] != '\0' && e[0] != '0') ? 1 : 0;
    }
    return enabled == 1;
}

CUstream GetPteProfileStream()
{
    static CUstream s = nullptr;
    static bool init = false;
    if (init) {
        return s;
    }
    init = true;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
        s = nullptr;
    }
    return s;
}

struct BackendContext {
    int fd_ctl = -1;
    int fd_uvm = -1;
    NvHandle root = 0;
    NvHandle parent = 0;
    int device_ordinal = -1;
    CUuuid uuid{};
    bool initialized = false;
    CUdeviceptr bootstrap_arena_base = 0;
    size_t bootstrap_arena_size = 0;
    size_t bootstrap_active_size = 0;
    bool bootstrap_arena_reserved = false;
    bool bootstrap_external_range_created = false;
    bool bootstrap_disabled = false;
    std::vector<std::pair<CUdeviceptr, size_t>> bootstrap_free_ranges;
    std::vector<uint64_t> bootstrap_pgt_phys;
    int bootstrap_pgt_aperture = 0;
    CUdeviceptr bootstrap_gpgt_va = 0;
    size_t bootstrap_gpgt_size = 0;
    size_t bootstrap_gpgt_map_size = 0;
    bool bootstrap_gpgt_ready = false;
    CUdeviceptr cross_sem_va_base = 0;    // cuMemAddressReserve base (for cleanup)
    size_t      cross_sem_va_size = 0;    // cuMemAddressReserve size (for cleanup)
    CUdeviceptr cross_sem_user_va = 0;    // User VA (for CUDA kernel write)
    NvU64       cross_sem_uvm_va = 0;     // UVM VA (for tlb_flush_v2 ioctl)
    uint32_t    cross_sem_counter = 0;
    bool        cross_sem_ready = false;
};

struct VaRecord {
    CUdeviceptr base = 0;
    size_t size_bytes = 0;
    size_t page_size = 0;
    size_t pte_size = sizeof(uint64_t);
    bool external_range_created = false;
    bool pgt_created = false;
    bool mapped = false;
    uint64_t last_map_handle = 0;
    CUdeviceptr last_map_va = 0;
    size_t last_map_size_bytes = 0;
    size_t last_map_handle_offset_bytes = 0;
    bool last_map_valid = false;
    std::vector<uint64_t> pgt_phys;
    int pgt_aperture = 0;
    CUdeviceptr gpgt_va = 0;
    size_t gpgt_size = 0;
    bool gpgt_mapped = false;
    bool gpgt_external_range_created = false;
    bool uses_bootstrap_gpgt = false;
    bool cuda_dummy_mapped = false;
    size_t map_pte_size = 8;
    struct MappedSpan {
        CUdeviceptr va = 0;
        size_t size_bytes = 0;
        uint64_t handle = 0;
        size_t handle_offset_bytes = 0;
    };
    std::map<CUdeviceptr, MappedSpan> mapped_spans;
};

struct AsyncMapCleanup {
    int fd_uvm = -1;
    CUuuid uuid{};
    NvU64 base = 0;
    NvU64 length = 0;
    NvU64 page_size = 0;
    bool do_tlb_flush = false;
};

size_t ComputePgtNumForRange(CUdeviceptr va, size_t size_bytes, size_t page_size);
Status NormalizePgtPhysVector(std::vector<uint64_t>* phys, const char* tag);

thread_local std::mutex g_mutex;
thread_local std::map<CUdeviceptr, VaRecord> g_va_records;
thread_local BackendContext g_ctx;
thread_local CUdeviceptr g_scratch_dwords = 0;
thread_local size_t g_scratch_dwords_bytes = 0;

using CuMemAddressReserveFn = CUresult (*)(CUdeviceptr*, size_t, size_t, CUdeviceptr,
                                           unsigned long long);
using CuMemAddressFreeFn = CUresult (*)(CUdeviceptr, size_t);
using CuMemGetAllocationGranularityFn = CUresult (*)(size_t*, const CUmemAllocationProp*,
                                                     CUmemAllocationGranularity_flags);
using CuMemCreateFn = CUresult (*)(CUmemGenericAllocationHandle*, size_t,
                                   const CUmemAllocationProp*, unsigned long long);
using CuMemMapFn = CUresult (*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle,
                                unsigned long long);
using CuMemUnmapFn = CUresult (*)(CUdeviceptr, size_t);
using CuMemSetAccessFn = CUresult (*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
using CuMemReleaseFn = CUresult (*)(CUmemGenericAllocationHandle);

struct RawCudaVmmApi {
    void* libcuda = nullptr;
    CuMemAddressReserveFn mem_address_reserve = nullptr;
    CuMemAddressFreeFn mem_address_free = nullptr;
    CuMemGetAllocationGranularityFn mem_get_granularity = nullptr;
    CuMemCreateFn mem_create = nullptr;
    CuMemMapFn mem_map = nullptr;
    CuMemUnmapFn mem_unmap = nullptr;
    CuMemSetAccessFn mem_set_access = nullptr;
    CuMemReleaseFn mem_release = nullptr;
};

RawCudaVmmApi LoadRawCudaVmmApi() {
    RawCudaVmmApi api;
    api.libcuda = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (api.libcuda == nullptr) {
        return api;
    }

    api.mem_address_reserve = reinterpret_cast<CuMemAddressReserveFn>(
        dlsym(api.libcuda, "cuMemAddressReserve"));
    api.mem_address_free = reinterpret_cast<CuMemAddressFreeFn>(
        dlsym(api.libcuda, "cuMemAddressFree"));
    api.mem_get_granularity = reinterpret_cast<CuMemGetAllocationGranularityFn>(
        dlsym(api.libcuda, "cuMemGetAllocationGranularity"));
    api.mem_create = reinterpret_cast<CuMemCreateFn>(dlsym(api.libcuda, "cuMemCreate"));
    api.mem_map = reinterpret_cast<CuMemMapFn>(dlsym(api.libcuda, "cuMemMap"));
    api.mem_unmap = reinterpret_cast<CuMemUnmapFn>(dlsym(api.libcuda, "cuMemUnmap"));
    api.mem_set_access = reinterpret_cast<CuMemSetAccessFn>(dlsym(api.libcuda, "cuMemSetAccess"));
    api.mem_release = reinterpret_cast<CuMemReleaseFn>(dlsym(api.libcuda, "cuMemRelease"));
    return api;
}

const RawCudaVmmApi& GetRawCudaVmmApi() {
    static const RawCudaVmmApi api = LoadRawCudaVmmApi();
    return api;
}

CUresult RawCuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t alignment, CUdeviceptr addr,
                                unsigned long long flags) {
    const auto& api = GetRawCudaVmmApi();
    if (api.mem_address_reserve != nullptr) {
        return api.mem_address_reserve(ptr, size, alignment, addr, flags);
    }
    return cuMemAddressReserve(ptr, size, alignment, addr, flags);
}

CUresult RawCuMemAddressFree(CUdeviceptr ptr, size_t size) {
    const auto& api = GetRawCudaVmmApi();
    if (api.mem_address_free != nullptr) {
        return api.mem_address_free(ptr, size);
    }
    return cuMemAddressFree(ptr, size);
}

CUresult RawCuMemGetAllocationGranularity(size_t* granularity, const CUmemAllocationProp* prop,
                                          CUmemAllocationGranularity_flags flags) {
    const auto& api = GetRawCudaVmmApi();
    if (api.mem_get_granularity != nullptr) {
        return api.mem_get_granularity(granularity, prop, flags);
    }
    return cuMemGetAllocationGranularity(granularity, prop, flags);
}

CUresult RawCuMemCreate(CUmemGenericAllocationHandle* handle, size_t size,
                        const CUmemAllocationProp* prop, unsigned long long flags) {
    const auto& api = GetRawCudaVmmApi();
    if (api.mem_create != nullptr) {
        return api.mem_create(handle, size, prop, flags);
    }
    return cuMemCreate(handle, size, prop, flags);
}

CUresult RawCuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                     CUmemGenericAllocationHandle handle, unsigned long long flags) {
    const auto& api = GetRawCudaVmmApi();
    if (api.mem_map != nullptr) {
        return api.mem_map(ptr, size, offset, handle, flags);
    }
    return cuMemMap(ptr, size, offset, handle, flags);
}

CUresult RawCuMemUnmap(CUdeviceptr ptr, size_t size) {
    const auto& api = GetRawCudaVmmApi();
    if (api.mem_unmap != nullptr) {
        return api.mem_unmap(ptr, size);
    }
    return cuMemUnmap(ptr, size);
}

CUresult RawCuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc* desc,
                           size_t count) {
    const auto& api = GetRawCudaVmmApi();
    if (api.mem_set_access != nullptr) {
        return api.mem_set_access(ptr, size, desc, count);
    }
    return cuMemSetAccess(ptr, size, desc, count);
}

CUresult RawCuMemRelease(CUmemGenericAllocationHandle handle) {
    const auto& api = GetRawCudaVmmApi();
    if (api.mem_release != nullptr) {
        return api.mem_release(handle);
    }
    return cuMemRelease(handle);
}

bool ReserveGpgtVa(size_t gpgt_map_size, CUdeviceptr* out_va, size_t* out_reserved_size) {
    if (out_va == nullptr || out_reserved_size == nullptr || gpgt_map_size == 0) {
        return false;
    }

    constexpr size_t kReserveAlignment = 2ULL * 1024ULL * 1024ULL;
    size_t gpgt_reserved_size =
        ((gpgt_map_size + kReserveAlignment - 1) / kReserveAlignment) * kReserveAlignment;

    const size_t alignments[] = {kReserveAlignment, 0ULL};
    for (size_t alignment : alignments) {
        CUdeviceptr va = 0;
        CUresult res = RawCuMemAddressReserve(&va, gpgt_reserved_size, alignment, 0, 0);
        if (res == CUDA_SUCCESS) {
            *out_va = va;
            *out_reserved_size = gpgt_reserved_size;
            return true;
        }

        const char* err_name = nullptr;
        cuGetErrorName(res, &err_name);
        LOG_WARN("gPGT cuMemAddressReserve failed: res=%d name=%s map_size=%zu reserve_size=%zu alignment=%zu",
                 static_cast<int>(res), err_name ? err_name : "UNKNOWN",
                 gpgt_map_size, gpgt_reserved_size, alignment);
    }

    return false;
}

bool BootstrapArenaEnabled()
{
    static int enabled = -1;
    if (enabled < 0) {
        const char* e = std::getenv("PAGEMOLD_BOOTSTRAP_ARENA");
        enabled = (!e || e[0] == '\0' || e[0] != '0') ? 1 : 0;
    }
    return enabled == 1;
}

void ResetBootstrapArenaState(bool release_reserved_va)
{
    if (release_reserved_va && g_ctx.bootstrap_arena_reserved && g_ctx.bootstrap_arena_base != 0) {
        CUresult res = RawCuMemAddressFree(g_ctx.bootstrap_arena_base, g_ctx.bootstrap_arena_size);
        if (res != CUDA_SUCCESS) {
            LOG_DEBUG("bootstrap arena free failed during reset: %d", static_cast<int>(res));
        }
    }
    g_ctx.bootstrap_free_ranges.clear();
    g_ctx.bootstrap_pgt_phys.clear();
    g_ctx.bootstrap_pgt_aperture = 0;
    g_ctx.bootstrap_gpgt_va = 0;
    g_ctx.bootstrap_gpgt_size = 0;
    g_ctx.bootstrap_gpgt_map_size = 0;
    g_ctx.bootstrap_gpgt_ready = false;
    g_ctx.bootstrap_external_range_created = false;
    if (release_reserved_va) {
        g_ctx.bootstrap_arena_base = 0;
        g_ctx.bootstrap_arena_size = 0;
        g_ctx.bootstrap_active_size = 0;
        g_ctx.bootstrap_arena_reserved = false;
    }
}

void ResetCrossSemState()
{
    if (g_ctx.cross_sem_va_base != 0 && g_ctx.cross_sem_va_size != 0) {
        // Release UVM external range, unmap dummy, then free CUDA VA reservation
        (void)moonbright::pagemold::nvidia::hal::free_va_range(
            g_ctx.fd_uvm, static_cast<NvU64>(g_ctx.cross_sem_va_base), g_ctx.cross_sem_va_size);
        RawCuMemUnmap(g_ctx.cross_sem_va_base, g_ctx.cross_sem_va_size);
        CUresult res = RawCuMemAddressFree(g_ctx.cross_sem_va_base, g_ctx.cross_sem_va_size);
        if (res != CUDA_SUCCESS) {
            LOG_DEBUG("cross_sem VA free failed during reset: %d", static_cast<int>(res));
        }
    }
    g_ctx.cross_sem_va_base = 0;
    g_ctx.cross_sem_va_size = 0;
    g_ctx.cross_sem_user_va = 0;
    g_ctx.cross_sem_uvm_va = 0;
    g_ctx.cross_sem_counter = 0;
    g_ctx.cross_sem_ready = false;
}

size_t BootstrapArenaSizeBytes()
{
    static size_t size_bytes = 0;
    if (size_bytes == 0) {
        const char* e = std::getenv("PAGEMOLD_BOOTSTRAP_ARENA_BYTES");
        if (e && e[0] != '\0') {
            try {
                size_bytes = static_cast<size_t>(std::stoull(std::string(e)));
            } catch (...) {
                size_bytes = 256ULL * 1024ULL * 1024ULL * 1024ULL;
            }
        } else {
            size_bytes = 256ULL * 1024ULL * 1024ULL * 1024ULL;
        }
    }
    return size_bytes;
}

size_t BootstrapArenaActiveBytes()
{
    static size_t size_bytes = 0;
    if (size_bytes == 0) {
        const char* e = std::getenv("PAGEMOLD_BOOTSTRAP_ACTIVE_BYTES");
        if (e && e[0] != '\0') {
            try {
                size_bytes = static_cast<size_t>(std::stoull(std::string(e)));
            } catch (...) {
                size_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
            }
        } else {
            size_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
        }
    }
    return size_bytes;
}

bool IsInBootstrapArena(CUdeviceptr va, size_t size_bytes)
{
    if (!g_ctx.bootstrap_arena_reserved || g_ctx.bootstrap_arena_base == 0) {
        return false;
    }
    return va >= g_ctx.bootstrap_arena_base &&
           (va + size_bytes) <= (g_ctx.bootstrap_arena_base + g_ctx.bootstrap_active_size);
}

bool EnsureBootstrapArenaReserved(size_t alignment)
{
    if (g_ctx.bootstrap_disabled) {
        return false;
    }
    if (g_ctx.bootstrap_arena_reserved) {
        return true;
    }
    const size_t arena_size = BootstrapArenaSizeBytes();
    size_t active_size = BootstrapArenaActiveBytes();
    if (active_size > arena_size) {
        active_size = arena_size;
    }
    CUdeviceptr arena_base = 0;
    CUresult res = RawCuMemAddressReserve(&arena_base, arena_size, alignment, 0, 0);
    if (res != CUDA_SUCCESS) {
        const char* err_name = nullptr;
        cuGetErrorName(res, &err_name);
        LOG_WARN("bootstrap arena reserve failed: res=%d name=%s size=%zu",
                 static_cast<int>(res), err_name ? err_name : "UNKNOWN", arena_size);
        return false;
    }
    g_ctx.bootstrap_arena_base = arena_base;
    g_ctx.bootstrap_arena_size = arena_size;
    g_ctx.bootstrap_active_size = active_size;
    g_ctx.bootstrap_arena_reserved = true;
    g_ctx.bootstrap_free_ranges.clear();
    g_ctx.bootstrap_free_ranges.emplace_back(arena_base, active_size);
    LOG_INFO("Bootstrap arena reserved: base=0x%llx size=%zu active=%zu",
             static_cast<unsigned long long>(arena_base), arena_size, active_size);
    return true;
}

bool EnsureBootstrapArenaReady(size_t page_size)
{
    if (g_ctx.bootstrap_disabled) {
        return false;
    }
    if (!EnsureBootstrapArenaReserved(page_size)) {
        g_ctx.bootstrap_disabled = true;
        return false;
    }
    if (!g_ctx.bootstrap_pgt_phys.empty()) {
        return true;
    }
    if (!g_ctx.bootstrap_external_range_created) {
        auto hr = moonbright::pagemold::nvidia::hal::reserve_va_addr(
            g_ctx.fd_uvm, static_cast<NvU64>(g_ctx.bootstrap_arena_base), g_ctx.bootstrap_active_size);
        if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS &&
            hr != moonbright::pagemold::nvidia::hal::HalResult::ERR_UVM_ADDR_IN_USE) {
            LOG_WARN("bootstrap arena reserve_va_addr failed: hr=%d", static_cast<int>(hr));
            ResetBootstrapArenaState(true);
            g_ctx.bootstrap_disabled = true;
            return false;
        }
        g_ctx.bootstrap_external_range_created = true;
    }

    const size_t pgt_num = ComputePgtNumForRange(g_ctx.bootstrap_arena_base,
                                                 g_ctx.bootstrap_active_size,
                                                 page_size);
    g_ctx.bootstrap_pgt_phys.resize(pgt_num);
    auto hr = moonbright::pagemold::nvidia::hal::create_pgt_for_va(
        g_ctx.fd_uvm,
        g_ctx.fd_ctl,
        g_ctx.uuid,
        g_ctx.root,
        1,
        static_cast<NvU64>(g_ctx.bootstrap_arena_base),
        g_ctx.bootstrap_active_size,
        0,
        reinterpret_cast<NvU64>(g_ctx.bootstrap_pgt_phys.data()),
        &g_ctx.bootstrap_pgt_aperture,
        static_cast<NvU32>(pgt_num),
        static_cast<NvU32>(page_size));
    if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
        LOG_WARN("bootstrap arena create_pgt_for_va failed: hr=%d active=%zu",
                 static_cast<int>(hr), g_ctx.bootstrap_active_size);
        ResetBootstrapArenaState(true);
        g_ctx.bootstrap_disabled = true;
        return false;
    }
    if (NormalizePgtPhysVector(&g_ctx.bootstrap_pgt_phys, "BootstrapArenaReady") != Status::kSuccess) {
        LOG_WARN("bootstrap arena normalize pgt_phys failed");
        ResetBootstrapArenaState(true);
        g_ctx.bootstrap_disabled = true;
        return false;
    }

    LOG_INFO("Bootstrap arena PT ready: base=0x%llx active=%zu pgt_pages=%zu",
             static_cast<unsigned long long>(g_ctx.bootstrap_arena_base),
             g_ctx.bootstrap_active_size,
             g_ctx.bootstrap_pgt_phys.size());
    return true;
}

bool BootstrapArenaAlloc(size_t size_bytes, size_t alignment, CUdeviceptr* out_va)
{
    if (out_va == nullptr || size_bytes == 0) {
        return false;
    }
    if (!EnsureBootstrapArenaReserved(alignment)) {
        return false;
    }
    for (size_t i = 0; i < g_ctx.bootstrap_free_ranges.size(); ++i) {
        CUdeviceptr base = g_ctx.bootstrap_free_ranges[i].first;
        size_t span = g_ctx.bootstrap_free_ranges[i].second;
        CUdeviceptr aligned_base = (base + alignment - 1) / alignment * alignment;
        size_t head = static_cast<size_t>(aligned_base - base);
        if (head > span || (span - head) < size_bytes) {
            continue;
        }
        const size_t tail = span - head - size_bytes;
        g_ctx.bootstrap_free_ranges.erase(g_ctx.bootstrap_free_ranges.begin() + i);
        if (head > 0) {
            g_ctx.bootstrap_free_ranges.emplace_back(base, head);
        }
        if (tail > 0) {
            g_ctx.bootstrap_free_ranges.emplace_back(aligned_base + size_bytes, tail);
        }
        *out_va = aligned_base;
        return true;
    }
    return false;
}

void BootstrapArenaFree(CUdeviceptr va, size_t size_bytes)
{
    if (!IsInBootstrapArena(va, size_bytes)) {
        return;
    }
    g_ctx.bootstrap_free_ranges.emplace_back(va, size_bytes);
    std::sort(g_ctx.bootstrap_free_ranges.begin(), g_ctx.bootstrap_free_ranges.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<std::pair<CUdeviceptr, size_t>> merged;
    for (const auto& r : g_ctx.bootstrap_free_ranges) {
        if (merged.empty()) {
            merged.push_back(r);
            continue;
        }
        auto& back = merged.back();
        if (back.first + back.second == r.first) {
            back.second += r.second;
        } else {
            merged.push_back(r);
        }
    }
    g_ctx.bootstrap_free_ranges.swap(merged);
}

bool IsAligned(size_t size, size_t alignment) {
    return alignment != 0 && (size % alignment == 0);
}

bool DebugReadbackEnabled() {
    const char* v = std::getenv("PAGEMOLD_DEBUG_READBACK");
    return v != nullptr && v[0] == '1';
}

bool AllowLargePfnHandle() {
    const char* v = std::getenv("PAGEMOLD_ALLOW_LARGE_PFN_HANDLE");
    return v != nullptr && v[0] == '1';
}

Status AcquireScratchDwords(size_t bytes, CUdeviceptr* out_ptr) {
    if (out_ptr == nullptr || bytes == 0) {
        return SetError(Status::kInvalidParam, "AcquireScratchDwords: invalid params");
    }
    if (g_scratch_dwords != 0 && g_scratch_dwords_bytes >= bytes) {
        *out_ptr = g_scratch_dwords;
        return Status::kSuccess;
    }
    if (g_scratch_dwords != 0) {
        (void)cuMemFree(g_scratch_dwords);
        g_scratch_dwords = 0;
        g_scratch_dwords_bytes = 0;
    }
    CUresult r = cuMemAlloc(&g_scratch_dwords, bytes);
    if (r != CUDA_SUCCESS) {
        LOG_ERROR("cuMemAlloc scratch failed: %d", r);
        return SetError(Status::kDriverError, "AcquireScratchDwords: cuMemAlloc failed");
    }
    g_scratch_dwords_bytes = bytes;
    *out_ptr = g_scratch_dwords;
    return Status::kSuccess;
}

bool ComputeLeafWriteStartIndex(CUdeviceptr reserve_base,
                                CUdeviceptr op_va,
                                size_t page_size,
                                size_t pte_size,
                                size_t* out_start_idx) {
    if (out_start_idx == nullptr || page_size == 0 || pte_size == 0 || pte_size > 4096) {
        return false;
    }
    if ((4096 % pte_size) != 0 || op_va < reserve_base) {
        return false;
    }
    const size_t entries_per_table = 4096 / pte_size;
    if (entries_per_table == 0) {
        return false;
    }
    const size_t base_slot = (reserve_base / page_size) % entries_per_table;
    const size_t delta_pages = (op_va - reserve_base) / page_size;
    *out_start_idx = base_slot + delta_pages;
    return true;
}

bool IsSupportedPageSize(size_t page_size) {
    return page_size == 4096ULL || page_size == 2ULL * 1024ULL * 1024ULL;
}

size_t PageTableDepthFromPageSize(size_t page_size) {
    if (page_size == 2ULL * 1024ULL * 1024ULL) {
        return 5;  // PD3, PD3, PD1, PT, PF
    }
    if (page_size == 4096ULL) {
        return 6;  // 4KB adds one level versus 2MB
    }
    return 0;
}

Status ValidatePageGeometry(size_t page_size) {
    if (!IsSupportedPageSize(page_size)) {
        return SetError(Status::kInvalidParam,
                        "unsupported page_size (supported: 2MB default, or 4KB)");
    }
    const uint32_t shift = moonbright::pagemold::custom::PageShiftFromSize(page_size);
    const uint32_t expected_shift = (page_size == 4096ULL) ? 12U : 21U;
    if (shift != expected_shift) {
        return SetError(Status::kInternalError, "page_size shift mismatch");
    }
    if (PageTableDepthFromPageSize(page_size) == 0) {
        return SetError(Status::kInternalError, "page-table depth mapping mismatch");
    }
    return Status::kSuccess;
}

size_t CeilDiv(size_t a, size_t b) {
    return (a + b - 1) / b;
}

size_t ComputePgtNumForRange(CUdeviceptr base, size_t size_bytes, size_t page_size) {
    // Conservative coverage for OSDI user-PGT leaf tables:
    // RM can report 16-byte leaf entries for 2MB mappings, so a 4KB PT page
    // may only hold 256 entries. Use conservative entry count to avoid
    // under-allocating pgt_num on VA ranges near PT boundaries.
    const size_t kEntriesPerPt = (page_size == (2ULL * 1024ULL * 1024ULL)) ? 256 : 512;
    size_t pgt_coverage = kEntriesPerPt * page_size;
    size_t base_offset = static_cast<size_t>(base % pgt_coverage);
    return CeilDiv(base_offset + size_bytes, pgt_coverage);
}

Status FromHal(moonbright::pagemold::nvidia::hal::HalResult r);

Status NormalizePgtPhysVector(std::vector<uint64_t>* phys_addrs, const char* tag) {
    if (phys_addrs == nullptr || phys_addrs->empty()) {
        return Status::kInternalError;
    }

    bool all_4k_aligned = true;
    for (uint64_t addr : *phys_addrs) {
        if ((addr & 0xFFFULL) != 0) {
            all_4k_aligned = false;
            break;
        }
    }
    if (all_4k_aligned) {
        return Status::kSuccess;
    }

    // Some RM paths may return byte addresses with low-bit flags set.
    // First try clearing low 12 bits (no scale change).
    {
        std::vector<uint64_t> masked = *phys_addrs;
        for (uint64_t& val : masked) {
            val &= ~0xFFFULL;
        }
        bool masked_all_4k_aligned = true;
        for (uint64_t addr : masked) {
            if ((addr & 0xFFFULL) != 0) {
                masked_all_4k_aligned = false;
                break;
            }
        }
        if (masked_all_4k_aligned) {
            *phys_addrs = std::move(masked);
            LOG_DEBUG("%s: create_pgt_for_va returned flagged byte addresses; cleared low 12 bits",
                     tag ? tag : "UMD");
            return Status::kSuccess;
        }
    }

    bool can_shift = true;
    constexpr uint64_t kMaxPfn = (std::numeric_limits<uint64_t>::max() >> 12);
    for (uint64_t val : *phys_addrs) {
        if (val > kMaxPfn) {
            can_shift = false;
            break;
        }
    }

    if (can_shift) {
        // Fallback: treat entries as PFN-like and convert to byte addresses.
        for (uint64_t& val : *phys_addrs) {
            val = (val & ~0xFFFULL) << 12;
        }
        bool shifted_all_4k_aligned = true;
        for (uint64_t addr : *phys_addrs) {
            if ((addr & 0xFFFULL) != 0) {
                shifted_all_4k_aligned = false;
                break;
            }
        }
        if (shifted_all_4k_aligned) {
            LOG_DEBUG("%s: create_pgt_for_va returned PFN-like values; converted to physical addresses",
                     tag ? tag : "UMD");
            return Status::kSuccess;
        }
    }

    size_t bad_idx = 0;
    uint64_t bad_addr = 0;
    for (size_t i = 0; i < phys_addrs->size(); ++i) {
        if (((*phys_addrs)[i] & 0xFFFULL) != 0) {
            bad_idx = i;
            bad_addr = (*phys_addrs)[i];
            break;
        }
    }

    LOG_ERROR("%s: invalid pgt phys addr idx=%zu value=0x%llx (not 4K aligned)",
              tag ? tag : "UMD",
              bad_idx,
              static_cast<unsigned long long>(bad_addr));
    return Status::kInternalError;
}

Status ExportUserPageTableLocked(VaRecord* rec, const MemHandle& handle, const char* tag,
                                 size_t* out_gpgt_map_size) {
    if (rec == nullptr) {
        return SetError(Status::kInvalidParam, "ExportUserPageTableLocked: null record");
    }
    if (handle.backend_handle == 0 || handle.page_size == 0) {
        return SetError(Status::kInvalidParam, "ExportUserPageTableLocked: invalid handle");
    }
    if (!rec->pgt_created || rec->pgt_phys.empty()) {
        return SetError(Status::kInvalidParam, "ExportUserPageTableLocked: missing pgt");
    }

    if (!g_runtime_compat_context && rec->uses_bootstrap_gpgt) {
        if (!g_ctx.bootstrap_gpgt_ready) {
            if (g_ctx.bootstrap_pgt_phys.empty()) {
                return SetError(Status::kInvalidParam, "ExportUserPageTableLocked: bootstrap pgt missing");
            }
            size_t gpgt_map_size = g_ctx.bootstrap_pgt_phys.size() * 4096ULL;
            size_t gpgt_reserved_size = 0;
            CUdeviceptr gpgt_va = 0;
            if (!ReserveGpgtVa(gpgt_map_size, &gpgt_va, &gpgt_reserved_size)) {
                return SetError(Status::kDriverError, "ExportUserPageTableLocked: cuMemAddressReserve bootstrap gPGT failed");
            }

            auto hr = moonbright::pagemold::nvidia::hal::reserve_va_addr(
                g_ctx.fd_uvm, static_cast<NvU64>(gpgt_va), gpgt_reserved_size);
            if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                RawCuMemAddressFree(gpgt_va, gpgt_reserved_size);
                return SetError(FromHal(hr), "ExportUserPageTableLocked: reserve_va_addr bootstrap gPGT failed");
            }

            hr = moonbright::pagemold::nvidia::hal::expose_usr_pgt(
                g_ctx.fd_uvm,
                g_ctx.fd_ctl,
                g_ctx.uuid,
                g_ctx.root,
                static_cast<NvHandle>(handle.backend_handle),
                1,
                static_cast<NvU64>(gpgt_va),
                gpgt_map_size,
                0,
                reinterpret_cast<NvU64>(g_ctx.bootstrap_pgt_phys.data()),
                g_ctx.bootstrap_pgt_aperture,
                static_cast<NvU32>(g_ctx.bootstrap_pgt_phys.size()));
            if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                (void)moonbright::pagemold::nvidia::hal::free_va_range(
                    g_ctx.fd_uvm, static_cast<NvU64>(gpgt_va), gpgt_reserved_size);
                RawCuMemAddressFree(gpgt_va, gpgt_reserved_size);
                return SetError(FromHal(hr), "ExportUserPageTableLocked: expose_usr_pgt bootstrap failed");
            }

            g_ctx.bootstrap_gpgt_va = gpgt_va;
            g_ctx.bootstrap_gpgt_size = gpgt_reserved_size;
            g_ctx.bootstrap_gpgt_map_size = gpgt_map_size;
            g_ctx.bootstrap_gpgt_ready = true;
            LOG_INFO("%s: bootstrap gPGT ready va=0x%llx map_size=%zu",
                     tag ? tag : "ExportUserPageTableLocked",
                     static_cast<unsigned long long>(gpgt_va), gpgt_map_size);
        }

        rec->gpgt_va = g_ctx.bootstrap_gpgt_va;
        rec->gpgt_size = g_ctx.bootstrap_gpgt_size;
        rec->gpgt_mapped = true;
        rec->gpgt_external_range_created = false;
        if (out_gpgt_map_size != nullptr) {
            *out_gpgt_map_size = g_ctx.bootstrap_gpgt_map_size;
        }
        return Status::kSuccess;
    }

    if (!rec->gpgt_mapped) {
        size_t pgt_num = rec->pgt_phys.size();
        size_t gpgt_map_size = pgt_num * 4096ULL;
        size_t gpgt_reserved_size = 0;
        CUdeviceptr gpgt_va = 0;
        if (!ReserveGpgtVa(gpgt_map_size, &gpgt_va, &gpgt_reserved_size)) {
            return SetError(Status::kDriverError, "ExportUserPageTableLocked: cuMemAddressReserve gPGT failed");
        }

        auto hr = moonbright::pagemold::nvidia::hal::reserve_va_addr(
            g_ctx.fd_uvm, static_cast<NvU64>(gpgt_va), gpgt_reserved_size);
        if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
            RawCuMemAddressFree(gpgt_va, gpgt_reserved_size);
            return SetError(FromHal(hr), "ExportUserPageTableLocked: reserve_va_addr gPGT failed");
        }

        hr = moonbright::pagemold::nvidia::hal::expose_usr_pgt(
            g_ctx.fd_uvm,
            g_ctx.fd_ctl,
            g_ctx.uuid,
            g_ctx.root,
            static_cast<NvHandle>(handle.backend_handle),
            1,
            static_cast<NvU64>(gpgt_va),
            gpgt_map_size,
            0,
            reinterpret_cast<NvU64>(rec->pgt_phys.data()),
            rec->pgt_aperture,
            static_cast<NvU32>(pgt_num));
        if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
            moonbright::pagemold::nvidia::hal::free_va_range(
                g_ctx.fd_uvm, static_cast<NvU64>(gpgt_va), gpgt_reserved_size);
            RawCuMemAddressFree(gpgt_va, gpgt_reserved_size);
            return SetError(FromHal(hr), "ExportUserPageTableLocked: expose_usr_pgt failed");
        }

        rec->gpgt_va = gpgt_va;
        rec->gpgt_size = gpgt_reserved_size;
        rec->gpgt_mapped = true;
        rec->gpgt_external_range_created = true;
        LOG_DEBUG("%s: exported user page table va=0x%llx map_size=%zu",
                 tag ? tag : "ExportUserPageTableLocked",
                 static_cast<unsigned long long>(rec->gpgt_va), gpgt_map_size);
    }

    if (out_gpgt_map_size != nullptr) {
        *out_gpgt_map_size = rec->pgt_phys.size() * 4096ULL;
    }
    return Status::kSuccess;
}

Status EnsureVaRangeAndPgtLocked(VaRecord* rec, size_t page_size, const char* tag) {
    if (rec == nullptr || page_size == 0) {
        return SetError(Status::kInvalidParam, "EnsureVaRangeAndPgtLocked: invalid params");
    }

    if (!rec->external_range_created) {
        auto hr = moonbright::pagemold::nvidia::hal::reserve_va_addr(
            g_ctx.fd_uvm, static_cast<NvU64>(rec->base), rec->size_bytes);
        if (hr == moonbright::pagemold::nvidia::hal::HalResult::ERR_UVM_ADDR_IN_USE) {
            // Self-heal stale external-range metadata before reusing in-place.
            auto hru = moonbright::pagemold::nvidia::hal::unmap_va_range(
                g_ctx.fd_uvm, static_cast<NvU64>(rec->base), rec->size_bytes, g_ctx.uuid);
            if (hru != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                LOG_DEBUG("EnsureVaRangeAndPgtLocked: unmap stale range skipped (hr=%d)",
                          static_cast<int>(hru));
            }
            auto hrf = moonbright::pagemold::nvidia::hal::free_va_range(
                g_ctx.fd_uvm, static_cast<NvU64>(rec->base), rec->size_bytes);
            if (hrf != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                LOG_DEBUG("EnsureVaRangeAndPgtLocked: free stale range skipped (hr=%d)",
                          static_cast<int>(hrf));
            }
            hr = moonbright::pagemold::nvidia::hal::reserve_va_addr(
                g_ctx.fd_uvm, static_cast<NvU64>(rec->base), rec->size_bytes);
            if (hr == moonbright::pagemold::nvidia::hal::HalResult::ERR_UVM_ADDR_IN_USE) {
                LOG_DEBUG("EnsureVaRangeAndPgtLocked: external range already exists for va=0x%llx",
                          static_cast<unsigned long long>(rec->base));
            } else if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                return SetError(FromHal(hr), "EnsureVaRangeAndPgtLocked: reserve_va_addr failed");
            }
            rec->external_range_created = true;
        } else if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
            return SetError(FromHal(hr), "EnsureVaRangeAndPgtLocked: reserve_va_addr failed");
        } else {
            rec->external_range_created = true;
        }
    }

    if (!rec->pgt_created) {
        if (!g_runtime_compat_context && rec->uses_bootstrap_gpgt && !g_ctx.bootstrap_gpgt_ready) {
            if (g_ctx.bootstrap_pgt_phys.empty()) {
                size_t pgt_num = ComputePgtNumForRange(g_ctx.bootstrap_arena_base,
                                                      g_ctx.bootstrap_active_size, page_size);
                g_ctx.bootstrap_pgt_phys.resize(pgt_num);
                auto hr = moonbright::pagemold::nvidia::hal::create_pgt_for_va(
                    g_ctx.fd_uvm,
                    g_ctx.fd_ctl,
                    g_ctx.uuid,
                    g_ctx.root,
                    1,
                    static_cast<NvU64>(g_ctx.bootstrap_arena_base),
                    g_ctx.bootstrap_active_size,
                    0,
                    reinterpret_cast<NvU64>(g_ctx.bootstrap_pgt_phys.data()),
                    &g_ctx.bootstrap_pgt_aperture,
                    static_cast<NvU32>(pgt_num),
                    static_cast<NvU32>(page_size));
                if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                    return SetError(FromHal(hr), "EnsureVaRangeAndPgtLocked: bootstrap create_pgt_for_va failed");
                }
                Status nst = NormalizePgtPhysVector(&g_ctx.bootstrap_pgt_phys,
                                                    tag ? tag : "EnsureVaRangeAndPgtLocked/bootstrap");
                if (nst != Status::kSuccess) {
                    return SetError(nst, "EnsureVaRangeAndPgtLocked: invalid bootstrap pgt_phys layout");
                }
            }
            rec->pgt_created = true;
            rec->pgt_phys = g_ctx.bootstrap_pgt_phys;
            rec->pgt_aperture = g_ctx.bootstrap_pgt_aperture;
            return Status::kSuccess;
        }

        size_t pgt_num = ComputePgtNumForRange(rec->base, rec->size_bytes, page_size);
        rec->pgt_phys.resize(pgt_num);

        auto try_create_pgt = [&]() {
            return moonbright::pagemold::nvidia::hal::create_pgt_for_va(
                g_ctx.fd_uvm,
                g_ctx.fd_ctl,
                g_ctx.uuid,
                g_ctx.root,
                1,
                static_cast<NvU64>(rec->base),
                rec->size_bytes,
                0,
                reinterpret_cast<NvU64>(rec->pgt_phys.data()),
                &rec->pgt_aperture,
                static_cast<NvU32>(pgt_num),
                static_cast<NvU32>(page_size));
        };

        auto hr = try_create_pgt();
        if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
            // Best-effort self-heal for stale/inconsistent external range state.
            LOG_WARN("EnsureVaRangeAndPgtLocked: create_pgt_for_va failed, rebuild external range and retry");
            (void)moonbright::pagemold::nvidia::hal::unmap_va_range(
                g_ctx.fd_uvm, static_cast<NvU64>(rec->base), rec->size_bytes, g_ctx.uuid);
            (void)moonbright::pagemold::nvidia::hal::free_va_range(
                g_ctx.fd_uvm, static_cast<NvU64>(rec->base), rec->size_bytes);
            auto hr_reserve = moonbright::pagemold::nvidia::hal::reserve_va_addr(
                g_ctx.fd_uvm, static_cast<NvU64>(rec->base), rec->size_bytes);
            if (hr_reserve != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS &&
                hr_reserve != moonbright::pagemold::nvidia::hal::HalResult::ERR_UVM_ADDR_IN_USE) {
                return SetError(FromHal(hr_reserve),
                                "EnsureVaRangeAndPgtLocked: reserve_va_addr retry failed");
            }
            rec->external_range_created = true;
            hr = try_create_pgt();
        }
        if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
            return SetError(FromHal(hr), "EnsureVaRangeAndPgtLocked: create_pgt_for_va failed");
        }

        Status nst = NormalizePgtPhysVector(&rec->pgt_phys, tag ? tag : "EnsureVaRangeAndPgtLocked");
        if (nst != Status::kSuccess) {
            return SetError(nst, "EnsureVaRangeAndPgtLocked: invalid pgt_phys layout");
        }

        rec->pgt_created = true;
    }

    return Status::kSuccess;
}

Status FromHal(moonbright::pagemold::nvidia::hal::HalResult r) {
    using moonbright::pagemold::nvidia::hal::HalResult;
    switch (r) {
        case HalResult::SUCCESS:
            return Status::kSuccess;
        case HalResult::ERR_INVALID_PARAM:
            return Status::kInvalidParam;
        case HalResult::ERR_IOCTL_FAILED:
        case HalResult::ERR_NV_RM_ERROR:
        case HalResult::ERR_FILE_NOT_FOUND:
        case HalResult::ERR_UVM_ADDR_IN_USE:
            return Status::kDriverError;
        case HalResult::ERR_NOT_IMPLEMENTED:
        default:
            return Status::kNotImplemented;
    }
}

void CUDART_CB AsyncMapCleanupCallback(void* userData) {
    AsyncMapCleanup* cleanup = static_cast<AsyncMapCleanup*>(userData);
    if (cleanup == nullptr) {
        return;
    }
    if (cleanup->do_tlb_flush) {
        LOG_DEBUG("MemMapPtePopAsync host cleanup tlb_flush: base=0x%llx len=%llu page_size=%llu",
                 static_cast<unsigned long long>(cleanup->base),
                 static_cast<unsigned long long>(cleanup->length),
                 static_cast<unsigned long long>(cleanup->page_size));
        auto hr = moonbright::pagemold::nvidia::hal::tlb_flush(
            cleanup->fd_uvm, cleanup->uuid, 1, cleanup->base, cleanup->length, 0,
            cleanup->page_size);
        if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
            LOG_ERROR("tlb_flush failed in async map cleanup");
        }
    }
    delete cleanup;
}

Status EnsureContext() {
    if (g_ctx.initialized) {
        CUcontext cur = nullptr;
        CUresult qres = cuCtxGetCurrent(&cur);
        if (qres != CUDA_SUCCESS) {
            LOG_ERROR("cuCtxGetCurrent failed after init: %d", qres);
            return Status::kDriverError;
        }
        CUdevice cur_dev = -1;
        if (cur != nullptr) {
            qres = cuCtxGetDevice(&cur_dev);
            if (qres != CUDA_SUCCESS) {
                LOG_ERROR("cuCtxGetDevice failed after init: %d", qres);
                return Status::kDriverError;
            }
        }
        if (cur == nullptr || cur_dev != g_ctx.device_ordinal) {
            int device = (g_ctx.device_ordinal >= 0) ? g_ctx.device_ordinal : 0;
            CUcontext primary = nullptr;
            qres = cuDevicePrimaryCtxRetain(&primary, device);
            if (qres != CUDA_SUCCESS) {
                LOG_ERROR("cuDevicePrimaryCtxRetain failed after init: %d", qres);
                return Status::kDriverError;
            }
            qres = cuCtxSetCurrent(primary);
            if (qres != CUDA_SUCCESS) {
                LOG_ERROR("cuCtxSetCurrent(primary) failed after init: %d", qres);
                return Status::kDriverError;
            }
        }
        return Status::kSuccess;
    }

    CUresult res = cuInit(0);
    if (res != CUDA_SUCCESS) {
        LOG_ERROR("cuInit failed: %d", res);
        return Status::kDriverError;
    }

    CUcontext cur = nullptr;
    res = cuCtxGetCurrent(&cur);
    if (res != CUDA_SUCCESS) {
        LOG_ERROR("cuCtxGetCurrent failed: %d", res);
        return Status::kDriverError;
    }

    CUdevice device = 0;
    if (cur == nullptr) {
        res = cuDeviceGet(&device, 0);
        if (res != CUDA_SUCCESS) {
            LOG_ERROR("cuDeviceGet failed: %d", res);
            return Status::kDriverError;
        }
        CUcontext primary = nullptr;
        res = cuDevicePrimaryCtxRetain(&primary, device);
        if (res != CUDA_SUCCESS) {
            LOG_ERROR("cuDevicePrimaryCtxRetain failed: %d", res);
            return Status::kDriverError;
        }
        res = cuCtxSetCurrent(primary);
        if (res != CUDA_SUCCESS) {
            LOG_ERROR("cuCtxSetCurrent(primary) failed: %d", res);
            return Status::kDriverError;
        }
        cur = primary;
    } else {
        res = cuCtxGetDevice(&device);
        if (res != CUDA_SUCCESS) {
            LOG_ERROR("cuCtxGetDevice failed: %d", res);
            return Status::kDriverError;
        }
    }

    res = cuDeviceGetUuid_v2(&g_ctx.uuid, device);
    if (res != CUDA_SUCCESS) {
        LOG_ERROR("cuDeviceGetUuid_v2 failed: %d", res);
        return Status::kDriverError;
    }

    int pid = getpid();
    int fd_ctl = -1;
    int fd_uvm = -1;
    auto hr = moonbright::pagemold::nvidia::hal::get_fd_by_filename(pid, "nvidiactl", &fd_ctl);
    if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
        return FromHal(hr);
    }
    hr = moonbright::pagemold::nvidia::hal::get_fd_by_filename(pid, "nvidia-uvm", &fd_uvm);
    if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
        return FromHal(hr);
    }

    NvHandle root = 0;
    NvHandle parent = 0;
    hr = moonbright::pagemold::nvidia::hal::get_root_handles(fd_ctl, root, parent);
    if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
        return FromHal(hr);
    }

    g_ctx.fd_ctl = fd_ctl;
    g_ctx.fd_uvm = fd_uvm;
    g_ctx.root = root;
    g_ctx.parent = parent;
    g_ctx.device_ordinal = static_cast<int>(device);
    g_ctx.initialized = true;
    return Status::kSuccess;
}

Status EnsureCrossSem()
{
    if (g_ctx.cross_sem_ready && g_ctx.cross_sem_user_va != 0)
        return Status::kSuccess;

    // cuMemAddressReserve requires size and alignment to be multiples of the
    // allocation granularity (typically 2MB on NVIDIA GPUs).
    constexpr size_t kCrossSemVaAlign = 2ULL * 1024ULL * 1024ULL;
    constexpr size_t kCrossSemVaSize  = kCrossSemVaAlign;  // one 2MB-aligned chunk

    LOG_INFO("EnsureCrossSem: fd_uvm=%d initialized=%d",
             g_ctx.fd_uvm, g_ctx.initialized ? 1 : 0);

    // Reserve a 2MB aligned VA range in CUDA user VA space
    CUdeviceptr hint = 0;
    CUresult cr = RawCuMemAddressReserve(&hint, kCrossSemVaSize, kCrossSemVaAlign, 0, 0);
    if (cr != CUDA_SUCCESS || hint == 0) {
        LOG_ERROR("EnsureCrossSem: cuMemAddressReserve failed cr=%d hint=0x%llx",
                  static_cast<int>(cr), static_cast<unsigned long long>(hint));
        return SetError(Status::kDriverError, "EnsureCrossSem: cuMemAddressReserve failed");
    }
    LOG_INFO("EnsureCrossSem: reserved VA hint=0x%llx size=%zu",
             static_cast<unsigned long long>(hint), kCrossSemVaSize);

    // Dummy map so CUDA runtime recognizes this VA range.
    // The kernel will overwrite the PTE with the real semaphore physical address.
    {
        CUmemGenericAllocationHandle dummy_handle = 0;
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = g_ctx.device_ordinal;

        CUresult res = RawCuMemCreate(&dummy_handle, kCrossSemVaSize, &prop, 0);
        if (res != CUDA_SUCCESS) {
            LOG_ERROR("EnsureCrossSem: cuMemCreate (dummy) failed: %d", static_cast<int>(res));
            RawCuMemAddressFree(hint, kCrossSemVaSize);
            return SetError(Status::kDriverError, "EnsureCrossSem: cuMemCreate dummy failed");
        }

        res = RawCuMemMap(hint, kCrossSemVaSize, 0, dummy_handle, 0);
        if (res != CUDA_SUCCESS) {
            LOG_ERROR("EnsureCrossSem: cuMemMap (dummy) failed: %d", static_cast<int>(res));
            RawCuMemRelease(dummy_handle);
            RawCuMemAddressFree(hint, kCrossSemVaSize);
            return SetError(Status::kDriverError, "EnsureCrossSem: cuMemMap dummy failed");
        }

        CUmemAccessDesc acc = {};
        acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        acc.location.id = g_ctx.device_ordinal;
        acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        res = RawCuMemSetAccess(hint, kCrossSemVaSize, &acc, 1);
        if (res != CUDA_SUCCESS) {
            LOG_ERROR("EnsureCrossSem: cuMemSetAccess (dummy) failed: %d", static_cast<int>(res));
            RawCuMemUnmap(hint, kCrossSemVaSize);
            RawCuMemRelease(dummy_handle);
            RawCuMemAddressFree(hint, kCrossSemVaSize);
            return SetError(Status::kDriverError, "EnsureCrossSem: cuMemSetAccess dummy failed");
        }

        RawCuMemRelease(dummy_handle);
        LOG_INFO("EnsureCrossSem: dummy map installed at 0x%llx",
                 static_cast<unsigned long long>(hint));
    }

    // Also create UVM external range so the kernel allows mapping at that VA
    auto rr = moonbright::pagemold::nvidia::hal::reserve_va_addr(g_ctx.fd_uvm, hint, kCrossSemVaSize);
    if (rr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS &&
        rr != moonbright::pagemold::nvidia::hal::HalResult::ERR_UVM_ADDR_IN_USE) {
        LOG_ERROR("EnsureCrossSem: reserve_va_addr failed rr=%d hint=0x%llx",
                  static_cast<int>(rr), static_cast<unsigned long long>(hint));
        RawCuMemUnmap(hint, kCrossSemVaSize);
        RawCuMemAddressFree(hint, kCrossSemVaSize);
        return SetError(FromHal(rr), "EnsureCrossSem: reserve_va_addr failed");
    }
    LOG_INFO("EnsureCrossSem: UVM external range created");

    NvU64 sem_uvm_va = 0, sem_user_va = 0, queued_value = 0;
    auto hr = moonbright::pagemold::nvidia::hal::get_cross_sem(
        g_ctx.fd_uvm, g_ctx.uuid, 1, static_cast<NvU64>(hint),
        &sem_uvm_va, &sem_user_va, &queued_value);
    if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
        LOG_ERROR("EnsureCrossSem: get_cross_sem failed hr=%d hint=0x%llx",
                  static_cast<int>(hr), static_cast<unsigned long long>(hint));
        (void)moonbright::pagemold::nvidia::hal::free_va_range(
            g_ctx.fd_uvm, static_cast<NvU64>(hint), kCrossSemVaSize);
        RawCuMemUnmap(hint, kCrossSemVaSize);
        RawCuMemAddressFree(hint, kCrossSemVaSize);
        return SetError(FromHal(hr), "EnsureCrossSem: get_cross_sem failed");
    }

    g_ctx.cross_sem_va_base = hint;
    g_ctx.cross_sem_va_size = kCrossSemVaSize;
    g_ctx.cross_sem_user_va = static_cast<CUdeviceptr>(sem_user_va);
    g_ctx.cross_sem_uvm_va  = sem_uvm_va;
    g_ctx.cross_sem_counter  = static_cast<uint32_t>(queued_value);
    g_ctx.cross_sem_ready = true;
    LOG_INFO("EnsureCrossSem: OK sem_user_va=0x%llx uvm_va=0x%llx queued=%u",
             static_cast<unsigned long long>(sem_user_va),
             static_cast<unsigned long long>(sem_uvm_va),
             static_cast<uint32_t>(queued_value));
    return Status::kSuccess;
}

VaRecord* FindRecord(CUdeviceptr va, size_t size_bytes) {
    if (g_va_records.empty()) return nullptr;

    auto it = g_va_records.upper_bound(va);
    if (it == g_va_records.begin()) {
        return nullptr;
    }
    --it;
    VaRecord& rec = it->second;
    if (va >= rec.base && (va + size_bytes) <= (rec.base + rec.size_bytes)) {
        return &rec;
    }
    return nullptr;
}

VaRecord::MappedSpan* FindMappedSpanLocked(VaRecord* rec, CUdeviceptr va,
                                           size_t size_bytes) {
    if (rec == nullptr) {
        return nullptr;
    }
    auto it = rec->mapped_spans.upper_bound(va);
    if (it != rec->mapped_spans.begin()) {
        auto prev = std::prev(it);
        auto& span = prev->second;
        if (va >= span.va && (va + size_bytes) <= (span.va + span.size_bytes)) {
            return &span;
        }
    }
    return nullptr;
}

bool HasOverlappingMappedSpanLocked(VaRecord* rec, CUdeviceptr va,
                                    size_t size_bytes) {
    if (rec == nullptr) {
        return false;
    }
    auto it = rec->mapped_spans.upper_bound(va);
    if (it != rec->mapped_spans.end() && (va + size_bytes) > it->second.va) {
        return true;
    }
    if (it != rec->mapped_spans.begin()) {
        auto prev = std::prev(it);
        if ((prev->second.va + prev->second.size_bytes) > va) {
            return true;
        }
    }
    return false;
}

void UpdateLastMappedSpanLocked(VaRecord* rec) {
    if (rec == nullptr || rec->mapped_spans.empty()) {
        rec->mapped = false;
        rec->last_map_handle = 0;
        rec->last_map_va = 0;
        rec->last_map_size_bytes = 0;
        rec->last_map_handle_offset_bytes = 0;
        rec->last_map_valid = false;
        return;
    }
    rec->mapped = true;
    const auto& span = rec->mapped_spans.rbegin()->second;
    rec->last_map_handle = span.handle;
    rec->last_map_va = span.va;
    rec->last_map_size_bytes = span.size_bytes;
    rec->last_map_handle_offset_bytes = span.handle_offset_bytes;
    rec->last_map_valid = true;
}

void RecordMappedSpanLocked(VaRecord* rec, CUdeviceptr va, size_t size_bytes,
                            uint64_t handle, size_t handle_offset_bytes,
                            size_t pte_size) {
    VaRecord::MappedSpan span;
    span.va = va;
    span.size_bytes = size_bytes;
    span.handle = handle;
    span.handle_offset_bytes = handle_offset_bytes;
    rec->mapped_spans[va] = span;
    rec->map_pte_size = pte_size;
    UpdateLastMappedSpanLocked(rec);
}

Status EraseMappedSpanLocked(VaRecord* rec, CUdeviceptr va, size_t size_bytes,
                             const char* op_name) {
    if (rec == nullptr) {
        return SetError(Status::kInvalidParam, "mapped span erase: null record");
    }
    auto it = rec->mapped_spans.find(va);
    if (it == rec->mapped_spans.end()) {
        return SetError(Status::kInvalidParam, op_name);
    }
    if (it->second.size_bytes != size_bytes) {
        return SetError(Status::kInvalidParam, op_name);
    }
    rec->mapped_spans.erase(it);
    UpdateLastMappedSpanLocked(rec);
    return Status::kSuccess;
}

struct CopyBinding {
    NvHandle mem_handle = 0;
    size_t mem_offset_bytes = 0;
};

Status ResolveCopyBindingLocked(CUdeviceptr va, size_t size_bytes, CopyBinding* out) {
    if (out == nullptr || size_bytes == 0) {
        return SetError(Status::kInvalidParam, "MemCopy: invalid binding args");
    }

    VaRecord* rec = FindRecord(va, size_bytes);
    if (rec == nullptr) {
        return SetError(Status::kInvalidParam, "MemCopy: VA not reserved");
    }
    auto* span = FindMappedSpanLocked(rec, va, size_bytes);
    if (span == nullptr) {
        return SetError(Status::kInvalidParam, "MemCopy: VA not mapped");
    }

    out->mem_handle = static_cast<NvHandle>(span->handle);
    out->mem_offset_bytes = span->handle_offset_bytes +
                            static_cast<size_t>(va - span->va);
    return Status::kSuccess;
}

Status FinalizeCopyResult(const char* op_name,
                          const char* err_msg,
                          const moonbright::pagemold::nvidia::transfer::CopyResult& cr) {
    if (cr.status == Status::kSuccess) {
        return Status::kSuccess;
    }

    if (cr.status == Status::kInvalidParam) {
        return SetError(Status::kInvalidParam, err_msg);
    }

    LOG_ERROR("%s failed (bytes_done=%zu)", op_name, cr.bytes_done);
    return SetError(Status::kDriverError, err_msg);
}

}  // namespace

static std::mutex g_device_init_mutex;

Status InitForDevice(int device_ordinal) {
    std::lock_guard<std::mutex> lk(g_device_init_mutex);
    CUdevice dev;
    CUresult r = cuDeviceGet(&dev, device_ordinal);
    if (r != CUDA_SUCCESS)
        return SetError(Status::kDriverError, "InitForDevice: cuDeviceGet failed");
    CUcontext ctx;
    r = cuCtxCreate(&ctx, 0, dev);
    if (r != CUDA_SUCCESS)
        return SetError(Status::kDriverError, "InitForDevice: cuCtxCreate failed");
    return EnsureContext();
}

const ErrorInfo& GetLastError() {
    return g_last_error;
}

void ClearLastError() {
    g_last_error.code = Status::kSuccess;
    g_last_error.message = "";
}

bool GetLastMapProfile(MapProfileInfo* out) {
    if (out == nullptr) {
        return false;
    }
    *out = g_last_map_profile;
    return out->valid;
}

Status MemSetApiMode(ApiMode mode) {
    ClearLastError();
    if (mode != ApiMode::kAuto &&
        mode != ApiMode::kRaw &&
        mode != ApiMode::kRuntimeCompatible) {
        return SetError(Status::kInvalidParam, "MemSetApiMode: invalid mode");
    }
#if PAGEMOLD_STRICT_MODE_CHECK
    std::lock_guard<std::mutex> lock(g_mode_mutex);
    if (mode == ApiMode::kAuto) {
        g_api_mode = ApiMode::kAuto;
        return Status::kSuccess;
    }
    if (g_api_mode == ApiMode::kAuto || g_api_mode == mode) {
        g_api_mode = mode;
        return Status::kSuccess;
    }
    return SetError(Status::kInvalidParam,
                    "MemSetApiMode: mode already locked to incompatible value");
#else
    std::lock_guard<std::mutex> lock(g_mode_mutex);
    g_api_mode = mode;
    return Status::kSuccess;
#endif
}

ApiMode MemGetApiMode() {
    std::lock_guard<std::mutex> lock(g_mode_mutex);
    return g_api_mode;
}

void MemSetRuntimeCompatibleContext(bool enabled) {
    g_runtime_compat_context = enabled;
}

bool MemIsRuntimeCompatibleContext() {
    return g_runtime_compat_context;
}

Status MemCopyH2D(CUdeviceptr dst, const void* src, size_t size_bytes) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (dst == 0 || src == nullptr) {
        return SetError(Status::kInvalidParam, "MemCopyH2D: invalid params");
    }
    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemCopyH2D: failed to init context");
    }
    std::lock_guard<std::mutex> lk(g_mutex);
    CopyBinding b;
    s = ResolveCopyBindingLocked(dst, size_bytes, &b);
    if (s != Status::kSuccess) {
        return s;
    }
    auto cr = moonbright::pagemold::nvidia::transfer::CopyH2D(
        g_ctx.fd_uvm, g_ctx.fd_ctl, g_ctx.uuid, g_ctx.root,
        b.mem_handle, b.mem_offset_bytes, src, size_bytes);
    return FinalizeCopyResult("MemCopyH2D", "MemCopyH2D failed", cr);
}

Status MemCopyD2H(void* dst, CUdeviceptr src, size_t size_bytes) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (dst == nullptr || src == 0) {
        return SetError(Status::kInvalidParam, "MemCopyD2H: invalid params");
    }
    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemCopyD2H: failed to init context");
    }
    std::lock_guard<std::mutex> lk(g_mutex);
    CopyBinding b;
    s = ResolveCopyBindingLocked(src, size_bytes, &b);
    if (s != Status::kSuccess) {
        return s;
    }
    auto cr = moonbright::pagemold::nvidia::transfer::CopyD2H(
        g_ctx.fd_uvm, g_ctx.fd_ctl, g_ctx.uuid, g_ctx.root,
        b.mem_handle, b.mem_offset_bytes, dst, size_bytes);
    return FinalizeCopyResult("MemCopyD2H", "MemCopyD2H failed", cr);
}

Status MemCopyD2D(CUdeviceptr dst, CUdeviceptr src, size_t size_bytes) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (dst == 0 || src == 0) {
        return SetError(Status::kInvalidParam, "MemCopyD2D: invalid params");
    }
    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemCopyD2D: failed to init context");
    }
    std::lock_guard<std::mutex> lk(g_mutex);
    CopyBinding dst_b;
    CopyBinding src_b;
    s = ResolveCopyBindingLocked(dst, size_bytes, &dst_b);
    if (s != Status::kSuccess) {
        return s;
    }
    s = ResolveCopyBindingLocked(src, size_bytes, &src_b);
    if (s != Status::kSuccess) {
        return s;
    }
    auto cr = moonbright::pagemold::nvidia::transfer::CopyD2D(
        g_ctx.fd_uvm, g_ctx.fd_ctl, g_ctx.uuid, g_ctx.root,
        dst_b.mem_handle, dst_b.mem_offset_bytes,
        src_b.mem_handle, src_b.mem_offset_bytes, size_bytes);
    return FinalizeCopyResult("MemCopyD2D", "MemCopyD2D failed", cr);
}

Status MemCopyH2DAsync(CUdeviceptr dst, const void* src, size_t size_bytes, CUstream) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (dst == 0 || src == nullptr) {
        return SetError(Status::kInvalidParam, "MemCopyH2DAsync: invalid params");
    }
    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemCopyH2DAsync: failed to init context");
    }
    std::lock_guard<std::mutex> lk(g_mutex);
    CopyBinding b;
    s = ResolveCopyBindingLocked(dst, size_bytes, &b);
    if (s != Status::kSuccess) {
        return s;
    }
    auto cr = moonbright::pagemold::nvidia::transfer::CopyH2D(
        g_ctx.fd_uvm, g_ctx.fd_ctl, g_ctx.uuid, g_ctx.root,
        b.mem_handle, b.mem_offset_bytes, src, size_bytes);
    return FinalizeCopyResult("MemCopyH2DAsync", "MemCopyH2DAsync failed", cr);
}

Status MemCopyD2HAsync(void* dst, CUdeviceptr src, size_t size_bytes, CUstream) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (dst == nullptr || src == 0) {
        return SetError(Status::kInvalidParam, "MemCopyD2HAsync: invalid params");
    }
    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemCopyD2HAsync: failed to init context");
    }
    std::lock_guard<std::mutex> lk(g_mutex);
    CopyBinding b;
    s = ResolveCopyBindingLocked(src, size_bytes, &b);
    if (s != Status::kSuccess) {
        return s;
    }
    auto cr = moonbright::pagemold::nvidia::transfer::CopyD2H(
        g_ctx.fd_uvm, g_ctx.fd_ctl, g_ctx.uuid, g_ctx.root,
        b.mem_handle, b.mem_offset_bytes, dst, size_bytes);
    return FinalizeCopyResult("MemCopyD2HAsync", "MemCopyD2HAsync failed", cr);
}

Status MemCopyD2DAsync(CUdeviceptr dst, CUdeviceptr src, size_t size_bytes, CUstream) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (dst == 0 || src == 0) {
        return SetError(Status::kInvalidParam, "MemCopyD2DAsync: invalid params");
    }
    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemCopyD2DAsync: failed to init context");
    }
    std::lock_guard<std::mutex> lk(g_mutex);
    CopyBinding dst_b;
    CopyBinding src_b;
    s = ResolveCopyBindingLocked(dst, size_bytes, &dst_b);
    if (s != Status::kSuccess) {
        return s;
    }
    s = ResolveCopyBindingLocked(src, size_bytes, &src_b);
    if (s != Status::kSuccess) {
        return s;
    }
    auto cr = moonbright::pagemold::nvidia::transfer::CopyD2D(
        g_ctx.fd_uvm, g_ctx.fd_ctl, g_ctx.uuid, g_ctx.root,
        dst_b.mem_handle, dst_b.mem_offset_bytes,
        src_b.mem_handle, src_b.mem_offset_bytes, size_bytes);
    return FinalizeCopyResult("MemCopyD2DAsync", "MemCopyD2DAsync failed", cr);
}

Status MemAddressReserveInternal(size_t size_bytes, size_t alignment, CUdeviceptr* out_va,
                                 bool map_dummy_for_cuda_runtime) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (out_va == nullptr || size_bytes == 0 || alignment == 0) {
        return SetError(Status::kInvalidParam, "MemAddressReserve: invalid params");
    }
    if (!IsAligned(size_bytes, alignment)) {
        return SetError(Status::kInvalidParam, "MemAddressReserve: size not aligned");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemAddressReserve: failed to init context");
    }

    CUdeviceptr va = 0;
    bool use_bootstrap_arena = !map_dummy_for_cuda_runtime && BootstrapArenaEnabled();
    if (use_bootstrap_arena) {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (!EnsureBootstrapArenaReady(alignment) ||
            !BootstrapArenaAlloc(size_bytes, alignment, &va)) {
            use_bootstrap_arena = false;
        }
    }
    if (!use_bootstrap_arena) {
        CUresult res = RawCuMemAddressReserve(&va, size_bytes, alignment, 0, 0);
        if (res != CUDA_SUCCESS) {
            LOG_ERROR("cuMemAddressReserve failed: %d", res);
            return SetError(Status::kDriverError, "MemAddressReserve: cuMemAddressReserve failed");
        }
    }

    VaRecord rec;
    rec.base = va;
    rec.size_bytes = size_bytes;
    rec.uses_bootstrap_gpgt = use_bootstrap_arena;

    auto cleanup_reserved_va = [&](bool free_external_range) {
        if (free_external_range) {
            auto hr = moonbright::pagemold::nvidia::hal::free_va_range(
                g_ctx.fd_uvm, static_cast<NvU64>(va), size_bytes);
            if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                LOG_ERROR("free_va_range cleanup failed after reserve");
            }
        }
        if (rec.cuda_dummy_mapped) {
            CUresult unmap_res = RawCuMemUnmap(va, size_bytes);
            if (unmap_res != CUDA_SUCCESS) {
                LOG_ERROR("cuMemUnmap cleanup failed after reserve: %d", unmap_res);
            }
            rec.cuda_dummy_mapped = false;
        }
        if (use_bootstrap_arena) {
            std::lock_guard<std::mutex> lock(g_mutex);
            BootstrapArenaFree(va, size_bytes);
        } else {
            CUresult free_res = RawCuMemAddressFree(va, size_bytes);
            if (free_res != CUDA_SUCCESS) {
                LOG_ERROR("cuMemAddressFree cleanup failed after reserve: %d", free_res);
            }
        }
    };

    if (map_dummy_for_cuda_runtime) {
        if (!g_runtime_compat_notice_emitted) {
            LOG_INFO("MemAddressReserve: using CUDA-runtime-visible dummy mapping for runtime-compatible pointers.");
            g_runtime_compat_notice_emitted = true;
        }

        CUmemGenericAllocationHandle dummy_handle = 0;
        constexpr size_t kDummyMapChunkTargetBytes = 2ULL * 1024ULL * 1024ULL;
        CUdevice device = 0;
        CUresult dev_res = cuCtxGetDevice(&device);
        if (dev_res != CUDA_SUCCESS) {
            LOG_ERROR("cuCtxGetDevice failed: %d", dev_res);
            RawCuMemAddressFree(va, size_bytes);
            return SetError(Status::kDriverError, "MemAddressReserve: cuCtxGetDevice failed");
        }

        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        // Multi-page runtime-compatible dummy mappings only exist to make the
        // VA CUDA-visible until PageMold installs the real device mapping.
        // CUDA pointer checks/copies recognize the placeholder VA, but the
        // placeholder itself does not need VRAM residency. Backing large
        // (>2MB) dummies with device memory doubles physical consumption on
        // training workloads and causes premature OOM, so use host-NUMA
        // backing for the placeholder and let the later PageMold remap switch
        // the VA over to real device-backed pages.
        if (size_bytes > kDummyMapChunkTargetBytes) {
            int host_numa_id = 0;
            CUresult numa_res =
                cuDeviceGetAttribute(&host_numa_id, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, device);
            if (numa_res != CUDA_SUCCESS || host_numa_id < 0) {
                host_numa_id = 0;
            }
            prop.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
            prop.location.id = host_numa_id;
        } else {
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = static_cast<int>(device);
        }

        size_t min_granularity = 0;
        CUresult res = RawCuMemGetAllocationGranularity(&min_granularity, &prop,
                                                        CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        if (res != CUDA_SUCCESS || min_granularity == 0) {
            LOG_ERROR("cuMemGetAllocationGranularity (dummy) failed: %d", res);
            RawCuMemAddressFree(va, size_bytes);
            return SetError(Status::kDriverError,
                            "MemAddressReserve: cuMemGetAllocationGranularity dummy failed");
        }
        if (!IsAligned(size_bytes, min_granularity)) {
            LOG_ERROR("dummy map size not aligned to granularity: size=%zu granularity=%zu",
                      size_bytes, min_granularity);
            RawCuMemAddressFree(va, size_bytes);
            return SetError(Status::kInvalidParam,
                            "MemAddressReserve: size not aligned to CUDA granularity");
        }

        size_t dummy_chunk_size = std::max(kDummyMapChunkTargetBytes, min_granularity);
        dummy_chunk_size = CeilDiv(dummy_chunk_size, min_granularity) * min_granularity;
        // Runtime-compatible multi-page ranges rely on a stable CUDA-visible VA.
        // Repeating the same 2MB dummy handle across a larger VA range causes
        // create_pgt_for_va to fail on some driver stacks, so keep the dummy
        // mapping contiguous for the full reservation.
        const bool use_contiguous_dummy = true;
        dummy_chunk_size = CeilDiv(size_bytes, min_granularity) * min_granularity;

        res = RawCuMemCreate(&dummy_handle, dummy_chunk_size, &prop, 0);
        if (res != CUDA_SUCCESS) {
            LOG_ERROR("cuMemCreate (dummy) failed: %d", res);
            RawCuMemAddressFree(va, size_bytes);
            return SetError(Status::kDriverError, "MemAddressReserve: cuMemCreate dummy failed");
        }

        size_t mapped_bytes = 0;
        for (size_t offset = 0; offset < size_bytes; offset += dummy_chunk_size) {
            size_t map_size = std::min(dummy_chunk_size, size_bytes - offset);
            const size_t map_offset = use_contiguous_dummy ? offset : 0;
            res = RawCuMemMap(va + offset, map_size, map_offset, dummy_handle, 0);
            if (res != CUDA_SUCCESS) {
                LOG_ERROR("cuMemMap (dummy) failed at offset=%zu size=%zu: %d", offset, map_size,
                          res);
                if (mapped_bytes > 0) {
                    CUresult unmap_res = RawCuMemUnmap(va, mapped_bytes);
                    if (unmap_res != CUDA_SUCCESS) {
                        LOG_ERROR("cuMemUnmap (dummy cleanup) failed: %d", unmap_res);
                    }
                }
                RawCuMemRelease(dummy_handle);
                RawCuMemAddressFree(va, size_bytes);
                return SetError(Status::kDriverError, "MemAddressReserve: cuMemMap dummy failed");
            }
            mapped_bytes += map_size;
        }

        if (mapped_bytes != size_bytes) {
            LOG_ERROR("dummy map internal mismatch: mapped=%zu expected=%zu", mapped_bytes,
                      size_bytes);
            if (mapped_bytes > 0) {
                CUresult unmap_res = RawCuMemUnmap(va, mapped_bytes);
                if (unmap_res != CUDA_SUCCESS) {
                    LOG_ERROR("cuMemUnmap (dummy cleanup) failed: %d", unmap_res);
                }
            }
            RawCuMemRelease(dummy_handle);
            RawCuMemAddressFree(va, size_bytes);
            return SetError(Status::kInternalError,
                            "MemAddressReserve: dummy mapped size mismatch");
        }

        CUmemAccessDesc accessDesc = {};
        accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        accessDesc.location.id = static_cast<int>(device);
        accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        res = RawCuMemSetAccess(va, size_bytes, &accessDesc, 1);
        if (res != CUDA_SUCCESS) {
            LOG_ERROR("cuMemSetAccess (dummy) failed: %d", res);
            CUresult unmap_res = RawCuMemUnmap(va, size_bytes);
            if (unmap_res != CUDA_SUCCESS) {
                LOG_ERROR("cuMemUnmap (dummy cleanup) failed: %d", unmap_res);
            }
            RawCuMemRelease(dummy_handle);
            RawCuMemAddressFree(va, size_bytes);
            return SetError(Status::kDriverError, "MemAddressReserve: cuMemSetAccess dummy failed");
        }

        RawCuMemRelease(dummy_handle);
        rec.cuda_dummy_mapped = true;

        auto hr = moonbright::pagemold::nvidia::hal::reserve_va_addr(
            g_ctx.fd_uvm, static_cast<NvU64>(va), size_bytes);
        if (hr == moonbright::pagemold::nvidia::hal::HalResult::ERR_UVM_ADDR_IN_USE) {
            // Try to heal stale range metadata once before in-place reuse.
            auto hru = moonbright::pagemold::nvidia::hal::unmap_va_range(
                g_ctx.fd_uvm, static_cast<NvU64>(va), size_bytes, g_ctx.uuid);
            if (hru != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                LOG_DEBUG("MemAddressReserve: unmap stale external range skipped (hr=%d)",
                          static_cast<int>(hru));
            }
            auto hrf = moonbright::pagemold::nvidia::hal::free_va_range(
                g_ctx.fd_uvm, static_cast<NvU64>(va), size_bytes);
            if (hrf != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                LOG_DEBUG("MemAddressReserve: free stale external range skipped (hr=%d)",
                          static_cast<int>(hrf));
            }
            hr = moonbright::pagemold::nvidia::hal::reserve_va_addr(
                g_ctx.fd_uvm, static_cast<NvU64>(va), size_bytes);
            if (hr == moonbright::pagemold::nvidia::hal::HalResult::ERR_UVM_ADDR_IN_USE) {
                // Common on stacks where CUDA VMM path has already instantiated
                // the external VA metadata for this range.
                LOG_DEBUG("MemAddressReserve: external range already exists, reuse in-place");
            } else if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                return SetError(FromHal(hr), "MemAddressReserve: reserve_va_addr failed");
            }
        } else if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
            // Best-effort self-heal only when reserve itself fails for other reasons.
            auto hru = moonbright::pagemold::nvidia::hal::unmap_va_range(
                g_ctx.fd_uvm, static_cast<NvU64>(va), size_bytes, g_ctx.uuid);
            if (hru != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                LOG_DEBUG("MemAddressReserve: unmap_va_range skipped during heal (hr=%d)",
                          static_cast<int>(hru));
            }
            auto hrf = moonbright::pagemold::nvidia::hal::free_va_range(
                g_ctx.fd_uvm, static_cast<NvU64>(va), size_bytes);
            if (hrf != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                LOG_DEBUG("MemAddressReserve: free_va_range skipped during heal (hr=%d)",
                          static_cast<int>(hrf));
            }
            hr = moonbright::pagemold::nvidia::hal::reserve_va_addr(
                g_ctx.fd_uvm, static_cast<NvU64>(va), size_bytes);
            if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS &&
                hr != moonbright::pagemold::nvidia::hal::HalResult::ERR_UVM_ADDR_IN_USE) {
                return SetError(FromHal(hr), "MemAddressReserve: reserve_va_addr failed");
            }
        }

        rec.external_range_created = true;
    }

    {
        std::lock_guard<std::mutex> lock(g_mutex);
        g_va_records[va] = std::move(rec);
    }

    *out_va = va;
    PM_TRACE("va_reserve", size_bytes, 0.0, 0);
    return Status::kSuccess;
}

Status MemAddressReserve(size_t size_bytes, size_t alignment, CUdeviceptr* out_va) {
    return MemAddressReserveInternal(size_bytes, alignment, out_va,
                                     true);
}

Status MemAddressReserveEx(size_t size_bytes, size_t alignment, bool map_dummy_for_cuda_runtime,
                           CUdeviceptr* out_va) {
    return MemAddressReserveInternal(size_bytes, alignment, out_va,
                                     map_dummy_for_cuda_runtime);
}

Status MemAddressFree(CUdeviceptr va, size_t size_bytes) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (va == 0 || size_bytes == 0) {
        return SetError(Status::kInvalidParam, "MemAddressFree: invalid params");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemAddressFree: failed to init context");
    }

    VaRecord rec_copy;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        auto it = g_va_records.find(va);
        if (it == g_va_records.end() || it->second.size_bytes != size_bytes) {
            return SetError(Status::kInvalidParam, "MemAddressFree: unknown VA");
        }
        rec_copy = it->second;
        g_va_records.erase(it);
    }

    if (rec_copy.external_range_created) {
        // Tear down UVM external range in unmap->free order. Some RM/UVM paths
        // keep internal state after a map, and free without unmap can leave
        // stale bookkeeping that breaks the next run at the same VA.
        auto hr = moonbright::pagemold::nvidia::hal::unmap_va_range(
            g_ctx.fd_uvm, static_cast<NvU64>(va), size_bytes, g_ctx.uuid);
        if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
            LOG_WARN("MemAddressFree: unmap_va_range skipped (hr=%d)",
                     static_cast<int>(hr));
        }
        hr = moonbright::pagemold::nvidia::hal::free_va_range(
            g_ctx.fd_uvm, static_cast<NvU64>(va), size_bytes);
        if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
            LOG_WARN("MemAddressFree: free_va_range skipped (hr=%d)",
                     static_cast<int>(hr));
        }
    }
    if (rec_copy.cuda_dummy_mapped) {
        CUresult unmap_res = RawCuMemUnmap(va, size_bytes);
        if (unmap_res != CUDA_SUCCESS) {
            LOG_ERROR("cuMemUnmap failed: %d", unmap_res);
            return SetError(Status::kDriverError, "MemAddressFree: cuMemUnmap failed");
        }
        rec_copy.cuda_dummy_mapped = false;
    }
    if (rec_copy.gpgt_mapped && !rec_copy.uses_bootstrap_gpgt) {
        if (rec_copy.gpgt_external_range_created) {
            auto hr = moonbright::pagemold::nvidia::hal::unmap_va_range(
                g_ctx.fd_uvm, static_cast<NvU64>(rec_copy.gpgt_va), rec_copy.gpgt_size, g_ctx.uuid);
            if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                LOG_WARN("MemAddressFree: gPGT unmap_va_range skipped (hr=%d)",
                         static_cast<int>(hr));
            }
            hr = moonbright::pagemold::nvidia::hal::free_va_range(
                g_ctx.fd_uvm, static_cast<NvU64>(rec_copy.gpgt_va), rec_copy.gpgt_size);
            if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                LOG_WARN("MemAddressFree: gPGT free_va_range skipped (hr=%d)",
                         static_cast<int>(hr));
            }
        }
        CUresult res = RawCuMemAddressFree(rec_copy.gpgt_va, rec_copy.gpgt_size);
        if (res != CUDA_SUCCESS) {
            LOG_ERROR("cuMemAddressFree gPGT failed: %d", res);
            return SetError(Status::kDriverError, "MemAddressFree: gPGT free failed");
        }
    }

    if (rec_copy.uses_bootstrap_gpgt) {
        std::lock_guard<std::mutex> lock(g_mutex);
        BootstrapArenaFree(va, size_bytes);
    } else {
        CUresult res = RawCuMemAddressFree(va, size_bytes);
        if (res != CUDA_SUCCESS) {
            LOG_ERROR("cuMemAddressFree failed: %d", res);
            return SetError(Status::kDriverError, "MemAddressFree: cuMemAddressFree failed");
        }
    }

    return Status::kSuccess;
}

Status MemPageTableEagerCreate(CUdeviceptr va, size_t size_bytes, size_t page_size) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (va == 0 || size_bytes == 0 || page_size == 0) {
        return Status::kInvalidParam;
    }
    if (!IsAligned(size_bytes, page_size)) {
        return Status::kInvalidParam;
    }
    Status geo = ValidatePageGeometry(page_size);
    if (geo != Status::kSuccess) {
        return geo;
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return s;
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    VaRecord* rec = FindRecord(va, size_bytes);
    if (rec == nullptr) {
        return Status::kInvalidParam;
    }

    rec->page_size = page_size;
    if (!rec->external_range_created) {
        auto hr = moonbright::pagemold::nvidia::hal::reserve_va_addr(
            g_ctx.fd_uvm, static_cast<NvU64>(rec->base), rec->size_bytes);
        if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
            return FromHal(hr);
        }
        rec->external_range_created = true;
    }

    if (!rec->pgt_created) {
        size_t pgt_num = ComputePgtNumForRange(rec->base, rec->size_bytes, page_size);
        rec->pgt_phys.resize(pgt_num);

        auto hr = moonbright::pagemold::nvidia::hal::create_pgt_for_va(
            g_ctx.fd_uvm,
            g_ctx.fd_ctl,
            g_ctx.uuid,
            g_ctx.root,
            1,
            static_cast<NvU64>(rec->base),
            rec->size_bytes,
            0,
            reinterpret_cast<NvU64>(rec->pgt_phys.data()),
            &rec->pgt_aperture,
            static_cast<NvU32>(pgt_num),
            static_cast<NvU32>(page_size));
        if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
            return FromHal(hr);
        }
        Status nst = NormalizePgtPhysVector(&rec->pgt_phys, "MemPageTableEagerCreate");
        if (nst != Status::kSuccess) {
            return nst;
        }
        rec->pgt_created = true;
    }

    return Status::kSuccess;
}

Status MemExportUserPageTable(CUdeviceptr va, size_t size_bytes, const MemHandle& handle,
                              CUdeviceptr* out_gpgt_va, size_t* out_gpgt_map_size) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (va == 0 || size_bytes == 0 || handle.backend_handle == 0 || handle.page_size == 0 ||
        out_gpgt_va == nullptr || out_gpgt_map_size == nullptr) {
        return SetError(Status::kInvalidParam, "MemExportUserPageTable: invalid params");
    }
    Status geo = ValidatePageGeometry(handle.page_size);
    if (geo != Status::kSuccess) {
        return SetError(geo, "MemExportUserPageTable: invalid page geometry");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemExportUserPageTable: failed to init context");
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    VaRecord* rec = FindRecord(va, size_bytes);
    if (rec == nullptr) {
        return SetError(Status::kInvalidParam, "MemExportUserPageTable: unknown VA");
    }
    if (rec->page_size == 0) {
        rec->page_size = handle.page_size;
    }
    if (rec->page_size != handle.page_size) {
        return SetError(Status::kInvalidParam, "MemExportUserPageTable: page size mismatch");
    }

    Status pst = EnsureVaRangeAndPgtLocked(rec, rec->page_size, "MemExportUserPageTable");
    if (pst != Status::kSuccess) {
        return pst;
    }

    Status est = ExportUserPageTableLocked(rec, handle, "MemExportUserPageTable", out_gpgt_map_size);
    if (est != Status::kSuccess) {
        return est;
    }
    *out_gpgt_va = rec->gpgt_va;
    return Status::kSuccess;
}

Status MemCreateWithPTE(size_t size_bytes, size_t page_size, MemHandle* out_handle) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (out_handle == nullptr || size_bytes == 0 || page_size == 0) {
        return SetError(Status::kInvalidParam, "MemCreateWithPTE: invalid params");
    }
    if (!IsAligned(size_bytes, page_size)) {
        return SetError(Status::kInvalidParam, "MemCreateWithPTE: size not aligned");
    }
    Status geo = ValidatePageGeometry(page_size);
    if (geo != Status::kSuccess) {
        return SetError(geo, "MemCreateWithPTE: invalid page geometry");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemCreateWithPTE: failed to init context");
    }

    NvHandle mem = 0;
    auto hr = moonbright::pagemold::nvidia::hal::alloc_video_mem(
        g_ctx.fd_ctl, g_ctx.root, g_ctx.parent, 0, size_bytes, page_size, &mem);
    if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
        return SetError(FromHal(hr), "MemCreateWithPTE: alloc_video_mem failed");
    }

    size_t num_pages = size_bytes / page_size;
    if (page_size == (2ULL * 1024ULL * 1024ULL) &&
        num_pages >= 256 &&
        !AllowLargePfnHandle()) {
        moonbright::pagemold::nvidia::hal::free_object(
            g_ctx.fd_ctl, g_ctx.root, g_ctx.parent, mem);
        return SetError(Status::kInvalidParam,
                        "MemCreateWithPTE: >=256 2MB pages currently unsafe; split handles or set PAGEMOLD_ALLOW_LARGE_PFN_HANDLE=1 for debugging");
    }
    constexpr size_t kMaxPteSize = 16;
    std::vector<uint8_t> pte_bytes(num_pages * kMaxPteSize);
    NvU32 rm_pte_size = 0;
    hr = moonbright::pagemold::nvidia::hal::make_pte_for_pa(
        g_ctx.fd_uvm,
        g_ctx.fd_ctl,
        g_ctx.uuid,
        g_ctx.root,
        1,
        mem,
        size_bytes,
        page_size,
        reinterpret_cast<NvU64>(pte_bytes.data()),
        pte_bytes.size(),
        &rm_pte_size);
    if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
        moonbright::pagemold::nvidia::hal::free_object(
            g_ctx.fd_ctl, g_ctx.root, g_ctx.parent, mem);
        return SetError(FromHal(hr), "MemCreateWithPTE: make_pte_for_pa failed");
    }
    if (rm_pte_size == 0 || (rm_pte_size % sizeof(uint64_t)) != 0 || rm_pte_size > kMaxPteSize) {
        moonbright::pagemold::nvidia::hal::free_object(
            g_ctx.fd_ctl, g_ctx.root, g_ctx.parent, mem);
        return SetError(Status::kInternalError, "MemCreateWithPTE: invalid rm pte_size");
    }
    const size_t entry_qwords = rm_pte_size / sizeof(uint64_t);
    LOG_DEBUG("MemCreateWithPTE: page_size=%zu rm_pte_size=%u entry_qwords=%zu num_pages=%zu",
             page_size, rm_pte_size, entry_qwords, num_pages);
    const size_t total_qwords = num_pages * entry_qwords;
    std::vector<uint64_t> ptes_qwords(total_qwords, 0);
    std::memcpy(ptes_qwords.data(), pte_bytes.data(), num_pages * static_cast<size_t>(rm_pte_size));

    out_handle->size_bytes = size_bytes;
    out_handle->page_size = page_size;
    out_handle->pte_size = rm_pte_size;
    out_handle->pte_flags = 0;
    out_handle->backend_handle = static_cast<uint64_t>(mem);
    out_handle->backing_kind = MemBackingKind::kPayload;
    out_handle->contig_base_pfn = 0;
    out_handle->contig_page_count = 0;
    out_handle->contig_first_qwords[0] = 0;
    out_handle->contig_first_qwords[1] = 0;
    out_handle->contig_stride_qwords[0] = 0;
    out_handle->contig_stride_qwords[1] = 0;
    out_handle->host_pte_qwords = ptes_qwords;
    out_handle->map_payload_qwords = std::move(ptes_qwords);
    return Status::kSuccess;
}

Status MemCreateWithPFN(size_t size_bytes, size_t page_size, MemHandle* out_handle) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (out_handle == nullptr || size_bytes == 0 || page_size == 0) {
        return SetError(Status::kInvalidParam, "MemCreateWithPFN: invalid params");
    }
    if (!IsAligned(size_bytes, page_size)) {
        return SetError(Status::kInvalidParam, "MemCreateWithPFN: size not aligned");
    }
    Status geo = ValidatePageGeometry(page_size);
    if (geo != Status::kSuccess) {
        return SetError(geo, "MemCreateWithPFN: invalid page geometry");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemCreateWithPFN: failed to init context");
    }

    NvHandle mem = 0;
    auto hr = moonbright::pagemold::nvidia::hal::alloc_video_mem(
        g_ctx.fd_ctl, g_ctx.root, g_ctx.parent, 0, size_bytes, page_size, &mem);
    if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
        return SetError(FromHal(hr), "MemCreateWithPFN: alloc_video_mem failed");
    }

    size_t num_pages = size_bytes / page_size;
    if (page_size == (2ULL * 1024ULL * 1024ULL) &&
        num_pages >= 256 &&
        !AllowLargePfnHandle()) {
        moonbright::pagemold::nvidia::hal::free_object(
            g_ctx.fd_ctl, g_ctx.root, g_ctx.parent, mem);
        return SetError(Status::kInvalidParam,
                        "MemCreateWithPFN: >=256 2MB pages currently unsafe; split handles or set PAGEMOLD_ALLOW_LARGE_PFN_HANDLE=1 for debugging");
    }

    std::vector<uint64_t> pfns(num_pages);
    NvU32 rm_pte_size = 0;
    NvU32 page_shift = 0;
    NvU64 pte_flags = 0;
    hr = moonbright::pagemold::nvidia::hal::get_pfn_of_handle(
        g_ctx.fd_uvm,
        g_ctx.fd_ctl,
        g_ctx.uuid,
        g_ctx.root,
        1,
        mem,
        size_bytes,
        page_size,
        reinterpret_cast<NvU64>(pfns.data()),
        pfns.size() * sizeof(uint64_t),
        &rm_pte_size,
        &page_shift,
        &pte_flags);
    if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
        moonbright::pagemold::nvidia::hal::free_object(
            g_ctx.fd_ctl, g_ctx.root, g_ctx.parent, mem);
        return SetError(FromHal(hr), "MemCreateWithPFN: get_pfn_of_handle failed");
    }
    LOG_DEBUG("MemCreateWithPFN: page_size=%zu page_shift=%u pte_flags=0x%llx rm_pte_size=%u num_pages=%zu pfn[0]=0x%llx",
             page_size, page_shift, static_cast<unsigned long long>(pte_flags),
             rm_pte_size, num_pages,
             static_cast<unsigned long long>(pfns[0]));

    out_handle->size_bytes = size_bytes;
    out_handle->page_size = page_size;
    out_handle->pte_size = rm_pte_size;
    out_handle->pte_flags = pte_flags;
    out_handle->backend_handle = static_cast<uint64_t>(mem);
    out_handle->backing_kind = MemBackingKind::kPfn;
    out_handle->contig_base_pfn = 0;
    out_handle->contig_page_count = 0;
    out_handle->contig_first_qwords[0] = 0;
    out_handle->contig_first_qwords[1] = 0;
    out_handle->contig_stride_qwords[0] = 0;
    out_handle->contig_stride_qwords[1] = 0;
    out_handle->host_pte_qwords.clear();
    out_handle->map_payload_qwords = std::move(pfns);
    return Status::kSuccess;
}

Status MemCreateContig(size_t size_bytes, size_t page_size, MemHandle* out_handle) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (out_handle == nullptr || size_bytes == 0 || page_size == 0) {
        return SetError(Status::kInvalidParam, "MemCreateContig: invalid params");
    }
    if (!IsAligned(size_bytes, page_size)) {
        return SetError(Status::kInvalidParam, "MemCreateContig: size not aligned");
    }
    Status geo = ValidatePageGeometry(page_size);
    if (geo != Status::kSuccess) {
        return SetError(geo, "MemCreateContig: invalid page geometry");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemCreateContig: failed to init context");
    }

    NvHandle mem = 0;
    auto hr = moonbright::pagemold::nvidia::hal::alloc_video_mem(
        g_ctx.fd_ctl, g_ctx.root, g_ctx.parent, 0, size_bytes, page_size, &mem);
    if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
        return SetError(FromHal(hr), "MemCreateContig: alloc_video_mem failed");
    }

    NvU64 base_pfn = 0;
    NvU64 page_count = 0;
    NvU32 pte_size = 0;
    NvU64 first_qwords[2] = {0, 0};
    NvU64 stride_qwords[2] = {0, 0};
    hr = moonbright::pagemold::nvidia::hal::get_contig_run_of_handle(
        g_ctx.fd_uvm, g_ctx.fd_ctl, g_ctx.uuid, g_ctx.root, mem, size_bytes, page_size,
        &base_pfn, &page_count, &pte_size, first_qwords, stride_qwords);
    if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
        moonbright::pagemold::nvidia::hal::free_object(
            g_ctx.fd_ctl, g_ctx.root, g_ctx.parent, mem);
        return SetError(FromHal(hr), "MemCreateContig: get_contig_run_of_handle failed");
    }

    out_handle->size_bytes = size_bytes;
    out_handle->page_size = page_size;
    out_handle->pte_size = pte_size;
    out_handle->backend_handle = static_cast<uint64_t>(mem);
    out_handle->backing_kind = MemBackingKind::kContigRun;
    out_handle->contig_base_pfn = static_cast<uint64_t>(base_pfn);
    out_handle->contig_page_count = static_cast<size_t>(page_count);
    out_handle->contig_first_qwords[0] = first_qwords[0];
    out_handle->contig_first_qwords[1] = first_qwords[1];
    out_handle->contig_stride_qwords[0] = stride_qwords[0];
    out_handle->contig_stride_qwords[1] = stride_qwords[1];
    out_handle->map_payload_qwords.clear();
    out_handle->host_pte_qwords.clear();
    return Status::kSuccess;
}

Status MemRelease(MemHandle* handle) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (handle == nullptr) {
        return SetError(Status::kInvalidParam, "MemRelease: invalid handle");
    }
    if (handle->backend_handle == 0) {
        handle->map_payload_qwords.clear();
        handle->host_pte_qwords.clear();
        handle->size_bytes = 0;
        handle->page_size = 0;
        handle->pte_size = 0;
        handle->pte_flags = 0;
        handle->contig_base_pfn = 0;
        handle->contig_first_qwords[0] = 0;
        handle->contig_first_qwords[1] = 0;
        handle->contig_stride_qwords[0] = 0;
        handle->contig_stride_qwords[1] = 0;
        return Status::kSuccess;
    }
    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemRelease: failed to init context");
    }
    if (handle->backend_handle != 0) {
        auto hr = moonbright::pagemold::nvidia::hal::free_object(
            g_ctx.fd_ctl, g_ctx.root, g_ctx.parent,
            static_cast<NvHandle>(handle->backend_handle));
        if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
            return SetError(FromHal(hr), "MemRelease: free_object failed");
        }
    }
    handle->map_payload_qwords.clear();
    handle->host_pte_qwords.clear();
    handle->size_bytes = 0;
    handle->page_size = 0;
    handle->pte_size = 0;
    handle->pte_flags = 0;
    handle->backend_handle = 0;
    handle->contig_base_pfn = 0;
    handle->contig_page_count = 0;
    handle->contig_first_qwords[0] = 0;
    handle->contig_first_qwords[1] = 0;
    handle->contig_stride_qwords[0] = 0;
    handle->contig_stride_qwords[1] = 0;
    return Status::kSuccess;
}

Status MemHandleClone(const MemHandle& src, MemHandle* dst) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (dst == nullptr) {
        return SetError(Status::kInvalidParam, "MemHandleClone: invalid dst");
    }
    dst->size_bytes = src.size_bytes;
    dst->page_size = src.page_size;
    dst->pte_size = src.pte_size;
    dst->pte_flags = src.pte_flags;
    dst->backend_handle = src.backend_handle;
    dst->backing_kind = src.backing_kind;
    dst->contig_base_pfn = src.contig_base_pfn;
    dst->contig_page_count = src.contig_page_count;
    dst->contig_first_qwords[0] = src.contig_first_qwords[0];
    dst->contig_first_qwords[1] = src.contig_first_qwords[1];
    dst->contig_stride_qwords[0] = src.contig_stride_qwords[0];
    dst->contig_stride_qwords[1] = src.contig_stride_qwords[1];
    dst->map_payload_qwords = src.map_payload_qwords;
    dst->host_pte_qwords = src.host_pte_qwords;
    return Status::kSuccess;
}

// =========================
// OSDI/user-PGT mapping path
// =========================
Status MemMapAsync(CUdeviceptr va, size_t size_bytes, const MemHandle& handle,
                   size_t handle_offset_pages, CUstream stream,
                   const MemMapOptions& options) {
    return MemMapPtePopAsync(va, size_bytes, handle, handle_offset_pages, stream, options);
}

static Status MemMapPtePopFromPfn(CUdeviceptr va, size_t size_bytes, const MemHandle& handle,
                                  size_t handle_offset_pages, const MemMapOptions& options) {
    UMD_API_ENTRY(__func__);
    g_last_map_profile = MapProfileInfo{};
    if (va == 0 || size_bytes == 0 || handle.page_size == 0) {
        return SetError(Status::kInvalidParam, "MemMapPtePopFromPfn: invalid params");
    }
    if (handle.backing_kind != MemBackingKind::kPfn) {
        return SetError(Status::kInvalidParam, "MemMapPtePopFromPfn: handle is not kPfn");
    }
    if (!IsAligned(size_bytes, handle.page_size)) {
        return SetError(Status::kInvalidParam, "MemMapPtePopFromPfn: size not aligned");
    }
    Status geo = ValidatePageGeometry(handle.page_size);
    if (geo != Status::kSuccess) {
        return SetError(geo, "MemMapPtePopFromPfn: invalid page geometry");
    }
    if (handle.backend_handle == 0) {
        return SetError(Status::kInvalidParam, "MemMapPtePopFromPfn: invalid handle");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemMapPtePopFromPfn: failed to init context");
    }
    namespace allocator = moonbright::pagemold::core::allocator;
    allocator::ScopedTimer map_ptepop_timer;

    size_t handle_pages = handle.size_bytes / handle.page_size;
    size_t map_pages = size_bytes / handle.page_size;
    if (handle_offset_pages + map_pages > handle_pages) {
        return SetError(Status::kInvalidParam, "MemMapPtePopFromPfn: handle offset out of range");
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    VaRecord* rec = FindRecord(va, size_bytes);
    if (rec == nullptr) {
        return SetError(Status::kInvalidParam, "MemMapPtePopFromPfn: unknown VA");
    }
    auto* span = FindMappedSpanLocked(rec, va, size_bytes);
    if (span != nullptr) {
        if (!options.allow_overwrite || span->va != va ||
            span->size_bytes != size_bytes) {
            return SetError(Status::kInvalidParam,
                            "MemMapPtePopFromPfn: overwrite not allowed");
        }
        rec->mapped_spans.erase(va);
    } else if (HasOverlappingMappedSpanLocked(rec, va, size_bytes)) {
        return SetError(Status::kInvalidParam,
                        "MemMapPtePopFromPfn: overwrite not allowed");
    }
    if (rec->page_size == 0) {
        rec->page_size = handle.page_size;
    }
    if (rec->page_size != handle.page_size) {
        return SetError(Status::kInvalidParam, "MemMapPtePopFromPfn: page size mismatch");
    }

    const auto ensure_t0 = std::chrono::steady_clock::now();
    Status pst = EnsureVaRangeAndPgtLocked(rec, rec->page_size, "MemMapPtePopFromPfn");
    const auto ensure_t1 = std::chrono::steady_clock::now();
    if (pst != Status::kSuccess) {
        return pst;
    }

    const auto export_t0 = std::chrono::steady_clock::now();
    Status est = ExportUserPageTableLocked(rec, handle, "MemMapPtePopFromPfn", nullptr);
    const auto export_t1 = std::chrono::steady_clock::now();
    if (est != Status::kSuccess) {
        return est;
    }

    if (handle.map_payload_qwords.empty()) {
        return SetError(Status::kInvalidParam, "MemMapPtePopFromPfn: missing PFN payload");
    }
    if (handle.map_payload_qwords.size() < handle_offset_pages + map_pages) {
        return SetError(Status::kInvalidParam, "MemMapPtePopFromPfn: PFN payload too small");
    }

    size_t pte_size = handle.pte_size ? handle.pte_size : sizeof(uint64_t);
    size_t start_va_idx = 0;
    const CUdeviceptr index_base = rec->uses_bootstrap_gpgt ? g_ctx.bootstrap_arena_base : rec->base;
    if (!ComputeLeafWriteStartIndex(index_base, va, handle.page_size, pte_size, &start_va_idx)) {
        return SetError(Status::kInvalidParam, "MemMapPtePopFromPfn: failed to compute leaf start index");
    }

    const uint32_t page_shift = moonbright::pagemold::custom::PageShiftFromSize(handle.page_size);
    const uint64_t pte_flags = handle.pte_flags;
    const uint64_t* pfns_slice = handle.map_payload_qwords.data() + handle_offset_pages;

    LOG_DEBUG("MemMapPtePopFromPfn begin: va=0x%llx size=%zu map_pages=%zu start_idx=%zu gpgt_va=0x%llx page_shift=%u flags=0x%llx pfn[0]=0x%llx",
              static_cast<unsigned long long>(va),
              size_bytes,
              map_pages,
              start_va_idx,
              static_cast<unsigned long long>(rec->gpgt_va),
              page_shift,
              static_cast<unsigned long long>(pte_flags),
              static_cast<unsigned long long>(pfns_slice[0]));

    const auto scratch_t0 = std::chrono::steady_clock::now();
    CUdeviceptr d_pfns = 0;
    Status s_scratch = AcquireScratchDwords(map_pages * sizeof(uint64_t), &d_pfns);
    const auto scratch_t1 = std::chrono::steady_clock::now();
    if (s_scratch != Status::kSuccess) {
        return s_scratch;
    }

    const bool profile_event = PteProfileEventEnabled();
    cudaEvent_t ev_start = nullptr;
    cudaEvent_t ev_stop = nullptr;
    bool ev_ok = false;
    if (profile_event) {
        if (cudaEventCreate(&ev_start) == cudaSuccess &&
            cudaEventCreate(&ev_stop) == cudaSuccess &&
            cudaEventRecord(ev_start, 0) == cudaSuccess) {
            ev_ok = true;
        } else {
            if (ev_start) { (void)cudaEventDestroy(ev_start); ev_start = nullptr; }
            if (ev_stop) { (void)cudaEventDestroy(ev_stop); ev_stop = nullptr; }
        }
    }

    const auto gen_t0 = std::chrono::steady_clock::now();
    CUresult dres = cuMemcpyHtoDAsync(d_pfns, pfns_slice, map_pages * sizeof(uint64_t), 0);
    const auto gen_t1 = std::chrono::steady_clock::now();
    if (dres != CUDA_SUCCESS) {
        LOG_ERROR("cuMemcpyHtoDAsync d_pfns failed: %d", dres);
        return SetError(Status::kDriverError, "MemMapPtePopFromPfn: cuMemcpyHtoDAsync failed");
    }

    cudaError_t stale = cudaGetLastError();
    if (stale != cudaSuccess) {
        LOG_DEBUG("MemMapPtePopFromPfn: cleared stale cuda error before pte_pop: %s",
                  cudaGetErrorString(stale));
    }
    cudaError_t kerr = moonbright::pagemold::custom::pte_pop(
        reinterpret_cast<uint64_t*>(rec->gpgt_va),
        reinterpret_cast<uint64_t*>(d_pfns),
        start_va_idx, map_pages, page_shift, pte_flags, 0);
    const auto gen_t2 = std::chrono::steady_clock::now();
    if (kerr != cudaSuccess) {
        LOG_ERROR("pte_pop launch failed: %s (gpgt=0x%llx d_pfns=0x%llx start_idx=%zu pages=%zu shift=%u flags=0x%llx)",
                  cudaGetErrorString(kerr),
                  static_cast<unsigned long long>(rec->gpgt_va),
                  static_cast<unsigned long long>(d_pfns),
                  start_va_idx, map_pages, page_shift,
                  static_cast<unsigned long long>(pte_flags));
        return SetError(Status::kDriverError, "MemMapPtePopFromPfn: pte_pop launch failed");
    }
    if (ev_ok) {
        if (cudaEventRecord(ev_stop, 0) != cudaSuccess) {
            ev_ok = false;
        }
    }

    const bool need_flush =
        options.do_tlb_flush && (rec->mapped || rec->cuda_dummy_mapped);
    const bool use_cross_engine_flush =
        need_flush && !MemIsRuntimeCompatibleContext();
    auto gen_t3 = gen_t2;
    if (!use_cross_engine_flush) {
        dres = cuStreamSynchronize(0);
        gen_t3 = std::chrono::steady_clock::now();
        if (dres != CUDA_SUCCESS) {
            LOG_ERROR("cuStreamSynchronize failed: %d", dres);
            return SetError(Status::kDriverError, "MemMapPtePopFromPfn: cuStreamSynchronize failed");
        }
    }

    if (need_flush) {
        LOG_DEBUG("MemMapPtePopFromPfn tlb_flush: base=0x%llx size=%zu page_size=%zu",
                  static_cast<unsigned long long>(va), size_bytes, handle.page_size);
        if (use_cross_engine_flush) {
            Status sem_status = EnsureCrossSem();
            if (sem_status != Status::kSuccess) {
                return SetError(sem_status, "MemMapPtePopFromPfn: EnsureCrossSem failed");
            }
            uint32_t signal_value = ++g_ctx.cross_sem_counter;
            cudaError_t werr = custom::write_value32(reinterpret_cast<uint32_t*>(g_ctx.cross_sem_user_va),
                                                  signal_value,
                                                  reinterpret_cast<cudaStream_t>(0));
            if (werr != cudaSuccess) {
                LOG_ERROR("write_value32 failed: %s", cudaGetErrorString(werr));
                return SetError(Status::kDriverError, "MemMapPtePopFromPfn: write_value32 failed");
            }
            auto hr = moonbright::pagemold::nvidia::hal::tlb_flush_v2(
                g_ctx.fd_uvm, g_ctx.uuid, 1, static_cast<NvU64>(va), size_bytes, 0,
                static_cast<NvU64>(handle.page_size),
                g_ctx.cross_sem_uvm_va, signal_value);
            if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                return SetError(FromHal(hr), "MemMapPtePopFromPfn: tlb_flush failed");
            }
        } else {
            auto hr = moonbright::pagemold::nvidia::hal::tlb_flush(
                g_ctx.fd_uvm, g_ctx.uuid, 1, static_cast<NvU64>(va), size_bytes, 0,
                static_cast<NvU64>(handle.page_size));
            if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                return SetError(FromHal(hr), "MemMapPtePopFromPfn: tlb_flush failed");
            }
        }
    }
    const auto gen_t4 = std::chrono::steady_clock::now();

    g_last_map_profile.valid = true;
    g_last_map_profile.host_total_us =
        std::chrono::duration<double, std::micro>(gen_t4 - gen_t0).count();
    g_last_map_profile.host_launch_us =
        std::chrono::duration<double, std::micro>(gen_t2 - gen_t1).count();
    g_last_map_profile.host_sync_us =
        std::chrono::duration<double, std::micro>(gen_t3 - gen_t2).count();
    g_last_map_profile.used_dedicated_stream = false;
    g_last_map_profile.do_tlb_flush = need_flush;
    g_last_map_profile.gpu_kernel_us = -1.0;
    if (ev_ok && ev_start && ev_stop) {
        float gpu_ms = -1.0f;
        (void)cudaEventElapsedTime(&gpu_ms, ev_start, ev_stop);
        g_last_map_profile.gpu_kernel_us = gpu_ms >= 0.0f ? (gpu_ms * 1000.0f) : -1.0;
    }
    if (ev_start) { (void)cudaEventDestroy(ev_start); }
    if (ev_stop) { (void)cudaEventDestroy(ev_stop); }

    RecordMappedSpanLocked(rec, va, size_bytes, handle.backend_handle,
                           handle_offset_pages * handle.page_size, pte_size);
    g_last_map_profile.ensure_range_us =
        std::chrono::duration<double, std::micro>(ensure_t1 - ensure_t0).count();
    g_last_map_profile.export_pgt_us =
        std::chrono::duration<double, std::micro>(export_t1 - export_t0).count();
    g_last_map_profile.scratch_us =
        std::chrono::duration<double, std::micro>(scratch_t1 - scratch_t0).count();
    g_last_map_profile.payload_h2d_us =
        std::chrono::duration<double, std::micro>(gen_t1 - gen_t0).count();
    g_last_map_profile.tlb_flush_us = need_flush
        ? std::chrono::duration<double, std::micro>(gen_t4 - gen_t3).count()
        : 0.0;
    g_last_map_profile.map_pages = map_pages;
    g_last_map_profile.entry_qwords = 1;
    g_last_map_profile.contig_path = false;
    PM_TRACE("map_ptepop_pfn", size_bytes, map_ptepop_timer.ElapsedUs(), need_flush ? 1 : 0);
    return Status::kSuccess;
}

Status MemMapPtePop(CUdeviceptr va, size_t size_bytes, const MemHandle& handle,
                    size_t handle_offset_pages, const MemMapOptions& options) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    g_last_map_profile = MapProfileInfo{};
    if (handle.backing_kind == MemBackingKind::kContigRun) {
        return MemMapPtePopContig(va, size_bytes, handle, handle_offset_pages, options);
    }
    if (handle.backing_kind == MemBackingKind::kPfn) {
        return MemMapPtePopFromPfn(va, size_bytes, handle, handle_offset_pages, options);
    }
    if (va == 0 || size_bytes == 0 || handle.page_size == 0) {
        return SetError(Status::kInvalidParam, "MemMapPtePop: invalid params");
    }
    if (!IsAligned(size_bytes, handle.page_size)) {
        return SetError(Status::kInvalidParam, "MemMapPtePop: size not aligned");
    }
    Status geo = ValidatePageGeometry(handle.page_size);
    if (geo != Status::kSuccess) {
        return SetError(geo, "MemMapPtePop: invalid page geometry");
    }
    if (handle.backend_handle == 0) {
        return SetError(Status::kInvalidParam, "MemMapPtePop: invalid handle");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemMapPtePop: failed to init context");
    }
    namespace allocator = moonbright::pagemold::core::allocator;
    allocator::ScopedTimer map_ptepop_timer;

    size_t handle_pages = handle.size_bytes / handle.page_size;
    size_t map_pages = size_bytes / handle.page_size;
    if (handle_offset_pages + map_pages > handle_pages) {
        return SetError(Status::kInvalidParam, "MemMapPtePop: handle offset out of range");
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    VaRecord* rec = FindRecord(va, size_bytes);
    if (rec == nullptr) {
        return SetError(Status::kInvalidParam, "MemMapPtePop: unknown VA");
    }
    auto* span = FindMappedSpanLocked(rec, va, size_bytes);
    if (span != nullptr) {
        if (!options.allow_overwrite || span->va != va ||
            span->size_bytes != size_bytes) {
            return SetError(Status::kInvalidParam,
                            "MemMapPtePop: overwrite not allowed");
        }
        rec->mapped_spans.erase(va);
    } else if (HasOverlappingMappedSpanLocked(rec, va, size_bytes)) {
        return SetError(Status::kInvalidParam,
                        "MemMapPtePop: overwrite not allowed");
    }
    if (rec->page_size == 0) {
        rec->page_size = handle.page_size;
    }
    if (rec->page_size != handle.page_size) {
        return SetError(Status::kInvalidParam, "MemMapPtePop: page size mismatch");
    }

    const auto ensure_t0 = std::chrono::steady_clock::now();
    Status pst = EnsureVaRangeAndPgtLocked(rec, rec->page_size, "MemMapPtePop");
    const auto ensure_t1 = std::chrono::steady_clock::now();
    if (pst != Status::kSuccess) {
        return pst;
    }

    const auto export_t0 = std::chrono::steady_clock::now();
    Status est = ExportUserPageTableLocked(rec, handle, "MemMapPtePop", nullptr);
    const auto export_t1 = std::chrono::steady_clock::now();
    if (est != Status::kSuccess) {
        return est;
    }

    const uint64_t* pfns_src = nullptr;
    size_t pte_size = handle.pte_size ? handle.pte_size : sizeof(uint64_t);
    if ((pte_size % sizeof(uint64_t)) != 0) {
        return SetError(Status::kInvalidParam, "MemMapPtePop: invalid pte_size");
    }
    if ((pte_size % sizeof(uint64_t)) != 0 || pte_size == 0) {
        return SetError(Status::kInvalidParam, "MemUnmap: invalid pte_size");
    }
    const size_t entry_qwords = pte_size / sizeof(uint64_t);
    if (!handle.map_payload_qwords.empty()) {
        pfns_src = handle.map_payload_qwords.data();
    } else {
        return SetError(Status::kInvalidParam, "MemMapPtePop: missing PFNs");
    }

    // Source payload is RM-built PTE entries (see MemCreateWithPTE), so
    // pte_fill copies values as-is to gPGT.
    size_t start_va_idx = 0;
    const CUdeviceptr index_base = rec->uses_bootstrap_gpgt ? g_ctx.bootstrap_arena_base : rec->base;
    if (!ComputeLeafWriteStartIndex(index_base, va, handle.page_size, pte_size, &start_va_idx)) {
        return SetError(Status::kInvalidParam, "MemMapPtePop: failed to compute leaf start index");
    }
    const size_t pte_offset_qwords = handle_offset_pages * entry_qwords;
    const size_t pte_count_qwords = map_pages * entry_qwords;
    const size_t gpgt_map_bytes = rec->uses_bootstrap_gpgt ? g_ctx.bootstrap_gpgt_map_size
                                                           : (rec->pgt_phys.size() * 4096ULL);
    const size_t write_offset_bytes = start_va_idx * pte_size;
    const size_t write_size_bytes = map_pages * pte_size;
    CUdeviceptr dst_entry_ptr = static_cast<CUdeviceptr>(rec->gpgt_va + write_offset_bytes);
    if (write_offset_bytes + write_size_bytes > gpgt_map_bytes) {
        return SetError(Status::kInvalidParam, "MemMapPtePop: leaf write exceeds exported gPGT map");
    }
    if (handle.map_payload_qwords.size() < pte_offset_qwords + pte_count_qwords) {
        return SetError(Status::kInvalidParam, "MemMapPtePop: pte payload too small");
    }
    const uint64_t* pfns_slice = pfns_src + pte_offset_qwords;
    if (entry_qwords >= 1) {
        unsigned long long q0 = static_cast<unsigned long long>(pfns_slice[0]);
        unsigned long long q1 = (entry_qwords >= 2) ? static_cast<unsigned long long>(pfns_slice[1]) : 0ULL;
        LOG_DEBUG("MemMapPtePop payload first entry: q0=0x%llx q1=0x%llx entry_qwords=%zu pte_size=%zu",
                  q0, q1, entry_qwords, pte_size);
    }
    LOG_DEBUG("MemMapPtePop begin: va=0x%llx size=%zu map_pages=%zu start_idx=%zu gpgt_va=0x%llx flush=%d",
              static_cast<unsigned long long>(va),
              size_bytes,
              map_pages,
              start_va_idx,
              static_cast<unsigned long long>(rec->gpgt_va),
              options.do_tlb_flush ? 1 : 0);

    const bool profile = PteProfileEnabled();
    auto prof_t0 = std::chrono::steady_clock::time_point{};
    auto prof_t1 = std::chrono::steady_clock::time_point{};
    auto prof_t2 = std::chrono::steady_clock::time_point{};
    auto prof_t3 = std::chrono::steady_clock::time_point{};

    const auto scratch_t0 = std::chrono::steady_clock::now();
    CUdeviceptr d_pfns = 0;
    Status s_scratch = AcquireScratchDwords(pte_count_qwords * sizeof(uint64_t), &d_pfns);
    const auto scratch_t1 = std::chrono::steady_clock::now();
    if (s_scratch != Status::kSuccess) {
        return s_scratch;
    }
    const bool profile_event_general = PteProfileEventEnabled();
    cudaEvent_t ev_start_general = nullptr;
    cudaEvent_t ev_stop_general = nullptr;
    bool ev_general_ok = false;
    if (profile_event_general) {
        if (cudaEventCreate(&ev_start_general) == cudaSuccess &&
            cudaEventCreate(&ev_stop_general) == cudaSuccess &&
            cudaEventRecord(ev_start_general, 0) == cudaSuccess) {
            ev_general_ok = true;
        } else {
            if (ev_start_general) {
                (void)cudaEventDestroy(ev_start_general);
                ev_start_general = nullptr;
            }
            if (ev_stop_general) {
                (void)cudaEventDestroy(ev_stop_general);
                ev_stop_general = nullptr;
            }
        }
    }
    CUresult dres = CUDA_SUCCESS;
    if (profile) {
        prof_t0 = std::chrono::steady_clock::now();
    }
    const auto gen_t0 = std::chrono::steady_clock::now();
    dres = cuMemcpyHtoDAsync(d_pfns, pfns_slice, pte_count_qwords * sizeof(uint64_t), 0);
    if (profile) {
        prof_t1 = std::chrono::steady_clock::now();
    }
    const auto gen_t1 = std::chrono::steady_clock::now();
    if (dres != CUDA_SUCCESS) {
        LOG_ERROR("cuMemcpyHtoDAsync d_pfns failed: %d", dres);
        return SetError(Status::kDriverError, "MemMapPtePop: cuMemcpyHtoDAsync failed");
    }

    cudaError_t stale = cudaGetLastError();
    if (stale != cudaSuccess) {
        LOG_DEBUG("MemMapPtePop: cleared stale cuda error before pte_pop: %s",
                  cudaGetErrorString(stale));
    }
    cudaError_t kerr = moonbright::pagemold::custom::pte_fill(
        reinterpret_cast<uint64_t*>(rec->gpgt_va), reinterpret_cast<uint64_t*>(d_pfns), start_va_idx,
        map_pages, 0, static_cast<uint32_t>(entry_qwords));
    if (profile) {
        prof_t2 = std::chrono::steady_clock::now();
    }
    const auto gen_t2 = std::chrono::steady_clock::now();
    if (kerr != cudaSuccess) {
        LOG_ERROR("pte_pop launch failed: %s (gpgt=0x%llx d_pfns=0x%llx start_idx=%zu pages=%zu entry_qwords=%zu)",
                  cudaGetErrorString(kerr),
                  static_cast<unsigned long long>(rec->gpgt_va),
                  static_cast<unsigned long long>(d_pfns),
                  start_va_idx,
                  map_pages,
                  entry_qwords);
        return SetError(Status::kDriverError, "MemMapPtePop: pte_pop launch failed");
    }
    if (ev_general_ok) {
        if (cudaEventRecord(ev_stop_general, 0) != cudaSuccess) {
            ev_general_ok = false;
        }
    }
    // Fresh VA (first map) needs no TLB flush — no stale entry can exist.
    const bool need_flush =
        options.do_tlb_flush && (rec->mapped || rec->cuda_dummy_mapped);
    const bool use_cross_engine_flush =
        need_flush && !MemIsRuntimeCompatibleContext();
    std::chrono::steady_clock::time_point gen_t3 = gen_t2;
    if (profile) {
        prof_t3 = prof_t2;
    }
    if (!use_cross_engine_flush) {
        dres = cuStreamSynchronize(0);
        if (profile) {
            prof_t3 = std::chrono::steady_clock::now();
        }
        gen_t3 = std::chrono::steady_clock::now();
        if (dres != CUDA_SUCCESS) {
            LOG_ERROR("cuStreamSynchronize failed: %d (base=0x%llx va=0x%llx start_idx=%zu map_pages=%zu pte_size=%zu gpgt_map=%zu)",
                      dres,
                      static_cast<unsigned long long>(rec->base),
                      static_cast<unsigned long long>(va),
                      start_va_idx,
                      map_pages,
                      pte_size,
                      gpgt_map_bytes);
            return SetError(Status::kDriverError, "MemMapPtePop: cuStreamSynchronize failed");
        }
    }

    if (DebugReadbackEnabled()) {
        std::vector<uint64_t> written(entry_qwords, 0);
        CUdeviceptr dst_entry_ptr_dbg = static_cast<CUdeviceptr>(rec->gpgt_va + start_va_idx * pte_size);
        CUresult rd = cuMemcpyDtoH(written.data(), dst_entry_ptr_dbg, pte_size);
        if (rd == CUDA_SUCCESS) {
            unsigned long long q0 = static_cast<unsigned long long>(written[0]);
            unsigned long long q1 = (entry_qwords >= 2) ? static_cast<unsigned long long>(written[1]) : 0ULL;
            LOG_DEBUG("MemMapPtePop written first entry: q0=0x%llx q1=0x%llx", q0, q1);
        } else {
            LOG_DEBUG("MemMapPtePop debug readback failed: %d", rd);
        }
    }

    if (need_flush) {
        LOG_DEBUG("MemMapPtePop tlb_flush: base=0x%llx size=%zu page_size=%zu",
                  static_cast<unsigned long long>(va),
                  size_bytes,
                  handle.page_size);
        if (use_cross_engine_flush) {
            Status sem_status = EnsureCrossSem();
            if (sem_status != Status::kSuccess) {
                return SetError(sem_status, "MemMapPtePop: EnsureCrossSem failed");
            }
            uint32_t signal_value = ++g_ctx.cross_sem_counter;
            cudaError_t werr = custom::write_value32(reinterpret_cast<uint32_t*>(g_ctx.cross_sem_user_va),
                                                  signal_value,
                                                  reinterpret_cast<cudaStream_t>(0));
            if (werr != cudaSuccess) {
                LOG_ERROR("write_value32 failed: %s", cudaGetErrorString(werr));
                return SetError(Status::kDriverError, "MemMapPtePop: write_value32 failed");
            }
            auto hr = moonbright::pagemold::nvidia::hal::tlb_flush_v2(
                g_ctx.fd_uvm, g_ctx.uuid, 1, static_cast<NvU64>(va), size_bytes, 0,
                static_cast<NvU64>(handle.page_size),
                g_ctx.cross_sem_uvm_va,
                signal_value);
            if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                return SetError(FromHal(hr), "MemMapPtePop: tlb_flush failed");
            }
        } else {
            auto hr = moonbright::pagemold::nvidia::hal::tlb_flush(
                g_ctx.fd_uvm, g_ctx.uuid, 1, static_cast<NvU64>(va), size_bytes, 0,
                static_cast<NvU64>(handle.page_size));
            if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                return SetError(FromHal(hr), "MemMapPtePop: tlb_flush failed");
            }
        }
    }
    const auto gen_t4 = std::chrono::steady_clock::now();

    g_last_map_profile.valid = true;
    g_last_map_profile.host_total_us =
        std::chrono::duration<double, std::micro>(gen_t4 - gen_t0).count();
    g_last_map_profile.host_launch_us =
        std::chrono::duration<double, std::micro>(gen_t2 - gen_t1).count();
    g_last_map_profile.host_sync_us =
        std::chrono::duration<double, std::micro>(gen_t3 - gen_t2).count();
    g_last_map_profile.used_dedicated_stream = false;
    g_last_map_profile.do_tlb_flush = need_flush;
    g_last_map_profile.gpu_kernel_us = -1.0;
    if (ev_general_ok && ev_start_general && ev_stop_general) {
        float gpu_ms = -1.0f;
        (void)cudaEventElapsedTime(&gpu_ms, ev_start_general, ev_stop_general);
        g_last_map_profile.gpu_kernel_us = gpu_ms >= 0.0f ? (gpu_ms * 1000.0f) : -1.0;
    }
    if (ev_start_general) {
        (void)cudaEventDestroy(ev_start_general);
    }
    if (ev_stop_general) {
        (void)cudaEventDestroy(ev_stop_general);
    }

    if (profile) {
        const double h2d_us = std::chrono::duration<double, std::micro>(prof_t1 - prof_t0).count();
        const double launch_us = std::chrono::duration<double, std::micro>(prof_t2 - prof_t1).count();
        const double sync_us = std::chrono::duration<double, std::micro>(prof_t3 - prof_t2).count();
        const double total_us = std::chrono::duration<double, std::micro>(prof_t3 - prof_t0).count();
        std::fprintf(stderr,
                     "[pagemold/profile] MemMapPtePop total=%.3f h2d=%.3f launch=%.3f sync=%.3f pages=%zu va=0x%llx\n",
                     total_us,
                     h2d_us,
                     launch_us,
                     sync_us,
                     map_pages,
                     static_cast<unsigned long long>(va));
    }

    RecordMappedSpanLocked(rec, va, size_bytes, handle.backend_handle,
                           handle_offset_pages * handle.page_size, pte_size);
    g_last_map_profile.ensure_range_us =
        std::chrono::duration<double, std::micro>(ensure_t1 - ensure_t0).count();
    g_last_map_profile.export_pgt_us =
        std::chrono::duration<double, std::micro>(export_t1 - export_t0).count();
    g_last_map_profile.scratch_us =
        std::chrono::duration<double, std::micro>(scratch_t1 - scratch_t0).count();
    g_last_map_profile.payload_h2d_us =
        std::chrono::duration<double, std::micro>(gen_t1 - gen_t0).count();
    g_last_map_profile.tlb_flush_us = need_flush
        ? std::chrono::duration<double, std::micro>(gen_t4 - gen_t3).count()
        : 0.0;
    g_last_map_profile.map_pages = map_pages;
    g_last_map_profile.entry_qwords = entry_qwords;
    g_last_map_profile.contig_path = false;
    PM_TRACE("map_ptepop", size_bytes, map_ptepop_timer.ElapsedUs(), need_flush ? 1 : 0);
    return Status::kSuccess;
}

Status MemMapPtePopContig(CUdeviceptr va, size_t size_bytes, const MemHandle& handle,
                          size_t handle_offset_pages, const MemMapOptions& options) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    g_last_map_profile = MapProfileInfo{};
    if (va == 0 || size_bytes == 0 || handle.page_size == 0) {
        return SetError(Status::kInvalidParam, "MemMapPtePopContig: invalid params");
    }
    if (handle.backing_kind != MemBackingKind::kContigRun) {
        return SetError(Status::kInvalidParam, "MemMapPtePopContig: handle is not contig");
    }
    if (!IsAligned(size_bytes, handle.page_size)) {
        return SetError(Status::kInvalidParam, "MemMapPtePopContig: size not aligned");
    }
    Status geo = ValidatePageGeometry(handle.page_size);
    if (geo != Status::kSuccess) {
        return SetError(geo, "MemMapPtePopContig: invalid page geometry");
    }
    if (handle.backend_handle == 0 || handle.contig_page_count == 0 || handle.contig_base_pfn == 0) {
        return SetError(Status::kInvalidParam, "MemMapPtePopContig: invalid contig handle");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemMapPtePopContig: failed to init context");
    }

    size_t handle_pages = handle.contig_page_count;
    size_t map_pages = size_bytes / handle.page_size;
    if (handle_offset_pages + map_pages > handle_pages) {
        return SetError(Status::kInvalidParam, "MemMapPtePopContig: handle offset out of range");
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    VaRecord* rec = FindRecord(va, size_bytes);
    if (rec == nullptr) {
        return SetError(Status::kInvalidParam, "MemMapPtePopContig: unknown VA");
    }
    if (rec->mapped && !options.allow_overwrite) {
        return SetError(Status::kInvalidParam, "MemMapPtePopContig: overwrite not allowed");
    }
    if (rec->page_size == 0) {
        rec->page_size = handle.page_size;
    }
    if (rec->page_size != handle.page_size) {
        return SetError(Status::kInvalidParam, "MemMapPtePopContig: page size mismatch");
    }

    const auto map_host_t0 = std::chrono::steady_clock::now();
    const auto ensure_t0 = std::chrono::steady_clock::now();
    Status pst = EnsureVaRangeAndPgtLocked(rec, rec->page_size, "MemMapPtePopContig");
    const auto ensure_t1 = std::chrono::steady_clock::now();
    if (pst != Status::kSuccess) {
        return pst;
    }

    const auto export_t0 = std::chrono::steady_clock::now();
    Status est = ExportUserPageTableLocked(rec, handle, "MemMapPtePopContig", nullptr);
    const auto export_t1 = std::chrono::steady_clock::now();
    if (est != Status::kSuccess) {
        return est;
    }

    size_t pte_size = handle.pte_size ? handle.pte_size : sizeof(uint64_t);
    if ((pte_size % sizeof(uint64_t)) != 0 || pte_size == 0) {
        return SetError(Status::kInvalidParam, "MemMapPtePopContig: invalid pte_size");
    }
    const size_t entry_qwords = pte_size / sizeof(uint64_t);
    if (entry_qwords == 0 || entry_qwords > 2) {
        return SetError(Status::kInvalidParam, "MemMapPtePopContig: unsupported entry_qwords");
    }

    size_t start_va_idx = 0;
    const CUdeviceptr index_base = rec->uses_bootstrap_gpgt ? g_ctx.bootstrap_arena_base : rec->base;
    if (!ComputeLeafWriteStartIndex(index_base, va, handle.page_size, pte_size, &start_va_idx)) {
        return SetError(Status::kInvalidParam, "MemMapPtePopContig: failed to compute leaf start index");
    }

    const uint32_t page_shift = static_cast<uint32_t>(
        moonbright::pagemold::custom::PageShiftFromSize(handle.page_size));
    const uint64_t pte_flags = handle.contig_first_qwords[0] & ((1ULL << page_shift) - 1);
    const uint64_t base_pfn = handle.contig_base_pfn +
                              static_cast<uint64_t>(handle_offset_pages);

    LOG_DEBUG("MemMapPtePopContig begin: va=0x%llx size=%zu map_pages=%zu start_idx=%zu gpgt_va=0x%llx base_pfn=0x%llx page_shift=%u flags=0x%llx",
              static_cast<unsigned long long>(va),
              size_bytes,
              map_pages,
              start_va_idx,
              static_cast<unsigned long long>(rec->gpgt_va),
              static_cast<unsigned long long>(base_pfn),
              page_shift,
              static_cast<unsigned long long>(pte_flags));

    const auto launch_t0 = std::chrono::steady_clock::now();
    cudaError_t kerr = moonbright::pagemold::custom::pte_pop_contig(
        reinterpret_cast<uint64_t*>(rec->gpgt_va),
        start_va_idx,
        map_pages,
        base_pfn,
        page_shift,
        pte_flags,
        0);
    const auto launch_t1 = std::chrono::steady_clock::now();
    if (kerr != cudaSuccess) {
        LOG_ERROR("pte_pop_contig launch failed: %s", cudaGetErrorString(kerr));
        return SetError(Status::kDriverError, "MemMapPtePopContig: pte_pop_contig launch failed");
    }
    // Fresh VA (first map) needs no TLB flush — no stale entry can exist.
    const bool need_flush =
        options.do_tlb_flush && (rec->mapped || rec->cuda_dummy_mapped);
    const bool use_cross_engine_flush =
        need_flush && !MemIsRuntimeCompatibleContext();
    auto sync_t0 = launch_t1;
    auto sync_t1 = launch_t1;
    if (!use_cross_engine_flush) {
        sync_t0 = std::chrono::steady_clock::now();
        CUresult sync_res = cuStreamSynchronize(0);
        sync_t1 = std::chrono::steady_clock::now();
        if (sync_res != CUDA_SUCCESS) {
            LOG_ERROR("cuStreamSynchronize failed: %d", static_cast<int>(sync_res));
            return SetError(Status::kDriverError, "MemMapPtePopContig: cuStreamSynchronize failed");
        }
    }

    if (need_flush) {
        const auto tlb_t0 = std::chrono::steady_clock::now();
        if (use_cross_engine_flush) {
            Status sem_status = EnsureCrossSem();
            if (sem_status != Status::kSuccess) {
                return SetError(sem_status, "MemMapPtePopContig: EnsureCrossSem failed");
            }
            uint32_t signal_value = ++g_ctx.cross_sem_counter;
            cudaError_t werr = custom::write_value32(reinterpret_cast<uint32_t*>(g_ctx.cross_sem_user_va),
                                                  signal_value,
                                                  reinterpret_cast<cudaStream_t>(0));
            if (werr != cudaSuccess) {
                LOG_ERROR("write_value32 failed (contig): %s", cudaGetErrorString(werr));
                return SetError(Status::kDriverError, "MemMapPtePopContig: write_value32 failed");
            }
            auto hr = moonbright::pagemold::nvidia::hal::tlb_flush_v2(
                g_ctx.fd_uvm, g_ctx.uuid, 1, static_cast<NvU64>(va), size_bytes, 0, handle.page_size,
                g_ctx.cross_sem_uvm_va, signal_value);
            const auto tlb_t1 = std::chrono::steady_clock::now();
            g_last_map_profile.tlb_flush_us =
                std::chrono::duration<double, std::micro>(tlb_t1 - tlb_t0).count();
            if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                return SetError(FromHal(hr), "MemMapPtePopContig: tlb_flush failed");
            }
        } else {
            auto hr = moonbright::pagemold::nvidia::hal::tlb_flush(
                g_ctx.fd_uvm, g_ctx.uuid, 1, static_cast<NvU64>(va), size_bytes, 0, handle.page_size);
            const auto tlb_t1 = std::chrono::steady_clock::now();
            g_last_map_profile.tlb_flush_us =
                std::chrono::duration<double, std::micro>(tlb_t1 - tlb_t0).count();
            if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
                return SetError(FromHal(hr), "MemMapPtePopContig: tlb_flush failed");
            }
        }
    }

    RecordMappedSpanLocked(rec, va, size_bytes, handle.backend_handle,
                           handle_offset_pages * handle.page_size, pte_size);
    const auto map_host_t1 = std::chrono::steady_clock::now();
    g_last_map_profile.valid = true;
    g_last_map_profile.host_total_us =
        std::chrono::duration<double, std::micro>(map_host_t1 - map_host_t0).count();
    g_last_map_profile.host_launch_us =
        std::chrono::duration<double, std::micro>(launch_t1 - launch_t0).count();
    g_last_map_profile.host_sync_us =
        std::chrono::duration<double, std::micro>(sync_t1 - sync_t0).count();
    g_last_map_profile.gpu_kernel_us = -1.0;
    g_last_map_profile.used_dedicated_stream = false;
    g_last_map_profile.do_tlb_flush = need_flush;
    g_last_map_profile.ensure_range_us =
        std::chrono::duration<double, std::micro>(ensure_t1 - ensure_t0).count();
    g_last_map_profile.export_pgt_us =
        std::chrono::duration<double, std::micro>(export_t1 - export_t0).count();
    g_last_map_profile.scratch_us = 0.0;
    g_last_map_profile.payload_h2d_us = 0.0;
    g_last_map_profile.map_pages = map_pages;
    g_last_map_profile.entry_qwords = entry_qwords;
    g_last_map_profile.contig_path = true;
    return Status::kSuccess;
}

Status MemMapPtePopAsync(CUdeviceptr va, size_t size_bytes, const MemHandle& handle,
                         size_t handle_offset_pages, CUstream stream,
                         const MemMapOptions& options) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (handle.backing_kind == MemBackingKind::kContigRun) {
        return MemMapPtePopContig(va, size_bytes, handle, handle_offset_pages, options);
    }
    if (handle.backing_kind == MemBackingKind::kPfn) {
        return MemMapPtePopFromPfn(va, size_bytes, handle, handle_offset_pages, options);
    }
    if (va == 0 || size_bytes == 0 || handle.page_size == 0) {
        return SetError(Status::kInvalidParam, "MemMapPtePopAsync: invalid params");
    }
    if (!IsAligned(size_bytes, handle.page_size)) {
        return SetError(Status::kInvalidParam, "MemMapPtePopAsync: size not aligned");
    }
    Status geo = ValidatePageGeometry(handle.page_size);
    if (geo != Status::kSuccess) {
        return SetError(geo, "MemMapPtePopAsync: invalid page geometry");
    }
    if (handle.backend_handle == 0) {
        return SetError(Status::kInvalidParam, "MemMapPtePopAsync: invalid handle");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemMapPtePopAsync: failed to init context");
    }

    size_t handle_pages = handle.size_bytes / handle.page_size;
    size_t map_pages = size_bytes / handle.page_size;
    if (handle_offset_pages + map_pages > handle_pages) {
        return SetError(Status::kInvalidParam, "MemMapPtePopAsync: handle offset out of range");
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    VaRecord* rec = FindRecord(va, size_bytes);
    if (rec == nullptr) {
        return SetError(Status::kInvalidParam, "MemMapPtePopAsync: unknown VA");
    }
    auto* span = FindMappedSpanLocked(rec, va, size_bytes);
    if (span != nullptr) {
        if (!options.allow_overwrite || span->va != va ||
            span->size_bytes != size_bytes) {
            return SetError(Status::kInvalidParam,
                            "MemMapPtePopAsync: overwrite not allowed");
        }
        rec->mapped_spans.erase(va);
    } else if (HasOverlappingMappedSpanLocked(rec, va, size_bytes)) {
        return SetError(Status::kInvalidParam,
                        "MemMapPtePopAsync: overwrite not allowed");
    }
    if (rec->page_size == 0) {
        rec->page_size = handle.page_size;
    }
    if (rec->page_size != handle.page_size) {
        return SetError(Status::kInvalidParam, "MemMapPtePopAsync: page size mismatch");
    }

    Status pst = EnsureVaRangeAndPgtLocked(rec, rec->page_size, "MemMapPtePopAsync");
    if (pst != Status::kSuccess) {
        return pst;
    }

    Status est = ExportUserPageTableLocked(rec, handle, "MemMapPtePopAsync", nullptr);
    if (est != Status::kSuccess) {
        return est;
    }

    // Fresh VA mappings do not need an invalidate because there is no stale
    // translation to evict yet. Async map cleanup should only flush remaps.
    const bool need_flush =
        options.do_tlb_flush && (rec->mapped || rec->cuda_dummy_mapped);

    const uint64_t* pfns_src = nullptr;
    size_t pte_size = handle.pte_size ? handle.pte_size : sizeof(uint64_t);
    if ((pte_size % sizeof(uint64_t)) != 0) {
        return SetError(Status::kInvalidParam, "MemMapPtePopAsync: invalid pte_size");
    }
    if ((pte_size % sizeof(uint64_t)) != 0 || pte_size == 0) {
        return SetError(Status::kInvalidParam, "MemUnmapAsync: invalid pte_size");
    }
    const size_t entry_qwords = pte_size / sizeof(uint64_t);
    if (!handle.map_payload_qwords.empty()) {
        pfns_src = handle.map_payload_qwords.data();
    } else {
        return SetError(Status::kInvalidParam, "MemMapPtePopAsync: missing PFNs");
    }

    // Source payload is RM-built PTE entries (see MemCreateWithPTE), so
    // pte_fill copies values as-is to gPGT.
    size_t start_va_idx = 0;
    const CUdeviceptr index_base = rec->uses_bootstrap_gpgt ? g_ctx.bootstrap_arena_base : rec->base;
    if (!ComputeLeafWriteStartIndex(index_base, va, handle.page_size, pte_size, &start_va_idx)) {
        return SetError(Status::kInvalidParam, "MemMapPtePopAsync: failed to compute leaf start index");
    }
    const size_t pte_offset_qwords = handle_offset_pages * entry_qwords;
    const size_t pte_count_qwords = map_pages * entry_qwords;
    const size_t gpgt_map_bytes = rec->uses_bootstrap_gpgt ? g_ctx.bootstrap_gpgt_map_size
                                                           : rec->pgt_phys.size() * 4096ULL;
    const size_t write_offset_bytes = start_va_idx * pte_size;
    const size_t write_size_bytes = map_pages * pte_size;
    CUdeviceptr dst_entry_ptr = static_cast<CUdeviceptr>(rec->gpgt_va + write_offset_bytes);
    if (write_offset_bytes + write_size_bytes > gpgt_map_bytes) {
        return SetError(Status::kInvalidParam, "MemMapPtePopAsync: leaf write exceeds exported gPGT map");
    }
    if (handle.map_payload_qwords.size() < pte_offset_qwords + pte_count_qwords) {
        return SetError(Status::kInvalidParam, "MemMapPtePopAsync: pte payload too small");
    }
    const uint64_t* pfns_slice = pfns_src + pte_offset_qwords;
    LOG_DEBUG("MemMapPtePopAsync begin: va=0x%llx size=%zu map_pages=%zu start_idx=%zu gpgt_va=0x%llx stream=%p flush=%d",
             static_cast<unsigned long long>(va),
             size_bytes,
             map_pages,
             start_va_idx,
             static_cast<unsigned long long>(rec->gpgt_va),
             static_cast<void*>(stream),
             need_flush ? 1 : 0);

    auto log_cu_error = [](const char* where, CUresult err) {
        const char* name = nullptr;
        const char* msg = nullptr;
        cuGetErrorName(err, &name);
        cuGetErrorString(err, &msg);
        LOG_ERROR("%s failed: %d (%s: %s)",
                  where,
                  static_cast<int>(err),
                  name ? name : "UNKNOWN",
                  msg ? msg : "n/a");
    };

    CUdeviceptr d_pfns = 0;
    CUresult dres = cuMemAlloc(&d_pfns, pte_count_qwords * sizeof(uint64_t));
    if (dres != CUDA_SUCCESS) {
        log_cu_error("cuMemAlloc(d_pfns)", dres);
        return SetError(Status::kDriverError, "MemMapPtePopAsync: cuMemAlloc failed");
    }

    dres = cuMemcpyHtoDAsync(d_pfns, pfns_slice, pte_count_qwords * sizeof(uint64_t), stream);
    if (dres != CUDA_SUCCESS) {
        cuMemFree(d_pfns);
        log_cu_error("cuMemcpyHtoDAsync(d_pfns)", dres);
        return SetError(Status::kDriverError, "MemMapPtePopAsync: cuMemcpyHtoDAsync failed");
    }

    cudaError_t kerr = moonbright::pagemold::custom::pte_fill(
        reinterpret_cast<uint64_t*>(rec->gpgt_va), reinterpret_cast<uint64_t*>(d_pfns), start_va_idx,
        map_pages, stream, static_cast<uint32_t>(entry_qwords));
    if (kerr != cudaSuccess) {
        cuMemFree(d_pfns);
        LOG_ERROR("pte_pop launch failed: %s", cudaGetErrorString(kerr));
        return SetError(Status::kDriverError, "MemMapPtePopAsync: pte_pop launch failed");
    }
    dres = cuMemFreeAsync(d_pfns, stream);
    if (dres != CUDA_SUCCESS) {
        // Fallback for environments without cuMemFreeAsync support.
        LOG_WARN("cuMemFreeAsync(d_pfns) failed: %d, fallback sync free", static_cast<int>(dres));
        dres = cuStreamSynchronize(stream);
        if (dres != CUDA_SUCCESS) {
            log_cu_error("cuStreamSynchronize(fallback free)", dres);
            return SetError(Status::kDriverError, "MemMapPtePopAsync: fallback synchronize failed");
        }
        dres = cuMemFree(d_pfns);
        if (dres != CUDA_SUCCESS) {
            log_cu_error("cuMemFree(fallback free)", dres);
            return SetError(Status::kDriverError, "MemMapPtePopAsync: fallback free failed");
        }
    }

    AsyncMapCleanup* cleanup = new AsyncMapCleanup();
    cleanup->fd_uvm = g_ctx.fd_uvm;
    cleanup->uuid = g_ctx.uuid;
    cleanup->base = static_cast<NvU64>(va);
    cleanup->length = static_cast<NvU64>(size_bytes);
    cleanup->page_size = static_cast<NvU64>(handle.page_size);
    cleanup->do_tlb_flush = need_flush;

    dres = cuLaunchHostFunc(stream, AsyncMapCleanupCallback, cleanup);
    if (dres != CUDA_SUCCESS) {
        delete cleanup;
        log_cu_error("cuLaunchHostFunc(AsyncMapCleanup)", dres);
        return SetError(Status::kDriverError, "MemMapPtePopAsync: cuLaunchHostFunc failed");
    }

    RecordMappedSpanLocked(rec, va, size_bytes, handle.backend_handle,
                           handle_offset_pages * handle.page_size, pte_size);
    return Status::kSuccess;
}

// =========================
// OSDI/user-PGT unmap path
// =========================
Status MemUnmap(CUdeviceptr va, size_t size_bytes, bool do_tlb_flush) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (va == 0 || size_bytes == 0) {
        return SetError(Status::kInvalidParam, "MemUnmap: invalid params");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemUnmap: failed to init context");
    }

    size_t page_size = 0;
    size_t pte_size = sizeof(uint64_t);
    uint64_t map_handle = 0;
    CUdeviceptr rec_base = 0;
    CUdeviceptr gpgt_va = 0;
    size_t gpgt_map_bytes = 0;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        VaRecord* rec = FindRecord(va, size_bytes);
        if (rec == nullptr) {
            return SetError(Status::kInvalidParam, "MemUnmap: unknown VA");
        }
        auto* span = FindMappedSpanLocked(rec, va, size_bytes);
        if (span == nullptr) {
            return SetError(Status::kInvalidParam, "MemUnmap: VA not mapped");
        }
        if (span->va != va || span->size_bytes != size_bytes) {
            return SetError(Status::kInvalidParam,
                            "MemUnmap: partial span unmap not supported");
        }
        page_size = rec->page_size;
        pte_size = rec->map_pte_size ? rec->map_pte_size : sizeof(uint64_t);
        map_handle = span->handle;
        rec_base = rec->uses_bootstrap_gpgt ? g_ctx.bootstrap_arena_base : rec->base;
        if (page_size == 0 || map_handle == 0) {
            return SetError(Status::kInvalidParam, "MemUnmap: missing mapping state");
        }
        if (!rec->external_range_created) {
            return SetError(Status::kInvalidParam, "MemUnmap: external range not created");
        }
        Status pst = EnsureVaRangeAndPgtLocked(rec, page_size, "MemUnmap");
        if (pst != Status::kSuccess) {
            return pst;
        }

        MemHandle export_handle;
        export_handle.backend_handle = map_handle;
        export_handle.page_size = page_size;
        export_handle.size_bytes = rec->size_bytes;
        Status est = ExportUserPageTableLocked(rec, export_handle, "MemUnmap", nullptr);
        if (est != Status::kSuccess) {
            return est;
        }
        gpgt_va = rec->gpgt_va;
        gpgt_map_bytes = rec->uses_bootstrap_gpgt ? g_ctx.bootstrap_gpgt_map_size
                                                  : rec->pgt_phys.size() * 4096ULL;
    }

    if (!IsAligned(size_bytes, page_size)) {
        return SetError(Status::kInvalidParam, "MemUnmap: size not aligned");
    }
    Status geo = ValidatePageGeometry(page_size);
    if (geo != Status::kSuccess) {
        return SetError(geo, "MemUnmap: invalid page geometry");
    }

    size_t map_pages = size_bytes / page_size;
    if ((pte_size % sizeof(uint64_t)) != 0 || pte_size == 0) {
        return SetError(Status::kInvalidParam, "MemUnmap: invalid pte_size");
    }
    const size_t entry_qwords = pte_size / sizeof(uint64_t);
    size_t start_va_idx = 0;
    if (!ComputeLeafWriteStartIndex(rec_base, va, page_size, pte_size, &start_va_idx)) {
        return SetError(Status::kInvalidParam, "MemUnmap: failed to compute leaf start index");
    }
    const size_t write_offset_bytes = start_va_idx * pte_size;
    const size_t write_size_bytes = map_pages * pte_size;
    if (write_offset_bytes + write_size_bytes > gpgt_map_bytes) {
        return SetError(Status::kInvalidParam, "MemUnmap: leaf write exceeds exported gPGT map");
    }
    CUdeviceptr d_pfns = 0;
    Status s_scratch = AcquireScratchDwords(map_pages * entry_qwords * sizeof(uint64_t), &d_pfns);
    if (s_scratch != Status::kSuccess) {
        return s_scratch;
    }
    CUresult dres = CUDA_SUCCESS;
    dres = cuMemsetD8(d_pfns, 0, map_pages * entry_qwords * sizeof(uint64_t));
    if (dres != CUDA_SUCCESS) {
        LOG_ERROR("cuMemsetD8 d_pfns failed: %d", dres);
        return SetError(Status::kDriverError, "MemUnmap: cuMemsetD8 failed");
    }

    cudaError_t kerr = moonbright::pagemold::custom::pte_fill(
        reinterpret_cast<uint64_t*>(gpgt_va), reinterpret_cast<uint64_t*>(d_pfns), start_va_idx, map_pages, 0,
        static_cast<uint32_t>(entry_qwords));
    if (kerr != cudaSuccess) {
        LOG_ERROR("pte_pop launch failed: %s", cudaGetErrorString(kerr));
        return SetError(Status::kDriverError, "MemUnmap: pte_pop launch failed");
    }
    dres = cuStreamSynchronize(0);
    if (dres != CUDA_SUCCESS) {
        LOG_ERROR("cuStreamSynchronize failed: %d", dres);
        return SetError(Status::kDriverError, "MemUnmap: cuStreamSynchronize failed");
    }

    if (do_tlb_flush) {
        moonbright::pagemold::core::allocator::ScopedTimer tlb_timer;
        auto hr = moonbright::pagemold::nvidia::hal::tlb_flush(
            g_ctx.fd_uvm, g_ctx.uuid, 1, static_cast<NvU64>(va), size_bytes, 0,
            static_cast<NvU64>(page_size));
        PM_TRACE("tlb_flush", size_bytes, tlb_timer.ElapsedUs(), 0);
        if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
            return SetError(FromHal(hr), "MemUnmap: tlb_flush failed");
        }
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    VaRecord* rec = FindRecord(va, size_bytes);
    if (rec != nullptr) {
        Status est = EraseMappedSpanLocked(rec, va, size_bytes,
                                           "MemUnmap: mapped span not found");
        if (est != Status::kSuccess) {
            return est;
        }
    }

    return Status::kSuccess;
}

Status MemTlbFlush(CUdeviceptr va, size_t size_bytes, size_t page_size)
{
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (va == 0 || size_bytes == 0 || page_size == 0) {
        return SetError(Status::kInvalidParam, "MemTlbFlush: invalid params");
    }
    if (!IsAligned(size_bytes, page_size) || !IsAligned(static_cast<size_t>(va), page_size)) {
        return SetError(Status::kInvalidParam, "MemTlbFlush: range not aligned");
    }
    Status geo = ValidatePageGeometry(page_size);
    if (geo != Status::kSuccess) {
        return SetError(geo, "MemTlbFlush: invalid page geometry");
    }
    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemTlbFlush: failed to init context");
    }
    auto hr = moonbright::pagemold::nvidia::hal::tlb_flush(
        g_ctx.fd_uvm, g_ctx.uuid, 1, static_cast<NvU64>(va), size_bytes, 0, static_cast<NvU64>(page_size));
    if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
        return SetError(FromHal(hr), "MemTlbFlush: tlb_flush failed");
    }
    return Status::kSuccess;
}

Status MemTestCrossSem(CUstream stream, uint32_t signal_value)
{
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemTestCrossSem: failed to init context");
    }
    s = EnsureCrossSem();
    if (s != Status::kSuccess) {
        return SetError(s, "MemTestCrossSem: failed to init cross semaphore");
    }
    if (stream == nullptr) {
        return SetError(Status::kInvalidParam, "MemTestCrossSem: null stream");
    }

    cudaError_t werr = custom::write_value32(reinterpret_cast<uint32_t*>(g_ctx.cross_sem_user_va),
                                             signal_value,
                                             static_cast<cudaStream_t>(stream));
    if (werr != cudaSuccess) {
        LOG_ERROR("MemTestCrossSem: write_value32 launch failed: %d", static_cast<int>(werr));
        return SetError(Status::kDriverError, "MemTestCrossSem: write_value32 failed");
    }

    // DEBUG: sync the stream first to check if CUDA kernel itself faults
    CUresult dbg_sync = cuStreamSynchronize(stream);
    if (dbg_sync != CUDA_SUCCESS) {
        LOG_ERROR("MemTestCrossSem: write_value32 kernel faulted, sync=%d", static_cast<int>(dbg_sync));
        return SetError(Status::kDriverError, "MemTestCrossSem: write_value32 kernel faulted");
    }
    LOG_INFO("MemTestCrossSem: write_value32 kernel completed, signal_value=%u", signal_value);

    auto hr = moonbright::pagemold::nvidia::hal::test_cross_sem(
        g_ctx.fd_uvm, g_ctx.uuid, 1, g_ctx.cross_sem_uvm_va, signal_value);
    if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
        return SetError(FromHal(hr), "MemTestCrossSem: test_cross_sem failed");
    }

    if (cuStreamSynchronize(stream) != CUDA_SUCCESS) {
        return SetError(Status::kDriverError, "MemTestCrossSem: stream sync failed");
    }

    if (g_ctx.cross_sem_counter < signal_value) {
        g_ctx.cross_sem_counter = signal_value;
    }
    return Status::kSuccess;
}

Status MemUnmapAsync(CUdeviceptr va, size_t size_bytes, CUstream stream,
                     bool do_tlb_flush) {
    UMD_HIP_NOT_IMPLEMENTED();
    UMD_API_ENTRY(__func__);
    if (va == 0 || size_bytes == 0) {
        return SetError(Status::kInvalidParam, "MemUnmapAsync: invalid params");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemUnmapAsync: failed to init context");
    }

    size_t page_size = 0;
    size_t pte_size = sizeof(uint64_t);
    uint64_t map_handle = 0;
    CUdeviceptr rec_base = 0;
    CUdeviceptr gpgt_va = 0;
    size_t gpgt_map_bytes = 0;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        VaRecord* rec = FindRecord(va, size_bytes);
        if (rec == nullptr) {
            return SetError(Status::kInvalidParam, "MemUnmapAsync: unknown VA");
        }
        auto* span = FindMappedSpanLocked(rec, va, size_bytes);
        if (span == nullptr) {
            return SetError(Status::kInvalidParam, "MemUnmapAsync: VA not mapped");
        }
        if (span->va != va || span->size_bytes != size_bytes) {
            return SetError(Status::kInvalidParam,
                            "MemUnmapAsync: partial span unmap not supported");
        }
        page_size = rec->page_size;
        pte_size = rec->map_pte_size ? rec->map_pte_size : sizeof(uint64_t);
        map_handle = span->handle;
        rec_base = rec->uses_bootstrap_gpgt ? g_ctx.bootstrap_arena_base : rec->base;
        if (page_size == 0 || map_handle == 0) {
            return SetError(Status::kInvalidParam, "MemUnmapAsync: missing mapping state");
        }
        if (!rec->external_range_created) {
            return SetError(Status::kInvalidParam, "MemUnmapAsync: external range not created");
        }
        Status pst = EnsureVaRangeAndPgtLocked(rec, page_size, "MemUnmapAsync");
        if (pst != Status::kSuccess) {
            return pst;
        }

        MemHandle export_handle;
        export_handle.backend_handle = map_handle;
        export_handle.page_size = page_size;
        export_handle.size_bytes = rec->size_bytes;
        Status est = ExportUserPageTableLocked(rec, export_handle, "MemUnmapAsync", nullptr);
        if (est != Status::kSuccess) {
            return est;
        }

        gpgt_va = rec->gpgt_va;
        gpgt_map_bytes = rec->uses_bootstrap_gpgt ? g_ctx.bootstrap_gpgt_map_size
                                                  : rec->pgt_phys.size() * 4096ULL;

        Status erase_status = EraseMappedSpanLocked(
            rec, va, size_bytes, "MemUnmapAsync: mapped span not found");
        if (erase_status != Status::kSuccess) {
            return erase_status;
        }
    }

    if (!IsAligned(size_bytes, page_size)) {
        return SetError(Status::kInvalidParam, "MemUnmapAsync: size not aligned");
    }
    Status geo = ValidatePageGeometry(page_size);
    if (geo != Status::kSuccess) {
        return SetError(geo, "MemUnmapAsync: invalid page geometry");
    }

    size_t map_pages = size_bytes / page_size;
    if ((pte_size % sizeof(uint64_t)) != 0 || pte_size == 0) {
        return SetError(Status::kInvalidParam, "MemUnmapAsync: invalid pte_size");
    }
    const size_t entry_qwords = pte_size / sizeof(uint64_t);
    size_t start_va_idx = 0;
    if (!ComputeLeafWriteStartIndex(rec_base, va, page_size, pte_size, &start_va_idx)) {
        return SetError(Status::kInvalidParam, "MemUnmapAsync: failed to compute leaf start index");
    }
    const size_t write_offset_bytes = start_va_idx * pte_size;
    const size_t write_size_bytes = map_pages * pte_size;
    if (write_offset_bytes + write_size_bytes > gpgt_map_bytes) {
        return SetError(Status::kInvalidParam, "MemUnmapAsync: leaf write exceeds exported gPGT map");
    }
    CUdeviceptr d_pfns = 0;
    CUresult dres = cuMemAlloc(&d_pfns, map_pages * entry_qwords * sizeof(uint64_t));
    if (dres != CUDA_SUCCESS) {
        LOG_ERROR("cuMemAlloc d_pfns failed: %d", dres);
        return SetError(Status::kDriverError, "MemUnmapAsync: cuMemAlloc failed");
    }

    dres = cuMemsetD8Async(d_pfns, 0, map_pages * entry_qwords * sizeof(uint64_t), stream);
    if (dres != CUDA_SUCCESS) {
        cuMemFree(d_pfns);
        LOG_ERROR("cuMemsetD8Async d_pfns failed: %d", dres);
        return SetError(Status::kDriverError, "MemUnmapAsync: cuMemsetD8Async failed");
    }

    cudaError_t kerr = moonbright::pagemold::custom::pte_fill(
        reinterpret_cast<uint64_t*>(gpgt_va), reinterpret_cast<uint64_t*>(d_pfns), start_va_idx,
        map_pages, stream, static_cast<uint32_t>(entry_qwords));
    if (kerr != cudaSuccess) {
        cuMemFree(d_pfns);
        LOG_ERROR("pte_pop launch failed: %s", cudaGetErrorString(kerr));
        return SetError(Status::kDriverError, "MemUnmapAsync: pte_pop launch failed");
    }
    dres = cuMemFreeAsync(d_pfns, stream);
    if (dres != CUDA_SUCCESS) {
        LOG_WARN("cuMemFreeAsync(d_pfns) failed in MemUnmapAsync: %d, fallback sync free",
                 static_cast<int>(dres));
        dres = cuStreamSynchronize(stream);
        if (dres != CUDA_SUCCESS) {
            LOG_ERROR("cuStreamSynchronize fallback free failed in MemUnmapAsync: %d", dres);
            return SetError(Status::kDriverError, "MemUnmapAsync: fallback synchronize failed");
        }
        dres = cuMemFree(d_pfns);
        if (dres != CUDA_SUCCESS) {
            LOG_ERROR("cuMemFree fallback free failed in MemUnmapAsync: %d", dres);
            return SetError(Status::kDriverError, "MemUnmapAsync: fallback free failed");
        }
    }

    AsyncMapCleanup* cleanup = new AsyncMapCleanup();
    cleanup->fd_uvm = g_ctx.fd_uvm;
    cleanup->uuid = g_ctx.uuid;
    cleanup->base = static_cast<NvU64>(va);
    cleanup->length = static_cast<NvU64>(size_bytes);
    cleanup->page_size = static_cast<NvU64>(page_size);
    cleanup->do_tlb_flush = do_tlb_flush;

    CUresult err = cuLaunchHostFunc(stream, AsyncMapCleanupCallback, cleanup);
    if (err != CUDA_SUCCESS) {
        delete cleanup;
        LOG_ERROR("cuLaunchHostFunc failed in MemUnmapAsync: %d", err);
        return SetError(Status::kDriverError, "MemUnmapAsync: cuLaunchHostFunc failed");
    }

    return Status::kSuccess;
}

const std::vector<uint64_t>& MemHandleGetMapPayload(const MemHandle& handle) {
    return handle.map_payload_qwords;
}

const std::vector<uint64_t>& MemHandleGetHostPtePayload(const MemHandle& handle) {
    return handle.host_pte_qwords;
}

}  // namespace umd
}  // namespace pagemold
}  // namespace moonbright
