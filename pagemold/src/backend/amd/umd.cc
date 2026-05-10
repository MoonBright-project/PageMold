/*
 * umd.cc — AMD UMD (User Mode Driver) implementation for PageMold.
 *
 * Implements the PageMold UMD API for AMD GPUs using:
 *   - DRM/KFD ioctls via the HAL layer (hal.cc)
 *   - HIP PTE pop kernels for GPU-side page table writes
 *   - HIP memcpy for data transfer
 *
 * Key architecture difference from NV:
 *   - AMD page tables are managed by the kernel driver (amdgpu_vm)
 *   - We export the PD BO via PRIME and import into HIP for GPU-visible gPGT
 *   - TLB flush uses the driver's implicit flush path (BO update triggers)
 *   - No separate UVM driver; KFD handles GPU memory management
 */

#include "backend/amd/umd.h"
#include "backend/amd/hal.h"
#include "backend/amd/uvm.h"

#include <algorithm>
#include <map>
#include <mutex>
#include <iterator>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>

#include <hip/hip_runtime.h>

#include "logger/logger.h"

// Forward-declare HIP PTE pop kernel wrappers
// These are defined in custom/primitives_kernels.hip
namespace moonbright {
namespace pagemold {
namespace custom {

hipError_t pte_pop(uint64_t* gPGT, const uint64_t* pfns, size_t start_va_idx,
                   size_t num_pages, uint32_t page_shift, uint64_t flags,
                   hipStream_t stream, uint32_t entry_qwords = 1);
hipError_t pte_pop_inline_single(uint64_t* gPGT, size_t start_va_idx,
                                 uint64_t q0, uint64_t q1,
                                 hipStream_t stream, uint32_t entry_qwords = 1);
hipError_t pte_pop_contig(uint64_t* gPGT, size_t start_va_idx,
                          size_t num_pages, uint64_t first_q0,
                          uint64_t first_q1, uint64_t stride_q0,
                          uint64_t stride_q1, hipStream_t stream,
                          uint32_t entry_qwords = 1);
hipError_t copy_qwords(const uint64_t* src, uint64_t* dst, size_t count,
                       hipStream_t stream);

}  // namespace custom
}  // namespace pagemold
}  // namespace moonbright

namespace moonbright {
namespace pagemold {
namespace umd {

namespace {

// Helper: convert CUdeviceptr (which is void* under HIP) to U64.
// void* cannot be static_cast'd to uint64_t; must go through uintptr_t.
inline amd::hal::U64 VA(CUdeviceptr p) {
    return static_cast<amd::hal::U64>(reinterpret_cast<uintptr_t>(p));
}

thread_local ErrorInfo g_last_error;
thread_local bool g_runtime_compat_context = false;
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

struct BackendContext {
    int fd_ctl = -1;
    int fd_uvm = -1;
    amd::hal::Handle root = 0;
    amd::hal::Handle parent = 0;
    amd::hal::AmdUuid uuid{};
    bool initialized = false;
};

struct VaRecord {
    CUdeviceptr base = 0;
    size_t size_bytes = 0;
    size_t page_size = 0;
    bool external_range_created = false;
    bool from_raw_arena = false;
    size_t raw_arena_span_bytes = 0;
    bool pgt_created = false;
    bool mapped = false;
    bool gpgt_is_flat = false;
    std::vector<uint64_t> warmed_slice_bases;
    std::vector<uint64_t> pgt_phys;
    int pgt_aperture = 0;

    // gPGT (GPU-visible page table) export state
    CUdeviceptr gpgt_va = 0;
    size_t gpgt_size = 0;
    size_t gpgt_map_size = 0;
    bool gpgt_mapped = false;
    bool gpgt_external_range_created = false;
};

std::mutex g_mutex;
std::map<CUdeviceptr, VaRecord> g_va_records;
BackendContext g_ctx;

constexpr uint64_t kAmdRawArenaBaseCandidates[] = {
    0x100000000000ULL,
    0x120000000000ULL,
    0x140000000000ULL,
    0x180000000000ULL,
};
constexpr size_t kAmdRawArenaSizeBytes = 128ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr size_t kAmdRawArenaAlignBytes = 1ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr size_t kAmdRawArenaMinAllocAlignment = 2ULL * 1024ULL * 1024ULL;

struct AmdRawArenaState {
    bool init_attempted = false;
    bool active = false;
    uint64_t base = 0;
    size_t size = 0;
    std::map<uint64_t, size_t> free_ranges;
};

AmdRawArenaState g_raw_va_arena;

// Device scratch buffer for PTE payload H2D transfers
void* g_scratch_dev = nullptr;
size_t g_scratch_size = 0;
std::mutex g_scratch_mutex;

Status FromHal(amd::hal::HalResult r);

uint64_t AlignUpU64(uint64_t value, uint64_t alignment) {
    if (alignment == 0) {
        return value;
    }
    const uint64_t mask = alignment - 1;
    return (value + mask) & ~mask;
}

uint64_t AlignDownU64(uint64_t value, uint64_t alignment) {
    if (alignment == 0) {
        return value;
    }
    return value & ~(alignment - 1);
}

bool ShouldUseDedicatedRawArena(size_t alignment) {
    return !g_runtime_compat_context && alignment >= kAmdRawArenaMinAllocAlignment;
}

bool TryReserveFixedHipVa(uint64_t requested_base,
                          size_t size_bytes,
                          size_t alignment,
                          CUdeviceptr* out_va) {
    if (out_va == nullptr || requested_base == 0 || size_bytes == 0) {
        return false;
    }

    void* ptr = reinterpret_cast<void*>(requested_base);
    hipError_t err = hipMemAddressReserve(&ptr, size_bytes, alignment, ptr, 0);
    if (err != hipSuccess || ptr == nullptr) {
        return false;
    }

    *out_va = reinterpret_cast<CUdeviceptr>(ptr);
    return true;
}

bool InitDedicatedRawArenaLocked() {
    if (g_raw_va_arena.init_attempted) {
        return g_raw_va_arena.active;
    }
    g_raw_va_arena.init_attempted = true;
    g_raw_va_arena.active = true;
    g_raw_va_arena.base = kAmdRawArenaBaseCandidates[0];
    g_raw_va_arena.size = kAmdRawArenaSizeBytes;
    g_raw_va_arena.free_ranges.clear();
    for (size_t i = 0;
         i < (sizeof(kAmdRawArenaBaseCandidates) / sizeof(kAmdRawArenaBaseCandidates[0]));
         ++i) {
        g_raw_va_arena.free_ranges[kAmdRawArenaBaseCandidates[i]] = kAmdRawArenaSizeBytes;
    }
    LOG_INFO("MemAddressReserve: dedicated AMD raw arena initialized with %zu high-VA regions size=0x%zx align=0x%zx",
             sizeof(kAmdRawArenaBaseCandidates) / sizeof(kAmdRawArenaBaseCandidates[0]),
             g_raw_va_arena.size,
             static_cast<size_t>(kAmdRawArenaAlignBytes));
    return true;
}

bool AllocateFromDedicatedRawArenaLocked(size_t size_bytes,
                                         size_t alignment,
                                         CUdeviceptr* out_va,
                                         size_t* out_span_bytes) {
    if (!g_raw_va_arena.active || out_va == nullptr || out_span_bytes == nullptr) {
        return false;
    }

    const uint64_t alloc_alignment = kAmdRawArenaAlignBytes;
    const size_t arena_span_bytes = static_cast<size_t>(
        AlignUpU64(size_bytes, kAmdRawArenaAlignBytes));

    for (auto it = g_raw_va_arena.free_ranges.begin();
         it != g_raw_va_arena.free_ranges.end(); ++it) {
        const uint64_t range_base = it->first;
        const size_t range_size = it->second;
        const uint64_t range_end = range_base + range_size;
        const uint64_t step = kAmdRawArenaAlignBytes;

        for (uint64_t alloc_base = AlignUpU64(range_base, alloc_alignment);
             alloc_base + arena_span_bytes <= range_end;
             alloc_base += step) {
            CUdeviceptr fixed_va = 0;
            if (!TryReserveFixedHipVa(alloc_base, size_bytes, alignment, &fixed_va)) {
                continue;
            }

            const uint64_t alloc_end = alloc_base + arena_span_bytes;
            const bool need_prefix = alloc_base > range_base;
            const bool need_suffix = alloc_end < range_end;
            const uint64_t prefix_base = range_base;
            const size_t prefix_size = static_cast<size_t>(alloc_base - range_base);
            const uint64_t suffix_base = alloc_end;
            const size_t suffix_size = static_cast<size_t>(range_end - alloc_end);

            g_raw_va_arena.free_ranges.erase(it);
            if (need_prefix) {
                g_raw_va_arena.free_ranges[prefix_base] = prefix_size;
            }
            if (need_suffix) {
                g_raw_va_arena.free_ranges[suffix_base] = suffix_size;
            }

            *out_va = fixed_va;
            *out_span_bytes = arena_span_bytes;
            return true;
        }
    }

    return false;
}

void FreeToDedicatedRawArenaLocked(CUdeviceptr va, size_t size_bytes) {
    if (!g_raw_va_arena.active || va == 0 || size_bytes == 0) {
        return;
    }

    uint64_t free_base = VA(va);
    size_t free_size = size_bytes;

    auto next = g_raw_va_arena.free_ranges.lower_bound(free_base);
    if (next != g_raw_va_arena.free_ranges.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == free_base) {
            free_base = prev->first;
            free_size += prev->second;
            g_raw_va_arena.free_ranges.erase(prev);
        }
    }

    next = g_raw_va_arena.free_ranges.lower_bound(free_base);
    if (next != g_raw_va_arena.free_ranges.end() &&
        free_base + free_size == next->first) {
        free_size += next->second;
        g_raw_va_arena.free_ranges.erase(next);
    }

    g_raw_va_arena.free_ranges[free_base] = free_size;
}

bool HasWarmedSlice(const VaRecord& rec, uint64_t slice_base) {
    return std::find(rec.warmed_slice_bases.begin(),
                     rec.warmed_slice_bases.end(),
                     slice_base) != rec.warmed_slice_bases.end();
}

Status WarmDedicatedRawArenaHugeSlicesLocked(VaRecord* rec, const char* tag) {
    if (rec == nullptr || !rec->from_raw_arena || rec->page_size != kAmdRawArenaMinAllocAlignment) {
        return Status::kSuccess;
    }

    const size_t warm_span = (rec->raw_arena_span_bytes != 0)
                                 ? rec->raw_arena_span_bytes
                                 : static_cast<size_t>(AlignUpU64(rec->size_bytes,
                                                                  kAmdRawArenaAlignBytes));
    if (warm_span == 0) {
        return Status::kSuccess;
    }

    amd::hal::Handle warm_handle = 0;
    auto hr = amd::hal::alloc_video_mem(g_ctx.fd_ctl, g_ctx.root, g_ctx.parent, 0,
                                        kAmdRawArenaMinAllocAlignment,
                                        kAmdRawArenaMinAllocAlignment,
                                        &warm_handle);
    if (hr != amd::hal::HalResult::SUCCESS) {
        return SetError(FromHal(hr),
                        "WarmDedicatedRawArenaHugeSlicesLocked: alloc_video_mem failed");
    }

    Status st = Status::kSuccess;
    const uint64_t warm_start = AlignDownU64(VA(rec->base), kAmdRawArenaAlignBytes);
    const uint64_t warm_end = warm_start + warm_span;

    for (uint64_t slice_base = warm_start;
         slice_base < warm_end;
         slice_base += kAmdRawArenaAlignBytes) {
        if (HasWarmedSlice(*rec, slice_base)) {
            continue;
        }

        LOG_DEBUG("%s: warm-up 2MB hugepage materialization for raw arena slice [0x%llx, +0x%llx)",
                 tag ? tag : "WarmDedicatedRawArenaHugeSlicesLocked",
                 static_cast<unsigned long long>(slice_base),
                 static_cast<unsigned long long>(kAmdRawArenaAlignBytes));

        bool slice_ok = true;
        for (uint64_t slot_va = slice_base;
             slot_va < slice_base + kAmdRawArenaAlignBytes;
             slot_va += kAmdRawArenaMinAllocAlignment) {
            hr = amd::hal::map_handle_to_va(g_ctx.fd_uvm, g_ctx.fd_ctl,
                                            slot_va,
                                            kAmdRawArenaMinAllocAlignment,
                                            g_ctx.root, warm_handle, g_ctx.uuid);
            if (hr != amd::hal::HalResult::SUCCESS) {
                slice_ok = false;
                st = SetError(FromHal(hr),
                              "WarmDedicatedRawArenaHugeSlicesLocked: map_handle_to_va failed");
                LOG_WARN("%s: warm-up map failed slice=0x%llx va=0x%llx",
                         tag ? tag : "WarmDedicatedRawArenaHugeSlicesLocked",
                         static_cast<unsigned long long>(slice_base),
                         static_cast<unsigned long long>(slot_va));
                break;
            }
        }

        auto unmap_hr =
            amd::hal::unmap_va_range(g_ctx.fd_uvm, slice_base, kAmdRawArenaAlignBytes, g_ctx.uuid);
        if (unmap_hr != amd::hal::HalResult::SUCCESS) {
            LOG_WARN("%s: warm-up unmap failed slice=0x%llx size=0x%llx",
                     tag ? tag : "WarmDedicatedRawArenaHugeSlicesLocked",
                     static_cast<unsigned long long>(slice_base),
                     static_cast<unsigned long long>(kAmdRawArenaAlignBytes));
            if (st == Status::kSuccess) {
                st = SetError(FromHal(unmap_hr),
                              "WarmDedicatedRawArenaHugeSlicesLocked: unmap_va_range failed");
            }
            slice_ok = false;
        }

        if (!slice_ok) {
            break;
        }

        rec->warmed_slice_bases.push_back(slice_base);
    }

    auto free_hr = amd::hal::free_object(g_ctx.fd_ctl, g_ctx.root, g_ctx.parent, warm_handle);
    if (free_hr != amd::hal::HalResult::SUCCESS && st == Status::kSuccess) {
        st = SetError(FromHal(free_hr),
                      "WarmDedicatedRawArenaHugeSlicesLocked: free_object failed");
    }

    return st;
}

Status BuildKernelLeafQwords(const MemHandle& handle,
                             size_t handle_offset_pages,
                             size_t num_pages,
                             std::vector<uint64_t>* out_qwords,
                             amd::hal::PteTemplate* out_template = nullptr) {
    if (out_qwords == nullptr) {
        return SetError(Status::kInternalError, "BuildKernelLeafQwords: null output");
    }

    amd::hal::AmdBackendState* state = amd::hal::get_backend_state();
    if (state == nullptr || !state->gpgt.valid || !state->gpgt.is_flat) {
        return Status::kNotImplemented;
    }

    constexpr uint32_t kAmdMapFlagsRwx = (1u << 1) | (1u << 2) | (1u << 3);
    constexpr uint64_t kAmdPdb0LeafCanonicalXorDelta = 0x20000000500ULL;

    amd::hal::PteTemplate tpl = {};
    auto hr = amd::hal::query_pte_template(g_ctx.fd_ctl,
                                           static_cast<amd::hal::Handle>(handle.backend_handle),
                                           static_cast<amd::hal::U64>(handle.page_size),
                                           state->gpgt.leaf_level,
                                           kAmdMapFlagsRwx,
                                           &tpl);
    if (hr != amd::hal::HalResult::SUCCESS) {
        return SetError(FromHal(hr), "BuildKernelLeafQwords: query_pte_template failed");
    }

    /*
     * Current GFX9/PDB0 canonical live entries differ from the synthetic
     * query_pte_template result by a stable xor delta. Keep this workaround
     * tightly scoped to the observed 2MB/PDB0 path while we derive the exact
     * canonical flag semantics from KMD.
     */
    const bool apply_pdb0_2mb_fix =
        (handle.page_size == (2ULL * 1024ULL * 1024ULL)) &&
        (state->gpgt.leaf_level == 2) &&
        (tpl.leaf_level == 2);

    out_qwords->resize(num_pages);
    for (size_t i = 0; i < num_pages; ++i) {
        (*out_qwords)[i] = tpl.first_qword +
                           (handle_offset_pages + i) * tpl.stride_qword;
        if (apply_pdb0_2mb_fix) {
            (*out_qwords)[i] ^= kAmdPdb0LeafCanonicalXorDelta;
        }
    }

    if (!handle.host_pte_qwords.empty() && handle_offset_pages < handle.host_pte_qwords.size()) {
        LOG_DEBUG("BuildKernelLeafQwords: handle=%llu shadow_leaf_level=%u target_leaf_level=%u page_size=0x%zx host_q0=0x%llx kernel_q0=0x%llx stride=0x%llx rwx=%u pdb0_fix=%u",
                  static_cast<unsigned long long>(handle.backend_handle),
                  tpl.leaf_level, state->gpgt.leaf_level, handle.page_size,
                  static_cast<unsigned long long>(handle.host_pte_qwords[handle_offset_pages]),
                  static_cast<unsigned long long>((*out_qwords)[0]),
                  static_cast<unsigned long long>(tpl.stride_qword),
                  static_cast<unsigned>(kAmdMapFlagsRwx),
                  static_cast<unsigned>(apply_pdb0_2mb_fix));
    }

    if (out_template != nullptr) {
        *out_template = tpl;
    }
    return Status::kSuccess;
}

void LogShadowEntryReadback(const char* tag,
                            CUdeviceptr gpgt_va,
                            size_t start_va_idx,
                            uint32_t entry_qwords,
                            const uint64_t* expected_qwords,
                            size_t expected_count) {
    if (gpgt_va == 0 || entry_qwords == 0 || expected_qwords == nullptr || expected_count == 0) {
        return;
    }

    const size_t read_count = expected_count;
    std::vector<uint64_t> shadow(read_count, 0);
    const auto* src = reinterpret_cast<const void*>(
        static_cast<uintptr_t>(VA(gpgt_va) + start_va_idx * entry_qwords * sizeof(uint64_t)));
    uint64_t* staging_dev = nullptr;
    hipError_t hip_err = hipMalloc(&staging_dev, read_count * sizeof(uint64_t));
    if (hip_err != hipSuccess) {
        LOG_WARN("%s: shadow readback staging alloc failed at idx=%zu: %s (%d)",
                 tag, start_va_idx, hipGetErrorString(hip_err), static_cast<int>(hip_err));
        return;
    }

    hip_err = custom::copy_qwords(reinterpret_cast<const uint64_t*>(src),
                                  staging_dev, read_count, nullptr);
    if (hip_err == hipSuccess) hip_err = hipDeviceSynchronize();
    if (hip_err == hipSuccess) {
        hip_err = hipMemcpy(shadow.data(), staging_dev, read_count * sizeof(uint64_t),
                            hipMemcpyDeviceToHost);
    }
    (void)hipFree(staging_dev);
    if (hip_err != hipSuccess) {
        LOG_WARN("%s: shadow readback failed at idx=%zu: %s (%d)",
                 tag, start_va_idx, hipGetErrorString(hip_err), static_cast<int>(hip_err));
        return;
    }

    for (size_t i = 0; i < read_count; ++i) {
        const size_t shadow_idx = start_va_idx + (i / std::max<size_t>(1, entry_qwords));
        const size_t qword_idx = i % std::max<size_t>(1, entry_qwords);
        if (shadow[i] != expected_qwords[i]) {
            LOG_WARN("%s: shadow[%zu] q%zu expected=0x%llx read=0x%llx MISMATCH",
                     tag, shadow_idx, qword_idx,
                     static_cast<unsigned long long>(expected_qwords[i]),
                     static_cast<unsigned long long>(shadow[i]));
        }
    }
}

bool IsAligned(size_t size, size_t alignment) {
    return alignment != 0 && (size % alignment == 0);
}

bool IsSupportedPageSize(size_t page_size) {
    return page_size == 4096ULL || page_size == 2ULL * 1024ULL * 1024ULL;
}

size_t PageTableDepthFromPageSize(size_t page_size) {
    if (page_size == 2ULL * 1024ULL * 1024ULL) {
        return 5;
    }
    if (page_size == 4096ULL) {
        return 6;
    }
    return 0;
}

Status ValidatePageGeometry(size_t page_size) {
    if (!IsSupportedPageSize(page_size)) {
        return SetError(Status::kInvalidParam,
                        "unsupported page_size (supported: 2MB default, or 4KB)");
    }
    const size_t shift = (page_size == 4096ULL) ? 12ULL : 21ULL;
    if ((1ULL << shift) != page_size) {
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

Status FromHal(amd::hal::HalResult r) {
    using amd::hal::HalResult;
    switch (r) {
        case HalResult::SUCCESS:
            return Status::kSuccess;
        case HalResult::ERR_INVALID_PARAM:
            return Status::kInvalidParam;
        case HalResult::ERR_IOCTL_FAILED:
        case HalResult::ERR_KMD_ERROR:
            return Status::kDriverError;
        case HalResult::ERR_NOT_IMPLEMENTED:
        default:
            return Status::kNotImplemented;
    }
}

Status EnsureContext() {
    if (g_ctx.initialized) {
        return Status::kSuccess;
    }

    int fd_ctl = -1;
    int fd_uvm = -1;

    /*
     * Find the DRM render-node fd that HIP/ROCr already opened.
     * KFD acquires the GPU VM from this fd via AMDKFD_IOC_ACQUIRE_VM,
     * so our VA mappings MUST go through the same fd to be in the
     * same VM as GPU shaders.
     */
    {
        DIR* d = opendir("/proc/self/fd");
        if (d) {
            struct dirent* ent;
            while ((ent = readdir(d)) != NULL) {
                if (ent->d_name[0] == '.') continue;
                char fdpath[272], link[256];
                snprintf(fdpath, sizeof(fdpath), "/proc/self/fd/%s", ent->d_name);
                ssize_t n = readlink(fdpath, link, sizeof(link) - 1);
                if (n < 0) continue;
                link[n] = 0;
                if (!strstr(link, "renderD")) continue;
                const char* base = strrchr(link, '/');
                if (!base) continue;
                ++base;
                char sysfs[256];
                snprintf(sysfs, sizeof(sysfs), "/sys/class/drm/%s/device/vendor", base);
                FILE* f = fopen(sysfs, "r");
                if (!f) continue;
                unsigned vendor = 0;
                if (fscanf(f, "%x", &vendor) != 1) { fclose(f); continue; }
                fclose(f);
                if (vendor != 0x1002) continue;
                fd_ctl = atoi(ent->d_name);
                LOG_DEBUG("EnsureContext: reusing HIP runtime's AMD DRM fd=%d (%s)",
                          fd_ctl, link);
                break;
            }
            closedir(d);
        }
    }

    /* Fallback: open our own fd */
    if (fd_ctl < 0) {
        for (int i = 128; i < 192; ++i) {
            char sysfs[128], path[64];
            snprintf(sysfs, sizeof(sysfs), "/sys/class/drm/renderD%d/device/vendor", i);
            FILE* f = fopen(sysfs, "r");
            if (!f) continue;
            unsigned vendor = 0;
            if (fscanf(f, "%x", &vendor) != 1) { fclose(f); continue; }
            fclose(f);
            if (vendor != 0x1002) continue;
            snprintf(path, sizeof(path), "/dev/dri/renderD%d", i);
            fd_ctl = open(path, O_RDWR | O_CLOEXEC);
            if (fd_ctl >= 0) {
                LOG_INFO("EnsureContext: opened new AMD render node %s (fd=%d)",
                         path, fd_ctl);
                break;
            }
        }
        if (fd_ctl < 0) {
            return SetError(Status::kDriverError,
                            "EnsureContext: cannot find AMD DRM render node");
        }
    }
    fd_uvm = fd_ctl;

    // If we have at least one valid fd, proceed
    if (fd_ctl < 0) {
        return SetError(Status::kDriverError, "EnsureContext: no AMD GPU device found");
    }

    int check_fd = (fd_uvm >= 0) ? fd_uvm : fd_ctl;

    amd::hal::Handle root = 0;
    amd::hal::Handle parent = 0;
    auto hr = amd::hal::get_device_handles(check_fd, &root, &parent);
    if (hr != amd::hal::HalResult::SUCCESS) {
        return FromHal(hr);
    }

    amd::hal::AmdUuid uuid{};
    hr = amd::hal::get_gpu_uuid(check_fd, root, parent, &uuid);
    if (hr != amd::hal::HalResult::SUCCESS) {
        return FromHal(hr);
    }

    g_ctx.fd_ctl = (fd_ctl >= 0) ? fd_ctl : check_fd;
    g_ctx.fd_uvm = (fd_uvm >= 0) ? fd_uvm : check_fd;
    g_ctx.root = root;
    g_ctx.parent = parent;
    g_ctx.uuid = uuid;
    g_ctx.initialized = true;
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
    if (VA(va) >= VA(rec.base) && (VA(va) + size_bytes) <= (VA(rec.base) + rec.size_bytes)) {
        return &rec;
    }
    return nullptr;
}

// =========================================================================
// EnsureVaRangeAndPgtLocked — ensure VA range + page tables are ready
// Must be called with g_mutex held.
// =========================================================================
Status EnsureVaRangeAndPgtLocked(VaRecord* rec, size_t page_size, const char* tag) {
    if (rec == nullptr || page_size == 0) {
        return SetError(Status::kInvalidParam, "EnsureVaRangeAndPgtLocked: invalid params");
    }

    // Ensure external range exists
    if (!rec->external_range_created) {
        auto hr = amd::hal::reserve_va_addr(
            g_ctx.fd_uvm, VA(rec->base), rec->size_bytes);
        if (hr != amd::hal::HalResult::SUCCESS) {
            LOG_WARN("%s: reserve_va_addr failed, VA may already be managed by runtime", tag);
            // On AMD, HIP runtime may already manage this VA — continue anyway
        }
        rec->external_range_created = true;
    }

    // Ensure page tables exist
    if (!rec->pgt_created) {
        rec->page_size = page_size;
        size_t entries_per_pt = 512;
        size_t pgt_coverage = entries_per_pt * page_size;
        size_t pgt_num = CeilDiv(rec->size_bytes, pgt_coverage);
        rec->pgt_phys.resize(pgt_num);

        auto hr = amd::hal::create_pgt_for_va(
            g_ctx.fd_uvm, g_ctx.fd_ctl, g_ctx.uuid, g_ctx.root, 1,
            VA(rec->base), rec->size_bytes, 0,
            reinterpret_cast<amd::hal::U64>(rec->pgt_phys.data()),
            &rec->pgt_aperture, static_cast<amd::hal::U32>(pgt_num),
            static_cast<amd::hal::U32>(page_size));
        if (hr != amd::hal::HalResult::SUCCESS) {
            return SetError(Status::kNotImplemented,
                            "EnsureVaRangeAndPgtLocked: gPGT export unavailable");
        }

        rec->pgt_created = true;
        amd::hal::AmdBackendState* state = amd::hal::get_backend_state();
        if (state && state->gpgt.valid && state->gpgt.dev_ptr != nullptr) {
            rec->gpgt_is_flat = state->gpgt.is_flat;
            if (rec->gpgt_is_flat) {
                LOG_INFO("%s: FLAT gPGT at %p (leaves=%u, "
                         "entries_per_leaf=%u, leaf_cov=0x%llx), "
                         "GPU-side pte_pop ENABLED",
                         tag, state->gpgt.dev_ptr,
                         state->gpgt.num_leaves,
                         state->gpgt.entries_per_leaf,
                         (unsigned long long)state->gpgt.leaf_coverage);
            } else {
                LOG_WARN("%s: PD BO at %p but NOT flat; pure OSDI map path disabled",
                         tag, state->gpgt.dev_ptr);
            }
        } else {
            return SetError(Status::kNotImplemented,
                            "EnsureVaRangeAndPgtLocked: missing GPU-visible gPGT mapping");
        }
    }

    return Status::kSuccess;
}

// =========================================================================
// ExportUserPageTableLocked — export gPGT for GPU-side PTE writes
// Must be called with g_mutex held.
// =========================================================================
Status ExportUserPageTableLocked(VaRecord* rec, const MemHandle& handle,
                                 const char* tag, size_t* out_gpgt_map_size) {
    if (rec == nullptr) {
        return SetError(Status::kInvalidParam, "ExportUserPageTableLocked: null record");
    }
    if (handle.backend_handle == 0 || handle.page_size == 0) {
        return SetError(Status::kInvalidParam, "ExportUserPageTableLocked: invalid handle");
    }
    if (!rec->pgt_created || rec->pgt_phys.empty()) {
        return SetError(Status::kInvalidParam, "ExportUserPageTableLocked: missing pgt");
    }

    if (!rec->gpgt_mapped || !rec->gpgt_is_flat) {
        Status warm_st = WarmDedicatedRawArenaHugeSlicesLocked(rec, tag);
        if (warm_st != Status::kSuccess) {
            return warm_st;
        }

        // Use the HAL to expose the GPU page table (PD BO) to userspace
        auto hr = amd::hal::expose_usr_pgt(
            g_ctx.fd_uvm, g_ctx.fd_ctl, g_ctx.uuid, g_ctx.root,
            static_cast<amd::hal::Handle>(handle.backend_handle),
            1,
            VA(rec->base),
            rec->size_bytes,
            0,
            reinterpret_cast<amd::hal::U64>(rec->pgt_phys.data()),
            rec->pgt_aperture,
            static_cast<amd::hal::U32>(rec->pgt_phys.size()));
        if (hr != amd::hal::HalResult::SUCCESS) {
            return SetError(FromHal(hr), "ExportUserPageTableLocked: expose_usr_pgt failed");
        }

        // Get the gPGT device pointer from the backend state
        amd::hal::AmdBackendState* state = amd::hal::get_backend_state();
        if (state && state->gpgt.valid) {
            rec->gpgt_va = reinterpret_cast<CUdeviceptr>(state->gpgt.dev_ptr);
            rec->gpgt_map_size = state->gpgt.map_size;
            rec->gpgt_size = state->gpgt.map_size;
            rec->gpgt_mapped = true;
            rec->gpgt_external_range_created = true;
            rec->gpgt_is_flat = state->gpgt.is_flat;

        } else {
            return SetError(Status::kDriverError,
                            "ExportUserPageTableLocked: backend gPGT state not valid");
        }
    }

    if (!rec->gpgt_is_flat) {
        return SetError(Status::kNotImplemented,
                        "ExportUserPageTableLocked: requires flat gPGT bootstrap path");
    }

    if (out_gpgt_map_size != nullptr) {
        *out_gpgt_map_size = rec->gpgt_map_size;
    }
    return Status::kSuccess;
}

// =========================================================================
// Scratch buffer management for PTE payload H2D
// =========================================================================
Status EnsureScratchBuffer(size_t needed_bytes) {
    std::lock_guard<std::mutex> lock(g_scratch_mutex);
    if (g_scratch_dev && g_scratch_size >= needed_bytes) {
        return Status::kSuccess;
    }
    if (g_scratch_dev) {
        (void)hipFree(g_scratch_dev);
        g_scratch_dev = nullptr;
        g_scratch_size = 0;
    }
    // Round up to at least 1MB to amortize allocations
    size_t alloc_size = std::max(needed_bytes, (size_t)(1024 * 1024));
    hipError_t err = hipMalloc(&g_scratch_dev, alloc_size);
    if (err != hipSuccess) {
        LOG_ERROR("EnsureScratchBuffer: hipMalloc(%zu) failed: %s",
                  alloc_size, hipGetErrorString(err));
        return SetError(Status::kDriverError, "EnsureScratchBuffer: hipMalloc failed");
    }
    g_scratch_size = alloc_size;
    return Status::kSuccess;
}

// Compute the leaf PTE start index within the gPGT for a given VA
bool ComputeLeafStartIndex(CUdeviceptr va, CUdeviceptr range_base,
                           size_t page_size, size_t* out_start_idx) {
    if (page_size == 0 || out_start_idx == nullptr) return false;

    amd::hal::AmdBackendState* state = amd::hal::get_backend_state();
    if (state != nullptr && state->gpgt.valid && state->gpgt.is_flat &&
        state->gpgt.leaf_coverage != 0 && state->gpgt.entries_per_leaf != 0) {
        const uint64_t va_u64 = VA(va);
        const uint64_t first_leaf_start =
            state->gpgt.target_va_start & ~(state->gpgt.leaf_coverage - 1);
        if (va_u64 < first_leaf_start) return false;

        const uint64_t leaf_ordinal = (va_u64 - first_leaf_start) / state->gpgt.leaf_coverage;
        if (leaf_ordinal >= state->gpgt.num_leaves) return false;

        const uint64_t in_leaf_offset = (va_u64 - first_leaf_start) % state->gpgt.leaf_coverage;
        const uint64_t slot = in_leaf_offset / page_size;
        if (slot >= state->gpgt.entries_per_leaf) return false;

        *out_start_idx = static_cast<size_t>(leaf_ordinal * state->gpgt.entries_per_leaf + slot);
        LOG_DEBUG("ComputeLeafStartIndex: va=0x%llx first_leaf_start=0x%llx leaf_ord=%llu slot=%llu idx=%zu page_size=0x%zx leaf_cov=0x%llx",
                  static_cast<unsigned long long>(va_u64),
                  static_cast<unsigned long long>(first_leaf_start),
                  static_cast<unsigned long long>(leaf_ordinal),
                  static_cast<unsigned long long>(slot),
                  *out_start_idx, page_size,
                  static_cast<unsigned long long>(state->gpgt.leaf_coverage));
        return true;
    }

    size_t offset = static_cast<size_t>(VA(va) - VA(range_base));
    *out_start_idx = offset / page_size;
    return true;
}

bool GetFlatGpgtSlotCoverage(size_t* out_slot_coverage) {
    if (out_slot_coverage == nullptr) {
        return false;
    }

    amd::hal::AmdBackendState* state = amd::hal::get_backend_state();
    if (state == nullptr || !state->gpgt.valid || !state->gpgt.is_flat ||
        state->gpgt.leaf_coverage == 0 || state->gpgt.entries_per_leaf == 0) {
        return false;
    }

    *out_slot_coverage = static_cast<size_t>(
        state->gpgt.leaf_coverage / state->gpgt.entries_per_leaf);
    return *out_slot_coverage != 0;
}

Status RequireFlatGpgtPageGranule(size_t page_size, const char* tag) {
    size_t slot_coverage = 0;
    if (!GetFlatGpgtSlotCoverage(&slot_coverage)) {
        return Status::kSuccess;
    }
    amd::hal::AmdBackendState* state = amd::hal::get_backend_state();
    LOG_DEBUG("%s: flat gPGT slot_coverage=0x%zx page_size=0x%zx leaf_level=%u leaves=%u leaf_cov=0x%llx entries=%u",
              tag ? tag : "RequireFlatGpgtPageGranule",
              slot_coverage, page_size,
              state ? state->gpgt.leaf_level : 0,
              state ? state->gpgt.num_leaves : 0,
              static_cast<unsigned long long>(state ? state->gpgt.leaf_coverage : 0),
              state ? state->gpgt.entries_per_leaf : 0);
    if (slot_coverage == page_size) {
        return Status::kSuccess;
    }

    LOG_WARN("%s: flat gPGT slot coverage mismatch: slot=0x%zx page=0x%zx leaf_level=%u leaves=%u leaf_cov=0x%llx",
             tag ? tag : "RequireFlatGpgtPageGranule",
             slot_coverage, page_size,
             state ? state->gpgt.leaf_level : 0,
             state ? state->gpgt.num_leaves : 0,
             static_cast<unsigned long long>(state ? state->gpgt.leaf_coverage : 0));
    return SetError(Status::kNotImplemented,
                    "flat gPGT slot coverage does not match requested page_size");
}

}  // namespace

// =========================================================================
// Public API: Error handling and mode control
// =========================================================================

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
    *out = MapProfileInfo{};
    return false;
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

// =========================================================================
// VA lifecycle
// =========================================================================

Status MemAddressReserve(size_t size_bytes, size_t alignment, CUdeviceptr* out_va) {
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

    if (ShouldUseDedicatedRawArena(alignment)) {
        std::lock_guard<std::mutex> lock(g_mutex);
        if (InitDedicatedRawArenaLocked()) {
            CUdeviceptr arena_va = 0;
            size_t arena_span_bytes = 0;
            if (AllocateFromDedicatedRawArenaLocked(size_bytes, alignment,
                                                   &arena_va, &arena_span_bytes)) {
                VaRecord rec;
                rec.base = arena_va;
                rec.size_bytes = size_bytes;
                rec.page_size = alignment;
                rec.from_raw_arena = true;
                rec.raw_arena_span_bytes = arena_span_bytes;
                rec.external_range_created = true;
                g_va_records[arena_va] = std::move(rec);
                *out_va = arena_va;
                LOG_DEBUG("MemAddressReserve: raw arena va=0x%llx size=%zu alignment=%zu span=0x%zx",
                          static_cast<unsigned long long>(VA(arena_va)),
                          size_bytes, alignment, arena_span_bytes);
                return Status::kSuccess;
            }
            LOG_WARN("MemAddressReserve: dedicated AMD raw arena exhausted for size=0x%zx alignment=0x%zx; falling back",
                     size_bytes, alignment);
        }
    }

    // Use HIP VMM to reserve VA; let runtime choose the address
    void* ptr = nullptr;
    hipError_t err = hipMemAddressReserve(&ptr, size_bytes, alignment, nullptr, 0);
    if (err != hipSuccess) {
        LOG_ERROR("MemAddressReserve: hipMemAddressReserve failed: %s",
                  hipGetErrorString(err));
        return SetError(Status::kDriverError, "MemAddressReserve: hipMemAddressReserve failed");
    }

    CUdeviceptr va = reinterpret_cast<CUdeviceptr>(ptr);

    VaRecord rec;
    rec.base = va;
    rec.size_bytes = size_bytes;
    rec.external_range_created = true;

    std::lock_guard<std::mutex> lock(g_mutex);
    g_va_records[va] = std::move(rec);
    *out_va = va;

    LOG_DEBUG("MemAddressReserve: va=0x%llx size=%zu alignment=%zu",
              (unsigned long long)va, size_bytes, alignment);
    return Status::kSuccess;
}

Status MemAddressReserveEx(size_t size_bytes, size_t alignment,
                           bool /*map_dummy_for_cuda_runtime*/,
                           CUdeviceptr* out_va) {
    // AMD doesn't need dummy mapping for runtime compatibility
    // (HIP runtime is more permissive than CUDA runtime about unmanaged VAs)
    return MemAddressReserve(size_bytes, alignment, out_va);
}

Status MemAddressFree(CUdeviceptr va, size_t size_bytes) {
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

    bool external_release_ok = true;
    if (rec_copy.external_range_created) {
        hipError_t err = hipMemAddressFree(reinterpret_cast<void*>(va), size_bytes);
        if (err != hipSuccess) {
            LOG_WARN("MemAddressFree: hipMemAddressFree failed: %s",
                     hipGetErrorString(err));
            external_release_ok = false;
        }
    }
    if (rec_copy.from_raw_arena && external_release_ok) {
        std::lock_guard<std::mutex> lock(g_mutex);
        const size_t arena_span_bytes =
            (rec_copy.raw_arena_span_bytes != 0) ? rec_copy.raw_arena_span_bytes : size_bytes;
        FreeToDedicatedRawArenaLocked(va, arena_span_bytes);
    }
    return Status::kSuccess;
}

// =========================================================================
// Page table eager creation
// =========================================================================

Status MemPageTableEagerCreate(CUdeviceptr va, size_t size_bytes, size_t page_size) {
    UMD_API_ENTRY(__func__);
    if (va == 0 || size_bytes == 0 || page_size == 0) {
        return SetError(Status::kInvalidParam, "MemPageTableEagerCreate: invalid params");
    }
    if (!IsAligned(size_bytes, page_size)) {
        return SetError(Status::kInvalidParam, "MemPageTableEagerCreate: size not aligned");
    }
    Status geo = ValidatePageGeometry(page_size);
    if (geo != Status::kSuccess) {
        return SetError(geo, "MemPageTableEagerCreate: invalid page geometry");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemPageTableEagerCreate: failed to init context");
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    VaRecord* rec = FindRecord(va, size_bytes);
    if (rec == nullptr) {
        return SetError(Status::kInvalidParam, "MemPageTableEagerCreate: unknown VA");
    }

    return EnsureVaRangeAndPgtLocked(rec, page_size, "MemPageTableEagerCreate");
}

// =========================================================================
// Export user page table (gPGT)
// =========================================================================

Status MemExportUserPageTable(CUdeviceptr va, size_t size_bytes,
                              const MemHandle& handle,
                              CUdeviceptr* out_gpgt_va,
                              size_t* out_gpgt_map_size) {
    UMD_API_ENTRY(__func__);
    if (va == 0 || size_bytes == 0 || out_gpgt_va == nullptr) {
        return SetError(Status::kInvalidParam, "MemExportUserPageTable: invalid params");
    }
    if (handle.page_size == 0 || handle.backend_handle == 0) {
        return SetError(Status::kInvalidParam, "MemExportUserPageTable: invalid handle");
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
    } else if (rec->page_size != handle.page_size) {
        return SetError(Status::kInvalidParam,
                        "MemExportUserPageTable: page size mismatch");
    }

    Status pst = EnsureVaRangeAndPgtLocked(rec, rec->page_size,
                                           "MemExportUserPageTable");
    if (pst != Status::kSuccess) return pst;

    // gPGT export requires the MOON PD BO kernel patch.
    if (!rec->pgt_created) {
        return SetError(Status::kNotImplemented,
                        "MemExportUserPageTable: gPGT unavailable (MOON PD BO ioctl not present)");
    }

    Status est = ExportUserPageTableLocked(rec, handle,
                                           "MemExportUserPageTable",
                                           out_gpgt_map_size);
    if (est != Status::kSuccess) return est;

    *out_gpgt_va = rec->gpgt_va;
    return Status::kSuccess;
}

// =========================================================================
// Memory object creation
// =========================================================================

Status MemCreateWithPFN(size_t size_bytes, size_t page_size, MemHandle* out_handle) {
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

    amd::hal::Handle mem = 0;
    auto hr = amd::hal::alloc_video_mem(g_ctx.fd_ctl, g_ctx.root, g_ctx.parent, 0,
                                        size_bytes, page_size, &mem);
    if (hr != amd::hal::HalResult::SUCCESS) {
        return SetError(FromHal(hr), "MemCreateWithPFN: alloc_video_mem failed");
    }

    size_t num_pages = size_bytes / page_size;
    std::vector<uint64_t> host_ptes(num_pages);
    hr = amd::hal::make_pte_for_pa(g_ctx.fd_uvm, g_ctx.fd_ctl, g_ctx.uuid, g_ctx.root,
                                   1, mem, size_bytes, page_size,
                                   reinterpret_cast<amd::hal::U64>(host_ptes.data()),
                                   host_ptes.size() * sizeof(uint64_t));
    if (hr != amd::hal::HalResult::SUCCESS) {
        amd::hal::free_object(g_ctx.fd_ctl, g_ctx.root, g_ctx.parent, mem);
        return SetError(FromHal(hr), "MemCreateWithPFN: make_pte_for_pa failed");
    }

    out_handle->size_bytes = size_bytes;
    out_handle->page_size = page_size;
    out_handle->pte_size = 8;
    out_handle->backend_handle = mem;
    out_handle->backing_kind = MemBackingKind::kPayload;
    out_handle->contig_base_pfn = 0;
    out_handle->contig_page_count = 0;
    out_handle->contig_first_qwords[0] = 0;
    out_handle->contig_first_qwords[1] = 0;
    out_handle->contig_stride_qwords[0] = 0;
    out_handle->contig_stride_qwords[1] = 0;
    out_handle->host_pte_qwords = std::move(host_ptes);
    out_handle->map_payload_qwords.resize(num_pages);
    size_t page_shift = (page_size == 2ULL * 1024ULL * 1024ULL) ? 21 : 12;
    for (size_t i = 0; i < num_pages; ++i) {
        out_handle->map_payload_qwords[i] = out_handle->host_pte_qwords[i] >> page_shift;
    }

    LOG_DEBUG("MemCreateWithPFN: handle=%u size=%zu pages=%zu page_size=%zu",
              mem, size_bytes, num_pages, page_size);
    return Status::kSuccess;
}

Status MemCreateContig(size_t size_bytes, size_t page_size, MemHandle* out_handle) {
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

    // Allocate contiguous VRAM
    amd::hal::Handle mem = 0;
    auto hr = amd::hal::alloc_video_mem(g_ctx.fd_ctl, g_ctx.root, g_ctx.parent, 0,
                                        size_bytes, page_size, &mem);
    if (hr != amd::hal::HalResult::SUCCESS) {
        return SetError(FromHal(hr), "MemCreateContig: alloc_video_mem failed");
    }

    size_t num_pages = size_bytes / page_size;
    std::vector<uint64_t> first_pte(1);
    hr = amd::hal::make_pte_for_pa(g_ctx.fd_uvm, g_ctx.fd_ctl, g_ctx.uuid, g_ctx.root,
                                   1, mem, page_size, page_size,
                                   reinterpret_cast<amd::hal::U64>(first_pte.data()),
                                   first_pte.size() * sizeof(uint64_t));
    if (hr != amd::hal::HalResult::SUCCESS) {
        amd::hal::free_object(g_ctx.fd_ctl, g_ctx.root, g_ctx.parent, mem);
        return SetError(FromHal(hr), "MemCreateContig: make_pte_for_pa failed");
    }

    const uint64_t first_q0 = first_pte[0];
    const uint64_t stride_q0 = page_size;
    const size_t page_shift = (page_size == 2ULL * 1024ULL * 1024ULL) ? 21 : 12;

    out_handle->size_bytes = size_bytes;
    out_handle->page_size = page_size;
    out_handle->pte_size = 8;
    out_handle->backend_handle = mem;
    out_handle->backing_kind = MemBackingKind::kContigRun;
    out_handle->contig_base_pfn = first_q0 >> page_shift;
    out_handle->contig_page_count = num_pages;
    out_handle->contig_first_qwords[0] = first_q0;
    out_handle->contig_first_qwords[1] = 0;
    out_handle->contig_stride_qwords[0] = stride_q0;
    out_handle->contig_stride_qwords[1] = 0;

    // Contiguous allocations use the DRM GEM VA map path or the contig PTE pop
    // kernel — no per-page payload needed.
    // host_pte_qwords and map_payload_qwords stay empty.

    LOG_DEBUG("MemCreateContig: handle=%u size=%zu pages=%zu first_q0=0x%llx stride=0x%llx",
              mem, size_bytes, num_pages,
              (unsigned long long)first_q0, (unsigned long long)stride_q0);
    return Status::kSuccess;
}

Status MemRelease(MemHandle* handle) {
    UMD_API_ENTRY(__func__);
    if (handle == nullptr) {
        return SetError(Status::kInvalidParam, "MemRelease: invalid handle");
    }
    if (handle->backend_handle == 0) {
        handle->map_payload_qwords.clear();
        handle->host_pte_qwords.clear();
        handle->size_bytes = 0;
        handle->page_size = 0;
        return Status::kSuccess;
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemRelease: failed to init context");
    }

    auto hr = amd::hal::free_object(g_ctx.fd_ctl, g_ctx.root, g_ctx.parent,
                                    static_cast<amd::hal::Handle>(handle->backend_handle));
    if (hr != amd::hal::HalResult::SUCCESS) {
        return SetError(FromHal(hr), "MemRelease: free_object failed");
    }

    handle->map_payload_qwords.clear();
    handle->host_pte_qwords.clear();
    handle->size_bytes = 0;
    handle->page_size = 0;
    handle->backend_handle = 0;
    return Status::kSuccess;
}

Status MemHandleClone(const MemHandle& src, MemHandle* dst) {
    UMD_API_ENTRY(__func__);
    if (dst == nullptr) {
        return SetError(Status::kInvalidParam, "MemHandleClone: invalid dst");
    }
    dst->size_bytes = src.size_bytes;
    dst->page_size = src.page_size;
    dst->pte_size = src.pte_size;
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

// =========================================================================
// OSDI mapping path — PTE pop kernels
// =========================================================================

Status MemMapAsync(CUdeviceptr va, size_t size_bytes, const MemHandle& handle,
                   size_t handle_offset_pages, CUstream stream,
                   const MemMapOptions& options) {
    return MemMapPtePopAsync(va, size_bytes, handle, handle_offset_pages, stream, options);
}

Status MemMapPtePop(CUdeviceptr va, size_t size_bytes, const MemHandle& handle,
                    size_t handle_offset_pages, const MemMapOptions& options) {
    UMD_API_ENTRY(__func__);
    if (va == 0 || size_bytes == 0) {
        return SetError(Status::kInvalidParam, "MemMapPtePop: invalid params");
    }
    if (!IsAligned(size_bytes, handle.page_size)) {
        return SetError(Status::kInvalidParam, "MemMapPtePop: size not aligned");
    }
    Status geo = ValidatePageGeometry(handle.page_size);
    if (geo != Status::kSuccess) {
        return SetError(geo, "MemMapPtePop: invalid page geometry");
    }
    if (handle.backend_handle == 0 || handle.page_size == 0) {
        return SetError(Status::kInvalidParam, "MemMapPtePop: invalid handle");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemMapPtePop: failed to init context");
    }

    size_t num_pages = size_bytes / handle.page_size;
    // Payload check only for non-contig handles (contig uses stride-based PTEs)
    if (handle.backing_kind != MemBackingKind::kContigRun &&
        handle_offset_pages + num_pages > handle.map_payload_qwords.size()) {
        return SetError(Status::kInvalidParam, "MemMapPtePop: handle offset out of range");
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    VaRecord* rec = FindRecord(va, size_bytes);
    if (rec == nullptr) {
        return SetError(Status::kInvalidParam, "MemMapPtePop: unknown VA");
    }
    if (rec->mapped && !options.allow_overwrite) {
        return SetError(Status::kInvalidParam, "MemMapPtePop: overwrite not allowed");
    }
    if (rec->page_size == 0) {
        rec->page_size = handle.page_size;
    } else if (rec->page_size != handle.page_size) {
        return SetError(Status::kInvalidParam, "MemMapPtePop: page size mismatch");
    }

    // Ensure VA range and page tables
    Status pst = EnsureVaRangeAndPgtLocked(rec, rec->page_size, "MemMapPtePop");
    if (pst != Status::kSuccess) return pst;

    // Export gPGT and ensure the flat bootstrap path is active.
    Status est = ExportUserPageTableLocked(rec, handle, "MemMapPtePop", nullptr);
    if (est != Status::kSuccess) return est;
    Status granule_st = RequireFlatGpgtPageGranule(handle.page_size, "MemMapPtePop");
    if (granule_st != Status::kSuccess) return granule_st;

    // Compute leaf start index
    size_t start_va_idx = 0;
    if (!ComputeLeafStartIndex(va, rec->base, handle.page_size, &start_va_idx)) {
        return SetError(Status::kInvalidParam, "MemMapPtePop: failed to compute leaf index");
    }

    uint32_t entry_qwords = static_cast<uint32_t>(handle.pte_size / sizeof(uint64_t));
    if (entry_qwords == 0) entry_qwords = 1;

    size_t page_shift = (handle.page_size == 2ULL * 1024ULL * 1024ULL) ? 21 : 12;

    // GFX9 PTE flags: Valid | System | Read | Write
    constexpr uint64_t pte_flags = (1ULL << 0) | (1ULL << 2) | (1ULL << 5) | (1ULL << 6);

    std::vector<uint64_t> kernel_qwords;
    const uint64_t* payload_src = handle.map_payload_qwords.data() + handle_offset_pages * entry_qwords;
    uint32_t kernel_page_shift = static_cast<uint32_t>(page_shift);
    uint64_t kernel_pte_flags = pte_flags;
    Status kts = BuildKernelLeafQwords(handle, handle_offset_pages, num_pages, &kernel_qwords);
    if (kts == Status::kSuccess) {
        payload_src = kernel_qwords.data();
        kernel_page_shift = 0;
        kernel_pte_flags = 0;
    } else {
        ClearLastError();
    }

    // Upload PTE payload to device scratch buffer
    size_t payload_bytes = num_pages * entry_qwords * sizeof(uint64_t);
    s = EnsureScratchBuffer(payload_bytes);
    if (s != Status::kSuccess) {
        return SetError(s, "MemMapPtePop: failed to allocate scratch buffer");
    }

    LOG_DEBUG("MemMapPtePop: H2D copy: src=%p dst=%p bytes=%zu pages=%zu entry_qwords=%u scratch_size=%zu",
              (const void*)payload_src, (const void*)g_scratch_dev, payload_bytes,
              num_pages, entry_qwords, g_scratch_size);
    hipError_t hip_err = hipMemcpy(g_scratch_dev, payload_src, payload_bytes, hipMemcpyHostToDevice);
    if (hip_err != hipSuccess) {
        LOG_ERROR("MemMapPtePop: hipMemcpy H2D failed: %s (%d), src=%p dst=%p bytes=%zu",
                  hipGetErrorString(hip_err), (int)hip_err,
                  (const void*)payload_src, (const void*)g_scratch_dev, payload_bytes);
        return SetError(Status::kDriverError, "MemMapPtePop: hipMemcpy H2D failed");
    }

    LOG_DEBUG("MemMapPtePop: va=0x%llx pages=%zu start_idx=%zu gpgt_va=0x%llx",
              (unsigned long long)va, num_pages, start_va_idx,
              (unsigned long long)rec->gpgt_va);

    // Launch PTE pop kernel on default stream
    hip_err = custom::pte_pop(
        reinterpret_cast<uint64_t*>(rec->gpgt_va),
        reinterpret_cast<const uint64_t*>(g_scratch_dev),
        start_va_idx, num_pages,
        kernel_page_shift, kernel_pte_flags,
        nullptr,  // default stream
        entry_qwords);
    if (hip_err != hipSuccess) {
        return SetError(Status::kDriverError, "MemMapPtePop: pte_pop kernel launch failed");
    }

    // Synchronize to ensure PTE writes complete
    hip_err = hipStreamSynchronize(nullptr);
    if (hip_err != hipSuccess) {
        return SetError(Status::kDriverError, "MemMapPtePop: hipStreamSynchronize failed");
    }

    LogShadowEntryReadback("MemMapPtePop", rec->gpgt_va, start_va_idx,
                           entry_qwords, payload_src,
                           std::min<size_t>(num_pages * entry_qwords, 4));

    // TLB flush if requested
    if (options.do_tlb_flush) {
        auto hr = amd::hal::tlb_flush(g_ctx.fd_uvm, g_ctx.uuid, 1,
                                      VA(va), size_bytes, 0,
                                      static_cast<amd::hal::U64>(handle.page_size));
        if (hr != amd::hal::HalResult::SUCCESS) {
            LOG_WARN("MemMapPtePop: tlb_flush failed (non-fatal)");
        }
    }

    rec->mapped = true;
    return Status::kSuccess;
}

Status MemMapPtePopContig(CUdeviceptr va, size_t size_bytes, const MemHandle& handle,
                          size_t handle_offset_pages, const MemMapOptions& options) {
    UMD_API_ENTRY(__func__);
    if (va == 0 || size_bytes == 0) {
        return SetError(Status::kInvalidParam, "MemMapPtePopContig: invalid params");
    }
    if (handle.backing_kind != MemBackingKind::kContigRun) {
        // Fall back to regular PtePop for non-contiguous handles
        return MemMapPtePop(va, size_bytes, handle, handle_offset_pages, options);
    }
    if (handle.page_size == 0 || handle.backend_handle == 0) {
        return SetError(Status::kInvalidParam, "MemMapPtePopContig: invalid handle");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemMapPtePopContig: failed to init context");
    }

    size_t num_pages = size_bytes / handle.page_size;
    uint32_t entry_qwords = static_cast<uint32_t>(handle.pte_size / sizeof(uint64_t));
    if (entry_qwords == 0) entry_qwords = 1;

    std::lock_guard<std::mutex> lock(g_mutex);
    VaRecord* rec = FindRecord(va, size_bytes);
    if (rec == nullptr) {
        return SetError(Status::kInvalidParam, "MemMapPtePopContig: unknown VA");
    }
    if (rec->page_size == 0) rec->page_size = handle.page_size;

    Status pst = EnsureVaRangeAndPgtLocked(rec, rec->page_size, "MemMapPtePopContig");
    if (pst != Status::kSuccess) return pst;

    Status est = ExportUserPageTableLocked(rec, handle, "MemMapPtePopContig", nullptr);
    if (est != Status::kSuccess) return est;
    Status granule_st = RequireFlatGpgtPageGranule(handle.page_size, "MemMapPtePopContig");
    if (granule_st != Status::kSuccess) return granule_st;

    size_t start_va_idx = 0;
    if (!ComputeLeafStartIndex(va, rec->base, handle.page_size, &start_va_idx)) {
        return SetError(Status::kInvalidParam, "MemMapPtePopContig: failed to compute leaf index");
    }

    std::vector<uint64_t> kernel_qwords;
    amd::hal::PteTemplate tpl = {};
    Status kts = BuildKernelLeafQwords(handle, handle_offset_pages, num_pages, &kernel_qwords, &tpl);
    if (kts == Status::kSuccess) {
        size_t payload_bytes = num_pages * entry_qwords * sizeof(uint64_t);
        s = EnsureScratchBuffer(payload_bytes);
        if (s != Status::kSuccess) {
            return SetError(s, "MemMapPtePopContig: failed to allocate scratch buffer");
        }
        hipError_t hip_err = hipMemcpy(g_scratch_dev, kernel_qwords.data(), payload_bytes, hipMemcpyHostToDevice);
        if (hip_err != hipSuccess) {
            return SetError(Status::kDriverError, "MemMapPtePopContig: hipMemcpy H2D failed");
        }

        hip_err = custom::pte_pop(
            reinterpret_cast<uint64_t*>(rec->gpgt_va),
            reinterpret_cast<const uint64_t*>(g_scratch_dev),
            start_va_idx, num_pages,
            0, 0,
            nullptr,
            entry_qwords);
        if (hip_err != hipSuccess) {
            return SetError(Status::kDriverError, "MemMapPtePopContig: kernel launch failed");
        }

        hip_err = hipStreamSynchronize(nullptr);
        if (hip_err != hipSuccess) {
            return SetError(Status::kDriverError, "MemMapPtePopContig: sync failed");
        }

        LogShadowEntryReadback("MemMapPtePopContig", rec->gpgt_va, start_va_idx,
                               entry_qwords, kernel_qwords.data(),
                               std::min<size_t>(kernel_qwords.size(), 4));

        if (options.do_tlb_flush) {
            amd::hal::tlb_flush(g_ctx.fd_uvm, g_ctx.uuid, 1,
                                VA(va), size_bytes, 0,
                                static_cast<amd::hal::U64>(handle.page_size));
        }

        rec->mapped = true;
        return Status::kSuccess;
    }
    ClearLastError();

    // Adjust first qword for handle offset
    uint64_t first_q0 = handle.contig_first_qwords[0] + handle_offset_pages * handle.contig_stride_qwords[0];
    uint64_t first_q1 = handle.contig_first_qwords[1] + handle_offset_pages * handle.contig_stride_qwords[1];

    LOG_DEBUG("MemMapPtePopContig: va=0x%llx pages=%zu start_idx=%zu first_q0=0x%llx stride=0x%llx",
              (unsigned long long)va, num_pages, start_va_idx,
              (unsigned long long)first_q0, (unsigned long long)handle.contig_stride_qwords[0]);

    hipError_t hip_err = custom::pte_pop_contig(
        reinterpret_cast<uint64_t*>(rec->gpgt_va),
        start_va_idx, num_pages,
        first_q0, first_q1,
        handle.contig_stride_qwords[0], handle.contig_stride_qwords[1],
        nullptr,  // default stream
        entry_qwords);
    if (hip_err != hipSuccess) {
        return SetError(Status::kDriverError, "MemMapPtePopContig: kernel launch failed");
    }

    hip_err = hipStreamSynchronize(nullptr);
    if (hip_err != hipSuccess) {
        return SetError(Status::kDriverError, "MemMapPtePopContig: sync failed");
    }

    if (options.do_tlb_flush) {
        amd::hal::tlb_flush(g_ctx.fd_uvm, g_ctx.uuid, 1,
                            VA(va), size_bytes, 0,
                            static_cast<amd::hal::U64>(handle.page_size));
    }

    rec->mapped = true;
    return Status::kSuccess;
}

Status MemMapPtePop2MBFast(CUdeviceptr va, const MemHandle& handle,
                           size_t handle_offset_pages, const MemMapOptions& options) {
    UMD_API_ENTRY(__func__);
    if (va == 0 || handle.page_size != 2ULL * 1024ULL * 1024ULL) {
        return SetError(Status::kInvalidParam, "MemMapPtePop2MBFast: invalid params or not 2MB");
    }
    if (handle.backend_handle == 0) {
        return SetError(Status::kInvalidParam, "MemMapPtePop2MBFast: invalid handle");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemMapPtePop2MBFast: failed to init context");
    }

    uint32_t entry_qwords = static_cast<uint32_t>(handle.pte_size / sizeof(uint64_t));
    if (entry_qwords == 0) entry_qwords = 1;

    std::lock_guard<std::mutex> lock(g_mutex);
    VaRecord* rec = FindRecord(va, handle.page_size);
    if (rec == nullptr) {
        return SetError(Status::kInvalidParam, "MemMapPtePop2MBFast: unknown VA");
    }
    if (rec->page_size == 0) rec->page_size = handle.page_size;

    Status pst = EnsureVaRangeAndPgtLocked(rec, rec->page_size, "MemMapPtePop2MBFast");
    if (pst != Status::kSuccess) return pst;

    Status est = ExportUserPageTableLocked(rec, handle, "MemMapPtePop2MBFast", nullptr);
    if (est != Status::kSuccess) return est;
    Status granule_st = RequireFlatGpgtPageGranule(handle.page_size, "MemMapPtePop2MBFast");
    if (granule_st != Status::kSuccess) return granule_st;

    size_t start_va_idx = 0;
    if (!ComputeLeafStartIndex(va, rec->base, handle.page_size, &start_va_idx)) {
        return SetError(Status::kInvalidParam, "MemMapPtePop2MBFast: failed to compute leaf index");
    }

    std::vector<uint64_t> kernel_qwords;
    Status kts = BuildKernelLeafQwords(handle, handle_offset_pages, 1, &kernel_qwords);
    if (kts == Status::kSuccess) {
        uint64_t q0 = kernel_qwords[0];
        hipError_t hip_err = custom::pte_pop_inline_single(
            reinterpret_cast<uint64_t*>(rec->gpgt_va),
            start_va_idx, q0, 0,
            nullptr,
            entry_qwords);
        if (hip_err != hipSuccess) {
            return SetError(Status::kDriverError, "MemMapPtePop2MBFast: kernel launch failed");
        }

        hip_err = hipStreamSynchronize(nullptr);
        if (hip_err != hipSuccess) {
            return SetError(Status::kDriverError, "MemMapPtePop2MBFast: sync failed");
        }

        LogShadowEntryReadback("MemMapPtePop2MBFast", rec->gpgt_va, start_va_idx,
                               entry_qwords, &q0, 1);

        if (options.do_tlb_flush) {
            amd::hal::tlb_flush(g_ctx.fd_uvm, g_ctx.uuid, 1,
                                VA(va), handle.page_size, 0,
                                static_cast<amd::hal::U64>(handle.page_size));
        }

        rec->mapped = true;
        return Status::kSuccess;
    }
    ClearLastError();

    // For single-page inline fast path, get the PTE qwords directly
    uint64_t q0 = 0, q1 = 0;
    if (handle.backing_kind == MemBackingKind::kContigRun) {
        q0 = handle.contig_first_qwords[0] + handle_offset_pages * handle.contig_stride_qwords[0];
        q1 = handle.contig_first_qwords[1] + handle_offset_pages * handle.contig_stride_qwords[1];
    } else if (handle_offset_pages < handle.host_pte_qwords.size()) {
        q0 = handle.host_pte_qwords[handle_offset_pages];
        q1 = (entry_qwords > 1 && handle_offset_pages * 2 + 1 < handle.host_pte_qwords.size())
             ? handle.host_pte_qwords[handle_offset_pages * 2 + 1] : 0;
    } else {
        return SetError(Status::kInvalidParam, "MemMapPtePop2MBFast: offset out of range");
    }

    hipError_t hip_err = custom::pte_pop_inline_single(
        reinterpret_cast<uint64_t*>(rec->gpgt_va),
        start_va_idx, q0, q1,
        nullptr,  // default stream
        entry_qwords);
    if (hip_err != hipSuccess) {
        return SetError(Status::kDriverError, "MemMapPtePop2MBFast: kernel launch failed");
    }

    hip_err = hipStreamSynchronize(nullptr);
    if (hip_err != hipSuccess) {
        return SetError(Status::kDriverError, "MemMapPtePop2MBFast: sync failed");
    }

    uint64_t expected_inline[2] = {q0, q1};
    LogShadowEntryReadback("MemMapPtePop2MBFast", rec->gpgt_va, start_va_idx,
                           entry_qwords, expected_inline,
                           static_cast<size_t>(entry_qwords));

    if (options.do_tlb_flush) {
        amd::hal::tlb_flush(g_ctx.fd_uvm, g_ctx.uuid, 1,
                            VA(va), handle.page_size, 0,
                            static_cast<amd::hal::U64>(handle.page_size));
    }

    rec->mapped = true;
    return Status::kSuccess;
}

Status MemMapPtePopAsync(CUdeviceptr va, size_t size_bytes, const MemHandle& handle,
                         size_t handle_offset_pages, CUstream stream,
                         const MemMapOptions& options) {
    UMD_API_ENTRY(__func__);
    if (va == 0 || size_bytes == 0) {
        return SetError(Status::kInvalidParam, "MemMapPtePopAsync: invalid params");
    }
    if (handle.page_size == 0 || handle.backend_handle == 0) {
        return SetError(Status::kInvalidParam, "MemMapPtePopAsync: invalid handle");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemMapPtePopAsync: failed to init context");
    }

    size_t num_pages = size_bytes / handle.page_size;
    uint32_t entry_qwords = static_cast<uint32_t>(handle.pte_size / sizeof(uint64_t));
    if (entry_qwords == 0) entry_qwords = 1;

    std::lock_guard<std::mutex> lock(g_mutex);
    VaRecord* rec = FindRecord(va, size_bytes);
    if (rec == nullptr) {
        return SetError(Status::kInvalidParam, "MemMapPtePopAsync: unknown VA");
    }
    if (rec->page_size == 0) rec->page_size = handle.page_size;

    Status pst = EnsureVaRangeAndPgtLocked(rec, rec->page_size, "MemMapPtePopAsync");
    if (pst != Status::kSuccess) return pst;

    Status est = ExportUserPageTableLocked(rec, handle, "MemMapPtePopAsync", nullptr);
    if (est != Status::kSuccess) return est;
    Status granule_st = RequireFlatGpgtPageGranule(handle.page_size, "MemMapPtePopAsync");
    if (granule_st != Status::kSuccess) return granule_st;

    size_t start_va_idx = 0;
    if (!ComputeLeafStartIndex(va, rec->base, handle.page_size, &start_va_idx)) {
        return SetError(Status::kInvalidParam, "MemMapPtePopAsync: failed to compute leaf index");
    }

    size_t page_shift = (handle.page_size == 2ULL * 1024ULL * 1024ULL) ? 21 : 12;
    constexpr uint64_t pte_flags = (1ULL << 0) | (1ULL << 2) | (1ULL << 5) | (1ULL << 6);

    std::vector<uint64_t> kernel_qwords;
    amd::hal::PteTemplate tpl = {};
    Status kts = BuildKernelLeafQwords(handle, handle_offset_pages, num_pages, &kernel_qwords, &tpl);
    if (kts == Status::kSuccess) {
        size_t payload_bytes = num_pages * entry_qwords * sizeof(uint64_t);
        s = EnsureScratchBuffer(payload_bytes);
        if (s != Status::kSuccess) return s;

        hipError_t hip_err = hipMemcpyAsync(g_scratch_dev, kernel_qwords.data(), payload_bytes,
                                            hipMemcpyHostToDevice, stream);
        if (hip_err != hipSuccess) {
            return SetError(Status::kDriverError, "MemMapPtePopAsync: hipMemcpyAsync H2D failed");
        }

        hip_err = custom::pte_pop(
            reinterpret_cast<uint64_t*>(rec->gpgt_va),
            reinterpret_cast<const uint64_t*>(g_scratch_dev),
            start_va_idx, num_pages,
            0, 0,
            stream, entry_qwords);
        if (hip_err != hipSuccess) {
            return SetError(Status::kDriverError, "MemMapPtePopAsync: pte_pop kernel launch failed");
        }

        rec->mapped = true;
        return Status::kSuccess;
    }
    ClearLastError();

    // For async path, use contiguous kernel if possible
    if (handle.backing_kind == MemBackingKind::kContigRun) {
        uint64_t first_q0 = handle.contig_first_qwords[0] + handle_offset_pages * handle.contig_stride_qwords[0];
        uint64_t first_q1 = handle.contig_first_qwords[1] + handle_offset_pages * handle.contig_stride_qwords[1];

        hipError_t hip_err = custom::pte_pop_contig(
            reinterpret_cast<uint64_t*>(rec->gpgt_va),
            start_va_idx, num_pages,
            first_q0, first_q1,
            handle.contig_stride_qwords[0], handle.contig_stride_qwords[1],
            stream, entry_qwords);
        if (hip_err != hipSuccess) {
            return SetError(Status::kDriverError, "MemMapPtePopAsync: contig kernel launch failed");
        }
    } else {
        // Upload payload then launch kernel on the specified stream
        size_t payload_bytes = num_pages * entry_qwords * sizeof(uint64_t);
        s = EnsureScratchBuffer(payload_bytes);
        if (s != Status::kSuccess) return s;

        const uint64_t* payload_src = handle.map_payload_qwords.data() + handle_offset_pages * entry_qwords;
        hipError_t hip_err = hipMemcpyAsync(g_scratch_dev, payload_src, payload_bytes, hipMemcpyHostToDevice, stream);
        if (hip_err != hipSuccess) {
            return SetError(Status::kDriverError, "MemMapPtePopAsync: hipMemcpyAsync H2D failed");
        }

        hip_err = custom::pte_pop(
            reinterpret_cast<uint64_t*>(rec->gpgt_va),
            reinterpret_cast<const uint64_t*>(g_scratch_dev),
            start_va_idx, num_pages,
            static_cast<uint32_t>(page_shift), pte_flags,
            stream, entry_qwords);
        if (hip_err != hipSuccess) {
            return SetError(Status::kDriverError, "MemMapPtePopAsync: pte_pop kernel launch failed");
        }
    }

    // Note: no sync for async path — caller is responsible for stream sync
    rec->mapped = true;
    return Status::kSuccess;
}

// =========================================================================
// Unmap
// =========================================================================

Status MemUnmap(CUdeviceptr va, size_t size_bytes, bool do_tlb_flush) {
    UMD_API_ENTRY(__func__);
    if (va == 0 || size_bytes == 0) {
        return SetError(Status::kInvalidParam, "MemUnmap: invalid params");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemUnmap: failed to init context");
    }

    size_t page_size = 0;
    bool can_zero_leafs = false;
    CUdeviceptr gpgt_va = 0;
    size_t entry_qwords = 1;
    size_t start_va_idx = 0;
    size_t zero_bytes = 0;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        VaRecord* rec = FindRecord(va, size_bytes);
        if (rec != nullptr) {
            page_size = rec->page_size;
            if (rec->mapped && rec->gpgt_is_flat && rec->gpgt_mapped &&
                rec->gpgt_va != 0 && page_size != 0 &&
                ComputeLeafStartIndex(va, rec->base, page_size, &start_va_idx)) {
                amd::hal::AmdBackendState* state = amd::hal::get_backend_state();
                if (state != nullptr && state->gpgt.pte_size != 0) {
                    entry_qwords = std::max<size_t>(1, state->gpgt.pte_size / sizeof(uint64_t));
                    zero_bytes = (size_bytes / page_size) * entry_qwords * sizeof(uint64_t);
                    gpgt_va = rec->gpgt_va;
                    can_zero_leafs = (zero_bytes != 0);
                }
            }
        }
    }

    if (can_zero_leafs) {
        auto* zero_dst = reinterpret_cast<void*>(
            static_cast<uintptr_t>(VA(gpgt_va) +
                                   start_va_idx * entry_qwords * sizeof(uint64_t)));
        hipError_t hip_err = hipMemset(zero_dst, 0, zero_bytes);
        if (hip_err != hipSuccess) {
            LOG_DEBUG("MemUnmap: gpu leaf zero failed, falling back to KMD unmap: %s",
                      hipGetErrorString(hip_err));
            can_zero_leafs = false;
        }
    }

    if (!can_zero_leafs) {
        auto hr = amd::hal::unmap_va_range(g_ctx.fd_uvm, VA(va),
                                           size_bytes, g_ctx.uuid);
        if (hr != amd::hal::HalResult::SUCCESS) {
            LOG_WARN("MemUnmap: unmap_va_range returned non-success (may be expected)");
        }
    }

    if (do_tlb_flush && page_size > 0) {
        auto hr = amd::hal::tlb_flush(g_ctx.fd_uvm, g_ctx.uuid, 1,
                                      VA(va), size_bytes, 0,
                                      static_cast<amd::hal::U64>(page_size));
        if (hr != amd::hal::HalResult::SUCCESS) {
            LOG_WARN("MemUnmap: tlb_flush failed (non-fatal)");
        }
    }

    std::lock_guard<std::mutex> lock(g_mutex);
    VaRecord* rec = FindRecord(va, size_bytes);
    if (rec != nullptr && rec->base == va && rec->size_bytes == size_bytes) {
        rec->mapped = false;
    }
    return Status::kSuccess;
}

Status MemTlbFlush(CUdeviceptr va, size_t size_bytes, size_t page_size) {
    UMD_API_ENTRY(__func__);
    if (va == 0 || size_bytes == 0 || page_size == 0) {
        return SetError(Status::kInvalidParam, "MemTlbFlush: invalid params");
    }
    if (!IsAligned(size_bytes, page_size)) {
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

    auto hr = amd::hal::tlb_flush(g_ctx.fd_uvm, g_ctx.uuid, 1,
                                  VA(va), size_bytes, 0,
                                  static_cast<amd::hal::U64>(page_size));
    if (hr != amd::hal::HalResult::SUCCESS) {
        return SetError(FromHal(hr), "MemTlbFlush: tlb_flush failed");
    }
    return Status::kSuccess;
}

Status MemUnmapAsync(CUdeviceptr va, size_t size_bytes, CUstream stream,
                     bool do_tlb_flush) {
    UMD_API_ENTRY(__func__);
    if (va == 0 || size_bytes == 0) {
        return SetError(Status::kInvalidParam, "MemUnmapAsync: invalid params");
    }

    Status s = EnsureContext();
    if (s != Status::kSuccess) {
        return SetError(s, "MemUnmapAsync: failed to init context");
    }

    size_t page_size = 0;
    bool can_zero_leafs = false;
    CUdeviceptr gpgt_va = 0;
    size_t entry_qwords = 1;
    size_t start_va_idx = 0;
    size_t zero_bytes = 0;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        VaRecord* rec = FindRecord(va, size_bytes);
        if (rec != nullptr) {
            page_size = rec->page_size;
            if (rec->mapped && rec->gpgt_is_flat && rec->gpgt_mapped &&
                rec->gpgt_va != 0 && page_size != 0 &&
                ComputeLeafStartIndex(va, rec->base, page_size, &start_va_idx)) {
                amd::hal::AmdBackendState* state = amd::hal::get_backend_state();
                if (state != nullptr && state->gpgt.pte_size != 0) {
                    entry_qwords = std::max<size_t>(1, state->gpgt.pte_size / sizeof(uint64_t));
                    zero_bytes = (size_bytes / page_size) * entry_qwords * sizeof(uint64_t);
                    gpgt_va = rec->gpgt_va;
                    can_zero_leafs = (zero_bytes != 0);
                }
            }
        }
    }

    if (!can_zero_leafs || stream == nullptr) {
        return MemUnmap(va, size_bytes, do_tlb_flush);
    }

    auto* zero_dst = reinterpret_cast<void*>(
        static_cast<uintptr_t>(VA(gpgt_va) +
                               start_va_idx * entry_qwords * sizeof(uint64_t)));
    hipError_t hip_err = hipMemsetAsync(zero_dst, 0, zero_bytes, stream);
    if (hip_err != hipSuccess) {
        LOG_WARN("MemUnmapAsync: async gpu leaf zero failed, falling back to sync path: %s",
                 hipGetErrorString(hip_err));
        return MemUnmap(va, size_bytes, do_tlb_flush);
    }

    if (do_tlb_flush && page_size > 0) {
        hip_err = hipStreamSynchronize(stream);
        if (hip_err != hipSuccess) {
            return SetError(Status::kDriverError, "MemUnmapAsync: stream sync before tlb_flush failed");
        }
        auto hr = amd::hal::tlb_flush(g_ctx.fd_uvm, g_ctx.uuid, 1,
                                      VA(va), size_bytes, 0,
                                      static_cast<amd::hal::U64>(page_size));
        if (hr != amd::hal::HalResult::SUCCESS) {
            LOG_WARN("MemUnmapAsync: tlb_flush failed (non-fatal)");
        }
    }

    {
        std::lock_guard<std::mutex> lock(g_mutex);
        VaRecord* rec = FindRecord(va, size_bytes);
        if (rec != nullptr && rec->base == va && rec->size_bytes == size_bytes) {
            rec->mapped = false;
        }
    }
    return Status::kSuccess;
}

Status MemTestCrossSem(CUstream /*stream*/, uint32_t /*signal_value*/) {
    // AMD does not use cross-engine semaphores for TLB flush synchronization
    // (PM4 INVALIDATE_TLBS + WAIT_REG_MEM handles this internally)
    return Status::kSuccess;
}

// =========================================================================
// Memory copy operations — delegate to HIP
// =========================================================================

Status MemCopyH2D(CUdeviceptr dst, const void* src, size_t size_bytes) {
    UMD_API_ENTRY(__func__);
    if (dst == 0 || src == nullptr || size_bytes == 0) {
        return SetError(Status::kInvalidParam, "MemCopyH2D: invalid params");
    }
    hipError_t err = hipMemcpy(reinterpret_cast<void*>(dst), src, size_bytes, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
        LOG_ERROR("MemCopyH2D: hipMemcpy failed: %s", hipGetErrorString(err));
        return SetError(Status::kDriverError, "MemCopyH2D: hipMemcpy failed");
    }
    return Status::kSuccess;
}

Status MemCopyD2H(void* dst, CUdeviceptr src, size_t size_bytes) {
    UMD_API_ENTRY(__func__);
    if (dst == nullptr || src == 0 || size_bytes == 0) {
        return SetError(Status::kInvalidParam, "MemCopyD2H: invalid params");
    }
    hipError_t err = hipMemcpy(dst, reinterpret_cast<const void*>(src), size_bytes, hipMemcpyDeviceToHost);
    if (err != hipSuccess) {
        LOG_ERROR("MemCopyD2H: hipMemcpy failed: %s", hipGetErrorString(err));
        return SetError(Status::kDriverError, "MemCopyD2H: hipMemcpy failed");
    }
    return Status::kSuccess;
}

Status MemCopyD2D(CUdeviceptr dst, CUdeviceptr src, size_t size_bytes) {
    UMD_API_ENTRY(__func__);
    if (dst == 0 || src == 0 || size_bytes == 0) {
        return SetError(Status::kInvalidParam, "MemCopyD2D: invalid params");
    }
    hipError_t err = hipMemcpy(reinterpret_cast<void*>(dst),
                               reinterpret_cast<const void*>(src), size_bytes, hipMemcpyDeviceToDevice);
    if (err != hipSuccess) {
        LOG_ERROR("MemCopyD2D: hipMemcpy failed: %s", hipGetErrorString(err));
        return SetError(Status::kDriverError, "MemCopyD2D: hipMemcpy failed");
    }
    return Status::kSuccess;
}

Status MemCopyH2DAsync(CUdeviceptr dst, const void* src, size_t size_bytes,
                       CUstream stream) {
    UMD_API_ENTRY(__func__);
    if (dst == 0 || src == nullptr || size_bytes == 0) {
        return SetError(Status::kInvalidParam, "MemCopyH2DAsync: invalid params");
    }
    hipError_t err = hipMemcpyAsync(reinterpret_cast<void*>(dst), src,
                                    size_bytes, hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
        LOG_ERROR("MemCopyH2DAsync: hipMemcpyAsync failed: %s", hipGetErrorString(err));
        return SetError(Status::kDriverError, "MemCopyH2DAsync: hipMemcpyAsync failed");
    }
    return Status::kSuccess;
}

Status MemCopyD2HAsync(void* dst, CUdeviceptr src, size_t size_bytes,
                       CUstream stream) {
    UMD_API_ENTRY(__func__);
    if (dst == nullptr || src == 0 || size_bytes == 0) {
        return SetError(Status::kInvalidParam, "MemCopyD2HAsync: invalid params");
    }
    hipError_t err = hipMemcpyAsync(dst, reinterpret_cast<const void*>(src),
                                    size_bytes, hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) {
        LOG_ERROR("MemCopyD2HAsync: hipMemcpyAsync failed: %s", hipGetErrorString(err));
        return SetError(Status::kDriverError, "MemCopyD2HAsync: hipMemcpyAsync failed");
    }
    return Status::kSuccess;
}

Status MemCopyD2DAsync(CUdeviceptr dst, CUdeviceptr src, size_t size_bytes,
                       CUstream stream) {
    UMD_API_ENTRY(__func__);
    if (dst == 0 || src == 0 || size_bytes == 0) {
        return SetError(Status::kInvalidParam, "MemCopyD2DAsync: invalid params");
    }
    hipError_t err = hipMemcpyAsync(reinterpret_cast<void*>(dst),
                                    reinterpret_cast<const void*>(src),
                                    size_bytes, hipMemcpyDeviceToDevice, stream);
    if (err != hipSuccess) {
        LOG_ERROR("MemCopyD2DAsync: hipMemcpyAsync failed: %s", hipGetErrorString(err));
        return SetError(Status::kDriverError, "MemCopyD2DAsync: hipMemcpyAsync failed");
    }
    return Status::kSuccess;
}

// =========================================================================
// Payload accessors
// =========================================================================

const std::vector<uint64_t>& MemHandleGetMapPayload(const MemHandle& handle) {
    return handle.map_payload_qwords;
}

const std::vector<uint64_t>& MemHandleGetHostPtePayload(const MemHandle& handle) {
    return handle.host_pte_qwords;
}

}  // namespace umd
}  // namespace pagemold
}  // namespace moonbright
