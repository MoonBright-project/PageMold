#include "core/runtime.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_set>
#include <vector>

namespace moonbright {
namespace pagemold {
namespace core {

namespace {

inline uintptr_t VA_INT(CUdeviceptr p) {
    return reinterpret_cast<uintptr_t>(p);
}

inline CUdeviceptr VA_PTR(uintptr_t v) {
    return reinterpret_cast<CUdeviceptr>(v);
}

struct PendingMap {
    const umd::MemHandle* handle = nullptr;
    size_t size_bytes = 0;
    size_t handle_offset_pages = 0;
    bool allow_overwrite = false;
};

std::mutex g_pending_mutex;
struct PendingEntry {
    CUdeviceptr va = 0;
    PendingMap pending;
};
std::vector<PendingEntry> g_pending_entries;
constexpr size_t kDefaultPendingCapacity = 1024;  // 2GB / 2MB
constexpr size_t kPendingGrowthStep = 256;        // +512MB / 2MB

void EnsurePendingCapacityLocked(size_t required_entries)
{
    if (g_pending_entries.capacity() >= required_entries) {
        return;
    }
    size_t cap = g_pending_entries.capacity();
    if (cap < kDefaultPendingCapacity) {
        cap = kDefaultPendingCapacity;
    }
    while (cap < required_entries) {
        cap += kPendingGrowthStep;
    }
    g_pending_entries.reserve(cap);
}

void UpsertPendingEntriesLocked(const PendingEntry* entries, size_t count)
{
    if (count == 0) {
        return;
    }
    EnsurePendingCapacityLocked(g_pending_entries.size() + count);
    for (size_t i = 0; i < count; ++i) {
        const auto& e = entries[i];
        auto it = std::lower_bound(
            g_pending_entries.begin(), g_pending_entries.end(), e.va,
            [](const PendingEntry& x, CUdeviceptr target) { return x.va < target; });
        if (it != g_pending_entries.end() && it->va == e.va) {
            it->pending = e.pending;
        } else {
            g_pending_entries.insert(it, e);
        }
    }
}

struct ActiveMapKey {
    CUdeviceptr va = 0;
    size_t size_bytes = 0;
};

struct ActiveMapKeyHash {
    size_t operator()(const ActiveMapKey& k) const {
        return std::hash<uintptr_t>{}(VA_INT(k.va)) ^
               (std::hash<size_t>{}(k.size_bytes) << 1);
    }
};

struct ActiveMapKeyEq {
    bool operator()(const ActiveMapKey& a, const ActiveMapKey& b) const {
        return a.va == b.va && a.size_bytes == b.size_bytes;
    }
};

std::unordered_set<ActiveMapKey, ActiveMapKeyHash, ActiveMapKeyEq> g_active_maps;

bool VmmProfileEnabled()
{
    static int enabled = -1;
    if (enabled < 0) {
        const char* e = std::getenv("PAGEMOLD_PROFILE_VMM");
        enabled = (e && e[0] != '\0' && e[0] != '0') ? 1 : 0;
    }
    return enabled == 1;
}

void RemoveActiveMapsInRangeLocked(CUdeviceptr va, size_t size_bytes)
{
    const auto base = VA_INT(va);
    const auto end = base + static_cast<uintptr_t>(size_bytes);
    for (auto it = g_active_maps.begin(); it != g_active_maps.end();) {
        const auto key_base = VA_INT(it->va);
        const auto key_end = key_base + static_cast<uintptr_t>(it->size_bytes);
        const bool covered = key_base >= base && key_end <= end;
        if (covered) {
            it = g_active_maps.erase(it);
        } else {
            ++it;
        }
    }
}

bool HasActiveMapInRangeLocked(CUdeviceptr va, size_t size_bytes)
{
    const auto base = VA_INT(va);
    const auto end = base + static_cast<uintptr_t>(size_bytes);
    for (const auto& key : g_active_maps) {
        const auto key_base = VA_INT(key.va);
        const auto key_end = key_base + static_cast<uintptr_t>(key.size_bytes);
        const bool covered = key_base >= base && key_end <= end;
        if (covered) {
            return true;
        }
    }
    return false;
}

bool CancelPendingMapLocked(CUdeviceptr va, size_t size_bytes) {
    auto it = std::lower_bound(
        g_pending_entries.begin(), g_pending_entries.end(), va,
        [](const PendingEntry& e, CUdeviceptr target) { return e.va < target; });
    if (it == g_pending_entries.end() || it->va != va) {
        return false;
    }
    if (it->pending.size_bytes != size_bytes) {
        return false;
    }
    g_pending_entries.erase(it);
    return true;
}

VmmSetAccessStatus ApplyPendingEntries(std::vector<PendingEntry>& pendings, bool do_tlb_flush)
{
    if (pendings.empty()) {
        return VmmSetAccessStatus::kNoPendingMap;
    }

    struct BatchRun {
        size_t begin = 0;
        size_t end = 0;  // exclusive
    };
    std::vector<BatchRun> runs;
    runs.reserve(pendings.size());
    {
        size_t begin = 0;
        while (begin < pendings.size()) {
            size_t end = begin + 1;
            while (end < pendings.size()) {
                const auto& a = pendings[end - 1];
                const auto& b = pendings[end];
                const bool same_handle =
                    a.pending.handle != nullptr && b.pending.handle != nullptr &&
                    a.pending.handle->backend_handle == b.pending.handle->backend_handle &&
                    a.pending.handle->page_size == b.pending.handle->page_size &&
                    a.pending.handle->size_bytes == b.pending.handle->size_bytes;
                const bool contiguous_va =
                    VA_PTR(VA_INT(a.va) + a.pending.size_bytes) == b.va;
                const bool contiguous_offset =
                    a.pending.handle_offset_pages +
                        (a.pending.size_bytes / a.pending.handle->page_size) ==
                    b.pending.handle_offset_pages;
                const bool same_chunk = a.pending.size_bytes == b.pending.size_bytes;
                if (!same_handle || !contiguous_va || !contiguous_offset || !same_chunk) {
                    break;
                }
                ++end;
            }
            runs.push_back(BatchRun{begin, end});
            begin = end;
        }
    }

    std::vector<ActiveMapKey> mapped_keys;
    mapped_keys.reserve(pendings.size());
    for (size_t r = 0; r < runs.size(); ++r) {
        const auto& run = runs[r];
        const auto& first = pendings[run.begin];
        if (first.pending.handle == nullptr) {
            return VmmSetAccessStatus::kInvalidParam;
        }
        size_t run_size_bytes = 0;
        bool run_allow_overwrite = false;
        for (size_t i = run.begin; i < run.end; ++i) {
            run_size_bytes += pendings[i].pending.size_bytes;
            run_allow_overwrite = run_allow_overwrite || pendings[i].pending.allow_overwrite;
        }

        umd::MemMapOptions options;
        options.allow_overwrite = run_allow_overwrite || (r > 0);
        options.do_tlb_flush = (r + 1 == runs.size()) ? do_tlb_flush : false;
        umd::Status st = umd::MemMapPtePop(
            first.va,
            run_size_bytes,
            *first.pending.handle,
            first.pending.handle_offset_pages,
            options);
        if (st != umd::Status::kSuccess) {
            if (st == umd::Status::kInvalidParam) {
                return VmmSetAccessStatus::kInvalidParam;
            }
            if (st == umd::Status::kNotImplemented) {
                return VmmSetAccessStatus::kNotImplemented;
            }
            return VmmSetAccessStatus::kBackendError;
        }
        mapped_keys.push_back(ActiveMapKey{first.va, run_size_bytes});
        for (size_t i = run.begin; i < run.end; ++i) {
            mapped_keys.push_back(ActiveMapKey{pendings[i].va, pendings[i].pending.size_bytes});
        }
    }
    {
        std::lock_guard<std::mutex> lock(g_pending_mutex);
        for (const auto& k : mapped_keys) {
            g_active_maps.insert(k);
        }
    }

    return VmmSetAccessStatus::kSuccess;
}

class RuntimeCompatScope {
public:
    RuntimeCompatScope() {
#if PAGEMOLD_STRICT_MODE_CHECK
        umd::MemSetRuntimeCompatibleContext(true);
#endif
    }
    ~RuntimeCompatScope() {
#if PAGEMOLD_STRICT_MODE_CHECK
        umd::MemSetRuntimeCompatibleContext(false);
#endif
    }
};

}  // namespace

umd::Status pm_vmm_reserve(size_t size_bytes, size_t alignment, CUdeviceptr* out_va) {
#ifdef PAGEMOLD_USE_HIP
    (void)size_bytes;
    (void)alignment;
    (void)out_va;
    return umd::Status::kNotImplemented;
#endif
    RuntimeCompatScope mode_scope;
    return umd::MemAddressReserve(size_bytes, alignment, out_va);
}

umd::Status pm_vmm_free(CUdeviceptr va, size_t size_bytes) {
#ifdef PAGEMOLD_USE_HIP
    (void)va;
    (void)size_bytes;
    return umd::Status::kNotImplemented;
#endif
    RuntimeCompatScope mode_scope;
    return umd::MemAddressFree(va, size_bytes);
}

umd::Status pm_vmm_map(CUdeviceptr va, size_t size_bytes, const umd::MemHandle& handle,
                       size_t handle_offset_pages, const umd::MemMapOptions& options) {
#ifdef PAGEMOLD_USE_HIP
    (void)va;
    (void)size_bytes;
    (void)handle;
    (void)handle_offset_pages;
    (void)options;
    return umd::Status::kNotImplemented;
#endif
    RuntimeCompatScope mode_scope;
    return umd::MemMapPtePop(va, size_bytes, handle, handle_offset_pages, options);
}

umd::Status pm_vmm_map_async(CUdeviceptr va, size_t size_bytes, const umd::MemHandle& handle,
                             size_t handle_offset_pages, CUstream stream,
                             const umd::MemMapOptions& options) {
#ifdef PAGEMOLD_USE_HIP
    (void)va;
    (void)size_bytes;
    (void)handle;
    (void)handle_offset_pages;
    (void)stream;
    (void)options;
    return umd::Status::kNotImplemented;
#endif
    RuntimeCompatScope mode_scope;
    return umd::MemMapAsync(va, size_bytes, handle, handle_offset_pages, stream, options);
}

umd::Status pm_vmm_unmap(CUdeviceptr va, size_t size_bytes, bool do_tlb_flush) {
    VmmUnmapStatus st = pm_vmm_unmap_ex(va, size_bytes, do_tlb_flush);
    switch (st) {
        case VmmUnmapStatus::kSuccess:
            return umd::Status::kSuccess;
        case VmmUnmapStatus::kNotImplemented:
            return umd::Status::kNotImplemented;
        case VmmUnmapStatus::kBackendError:
            return umd::Status::kDriverError;
        case VmmUnmapStatus::kNotMapped:
        case VmmUnmapStatus::kInvalidParam:
        default:
            return umd::Status::kInvalidParam;
    }
}

VmmUnmapStatus pm_vmm_unmap_ex(CUdeviceptr va, size_t size_bytes, bool do_tlb_flush) {
#ifdef PAGEMOLD_USE_HIP
    (void)va;
    (void)size_bytes;
    (void)do_tlb_flush;
    return VmmUnmapStatus::kNotImplemented;
#endif
    RuntimeCompatScope mode_scope;

    {
        std::lock_guard<std::mutex> lock(g_pending_mutex);
        if (CancelPendingMapLocked(va, size_bytes)) {
            return VmmUnmapStatus::kSuccess;
        }
        ActiveMapKey key{va, size_bytes};
        if (g_active_maps.find(key) == g_active_maps.end() &&
            !HasActiveMapInRangeLocked(va, size_bytes)) {
            return VmmUnmapStatus::kNotMapped;
        }
    }

    auto st = umd::MemUnmap(va, size_bytes, do_tlb_flush);
    if (st != umd::Status::kSuccess) {
        if (st == umd::Status::kNotImplemented) {
            return VmmUnmapStatus::kNotImplemented;
        }
        if (st == umd::Status::kInvalidParam) {
            return VmmUnmapStatus::kInvalidParam;
        }
        return VmmUnmapStatus::kBackendError;
    }

    {
        std::lock_guard<std::mutex> lock(g_pending_mutex);
        RemoveActiveMapsInRangeLocked(va, size_bytes);
    }
    return VmmUnmapStatus::kSuccess;
}

umd::Status pm_vmm_unmap_async(CUdeviceptr va, size_t size_bytes, CUstream stream,
                               bool do_tlb_flush) {
    VmmUnmapStatus st = pm_vmm_unmap_async_ex(va, size_bytes, stream, do_tlb_flush);
    switch (st) {
        case VmmUnmapStatus::kSuccess:
            return umd::Status::kSuccess;
        case VmmUnmapStatus::kNotImplemented:
            return umd::Status::kNotImplemented;
        case VmmUnmapStatus::kBackendError:
            return umd::Status::kDriverError;
        case VmmUnmapStatus::kNotMapped:
        case VmmUnmapStatus::kInvalidParam:
        default:
            return umd::Status::kInvalidParam;
    }
}

VmmUnmapStatus pm_vmm_unmap_async_ex(CUdeviceptr va, size_t size_bytes, CUstream stream,
                                     bool do_tlb_flush) {
#ifdef PAGEMOLD_USE_HIP
    (void)va;
    (void)size_bytes;
    (void)stream;
    (void)do_tlb_flush;
    return VmmUnmapStatus::kNotImplemented;
#endif
    RuntimeCompatScope mode_scope;

    {
        std::lock_guard<std::mutex> lock(g_pending_mutex);
        if (CancelPendingMapLocked(va, size_bytes)) {
            return VmmUnmapStatus::kSuccess;
        }
        ActiveMapKey key{va, size_bytes};
        if (g_active_maps.find(key) == g_active_maps.end() &&
            !HasActiveMapInRangeLocked(va, size_bytes)) {
            return VmmUnmapStatus::kNotMapped;
        }
    }

    auto st = umd::MemUnmapAsync(va, size_bytes, stream, do_tlb_flush);
    if (st != umd::Status::kSuccess) {
        if (st == umd::Status::kNotImplemented) {
            return VmmUnmapStatus::kNotImplemented;
        }
        if (st == umd::Status::kInvalidParam) {
            return VmmUnmapStatus::kInvalidParam;
        }
        return VmmUnmapStatus::kBackendError;
    }

    {
        std::lock_guard<std::mutex> lock(g_pending_mutex);
        RemoveActiveMapsInRangeLocked(va, size_bytes);
    }
    return VmmUnmapStatus::kSuccess;
}

umd::Status pm_mem_create_with_pte(size_t size_bytes, size_t page_size, umd::MemHandle* out_handle) {
#ifdef PAGEMOLD_USE_HIP
    (void)size_bytes;
    (void)page_size;
    (void)out_handle;
    return umd::Status::kNotImplemented;
#endif
    RuntimeCompatScope mode_scope;
    return umd::MemCreateWithPTE(size_bytes, page_size, out_handle);
}

umd::Status pm_mem_create_with_pfn(size_t size_bytes, size_t page_size, umd::MemHandle* out_handle) {
#ifdef PAGEMOLD_USE_HIP
    (void)size_bytes;
    (void)page_size;
    (void)out_handle;
    return umd::Status::kNotImplemented;
#endif
    RuntimeCompatScope mode_scope;
    return umd::MemCreateWithPFN(size_bytes, page_size, out_handle);
}

umd::Status pm_mem_create_contig(size_t size_bytes, size_t page_size, umd::MemHandle* out_handle) {
#ifdef PAGEMOLD_USE_HIP
    (void)size_bytes;
    (void)page_size;
    (void)out_handle;
    return umd::Status::kNotImplemented;
#endif
    RuntimeCompatScope mode_scope;
    return umd::MemCreateContig(size_bytes, page_size, out_handle);
}

umd::Status pm_mem_release(umd::MemHandle* handle) {
#ifdef PAGEMOLD_USE_HIP
    (void)handle;
    return umd::Status::kNotImplemented;
#endif
    RuntimeCompatScope mode_scope;
    return umd::MemRelease(handle);
}

umd::Status pm_vmm_map_setup(CUdeviceptr va, size_t size_bytes, const umd::MemHandle* handle,
                             size_t handle_offset_pages, bool allow_overwrite) {
#ifdef PAGEMOLD_USE_HIP
    (void)va;
    (void)size_bytes;
    (void)handle;
    (void)handle_offset_pages;
    (void)allow_overwrite;
    return umd::Status::kNotImplemented;
#endif
    if (va == 0 || size_bytes == 0 || handle == nullptr) {
        return umd::Status::kInvalidParam;
    }

    const auto t0 = std::chrono::steady_clock::now();
    PendingEntry e;
    e.va = va;
    e.pending.handle = handle;
    e.pending.size_bytes = size_bytes;
    e.pending.handle_offset_pages = handle_offset_pages;
    e.pending.allow_overwrite = allow_overwrite;

    std::lock_guard<std::mutex> lock(g_pending_mutex);
    UpsertPendingEntriesLocked(&e, 1);
    if (VmmProfileEnabled()) {
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        std::fprintf(stderr,
                     "[pagemold/profile] pm_vmm_map_setup us=%.3f va=0x%llx size=%zu off_pages=%zu\n",
                     us,
                     static_cast<unsigned long long>(VA_INT(va)),
                     size_bytes,
                     handle_offset_pages);
    }
    return umd::Status::kSuccess;
}

umd::Status pm_vmm_map_setup_batch(const VmmMapSetupOp* ops, size_t op_count) {
#ifdef PAGEMOLD_USE_HIP
    (void)ops;
    (void)op_count;
    return umd::Status::kNotImplemented;
#endif
    if (ops == nullptr || op_count == 0) {
        return umd::Status::kInvalidParam;
    }

    std::vector<PendingEntry> entries;
    entries.reserve(op_count);
    for (size_t i = 0; i < op_count; ++i) {
        const auto& op = ops[i];
        if (op.va == 0 || op.size_bytes == 0 || op.handle == nullptr) {
            return umd::Status::kInvalidParam;
        }
        PendingEntry e;
        e.va = op.va;
        e.pending.handle = op.handle;
        e.pending.size_bytes = op.size_bytes;
        e.pending.handle_offset_pages = op.handle_offset_pages;
        e.pending.allow_overwrite = op.allow_overwrite;
        entries.push_back(e);
    }
    std::sort(entries.begin(), entries.end(),
              [](const PendingEntry& a, const PendingEntry& b) { return a.va < b.va; });

    std::lock_guard<std::mutex> lock(g_pending_mutex);
    UpsertPendingEntriesLocked(entries.data(), entries.size());
    return umd::Status::kSuccess;
}

umd::Status pm_vmm_set_access(CUdeviceptr va, size_t size_bytes, bool do_tlb_flush) {
    VmmSetAccessStatus st = pm_vmm_set_access_ex(va, size_bytes, do_tlb_flush);
    switch (st) {
        case VmmSetAccessStatus::kSuccess:
            return umd::Status::kSuccess;
        case VmmSetAccessStatus::kNotImplemented:
            return umd::Status::kNotImplemented;
        case VmmSetAccessStatus::kBackendError:
            return umd::Status::kDriverError;
        case VmmSetAccessStatus::kNoPendingMap:
        case VmmSetAccessStatus::kPendingSizeMismatch:
        case VmmSetAccessStatus::kInvalidParam:
        default:
            return umd::Status::kInvalidParam;
    }
}

VmmSetAccessStatus pm_vmm_set_access_ex(CUdeviceptr va, size_t size_bytes, bool do_tlb_flush) {
#ifdef PAGEMOLD_USE_HIP
    (void)va;
    (void)size_bytes;
    (void)do_tlb_flush;
    return VmmSetAccessStatus::kNotImplemented;
#endif
    if (va == 0 || size_bytes == 0) {
        return VmmSetAccessStatus::kInvalidParam;
    }
    const CUdeviceptr range_end = VA_PTR(VA_INT(va) + size_bytes);
    if (range_end < va) {
        return VmmSetAccessStatus::kInvalidParam;
    }
    RuntimeCompatScope mode_scope;

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<PendingEntry> pendings;
    {
        std::lock_guard<std::mutex> lock(g_pending_mutex);
        auto first = std::lower_bound(
            g_pending_entries.begin(), g_pending_entries.end(), va,
            [](const PendingEntry& e, CUdeviceptr target) { return e.va < target; });
        auto last = std::lower_bound(
            g_pending_entries.begin(), g_pending_entries.end(), range_end,
            [](const PendingEntry& e, CUdeviceptr target) { return e.va < target; });
        if (first != last) {
            pendings.reserve(static_cast<size_t>(last - first));
            for (auto it = first; it != last; ++it) {
                pendings.push_back(std::move(*it));
            }
            g_pending_entries.erase(first, last);
        }
    }

    const auto t1 = std::chrono::steady_clock::now();
    VmmSetAccessStatus st = ApplyPendingEntries(pendings, do_tlb_flush);
    if (VmmProfileEnabled()) {
        const auto t2 = std::chrono::steady_clock::now();
        const double gather_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        const double apply_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
        const double total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
        std::fprintf(stderr,
                     "[pagemold/profile] pm_vmm_set_access_ex us_total=%.3f gather=%.3f apply=%.3f pending=%zu va=0x%llx size=%zu flush=%d st=%d\n",
                     total_us,
                     gather_us,
                     apply_us,
                     pendings.size(),
                     static_cast<unsigned long long>(VA_INT(va)),
                     size_bytes,
                     do_tlb_flush ? 1 : 0,
                     static_cast<int>(st));
    }
    return st;
}

umd::Status pm_vmm_set_access_all(bool do_tlb_flush) {
#ifdef PAGEMOLD_USE_HIP
    (void)do_tlb_flush;
    return umd::Status::kNotImplemented;
#endif
    RuntimeCompatScope mode_scope;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<PendingEntry> pendings;
    {
        std::lock_guard<std::mutex> lock(g_pending_mutex);
        if (g_pending_entries.empty()) {
            return umd::Status::kInvalidParam;
        }
        pendings = std::move(g_pending_entries);
        g_pending_entries.clear();
    }
    const auto t1 = std::chrono::steady_clock::now();
    VmmSetAccessStatus st = ApplyPendingEntries(pendings, do_tlb_flush);
    if (VmmProfileEnabled()) {
        const auto t2 = std::chrono::steady_clock::now();
        const double gather_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        const double apply_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
        const double total_us = std::chrono::duration<double, std::micro>(t2 - t0).count();
        std::fprintf(stderr,
                     "[pagemold/profile] pm_vmm_set_access_all us_total=%.3f gather=%.3f apply=%.3f pending=%zu flush=%d st=%d\n",
                     total_us,
                     gather_us,
                     apply_us,
                     pendings.size(),
                     do_tlb_flush ? 1 : 0,
                     static_cast<int>(st));
    }
    switch (st) {
        case VmmSetAccessStatus::kSuccess:
            return umd::Status::kSuccess;
        case VmmSetAccessStatus::kNotImplemented:
            return umd::Status::kNotImplemented;
        case VmmSetAccessStatus::kBackendError:
            return umd::Status::kDriverError;
        case VmmSetAccessStatus::kNoPendingMap:
        case VmmSetAccessStatus::kPendingSizeMismatch:
        case VmmSetAccessStatus::kInvalidParam:
        default:
            return umd::Status::kInvalidParam;
    }
}

}  // namespace core
}  // namespace pagemold
}  // namespace moonbright
