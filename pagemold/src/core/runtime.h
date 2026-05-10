#pragma once

#include <cstddef>
#include <cstdint>

#ifdef PAGEMOLD_USE_HIP
#include <hip/hip_runtime_api.h>
#else
#include "cuda.h"
#endif
#include "umd_api.h"

namespace moonbright {
namespace pagemold {
namespace core {

struct MallocOptions {
    size_t page_size = 2 * 1024 * 1024;
    bool runtime_compatible = true;
};

struct VmmMapSetupOp {
    CUdeviceptr va = 0;
    size_t size_bytes = 0;
    const umd::MemHandle* handle = nullptr;
    size_t handle_offset_pages = 0;
    bool allow_overwrite = false;
};

struct AllocatorStats {
    uint64_t alloc_count = 0;
    uint64_t free_count = 0;
    uint64_t slow_path_count = 0;
    uint64_t cache_hit_count = 0;
    uint64_t cache_miss_count = 0;
    uint64_t cache_evict_count = 0;
    uint64_t small_pool_hit_count = 0;
    uint64_t small_pool_segment_count = 0;
    uint64_t inflight_async_free_count = 0;
    uint64_t defrag_count = 0;
    uint64_t live_bytes = 0;
    uint64_t cached_bytes = 0;
};

struct AllocatorDebugConfig {
    uint64_t cache_max_bytes = 0;
    uint64_t small_pool_max_alloc_bytes = 0;
    bool reserve_dummy_map_for_runtime = true;
    bool reserve_dummy_map_multi_page = true;
};

enum class VmmSetAccessStatus {
    kSuccess = 0,
    kInvalidParam,
    kNoPendingMap,
    kPendingSizeMismatch,
    kBackendError,
    kNotImplemented
};

enum class VmmUnmapStatus {
    kSuccess = 0,
    kInvalidParam,
    kNotMapped,
    kBackendError,
    kNotImplemented
};

umd::Status pm_malloc(void** dev_ptr, size_t size_bytes,
                      const MallocOptions& options = {});
umd::Status pm_free(void* dev_ptr);

umd::Status pm_malloc_async(void** dev_ptr, size_t size_bytes, CUstream stream,
                            const MallocOptions& options = {});
umd::Status pm_free_async(void* dev_ptr, CUstream stream);
umd::Status pm_allocator_record_stream(void* dev_ptr, CUstream stream);
umd::Status pm_allocator_get_stats(AllocatorStats* out_stats);
umd::Status pm_allocator_get_debug_config(AllocatorDebugConfig* out_config);
umd::Status pm_allocator_release_cached_blocks();

umd::Status pm_vmm_reserve(size_t size_bytes, size_t alignment, CUdeviceptr* out_va);
umd::Status pm_vmm_free(CUdeviceptr va, size_t size_bytes);
umd::Status pm_vmm_map(CUdeviceptr va, size_t size_bytes, const umd::MemHandle& handle,
                       size_t handle_offset_pages, const umd::MemMapOptions& options);
umd::Status pm_vmm_map_async(CUdeviceptr va, size_t size_bytes, const umd::MemHandle& handle,
                             size_t handle_offset_pages, CUstream stream,
                             const umd::MemMapOptions& options);
umd::Status pm_vmm_unmap(CUdeviceptr va, size_t size_bytes, bool do_tlb_flush);
umd::Status pm_vmm_unmap_async(CUdeviceptr va, size_t size_bytes, CUstream stream,
                               bool do_tlb_flush);
VmmUnmapStatus pm_vmm_unmap_ex(CUdeviceptr va, size_t size_bytes, bool do_tlb_flush);
VmmUnmapStatus pm_vmm_unmap_async_ex(CUdeviceptr va, size_t size_bytes, CUstream stream,
                                     bool do_tlb_flush);

// Preferred naming: setup/commit split.
umd::Status pm_vmm_map_setup(CUdeviceptr va, size_t size_bytes, const umd::MemHandle* handle,
                             size_t handle_offset_pages, bool allow_overwrite);
umd::Status pm_vmm_map_setup_batch(const VmmMapSetupOp* ops, size_t op_count);
umd::Status pm_vmm_set_access(CUdeviceptr va, size_t size_bytes, bool do_tlb_flush);
umd::Status pm_vmm_set_access_all(bool do_tlb_flush);
VmmSetAccessStatus pm_vmm_set_access_ex(CUdeviceptr va, size_t size_bytes, bool do_tlb_flush);

umd::Status pm_mem_create_with_pte(size_t size_bytes, size_t page_size, umd::MemHandle* out_handle);
umd::Status pm_mem_create_with_pfn(size_t size_bytes, size_t page_size, umd::MemHandle* out_handle);
umd::Status pm_mem_create_contig(size_t size_bytes, size_t page_size, umd::MemHandle* out_handle);
umd::Status pm_mem_release(umd::MemHandle* handle);

}  // namespace core
}  // namespace pagemold
}  // namespace moonbright
