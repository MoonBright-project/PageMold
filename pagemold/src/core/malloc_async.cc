#include "core/runtime.h"

#include "core/allocator/allocator_core.h"

namespace moonbright {
namespace pagemold {
namespace core {

namespace {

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

umd::Status pm_malloc_async(void** dev_ptr, size_t size_bytes, CUstream stream,
                            const MallocOptions& options) {
    RuntimeCompatScope mode_scope;
    return allocator::AllocatorCore::Instance().MallocAsync(dev_ptr, size_bytes, stream, options);
}

umd::Status pm_free_async(void* dev_ptr, CUstream stream) {
    RuntimeCompatScope mode_scope;
    return allocator::AllocatorCore::Instance().FreeAsync(dev_ptr, stream);
}

umd::Status pm_allocator_record_stream(void* dev_ptr, CUstream stream) {
    return allocator::AllocatorCore::Instance().RecordStream(dev_ptr, stream);
}

umd::Status pm_allocator_get_stats(AllocatorStats* out_stats) {
    if (out_stats == nullptr) {
        return umd::Status::kInvalidParam;
    }
    const auto s = allocator::AllocatorCore::Instance().GetStats();
    out_stats->alloc_count = s.alloc_count;
    out_stats->free_count = s.free_count;
    out_stats->slow_path_count = s.slow_path_count;
    out_stats->cache_hit_count = s.cache_hit_count;
    out_stats->cache_miss_count = s.cache_miss_count;
    out_stats->cache_evict_count = s.cache_evict_count;
    out_stats->small_pool_hit_count = s.small_pool_hit_count;
    out_stats->small_pool_segment_count = s.small_pool_segment_count;
    out_stats->inflight_async_free_count = s.inflight_async_free_count;
    out_stats->live_bytes = s.live_bytes;
    out_stats->cached_bytes = s.cached_bytes;
    out_stats->defrag_count = s.defrag_count;
    return umd::Status::kSuccess;
}

umd::Status pm_allocator_get_debug_config(AllocatorDebugConfig* out_config) {
    if (out_config == nullptr) {
        return umd::Status::kInvalidParam;
    }
    *out_config = allocator::AllocatorCore::Instance().GetDebugConfig();
    return umd::Status::kSuccess;
}

umd::Status pm_allocator_release_cached_blocks() {
    RuntimeCompatScope mode_scope;
    return allocator::AllocatorCore::Instance().ReleaseCachedBlocks();
}

}  // namespace core
}  // namespace pagemold
}  // namespace moonbright
