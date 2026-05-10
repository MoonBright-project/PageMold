#pragma once

#include <cstddef>
#include <cstdint>

#include "umd_api.h"

namespace moonbright {
namespace pagemold {
namespace core {
namespace allocator {

// Backend pages are managed at coarse granularity (2MB by default).
struct PageBlock {
    CUdeviceptr va = 0;
    size_t size_bytes = 0;
    size_t page_size = 0;
    CUstream stream = nullptr;
    uint64_t stream_key = 0;
    umd::MemHandle handle;
};

struct AllocRequest {
    size_t size_bytes = 0;
    size_t page_size = 0;
    CUstream stream = nullptr;
};

struct Stats {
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

}  // namespace allocator
}  // namespace core
}  // namespace pagemold
}  // namespace moonbright
