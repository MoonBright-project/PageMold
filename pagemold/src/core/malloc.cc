#include "core/runtime.h"

#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <vector>

#include "core/allocator/block_pool.h"
#include "logger/logger.h"

namespace moonbright {
namespace pagemold {
namespace core {

namespace {

struct AllocRecord {
    bool is_small_pool = false;
    bool runtime_compatible = true;
    size_t size_bytes = 0;
    size_t page_size = 0;
    void* small_pool_token = nullptr;
    umd::MemHandle handle;
};

std::mutex g_alloc_mutex;
std::unordered_map<void*, AllocRecord> g_allocs;
allocator::SmallBlockPool g_small_pool;
std::once_flag g_small_pool_once;
size_t g_small_pool_max_alloc_bytes = 2ULL * 1024ULL * 1024ULL;

size_t AlignUp(size_t size, size_t alignment) {
    return (size + alignment - 1) / alignment * alignment;
}

void InitSmallPoolOnce() {
    std::call_once(g_small_pool_once, []() {
        const char* pool_env = std::getenv("PAGEMOLD_SMALL_POOL_MAX_BYTES");
        if (pool_env != nullptr && pool_env[0] != '\0') {
            try {
                g_small_pool_max_alloc_bytes =
                    static_cast<size_t>(std::stoull(std::string(pool_env)));
            } catch (...) {
                LOG_WARN("Invalid PAGEMOLD_SMALL_POOL_MAX_BYTES=%s, use default", pool_env);
            }
        }

        std::vector<size_t> bin_sizes;
        size_t sz = 512;
        while (sz <= g_small_pool_max_alloc_bytes) {
            bin_sizes.push_back(sz);
            sz <<= 1;
        }
        g_small_pool.Initialize(bin_sizes);
    });
}

class RuntimeCompatScope {
public:
    explicit RuntimeCompatScope(bool enabled) : enabled_(enabled) {
#if PAGEMOLD_STRICT_MODE_CHECK
        umd::MemSetRuntimeCompatibleContext(enabled_);
#endif
    }
    ~RuntimeCompatScope() {
#if PAGEMOLD_STRICT_MODE_CHECK
        umd::MemSetRuntimeCompatibleContext(false);
#endif
    }

private:
    bool enabled_ = false;
};

}  // namespace

umd::Status pm_malloc(void** dev_ptr, size_t size_bytes,
                      const MallocOptions& options) {
    if (dev_ptr == nullptr || size_bytes == 0) {
        return umd::Status::kInvalidParam;
    }

    RuntimeCompatScope mode_scope(options.runtime_compatible);
    size_t page_size = options.page_size;
    InitSmallPoolOnce();

    if (page_size == 2ULL * 1024ULL * 1024ULL &&
        size_bytes <= g_small_pool_max_alloc_bytes) {
        allocator::SmallBlockPool::AllocResult alloc_result{};
        {
            std::lock_guard<std::mutex> lock(g_alloc_mutex);
            if (g_small_pool.TryAllocate(size_bytes, 0, &alloc_result)) {
                AllocRecord rec;
                rec.is_small_pool = true;
                rec.runtime_compatible = options.runtime_compatible;
                rec.size_bytes = size_bytes;
                rec.page_size = page_size;
                rec.small_pool_token = alloc_result.token;
                g_allocs[reinterpret_cast<void*>(alloc_result.ptr)] = std::move(rec);
                *dev_ptr = reinterpret_cast<void*>(alloc_result.ptr);
                return umd::Status::kSuccess;
            }
        }
    }

    size_t aligned = AlignUp(size_bytes, page_size);

    CUdeviceptr va = 0;
    umd::Status s = umd::MemAddressReserveEx(aligned, page_size,
                                            options.runtime_compatible, &va);
    if (s != umd::Status::kSuccess) {
        return s;
    }

    umd::MemHandle handle;
    s = umd::MemCreateWithPFN(aligned, page_size, &handle);
    if (s != umd::Status::kSuccess) {
        umd::MemAddressFree(va, aligned);
        return s;
    }

    umd::MemMapOptions map_opts;
    map_opts.allow_overwrite = false;
    map_opts.do_tlb_flush = true;
    s = umd::MemMapPtePop(va, aligned, handle, 0, map_opts);
    if (s != umd::Status::kSuccess) {
        umd::MemRelease(&handle);
        umd::MemAddressFree(va, aligned);
        return s;
    }

    {
        std::lock_guard<std::mutex> lock(g_alloc_mutex);
        AllocRecord rec;
        rec.is_small_pool = false;
        rec.runtime_compatible = options.runtime_compatible;
        rec.size_bytes = aligned;
        rec.page_size = page_size;
        rec.handle = std::move(handle);
        g_allocs[reinterpret_cast<void*>(va)] = std::move(rec);
    }

    *dev_ptr = reinterpret_cast<void*>(va);
    return umd::Status::kSuccess;
}

umd::Status pm_free(void* dev_ptr) {
    if (dev_ptr == nullptr) {
        return umd::Status::kInvalidParam;
    }

    AllocRecord rec;
    {
        std::lock_guard<std::mutex> lock(g_alloc_mutex);
        auto it = g_allocs.find(dev_ptr);
        if (it == g_allocs.end()) {
            return umd::Status::kInvalidParam;
        }
        rec = std::move(it->second);
        g_allocs.erase(it);
    }

    RuntimeCompatScope mode_scope(rec.runtime_compatible);
    CUdeviceptr va = reinterpret_cast<CUdeviceptr>(dev_ptr);
    if (rec.is_small_pool) {
        std::vector<allocator::PageBlock> released_segments;
        {
            std::lock_guard<std::mutex> lock(g_alloc_mutex);
            g_small_pool.EnqueueFree(rec.small_pool_token, 0, nullptr);
            g_small_pool.DrainPending(&released_segments);
        }
        for (auto& block : released_segments) {
            umd::Status s = umd::MemUnmap(block.va, block.size_bytes, true);
            if (s != umd::Status::kSuccess) {
                return s;
            }
            umd::Status rel = umd::MemRelease(&block.handle);
            if (rel != umd::Status::kSuccess) {
                LOG_WARN("MemRelease not fully implemented: %d", static_cast<int>(rel));
            }
            s = umd::MemAddressFree(block.va, block.size_bytes);
            if (s != umd::Status::kSuccess) {
                return s;
            }
        }
        return umd::Status::kSuccess;
    }

    umd::Status s = umd::MemUnmap(va, rec.size_bytes, true);
    if (s != umd::Status::kSuccess) {
        return s;
    }

    umd::Status rel = umd::MemRelease(&rec.handle);
    if (rel != umd::Status::kSuccess) {
        LOG_WARN("MemRelease not fully implemented: %d", static_cast<int>(rel));
    }

    return umd::MemAddressFree(va, rec.size_bytes);
}

}  // namespace core
}  // namespace pagemold
}  // namespace moonbright
