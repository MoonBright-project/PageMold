#pragma once

#include <mutex>
#include <unordered_map>
#include <vector>

#include "core/allocator/block_pool.h"
#include "core/allocator/large_block_pool.h"
#include "core/allocator/types.h"
#include "core/runtime.h"

namespace moonbright {
namespace pagemold {
namespace core {
namespace allocator {

class AllocatorCore {
public:
    static AllocatorCore& Instance();

    umd::Status MallocAsync(void** dev_ptr, size_t size_bytes, CUstream stream,
                            const MallocOptions& options);
    umd::Status FreeAsync(void* dev_ptr, CUstream stream);
    umd::Status RecordStream(void* dev_ptr, CUstream stream);

    Stats GetStats() const;
    AllocatorDebugConfig GetDebugConfig() const;
    umd::Status ReleaseCachedBlocks();

    // Internal callbacks used by stream-ordered free completion.
    umd::Status ReleaseBlockToDriver(PageBlock* block);
    void ReleaseDefragDonors(CUdeviceptr va);
    void LargePoolFree(void* token, uint64_t stream_key);
    void EnqueueDeferredRelease(PageBlock&& block);
    void OnAsyncFreeEnqueue();
    void OnAsyncFreeComplete();

private:
    struct AllocationRecord {
        bool is_small_pool = false;
        bool is_large_pool = false;
        size_t requested_bytes = 0;
        CUstream alloc_stream = nullptr;
        std::vector<uint64_t> use_stream_keys;
        PageBlock block;           // used when !is_small_pool && !is_large_pool
        void* small_pool_token = nullptr;
        void* large_pool_token = nullptr;
    };

    struct DefragRecord {
        std::vector<umd::MemHandle> donor_handles;
    };

    AllocatorCore() = default;
    ~AllocatorCore() = default;

    static size_t AlignUp(size_t size, size_t alignment);
    static size_t NextPow2(size_t v);
    static uint64_t StreamKey(CUstream stream);
    static constexpr size_t kMinSmallPoolBlock = 512;
    static constexpr size_t kMaxSmallPoolBins = 16;  // 512B .. 16MB cap room

    void LoadConfigOnce();
    umd::Status AcquireMappedBlock(size_t size_bytes, size_t page_size, CUstream stream,
                                   PageBlock* out_block);

    umd::Status TryMallocFromSmallPool(void** dev_ptr, size_t size_bytes, CUstream stream,
                                       size_t page_size);
    bool TryDefragAndAllocate(LargeBlockPool::AllocResult* result,
                              size_t aligned, size_t page_size,
                              uint64_t stream_key, CUstream stream);
    void DrainDeferredReleases();

    mutable std::mutex allocs_mutex_;
    mutable std::mutex pool_mutex_;
    mutable std::mutex stats_mutex_;
    mutable std::mutex deferred_mutex_;
    mutable std::mutex defrag_mutex_;
    std::unordered_map<void*, AllocationRecord> allocs_;
    std::unordered_map<CUdeviceptr, DefragRecord> defrag_records_;
    std::vector<size_t> small_pool_bin_sizes_;
    SmallBlockPool small_pool_;
    LargeBlockPool large_pool_;

    std::vector<PageBlock> deferred_release_blocks_;
    size_t cache_max_bytes_ = 0;
    size_t small_pool_max_alloc_bytes_ = 0;
    bool reserve_dummy_map_for_runtime_ = true;
    bool reserve_dummy_map_multi_page_ = true;
    Stats stats_;
    std::once_flag config_once_;
};

}  // namespace allocator
}  // namespace core
}  // namespace pagemold
}  // namespace moonbright
