#include "core/allocator/allocator_core.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

#include "core/allocator/trace.h"

#ifndef PAGEMOLD_USE_HIP
#include <cuda.h>
#endif

#include "logger/logger.h"
#include "core/stream_ops.h"

namespace moonbright {
namespace pagemold {
namespace core {
namespace allocator {

namespace {

static inline uintptr_t VA_INT(CUdeviceptr p) {
    return reinterpret_cast<uintptr_t>(p);
}

#ifdef PAGEMOLD_USE_HIP
std::once_flag g_async_slow_path_warn_once;
#endif

thread_local bool g_in_async_free_callback = false;

struct AsyncFreeTask {
    AllocatorCore* core = nullptr;
    uint64_t stream_key = 0;
    bool is_large_pool = false;
    void* large_pool_token = nullptr;

    PageBlock block;
};

[[maybe_unused]] void AsyncFreeCallback(void* user_data) {
    struct CallbackScope {
        CallbackScope() { g_in_async_free_callback = true; }
        ~CallbackScope() { g_in_async_free_callback = false; }
    } callback_scope;

    AsyncFreeTask* task = static_cast<AsyncFreeTask*>(user_data);
    if (task == nullptr) {
        return;
    }

    if (task->is_large_pool) {
        task->core->LargePoolFree(task->large_pool_token, task->stream_key);
    } else {
        task->block.stream_key = task->stream_key;
        task->core->EnqueueDeferredRelease(std::move(task->block));
    }
    task->core->OnAsyncFreeComplete();
    delete task;
}

#if PAGEMOLD_STRICT_MODE_CHECK
class RuntimeCompatScope {
public:
    RuntimeCompatScope() { umd::MemSetRuntimeCompatibleContext(true); }
    ~RuntimeCompatScope() { umd::MemSetRuntimeCompatibleContext(false); }
};
#else
class RuntimeCompatScope {
public:
    RuntimeCompatScope() = default;
    ~RuntimeCompatScope() = default;
};
#endif

}  // namespace

AllocatorCore& AllocatorCore::Instance() {
    static AllocatorCore core;
    return core;
}

size_t AllocatorCore::AlignUp(size_t size, size_t alignment) {
    return (size + alignment - 1) / alignment * alignment;
}

size_t AllocatorCore::NextPow2(size_t v) {
    if (v <= 1) {
        return 1;
    }
    --v;
    for (size_t shift = 1; shift < sizeof(size_t) * 8; shift <<= 1) {
        v |= v >> shift;
    }
    return v + 1;
}

uint64_t AllocatorCore::StreamKey(CUstream stream) {
    return static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stream));
}

#ifndef PAGEMOLD_USE_HIP
umd::Status EnsureStreamOrder(CUstream alloc_stream, CUstream free_stream) {
    if (alloc_stream == free_stream) {
        return umd::Status::kSuccess;
    }
    CUevent ev = nullptr;
    CUresult r = cuEventCreate(&ev, CU_EVENT_DISABLE_TIMING);
    if (r != CUDA_SUCCESS) {
        LOG_ERROR("cuEventCreate failed in EnsureStreamOrder: %d", static_cast<int>(r));
        return umd::Status::kDriverError;
    }
    r = cuEventRecord(ev, alloc_stream);
    if (r != CUDA_SUCCESS) {
        cuEventDestroy(ev);
        LOG_ERROR("cuEventRecord failed in EnsureStreamOrder: %d", static_cast<int>(r));
        return umd::Status::kDriverError;
    }
    r = cuStreamWaitEvent(free_stream, ev, 0);
    if (r != CUDA_SUCCESS) {
        cuEventDestroy(ev);
        LOG_ERROR("cuStreamWaitEvent failed in EnsureStreamOrder: %d", static_cast<int>(r));
        return umd::Status::kDriverError;
    }
    cuEventDestroy(ev);
    return umd::Status::kSuccess;
}
#endif

void AllocatorCore::LoadConfigOnce() {
    std::call_once(config_once_, [this]() {
        cache_max_bytes_ = 256ULL * 1024ULL * 1024ULL;
        const char* cache_env = std::getenv("PAGEMOLD_ASYNC_CACHE_MAX_BYTES");
        if (cache_env != nullptr && cache_env[0] != '\0') {
            try {
                cache_max_bytes_ = static_cast<size_t>(std::stoull(std::string(cache_env)));
            } catch (...) {
                LOG_WARN("Invalid PAGEMOLD_ASYNC_CACHE_MAX_BYTES=%s, use default", cache_env);
            }
        }

        // PageMold allocates physical backing at 2MB granularity. Treat all
        // sub-2MB requests as "small-pool" candidates; >=2MB goes to the
        // page-granular large path.
        small_pool_max_alloc_bytes_ = 2ULL * 1024ULL * 1024ULL;
        const char* pool_env = std::getenv("PAGEMOLD_ASYNC_SMALL_POOL_MAX_BYTES");
        if (pool_env != nullptr && pool_env[0] != '\0') {
            try {
                small_pool_max_alloc_bytes_ = static_cast<size_t>(std::stoull(std::string(pool_env)));
            } catch (...) {
                LOG_WARN("Invalid PAGEMOLD_ASYNC_SMALL_POOL_MAX_BYTES=%s, use default", pool_env);
            }
        }

        reserve_dummy_map_for_runtime_ = true;
        if (const char* vis_env = std::getenv("PAGEMOLD_ASYNC_RESERVE_DUMMY_MAP")) {
            if (vis_env[0] != '\0') {
                const std::string v(vis_env);
                if (v == "0" || v == "false" || v == "FALSE" ||
                    v == "off" || v == "OFF" || v == "no" || v == "NO") {
                    reserve_dummy_map_for_runtime_ = false;
                } else {
                    reserve_dummy_map_for_runtime_ = true;
                }
            }
        }

        reserve_dummy_map_multi_page_ = true;
        if (const char* vis_mp_env = std::getenv("PAGEMOLD_ASYNC_RESERVE_DUMMY_MAP_MULTI_PAGE")) {
            if (vis_mp_env[0] != '\0') {
                const std::string v(vis_mp_env);
                if (v == "0" || v == "false" || v == "FALSE" ||
                    v == "off" || v == "OFF" || v == "no" || v == "NO") {
                    reserve_dummy_map_multi_page_ = false;
                } else {
                    reserve_dummy_map_multi_page_ = true;
                }
            }
        }

        // 512B, 1KB, ... up to small_pool_max_alloc_bytes_
        size_t sz = kMinSmallPoolBlock;
        while (sz <= small_pool_max_alloc_bytes_ && small_pool_bin_sizes_.size() < kMaxSmallPoolBins) {
            small_pool_bin_sizes_.push_back(sz);
            sz <<= 1;
        }
        small_pool_.Initialize(small_pool_bin_sizes_);

        LOG_INFO("AllocatorCore async cache=%zuB small_pool_max=%zuB bins=%zu reserve_dummy=%d reserve_dummy_multi=%d",
                 cache_max_bytes_, small_pool_max_alloc_bytes_, small_pool_bin_sizes_.size(),
                 reserve_dummy_map_for_runtime_ ? 1 : 0,
                 reserve_dummy_map_multi_page_ ? 1 : 0);
    });
}

void AllocatorCore::OnAsyncFreeEnqueue() {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    ++stats_.inflight_async_free_count;
}

void AllocatorCore::OnAsyncFreeComplete() {
    std::lock_guard<std::mutex> lock(stats_mutex_);
    if (stats_.inflight_async_free_count > 0) {
        --stats_.inflight_async_free_count;
    }
}

umd::Status AllocatorCore::ReleaseBlockToDriver(PageBlock* block) {
    if (block == nullptr || block->va == 0 || block->size_bytes == 0) {
        return umd::Status::kInvalidParam;
    }
    CUdeviceptr va = block->va;
    RuntimeCompatScope mode_scope;

    umd::Status s = umd::MemUnmap(block->va, block->size_bytes, true);
    if (s != umd::Status::kSuccess) {
        return s;
    }
    s = umd::MemRelease(&block->handle);
    if (s != umd::Status::kSuccess) {
        return s;
    }
    s = umd::MemAddressFree(block->va, block->size_bytes);
    ReleaseDefragDonors(va);
    return s;
}

void AllocatorCore::ReleaseDefragDonors(CUdeviceptr va) {
    std::lock_guard<std::mutex> lock(defrag_mutex_);
    auto it = defrag_records_.find(va);
    if (it == defrag_records_.end()) {
        return;
    }
    for (auto& h : it->second.donor_handles) {
        umd::Status s = umd::MemRelease(&h);
        if (s != umd::Status::kSuccess) {
            LOG_ERROR("Defrag donor MemRelease failed: %d", static_cast<int>(s));
        }
    }
    defrag_records_.erase(it);
}

void AllocatorCore::LargePoolFree(void* token, uint64_t stream_key) {
    std::vector<PageBlock> evicted;
    {
        std::lock_guard<std::mutex> lock(pool_mutex_);
        large_pool_.Free(token, stream_key);
        if (cache_max_bytes_ != 0 && large_pool_.cached_bytes() > cache_max_bytes_) {
            size_t excess = large_pool_.cached_bytes() - cache_max_bytes_;
            large_pool_.Evict(excess, &evicted);
        }
    }
    {
        std::lock_guard<std::mutex> stats_lock(stats_mutex_);
        stats_.cache_evict_count += evicted.size();
    }
    if (g_in_async_free_callback) {
        for (auto& b : evicted) {
            EnqueueDeferredRelease(std::move(b));
        }
        return;
    }
    for (auto& b : evicted) {
        umd::Status s = ReleaseBlockToDriver(&b);
        if (s != umd::Status::kSuccess) {
            LOG_ERROR("Large pool eviction release failed: %d", static_cast<int>(s));
        }
    }
}

bool AllocatorCore::TryDefragAndAllocate(LargeBlockPool::AllocResult* result,
                                          size_t aligned, size_t page_size,
                                          uint64_t stream_key, CUstream stream) {
    std::vector<PageBlock> donors;
    {
        std::lock_guard<std::mutex> lock(pool_mutex_);
        if (!large_pool_.HarvestForDefrag(aligned, &donors)) {
            return false;
        }
    }

    RuntimeCompatScope mode_scope;

    for (auto& d : donors) {
        umd::MemUnmap(d.va, d.size_bytes, false);
        umd::MemAddressFree(d.va, d.size_bytes);
    }

    size_t total_size = 0;
    for (auto& d : donors) {
        total_size += d.size_bytes;
    }

    const bool use_dummy_map =
        reserve_dummy_map_for_runtime_ &&
        (reserve_dummy_map_multi_page_ || (total_size <= page_size));
    CUdeviceptr new_va = 0;
    umd::Status st = umd::MemAddressReserveEx(total_size, page_size,
                                               use_dummy_map, &new_va);
    if (st != umd::Status::kSuccess) {
        LOG_ERROR("Defrag MemAddressReserveEx failed: %d", static_cast<int>(st));
        for (auto& d : donors) {
            umd::MemRelease(&d.handle);
        }
        return false;
    }

    umd::MemHandle composite;
    composite.size_bytes = total_size;
    composite.page_size = page_size;
    composite.pte_size = donors[0].handle.pte_size;
    composite.backend_handle = donors[0].handle.backend_handle;
    composite.backing_kind = donors[0].handle.backing_kind;
    for (auto& d : donors) {
        auto& qw = d.handle.map_payload_qwords;
        composite.map_payload_qwords.insert(composite.map_payload_qwords.end(),
                                            qw.begin(), qw.end());
        auto& hpte = d.handle.host_pte_qwords;
        composite.host_pte_qwords.insert(composite.host_pte_qwords.end(),
                                         hpte.begin(), hpte.end());
    }

    umd::MemMapOptions map_opts;
    map_opts.allow_overwrite = false;
    map_opts.do_tlb_flush = true;
    st = umd::MemMapPtePop(new_va, total_size, composite, 0, map_opts);
    if (st != umd::Status::kSuccess) {
        LOG_ERROR("Defrag MemMapPtePop failed: %d", static_cast<int>(st));
        umd::MemAddressFree(new_va, total_size);
        for (auto& d : donors) {
            umd::MemRelease(&d.handle);
        }
        return false;
    }

    composite.backend_handle = 0;

    PageBlock new_block;
    new_block.va = new_va;
    new_block.size_bytes = total_size;
    new_block.page_size = page_size;
    new_block.stream = stream;
    new_block.stream_key = stream_key;
    new_block.handle = std::move(composite);

    {
        std::lock_guard<std::mutex> lock(defrag_mutex_);
        DefragRecord drec;
        for (auto& d : donors) {
            drec.donor_handles.push_back(std::move(d.handle));
        }
        defrag_records_[new_va] = std::move(drec);
    }

    {
        std::lock_guard<std::mutex> lock(pool_mutex_);
        large_pool_.AddSegment(std::move(new_block), aligned, stream_key, result);
    }

    {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        ++stats_.defrag_count;
        ++stats_.slow_path_count;
    }

    LOG_INFO("Defrag success: %zu donors -> new VA=0x%llx total=%zu aligned=%zu",
             donors.size(), static_cast<unsigned long long>(new_va), total_size, aligned);
    return true;
}

umd::Status AllocatorCore::AcquireMappedBlock(size_t size_bytes, size_t page_size, CUstream stream,
                                              PageBlock* out_block) {
    RuntimeCompatScope mode_scope;
    constexpr int kMaxAcquireRetries = 3;
    umd::Status last_st = umd::Status::kDriverError;
    for (int attempt = 0; attempt < kMaxAcquireRetries; ++attempt) {
        CUdeviceptr va = 0;
        const bool use_dummy_map =
            reserve_dummy_map_for_runtime_ &&
            (reserve_dummy_map_multi_page_ || (size_bytes <= page_size));
        umd::Status st = umd::MemAddressReserveEx(size_bytes, page_size,
                                                  use_dummy_map, &va);
        if (st != umd::Status::kSuccess) {
            last_st = st;
            break;
        }

        out_block->va = va;
        out_block->size_bytes = size_bytes;
        out_block->page_size = page_size;
        out_block->stream = stream;
        out_block->stream_key = StreamKey(stream);

        st = umd::MemCreateWithPFN(size_bytes, page_size, &out_block->handle);
        if (st != umd::Status::kSuccess) {
            (void)umd::MemAddressFree(va, size_bytes);
            last_st = st;
            if (st != umd::Status::kDriverError) {
                break;
            }
            continue;
        }

        umd::MemMapOptions map_opts;
        map_opts.allow_overwrite = false;
        map_opts.do_tlb_flush = true;

        if (stream != nullptr) {
#ifdef PAGEMOLD_USE_HIP
            std::call_once(g_async_slow_path_warn_once, []() {
                LOG_WARN("AMD async slow path currently preserves correctness with eager TLB flush "
                         "and stream synchronization after MemMapPtePopAsync; this is not yet the "
                         "fully overlapped flush-amortized allocator design described in osdi.tex.");
            });
#endif
            st = umd::MemMapPtePopAsync(va, size_bytes, out_block->handle, 0, stream, map_opts);
            if (st == umd::Status::kSuccess) {
#ifdef PAGEMOLD_USE_HIP
                hipError_t sync_res = hipStreamSynchronize(stream);
                if (sync_res != hipSuccess) {
                    LOG_ERROR("AcquireMappedBlock hipStreamSynchronize(map stream) failed: %d",
                              static_cast<int>(sync_res));
                    st = umd::Status::kDriverError;
                }
#else
                CUresult sync_res = cuStreamSynchronize(stream);
                if (sync_res != CUDA_SUCCESS) {
                    LOG_ERROR("AcquireMappedBlock cuStreamSynchronize(map stream) failed: %d",
                              static_cast<int>(sync_res));
                    st = umd::Status::kDriverError;
                }
#endif
            }
        } else {
            st = umd::MemMapPtePop(va, size_bytes, out_block->handle, 0, map_opts);
        }
        if (st == umd::Status::kSuccess) {
            std::lock_guard<std::mutex> lock(stats_mutex_);
            ++stats_.slow_path_count;
            return umd::Status::kSuccess;
        }

        (void)umd::MemRelease(&out_block->handle);
        out_block->handle = {};
        (void)umd::MemAddressFree(va, size_bytes);
        last_st = st;
        if (st != umd::Status::kDriverError) {
            break;
        }
        LOG_WARN("AcquireMappedBlock retry: attempt=%d size=%zu page=%zu",
                 attempt + 1, size_bytes, page_size);
    }
    return last_st;
}

umd::Status AllocatorCore::TryMallocFromSmallPool(void** dev_ptr, size_t size_bytes, CUstream stream,
                                                  size_t page_size) {
    if (page_size != 2ULL * 1024ULL * 1024ULL || small_pool_max_alloc_bytes_ == 0) {
        return umd::Status::kNotImplemented;
    }
    if (!small_pool_.Initialized() || size_bytes > small_pool_max_alloc_bytes_) {
        return umd::Status::kNotImplemented;
    }

    const uint64_t stream_key = StreamKey(stream);

    SmallBlockPool::AllocResult alloc_result{};
    {
        std::scoped_lock lock(pool_mutex_, allocs_mutex_);
        if (small_pool_.TryAllocate(size_bytes, stream_key, &alloc_result)) {
            AllocationRecord rec;
            rec.is_small_pool = true;
            rec.requested_bytes = size_bytes;
            rec.alloc_stream = stream;
            rec.small_pool_token = alloc_result.token;
            auto inserted =
                allocs_.emplace(reinterpret_cast<void*>(alloc_result.ptr), std::move(rec));
            if (!inserted.second) {
                LOG_ERROR("allocator_core duplicate live small-pool ptr reuse: ptr=0x%llx size=%zu",
                          static_cast<unsigned long long>(VA_INT(alloc_result.ptr)),
                          size_bytes);
                return umd::Status::kDriverError;
            }
            {
                std::lock_guard<std::mutex> stats_lock(stats_mutex_);
                ++stats_.alloc_count;
                ++stats_.small_pool_hit_count;
                stats_.live_bytes += size_bytes;
            }
            *dev_ptr = reinterpret_cast<void*>(alloc_result.ptr);
            return umd::Status::kSuccess;
        }
    }

    // No free block available; allocate a fresh 2MB segment and carve a block.
    PageBlock page_block;
    umd::Status st = AcquireMappedBlock(page_size, page_size, stream, &page_block);
    if (st != umd::Status::kSuccess) {
        return st;
    }
    {
        std::scoped_lock lock(pool_mutex_, allocs_mutex_);
        small_pool_.AddSegment(std::move(page_block), size_bytes, stream_key, &alloc_result);
        AllocationRecord rec;
        rec.is_small_pool = true;
        rec.requested_bytes = size_bytes;
        rec.alloc_stream = stream;
        rec.small_pool_token = alloc_result.token;
        auto inserted =
            allocs_.emplace(reinterpret_cast<void*>(alloc_result.ptr), std::move(rec));
        if (!inserted.second) {
            LOG_ERROR("allocator_core duplicate live small-pool ptr on new segment: ptr=0x%llx size=%zu",
                      static_cast<unsigned long long>(VA_INT(alloc_result.ptr)),
                      size_bytes);
            return umd::Status::kDriverError;
        }
        {
            std::lock_guard<std::mutex> stats_lock(stats_mutex_);
            ++stats_.alloc_count;
            stats_.live_bytes += size_bytes;
        }
        *dev_ptr = reinterpret_cast<void*>(alloc_result.ptr);
    }
    return umd::Status::kSuccess;
}

void AllocatorCore::EnqueueDeferredRelease(PageBlock&& block) {
    std::lock_guard<std::mutex> lock(deferred_mutex_);
    deferred_release_blocks_.push_back(std::move(block));
}

void AllocatorCore::DrainDeferredReleases() {
    std::vector<PageBlock> local;
    {
        std::lock_guard<std::mutex> lock(deferred_mutex_);
        local.swap(deferred_release_blocks_);
    }
    for (auto& b : local) {
        umd::Status st = ReleaseBlockToDriver(&b);
        if (st != umd::Status::kSuccess) {
            LOG_ERROR("Deferred release failed: %d", static_cast<int>(st));
        }
    }

    std::vector<PageBlock> released_small_segments;
    {
        std::lock_guard<std::mutex> lock(pool_mutex_);
        small_pool_.DrainPending(&released_small_segments);
    }
    for (auto& b : released_small_segments) {
        umd::Status st = ReleaseBlockToDriver(&b);
        if (st != umd::Status::kSuccess) {
            LOG_ERROR("Small-pool segment release failed: %d", static_cast<int>(st));
        }
    }
}

umd::Status AllocatorCore::MallocAsync(void** dev_ptr, size_t size_bytes, CUstream stream,
                                       const MallocOptions& options) {
    LoadConfigOnce();
    DrainDeferredReleases();
    if (dev_ptr == nullptr || size_bytes == 0 || options.page_size == 0) {
        return umd::Status::kInvalidParam;
    }
#ifdef PAGEMOLD_USE_HIP
    (void)stream;
    return umd::Status::kNotImplemented;
#else
    umd::Status small_pool_st = TryMallocFromSmallPool(dev_ptr, size_bytes, stream, options.page_size);
    if (small_pool_st == umd::Status::kSuccess) {
        return small_pool_st;
    }
    if (small_pool_st != umd::Status::kNotImplemented) {
        return small_pool_st;
    }

    const size_t aligned = AlignUp(size_bytes, options.page_size);
    const uint64_t stream_key = StreamKey(stream);

    {
        std::lock_guard<std::mutex> lock(pool_mutex_);
        LargeBlockPool::AllocResult pool_result{};
        if (large_pool_.TryAllocate(aligned, options.page_size, stream_key, &pool_result)) {
            CUdeviceptr va = pool_result.ptr;
            {
                std::lock_guard<std::mutex> allocs_lock(allocs_mutex_);
                AllocationRecord rec;
                rec.is_large_pool = true;
                rec.requested_bytes = size_bytes;
                rec.alloc_stream = stream;
                rec.large_pool_token = pool_result.token;
                allocs_[reinterpret_cast<void*>(va)] = std::move(rec);
            }
            {
                std::lock_guard<std::mutex> stats_lock(stats_mutex_);
                ++stats_.alloc_count;
                ++stats_.cache_hit_count;
                stats_.live_bytes += size_bytes;
            }
            *dev_ptr = reinterpret_cast<void*>(va);
            PM_TRACE("malloc_cache_hit", size_bytes, 0.0, 0);
            return umd::Status::kSuccess;
        }
    }
    {
        std::lock_guard<std::mutex> stats_lock(stats_mutex_);
        ++stats_.cache_miss_count;
    }

    LargeBlockPool::AllocResult defrag_result{};
    ScopedTimer defrag_timer;
    if (TryDefragAndAllocate(&defrag_result, aligned, options.page_size, stream_key, stream)) {
        CUdeviceptr va = defrag_result.ptr;
        {
            std::lock_guard<std::mutex> lock(allocs_mutex_);
            AllocationRecord rec;
            rec.is_large_pool = true;
            rec.requested_bytes = size_bytes;
            rec.alloc_stream = stream;
            rec.large_pool_token = defrag_result.token;
            allocs_[reinterpret_cast<void*>(va)] = std::move(rec);
        }
        {
            std::lock_guard<std::mutex> stats_lock(stats_mutex_);
            ++stats_.alloc_count;
            stats_.live_bytes += size_bytes;
        }
        *dev_ptr = reinterpret_cast<void*>(va);
        PM_TRACE("malloc_defrag", size_bytes, defrag_timer.ElapsedUs(), 0);
        return umd::Status::kSuccess;
    }

    ScopedTimer slow_timer;
    PageBlock block;
    umd::Status st = AcquireMappedBlock(aligned, options.page_size, stream, &block);
    if (st != umd::Status::kSuccess) {
        return st;
    }

    LargeBlockPool::AllocResult pool_result{};
    CUdeviceptr va;
    {
        std::lock_guard<std::mutex> lock(pool_mutex_);
        large_pool_.AddSegment(std::move(block), aligned, stream_key, &pool_result);
        va = pool_result.ptr;
    }
    {
        std::lock_guard<std::mutex> lock(allocs_mutex_);
        AllocationRecord rec;
        rec.is_large_pool = true;
        rec.requested_bytes = size_bytes;
        rec.alloc_stream = stream;
        rec.large_pool_token = pool_result.token;
        allocs_[reinterpret_cast<void*>(va)] = std::move(rec);
    }
    {
        std::lock_guard<std::mutex> stats_lock(stats_mutex_);
        ++stats_.alloc_count;
        stats_.live_bytes += size_bytes;
    }

    *dev_ptr = reinterpret_cast<void*>(va);
    PM_TRACE("malloc_slow_path", size_bytes, slow_timer.ElapsedUs(), 0);
    return umd::Status::kSuccess;
#endif
}

umd::Status AllocatorCore::FreeAsync(void* dev_ptr, CUstream stream) {
    LoadConfigOnce();
    DrainDeferredReleases();
    if (dev_ptr == nullptr) {
        return umd::Status::kInvalidParam;
    }
#ifdef PAGEMOLD_USE_HIP
    (void)stream;
    return umd::Status::kNotImplemented;
#else
    AllocationRecord rec;
    CUstream alloc_stream = nullptr;
    {
        std::lock_guard<std::mutex> lock(allocs_mutex_);
        auto it = allocs_.find(dev_ptr);
        if (it == allocs_.end()) {
            return umd::Status::kInvalidParam;
        }
        alloc_stream = it->second.alloc_stream;
    }
    umd::Status order_st = EnsureStreamOrder(alloc_stream, stream);
    if (order_st != umd::Status::kSuccess) {
        LOG_ERROR("cross-stream free dependency setup failed");
        return order_st;
    }
    {
        std::lock_guard<std::mutex> lock(allocs_mutex_);
        auto it = allocs_.find(dev_ptr);
        if (it == allocs_.end()) {
            return umd::Status::kInvalidParam;
        }
        rec = std::move(it->second);
        allocs_.erase(it);
    }
    for (uint64_t use_stream_key : rec.use_stream_keys) {
        CUstream use_stream = reinterpret_cast<CUstream>(static_cast<uintptr_t>(use_stream_key));
        if (use_stream == nullptr || use_stream == stream || use_stream == alloc_stream) {
            continue;
        }
        order_st = EnsureStreamOrder(use_stream, stream);
        if (order_st != umd::Status::kSuccess) {
            LOG_ERROR("recorded-stream free dependency setup failed");
            return order_st;
        }
    }
    {
        std::lock_guard<std::mutex> stats_lock(stats_mutex_);
        ++stats_.free_count;
        if (stats_.live_bytes >= rec.requested_bytes) {
            stats_.live_bytes -= rec.requested_bytes;
        } else {
            stats_.live_bytes = 0;
        }
    }
    PM_TRACE("free", rec.requested_bytes, 0.0, 0);

    if (rec.is_small_pool) {
        stream_event_handle_t event = nullptr;
        umd::Status event_st = stream_event_create(&event);
        if (event_st != umd::Status::kSuccess) {
            LOG_ERROR("small-pool free event create failed: %s", stream_last_error_string());
            return event_st;
        }
        event_st = stream_event_record(event, stream);
        if (event_st != umd::Status::kSuccess) {
            LOG_ERROR("small-pool free event record failed: %s", stream_last_error_string());
            stream_event_destroy(event);
            return event_st;
        }
        {
            std::lock_guard<std::mutex> lock(pool_mutex_);
            small_pool_.EnqueueFree(rec.small_pool_token, StreamKey(stream), event);
        }
        return umd::Status::kSuccess;
    }

    AsyncFreeTask* task = new AsyncFreeTask();
    task->core = this;
    task->stream_key = StreamKey(stream);
    task->is_large_pool = rec.is_large_pool;
    task->large_pool_token = rec.large_pool_token;
    if (!rec.is_large_pool) {
        task->block = std::move(rec.block);
    }

    OnAsyncFreeEnqueue();
    umd::Status launch_st = stream_launch_host_func(stream, AsyncFreeCallback, task);
    if (launch_st != umd::Status::kSuccess) {
        LOG_ERROR(
            "launch host callback failed: large_pool=%d free_stream=%llu "
            "peek_err=%s last_err=%s",
            task->is_large_pool ? 1 : 0,
            static_cast<unsigned long long>(task->stream_key),
            stream_peek_error_string(),
            stream_last_error_string());
        OnAsyncFreeComplete();
        delete task;
        return umd::Status::kDriverError;
    }

    return umd::Status::kSuccess;
#endif
}

umd::Status AllocatorCore::RecordStream(void* dev_ptr, CUstream stream) {
    LoadConfigOnce();
    if (dev_ptr == nullptr || stream == nullptr) {
        return umd::Status::kInvalidParam;
    }
#ifdef PAGEMOLD_USE_HIP
    (void)dev_ptr;
    (void)stream;
    return umd::Status::kNotImplemented;
#else
    const uint64_t stream_key = StreamKey(stream);
    std::lock_guard<std::mutex> lock(allocs_mutex_);
    auto it = allocs_.find(dev_ptr);
    if (it == allocs_.end()) {
        return umd::Status::kInvalidParam;
    }
    if (stream == it->second.alloc_stream) {
        return umd::Status::kSuccess;
    }
    auto& keys = it->second.use_stream_keys;
    if (std::find(keys.begin(), keys.end(), stream_key) == keys.end()) {
        keys.push_back(stream_key);
    }
    return umd::Status::kSuccess;
#endif
}

Stats AllocatorCore::GetStats() const {
    Stats out;
    {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        out = stats_;
    }
    {
        std::lock_guard<std::mutex> lock(pool_mutex_);
        out.small_pool_segment_count = static_cast<uint64_t>(small_pool_.SegmentCount());
        out.cached_bytes = static_cast<uint64_t>(large_pool_.cached_bytes());
    }
    return out;
}

AllocatorDebugConfig AllocatorCore::GetDebugConfig() const {
    AllocatorDebugConfig out{};
    out.cache_max_bytes = static_cast<uint64_t>(cache_max_bytes_);
    out.small_pool_max_alloc_bytes = static_cast<uint64_t>(small_pool_max_alloc_bytes_);
    out.reserve_dummy_map_for_runtime = reserve_dummy_map_for_runtime_;
    out.reserve_dummy_map_multi_page = reserve_dummy_map_multi_page_;
    return out;
}

umd::Status AllocatorCore::ReleaseCachedBlocks() {
    LoadConfigOnce();
    DrainDeferredReleases();

#ifdef PAGEMOLD_USE_HIP
    return umd::Status::kNotImplemented;
#else
    std::vector<PageBlock> evicted;
    {
        std::lock_guard<std::mutex> lock(pool_mutex_);
        large_pool_.ReleaseWholeSegments(&evicted);
    }

    for (auto& block : evicted) {
        umd::Status st = ReleaseBlockToDriver(&block);
        if (st != umd::Status::kSuccess) {
            LOG_ERROR("emptyCache release failed: %d", static_cast<int>(st));
            return st;
        }
    }
    return umd::Status::kSuccess;
#endif
}

}  // namespace allocator
}  // namespace core
}  // namespace pagemold
}  // namespace moonbright
