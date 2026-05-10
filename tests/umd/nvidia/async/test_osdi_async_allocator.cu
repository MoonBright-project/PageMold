#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "runtime.h"

int main() {
    constexpr size_t kPageSize = 2ULL * 1024ULL * 1024ULL;
    constexpr size_t kSmallSize = 32ULL * 1024ULL;

    (void)setenv("PAGEMOLD_ASYNC_SMALL_POOL_MAX_BYTES", "1048576", 1);
    (void)setenv("PAGEMOLD_ASYNC_CACHE_MAX_BYTES", "268435456", 1);

    CUresult res = cuInit(0);
    if (res != CUDA_SUCCESS) {
        if (res == CUDA_ERROR_NO_DEVICE ||
            res == CUDA_ERROR_SYSTEM_DRIVER_MISMATCH ||
            res == CUDA_ERROR_OPERATING_SYSTEM
#ifdef CUDA_ERROR_SYSTEM_NOT_READY
            || res == CUDA_ERROR_SYSTEM_NOT_READY
#endif
            ) {
            std::printf("SKIP: cuInit infra/environment issue: %d\n", res);
            return 77;
        }
        std::printf("cuInit failed: %d\n", res);
        return 1;
    }

    CUdevice dev = 0;
    if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS) {
        std::printf("cuDeviceGet failed\n");
        return 1;
    }

    CUcontext ctx;
    if (cuCtxCreate(&ctx, 0, dev) != CUDA_SUCCESS) {
        std::printf("cuCtxCreate failed\n");
        return 1;
    }

    cudaStream_t stream = nullptr;
    cudaStream_t stream2 = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess ||
        cudaStreamCreate(&stream2) != cudaSuccess) {
        std::printf("cudaStreamCreate failed\n");
        cuCtxDestroy(ctx);
        return 1;
    }

    // Phase A: small allocations should be served by the small-pool path.
    for (int i = 0; i < 4; ++i) {
        void* ptr = nullptr;
        auto st = moonbright::pagemold::core::pm_malloc_async(&ptr, kSmallSize, stream);
        if (st != moonbright::pagemold::umd::Status::kSuccess || ptr == nullptr) {
            std::printf("pm_malloc_async(small_pool) failed: %d\n", static_cast<int>(st));
            return 1;
        }
        if (cudaMemsetAsync(ptr, 0x5a, kSmallSize, stream) != cudaSuccess) {
            std::printf("cudaMemsetAsync(small_pool) failed\n");
            return 1;
        }
        st = moonbright::pagemold::core::pm_free_async(ptr, stream);
        if (st != moonbright::pagemold::umd::Status::kSuccess) {
            std::printf("pm_free_async(small_pool) failed: %d\n", static_cast<int>(st));
            return 1;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            std::printf("cudaStreamSynchronize(small_pool) failed\n");
            return 1;
        }
    }

    // Phase B: page-sized allocations should hit page cache on second allocation.
    void* page_ptr = nullptr;
    auto st = moonbright::pagemold::core::pm_malloc_async(&page_ptr, kPageSize, stream);
    if (st != moonbright::pagemold::umd::Status::kSuccess || page_ptr == nullptr) {
        std::printf("pm_malloc_async(page) failed: %d\n", static_cast<int>(st));
        return 1;
    }
    if (cudaMemsetAsync(page_ptr, 0x3c, kPageSize, stream) != cudaSuccess) {
        std::printf("cudaMemsetAsync(page) failed\n");
        return 1;
    }
    st = moonbright::pagemold::core::pm_free_async(page_ptr, stream);
    if (st != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("pm_free_async(page) failed: %d\n", static_cast<int>(st));
        return 1;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        std::printf("cudaStreamSynchronize(page free) failed\n");
        return 1;
    }

    st = moonbright::pagemold::core::pm_malloc_async(&page_ptr, kPageSize, stream);
    if (st != moonbright::pagemold::umd::Status::kSuccess || page_ptr == nullptr) {
        std::printf("pm_malloc_async(page 2nd) failed: %d\n", static_cast<int>(st));
        return 1;
    }
    st = moonbright::pagemold::core::pm_free_async(page_ptr, stream);
    if (st != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("pm_free_async(page 2nd) failed: %d\n", static_cast<int>(st));
        return 1;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        std::printf("cudaStreamSynchronize(page 2nd free) failed\n");
        return 1;
    }

    // Cross-stream sanity: allocator path should accept and order on another stream.
    st = moonbright::pagemold::core::pm_malloc_async(&page_ptr, kPageSize, stream2);
    if (st != moonbright::pagemold::umd::Status::kSuccess || page_ptr == nullptr) {
        std::printf("pm_malloc_async(stream2) failed: %d\n", static_cast<int>(st));
        return 1;
    }
    st = moonbright::pagemold::core::pm_free_async(page_ptr, stream2);
    if (st != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("pm_free_async(stream2) failed: %d\n", static_cast<int>(st));
        return 1;
    }
    if (cudaStreamSynchronize(stream2) != cudaSuccess) {
        std::printf("cudaStreamSynchronize(stream2) failed\n");
        return 1;
    }

    moonbright::pagemold::core::AllocatorStats stats;
    st = moonbright::pagemold::core::pm_allocator_get_stats(&stats);
    if (st != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("pm_allocator_get_stats failed: %d\n", static_cast<int>(st));
        return 1;
    }

    if (stats.alloc_count < 7 || stats.free_count < 7) {
        std::printf("unexpected stats alloc=%llu free=%llu\n",
                    static_cast<unsigned long long>(stats.alloc_count),
                    static_cast<unsigned long long>(stats.free_count));
        return 1;
    }
    if (stats.cache_hit_count == 0) {
        std::printf("expected cache hit, got 0\n");
        return 1;
    }
    if (stats.inflight_async_free_count != 0 || stats.live_bytes != 0) {
        std::printf("unexpected inflight/live after sync: inflight=%llu live=%llu\n",
                    static_cast<unsigned long long>(stats.inflight_async_free_count),
                    static_cast<unsigned long long>(stats.live_bytes));
        return 1;
    }

    cudaStreamDestroy(stream2);
    cudaStreamDestroy(stream);
    cuCtxDestroy(ctx);
    std::printf("OK\n");
    return 0;
}
