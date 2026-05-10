#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "runtime.h"

#define CUDA_RT_CHECK(expr)                                                         \
    do {                                                                            \
        cudaError_t _err = (expr);                                                  \
        if (_err != cudaSuccess) {                                                  \
            std::fprintf(stderr, "CUDA runtime error: %s\n", cudaGetErrorString(_err)); \
            return 1;                                                               \
        }                                                                           \
    } while (0)

#define CUDA_DRV_CHECK(expr)                                                        \
    do {                                                                            \
        CUresult _err = (expr);                                                     \
        if (_err != CUDA_SUCCESS) {                                                 \
            std::fprintf(stderr, "CUDA driver error: %d\n", static_cast<int>(_err));   \
            return 1;                                                               \
        }                                                                           \
    } while (0)

static double run_cuda_malloc_async(int iters, size_t bytes, const std::vector<cudaStream_t>& streams) {
    cudaEvent_t start, stop;
    CUDA_RT_CHECK(cudaEventCreate(&start));
    CUDA_RT_CHECK(cudaEventCreate(&stop));
    CUDA_RT_CHECK(cudaEventRecord(start));
    std::vector<void*> ptrs(streams.size(), nullptr);
    for (int i = 0; i < iters; ++i) {
        for (size_t s = 0; s < streams.size(); ++s) {
            CUDA_RT_CHECK(cudaMallocAsync(&ptrs[s], bytes, streams[s]));
        }
        for (size_t s = 0; s < streams.size(); ++s) {
            CUDA_RT_CHECK(cudaMemsetAsync(ptrs[s], static_cast<int>(0x11 + (s & 0x3f)), bytes, streams[s]));
        }
        for (size_t s = 0; s < streams.size(); ++s) {
            CUDA_RT_CHECK(cudaFreeAsync(ptrs[s], streams[s]));
        }
    }
    CUDA_RT_CHECK(cudaEventRecord(stop));
    CUDA_RT_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_RT_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_RT_CHECK(cudaEventDestroy(start));
    CUDA_RT_CHECK(cudaEventDestroy(stop));
    return static_cast<double>(ms) * 1000.0 / static_cast<double>(iters);
}

static double run_pagemold_async(int iters, size_t bytes, const std::vector<cudaStream_t>& streams) {
    cudaEvent_t start, stop;
    CUDA_RT_CHECK(cudaEventCreate(&start));
    CUDA_RT_CHECK(cudaEventCreate(&stop));
    CUDA_RT_CHECK(cudaEventRecord(start));
    std::vector<void*> ptrs(streams.size(), nullptr);
    for (int i = 0; i < iters; ++i) {
        for (size_t s = 0; s < streams.size(); ++s) {
            auto st = moonbright::pagemold::core::pm_malloc_async(&ptrs[s], bytes, streams[s]);
            if (st != moonbright::pagemold::umd::Status::kSuccess) {
                std::fprintf(stderr, "pm_malloc_async failed at stream=%zu: %d\n",
                             s, static_cast<int>(st));
                return -1.0;
            }
        }
        for (size_t s = 0; s < streams.size(); ++s) {
            CUDA_RT_CHECK(cudaMemsetAsync(ptrs[s], static_cast<int>(0x11 + (s & 0x3f)), bytes, streams[s]));
        }
        for (size_t s = 0; s < streams.size(); ++s) {
            auto st = moonbright::pagemold::core::pm_free_async(ptrs[s], streams[s]);
            if (st != moonbright::pagemold::umd::Status::kSuccess) {
                std::fprintf(stderr, "pm_free_async failed at stream=%zu: %d\n",
                             s, static_cast<int>(st));
                return -1.0;
            }
        }
    }
    CUDA_RT_CHECK(cudaEventRecord(stop));
    CUDA_RT_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_RT_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_RT_CHECK(cudaEventDestroy(start));
    CUDA_RT_CHECK(cudaEventDestroy(stop));
    return static_cast<double>(ms) * 1000.0 / static_cast<double>(iters);
}

int main(int argc, char** argv) {
    int iters = 1000;
    size_t bytes = 256ULL * 1024ULL;
    int stream_count = 2;
    if (argc > 1) {
        iters = std::atoi(argv[1]);
    }
    if (argc > 2) {
        bytes = static_cast<size_t>(std::strtoull(argv[2], nullptr, 10));
    }
    for (int i = 3; i < argc; ++i) {
        if (std::string(argv[i]) == "--streams" && (i + 1) < argc) {
            stream_count = std::atoi(argv[i + 1]);
            ++i;
        }
    }
    if (stream_count < 1) {
        std::fprintf(stderr, "--streams must be >= 1\n");
        return 1;
    }

    CUDA_DRV_CHECK(cuInit(0));
    CUDA_RT_CHECK(cudaFree(0));

    std::vector<cudaStream_t> streams(static_cast<size_t>(stream_count));
    for (int i = 0; i < stream_count; ++i) {
        CUDA_RT_CHECK(cudaStreamCreate(&streams[static_cast<size_t>(i)]));
    }

    // Warmup
    (void)run_cuda_malloc_async(20, bytes, streams);
    (void)run_pagemold_async(20, bytes, streams);
    for (cudaStream_t s : streams) {
        CUDA_RT_CHECK(cudaStreamSynchronize(s));
    }

    const double cuda_us = run_cuda_malloc_async(iters, bytes, streams);
    const double osdi_us = run_pagemold_async(iters, bytes, streams);
    if (osdi_us < 0.0) {
        return 1;
    }

    moonbright::pagemold::core::AllocatorStats stats;
    auto st = moonbright::pagemold::core::pm_allocator_get_stats(&stats);
    if (st != moonbright::pagemold::umd::Status::kSuccess) {
        std::fprintf(stderr, "pm_allocator_get_stats failed: %d\n", static_cast<int>(st));
        return 1;
    }

    std::printf("multi-stream async alloc/free streams=%d bytes=%zu iters=%d\n",
                stream_count, bytes, iters);
    std::printf("cudaMallocAsync   avg_per_iter=%.3f us\n", cuda_us);
    std::printf("PageMold OSDI     avg_per_iter=%.3f us\n", osdi_us);
    std::printf("allocator stats: alloc=%llu free=%llu slow=%llu cache_hit=%llu cache_miss=%llu small_pool_hit=%llu small_pool_segments=%llu\n",
                static_cast<unsigned long long>(stats.alloc_count),
                static_cast<unsigned long long>(stats.free_count),
                static_cast<unsigned long long>(stats.slow_path_count),
                static_cast<unsigned long long>(stats.cache_hit_count),
                static_cast<unsigned long long>(stats.cache_miss_count),
                static_cast<unsigned long long>(stats.small_pool_hit_count),
                static_cast<unsigned long long>(stats.small_pool_segment_count));

    for (cudaStream_t s : streams) {
        CUDA_RT_CHECK(cudaStreamDestroy(s));
    }
    return 0;
}
