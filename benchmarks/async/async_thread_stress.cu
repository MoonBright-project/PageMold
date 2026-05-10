#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

#include "runtime.h"

#define CUDA_RT_CHECK(expr)                                                            \
    do {                                                                               \
        cudaError_t _err = (expr);                                                     \
        if (_err != cudaSuccess) {                                                     \
            std::fprintf(stderr, "CUDA runtime error: %s\n", cudaGetErrorString(_err)); \
            return 1;                                                                  \
        }                                                                              \
    } while (0)

#define CUDA_DRV_CHECK(expr)                                                           \
    do {                                                                               \
        CUresult _err = (expr);                                                        \
        if (_err != CUDA_SUCCESS) {                                                    \
            std::fprintf(stderr, "CUDA driver error: %d\n", static_cast<int>(_err));  \
            return 1;                                                                  \
        }                                                                              \
    } while (0)

struct WorkerResult {
    int failures = 0;
};

static void worker_loop(int iters, size_t bytes, WorkerResult* out) {
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        out->failures = 1;
        return;
    }

    for (int i = 0; i < iters; ++i) {
        void* ptr = nullptr;
        auto st = moonbright::pagemold::core::pm_malloc_async(&ptr, bytes, stream);
        if (st != moonbright::pagemold::umd::Status::kSuccess || ptr == nullptr) {
            out->failures++;
            continue;
        }
        if (cudaMemsetAsync(ptr, 0x7f, bytes, stream) != cudaSuccess) {
            out->failures++;
        }
        st = moonbright::pagemold::core::pm_free_async(ptr, stream);
        if (st != moonbright::pagemold::umd::Status::kSuccess) {
            out->failures++;
        }
    }

    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        out->failures++;
    }
    cudaStreamDestroy(stream);
}

int main(int argc, char** argv) {
    int threads = 8;
    int iters = 1000;
    size_t bytes = 64ULL * 1024ULL;
    if (argc > 1) threads = std::atoi(argv[1]);
    if (argc > 2) iters = std::atoi(argv[2]);
    if (argc > 3) bytes = static_cast<size_t>(std::strtoull(argv[3], nullptr, 10));
    if (threads < 1 || iters < 1 || bytes == 0) {
        std::fprintf(stderr, "usage: %s [threads] [iters] [bytes]\n", argv[0]);
        return 1;
    }

    CUDA_DRV_CHECK(cuInit(0));
    CUDA_RT_CHECK(cudaFree(0));

    std::vector<std::thread> pool;
    std::vector<WorkerResult> results(static_cast<size_t>(threads));
    pool.reserve(static_cast<size_t>(threads));

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < threads; ++i) {
        pool.emplace_back(worker_loop, iters, bytes, &results[static_cast<size_t>(i)]);
    }
    for (auto& t : pool) {
        t.join();
    }
    auto t1 = std::chrono::steady_clock::now();

    int failures = 0;
    for (const auto& r : results) {
        failures += r.failures;
    }

    moonbright::pagemold::core::AllocatorStats stats;
    auto st = moonbright::pagemold::core::pm_allocator_get_stats(&stats);
    if (st != moonbright::pagemold::umd::Status::kSuccess) {
        std::fprintf(stderr, "pm_allocator_get_stats failed: %d\n", static_cast<int>(st));
        return 1;
    }

    const double sec = std::chrono::duration<double>(t1 - t0).count();
    const double ops = static_cast<double>(threads) * static_cast<double>(iters);
    std::printf("thread-stress threads=%d iters=%d bytes=%zu failures=%d\n",
                threads, iters, bytes, failures);
    std::printf("elapsed=%.3f sec throughput=%.1f alloc-free pairs/s\n", sec, ops / sec);
    std::printf("allocator stats: alloc=%llu free=%llu inflight=%llu live=%llu cached=%llu small_pool_segments=%llu\n",
                static_cast<unsigned long long>(stats.alloc_count),
                static_cast<unsigned long long>(stats.free_count),
                static_cast<unsigned long long>(stats.inflight_async_free_count),
                static_cast<unsigned long long>(stats.live_bytes),
                static_cast<unsigned long long>(stats.cached_bytes),
                static_cast<unsigned long long>(stats.small_pool_segment_count));

    return failures == 0 ? 0 : 2;
}
