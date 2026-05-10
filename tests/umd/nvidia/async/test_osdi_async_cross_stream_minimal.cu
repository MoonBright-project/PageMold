#include <cstdio>
#include <cstdlib>
#include <cstring>

#include <cuda.h>
#include <cuda_runtime.h>

#include "runtime.h"

namespace {

enum class Mode {
    kSame,
    kCross,
    kBoth,
};

Mode ParseMode(const char* s) {
    if (s == nullptr) {
        return Mode::kBoth;
    }
    if (std::strcmp(s, "same") == 0) {
        return Mode::kSame;
    }
    if (std::strcmp(s, "cross") == 0) {
        return Mode::kCross;
    }
    return Mode::kBoth;
}

bool RunCase(const char* tag,
             cudaStream_t alloc_stream,
             cudaStream_t free_stream,
             int iters,
             size_t size_bytes) {
    for (int i = 0; i < iters; ++i) {
        void* p = nullptr;
        auto st = moonbright::pagemold::core::pm_malloc_async(&p, size_bytes, alloc_stream);
        if (st != moonbright::pagemold::umd::Status::kSuccess || p == nullptr) {
            std::printf("[%s] pm_malloc_async failed iter=%d st=%d\n",
                        tag, i, static_cast<int>(st));
            return false;
        }

        cudaError_t merr = cudaMemsetAsync(p, 0x3c, size_bytes, alloc_stream);
        if (merr != cudaSuccess) {
            std::printf("[%s] cudaMemsetAsync failed iter=%d ptr=%p size=%zu err=%d (%s)\n",
                        tag, i, p, size_bytes, static_cast<int>(merr), cudaGetErrorString(merr));
            return false;
        }

        st = moonbright::pagemold::core::pm_free_async(p, free_stream);
        if (st != moonbright::pagemold::umd::Status::kSuccess) {
            std::printf("[%s] pm_free_async failed iter=%d st=%d\n",
                        tag, i, static_cast<int>(st));
            return false;
        }
    }

    if (cudaStreamSynchronize(alloc_stream) != cudaSuccess ||
        cudaStreamSynchronize(free_stream) != cudaSuccess) {
        std::printf("[%s] cudaStreamSynchronize failed\n", tag);
        return false;
    }

    moonbright::pagemold::core::AllocatorStats stats;
    auto st = moonbright::pagemold::core::pm_allocator_get_stats(&stats);
    if (st != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("[%s] pm_allocator_get_stats failed st=%d\n",
                    tag, static_cast<int>(st));
        return false;
    }
    if (stats.inflight_async_free_count != 0 || stats.live_bytes != 0) {
        std::printf("[%s] allocator not drained inflight=%llu live=%llu\n",
                    tag,
                    static_cast<unsigned long long>(stats.inflight_async_free_count),
                    static_cast<unsigned long long>(stats.live_bytes));
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    int iters = 64;
    size_t size_bytes = 2ULL * 1024ULL * 1024ULL;  // force page-path
    Mode mode = Mode::kBoth;

    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--mode=", 7) == 0) {
            mode = ParseMode(argv[i] + 7);
        } else if (std::strncmp(argv[i], "--iters=", 8) == 0) {
            iters = std::atoi(argv[i] + 8);
        }
    }

    CUresult res = cuInit(0);
    if (res != CUDA_SUCCESS) {
        if (res == CUDA_ERROR_NO_DEVICE ||
            res == CUDA_ERROR_SYSTEM_DRIVER_MISMATCH ||
            res == CUDA_ERROR_OPERATING_SYSTEM
#ifdef CUDA_ERROR_SYSTEM_NOT_READY
            || res == CUDA_ERROR_SYSTEM_NOT_READY
#endif
            ) {
            std::printf("SKIP: cuInit infra/environment issue: %d\n", static_cast<int>(res));
            return 77;
        }
        std::printf("cuInit failed: %d\n", static_cast<int>(res));
        return 1;
    }

    CUdevice dev = 0;
    if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS) {
        std::printf("cuDeviceGet failed\n");
        return 1;
    }

    CUcontext ctx = nullptr;
    if (cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS) {
        std::printf("cuDevicePrimaryCtxRetain failed\n");
        return 1;
    }
    if (cuCtxSetCurrent(ctx) != CUDA_SUCCESS) {
        std::printf("cuCtxSetCurrent failed\n");
        cuDevicePrimaryCtxRelease(dev);
        return 1;
    }

    cudaStream_t s0 = nullptr;
    cudaStream_t s1 = nullptr;
    if (cudaStreamCreate(&s0) != cudaSuccess || cudaStreamCreate(&s1) != cudaSuccess) {
        std::printf("cudaStreamCreate failed\n");
        cuDevicePrimaryCtxRelease(dev);
        return 1;
    }

    bool ok = true;
    if (mode == Mode::kSame || mode == Mode::kBoth) {
        ok = ok && RunCase("same-stream", s0, s0, iters, size_bytes);
    }
    if (mode == Mode::kCross || mode == Mode::kBoth) {
        ok = ok && RunCase("cross-stream", s0, s1, iters, size_bytes);
    }

    cudaStreamDestroy(s0);
    cudaStreamDestroy(s1);
    cuDevicePrimaryCtxRelease(dev);

    if (!ok) {
        return 1;
    }
    std::printf("OK\n");
    return 0;
}
