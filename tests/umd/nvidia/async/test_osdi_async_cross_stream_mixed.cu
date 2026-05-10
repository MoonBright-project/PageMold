#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "runtime.h"
#include "umd_api.h"

namespace {

enum class Profile {
    kSmall,
    kMedium,
    kStress,
};

Profile ParseProfile(const char* s) {
    if (s == nullptr) {
        return Profile::kMedium;
    }
    if (std::strcmp(s, "small") == 0) {
        return Profile::kSmall;
    }
    if (std::strcmp(s, "stress") == 0) {
        return Profile::kStress;
    }
    return Profile::kMedium;
}

std::vector<size_t> BuildSizeMix(Profile p) {
    if (p == Profile::kSmall) {
        return {
            4ULL * 1024ULL,
            64ULL * 1024ULL,
            2ULL * 1024ULL * 1024ULL
        };
    }
    if (p == Profile::kStress) {
        return {
            4ULL * 1024ULL,
            64ULL * 1024ULL,
            512ULL * 1024ULL,
            2ULL * 1024ULL * 1024ULL,
            4ULL * 1024ULL * 1024ULL
        };
    }
    return {
        4ULL * 1024ULL,
        64ULL * 1024ULL,
        512ULL * 1024ULL,
        2ULL * 1024ULL * 1024ULL
    };
}

}  // namespace

int main(int argc, char** argv) {
    int iters = 64;
    int num_streams = 2;
    Profile profile = Profile::kMedium;

    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--iters=", 8) == 0) {
            iters = std::atoi(argv[i] + 8);
        }
        else if (std::strncmp(argv[i], "--streams=", 10) == 0) {
            num_streams = std::atoi(argv[i] + 10);
        }
        else if (std::strncmp(argv[i], "--profile=", 10) == 0) {
            profile = ParseProfile(argv[i] + 10);
        }
    }
    if (iters <= 0 || num_streams <= 0) {
        std::printf("invalid args: iters=%d streams=%d\n", iters, num_streams);
        return 1;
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

    CUcontext ctx = nullptr;
    if (cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS) {
        std::printf("cuDevicePrimaryCtxRetain failed\n");
        return 1;
    }
    if (cuCtxSetCurrent(ctx) != CUDA_SUCCESS) {
        std::printf("cuCtxSetCurrent failed\n");
        return 1;
    }

    std::vector<cudaStream_t> streams(static_cast<size_t>(num_streams), nullptr);
    for (int i = 0; i < num_streams; ++i) {
        if (cudaStreamCreate(&streams[static_cast<size_t>(i)]) != cudaSuccess) {
            std::printf("cudaStreamCreate failed at i=%d\n", i);
            for (int j = 0; j < i; ++j) {
                cudaStreamDestroy(streams[static_cast<size_t>(j)]);
            }
            cuDevicePrimaryCtxRelease(dev);
            return 1;
        }
    }

    const std::vector<size_t> sizes = BuildSizeMix(profile);
    std::printf("[mixed] profile=%s iters=%d streams=%d sizes=%zu\n",
                profile == Profile::kSmall ? "small" : (profile == Profile::kStress ? "stress" : "medium"),
                iters, num_streams, sizes.size());

    for (int iter = 0; iter < iters; ++iter) {
        for (size_t i = 0; i < sizes.size(); ++i) {
            const size_t alloc_idx = static_cast<size_t>((iter + static_cast<int>(i)) % num_streams);
            const size_t free_idx = static_cast<size_t>((iter + static_cast<int>(i) + 1) % num_streams);
            cudaStream_t alloc_stream = streams[alloc_idx];
            cudaStream_t free_stream = streams[free_idx];

            void* p = nullptr;
            auto st = moonbright::pagemold::core::pm_malloc_async(&p, sizes[i], alloc_stream);
            if (st != moonbright::pagemold::umd::Status::kSuccess || p == nullptr) {
                auto err = moonbright::pagemold::umd::GetLastError();
                std::printf("pm_malloc_async failed iter=%d i=%zu st=%d msg=%s\n",
                            iter, i, static_cast<int>(st), err.message ? err.message : "");
                return 1;
            }

            cudaError_t merr = cudaMemsetAsync(
                p, static_cast<int>(0x10 + (i & 0x7)), sizes[i], alloc_stream);
            if (merr != cudaSuccess) {
                std::printf("cudaMemsetAsync failed iter=%d i=%zu ptr=%p size=%zu err=%d (%s)\n",
                            iter, i, p, sizes[i], static_cast<int>(merr),
                            cudaGetErrorString(merr));
                return 1;
            }
            cudaError_t perr = cudaPeekAtLastError();
            if (perr != cudaSuccess) {
                std::printf("cudaPeekAtLastError failed iter=%d i=%zu err=%d (%s)\n",
                            iter, i, static_cast<int>(perr), cudaGetErrorString(perr));
                return 1;
            }
            perr = cudaStreamQuery(alloc_stream);
            if (perr != cudaSuccess && perr != cudaErrorNotReady) {
                std::printf("cudaStreamQuery(alloc_stream) failed iter=%d i=%zu err=%d (%s)\n",
                            iter, i, static_cast<int>(perr), cudaGetErrorString(perr));
                return 1;
            }

            st = moonbright::pagemold::core::pm_free_async(p, free_stream);
            if (st != moonbright::pagemold::umd::Status::kSuccess) {
                auto err = moonbright::pagemold::umd::GetLastError();
                std::printf("pm_free_async failed iter=%d i=%zu st=%d msg=%s\n",
                            iter, i, static_cast<int>(st), err.message ? err.message : "");
                return 1;
            }
        }
    }

    for (cudaStream_t s : streams) {
        if (cudaStreamSynchronize(s) != cudaSuccess) {
            std::printf("cudaStreamSynchronize failed\n");
            return 1;
        }
    }

    moonbright::pagemold::core::AllocatorStats stats;
    auto st = moonbright::pagemold::core::pm_allocator_get_stats(&stats);
    if (st != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("pm_allocator_get_stats failed: %d\n", static_cast<int>(st));
        return 1;
    }
    if (stats.inflight_async_free_count != 0 || stats.live_bytes != 0) {
        std::printf("leak detected inflight=%llu live=%llu\n",
                    static_cast<unsigned long long>(stats.inflight_async_free_count),
                    static_cast<unsigned long long>(stats.live_bytes));
        return 1;
    }

    for (cudaStream_t s : streams) {
        cudaStreamDestroy(s);
    }
    cuDevicePrimaryCtxRelease(dev);
    std::printf("OK\n");
    return 0;
}
