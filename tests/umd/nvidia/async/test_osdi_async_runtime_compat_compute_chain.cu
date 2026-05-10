#include <cstdio>
#include <cstdint>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "runtime.h"

namespace {

__global__ void FillU32Kernel(uint32_t* ptr, size_t count, uint32_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        ptr[idx] = seed + static_cast<uint32_t>(idx & 0xffff);
    }
}

__global__ void AddU32Kernel(const uint32_t* a, const uint32_t* b, uint32_t* out, size_t count) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        out[idx] = a[idx] + b[idx] + 1U;
    }
}

bool CheckCuda(cudaError_t err, const char* what) {
    if (err == cudaSuccess) {
        return true;
    }
    std::printf("%s failed: %d (%s)\n", what, static_cast<int>(err), cudaGetErrorString(err));
    return false;
}

bool RunComputeRound(const char* tag, size_t size_bytes, cudaStream_t stream) {
    constexpr uint32_t kSeedA = 17;
    constexpr uint32_t kSeedB = 31;
    constexpr int kRounds = 4;

    const size_t count = size_bytes / sizeof(uint32_t);
    const size_t threads = 256;
    const size_t blocks = (count + threads - 1) / threads;
    const size_t verify_count = 2048;

    for (int round = 0; round < kRounds; ++round) {
        void* a_void = nullptr;
        void* b_void = nullptr;
        void* out_void = nullptr;

        auto st = moonbright::pagemold::core::pm_malloc_async(&a_void, size_bytes, stream);
        if (st != moonbright::pagemold::umd::Status::kSuccess || a_void == nullptr) {
            std::printf("[%s] pm_malloc_async(a) failed round=%d size=%zu st=%d\n",
                        tag, round, size_bytes, static_cast<int>(st));
            return false;
        }
        st = moonbright::pagemold::core::pm_malloc_async(&b_void, size_bytes, stream);
        if (st != moonbright::pagemold::umd::Status::kSuccess || b_void == nullptr) {
            std::printf("[%s] pm_malloc_async(b) failed round=%d size=%zu st=%d\n",
                        tag, round, size_bytes, static_cast<int>(st));
            return false;
        }
        st = moonbright::pagemold::core::pm_malloc_async(&out_void, size_bytes, stream);
        if (st != moonbright::pagemold::umd::Status::kSuccess || out_void == nullptr) {
            std::printf("[%s] pm_malloc_async(out) failed round=%d size=%zu st=%d\n",
                        tag, round, size_bytes, static_cast<int>(st));
            return false;
        }

        auto* a = static_cast<uint32_t*>(a_void);
        auto* b = static_cast<uint32_t*>(b_void);
        auto* out = static_cast<uint32_t*>(out_void);

        FillU32Kernel<<<blocks, threads, 0, stream>>>(a, count, kSeedA + static_cast<uint32_t>(round));
        if (!CheckCuda(cudaGetLastError(), "FillU32Kernel(a) launch")) {
            return false;
        }
        FillU32Kernel<<<blocks, threads, 0, stream>>>(b, count, kSeedB + static_cast<uint32_t>(round));
        if (!CheckCuda(cudaGetLastError(), "FillU32Kernel(b) launch")) {
            return false;
        }
        AddU32Kernel<<<blocks, threads, 0, stream>>>(a, b, out, count);
        if (!CheckCuda(cudaGetLastError(), "AddU32Kernel launch")) {
            return false;
        }

        std::vector<uint32_t> host(verify_count, 0);
        if (!CheckCuda(cudaMemcpyAsync(host.data(), out, host.size() * sizeof(uint32_t),
                                       cudaMemcpyDeviceToHost, stream),
                       "cudaMemcpyAsync(D2H verify)")) {
            return false;
        }
        if (!CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(compute)")) {
            return false;
        }

        for (size_t i = 0; i < host.size(); ++i) {
            const uint32_t va = (kSeedA + static_cast<uint32_t>(round)) + static_cast<uint32_t>(i & 0xffff);
            const uint32_t vb = (kSeedB + static_cast<uint32_t>(round)) + static_cast<uint32_t>(i & 0xffff);
            const uint32_t expect = va + vb + 1U;
            if (host[i] != expect) {
                std::printf("[%s] verify mismatch round=%d idx=%zu got=%u expect=%u\n",
                            tag, round, i, host[i], expect);
                return false;
            }
        }

        st = moonbright::pagemold::core::pm_free_async(out, stream);
        if (st != moonbright::pagemold::umd::Status::kSuccess) {
            std::printf("[%s] pm_free_async(out) failed round=%d st=%d\n",
                        tag, round, static_cast<int>(st));
            return false;
        }
        st = moonbright::pagemold::core::pm_free_async(b, stream);
        if (st != moonbright::pagemold::umd::Status::kSuccess) {
            std::printf("[%s] pm_free_async(b) failed round=%d st=%d\n",
                        tag, round, static_cast<int>(st));
            return false;
        }
        st = moonbright::pagemold::core::pm_free_async(a, stream);
        if (st != moonbright::pagemold::umd::Status::kSuccess) {
            std::printf("[%s] pm_free_async(a) failed round=%d st=%d\n",
                        tag, round, static_cast<int>(st));
            return false;
        }
        if (!CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(free)")) {
            return false;
        }
    }

    return true;
}

}  // namespace

int main() {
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

    cudaStream_t stream = nullptr;
    if (!CheckCuda(cudaStreamCreate(&stream), "cudaStreamCreate")) {
        cuDevicePrimaryCtxRelease(dev);
        return 1;
    }

    const bool ok = RunComputeRound("compute-chain", 8ULL * 1024ULL * 1024ULL, stream);

    moonbright::pagemold::core::AllocatorStats stats{};
    auto st = moonbright::pagemold::core::pm_allocator_get_stats(&stats);
    bool drained = (st == moonbright::pagemold::umd::Status::kSuccess &&
                    stats.inflight_async_free_count == 0 &&
                    stats.live_bytes == 0);
    if (!drained) {
        std::printf("allocator not drained inflight=%llu live=%llu st=%d\n",
                    static_cast<unsigned long long>(stats.inflight_async_free_count),
                    static_cast<unsigned long long>(stats.live_bytes),
                    static_cast<int>(st));
    }

    cudaStreamDestroy(stream);
    cuDevicePrimaryCtxRelease(dev);

    if (!ok || !drained) {
        return 1;
    }

    std::printf("OK\n");
    return 0;
}
