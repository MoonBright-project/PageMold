#include <cstdio>
#include <cstdint>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "runtime.h"

namespace {

struct Block {
    void* ptr = nullptr;
    size_t size_bytes = 0;
};

__global__ void FillU32Kernel(uint32_t* ptr, size_t count, uint32_t seed) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        ptr[idx] = seed + static_cast<uint32_t>(idx & 0xffff);
    }
}

__global__ void MixU32Kernel(const uint32_t* a, const uint32_t* b, uint32_t* out,
                             size_t count, uint32_t bias) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        out[idx] = a[idx] ^ (b[idx] + bias);
    }
}

bool CheckCuda(cudaError_t err, const char* what) {
    if (err == cudaSuccess) {
        return true;
    }
    std::printf("%s failed: %d (%s)\n", what, static_cast<int>(err), cudaGetErrorString(err));
    return false;
}

bool AllocBlock(Block* block, size_t size_bytes, cudaStream_t stream, const char* tag) {
    block->ptr = nullptr;
    block->size_bytes = size_bytes;
    auto st = moonbright::pagemold::core::pm_malloc_async(&block->ptr, size_bytes, stream);
    if (st != moonbright::pagemold::umd::Status::kSuccess || block->ptr == nullptr) {
        std::printf("[%s] pm_malloc_async failed size=%zu st=%d\n",
                    tag, size_bytes, static_cast<int>(st));
        return false;
    }
    return true;
}

bool FreeBlock(Block* block, cudaStream_t stream, const char* tag) {
    if (block->ptr == nullptr) {
        return true;
    }
    auto st = moonbright::pagemold::core::pm_free_async(block->ptr, stream);
    if (st != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("[%s] pm_free_async failed size=%zu st=%d\n",
                    tag, block->size_bytes, static_cast<int>(st));
        return false;
    }
    block->ptr = nullptr;
    block->size_bytes = 0;
    return true;
}

bool VerifyPrefix(const Block& block, uint32_t seed_a, uint32_t seed_b, uint32_t bias,
                  cudaStream_t stream, const char* tag) {
    constexpr size_t kVerifyCount = 2048;
    std::vector<uint32_t> host(kVerifyCount, 0);
    if (!CheckCuda(cudaMemcpyAsync(host.data(), block.ptr, host.size() * sizeof(uint32_t),
                                   cudaMemcpyDeviceToHost, stream),
                   "cudaMemcpyAsync(D2H verify)")) {
        return false;
    }
    if (!CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(verify)")) {
        return false;
    }
    for (size_t i = 0; i < host.size(); ++i) {
        const uint32_t va = seed_a + static_cast<uint32_t>(i & 0xffff);
        const uint32_t vb = seed_b + static_cast<uint32_t>(i & 0xffff);
        const uint32_t expect = va ^ (vb + bias);
        if (host[i] != expect) {
            std::printf("[%s] verify mismatch idx=%zu got=%u expect=%u\n",
                        tag, i, host[i], expect);
            std::printf("Hint: inspect dmesg for Xid / UNSUPPORTED_KIND / PDE faults.\n");
            return false;
        }
    }
    return true;
}

bool RunMixedPattern(cudaStream_t s0, cudaStream_t s1) {
    constexpr size_t kSizes[] = {
        2ULL * 1024ULL * 1024ULL,
        4ULL * 1024ULL * 1024ULL,
        8ULL * 1024ULL * 1024ULL,
    };
    constexpr int kRounds = 5;

    std::vector<Block> live(3);
    for (int round = 0; round < kRounds; ++round) {
        const size_t size_bytes = kSizes[round % 3];
        const size_t count = size_bytes / sizeof(uint32_t);
        const size_t threads = 256;
        const size_t blocks = (count + threads - 1) / threads;
        const uint32_t seed_a = 101U + static_cast<uint32_t>(round) * 13U;
        const uint32_t seed_b = 211U + static_cast<uint32_t>(round) * 17U;
        const uint32_t bias = 19U + static_cast<uint32_t>(round);

        if (!AllocBlock(&live[0], size_bytes, s0, "alloc-a")) {
            return false;
        }
        if (!AllocBlock(&live[1], size_bytes, s0, "alloc-b")) {
            return false;
        }
        if (!AllocBlock(&live[2], size_bytes, s1, "alloc-out")) {
            return false;
        }

        auto* a = static_cast<uint32_t*>(live[0].ptr);
        auto* b = static_cast<uint32_t*>(live[1].ptr);
        auto* out = static_cast<uint32_t*>(live[2].ptr);

        FillU32Kernel<<<blocks, threads, 0, s0>>>(a, count, seed_a);
        if (!CheckCuda(cudaGetLastError(), "FillU32Kernel(a) launch")) {
            return false;
        }
        FillU32Kernel<<<blocks, threads, 0, s0>>>(b, count, seed_b);
        if (!CheckCuda(cudaGetLastError(), "FillU32Kernel(b) launch")) {
            return false;
        }
        cudaEvent_t ready = nullptr;
        if (!CheckCuda(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming),
                       "cudaEventCreateWithFlags")) {
            return false;
        }
        if (!CheckCuda(cudaEventRecord(ready, s0), "cudaEventRecord")) {
            cudaEventDestroy(ready);
            return false;
        }
        if (!CheckCuda(cudaStreamWaitEvent(s1, ready, 0), "cudaStreamWaitEvent")) {
            cudaEventDestroy(ready);
            return false;
        }
        cudaEventDestroy(ready);

        MixU32Kernel<<<blocks, threads, 0, s1>>>(a, b, out, count, bias);
        if (!CheckCuda(cudaGetLastError(), "MixU32Kernel launch")) {
            return false;
        }
        if (!VerifyPrefix(live[2], seed_a, seed_b, bias, s1, "mixed-compute")) {
            return false;
        }

        if (!FreeBlock(&live[0], s0, "free-a")) {
            return false;
        }
        if (!FreeBlock(&live[1], s1, "free-b")) {
            return false;
        }
        if (!FreeBlock(&live[2], s1, "free-out")) {
            return false;
        }
        if (!CheckCuda(cudaStreamSynchronize(s0), "cudaStreamSynchronize(s0)")) {
            return false;
        }
        if (!CheckCuda(cudaStreamSynchronize(s1), "cudaStreamSynchronize(s1)")) {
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

    cudaStream_t s0 = nullptr;
    cudaStream_t s1 = nullptr;
    if (!CheckCuda(cudaStreamCreate(&s0), "cudaStreamCreate(s0)") ||
        !CheckCuda(cudaStreamCreate(&s1), "cudaStreamCreate(s1)")) {
        cuDevicePrimaryCtxRelease(dev);
        return 1;
    }

    const bool ok = RunMixedPattern(s0, s1);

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

    cudaStreamDestroy(s0);
    cudaStreamDestroy(s1);
    cuDevicePrimaryCtxRelease(dev);

    if (!ok || !drained) {
        return 1;
    }

    std::printf("OK\n");
    return 0;
}
