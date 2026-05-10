#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "runtime.h"

namespace {

__global__ void FillKernel(unsigned char* ptr, size_t n, unsigned char base) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        ptr[idx] = static_cast<unsigned char>(base + static_cast<unsigned char>(idx & 0xff));
    }
}

bool CheckCuda(cudaError_t err, const char* what) {
    if (err == cudaSuccess) {
        return true;
    }
    std::printf("%s failed: %d (%s)\n", what, static_cast<int>(err), cudaGetErrorString(err));
    return false;
}

bool RunAllocTouchFree(const char* tag, size_t size_bytes, cudaStream_t alloc_stream,
                       cudaStream_t free_stream) {
    void* ptr = nullptr;
    auto st = moonbright::pagemold::core::pm_malloc_async(&ptr, size_bytes, alloc_stream);
    if (st != moonbright::pagemold::umd::Status::kSuccess || ptr == nullptr) {
        std::printf("[%s] pm_malloc_async failed size=%zu st=%d\n",
                    tag, size_bytes, static_cast<int>(st));
        return false;
    }

    const size_t threads = 256;
    const size_t blocks = (size_bytes + threads - 1) / threads;
    FillKernel<<<blocks, threads, 0, alloc_stream>>>(
        static_cast<unsigned char*>(ptr), size_bytes, 0x5a);
    if (!CheckCuda(cudaGetLastError(), "FillKernel launch")) {
        return false;
    }
    if (!CheckCuda(cudaStreamSynchronize(alloc_stream), "cudaStreamSynchronize(alloc)")) {
        return false;
    }

    std::vector<unsigned char> host(64, 0);
    if (!CheckCuda(cudaMemcpyAsync(host.data(), ptr, host.size(), cudaMemcpyDeviceToHost,
                                   alloc_stream),
                   "cudaMemcpyAsync(D2H verify)")) {
        return false;
    }
    if (!CheckCuda(cudaStreamSynchronize(alloc_stream), "cudaStreamSynchronize(verify)")) {
        return false;
    }
    for (size_t i = 0; i < host.size(); ++i) {
        const unsigned char expect =
            static_cast<unsigned char>(0x5a + static_cast<unsigned char>(i & 0xff));
        if (host[i] != expect) {
            std::printf("[%s] verify mismatch size=%zu idx=%zu got=%u expect=%u\n",
                        tag, size_bytes, i, static_cast<unsigned>(host[i]),
                        static_cast<unsigned>(expect));
            return false;
        }
    }

    st = moonbright::pagemold::core::pm_free_async(ptr, free_stream);
    if (st != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("[%s] pm_free_async failed size=%zu st=%d\n",
                    tag, size_bytes, static_cast<int>(st));
        return false;
    }

    if (!CheckCuda(cudaStreamSynchronize(free_stream), "cudaStreamSynchronize(free)")) {
        return false;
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

    const std::vector<size_t> sizes = {
        8ULL * 1024ULL * 1024ULL,
        16ULL * 1024ULL * 1024ULL,
        32ULL * 1024ULL * 1024ULL,
    };

    bool ok = true;
    for (size_t size_bytes : sizes) {
        ok = ok && RunAllocTouchFree("same-stream", size_bytes, s0, s0);
        ok = ok && RunAllocTouchFree("cross-stream", size_bytes, s0, s1);
    }

    moonbright::pagemold::core::AllocatorStats stats{};
    auto st = moonbright::pagemold::core::pm_allocator_get_stats(&stats);
    if (st != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("pm_allocator_get_stats failed st=%d\n", static_cast<int>(st));
        ok = false;
    } else if (stats.inflight_async_free_count != 0 || stats.live_bytes != 0) {
        std::printf("allocator not drained inflight=%llu live=%llu\n",
                    static_cast<unsigned long long>(stats.inflight_async_free_count),
                    static_cast<unsigned long long>(stats.live_bytes));
        ok = false;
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
