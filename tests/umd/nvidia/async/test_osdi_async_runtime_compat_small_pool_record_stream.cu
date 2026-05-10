#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#include "runtime.h"

namespace {

__global__ void FillKernel(unsigned char* ptr, size_t n, unsigned char seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        ptr[idx] = static_cast<unsigned char>(seed + static_cast<unsigned char>(idx & 0x3f));
    }
}

bool CheckCuda(cudaError_t err, const char* what) {
    if (err == cudaSuccess) {
        return true;
    }
    std::printf("%s failed: %d (%s)\n", what, static_cast<int>(err), cudaGetErrorString(err));
    return false;
}

bool CheckStatus(moonbright::pagemold::umd::Status st, const char* what) {
    if (st == moonbright::pagemold::umd::Status::kSuccess) {
        return true;
    }
    std::printf("%s failed: status=%d\n", what, static_cast<int>(st));
    return false;
}

}  // namespace

int main() {
    CUresult res = cuInit(0);
    if (res != CUDA_SUCCESS) {
        std::printf("SKIP: cuInit failed: %d\n", static_cast<int>(res));
        return 77;
    }
    if (!CheckCuda(cudaSetDevice(0), "cudaSetDevice")) {
        return 1;
    }
    if (!CheckCuda(cudaFree(nullptr), "cudaFree(nullptr)")) {
        return 77;
    }

    cudaStream_t alloc_stream = nullptr;
    cudaStream_t use_stream = nullptr;
    if (!CheckCuda(cudaStreamCreateWithFlags(&alloc_stream, cudaStreamNonBlocking),
                   "cudaStreamCreateWithFlags(alloc)")) {
        return 1;
    }
    if (!CheckCuda(cudaStreamCreateWithFlags(&use_stream, cudaStreamNonBlocking),
                   "cudaStreamCreateWithFlags(use)")) {
        cudaStreamDestroy(alloc_stream);
        return 1;
    }

    constexpr size_t kBytes = 512ull * 1024ull;
    constexpr int kIters = 16;
    bool ok = true;

    for (int iter = 0; iter < kIters && ok; ++iter) {
        void* ptr = nullptr;
        if (!CheckStatus(moonbright::pagemold::core::pm_malloc_async(&ptr, kBytes, alloc_stream),
                         "pm_malloc_async")) {
            ok = false;
            break;
        }

        if (!CheckStatus(moonbright::pagemold::core::pm_allocator_record_stream(ptr, use_stream),
                         "pm_allocator_record_stream")) {
            ok = false;
            break;
        }

        const size_t threads = 256;
        const size_t blocks = (kBytes + threads - 1) / threads;
        FillKernel<<<blocks, threads, 0, use_stream>>>(
            static_cast<unsigned char*>(ptr), kBytes, static_cast<unsigned char>(0x10 + iter));
        if (!CheckCuda(cudaGetLastError(), "FillKernel launch")) {
            ok = false;
            break;
        }

        std::vector<unsigned char> host(256, 0);
        if (!CheckCuda(cudaMemcpyAsync(host.data(), ptr, host.size(), cudaMemcpyDeviceToHost, use_stream),
                       "cudaMemcpyAsync D2H")) {
            ok = false;
            break;
        }

        if (!CheckStatus(moonbright::pagemold::core::pm_free_async(ptr, alloc_stream), "pm_free_async")) {
            ok = false;
            break;
        }

        if (!CheckCuda(cudaStreamSynchronize(use_stream), "cudaStreamSynchronize(use)")) {
            ok = false;
            break;
        }
        if (!CheckCuda(cudaStreamSynchronize(alloc_stream), "cudaStreamSynchronize(alloc)")) {
            ok = false;
            break;
        }

        bool non_uniform = false;
        for (size_t i = 1; i < host.size(); ++i) {
            if (host[i] != host[0]) {
                non_uniform = true;
                break;
            }
        }
        if (!non_uniform) {
            std::printf("verify suspiciously uniform at iter=%d\n", iter);
            std::printf("hint: inspect dmesg | rg 'Xid|UNSUPPORTED_KIND|PDE'\n");
            ok = false;
            break;
        }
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

    cudaStreamDestroy(use_stream);
    cudaStreamDestroy(alloc_stream);
    if (!ok) {
        return 1;
    }
    std::printf("OK\n");
    return 0;
}
