#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <vector>

#include "runtime.h"

namespace {

__global__ void FillKernel(unsigned char* ptr, size_t n, unsigned char seed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        ptr[idx] = static_cast<unsigned char>(seed + static_cast<unsigned char>(idx & 0x7f));
    }
}

__global__ void XorMixKernel(unsigned char* out, const unsigned char* a, const unsigned char* b,
                             size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = static_cast<unsigned char>((a[idx] ^ b[idx]) + static_cast<unsigned char>(idx & 0x1f));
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

bool VerifyFiniteLike(const std::vector<unsigned char>& host, const char* tag) {
    if (host.empty()) {
        return false;
    }
    for (size_t i = 1; i < host.size(); ++i) {
        // Just ensure the D2H path sees nontrivial, non-uniform data.
        if (host[i] != host[0]) {
            return true;
        }
    }
    std::printf("%s verify suspiciously uniform\n", tag);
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

    cudaStream_t stream = nullptr;
    if (!CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags")) {
        return 1;
    }

    const std::vector<size_t> sizes = {
        256ull * 1024ull,
        512ull * 1024ull,
        1024ull * 1024ull,
    };

    bool ok = true;
    for (int iter = 0; iter < 32 && ok; ++iter) {
        std::vector<void*> ptrs(sizes.size(), nullptr);
        for (size_t i = 0; i < sizes.size(); ++i) {
            if (!CheckStatus(moonbright::pagemold::core::pm_malloc_async(&ptrs[i], sizes[i], stream),
                             "pm_malloc_async")) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            break;
        }

        const size_t threads = 256;
        for (size_t i = 0; i < sizes.size(); ++i) {
            size_t blocks = (sizes[i] + threads - 1) / threads;
            FillKernel<<<blocks, threads, 0, stream>>>(static_cast<unsigned char*>(ptrs[i]), sizes[i],
                                                       static_cast<unsigned char>(0x20 + iter + i));
            if (!CheckCuda(cudaGetLastError(), "FillKernel launch")) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            break;
        }

        size_t mix_bytes = sizes[1];
        size_t mix_blocks = (mix_bytes + threads - 1) / threads;
        XorMixKernel<<<mix_blocks, threads, 0, stream>>>(
            static_cast<unsigned char*>(ptrs[1]),
            static_cast<unsigned char*>(ptrs[0]),
            static_cast<unsigned char*>(ptrs[1]),
            mix_bytes);
        if (!CheckCuda(cudaGetLastError(), "XorMixKernel launch")) {
            ok = false;
            break;
        }

        std::vector<unsigned char> host(256, 0);
        if (!CheckCuda(cudaMemcpyAsync(host.data(), ptrs[1], host.size(), cudaMemcpyDeviceToHost, stream),
                       "cudaMemcpyAsync D2H")) {
            ok = false;
            break;
        }
        if (!CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize")) {
            ok = false;
            break;
        }
        if (!VerifyFiniteLike(host, "small_pool_stress")) {
            std::printf("hint: inspect dmesg | rg 'Xid|UNSUPPORTED_KIND|PDE'\n");
            ok = false;
            break;
        }

        for (void* ptr : ptrs) {
            if (!CheckStatus(moonbright::pagemold::core::pm_free_async(ptr, stream), "pm_free_async")) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            break;
        }
        if (!CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(free)")) {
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

    cudaStreamDestroy(stream);
    if (!ok) {
        return 1;
    }
    std::printf("OK\n");
    return 0;
}
