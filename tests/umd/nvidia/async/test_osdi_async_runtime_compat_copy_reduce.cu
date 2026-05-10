#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <vector>

#include "runtime.h"

namespace {

constexpr size_t kPageSize = 2ull * 1024ull * 1024ull;

__global__ void FillKernel(float* ptr, size_t elems, float base) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < elems) {
        ptr[idx] = base + static_cast<float>(idx % 17) * 0.125f;
    }
}

__global__ void ReduceStatsKernel(const float* ptr, size_t elems, float* out_sum, float* out_sqsum) {
    __shared__ float s_sum[256];
    __shared__ float s_sqsum[256];
    const unsigned int tid = threadIdx.x;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;
    float v = 0.0f;
    if (idx < elems) {
        v = ptr[idx];
    }
    s_sum[tid] = v;
    s_sqsum[tid] = v * v;
    __syncthreads();
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_sum[tid] += s_sum[tid + stride];
            s_sqsum[tid] += s_sqsum[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(out_sum, s_sum[0]);
        atomicAdd(out_sqsum, s_sqsum[0]);
    }
}

__global__ void NormalizeKernel(float* ptr, size_t elems, float mean, float inv_std) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < elems) {
        ptr[idx] = (ptr[idx] - mean) * inv_std;
    }
}

bool CheckCuda(cudaError_t err, const char* what) {
    if (err == cudaSuccess) {
        return true;
    }
    std::fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(err));
    return false;
}

bool CheckStatus(moonbright::pagemold::umd::Status st, const char* what) {
    if (st == moonbright::pagemold::umd::Status::kSuccess) {
        return true;
    }
    std::fprintf(stderr, "%s failed: status=%d\n", what, static_cast<int>(st));
    return false;
}

bool AllocAsync(size_t bytes, cudaStream_t stream, void** out) {
    return CheckStatus(moonbright::pagemold::core::pm_malloc_async(out, bytes, stream), "pm_malloc_async");
}

bool FreeAsync(void* ptr, cudaStream_t stream) {
    return CheckStatus(moonbright::pagemold::core::pm_free_async(ptr, stream), "pm_free_async");
}

bool VerifyFinite(const std::vector<float>& host, const char* name) {
    for (size_t i = 0; i < host.size(); ++i) {
        if (!std::isfinite(host[i])) {
            std::fprintf(stderr, "%s contains non-finite value at %zu: %f\n", name, i, host[i]);
            return false;
        }
    }
    return true;
}

bool RunCase(size_t bytes, cudaStream_t stream) {
    const size_t elems = bytes / sizeof(float);
    float* src = nullptr;
    float* dst = nullptr;
    float* sum = nullptr;
    float* sqsum = nullptr;
    bool ok = true;

    if (!AllocAsync(bytes, stream, reinterpret_cast<void**>(&src))) return false;
    if (!AllocAsync(bytes, stream, reinterpret_cast<void**>(&dst))) { FreeAsync(src, stream); return false; }
    if (!CheckCuda(cudaMallocAsync(reinterpret_cast<void**>(&sum), sizeof(float), stream), "cudaMallocAsync(sum)")) {
        FreeAsync(dst, stream); FreeAsync(src, stream); return false;
    }
    if (!CheckCuda(cudaMallocAsync(reinterpret_cast<void**>(&sqsum), sizeof(float), stream), "cudaMallocAsync(sqsum)")) {
        cudaFreeAsync(sum, stream); FreeAsync(dst, stream); FreeAsync(src, stream); return false;
    }

    const size_t threads = 256;
    const size_t blocks = (elems + threads - 1) / threads;
    FillKernel<<<blocks, threads, 0, stream>>>(src, elems, 1.0f);
    if (!CheckCuda(cudaGetLastError(), "FillKernel launch")) ok = false;

    if (ok && !CheckCuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream), "cudaMemcpyAsync D2D")) {
        ok = false;
    }

    if (ok && !CheckCuda(cudaMemsetAsync(sum, 0, sizeof(float), stream), "cudaMemsetAsync(sum)")) ok = false;
    if (ok && !CheckCuda(cudaMemsetAsync(sqsum, 0, sizeof(float), stream), "cudaMemsetAsync(sqsum)")) ok = false;

    if (ok) {
        ReduceStatsKernel<<<blocks, threads, 0, stream>>>(dst, elems, sum, sqsum);
        if (!CheckCuda(cudaGetLastError(), "ReduceStatsKernel launch")) ok = false;
    }

    float host_sum = 0.0f;
    float host_sqsum = 0.0f;
    if (ok && !CheckCuda(cudaMemcpyAsync(&host_sum, sum, sizeof(float), cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync sum D2H")) ok = false;
    if (ok && !CheckCuda(cudaMemcpyAsync(&host_sqsum, sqsum, sizeof(float), cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync sqsum D2H")) ok = false;
    if (ok && !CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(reduce)")) ok = false;

    if (ok) {
        const float mean = host_sum / static_cast<float>(elems);
        const float var = host_sqsum / static_cast<float>(elems) - mean * mean;
        const float inv_std = 1.0f / std::sqrt(std::max(var, 1.0e-6f));
        NormalizeKernel<<<blocks, threads, 0, stream>>>(dst, elems, mean, inv_std);
        if (!CheckCuda(cudaGetLastError(), "NormalizeKernel launch")) ok = false;
    }

    std::vector<float> host(256);
    if (ok && !CheckCuda(cudaMemcpyAsync(host.data(), dst, host.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "cudaMemcpyAsync verify D2H")) ok = false;
    if (ok && !CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(verify)")) ok = false;
    if (ok && !VerifyFinite(host, "copy_reduce_out")) {
        std::fprintf(stderr, "hint: inspect dmesg | rg 'Xid|UNSUPPORTED_KIND|PDE|HSCE'\n");
        ok = false;
    }

    if (sqsum) cudaFreeAsync(sqsum, stream);
    if (sum) cudaFreeAsync(sum, stream);
    if (dst) FreeAsync(dst, stream);
    if (src) FreeAsync(src, stream);
    cudaStreamSynchronize(stream);
    return ok;
}

}  // namespace

int main() {
    cudaError_t init = cudaFree(nullptr);
    if (init != cudaSuccess) {
        std::printf("SKIP: cudaFree(nullptr) infra/environment issue: %d\n", static_cast<int>(init));
        return 77;
    }
    if (!CheckCuda(cudaSetDevice(0), "cudaSetDevice")) {
        return 1;
    }

    cudaStream_t stream = nullptr;
    if (!CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags")) {
        return 1;
    }

    bool ok = true;
    for (size_t mb : {2ull, 8ull, 16ull}) {
        ok = ok && RunCase(mb * 1024ull * 1024ull, stream);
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
