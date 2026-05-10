#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdio>
#include <vector>

#include "runtime.h"

namespace {

constexpr size_t kPageBytes = 2ull * 1024ull * 1024ull;
constexpr size_t kInteriorOffset = 4096;
constexpr int kM = 128;
constexpr int kN = 128;
constexpr int kK = 128;

__global__ void FillKernel(float* ptr, size_t elems, float base) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < elems) {
        ptr[idx] = base + static_cast<float>(idx % 19) * 0.03125f;
    }
}

__global__ void BiasKernel(float* ptr, size_t elems, float bias) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < elems) {
        ptr[idx] += bias;
    }
}

bool CheckCuda(cudaError_t err, const char* what) {
    if (err == cudaSuccess) return true;
    std::printf("%s failed: %d (%s)\n", what, static_cast<int>(err), cudaGetErrorString(err));
    return false;
}

bool CheckCublas(cublasStatus_t st, const char* what) {
    if (st == CUBLAS_STATUS_SUCCESS) return true;
    std::printf("%s failed: %d\n", what, static_cast<int>(st));
    return false;
}

bool CheckStatus(moonbright::pagemold::umd::Status st, const char* what) {
    if (st == moonbright::pagemold::umd::Status::kSuccess) return true;
    std::printf("%s failed: status=%d\n", what, static_cast<int>(st));
    return false;
}

bool VerifyFinite(const std::vector<float>& host, const char* tag) {
    for (size_t i = 0; i < host.size(); ++i) {
        if (!std::isfinite(host[i])) {
            std::printf("%s contains non-finite value at %zu: %f\n", tag, i, host[i]);
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    CUresult cu_res = cuInit(0);
    if (cu_res != CUDA_SUCCESS) {
        std::printf("SKIP: cuInit failed: %d\n", static_cast<int>(cu_res));
        return 77;
    }
    if (!CheckCuda(cudaSetDevice(0), "cudaSetDevice")) return 1;
    if (!CheckCuda(cudaFree(nullptr), "cudaFree(nullptr)")) return 77;

    cudaStream_t stream = nullptr;
    cublasHandle_t handle = nullptr;
    if (!CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags")) return 1;
    if (!CheckCublas(cublasCreate(&handle), "cublasCreate")) return 1;
    if (!CheckCublas(cublasSetStream(handle, stream), "cublasSetStream")) return 1;

    void *base_a = nullptr, *base_b = nullptr, *base_c = nullptr;
    bool ok = true;
    for (int iter = 0; iter < 4 && ok; ++iter) {
        if (!CheckStatus(moonbright::pagemold::core::pm_malloc_async(&base_a, kPageBytes, stream), "pm_malloc_async(a)")) { ok = false; break; }
        if (!CheckStatus(moonbright::pagemold::core::pm_malloc_async(&base_b, kPageBytes, stream), "pm_malloc_async(b)")) { ok = false; break; }
        if (!CheckStatus(moonbright::pagemold::core::pm_malloc_async(&base_c, kPageBytes, stream), "pm_malloc_async(c)")) { ok = false; break; }

        float* a = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(base_a) + kInteriorOffset);
        float* b = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(base_b) + kInteriorOffset);
        float* c = reinterpret_cast<float*>(reinterpret_cast<unsigned char*>(base_c) + kInteriorOffset);

        const size_t elems_a = static_cast<size_t>(kM) * static_cast<size_t>(kK);
        const size_t elems_b = static_cast<size_t>(kK) * static_cast<size_t>(kN);
        const size_t elems_c = static_cast<size_t>(kM) * static_cast<size_t>(kN);
        const size_t threads = 256;
        FillKernel<<<(elems_a + threads - 1) / threads, threads, 0, stream>>>(a, elems_a, 1.0f + iter);
        FillKernel<<<(elems_b + threads - 1) / threads, threads, 0, stream>>>(b, elems_b, 2.0f + iter);
        FillKernel<<<(elems_c + threads - 1) / threads, threads, 0, stream>>>(c, elems_c, 0.0f);
        if (!CheckCuda(cudaGetLastError(), "FillKernel launch")) { ok = false; break; }

        const float alpha = 1.0f;
        const float beta = 0.0f;
        if (!CheckCublas(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                     kN, kM, kK, &alpha,
                                     b, kN, a, kK, &beta, c, kN), "cublasSgemm")) {
            ok = false;
            break;
        }

        BiasKernel<<<(elems_c + threads - 1) / threads, threads, 0, stream>>>(c, elems_c, 0.5f);
        if (!CheckCuda(cudaGetLastError(), "BiasKernel launch")) { ok = false; break; }

        std::vector<float> host(256);
        if (!CheckCuda(cudaMemcpyAsync(host.data(), c, host.size() * sizeof(float), cudaMemcpyDeviceToHost, stream),
                       "cudaMemcpyAsync D2H")) { ok = false; break; }
        if (!CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize")) { ok = false; break; }
        if (!VerifyFinite(host, "interior_pointer_out")) {
            std::printf("base_a=0x%llx base_b=0x%llx base_c=0x%llx interior=0x%llx\n",
                        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(base_a)),
                        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(base_b)),
                        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(base_c)),
                        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(c)));
            std::printf("hint: inspect dmesg | rg 'Xid|UNSUPPORTED_KIND|PDE'\n");
            ok = false;
            break;
        }

        if (!CheckStatus(moonbright::pagemold::core::pm_free_async(base_c, stream), "pm_free_async(c)")) { ok = false; break; }
        if (!CheckStatus(moonbright::pagemold::core::pm_free_async(base_b, stream), "pm_free_async(b)")) { ok = false; break; }
        if (!CheckStatus(moonbright::pagemold::core::pm_free_async(base_a, stream), "pm_free_async(a)")) { ok = false; break; }
        if (!CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(free)")) { ok = false; break; }
        base_a = base_b = base_c = nullptr;
    }

    if (base_c) moonbright::pagemold::core::pm_free_async(base_c, stream);
    if (base_b) moonbright::pagemold::core::pm_free_async(base_b, stream);
    if (base_a) moonbright::pagemold::core::pm_free_async(base_a, stream);
    cudaStreamSynchronize(stream);
    cublasDestroy(handle);
    cudaStreamDestroy(stream);

    if (!ok) return 1;
    std::printf("OK\n");
    return 0;
}
