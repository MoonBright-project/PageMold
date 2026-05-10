#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <cmath>
#include <cstdio>
#include <vector>

#include "runtime.h"

namespace {

constexpr size_t kPageSize = 2ull * 1024ull * 1024ull;
constexpr int kM = 256;
constexpr int kN = 256;
constexpr int kK = 256;

__global__ void FillKernel(float* ptr, size_t elems, float base) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < elems) {
        ptr[idx] = base + static_cast<float>(idx % 13) * 0.25f;
    }
}

bool CheckCuda(cudaError_t err, const char* what) {
    if (err == cudaSuccess) {
        return true;
    }
    std::fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(err));
    return false;
}

bool CheckCublas(cublasStatus_t st, const char* what) {
    if (st == CUBLAS_STATUS_SUCCESS) {
        return true;
    }
    std::fprintf(stderr, "%s failed: %d\n", what, static_cast<int>(st));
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
    auto st = moonbright::pagemold::core::pm_malloc_async(out, bytes, stream);
    return CheckStatus(st, "pm_malloc_async");
}

bool FreeAsync(void* ptr, cudaStream_t stream) {
    auto st = moonbright::pagemold::core::pm_free_async(ptr, stream);
    return CheckStatus(st, "pm_free_async");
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

}  // namespace

int main() {
    cudaError_t init = cudaFree(nullptr);
    if (init != cudaSuccess) {
        std::fprintf(stderr, "SKIP: cudaFree(nullptr) infra/environment issue: %d\n", static_cast<int>(init));
        return 77;
    }

    if (!CheckCuda(cudaSetDevice(0), "cudaSetDevice")) {
        return 1;
    }

    cudaStream_t stream = nullptr;
    cublasHandle_t handle = nullptr;
    if (!CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags")) {
        return 1;
    }
    if (!CheckCublas(cublasCreate(&handle), "cublasCreate")) {
        cudaStreamDestroy(stream);
        return 1;
    }
    if (!CheckCublas(cublasSetStream(handle, stream), "cublasSetStream")) {
        cublasDestroy(handle);
        cudaStreamDestroy(stream);
        return 1;
    }

    const size_t elems_a = static_cast<size_t>(kM) * static_cast<size_t>(kK);
    const size_t elems_b = static_cast<size_t>(kK) * static_cast<size_t>(kN);
    const size_t elems_c = static_cast<size_t>(kM) * static_cast<size_t>(kN);
    const size_t bytes_a = ((elems_a * sizeof(float) + kPageSize - 1) / kPageSize) * kPageSize;
    const size_t bytes_b = ((elems_b * sizeof(float) + kPageSize - 1) / kPageSize) * kPageSize;
    const size_t bytes_c = ((elems_c * sizeof(float) + kPageSize - 1) / kPageSize) * kPageSize;

    float* a = nullptr;
    float* b = nullptr;
    float* c = nullptr;
    bool ok = true;

    for (int iter = 0; iter < 4 && ok; ++iter) {
        if (!AllocAsync(bytes_a, stream, reinterpret_cast<void**>(&a))) { ok = false; break; }
        if (!AllocAsync(bytes_b, stream, reinterpret_cast<void**>(&b))) { ok = false; break; }
        if (!AllocAsync(bytes_c, stream, reinterpret_cast<void**>(&c))) { ok = false; break; }

        const size_t threads = 256;
        FillKernel<<<(elems_a + threads - 1) / threads, threads, 0, stream>>>(a, elems_a, 1.0f + static_cast<float>(iter));
        FillKernel<<<(elems_b + threads - 1) / threads, threads, 0, stream>>>(b, elems_b, 2.0f + static_cast<float>(iter));
        FillKernel<<<(elems_c + threads - 1) / threads, threads, 0, stream>>>(c, elems_c, 0.0f);
        if (!CheckCuda(cudaGetLastError(), "FillKernel launch")) { ok = false; break; }

        const float alpha = 1.0f;
        const float beta = 0.0f;
        if (!CheckCublas(
                cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, kN, kM, kK, &alpha,
                            b, kN, a, kK, &beta, c, kN),
                "cublasSgemm")) {
            ok = false;
            break;
        }

        std::vector<float> host(elems_c);
        if (!CheckCuda(cudaMemcpyAsync(host.data(), c, elems_c * sizeof(float), cudaMemcpyDeviceToHost, stream),
                       "cudaMemcpyAsync D2H")) {
            ok = false;
            break;
        }
        if (!CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize")) {
            ok = false;
            break;
        }
        if (!VerifyFinite(host, "cublas_out")) {
            std::fprintf(stderr, "hint: inspect dmesg | rg 'Xid|UNSUPPORTED_KIND|PDE'\n");
            ok = false;
            break;
        }

        if (!FreeAsync(c, stream)) { ok = false; break; }
        if (!FreeAsync(b, stream)) { ok = false; break; }
        if (!FreeAsync(a, stream)) { ok = false; break; }
        if (!CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize after free")) {
            ok = false;
            break;
        }
        a = nullptr;
        b = nullptr;
        c = nullptr;
    }

    if (c) FreeAsync(c, stream);
    if (b) FreeAsync(b, stream);
    if (a) FreeAsync(a, stream);
    cudaStreamSynchronize(stream);
    cublasDestroy(handle);
    cudaStreamDestroy(stream);

    if (!ok) {
        return 1;
    }

    std::puts("OK");
    return 0;
}
