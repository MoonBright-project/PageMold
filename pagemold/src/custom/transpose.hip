/*
 * transpose.hip — HIP port of transpose.cu for AMD backend.
 *
 * Provides GPU-accelerated D2D, staged H2D, and staged D2H copy operations
 * using HIP. These are used for data transfer on PageMold-managed VA regions.
 */

#include "transpose.hip.h"

#include <algorithm>

#include <hip/hip_runtime.h>

namespace moonbright {
namespace pagemold {
namespace custom {

namespace {

inline void ignore_hip_free(void* ptr) {
    (void)hipFree(ptr);
}

__global__ void copy_d2d_kernel(char* dst, const char* src, size_t size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        dst[idx] = src[idx];
    }
}

hipError_t launch_copy_kernel(char* dst, const char* src, size_t size, hipStream_t stream) {
    if (size == 0) {
        return hipSuccess;
    }
    const int threads_per_block = 256;
    const int blocks = static_cast<int>((size + threads_per_block - 1) / threads_per_block);
    copy_d2d_kernel<<<blocks, threads_per_block, 0, stream>>>(dst, src, size);
    return hipPeekAtLastError();
}

hipError_t staged_h2d(char* dst, const char* src, size_t size, hipStream_t stream) {
    constexpr size_t kChunkBytes = 64ULL * 1024ULL * 1024ULL;
    if (size == 0) {
        return hipSuccess;
    }

    void* d_tmp = nullptr;
    hipError_t err = hipMalloc(&d_tmp, std::min(kChunkBytes, size));
    if (err != hipSuccess) {
        return hipErrorInvalidValue;
    }

    size_t offset = 0;
    while (offset < size) {
        const size_t chunk = std::min(kChunkBytes, size - offset);
        err = hipMemcpy(d_tmp, src + offset, chunk, hipMemcpyHostToDevice);
        if (err != hipSuccess) {
            ignore_hip_free(d_tmp);
            return hipErrorInvalidValue;
        }
        err = launch_copy_kernel(dst + offset, reinterpret_cast<const char*>(d_tmp), chunk, stream);
        if (err != hipSuccess) {
            ignore_hip_free(d_tmp);
            return err;
        }
        err = hipStreamSynchronize(stream);
        if (err != hipSuccess) {
            ignore_hip_free(d_tmp);
            return err;
        }
        offset += chunk;
    }

    ignore_hip_free(d_tmp);
    return hipSuccess;
}

hipError_t staged_d2h(char* dst, const char* src, size_t size, hipStream_t stream) {
    constexpr size_t kChunkBytes = 64ULL * 1024ULL * 1024ULL;
    if (size == 0) {
        return hipSuccess;
    }

    void* d_tmp = nullptr;
    hipError_t err = hipMalloc(&d_tmp, std::min(kChunkBytes, size));
    if (err != hipSuccess) {
        return hipErrorInvalidValue;
    }

    size_t offset = 0;
    while (offset < size) {
        const size_t chunk = std::min(kChunkBytes, size - offset);
        err = launch_copy_kernel(reinterpret_cast<char*>(d_tmp), src + offset, chunk, stream);
        if (err != hipSuccess) {
            ignore_hip_free(d_tmp);
            return err;
        }
        err = hipStreamSynchronize(stream);
        if (err != hipSuccess) {
            ignore_hip_free(d_tmp);
            return err;
        }
        err = hipMemcpy(dst + offset, d_tmp, chunk, hipMemcpyDeviceToHost);
        if (err != hipSuccess) {
            ignore_hip_free(d_tmp);
            return hipErrorInvalidValue;
        }
        offset += chunk;
    }

    ignore_hip_free(d_tmp);
    return hipSuccess;
}

}  // namespace

hipError_t invoke_trans_d2d(char* dst, const char* src, size_t size, hipStream_t stream) {
    return launch_copy_kernel(dst, src, size, stream);
}

hipError_t invoke_trans_h2d(char* dst, const char* src, size_t size, hipStream_t stream) {
    return staged_h2d(dst, src, size, stream);
}

hipError_t invoke_trans_d2h(char* dst, const char* src, size_t size, hipStream_t stream) {
    return staged_d2h(dst, src, size, stream);
}

}  // namespace custom
}  // namespace pagemold
}  // namespace moonbright
