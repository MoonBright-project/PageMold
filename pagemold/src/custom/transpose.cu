#include "custom/transpose.cuh"

#include <algorithm>

#include <cuda.h>

namespace moonbright {
namespace pagemold {
namespace custom {

namespace {

__global__ void copy_d2d_kernel(char* dst, const char* src, size_t size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        dst[idx] = src[idx];
    }
}

cudaError_t launch_copy_kernel(char* dst, const char* src, size_t size, cudaStream_t stream) {
    if (size == 0) {
        return cudaSuccess;
    }
    const int threads_per_block = 256;
    const int blocks = static_cast<int>((size + threads_per_block - 1) / threads_per_block);
    copy_d2d_kernel<<<blocks, threads_per_block, 0, stream>>>(dst, src, size);
    return cudaPeekAtLastError();
}

cudaError_t staged_h2d(char* dst, const char* src, size_t size, cudaStream_t stream) {
    constexpr size_t kChunkBytes = 64ULL * 1024ULL * 1024ULL;
    if (size == 0) {
        return cudaSuccess;
    }

    CUdeviceptr d_tmp = 0;
    CUresult cr = cuMemAlloc(&d_tmp, std::min(kChunkBytes, size));
    if (cr != CUDA_SUCCESS) {
        return cudaErrorInvalidValue;
    }

    size_t offset = 0;
    while (offset < size) {
        const size_t chunk = std::min(kChunkBytes, size - offset);
        cr = cuMemcpyHtoD(d_tmp, src + offset, chunk);
        if (cr != CUDA_SUCCESS) {
            cuMemFree(d_tmp);
            return cudaErrorInvalidValue;
        }
        cudaError_t err = launch_copy_kernel(dst + offset, reinterpret_cast<const char*>(d_tmp), chunk, stream);
        if (err != cudaSuccess) {
            cuMemFree(d_tmp);
            return err;
        }
        // Ensure the kernel finished reading d_tmp before we overwrite/free it.
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) {
            cuMemFree(d_tmp);
            return err;
        }
        offset += chunk;
    }

    cuMemFree(d_tmp);
    return cudaSuccess;
}

cudaError_t staged_d2h(char* dst, const char* src, size_t size, cudaStream_t stream) {
    constexpr size_t kChunkBytes = 64ULL * 1024ULL * 1024ULL;
    if (size == 0) {
        return cudaSuccess;
    }

    CUdeviceptr d_tmp = 0;
    CUresult cr = cuMemAlloc(&d_tmp, std::min(kChunkBytes, size));
    if (cr != CUDA_SUCCESS) {
        return cudaErrorInvalidValue;
    }

    size_t offset = 0;
    while (offset < size) {
        const size_t chunk = std::min(kChunkBytes, size - offset);
        cudaError_t err = launch_copy_kernel(reinterpret_cast<char*>(d_tmp), src + offset, chunk, stream);
        if (err != cudaSuccess) {
            cuMemFree(d_tmp);
            return err;
        }
        err = cudaStreamSynchronize(stream);
        if (err != cudaSuccess) {
            cuMemFree(d_tmp);
            return err;
        }
        cr = cuMemcpyDtoH(dst + offset, d_tmp, chunk);
        if (cr != CUDA_SUCCESS) {
            cuMemFree(d_tmp);
            return cudaErrorInvalidValue;
        }
        offset += chunk;
    }

    cuMemFree(d_tmp);
    return cudaSuccess;
}

}  // namespace

cudaError_t invoke_trans_d2d(char* dst, const char* src, size_t size, cudaStream_t stream) {
    return launch_copy_kernel(dst, src, size, stream);
}

cudaError_t invoke_trans_h2d(char* dst, const char* src, size_t size, cudaStream_t stream) {
    return staged_h2d(dst, src, size, stream);
}

cudaError_t invoke_trans_d2h(char* dst, const char* src, size_t size, cudaStream_t stream) {
    return staged_d2h(dst, src, size, stream);
}

}  // namespace custom
}  // namespace pagemold
}  // namespace moonbright
