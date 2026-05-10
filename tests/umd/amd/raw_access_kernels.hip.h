#pragma once

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

__global__ inline void fill_float_kernel(float* dst, size_t count, float value) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = value;
    }
}

__global__ inline void fill_pages_kernel(unsigned char* dst, size_t total_size,
                                         size_t page_size, unsigned char base_value) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_size) {
        dst[idx] = static_cast<unsigned char>(base_value + (idx / page_size));
    }
}

__global__ inline void copy_bytes_kernel(unsigned char* dst, const unsigned char* src,
                                         size_t size) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        dst[idx] = src[idx];
    }
}

inline hipError_t LaunchFillFloats(float* dst, size_t count, float value,
                                   hipStream_t stream = nullptr) {
    constexpr size_t threads = 256;
    size_t blocks = (count + threads - 1) / threads;
    hipLaunchKernelGGL(fill_float_kernel, dim3(blocks), dim3(threads), 0, stream,
                       dst, count, value);
    return hipGetLastError();
}

inline hipError_t LaunchFillPages(unsigned char* dst, size_t total_size, size_t page_size,
                                  unsigned char base_value, hipStream_t stream = nullptr) {
    constexpr size_t threads = 256;
    size_t blocks = (total_size + threads - 1) / threads;
    hipLaunchKernelGGL(fill_pages_kernel, dim3(blocks), dim3(threads), 0, stream,
                       dst, total_size, page_size, base_value);
    return hipGetLastError();
}

inline hipError_t LaunchCopyBytes(void* dst, const void* src, size_t size,
                                  hipStream_t stream = nullptr) {
    constexpr size_t threads = 256;
    size_t blocks = (size + threads - 1) / threads;
    hipLaunchKernelGGL(copy_bytes_kernel, dim3(blocks), dim3(threads), 0, stream,
                       reinterpret_cast<unsigned char*>(dst),
                       reinterpret_cast<const unsigned char*>(src), size);
    return hipGetLastError();
}
