#include <cstdio>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "umd_api.h"

using moonbright::pagemold::umd::MemAddressReserve;
using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemCreateWithPFN;
using moonbright::pagemold::umd::MemMapPtePop;
using moonbright::pagemold::umd::MemRelease;
using moonbright::pagemold::umd::MemUnmap;
using moonbright::pagemold::umd::MemHandle;
using moonbright::pagemold::umd::MemMapOptions;

int main() {
    CUresult res = cuInit(0);
    if (res != CUDA_SUCCESS) {
        std::printf("cuInit failed: %d\n", res);
        return 1;
    }

    CUdevice dev = 0;
    res = cuDeviceGet(&dev, 0);
    if (res != CUDA_SUCCESS) {
        std::printf("cuDeviceGet failed: %d\n", res);
        return 1;
    }

    CUcontext ctx;
    res = cuCtxCreate(&ctx, 0, dev);
    if (res != CUDA_SUCCESS) {
        std::printf("cuCtxCreate failed: %d\n", res);
        return 1;
    }

    const size_t page_size = 2 * 1024 * 1024;
    const size_t alloc_size = page_size;
    const size_t elem_count = 1024;

    CUdeviceptr va = 0;
    if (MemAddressReserve(alloc_size, page_size, &va) != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("MemAddressReserve failed\n");
        return 1;
    }

    MemHandle handle;
    if (MemCreateWithPFN(alloc_size, page_size, &handle) != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("MemCreateWithPFN failed\n");
        return 1;
    }

    MemMapOptions opts;
    opts.allow_overwrite = false;
    opts.do_tlb_flush = true;
    if (MemMapPtePop(va, alloc_size, handle, 0, opts) != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("MemMapPtePop failed\n");
        return 1;
    }

    float* dev_ptr = reinterpret_cast<float*>(static_cast<uintptr_t>(va));
    std::vector<float> h_src(elem_count, 1.25f);
    std::vector<float> h_dst(elem_count, 0.0f);

    cudaError_t cerr = cudaMemcpy(dev_ptr, h_src.data(), elem_count * sizeof(float), cudaMemcpyHostToDevice);
    if (cerr != cudaSuccess) {
        std::printf("cudaMemcpy H2D failed: %s\n", cudaGetErrorString(cerr));
        return 1;
    }
    cerr = cudaMemcpy(h_dst.data(), dev_ptr, elem_count * sizeof(float), cudaMemcpyDeviceToHost);
    if (cerr != cudaSuccess) {
        std::printf("cudaMemcpy D2H failed: %s\n", cudaGetErrorString(cerr));
        return 1;
    }
    for (size_t i = 0; i < elem_count; ++i) {
        if (h_dst[i] != h_src[i]) {
            std::printf("data mismatch at %zu: got=%f want=%f\n", i, h_dst[i], h_src[i]);
            return 1;
        }
    }

    if (MemUnmap(va, alloc_size, true) != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("MemUnmap failed\n");
        return 1;
    }
    if (MemRelease(&handle) != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("MemRelease failed\n");
        return 1;
    }
    if (MemAddressFree(va, alloc_size) != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("MemAddressFree failed\n");
        return 1;
    }

    cuCtxDestroy(ctx);
    std::printf("OK\n");
    return 0;
}
