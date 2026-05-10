#include <cstdio>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "umd_api.h"

using moonbright::pagemold::umd::MemAddressReserve;
using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemCreateWithPFN;
using moonbright::pagemold::umd::MemMapPtePopAsync;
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

    CUdeviceptr va = 0;
    if (MemAddressReserve(alloc_size, page_size, &va) != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("MemAddressReserve failed\n");
        return 1;
    }

    MemHandle handle;
    if (MemCreateWithPFN(alloc_size, page_size, &handle) != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("MemCreate failed\n");
        return 1;
    }

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    MemMapOptions async_opts;
    async_opts.allow_overwrite = false;
    async_opts.do_tlb_flush = true;
    if (MemMapPtePopAsync(va, alloc_size, handle, 0, stream, async_opts) != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("MemMapPtePopAsync failed\n");
        return 1;
    }

    cudaStreamSynchronize(stream);

    std::vector<unsigned char> host(page_size, 0x6b);
    cudaError_t cerr = cudaMemcpy(reinterpret_cast<void*>(va), host.data(), host.size(), cudaMemcpyHostToDevice);
    if (cerr != cudaSuccess) {
        std::printf("cudaMemcpy H2D failed: %s\n", cudaGetErrorString(cerr));
        return 1;
    }

    std::vector<unsigned char> back(page_size, 0);
    cerr = cudaMemcpy(back.data(), reinterpret_cast<void*>(va), back.size(), cudaMemcpyDeviceToHost);
    if (cerr != cudaSuccess) {
        std::printf("cudaMemcpy D2H failed: %s\n", cudaGetErrorString(cerr));
        return 1;
    }

    if (back[0] != 0x6b) {
        std::printf("data mismatch\n");
        return 1;
    }

    cudaStreamDestroy(stream);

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
