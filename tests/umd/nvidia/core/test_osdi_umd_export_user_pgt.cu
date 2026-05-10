#include <cstdio>

#include <cuda.h>

#include "umd_api.h"

using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemAddressReserve;
using moonbright::pagemold::umd::MemCreateWithPFN;
using moonbright::pagemold::umd::MemExportUserPageTable;
using moonbright::pagemold::umd::MemHandle;
using moonbright::pagemold::umd::MemRelease;
using moonbright::pagemold::umd::Status;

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
    if (MemAddressReserve(alloc_size, page_size, &va) != Status::kSuccess) {
        std::printf("MemAddressReserve failed\n");
        cuCtxDestroy(ctx);
        return 1;
    }

    MemHandle handle;
    if (MemCreateWithPFN(alloc_size, page_size, &handle) != Status::kSuccess) {
        std::printf("MemCreate failed\n");
        MemAddressFree(va, alloc_size);
        cuCtxDestroy(ctx);
        return 1;
    }

    CUdeviceptr gpgt_va = 0;
    size_t gpgt_map_size = 0;
    if (MemExportUserPageTable(va, alloc_size, handle, &gpgt_va, &gpgt_map_size) != Status::kSuccess) {
        std::printf("MemExportUserPageTable failed\n");
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        cuCtxDestroy(ctx);
        return 1;
    }

    if (gpgt_va == 0 || gpgt_map_size == 0 || (gpgt_map_size % 4096) != 0) {
        std::printf("invalid gPGT export result: va=%llu map_size=%zu\n",
                    static_cast<unsigned long long>(gpgt_va), gpgt_map_size);
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        cuCtxDestroy(ctx);
        return 1;
    }

    if (MemRelease(&handle) != Status::kSuccess) {
        std::printf("MemRelease failed\n");
        MemAddressFree(va, alloc_size);
        cuCtxDestroy(ctx);
        return 1;
    }

    if (MemAddressFree(va, alloc_size) != Status::kSuccess) {
        std::printf("MemAddressFree failed\n");
        cuCtxDestroy(ctx);
        return 1;
    }

    cuCtxDestroy(ctx);
    std::printf("OK\n");
    return 0;
}
