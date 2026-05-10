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
    if (cuInit(0) != CUDA_SUCCESS) {
        std::printf("cuInit failed\n");
        return 1;
    }

    CUdevice dev = 0;
    if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS) {
        std::printf("cuDeviceGet failed\n");
        return 1;
    }

    CUcontext ctx;
    if (cuCtxCreate(&ctx, 0, dev) != CUDA_SUCCESS) {
        std::printf("cuCtxCreate failed\n");
        return 1;
    }

    const size_t page_size = 2ULL * 1024ULL * 1024ULL;
    const size_t size_bytes = page_size;

    CUdeviceptr va = 0;
    if (MemAddressReserve(size_bytes, page_size, &va) != Status::kSuccess) {
        std::printf("MemAddressReserve failed\n");
        cuCtxDestroy(ctx);
        return 1;
    }

    MemHandle handle;
    if (MemCreateWithPFN(size_bytes, page_size, &handle) != Status::kSuccess) {
        std::printf("MemCreateWithPFN failed\n");
        MemAddressFree(va, size_bytes);
        cuCtxDestroy(ctx);
        return 1;
    }

    CUdeviceptr gpgt_va = 0;
    size_t gpgt_map_size = 0;
    if (MemExportUserPageTable(va, size_bytes, handle, &gpgt_va, &gpgt_map_size) != Status::kSuccess) {
        std::printf("MemExportUserPageTable failed\n");
        MemRelease(&handle);
        MemAddressFree(va, size_bytes);
        cuCtxDestroy(ctx);
        return 1;
    }

    // 2MB leaf should export a single 4KB user-PGT page in current OSDI path.
    if (gpgt_va == 0 || (gpgt_va % 4096ULL) != 0ULL) {
        std::printf("invalid gpgt_va: %llu\n", static_cast<unsigned long long>(gpgt_va));
        MemRelease(&handle);
        MemAddressFree(va, size_bytes);
        cuCtxDestroy(ctx);
        return 1;
    }
    if (gpgt_map_size != 4096ULL) {
        std::printf("unexpected gpgt_map_size=%zu (expect 4096)\n", gpgt_map_size);
        MemRelease(&handle);
        MemAddressFree(va, size_bytes);
        cuCtxDestroy(ctx);
        return 1;
    }

    if (MemRelease(&handle) != Status::kSuccess) {
        std::printf("MemRelease failed\n");
        MemAddressFree(va, size_bytes);
        cuCtxDestroy(ctx);
        return 1;
    }
    if (MemAddressFree(va, size_bytes) != Status::kSuccess) {
        std::printf("MemAddressFree failed\n");
        cuCtxDestroy(ctx);
        return 1;
    }

    cuCtxDestroy(ctx);
    std::printf("OK\n");
    return 0;
}
