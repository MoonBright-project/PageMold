#include <cstdio>
#include <vector>

#include <cuda.h>

#include "umd_api.h"

using moonbright::pagemold::umd::MemAddressReserve;
using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemCreateWithPFN;
using moonbright::pagemold::umd::MemCopyD2H;
using moonbright::pagemold::umd::MemCopyH2D;
using moonbright::pagemold::umd::MemHandle;
using moonbright::pagemold::umd::MemMapOptions;
using moonbright::pagemold::umd::MemMapPtePop;
using moonbright::pagemold::umd::MemRelease;
using moonbright::pagemold::umd::MemUnmap;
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
    CUcontext ctx = nullptr;
    if (cuCtxCreate(&ctx, 0, dev) != CUDA_SUCCESS) {
        std::printf("cuCtxCreate failed\n");
        return 1;
    }

    const size_t page_size = 2ULL * 1024ULL * 1024ULL;
    const size_t size = page_size;
    CUdeviceptr va = 0;
    if (MemAddressReserve(size, page_size, &va) != Status::kSuccess) {
        std::printf("MemAddressReserve failed\n");
        return 1;
    }

    MemHandle handle;
    if (MemCreateWithPFN(size, page_size, &handle) != Status::kSuccess) {
        std::printf("MemCreateWithPFN failed\n");
        return 1;
    }

    MemMapOptions opts;
    opts.allow_overwrite = false;
    opts.do_tlb_flush = true;
    if (MemMapPtePop(va, size, handle, 0, opts) != Status::kSuccess) {
        std::printf("MemMapPtePop failed\n");
        return 1;
    }

    const size_t n = 4096;
    std::vector<unsigned char> src(n);
    std::vector<unsigned char> dst(n, 0);
    for (size_t i = 0; i < n; ++i) {
        src[i] = static_cast<unsigned char>(i & 0xFFU);
    }

    if (MemCopyH2D(va, src.data(), n) != Status::kSuccess) {
        std::printf("MemCopyH2D failed\n");
        return 1;
    }
    if (MemCopyD2H(dst.data(), va, n) != Status::kSuccess) {
        std::printf("MemCopyD2H failed\n");
        return 1;
    }
    for (size_t i = 0; i < n; ++i) {
        if (dst[i] != src[i]) {
            std::printf("mismatch i=%zu got=%u want=%u\n", i,
                        static_cast<unsigned>(dst[i]),
                        static_cast<unsigned>(src[i]));
            return 1;
        }
    }

    (void)MemUnmap(va, size, true);
    (void)MemRelease(&handle);
    (void)MemAddressFree(va, size);
    (void)cuCtxDestroy(ctx);
    std::printf("OK\n");
    return 0;
}

