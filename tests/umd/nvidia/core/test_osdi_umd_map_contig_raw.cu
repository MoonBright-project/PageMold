#include <cstdio>
#include <vector>

#include <cuda.h>

#include "umd_api.h"

using moonbright::pagemold::umd::ApiMode;
using moonbright::pagemold::umd::GetLastError;
using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemAddressReserveEx;
using moonbright::pagemold::umd::MemBackingKind;
using moonbright::pagemold::umd::MemCopyD2H;
using moonbright::pagemold::umd::MemCopyH2D;
using moonbright::pagemold::umd::MemCreateContig;
using moonbright::pagemold::umd::MemHandle;
using moonbright::pagemold::umd::MemMapOptions;
using moonbright::pagemold::umd::MemMapPtePopContig;
using moonbright::pagemold::umd::MemRelease;
using moonbright::pagemold::umd::MemSetApiMode;
using moonbright::pagemold::umd::MemUnmap;
using moonbright::pagemold::umd::Status;

static bool check_pattern(const std::vector<unsigned char>& src,
                          const std::vector<unsigned char>& dst)
{
    if (src.size() != dst.size()) {
        return false;
    }
    for (size_t i = 0; i < src.size(); ++i) {
        if (src[i] != dst[i]) {
            std::printf("mismatch at %zu: got=0x%x want=0x%x\n",
                        i,
                        static_cast<unsigned>(dst[i]),
                        static_cast<unsigned>(src[i]));
            return false;
        }
    }
    return true;
}

int main()
{
    constexpr size_t kPageSize = 2ULL * 1024ULL * 1024ULL;
    constexpr size_t kPages = 8;
    constexpr size_t kAllocSize = kPages * kPageSize;

    CUresult res = cuInit(0);
    if (res != CUDA_SUCCESS) {
        if (res == CUDA_ERROR_NO_DEVICE ||
            res == CUDA_ERROR_SYSTEM_DRIVER_MISMATCH ||
            res == CUDA_ERROR_OPERATING_SYSTEM
#ifdef CUDA_ERROR_SYSTEM_NOT_READY
            || res == CUDA_ERROR_SYSTEM_NOT_READY
#endif
        ) {
            std::printf("SKIP: cuInit infra/environment issue: %d\n", static_cast<int>(res));
            return 77;
        }
        std::printf("cuInit failed: %d\n", static_cast<int>(res));
        return 1;
    }

    CUdevice dev = 0;
    res = cuDeviceGet(&dev, 0);
    if (res != CUDA_SUCCESS) {
        std::printf("cuDeviceGet failed: %d\n", static_cast<int>(res));
        return 1;
    }

    CUcontext ctx = nullptr;
    res = cuCtxCreate(&ctx, 0, dev);
    if (res != CUDA_SUCCESS) {
        std::printf("cuCtxCreate failed: %d\n", static_cast<int>(res));
        return 1;
    }

    if (MemSetApiMode(ApiMode::kRaw) != Status::kSuccess) {
        std::printf("MemSetApiMode(kRaw) failed: %s\n", GetLastError().message);
        cuCtxDestroy(ctx);
        return 1;
    }

    CUdeviceptr va = 0;
    Status st = MemAddressReserveEx(kAllocSize, kPageSize, false, &va);
    if (st != Status::kSuccess) {
        std::printf("MemAddressReserveEx failed: %s\n", GetLastError().message);
        cuCtxDestroy(ctx);
        return 1;
    }

    MemHandle handle;
    st = MemCreateContig(kAllocSize, kPageSize, &handle);
    if (st != Status::kSuccess) {
        const char* msg = GetLastError().message ? GetLastError().message : "";
        if (st == Status::kNotImplemented) {
            std::printf("SKIP: MemCreateContig not implemented\n");
            MemAddressFree(va, kAllocSize);
            cuCtxDestroy(ctx);
            return 77;
        }
        std::printf("MemCreateContig failed: st=%d msg=%s\n", static_cast<int>(st), msg);
        MemAddressFree(va, kAllocSize);
        cuCtxDestroy(ctx);
        return 1;
    }

    if (handle.backing_kind != MemBackingKind::kContigRun) {
        std::printf("unexpected backing kind: %d\n", static_cast<int>(handle.backing_kind));
        MemRelease(&handle);
        MemAddressFree(va, kAllocSize);
        cuCtxDestroy(ctx);
        return 1;
    }

    MemMapOptions opts;
    opts.allow_overwrite = false;
    opts.do_tlb_flush = true;
    st = MemMapPtePopContig(va, kAllocSize, handle, 0, opts);
    if (st != Status::kSuccess) {
        const char* msg = GetLastError().message ? GetLastError().message : "";
        if (st == Status::kNotImplemented) {
            std::printf("SKIP: MemMapPtePopContig not implemented\n");
            MemRelease(&handle);
            MemAddressFree(va, kAllocSize);
            cuCtxDestroy(ctx);
            return 77;
        }
        std::printf("MemMapPtePopContig failed: st=%d msg=%s\n", static_cast<int>(st), msg);
        MemRelease(&handle);
        MemAddressFree(va, kAllocSize);
        cuCtxDestroy(ctx);
        return 1;
    }

    std::vector<unsigned char> src(kAllocSize, 0);
    for (size_t p = 0; p < kPages; ++p) {
        const unsigned char value = static_cast<unsigned char>(0x40 + p);
        const size_t base = p * kPageSize;
        for (size_t off = 0; off < kPageSize; off += 4096) {
            src[base + off] = value;
        }
        src[base + kPageSize - 1] = value;
    }

    std::vector<unsigned char> dst(kAllocSize, 0);
    st = MemCopyH2D(va, src.data(), src.size());
    if (st != Status::kSuccess) {
        std::printf("MemCopyH2D failed: %s\n", GetLastError().message);
        MemUnmap(va, kAllocSize, true);
        MemRelease(&handle);
        MemAddressFree(va, kAllocSize);
        cuCtxDestroy(ctx);
        return 1;
    }

    st = MemCopyD2H(dst.data(), va, dst.size());
    if (st != Status::kSuccess) {
        std::printf("MemCopyD2H failed: %s\n", GetLastError().message);
        MemUnmap(va, kAllocSize, true);
        MemRelease(&handle);
        MemAddressFree(va, kAllocSize);
        cuCtxDestroy(ctx);
        return 1;
    }

    if (!check_pattern(src, dst)) {
        MemUnmap(va, kAllocSize, true);
        MemRelease(&handle);
        MemAddressFree(va, kAllocSize);
        cuCtxDestroy(ctx);
        return 1;
    }

    st = MemUnmap(va, kAllocSize, true);
    if (st != Status::kSuccess) {
        std::printf("MemUnmap failed: %s\n", GetLastError().message);
        MemRelease(&handle);
        MemAddressFree(va, kAllocSize);
        cuCtxDestroy(ctx);
        return 1;
    }

    st = MemRelease(&handle);
    if (st != Status::kSuccess) {
        std::printf("MemRelease failed: %s\n", GetLastError().message);
        MemAddressFree(va, kAllocSize);
        cuCtxDestroy(ctx);
        return 1;
    }

    st = MemAddressFree(va, kAllocSize);
    if (st != Status::kSuccess) {
        std::printf("MemAddressFree failed: %s\n", GetLastError().message);
        cuCtxDestroy(ctx);
        return 1;
    }

    cuCtxDestroy(ctx);
    std::printf("OK\n");
    return 0;
}
