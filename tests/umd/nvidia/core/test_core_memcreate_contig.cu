#include <cstdio>

#include <cuda.h>

#include "runtime.h"

int main()
{
    constexpr size_t kPageSize = 2ULL * 1024ULL * 1024ULL;
    constexpr size_t kAllocSize = 16ULL * 1024ULL * 1024ULL;

    CUresult res = cuInit(0);
    if (res != CUDA_SUCCESS) {
        if (res == CUDA_ERROR_NO_DEVICE ||
            res == CUDA_ERROR_SYSTEM_DRIVER_MISMATCH ||
            res == CUDA_ERROR_OPERATING_SYSTEM
#ifdef CUDA_ERROR_SYSTEM_NOT_READY
            || res == CUDA_ERROR_SYSTEM_NOT_READY
#endif
        ) {
            std::printf("SKIP: cuInit infra/environment issue: %d\n", res);
            return 77;
        }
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

    moonbright::pagemold::umd::MemHandle handle;
    auto st = moonbright::pagemold::core::pm_mem_create_contig(kAllocSize, kPageSize, &handle);
    if (st != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("pm_mem_create_contig failed: %d\n", static_cast<int>(st));
        cuCtxDestroy(ctx);
        return 1;
    }

    if (handle.backing_kind != moonbright::pagemold::umd::MemBackingKind::kContigRun) {
        std::printf("unexpected backing kind: %d\n", static_cast<int>(handle.backing_kind));
        cuCtxDestroy(ctx);
        return 1;
    }
    if (handle.contig_page_count != (kAllocSize / kPageSize)) {
        std::printf("unexpected contig page count: got=%zu want=%zu\n",
                    handle.contig_page_count,
                    kAllocSize / kPageSize);
        cuCtxDestroy(ctx);
        return 1;
    }
    if (handle.contig_base_pfn == 0) {
        std::printf("contig base pfn is zero\n");
        cuCtxDestroy(ctx);
        return 1;
    }
    if (!handle.map_payload_qwords.empty() || !handle.host_pte_qwords.empty()) {
        std::printf("contig handle should not carry payload buffers\n");
        cuCtxDestroy(ctx);
        return 1;
    }

    const auto base_pfn = handle.contig_base_pfn;
    const auto page_count = handle.contig_page_count;
    moonbright::pagemold::umd::MemRelease(&handle);
    cuCtxDestroy(ctx);
    std::printf("OK base_pfn=%llu pages=%zu\n",
                static_cast<unsigned long long>(base_pfn),
                page_count);
    return 0;
}
