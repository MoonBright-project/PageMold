#include <cstdio>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "runtime.h"

int main() {
    constexpr size_t kPageSize = 2ULL * 1024ULL * 1024ULL;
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

    void* ptr = nullptr;
    auto st = moonbright::pagemold::core::pm_malloc(&ptr, kPageSize);
    if (st != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("pm_malloc failed: %d\n", static_cast<int>(st));
        return 1;
    }

    std::vector<unsigned char> host(kPageSize, 0x3c);
    cudaError_t cerr = cudaMemcpy(ptr, host.data(), host.size(), cudaMemcpyHostToDevice);
    if (cerr != cudaSuccess) {
        std::printf("cudaMemcpy H2D failed: %s\n", cudaGetErrorString(cerr));
        return 1;
    }

    std::vector<unsigned char> back(kPageSize, 0);
    cerr = cudaMemcpy(back.data(), ptr, back.size(), cudaMemcpyDeviceToHost);
    if (cerr != cudaSuccess) {
        std::printf("cudaMemcpy D2H failed: %s\n", cudaGetErrorString(cerr));
        return 1;
    }

    if (back[0] != 0x3c) {
        std::printf("data mismatch\n");
        return 1;
    }

    st = moonbright::pagemold::core::pm_free(ptr);
    if (st != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("pm_free failed: %d\n", static_cast<int>(st));
        return 1;
    }

    cuCtxDestroy(ctx);
    std::printf("OK\n");
    return 0;
}
