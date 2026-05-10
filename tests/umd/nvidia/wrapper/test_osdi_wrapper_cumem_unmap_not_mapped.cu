#include <cstdio>

#include <cuda.h>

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
    CUdeviceptr va = 0;
    res = cuMemAddressReserve(&va, page_size, page_size, 0, 0);
    if (res != CUDA_SUCCESS) {
        std::printf("cuMemAddressReserve failed: %d\n", res);
        cuCtxDestroy(ctx);
        return 1;
    }

    res = cuMemUnmap(va, page_size);
    if (res != CUDA_ERROR_NOT_MAPPED) {
        std::printf("expected CUDA_ERROR_NOT_MAPPED, got: %d\n", res);
        cuMemAddressFree(va, page_size);
        cuCtxDestroy(ctx);
        return 1;
    }

    res = cuMemAddressFree(va, page_size);
    if (res != CUDA_SUCCESS) {
        std::printf("cuMemAddressFree failed: %d\n", res);
        cuCtxDestroy(ctx);
        return 1;
    }

    cuCtxDestroy(ctx);
    std::printf("OK\n");
    return 0;
}
