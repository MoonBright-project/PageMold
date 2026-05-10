#include <cstdio>
#include <cstring>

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

    CUmemAllocationProp prop;
    std::memset(&prop, 0, sizeof(prop));
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_NONE;

    CUmemGenericAllocationHandle h = 0;
    res = cuMemCreate(&h, page_size, &prop, 0);
    if (res != CUDA_SUCCESS || h == 0) {
        std::printf("cuMemCreate valid subset failed: %d\n", res);
        cuCtxDestroy(ctx);
        return 1;
    }
    res = cuMemRelease(h);
    if (res != CUDA_SUCCESS) {
        std::printf("cuMemRelease failed: %d\n", res);
        cuCtxDestroy(ctx);
        return 1;
    }

    prop.allocFlags.usage = 1;
    res = cuMemCreate(&h, page_size, &prop, 0);
    if (res != CUDA_ERROR_NOT_SUPPORTED) {
        std::printf("expected NOT_SUPPORTED for allocFlags.usage, got: %d\n", res);
        cuCtxDestroy(ctx);
        return 1;
    }
    prop.allocFlags.usage = 0;

    res = cuMemCreate(&h, page_size, &prop, 1);
    if (res != CUDA_ERROR_NOT_SUPPORTED) {
        std::printf("expected NOT_SUPPORTED for create flags, got: %d\n", res);
        cuCtxDestroy(ctx);
        return 1;
    }

    cuCtxDestroy(ctx);
    std::printf("OK\n");
    return 0;
}
