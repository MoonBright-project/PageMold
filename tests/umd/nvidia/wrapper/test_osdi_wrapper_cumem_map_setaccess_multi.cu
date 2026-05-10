#include <cstdio>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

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
    res = cuMemAddressReserve(&va, alloc_size, page_size, 0, 0);
    if (res != CUDA_SUCCESS) {
        std::printf("cuMemAddressReserve failed: %d\n", res);
        return 1;
    }

    CUmemGenericAllocationHandle handle;
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;

    res = cuMemCreate(&handle, alloc_size, &prop, 0);
    if (res != CUDA_SUCCESS) {
        std::printf("cuMemCreate failed: %d\n", res);
        return 1;
    }

    // Two map calls before a single setAccess
    res = cuMemMap(va, alloc_size, 0, handle, 0);
    if (res != CUDA_SUCCESS) {
        std::printf("cuMemMap(1) failed: %d\n", res);
        return 1;
    }
    res = cuMemMap(va, alloc_size, 0, handle, 0);
    if (res != CUDA_SUCCESS) {
        std::printf("cuMemMap(2) failed: %d\n", res);
        return 1;
    }

    CUmemAccessDesc accessDesc = {};
    accessDesc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    accessDesc.location.id = 0;
    accessDesc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    res = cuMemSetAccess(va, alloc_size, &accessDesc, 1);
    if (res != CUDA_SUCCESS) {
        std::printf("cuMemSetAccess failed: %d\n", res);
        return 1;
    }
    cudaError_t cerr = cudaDeviceSynchronize();
    if (cerr != cudaSuccess) {
        std::printf("cudaDeviceSynchronize(after setaccess) failed: %s\n", cudaGetErrorString(cerr));
        return 1;
    }

    std::vector<unsigned char> host(page_size, 0x2a);
    cerr = cudaMemcpy(reinterpret_cast<void*>(va), host.data(), host.size(), cudaMemcpyHostToDevice);
    if (cerr != cudaSuccess) {
        std::printf("cudaMemcpy H2D failed: %s\n", cudaGetErrorString(cerr));
        return 1;
    }
    cerr = cudaDeviceSynchronize();
    if (cerr != cudaSuccess) {
        std::printf("cudaDeviceSynchronize(after H2D) failed: %s\n", cudaGetErrorString(cerr));
        return 1;
    }

    std::vector<unsigned char> back(page_size, 0);
    cerr = cudaMemcpy(back.data(), reinterpret_cast<void*>(va), back.size(), cudaMemcpyDeviceToHost);
    if (cerr != cudaSuccess) {
        std::printf("cudaMemcpy D2H failed: %s\n", cudaGetErrorString(cerr));
        return 1;
    }

    if (back[0] != 0x2a) {
        std::printf("data mismatch\n");
        return 1;
    }

    res = cuMemUnmap(va, alloc_size);
    if (res != CUDA_SUCCESS) {
        std::printf("cuMemUnmap failed: %d\n", res);
        return 1;
    }

    res = cuMemRelease(handle);
    if (res != CUDA_SUCCESS) {
        std::printf("cuMemRelease failed: %d\n", res);
        return 1;
    }

    res = cuMemAddressFree(va, alloc_size);
    if (res != CUDA_SUCCESS) {
        std::printf("cuMemAddressFree failed: %d\n", res);
        return 1;
    }

    cuCtxDestroy(ctx);
    std::printf("OK\n");
    return 0;
}
