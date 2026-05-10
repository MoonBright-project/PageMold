#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>

#include "runtime.h"

namespace {

const char* MemoryTypeName(cudaMemoryType t) {
    switch (t) {
        case cudaMemoryTypeUnregistered: return "unregistered";
        case cudaMemoryTypeHost: return "host";
        case cudaMemoryTypeDevice: return "device";
        case cudaMemoryTypeManaged: return "managed";
        default: return "unknown";
    }
}

bool CheckCuda(cudaError_t err, const char* what) {
    if (err == cudaSuccess) {
        return true;
    }
    std::fprintf(stderr, "%s failed: %s\n", what, cudaGetErrorString(err));
    return false;
}

void DumpPointer(const char* tag, void* ptr) {
    cudaPointerAttributes attr{};
    cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
    if (err != cudaSuccess) {
        std::printf("%s ptr=0x%llx cudaPointerGetAttributes err=%d (%s)\n",
                    tag,
                    static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(ptr)),
                    static_cast<int>(err), cudaGetErrorString(err));
        return;
    }

    unsigned int mem_type = 0;
    int device = -1;
    int is_managed = 0;
    CUresult cu_st0 = cuPointerGetAttribute(&mem_type, CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                                            reinterpret_cast<CUdeviceptr>(ptr));
    CUresult cu_st1 = cuPointerGetAttribute(&device, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL,
                                            reinterpret_cast<CUdeviceptr>(ptr));
    CUresult cu_st2 = cuPointerGetAttribute(&is_managed, CU_POINTER_ATTRIBUTE_IS_MANAGED,
                                            reinterpret_cast<CUdeviceptr>(ptr));

    std::printf(
        "%s ptr=0x%llx cuda.type=%s cuda.device=%d cuda.devicePointer=0x%llx "
        "cuda.hostPointer=0x%llx cuda.isManaged=%d cu.memType=%u cu.dev=%d cu.managed=%d "
        "cu.st=[%d,%d,%d]\n",
        tag,
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(ptr)),
        MemoryTypeName(attr.type),
        attr.device,
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(attr.devicePointer)),
        static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(attr.hostPointer)),
        static_cast<int>(attr.type == cudaMemoryTypeManaged),
        mem_type,
        device,
        is_managed,
        static_cast<int>(cu_st0),
        static_cast<int>(cu_st1),
        static_cast<int>(cu_st2));
}

}  // namespace

int main() {
    CUresult cu_res = cuInit(0);
    if (cu_res != CUDA_SUCCESS) {
        std::printf("SKIP: cuInit failed: %d\n", static_cast<int>(cu_res));
        return 77;
    }
    if (!CheckCuda(cudaSetDevice(0), "cudaSetDevice")) {
        return 1;
    }
    if (!CheckCuda(cudaFree(nullptr), "cudaFree(nullptr)")) {
        return 77;
    }

    cudaStream_t stream = nullptr;
    if (!CheckCuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags")) {
        return 1;
    }

    void* pm_ptr = nullptr;
    void* rt_ptr = nullptr;
    constexpr size_t bytes = 8ull * 1024ull * 1024ull;
    if (moonbright::pagemold::core::pm_malloc_async(&pm_ptr, bytes, stream) != moonbright::pagemold::umd::Status::kSuccess) {
        std::printf("pm_malloc_async failed\n");
        cudaStreamDestroy(stream);
        return 1;
    }
    if (!CheckCuda(cudaStreamSynchronize(stream), "cudaStreamSynchronize(pm alloc)")) {
        moonbright::pagemold::core::pm_free_async(pm_ptr, stream);
        cudaStreamDestroy(stream);
        return 1;
    }
    if (!CheckCuda(cudaMalloc(&rt_ptr, bytes), "cudaMalloc")) {
        moonbright::pagemold::core::pm_free_async(pm_ptr, stream);
        cudaStreamDestroy(stream);
        return 1;
    }

    DumpPointer("pagemold", pm_ptr);
    DumpPointer("cudaMalloc", rt_ptr);

    moonbright::pagemold::core::pm_free_async(pm_ptr, stream);
    cudaStreamSynchronize(stream);
    cudaFree(rt_ptr);
    cudaStreamDestroy(stream);
    return 0;
}
