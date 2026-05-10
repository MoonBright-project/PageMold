#include <hip/hip_runtime_api.h>

#include "core/runtime.h"

extern "C" {

hipError_t hipMalloc(void** ptr, size_t size) {
    auto st = moonbright::pagemold::core::pm_malloc(ptr, size);
    return (st == moonbright::pagemold::umd::Status::kSuccess) ? hipSuccess
                                                               : hipErrorOutOfMemory;
}

hipError_t hipFree(void* ptr) {
    auto st = moonbright::pagemold::core::pm_free(ptr);
    return (st == moonbright::pagemold::umd::Status::kSuccess) ? hipSuccess
                                                               : hipErrorInvalidDevicePointer;
}

hipError_t hipMallocAsync(void** ptr, size_t size, hipStream_t stream) {
    auto st = moonbright::pagemold::core::pm_malloc_async(ptr, size, stream);
    return (st == moonbright::pagemold::umd::Status::kSuccess) ? hipSuccess
                                                               : hipErrorOutOfMemory;
}

hipError_t hipFreeAsync(void* ptr, hipStream_t stream) {
    auto st = moonbright::pagemold::core::pm_free_async(ptr, stream);
    return (st == moonbright::pagemold::umd::Status::kSuccess) ? hipSuccess
                                                               : hipErrorInvalidDevicePointer;
}

hipError_t hipMemAddressReserve(void** ptr, size_t size, size_t alignment,
                                void* addr, unsigned long long flags) {
    (void)addr;
    (void)flags;
    if (ptr == nullptr || size == 0 || alignment == 0 || (size % alignment) != 0) {
        return hipErrorInvalidValue;
    }
    auto st = moonbright::pagemold::core::pm_vmm_reserve(size, alignment,
                                                        reinterpret_cast<CUdeviceptr*>(ptr));
    return (st == moonbright::pagemold::umd::Status::kSuccess) ? hipSuccess
                                                               : hipErrorInvalidValue;
}

hipError_t hipMemAddressFree(void* ptr, size_t size) {
    if (ptr == nullptr || size == 0) {
        return hipErrorInvalidValue;
    }
    auto st = moonbright::pagemold::core::pm_vmm_free(reinterpret_cast<CUdeviceptr>(ptr), size);
    return (st == moonbright::pagemold::umd::Status::kSuccess) ? hipSuccess
                                                               : hipErrorInvalidValue;
}

hipError_t hipMemCreate(hipMemGenericAllocationHandle_t* handle, size_t size,
                        const hipMemAllocationProp* prop, unsigned long long flags) {
    (void)flags;
    (void)prop;
    if (handle == nullptr) {
        return hipErrorInvalidValue;
    }
    auto* pm_handle = new moonbright::pagemold::umd::MemHandle();
    // HIP's hipMemAllocationProp does not expose the per-allocation
    // granularity field that CUDA's CUmemAllocationProp does. Default to
    // 2 MiB pages (matching the soft-path expectation); callers that need
    // a different size should call hipMemGetAllocationGranularity first.
    constexpr size_t page_size = 2ULL * 1024 * 1024;
    if (size == 0 || (size % page_size) != 0) {
        delete pm_handle;
        return hipErrorInvalidValue;
    }
    auto st = moonbright::pagemold::core::pm_mem_create_with_pfn(size, page_size, pm_handle);
    if (st != moonbright::pagemold::umd::Status::kSuccess) {
        delete pm_handle;
        return hipErrorOutOfMemory;
    }
    *handle = reinterpret_cast<hipMemGenericAllocationHandle_t>(pm_handle);
    return hipSuccess;
}

hipError_t hipMemRelease(hipMemGenericAllocationHandle_t handle) {
    auto* pm_handle = reinterpret_cast<moonbright::pagemold::umd::MemHandle*>(handle);
    if (pm_handle == nullptr) {
        return hipErrorInvalidValue;
    }
    auto st = moonbright::pagemold::core::pm_mem_release(pm_handle);
    delete pm_handle;
    return (st == moonbright::pagemold::umd::Status::kSuccess) ? hipSuccess
                                                               : hipErrorInvalidValue;
}

hipError_t hipMemMap(void* ptr, size_t size, size_t offset,
                     hipMemGenericAllocationHandle_t handle, unsigned long long flags) {
    (void)flags;
    auto* pm_handle = reinterpret_cast<const moonbright::pagemold::umd::MemHandle*>(handle);
    if (ptr == nullptr || size == 0 || pm_handle == nullptr) {
        return hipErrorInvalidValue;
    }
    if (pm_handle->page_size == 0 || (size % pm_handle->page_size) != 0 ||
        (offset % pm_handle->page_size) != 0) {
        return hipErrorInvalidValue;
    }
    auto st = moonbright::pagemold::core::pm_vmm_map_setup(
        reinterpret_cast<CUdeviceptr>(ptr), size, pm_handle,
        offset / pm_handle->page_size, false);
    return (st == moonbright::pagemold::umd::Status::kSuccess) ? hipSuccess
                                                               : hipErrorInvalidValue;
}

hipError_t hipMemSetAccess(void* ptr, size_t size,
                           const hipMemAccessDesc* desc, size_t count) {
    (void)desc;
    (void)count;
    if (ptr == nullptr || size == 0) {
        return hipErrorInvalidValue;
    }
    auto st = moonbright::pagemold::core::pm_vmm_set_access(reinterpret_cast<CUdeviceptr>(ptr),
                                                           size, true);
    return (st == moonbright::pagemold::umd::Status::kSuccess) ? hipSuccess
                                                               : hipErrorInvalidValue;
}

hipError_t hipMemGetAllocationGranularity(size_t* granularity,
                                          const hipMemAllocationProp* prop,
                                          hipMemAllocationGranularity_flags flags) {
    (void)prop;
    (void)flags;
    if (granularity == nullptr) {
        return hipErrorInvalidValue;
    }
    *granularity = 2ULL * 1024 * 1024;
    return hipSuccess;
}

hipError_t hipMemExportToShareableHandle(void* shareableHandle,
                                         hipMemGenericAllocationHandle_t handle,
                                         hipMemAllocationHandleType handleType,
                                         unsigned long long flags) {
    (void)shareableHandle;
    (void)handle;
    (void)handleType;
    (void)flags;
    return hipErrorNotSupported;
}

hipError_t hipMemImportFromShareableHandle(hipMemGenericAllocationHandle_t* handle,
                                           void* shareableHandle,
                                           hipMemAllocationHandleType handleType) {
    (void)handle;
    (void)shareableHandle;
    (void)handleType;
    return hipErrorNotSupported;
}

hipError_t hipMemGetAllocationPropertiesFromHandle(hipMemAllocationProp* prop,
                                                   hipMemGenericAllocationHandle_t handle) {
    (void)prop;
    (void)handle;
    return hipErrorNotSupported;
}

}
