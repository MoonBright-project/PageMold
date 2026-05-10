#include <cuda.h>
#include <cuda_runtime_api.h>

#include <cstdio>
#include <cstdlib>

#include "core/runtime.h"

namespace {

CUresult ToCuResult(moonbright::pagemold::umd::Status st,
                    CUresult invalid_value = CUDA_ERROR_INVALID_VALUE) {
    using moonbright::pagemold::umd::Status;
    switch (st) {
        case Status::kSuccess:
            return CUDA_SUCCESS;
        case Status::kInvalidParam:
            return invalid_value;
        case Status::kNotImplemented:
            return CUDA_ERROR_NOT_SUPPORTED;
        case Status::kDriverError:
        case Status::kInternalError:
            return CUDA_ERROR_UNKNOWN;
        default:
            return CUDA_ERROR_UNKNOWN;
    }
}

bool VmmDebugEnabled() {
    const char* v = std::getenv("PAGEMOLD_DEBUG_VMM");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

void LogVmm(const char* msg, CUdeviceptr ptr, size_t size, size_t offset = 0) {
    if (!VmmDebugEnabled()) {
        return;
    }
    std::fprintf(stderr,
                 "[pagemold/wrapper_cu] %s va=0x%llx size=%zu offset=%zu\n",
                 msg,
                 static_cast<unsigned long long>(ptr),
                 size,
                 offset);
}

CUresult Reject(const char* api, CUresult code, const char* reason) {
    if (VmmDebugEnabled()) {
        std::fprintf(stderr,
                     "[pagemold/wrapper_cu] %s reject: %s (code=%d)\n",
                     api,
                     reason,
                     static_cast<int>(code));
    }
    return code;
}

CUresult ValidateCreatePropSubset(const CUmemAllocationProp* prop) {
    if (prop == nullptr) {
        return CUDA_SUCCESS;
    }
    if (prop->type != CU_MEM_ALLOCATION_TYPE_PINNED) {
        return Reject("cuMemCreate", CUDA_ERROR_NOT_SUPPORTED,
                      "only CU_MEM_ALLOCATION_TYPE_PINNED is supported");
    }
    if (prop->requestedHandleTypes != CU_MEM_HANDLE_TYPE_NONE) {
        return Reject("cuMemCreate", CUDA_ERROR_NOT_SUPPORTED,
                      "shareable handle types are not supported");
    }
    if (prop->location.type != CU_MEM_LOCATION_TYPE_DEVICE || prop->location.id < 0) {
        return Reject("cuMemCreate", CUDA_ERROR_NOT_SUPPORTED,
                      "only device-local allocations are supported");
    }
    if (prop->win32HandleMetaData != nullptr) {
        return Reject("cuMemCreate", CUDA_ERROR_NOT_SUPPORTED,
                      "win32HandleMetaData is not supported");
    }
    if (prop->allocFlags.compressionType != 0 ||
        prop->allocFlags.gpuDirectRDMACapable != 0 ||
        prop->allocFlags.usage != 0) {
        return Reject("cuMemCreate", CUDA_ERROR_NOT_SUPPORTED,
                      "allocFlags subset unsupported");
    }
    return CUDA_SUCCESS;
}

}  // namespace

extern "C" {

cudaError_t cudaMalloc(void** devPtr, size_t size) {
    auto st = moonbright::pagemold::core::pm_malloc(devPtr, size);
    return (st == moonbright::pagemold::umd::Status::kSuccess) ? cudaSuccess
                                                               : cudaErrorMemoryAllocation;
}

cudaError_t cudaFree(void* devPtr) {
    auto st = moonbright::pagemold::core::pm_free(devPtr);
    return (st == moonbright::pagemold::umd::Status::kSuccess) ? cudaSuccess
                                                               : cudaErrorInvalidDevicePointer;
}

cudaError_t cudaMallocAsync(void** devPtr, size_t size, cudaStream_t stream) {
    auto st = moonbright::pagemold::core::pm_malloc_async(devPtr, size, stream);
    return (st == moonbright::pagemold::umd::Status::kSuccess) ? cudaSuccess
                                                               : cudaErrorMemoryAllocation;
}

cudaError_t cudaFreeAsync(void* devPtr, cudaStream_t stream) {
    auto st = moonbright::pagemold::core::pm_free_async(devPtr, stream);
    return (st == moonbright::pagemold::umd::Status::kSuccess) ? cudaSuccess
                                                               : cudaErrorInvalidDevicePointer;
}

CUresult cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t alignment,
                             CUdeviceptr addr, unsigned long long flags) {
    if (ptr == nullptr || size == 0 || alignment == 0 || (size % alignment) != 0) {
        return Reject("cuMemAddressReserve", CUDA_ERROR_INVALID_VALUE, "invalid args/alignment");
    }
    if (addr != 0) {
        return Reject("cuMemAddressReserve", CUDA_ERROR_NOT_SUPPORTED,
                      "fixed-address reserve is not supported");
    }
    if (flags != 0) {
        return Reject("cuMemAddressReserve", CUDA_ERROR_NOT_SUPPORTED,
                      "non-zero flags are not supported");
    }
    auto st = moonbright::pagemold::core::pm_vmm_reserve(size, alignment, ptr);
    return (st == moonbright::pagemold::umd::Status::kSuccess) ? CUDA_SUCCESS
                                                               : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size) {
    if (ptr == 0 || size == 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    auto st = moonbright::pagemold::core::pm_vmm_free(ptr, size);
    return (st == moonbright::pagemold::umd::Status::kSuccess) ? CUDA_SUCCESS
                                                               : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size,
                     const CUmemAllocationProp* prop, unsigned long long flags) {
    if (handle == nullptr) {
        return Reject("cuMemCreate", CUDA_ERROR_INVALID_VALUE, "handle is null");
    }
    if (flags != 0) {
        return Reject("cuMemCreate", CUDA_ERROR_NOT_SUPPORTED, "non-zero flags are not supported");
    }
    CUresult prop_check = ValidateCreatePropSubset(prop);
    if (prop_check != CUDA_SUCCESS) {
        return prop_check;
    }
    auto* pm_handle = new moonbright::pagemold::umd::MemHandle();
    size_t page_size = 2ULL * 1024 * 1024;
    if (size == 0 || (size % page_size) != 0) {
        delete pm_handle;
        return Reject("cuMemCreate", CUDA_ERROR_INVALID_VALUE,
                      "size must be non-zero and 2MB aligned");
    }
    auto st = moonbright::pagemold::core::pm_mem_create_with_pfn(size, page_size, pm_handle);
    if (st != moonbright::pagemold::umd::Status::kSuccess) {
        delete pm_handle;
        return ToCuResult(st, CUDA_ERROR_INVALID_VALUE);
    }
    *handle = reinterpret_cast<CUmemGenericAllocationHandle>(pm_handle);
    return CUDA_SUCCESS;
}

CUresult cuMemRelease(CUmemGenericAllocationHandle handle) {
    auto* pm_handle = reinterpret_cast<moonbright::pagemold::umd::MemHandle*>(handle);
    if (pm_handle == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    auto st = moonbright::pagemold::core::pm_mem_release(pm_handle);
    delete pm_handle;
    return (st == moonbright::pagemold::umd::Status::kSuccess) ? CUDA_SUCCESS
                                                               : CUDA_ERROR_INVALID_VALUE;
}

CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                  CUmemGenericAllocationHandle handle, unsigned long long flags) {
    auto* pm_handle = reinterpret_cast<const moonbright::pagemold::umd::MemHandle*>(handle);
    if (ptr == 0 || size == 0 || pm_handle == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (flags != 0) {
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    if (pm_handle->page_size == 0 ||
        (ptr % pm_handle->page_size) != 0 ||
        (size % pm_handle->page_size) != 0 ||
        (offset % pm_handle->page_size) != 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (offset + size > pm_handle->size_bytes) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    size_t handle_offset_pages = offset / pm_handle->page_size;
    LogVmm("cuMemMap enqueue", ptr, size, offset);
    auto st = moonbright::pagemold::core::pm_vmm_map_setup(
        ptr, size, pm_handle, handle_offset_pages, false);
    if (st != moonbright::pagemold::umd::Status::kSuccess) {
        LogVmm("cuMemMap enqueue failed", ptr, size, offset);
    }
    return ToCuResult(st);
}

CUresult cuMemUnmap(CUdeviceptr ptr, size_t size) {
    if (ptr == 0 || size == 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    auto st = moonbright::pagemold::core::pm_vmm_unmap_ex(ptr, size, true);
    switch (st) {
        case moonbright::pagemold::core::VmmUnmapStatus::kSuccess:
            return CUDA_SUCCESS;
        case moonbright::pagemold::core::VmmUnmapStatus::kNotMapped:
            return CUDA_ERROR_NOT_MAPPED;
        case moonbright::pagemold::core::VmmUnmapStatus::kInvalidParam:
            return CUDA_ERROR_INVALID_VALUE;
        case moonbright::pagemold::core::VmmUnmapStatus::kNotImplemented:
            return CUDA_ERROR_NOT_SUPPORTED;
        case moonbright::pagemold::core::VmmUnmapStatus::kBackendError:
        default:
            return CUDA_ERROR_UNKNOWN;
    }
}

CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size, const CUmemAccessDesc* desc, size_t count) {
    if (ptr == 0 || size == 0 || desc == nullptr || count == 0) {
        return CUDA_ERROR_INVALID_VALUE;
    }

    const auto ref = desc[0];
    if (ref.location.type != CU_MEM_LOCATION_TYPE_DEVICE) {
        return CUDA_ERROR_NOT_SUPPORTED;
    }

    for (size_t i = 1; i < count; ++i) {
        if (desc[i].location.type != CU_MEM_LOCATION_TYPE_DEVICE) {
            return CUDA_ERROR_NOT_SUPPORTED;
        }
        if (desc[i].location.id != ref.location.id || desc[i].flags != ref.flags) {
            return CUDA_ERROR_NOT_SUPPORTED;
        }
    }

    if (ref.flags == CU_MEM_ACCESS_FLAGS_PROT_READWRITE) {
        LogVmm("cuMemSetAccess flush begin", ptr, size);
        auto st = moonbright::pagemold::core::pm_vmm_set_access_ex(ptr, size, true);
        if (st != moonbright::pagemold::core::VmmSetAccessStatus::kSuccess) {
            LogVmm("cuMemSetAccess flush failed", ptr, size);
        } else {
            LogVmm("cuMemSetAccess flush done", ptr, size);
        }
        switch (st) {
            case moonbright::pagemold::core::VmmSetAccessStatus::kSuccess:
                return CUDA_SUCCESS;
            case moonbright::pagemold::core::VmmSetAccessStatus::kNoPendingMap:
                return CUDA_ERROR_NOT_MAPPED;
            case moonbright::pagemold::core::VmmSetAccessStatus::kPendingSizeMismatch:
            case moonbright::pagemold::core::VmmSetAccessStatus::kInvalidParam:
                return CUDA_ERROR_INVALID_VALUE;
            case moonbright::pagemold::core::VmmSetAccessStatus::kNotImplemented:
                return CUDA_ERROR_NOT_SUPPORTED;
            case moonbright::pagemold::core::VmmSetAccessStatus::kBackendError:
            default:
                return CUDA_ERROR_UNKNOWN;
        }
    }
    if (ref.flags == CU_MEM_ACCESS_FLAGS_PROT_NONE) {
        auto st = moonbright::pagemold::core::pm_vmm_unmap(ptr, size, true);
        return ToCuResult(st);
    }

    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuMemGetAllocationGranularity(size_t* granularity,
                                       const CUmemAllocationProp* prop,
                                       CUmemAllocationGranularity_flags flags) {
    (void)prop;
    (void)flags;
    if (granularity == nullptr) {
        return CUDA_ERROR_INVALID_VALUE;
    }
    *granularity = 2ULL * 1024 * 1024;
    return CUDA_SUCCESS;
}

CUresult cuMemExportToShareableHandle(void* shareableHandle,
                                      CUmemGenericAllocationHandle handle,
                                      CUmemAllocationHandleType handleType,
                                      unsigned long long flags) {
    (void)shareableHandle;
    (void)handle;
    (void)handleType;
    (void)flags;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuMemImportFromShareableHandle(CUmemGenericAllocationHandle* handle,
                                        void* shareableHandle,
                                        CUmemAllocationHandleType handleType) {
    (void)handle;
    (void)shareableHandle;
    (void)handleType;
    return CUDA_ERROR_NOT_SUPPORTED;
}

CUresult cuMemGetAllocationPropertiesFromHandle(CUmemAllocationProp* prop,
                                                CUmemGenericAllocationHandle handle) {
    (void)prop;
    (void)handle;
    return CUDA_ERROR_NOT_SUPPORTED;
}

}
