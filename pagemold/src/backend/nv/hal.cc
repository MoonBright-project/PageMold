
// User mode dirver implementations for NVIDIA GPUs
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <cstring>
#include <assert.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <libgen.h>
#include <iostream>
#include <string>
#include <cstdlib>

#include <cuda.h>
#include <cuda_runtime.h>
#include "hal.h"
#include "hal_nv_util.h"
#include "logger/logger.h"

#define LOG_TAG "[NVIDIA Backend] "

#ifndef NV01_MEMORY_LOCAL_USER
#define NV01_MEMORY_LOCAL_USER 0x00000040U
#endif

#ifndef NV01_MEMORY_SYSTEM
#define NV01_MEMORY_SYSTEM 0x0000003eU
#endif

// ==========================================
// Public API Implementations
// ==========================================

namespace moonbright{
namespace pagemold{
namespace nvidia {
namespace hal{

constexpr NvU32 UVM_GPU_MAPPING_TYPE_READ_WRITE = 1;

/**
 * @brief 通过文件名查找进程打开的文件描述符 (Refactored)
 * * @param pid [in] 目标进程 ID
 * @param target_filename [in] 要搜索的部分或完整文件名
 * @param out_fd [out] 如果找到，写入 fd
 * @return HalResult 
 */
HalResult get_fd_by_filename(int pid, const std::string& target_filename, int* out_fd) {
    if (out_fd == nullptr) return HalResult::ERR_INVALID_PARAM;
    *out_fd = -1;

    // Construct path: /proc/[pid]/fd
    std::string fd_dir_path = "/proc/" + std::to_string(pid) + "/fd";
    
    DIR* dir = opendir(fd_dir_path.c_str());
    if (dir == nullptr) {
        // 这在权限不足或进程不存在时很常见，使用 Warn 级别即可，不必 Error
        LOG_WARN("Failed to open directory: %s (errno: %d)", fd_dir_path.c_str(), errno);
        return HalResult::ERR_FILE_NOT_FOUND;
    }

    struct dirent* entry = nullptr;
    char buffer[PATH_MAX]; 
    bool found = false;

    while ((entry = readdir(dir)) != nullptr) {
        // 只处理符号链接 (DT_LNK)
        if (entry->d_type != DT_LNK) {
            continue;
        }
        
        std::string link_path = fd_dir_path + "/" + entry->d_name;

        // readlink 不会自动添加 null 终止符
        ssize_t len = readlink(link_path.c_str(), buffer, sizeof(buffer) - 1);
        if (len != -1) {
            buffer[len] = '\0';
            std::string resolved_path(buffer);
            
            // 简单的 Basename 获取逻辑
            size_t last_slash = resolved_path.find_last_of('/');
            std::string filename = (last_slash == std::string::npos) 
                                   ? resolved_path 
                                   : resolved_path.substr(last_slash + 1);

            if (filename.find(target_filename) != std::string::npos) {
                try {
                    *out_fd = std::stoi(entry->d_name);
                    found = true;
                    LOG_DEBUG("Found FD %d for file '%s'", *out_fd, filename.c_str());
                    break; 
                } catch (...) {
                    LOG_WARN("Failed to convert FD name '%s' to int", entry->d_name);
                    continue;
                }
            }
        }
    }

    closedir(dir);
    return found ? HalResult::SUCCESS : HalResult::ERR_FILE_NOT_FOUND;
}

/**
 * @brief RM Control 通用包装器 
 */
HalResult rm_control(int ctl_fd, NvU32 cmd, NvHandle client, NvHandle object,
                    void* params, NvU32 param_size) {
    NVOS54_PARAMETERS p = {0};
    p.hClient    = client;
    p.hObject    = object;
    p.cmd        = cmd;
    p.params     = params;
    p.paramsSize = param_size;

    int ret = ioctl(ctl_fd, __NV_IOWR(NV_ESC_RM_CONTROL, p), &p);
    
    if (ret != 0) {
        LOG_ERROR("ioctl(RM_CONTROL) failed. cmd=0x%x, errno=%d (%s)", 
                  cmd, errno, strerror(errno));
        return HalResult::ERR_IOCTL_FAILED;
    }

    if (p.status != 0) {
        LOG_ERROR("RM Command logic failed. cmd=0x%x, nv_status=0x%x", cmd, p.status);
        return HalResult::ERR_NV_RM_ERROR;
    }

    return HalResult::SUCCESS;
}

/**
 * @brief 获取 Root 和 Parent 句柄
 * * @param ctl_fd     [in] 打开的控制设备 fd
 * @param out_root   [out] 输出 Root handle
 * @param out_parent [out] 输出 Parent handle
 * @return true 成功, false 失败
 */
HalResult get_root_handles(int ctl_fd, NvHandle& out_root, NvHandle& out_parent) {
    NVOSNEW_PARAMETERS p = {0};

    int ret = ioctl(ctl_fd, __NV_IOWR(NV_ESC_RM_TRACK_ROOT, p), &p);
    
    if (ret != 0) {
        LOG_ERROR("Failed to get root handles: ioctl error='{}'", strerror(errno));
        return HalResult::ERR_IOCTL_FAILED;
    }

    // 赋值给输出参数
    out_root = p.hRoot;
    out_parent = p.hObjectParent;

    LOG_DEBUG("Root handles retrieved: root=0x{:x}, parent=0x{:x}", 
              p.hRoot, p.hObjectParent);
    
    return HalResult::SUCCESS;
}

/**
 * @brief 获取设备 ID 掩码
 * * @param out_device_ids [out] 输出的 device mask
 * @return true 成功, false 失败
 */
HalResult get_device_id_mask(int ctl_fd, NvHandle root, NvU32& out_device_ids) {
    NV0000_CTRL_GPU_GET_DEVICE_IDS_PARAMS p = {0};
    
    // 调用 rm_control 并在内部处理了错误打印
    HalResult status = rm_control(ctl_fd, NV0000_CTRL_CMD_GPU_GET_DEVICE_IDS, root, root, &p, sizeof(p));
    
    if (status != HalResult::SUCCESS) {
        // rm_control 已经打印了 error，这里只需要返回 false
        return HalResult::ERR_IOCTL_FAILED;
    }

    out_device_ids = p.deviceIds;
    LOG_INFO("GPU Device IDs mask retrieved: 0x{:x}", p.deviceIds);
    
    return HalResult::SUCCESS;
}

/**
 * @brief Retrieve the GPU UUID (GID) from the driver.
 * * @param fd_ctl        [in] Control file descriptor.
 * @param root          [in] Root handle.
 * @param subdevice     [in] Subdevice handle (The specific GPU).
 * @param out_gpu_uuid  [out] Buffer to store the 16-byte UUID. Must be non-null.
 * @return HalResult     SUCCESS or specific error code.
 */
HalResult get_gpu_uuid(int fd_ctl, NvHandle root, NvHandle subdevice, 
                      unsigned char* out_gpu_uuid) 
{
    // 1. 安全检查：输出指针不能为空
    if (!out_gpu_uuid) {
        LOG_ERROR("get_gpu_uuid failed: output buffer is NULL");
        return HalResult::ERR_INVALID_PARAM;
    }

    NV2080_CTRL_GPU_GET_GID_INFO_PARAMS p = {0};
    p.flags = NV2080_GPU_CMD_GPU_GET_GID_FLAGS_FORMAT_BINARY;
    p.length = 16; // UUID 标准长度为 16 字节

    // 2. 调用 rm_control 查询 UUID
    HalResult status = rm_control(fd_ctl, 
                                 NV2080_CTRL_CMD_GPU_GET_GID_INFO, 
                                 root, 
                                 subdevice, 
                                 &p, 
                                 sizeof(p));

    if (status != HalResult::SUCCESS) {
        LOG_ERROR("Failed to query GPU UUID. rm_control returned status: %d", (int)status);
        return status;
    }

    // 3. 复制数据
    std::memcpy(out_gpu_uuid, p.data, 16);

    // 4. (可选) Debug 日志：将 UUID 格式化为字符串打印，方便核对
    // UUID 格式通常为: GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
    // 这里简单打印前几个字节用于确认
    LOG_DEBUG("Got GPU UUID: %02x%02x%02x%02x-%02x%02x...", 
              p.data[0], p.data[1], p.data[2], p.data[3], p.data[4], p.data[5]);

    return HalResult::SUCCESS;
}

// ==========================================
// 2. Object Allocation
// ==========================================

void set_videomem_params(NV_MEMORY_ALLOCATION_PARAMS* p, NvHandle root,
                         NvU64 size, NvU64 page_size) 
{
    p->owner = root;
    p->type = NVOS32_TYPE_DMA;
    // Persistent VIDMEM makes large long-running training workloads hit RM
    // allocation failures well before native cudaMalloc. Use forced alignment
    // only here so RM can manage residency/placement more like the native path.
    p->flags = NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE;
    p->width = 0;
    p->height = 0;
    p->pitch = 0;
    p->attr = DRF_DEF(OS32, _ATTR, _LOCATION, _VIDMEM) |
              DRF_DEF(OS32, _ATTR, _COHERENCY, _UNCACHED);
    p->attr2 = 0;
    p->format = 0;
    p->comprCovg = 0;
    p->zcullCovg = 0;
    p->rangeLo = 0;
    p->rangeHi = 0;
    p->size = size;
    p->alignment = page_size;
    p->offset = 0;
    p->limit = 0;
    p->address = 0, p->ctagOffset = 0;
    p->hVASpace = 0;
    p->internalflags = 0;
    p->tag = 0;
    p->numaNode = 0;
}

/**
 * @brief Allocates an NVIDIA object (Refactored)
 */
HalResult alloc_object(int fd_ctl, NvV32 hClass, NvHandle root,
                             NvHandle parent, NvHandle objnew, void* params,
                             NvHandle* out_handle) 
{
    if (!out_handle) return HalResult::ERR_INVALID_PARAM;

    NVOS64_PARAMETERS p = {0};
    p.hRoot = root;
    p.hObjectParent = parent;
    p.hObjectNew = objnew;
    p.hClass = hClass;
    p.pAllocParms = (NvP64)params;
    
    int ret = ioctl(fd_ctl, __NV_IOWR(NV_ESC_RM_ALLOC, p), &p);
    
    if (ret != 0) {
        LOG_ERROR("ioctl(RM_ALLOC) failed. Class=0x%x, errno=%d", hClass, errno);
        return HalResult::ERR_IOCTL_FAILED;
    }

    if (p.status != 0) {
        LOG_ERROR("RM Alloc failed. Class=0x%x, Status=0x%x", hClass, p.status);
        return HalResult::ERR_NV_RM_ERROR;
    }

    *out_handle = p.hObjectNew;
    return HalResult::SUCCESS;
}

HalResult free_object(int fd_ctl, NvHandle root, NvHandle parent, NvHandle object) {
    NVOS00_PARAMETERS p = {0};
    p.hRoot = root;
    p.hObjectParent = parent;
    p.hObjectOld = object;

    int ret = ioctl(fd_ctl, __NV_IOWR(NV_ESC_RM_FREE, p), &p);
    if (ret != 0) {
        LOG_ERROR("ioctl(RM_FREE) failed. errno=%d", errno);
        return HalResult::ERR_IOCTL_FAILED;
    }
    if (p.status != 0) {
        LOG_ERROR("RM Free failed. Status=0x%x", p.status);
        return HalResult::ERR_NV_RM_ERROR;
    }
    return HalResult::SUCCESS;
}

HalResult alloc_video_mem(int fd_ctl, NvHandle root, NvHandle objparent,
                         NvHandle objnew, NvU64 size, NvU64 page_size,
                         NvHandle* out_handle) 
{
    NvV32 hClass = NV01_MEMORY_LOCAL_USER;
    NV_MEMORY_ALLOCATION_PARAMS params = {0};
    set_videomem_params(&params, root, size, page_size);

    HalResult hr = alloc_object(fd_ctl, hClass, root, objparent, objnew, &params, out_handle);
    if (hr == HalResult::SUCCESS) {
        return hr;
    }

    LOG_WARN("alloc_video_mem local failed size=%llu page=%llu; retrying with system memory",
             static_cast<unsigned long long>(size),
             static_cast<unsigned long long>(page_size));

    // Fallback to system memory class when local-user class is unsupported.
    hClass = NV01_MEMORY_SYSTEM;
    params.attr = DRF_DEF(OS32, _ATTR, _LOCATION, _PCI) |
                  DRF_DEF(OS32, _ATTR, _COHERENCY, _UNCACHED);
    params.flags = NVOS32_ALLOC_FLAGS_ALIGNMENT_FORCE;
    hr = alloc_object(fd_ctl, hClass, root, objparent, objnew, &params, out_handle);
    if (hr == HalResult::SUCCESS) {
        LOG_WARN("alloc_video_mem system fallback succeeded size=%llu page=%llu",
                 static_cast<unsigned long long>(size),
                 static_cast<unsigned long long>(page_size));
    } else {
        LOG_ERROR("alloc_video_mem fallback failed size=%llu page=%llu",
                  static_cast<unsigned long long>(size),
                  static_cast<unsigned long long>(page_size));
    }
    return hr;
}



// ==========================================
// 3. UVM IOCTL Wrappers
// ==========================================
namespace {

// UVM cleanup on an already-cleared range is expected in retry/teardown paths.
inline bool IsBenignCleanupRmStatus(NvU32 rm_status) {
    // Observed as "not mapped / not found" in UVM cleanup paths.
    return rm_status == 0x1e;
}

}  // namespace

HalResult reserve_va_addr(int fd_uvm, NvU64 local_ptr, NvU64 length) {
    UVM_CREATE_EXTERNAL_RANGE_PARAMS p = {0};
    p.base = local_ptr;
    p.length = length;
    
    int ret = ioctl(fd_uvm, UVM_CREATE_EXTERNAL_RANGE, &p);
    
    if (ret != 0) {
        LOG_ERROR("create_external_range ioctl failed: %d", errno);
        return HalResult::ERR_IOCTL_FAILED;
    }
    if (p.rmStatus != 0) {
        if (p.rmStatus == 0x68) {
            LOG_DEBUG("create_external_range: address already in use (rmStatus=0x68)");
            return HalResult::ERR_UVM_ADDR_IN_USE;
        }
        LOG_ERROR("create_external_range rmStatus failed: 0x%x", p.rmStatus);
        return HalResult::ERR_NV_RM_ERROR;
    }
    return HalResult::SUCCESS;
}

HalResult free_va_range(int fd_uvm, NvU64 local_ptr, NvU64 length) {
    UVM_FREE_PARAMS p = {0};
    p.base = local_ptr;
    p.length = length;
    
    int ret = ioctl(fd_uvm, UVM_FREE, &p);
    
    if (ret != 0) {
        LOG_ERROR("free_va_range ioctl failed: %d", errno);
        return HalResult::ERR_IOCTL_FAILED;
    }
    if (p.rmStatus != 0) {
        if (IsBenignCleanupRmStatus(p.rmStatus)) {
            LOG_WARN("free_va_range: benign cleanup miss (rmStatus=0x%x), treat as success",
                     p.rmStatus);
            return HalResult::SUCCESS;
        }
        LOG_ERROR("free_va_range rmStatus failed: 0x%x", p.rmStatus);
        return HalResult::ERR_NV_RM_ERROR;
    }
    return HalResult::SUCCESS;
}

HalResult unmap_va_range(int fd_uvm, NvU64 local_ptr, NvU64 length, CUuuid uuid) {
    UVM_UNMAP_EXTERNAL_PARAMS p = {0};
    p.base = local_ptr;
    p.length = length;
    memcpy(&p.gpuUuid, (char*)uuid.bytes, 0x10);
    
    int ret = ioctl(fd_uvm, UVM_UNMAP_EXTERNAL, &p);
    
    if (ret != 0) {
        LOG_ERROR("unmap_va_range ioctl failed: %d", errno);
        return HalResult::ERR_IOCTL_FAILED;
    }
    if (p.rmStatus != 0) {
        if (IsBenignCleanupRmStatus(p.rmStatus)) {
            LOG_WARN("unmap_va_range: benign cleanup miss (rmStatus=0x%x), treat as success",
                     p.rmStatus);
            return HalResult::SUCCESS;
        }
        LOG_ERROR("unmap_va_range rmStatus failed: 0x%x", p.rmStatus);
        return HalResult::ERR_NV_RM_ERROR;
    }
    return HalResult::SUCCESS;
}


// create page table for va range
HalResult create_pgt_for_va(int fd_uvm, int fd_ctl, CUuuid uuid,
                             NvHandle root, NvU64 gpuAttributesCount, 
                             NvU64 v_addr, NvU64 length, NvU64 offset, 
                             NvU64 pgt_ptr, NvS32* out_pgt_aperture, 
                             NvU32 pgt_num, NvU32 page_size) 
{
    UVM_CREATE_PT_FOR_VA_RANGE_PARAMS p = {0};
    p.base = v_addr;
    p.length = length;
    p.offset = offset;
    p.page_size = page_size;
    p.pgt_num = pgt_num;
    p.rmCtrlFd = fd_ctl;
    p.hClient = root;
    p.gpuAttributesCount = gpuAttributesCount;

    if (p.offset != 0) {
        LOG_DEBUG("create_pgt_for_va: using non-zero offset=%llu", p.offset);
    }
    
    // 假设目前只支持单 GPU
    if (p.gpuAttributesCount != 1) {
        LOG_ERROR("create_pgt_for_va: Only support gpuAttributesCount == 1");
        return HalResult::ERR_INVALID_PARAM;
    }

    for (size_t i = 0; i < p.gpuAttributesCount; i++) {
        p.pgt_addr_ptr[i] = pgt_ptr;
        memcpy(&p.perGpuAttributes[i].gpuUuid, (char*)uuid.bytes, 0x10);
        p.perGpuAttributes[i].gpuMappingType = 1;
    }

    int ret = ioctl(fd_uvm, UVM_CREATE_PT_FOR_VA_RANGE, &p);
    
    if (ret != 0) {
        LOG_ERROR("create_pgt_for_va ioctl failed: %d", errno);
        return HalResult::ERR_IOCTL_FAILED;
    }
    if (p.rmStatus != 0) {
        LOG_ERROR("create_pgt_for_va rmStatus failed: 0x%x", p.rmStatus);
        return HalResult::ERR_NV_RM_ERROR;
    }

    if (out_pgt_aperture) {
        *out_pgt_aperture = p.pgt_aperture;
    }
    return HalResult::SUCCESS;
}

HalResult make_pte_for_pa(int fd_uvm, int fd_ctl, CUuuid uuid,
                     NvHandle root, NvU64 gpuAttributesCount,
                     NvHandle mem, NvU64 alloc_size, NvU64 page_size,
                     NvU64 u_pte_buf, NvU64 buf_size, NvU32* out_pte_size)
{
    if (alloc_size % page_size != 0) {
        LOG_ERROR("make_pte_for_pa: alloc_size (%llu) not aligned to page_size (%llu)", 
                  alloc_size, page_size);
        return HalResult::ERR_INVALID_PARAM;
    }

    if (gpuAttributesCount != 1) {
        return HalResult::ERR_INVALID_PARAM;
    }

    UVM_MAKE_PTE_FOR_PA_V2_PARAMS p = {0};
    p.version = PAGEMOLD_IOCTL_V2_VERSION;
    p.flags = 0;
    p.hMemory = mem;
    p.alloc_size = alloc_size;
    p.page_size = page_size;
    p.hClient = root;
    p.u_pte_buf = (NvU64)u_pte_buf;
    p.buf_size = buf_size;
    p.gpuAttributesCount = gpuAttributesCount;
    p.rmCtrlFd = fd_ctl;
    for (size_t i = 0; i < gpuAttributesCount; i++) {
        memcpy(&p.perGpuAttributes[i].gpuUuid, (char*)uuid.bytes, 0x10);
        p.perGpuAttributes[i].gpuMappingType = 1;
    }

    int ret = ioctl(fd_uvm, UVM_MAKE_PTE_FOR_PA_V2, &p);
    if (ret != 0) {
        LOG_ERROR("make_pte_for_pa v2 ioctl failed: %d", errno);
        return HalResult::ERR_IOCTL_FAILED;
    }
    if (p.rmStatus != 0) {
        LOG_ERROR("make_pte_for_pa v2 rmStatus failed: 0x%x", p.rmStatus);
        return HalResult::ERR_NV_RM_ERROR;
    }
    if (out_pte_size != nullptr) {
        *out_pte_size = p.pte_size;
    }
    LOG_DEBUG("make_pte_for_pa path=v2");
    return HalResult::SUCCESS;
}

HalResult get_contig_run_of_handle(int fd_uvm, int fd_ctl, CUuuid uuid,
                                   NvHandle root, NvHandle mem, NvU64 alloc_size,
                                   NvU64 page_size, NvU64* out_base_pfn,
                                   NvU64* out_page_count, NvU32* out_pte_size,
                                   NvU64 out_first_qwords[2],
                                   NvU64 out_stride_qwords[2])
{
    if (alloc_size == 0 || page_size == 0 || (alloc_size % page_size) != 0 ||
        out_base_pfn == nullptr || out_page_count == nullptr ||
        out_pte_size == nullptr || out_first_qwords == nullptr ||
        out_stride_qwords == nullptr) {
        return HalResult::ERR_INVALID_PARAM;
    }

    UVM_PAGEMOLD_QUERY_CONTIG_RUN_V2_PARAMS p = {0};
    p.version = PAGEMOLD_IOCTL_V2_VERSION;
    p.flags = 0;
    p.hMemory = mem;
    p.alloc_size = alloc_size;
    p.page_size = page_size;
    p.gpuAttributesCount = 1;
    p.rmCtrlFd = fd_ctl;
    p.hClient = root;
    std::memcpy(&p.perGpuAttributes[0].gpuUuid, uuid.bytes, sizeof(uuid.bytes));
    p.perGpuAttributes[0].gpuMappingType = UVM_GPU_MAPPING_TYPE_READ_WRITE;
    p.perGpuAttributes[0].gpuCachingType = 0;
    p.perGpuAttributes[0].gpuFormatType = 0;
    p.perGpuAttributes[0].gpuElementBits = 0;
    p.perGpuAttributes[0].gpuCompressionType = 0;

    int ret = ioctl(fd_uvm, UVM_PAGEMOLD_QUERY_CONTIG_RUN_V2, &p);
    if (ret != 0) {
        LOG_ERROR("query_contig_run ioctl failed: %d", errno);
        return HalResult::ERR_IOCTL_FAILED;
    }
    if (p.rmStatus != 0) {
        if (p.rmStatus == NV_ERR_NOT_SUPPORTED)
            return HalResult::ERR_NOT_IMPLEMENTED;
        LOG_ERROR("query_contig_run rmStatus failed: 0x%x", p.rmStatus);
        return HalResult::ERR_NV_RM_ERROR;
    }
    if (p.contig == 0 || p.page_count == 0 || p.base_phys_addr == 0)
        return HalResult::ERR_NOT_IMPLEMENTED;

    *out_base_pfn = p.base_phys_addr / page_size;
    *out_page_count = p.page_count;
    *out_pte_size = p.pte_size;
    out_first_qwords[0] = p.first_qwords[0];
    out_first_qwords[1] = p.first_qwords[1];
    out_stride_qwords[0] = p.stride_qwords[0];
    out_stride_qwords[1] = p.stride_qwords[1];
    return HalResult::SUCCESS;
}

HalResult get_cross_sem(int fd_uvm, CUuuid uuid, NvU64 gpuAttributesCount,
                        NvU64 user_va,
                        NvU64* out_sem_uvm_va, NvU64* out_sem_user_va,
                        NvU64* out_queued_value)
{
    if (gpuAttributesCount != 1 || out_sem_uvm_va == nullptr ||
        out_sem_user_va == nullptr || out_queued_value == nullptr)
        return HalResult::ERR_INVALID_PARAM;

    UVM_PAGEMOLD_GET_CROSS_SEM_PARAMS p = {0};
    p.version = PAGEMOLD_IOCTL_V2_VERSION;
    p.flags = 0;
    p.gpuAttributesCount = gpuAttributesCount;
    p.user_va = user_va;
    // Pass the reserved user VA so the kernel can bind the semaphore to that address.
    std::memcpy(&p.perGpuAttributes[0].gpuUuid, uuid.bytes, sizeof(uuid.bytes));
    p.perGpuAttributes[0].gpuMappingType = UVM_GPU_MAPPING_TYPE_READ_WRITE;
    p.perGpuAttributes[0].gpuCachingType = 0;
    p.perGpuAttributes[0].gpuFormatType = 0;
    p.perGpuAttributes[0].gpuElementBits = 0;
    p.perGpuAttributes[0].gpuCompressionType = 0;

    int ret = ioctl(fd_uvm, UVM_PAGEMOLD_GET_CROSS_SEM, &p);
    if (ret != 0) {
        LOG_ERROR("get_cross_sem ioctl failed: %d", errno);
        return HalResult::ERR_IOCTL_FAILED;
    }
    if (p.rmStatus != 0) {
        LOG_ERROR("get_cross_sem rmStatus failed: 0x%x", p.rmStatus);
        return HalResult::ERR_NV_RM_ERROR;
    }

    *out_sem_uvm_va = p.sem_gpu_va;
    *out_sem_user_va = p.sem_user_va;
    *out_queued_value = p.queued_value;
    return HalResult::SUCCESS;
}

HalResult test_cross_sem(int fd_uvm, CUuuid uuid, NvU64 gpuAttributesCount,
                         NvU64 sem_gpu_va, NvU64 sem_wait_value)
{
    if (gpuAttributesCount != 1)
        return HalResult::ERR_INVALID_PARAM;

    UVM_PAGEMOLD_TEST_CROSS_SEM_PARAMS p = {0};
    p.gpuAttributesCount = gpuAttributesCount;
    p.sem_gpu_va = sem_gpu_va;
    p.sem_wait_value = sem_wait_value;
    std::memcpy(&p.perGpuAttributes[0].gpuUuid, uuid.bytes, sizeof(uuid.bytes));
    p.perGpuAttributes[0].gpuMappingType = UVM_GPU_MAPPING_TYPE_READ_WRITE;
    p.perGpuAttributes[0].gpuCachingType = 0;
    p.perGpuAttributes[0].gpuFormatType = 0;
    p.perGpuAttributes[0].gpuElementBits = 0;
    p.perGpuAttributes[0].gpuCompressionType = 0;

    int ret = ioctl(fd_uvm, UVM_PAGEMOLD_TEST_CROSS_SEM, &p);
    if (ret != 0) {
        LOG_ERROR("test_cross_sem ioctl failed: %d", errno);
        return HalResult::ERR_IOCTL_FAILED;
    }
    if (p.rmStatus != 0) {
        LOG_ERROR("test_cross_sem rmStatus failed: 0x%x", p.rmStatus);
        return HalResult::ERR_NV_RM_ERROR;
    }
    return HalResult::SUCCESS;
}


/**
 * @brief Map an external allocation (physical memory) to a virtual address range.
 * * @param fd_uvm      UVM device file descriptor.
 * @param fd_ctl      Control device file descriptor.
 * @param base_va     [Refactored] Renamed from local_ptr for clarity (Virtual Address).
 * @param length      [Refactored] Changed from NvU32 to NvU64 to support >4GB.
 * @param root        Client root handle.
 * @param mem         Memory handle to map.
 * @param uuid        [Refactored] Passed by const reference.
 * @return HalResult 
 */
HalResult map_handle_to_va(int fd_uvm, int fd_ctl, NvU64 base_va, NvU64 length,
                        NvHandle root, NvHandle mem, const CUuuid& uuid) 
{
    // 0. 防御性检查
    if (length == 0) {
        LOG_WARN("map_external_range called with length 0, ignoring.");
        return HalResult::SUCCESS;
    }

    UVM_MAP_EXTERNAL_ALLOCATION_PARAMS p = {0};
    p.base = base_va;
    p.length = length;
    p.rmCtrlFd = fd_ctl;
    p.hClient = root;
    p.hMemory = mem;
    p.gpuAttributesCount = 1;
    
    // 1. 使用 const ref，直接取地址
    // 注意：memcpy 是安全的，但这里建议明确意图
    std::memcpy(&p.perGpuAttributes[0].gpuUuid, uuid.bytes, sizeof(uuid.bytes));
    
    // 2. 消除 Magic Number
    p.perGpuAttributes[0].gpuMappingType = UVM_GPU_MAPPING_TYPE_READ_WRITE;

    int ret = ioctl(fd_uvm, UVM_MAP_EXTERNAL_ALLOCATION, &p);
    
    // 3. 增强的错误日志 (包含上下文)
    if (ret != 0) {
        LOG_ERROR("map_external_range ioctl failed! errno=%d (%s). "
                  "Context: VA=0x%llx, Len=%llu, MemHandle=0x%x", 
                  errno, strerror(errno), base_va, length, mem);
        return HalResult::ERR_IOCTL_FAILED;
    }

    if (p.rmStatus != 0) {
        LOG_ERROR("map_external_range RM failed! Status=0x%x. "
                  "Context: VA=0x%llx, Len=%llu", 
                  p.rmStatus, base_va, length);
        return HalResult::ERR_NV_RM_ERROR;
    }

    // (可选) 成功时打印 Debug 日志，方便追踪页表构建过程
    LOG_DEBUG("Mapped External: VA=0x%llx -> Mem=0x%x, Len=%llu", base_va, mem, length);

    return HalResult::SUCCESS;
}
// Export the page table to user space.
HalResult expose_usr_pgt(int fd_uvm, int fd_ctl, CUuuid uuid, 
                            NvHandle root, NvHandle mem, NvU64 gpuAttributesCount,
                            NvU64 local_ptr, NvU64 length, NvU32 offset, 
                            NvU64 pgt_ptr, NvS32 pgt_aperture,
                            NvU32 pgt_num)
{
    if (gpuAttributesCount != 1) {
        LOG_ERROR("expose_usr_pgt: Invalid GPU count %llu", gpuAttributesCount);
        return HalResult::ERR_INVALID_PARAM;
    }

    UVM_CREATE_USERMODE_PAGETABLE_V2_PARAMS p = {0};
    p.version = PAGEMOLD_IOCTL_V2_VERSION;
    p.flags = 0;
    p.base = (NvU64)local_ptr;
    p.length = length;
    p.offset = offset;
    p.rmCtrlFd = fd_ctl;
    p.hClient = root;
    p.hMemory = mem;
    p.gpuAttributesCount = gpuAttributesCount;
    p.pgt_num = pgt_num;
    for (size_t i = 0; i < gpuAttributesCount; i++) {
        memcpy(&p.perGpuAttributes[i].gpuUuid, (char*)uuid.bytes, 0x10);
        p.perGpuAttributes[i].gpuMappingType = 1;
        p.pgt_addr_ptr[i] = pgt_ptr;
        p.pgt_aperture = pgt_aperture;
    }

    int ret = ioctl(fd_uvm, UVM_CREATE_USERMODE_PAGETABLE_V2, &p);
    if (ret != 0) {
        LOG_ERROR("create_user_page_table v2 ioctl failed: %d", errno);
        return HalResult::ERR_IOCTL_FAILED;
    }
    if (p.rmStatus != 0) {
        LOG_ERROR("create_user_page_table v2 rmStatus failed: 0x%x", p.rmStatus);
        return HalResult::ERR_NV_RM_ERROR;
    }
    LOG_DEBUG("create_user_page_table path=v2");
    return HalResult::SUCCESS;
}

// Used for copy PFN 
HalResult get_pfn_of_handle(int fd_uvm, int fd_ctl, CUuuid uuid,
                            NvHandle root, NvU64 gpuAttributesCount,
                            NvHandle mem, NvU64 alloc_size, NvU64 page_size,
                            NvU64 u_pfn_buf, NvU64 buf_size,
                            NvU32* out_pte_size, NvU32* out_page_shift,
                            NvU64* out_pte_flags)
{
    if (alloc_size % page_size != 0) {
        LOG_ERROR("get_pfn_of_handle: alloc_size (%llu) not aligned to page_size (%llu)",
                  alloc_size, page_size);
        return HalResult::ERR_INVALID_PARAM;
    }
    if (gpuAttributesCount != 1) {
        return HalResult::ERR_INVALID_PARAM;
    }

    UVM_PAGEMOLD_QUERY_PFN_V2_PARAMS p = {0};
    p.version = PAGEMOLD_IOCTL_V2_VERSION;
    p.flags = 0;
    p.hMemory = mem;
    p.alloc_size = alloc_size;
    p.page_size = page_size;
    p.hClient = root;
    p.u_pfn_buf = u_pfn_buf;
    p.buf_size = buf_size;
    p.gpuAttributesCount = gpuAttributesCount;
    p.rmCtrlFd = fd_ctl;
    for (size_t i = 0; i < gpuAttributesCount; i++) {
        memcpy(&p.perGpuAttributes[i].gpuUuid, (char*)uuid.bytes, 0x10);
        p.perGpuAttributes[i].gpuMappingType = 1;
    }

    int ret = ioctl(fd_uvm, UVM_PAGEMOLD_QUERY_PFN_V2, &p);
    if (ret != 0) {
        LOG_ERROR("get_pfn_of_handle ioctl failed: %d", errno);
        return HalResult::ERR_IOCTL_FAILED;
    }
    if (p.rmStatus != 0) {
        LOG_ERROR("get_pfn_of_handle rmStatus failed: 0x%x", p.rmStatus);
        return HalResult::ERR_NV_RM_ERROR;
    }
    if (out_pte_size != nullptr)
        *out_pte_size = p.pte_size;
    if (out_page_shift != nullptr)
        *out_page_shift = p.page_shift;
    if (out_pte_flags != nullptr)
        *out_pte_flags = p.pte_flags;
    LOG_DEBUG("get_pfn_of_handle path=v2 pte_size=%u page_shift=%u pte_flags=0x%llx",
              p.pte_size, p.page_shift, (unsigned long long)p.pte_flags);
    return HalResult::SUCCESS;
}

HalResult tlb_flush(int fd_uvm, CUuuid uuid, NvU64 gpuAttributesCount, 
               NvU64 base, NvU64 length, NvU64 offset, 
               NvU64 page_size)
{
    UVM_TLB_INVALIDATE_PARAMS p = {0};
    p.base = base;
    p.length = length;
    p.offset = offset;
    p.page_size = page_size;
    p.gpuAttributesCount = gpuAttributesCount;

    if (gpuAttributesCount != 1) return HalResult::ERR_INVALID_PARAM;

    for (size_t i = 0; i < gpuAttributesCount; i++) {
        memcpy(&p.perGpuAttributes[i].gpuUuid, (char*)uuid.bytes, 0x10);
        p.perGpuAttributes[i].gpuMappingType = 1;
    }

    int ret = ioctl(fd_uvm, UVM_TLB_INVALIDATE, &p);
    
    if (ret != 0) {
        LOG_ERROR("tlb_flush ioctl failed: %d", errno);
        return HalResult::ERR_IOCTL_FAILED;
    }
    if (p.rmStatus != 0) {
        LOG_ERROR("tlb_flush rmStatus failed: 0x%x", p.rmStatus);
        return HalResult::ERR_NV_RM_ERROR;
    }
    return HalResult::SUCCESS;
}

HalResult tlb_flush_v2(int fd_uvm, CUuuid uuid, NvU64 gpuAttributesCount,
                       NvU64 base, NvU64 length, NvU64 offset, NvU64 page_size,
                       NvU64 sem_gpu_va, NvU64 sem_wait_value)
{
    UVM_TLB_INVALIDATE_V2_PARAMS p = {0};
    p.base = base;
    p.length = length;
    p.offset = offset;
    p.page_size = page_size;
    p.gpuAttributesCount = gpuAttributesCount;
    p.sem_gpu_va = sem_gpu_va;
    p.sem_wait_value = sem_wait_value;

    if (gpuAttributesCount != 1)
        return HalResult::ERR_INVALID_PARAM;

    for (size_t i = 0; i < gpuAttributesCount; i++) {
        std::memcpy(&p.perGpuAttributes[i].gpuUuid, uuid.bytes, sizeof(uuid.bytes));
        p.perGpuAttributes[i].gpuMappingType = UVM_GPU_MAPPING_TYPE_READ_WRITE;
    }

    int ret = ioctl(fd_uvm, UVM_TLB_INVALIDATE_V2, &p);
    if (ret != 0) {
        LOG_ERROR("tlb_flush_v2 ioctl failed: %d", errno);
        return HalResult::ERR_IOCTL_FAILED;
    }
    if (p.rmStatus != 0) {
        LOG_ERROR("tlb_flush_v2 rmStatus failed: 0x%x", p.rmStatus);
        return HalResult::ERR_NV_RM_ERROR;
    }
    return HalResult::SUCCESS;
}

HalResult pagemold_copy_h2d(int fd_uvm, int fd_ctl, CUuuid uuid,
                            NvHandle root, NvHandle mem, NvU64 mem_offset,
                            const void* user_buffer, NvU64 size)
{
    if (user_buffer == nullptr || size == 0) {
        return HalResult::ERR_INVALID_PARAM;
    }

    UVM_PAGEMOLD_COPY_H2D_V2_PARAMS p = {0};
    p.version = PAGEMOLD_IOCTL_V2_VERSION;
    p.flags = 0;
    p.hMemory = mem;
    p.memOffset = mem_offset;
    p.size = size;
    p.userBuffer = reinterpret_cast<NvU64>(user_buffer);
    p.gpuAttributesCount = 1;
    p.rmCtrlFd = fd_ctl;
    p.hClient = root;
    std::memcpy(&p.perGpuAttributes[0].gpuUuid, uuid.bytes, sizeof(uuid.bytes));
    p.perGpuAttributes[0].gpuMappingType = UVM_GPU_MAPPING_TYPE_READ_WRITE;
    p.perGpuAttributes[0].gpuCachingType = 0;
    p.perGpuAttributes[0].gpuFormatType = 0;
    p.perGpuAttributes[0].gpuElementBits = 0;
    p.perGpuAttributes[0].gpuCompressionType = 0;

    int ret = ioctl(fd_uvm, UVM_PAGEMOLD_COPY_H2D_V2, &p);
    if (ret != 0) {
        LOG_ERROR("pagemold_copy_h2d ioctl failed: %d", errno);
        return HalResult::ERR_IOCTL_FAILED;
    }
    if (p.rmStatus != 0) {
        LOG_ERROR("pagemold_copy_h2d rmStatus failed: 0x%x", p.rmStatus);
        return HalResult::ERR_NV_RM_ERROR;
    }
    return HalResult::SUCCESS;
}

HalResult pagemold_copy_d2h(int fd_uvm, int fd_ctl, CUuuid uuid,
                            NvHandle root, NvHandle mem, NvU64 mem_offset,
                            void* user_buffer, NvU64 size)
{
    if (user_buffer == nullptr || size == 0) {
        return HalResult::ERR_INVALID_PARAM;
    }

    UVM_PAGEMOLD_COPY_D2H_V2_PARAMS p = {0};
    p.version = PAGEMOLD_IOCTL_V2_VERSION;
    p.flags = 0;
    p.hMemory = mem;
    p.memOffset = mem_offset;
    p.size = size;
    p.userBuffer = reinterpret_cast<NvU64>(user_buffer);
    p.gpuAttributesCount = 1;
    p.rmCtrlFd = fd_ctl;
    p.hClient = root;
    std::memcpy(&p.perGpuAttributes[0].gpuUuid, uuid.bytes, sizeof(uuid.bytes));
    p.perGpuAttributes[0].gpuMappingType = UVM_GPU_MAPPING_TYPE_READ_WRITE;
    p.perGpuAttributes[0].gpuCachingType = 0;
    p.perGpuAttributes[0].gpuFormatType = 0;
    p.perGpuAttributes[0].gpuElementBits = 0;
    p.perGpuAttributes[0].gpuCompressionType = 0;

    int ret = ioctl(fd_uvm, UVM_PAGEMOLD_COPY_D2H_V2, &p);
    if (ret != 0) {
        LOG_ERROR("pagemold_copy_d2h ioctl failed: %d", errno);
        return HalResult::ERR_IOCTL_FAILED;
    }
    if (p.rmStatus != 0) {
        LOG_ERROR("pagemold_copy_d2h rmStatus failed: 0x%x", p.rmStatus);
        return HalResult::ERR_NV_RM_ERROR;
    }
    return HalResult::SUCCESS;
}


} // namespace hal
} // namespace nvidia
} // namespace pagemold
} // namespace moonbright
