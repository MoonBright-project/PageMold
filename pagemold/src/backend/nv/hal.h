#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "cuda.h"
#include "hal_nv_util.h"

namespace moonbright {
namespace pagemold {
namespace nvidia {
namespace hal {

enum class HalResult {
    SUCCESS = 0,
    ERR_IOCTL_FAILED,
    ERR_NV_RM_ERROR,
    ERR_INVALID_PARAM,
    ERR_FILE_NOT_FOUND,
    ERR_UVM_ADDR_IN_USE,
    ERR_NOT_IMPLEMENTED
};

HalResult get_fd_by_filename(int pid, const std::string& target_filename, int* out_fd);
HalResult rm_control(int ctl_fd, NvU32 cmd, NvHandle client, NvHandle object,
                     void* params, NvU32 param_size);
HalResult get_root_handles(int ctl_fd, NvHandle& out_root, NvHandle& out_parent);
HalResult get_device_id_mask(int ctl_fd, NvHandle root, NvU32& out_device_ids);
HalResult get_gpu_uuid(int fd_ctl, NvHandle root, NvHandle subdevice,
                       unsigned char* out_gpu_uuid);

HalResult alloc_object(int fd_ctl, NvV32 hClass, NvHandle root, NvHandle parent,
                       NvHandle objnew, void* params, NvHandle* out_handle);
HalResult free_object(int fd_ctl, NvHandle root, NvHandle parent, NvHandle object);
HalResult alloc_video_mem(int fd_ctl, NvHandle root, NvHandle objparent,
                          NvHandle objnew, NvU64 size, NvU64 page_size,
                          NvHandle* out_handle);

HalResult reserve_va_addr(int fd_uvm, NvU64 local_ptr, NvU64 length);
HalResult free_va_range(int fd_uvm, NvU64 local_ptr, NvU64 length);
HalResult unmap_va_range(int fd_uvm, NvU64 local_ptr, NvU64 length, CUuuid uuid);

HalResult create_pgt_for_va(int fd_uvm, int fd_ctl, CUuuid uuid,
                            NvHandle root, NvU64 gpuAttributesCount,
                            NvU64 v_addr, NvU64 length, NvU64 offset,
                            NvU64 pgt_ptr, NvS32* out_pgt_aperture,
                            NvU32 pgt_num, NvU32 page_size);

HalResult make_pte_for_pa(int fd_uvm, int fd_ctl, CUuuid uuid,
                          NvHandle root, NvU64 gpuAttributesCount,
                          NvHandle mem, NvU64 alloc_size, NvU64 page_size,
                          NvU64 u_pte_buf, NvU64 buf_size, NvU32* out_pte_size);
HalResult get_contig_run_of_handle(int fd_uvm, int fd_ctl, CUuuid uuid,
                                   NvHandle root, NvHandle mem, NvU64 alloc_size,
                                   NvU64 page_size, NvU64* out_base_pfn,
                                   NvU64* out_page_count, NvU32* out_pte_size,
                                   NvU64 out_first_qwords[2],
                                   NvU64 out_stride_qwords[2]);
HalResult get_cross_sem(int fd_uvm, CUuuid uuid, NvU64 gpuAttributesCount,
                        NvU64 user_va,
                        NvU64* out_sem_uvm_va, NvU64* out_sem_user_va,
                        NvU64* out_queued_value);
HalResult test_cross_sem(int fd_uvm, CUuuid uuid, NvU64 gpuAttributesCount,
                         NvU64 sem_gpu_va, NvU64 sem_wait_value);

HalResult map_handle_to_va(int fd_uvm, int fd_ctl, NvU64 base_va, NvU64 length,
                           NvHandle root, NvHandle mem, const CUuuid& uuid);

HalResult expose_usr_pgt(int fd_uvm, int fd_ctl, CUuuid uuid,
                         NvHandle root, NvHandle mem, NvU64 gpuAttributesCount,
                         NvU64 v_addr, NvU64 length, NvU32 offset,
                         NvU64 pgt_ptr, NvS32 pgt_aperture, NvU32 pgt_num);

HalResult get_pfn_of_handle(int fd_uvm, int fd_ctl, CUuuid uuid,
                            NvHandle root, NvU64 gpuAttributesCount,
                            NvHandle mem, NvU64 alloc_size, NvU64 page_size,
                            NvU64 u_pfn_buf, NvU64 buf_size,
                            NvU32* out_pte_size, NvU32* out_page_shift,
                            NvU64* out_pte_flags);

HalResult tlb_flush(int fd_uvm, CUuuid uuid, NvU64 gpuAttributesCount,
                    NvU64 base, NvU64 length, NvU64 offset, NvU64 page_size);
HalResult tlb_flush_v2(int fd_uvm, CUuuid uuid, NvU64 gpuAttributesCount,
                       NvU64 base, NvU64 length, NvU64 offset, NvU64 page_size,
                       NvU64 sem_gpu_va, NvU64 sem_wait_value);

HalResult pagemold_copy_h2d(int fd_uvm, int fd_ctl, CUuuid uuid,
                            NvHandle root, NvHandle mem, NvU64 mem_offset,
                            const void* user_buffer, NvU64 size);
HalResult pagemold_copy_d2h(int fd_uvm, int fd_ctl, CUuuid uuid,
                            NvHandle root, NvHandle mem, NvU64 mem_offset,
                            void* user_buffer, NvU64 size);

}  // namespace hal
}  // namespace nvidia
}  // namespace pagemold
}  // namespace moonbright
