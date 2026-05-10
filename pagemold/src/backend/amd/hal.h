#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "backend/amd/uvm.h"
#include "umd_api.h"

namespace moonbright {
namespace pagemold {
namespace amd {
namespace hal {

using Handle = uint32_t;
using U64 = uint64_t;
using U32 = uint32_t;
using S32 = int32_t;

struct AmdUuid {
    unsigned char bytes[16];
};

enum class HalResult {
    SUCCESS = 0,
    ERR_IOCTL_FAILED,
    ERR_KMD_ERROR,
    ERR_INVALID_PARAM,
    ERR_NOT_IMPLEMENTED
};

// ----------------------------------------------------------------
// Cached gPGT (GPU Page Table) export state
// ----------------------------------------------------------------
struct GpgtState {
    void*    dev_ptr       = nullptr;   // device-visible pointer (GPU VA) to flat gPGT
    U64      map_size      = 0;         // flat gPGT total size in bytes
    U64      pd_addr       = 0;         // page directory GPU base address
    U64      gpu_offset    = 0;         // PD BO GPU VRAM offset (stable, pinned)
    U64      reserved_va   = 0;         // VA reserved from HIP for flat gPGT mapping
    size_t   reserved_size = 0;         // size of the HIP VA reservation
    U32      num_levels    = 0;         // page table depth (4 for GFX9)
    U32      num_leaves    = 0;         // number of leaf PTBs in flat gPGT
    U32      entries_per_leaf = 512;    // PTE entries per leaf PTB
    U64      leaf_coverage  = 0x200000; // VA bytes each leaf covers (2MB)
    U32      leaf_level    = 0;         // enum amdgpu_vm_level for exported leaves
    U32      pte_size      = 8;         // bytes per PTE
    bool     valid         = false;
    bool     is_flat       = false;     // true if using flat gPGT (vs raw PD BO)

    // Bootstrap state: leaf MC addresses from ioctl 0x59
    std::vector<uint64_t> leaf_phys_addrs;  // MC address of each leaf PTB
    U64      target_va_start = 0;       // target VA range start (aligned)
    U64      target_va_size  = 0;       // target VA range size (aligned)
};

// ----------------------------------------------------------------
// Per-process AMD backend state (singleton)
// ----------------------------------------------------------------
struct AmdBackendState {
    int      drm_fd        = -1;        // DRM render node fd (/dev/dri/renderD128)
    Handle   gem_handle    = 0;         // PD BO GEM handle
    GpgtState gpgt;                     // cached gPGT export
    bool     initialized   = false;
};

// Lifecycle for backend state
HalResult init_backend_state(AmdBackendState* state, const char* render_node = "/dev/dri/renderD128");
void      cleanup_backend_state(AmdBackendState* state);

// ----------------------------------------------------------------
// Original HAL function declarations
// ----------------------------------------------------------------
HalResult get_fd_by_filename(int pid, const std::string& target_filename, int* out_fd);
HalResult get_device_handles(int fd_ctl, Handle* out_root, Handle* out_parent);
HalResult get_gpu_uuid(int fd_ctl, Handle root, Handle subdevice, AmdUuid* out_uuid);

HalResult alloc_video_mem(int fd_ctl, Handle root, Handle objparent, Handle objnew,
                          U64 size, U64 page_size, Handle* out_handle);
HalResult free_object(int fd_ctl, Handle root, Handle parent, Handle object);

HalResult reserve_va_addr(int fd_uvm, U64 base, U64 length);
HalResult free_va_range(int fd_uvm, U64 base, U64 length);
HalResult unmap_va_range(int fd_uvm, U64 base, U64 length, const AmdUuid& uuid);

HalResult create_pgt_for_va(int fd_uvm, int fd_ctl, const AmdUuid& uuid, Handle root,
                            U64 gpuAttributesCount, U64 v_addr, U64 length, U64 offset,
                            U64 pgt_ptr, S32* out_pgt_aperture, uint32_t pgt_num,
                            uint32_t page_size);

HalResult make_pte_for_pa(int fd_uvm, int fd_ctl, const AmdUuid& uuid, Handle root,
                          U64 gpuAttributesCount, Handle mem, U64 alloc_size,
                          U64 page_size, U64 u_pte_buf, U64 buf_size);

struct PteTemplate {
    U64 addr = 0;
    U64 flags = 0;
    U64 first_qword = 0;
    U64 stride_qword = 0;
    U32 leaf_level = 0;
};

HalResult query_pte_template(int fd_ctl, Handle mem, U64 page_size, U32 leaf_level,
                             U32 map_flags, PteTemplate* out_template);

HalResult map_handle_to_va(int fd_uvm, int fd_ctl, U64 base_va, U64 length,
                           Handle root, Handle mem, const AmdUuid& uuid);

HalResult expose_usr_pgt(int fd_uvm, int fd_ctl, const AmdUuid& uuid, Handle root,
                         Handle mem, U64 gpuAttributesCount, U64 v_addr, U64 length,
                         U32 offset, U64 pgt_ptr, S32 pgt_aperture, U32 pgt_num);

HalResult tlb_flush(int fd_uvm, const AmdUuid& uuid, U64 gpuAttributesCount,
                    U64 base, U64 length, U64 offset, U64 page_size);

// Access singleton backend state (for umd.cc to get gPGT pointer etc.)
AmdBackendState* get_backend_state();

}  // namespace hal
}  // namespace amd
}  // namespace pagemold
}  // namespace moonbright
