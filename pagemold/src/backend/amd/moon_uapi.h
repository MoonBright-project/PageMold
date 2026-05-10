#pragma once

/*
 * Userspace cannot include the kernel tree's amdgpu_drm.h directly without also
 * pulling in kernel-only linux/ headers. Keep the baseline ABI from libdrm, and
 * centralize the PageMold-specific moon delta here so HAL code does not scatter
 * shadow definitions across multiple files.
 *
 * Source of truth:
 *   PageMold-ROCm-Backend/include/uapi/drm/amdgpu_drm.h
 * validated at configure time via PAGEMOLD_AMDGPU_UAPI_DIR.
 */

#include <libdrm/amdgpu_drm.h>

#ifndef AMDGPU_INFO_MOON_PD_BO
#define AMDGPU_INFO_MOON_PD_BO 0x58
#endif

#ifndef AMDGPU_INFO_MOON_COLLECT_LEAVES
#define AMDGPU_INFO_MOON_COLLECT_LEAVES 0x59
#endif

#ifndef AMDGPU_INFO_MOON_WRITE_PTES
#define AMDGPU_INFO_MOON_WRITE_PTES 0x5A
#endif

#ifndef AMDGPU_INFO_MOON_BOOTSTRAP_MAP
#define AMDGPU_INFO_MOON_BOOTSTRAP_MAP 0x5B
#endif

#ifndef AMDGPU_INFO_MOON_BOOTSTRAP_UNMAP
#define AMDGPU_INFO_MOON_BOOTSTRAP_UNMAP 0x5C
#endif

#ifndef AMDGPU_INFO_MOON_BO_ADDR
#define AMDGPU_INFO_MOON_BO_ADDR 0x5D
#endif

#ifndef AMDGPU_INFO_MOON_PTE_TEMPLATE
#define AMDGPU_INFO_MOON_PTE_TEMPLATE 0x5E
#endif

#ifndef AMDGPU_INFO_MOON_TLB_FLUSH
#define AMDGPU_INFO_MOON_TLB_FLUSH 0x5F
#endif

struct drm_amdgpu_info_moon_bootstrap {
    uint32_t num_leaves;
    uint32_t entries_per_leaf;
    uint64_t leaf_coverage_bytes;
    uint32_t leaf_level;
    uint32_t _pad;
};

struct drm_amdgpu_info_moon_pd_bo {
    uint32_t handle;
    uint32_t num_levels;
    uint32_t block_size;
    uint32_t fragment_size;
    uint32_t pte_size;
    uint32_t va_bits;
    uint64_t size;
    uint64_t gpu_offset;
    uint64_t pd_addr;
    uint64_t mmap_offset;
    uint64_t flags;
    uint64_t gpu_va;
};

struct drm_amdgpu_info_moon_collect_leaves {
    uint32_t num_leaves;
    uint32_t entries_per_leaf;
    uint64_t leaf_coverage_bytes;
    uint64_t va_start;
    uint64_t va_size;
};

struct drm_amdgpu_info_moon_bo_addr {
    uint32_t handle;
    uint32_t preferred_domains;
    uint32_t allowed_domains;
    uint32_t _pad;
    uint64_t size;
    uint64_t gpu_offset;
    uint64_t phys_addr;
    uint64_t mmap_offset;
    uint64_t flags;
};

struct drm_amdgpu_info_moon_pte_template {
    uint32_t handle;
    uint32_t leaf_level;
    uint32_t map_flags;
    uint32_t _pad;
    uint64_t page_size;
    uint64_t addr;
    uint64_t flags;
    uint64_t first_qword;
    uint64_t stride_qword;
};
