/*
 * hal.cc — AMD HAL (Hardware Abstraction Layer) implementation for PageMold.
 *
 * Implements all 12 HAL functions using DRM/KFD ioctls for AMDGPU.
 * Reuses MoonBright ROCm infrastructure where possible:
 *   - AMDGPU_INFO_MOON_PD_BO (0x58) ioctl for PD BO export
 *   - GFX9 page-table constants for PTE construction
 *   - DRM PRIME FD export/import for GPU-visible BO access
 *
 * Build requirement: -ldrm -ldrm_amdgpu, link against hip::device
 */

#include "backend/amd/hal.h"

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <hip/hip_runtime.h>

#include "backend/amd/moon_uapi.h"
#include "logger/logger.h"

// ---------------------------------------------------------------------------
// GFX9 PTE flag constants (matching moon_common.h / moon_pte_walk.h)
// ---------------------------------------------------------------------------
namespace {

constexpr uint64_t kPTEValid      = (1ULL <<  0);
constexpr uint64_t kPTESnooped    = (1ULL <<  2);
constexpr uint64_t kPTEReadable   = (1ULL <<  5);
constexpr uint64_t kPTEWritable   = (1ULL <<  6);
constexpr uint64_t kPTEPageAddrMask = 0x0000FFFFFFFFF000ULL;
constexpr uint64_t kLowGpgtVaCandidates[] = {
    0x0000000200000000ULL,  // 8GB
    0x0000000400000000ULL,  // 16GB
    0x0000000800000000ULL,  // 32GB
    0x0000000C00000000ULL,  // 48GB
};

// Singleton backend state (lazily initialized)
moonbright::pagemold::amd::hal::AmdBackendState g_amd_state;

bool reserve_preferred_hip_va(size_t size_bytes,
                              size_t alignment,
                              const uint64_t* candidates,
                              size_t num_candidates,
                              hipDeviceptr_t* out_va) {
    if (out_va == nullptr || candidates == nullptr || num_candidates == 0) {
        return false;
    }

    for (size_t i = 0; i < num_candidates; ++i) {
        void* ptr = reinterpret_cast<void*>(candidates[i]);
        hipError_t err = hipMemAddressReserve(&ptr, size_bytes, alignment, ptr, 0);
        if (err == hipSuccess && ptr != nullptr) {
            uint64_t reserved = reinterpret_cast<uint64_t>(ptr);
            if (reserved < (64ULL * 1024ULL * 1024ULL * 1024ULL)) {
                *out_va = reinterpret_cast<hipDeviceptr_t>(ptr);
                return true;
            }
            (void)hipMemAddressFree(ptr, size_bytes);
        }
    }

    return false;
}

bool query_bo_addr(int drm_fd, uint32_t handle,
                   drm_amdgpu_info_moon_bo_addr* out_info) {
    if (drm_fd < 0 || handle == 0 || out_info == nullptr) {
        return false;
    }

    drm_amdgpu_info_moon_bo_addr info = {};
    struct drm_amdgpu_info query = {};
    query.return_pointer = reinterpret_cast<uint64_t>(&info);
    query.return_size = sizeof(info);
    query.query = AMDGPU_INFO_MOON_BO_ADDR;
    query.mode_crtc.id = handle;
    query.mode_crtc._pad = 0;

    if (ioctl(drm_fd, DRM_IOCTL_AMDGPU_INFO, &query) != 0) {
        return false;
    }

    *out_info = info;
    return true;
}

bool query_pte_template_ioctl(int drm_fd, uint32_t handle, uint64_t page_size,
                              uint32_t leaf_level, uint32_t map_flags,
                              drm_amdgpu_info_moon_pte_template* out_info) {
    if (drm_fd < 0 || handle == 0 || page_size == 0 || out_info == nullptr) {
        return false;
    }

    drm_amdgpu_info_moon_pte_template info = {};
    struct drm_amdgpu_info query = {};
    struct {
        uint32_t handle;
        uint32_t map_flags;
        uint32_t leaf_level;
        uint32_t page_shift;
    } raw = {handle, map_flags, leaf_level, static_cast<uint32_t>(__builtin_ctzll(page_size))};
    query.return_pointer = reinterpret_cast<uint64_t>(&info);
    query.return_size = sizeof(info);
    query.query = AMDGPU_INFO_MOON_PTE_TEMPLATE;
    memcpy(&query.mode_crtc, &raw, sizeof(raw));

    if (ioctl(drm_fd, DRM_IOCTL_AMDGPU_INFO, &query) != 0) {
        return false;
    }

    *out_info = info;
    return true;
}

}  // namespace

namespace moonbright {
namespace pagemold {
namespace amd {
namespace hal {

// =========================================================================
// Backend state lifecycle
// =========================================================================

HalResult init_backend_state(AmdBackendState* state, const char* render_node) {
    if (state->initialized) {
        return HalResult::SUCCESS;
    }

    // If the caller passed a specific render node, try it first.
    // Otherwise (or if it fails the AMD vendor check), scan for an AMD device.
    auto try_open_amd = [](const char* path) -> int {
        // Check sysfs vendor for this render node
        // /dev/dri/renderDN → /sys/class/drm/renderDN/device/vendor
        const char* base = strrchr(path, '/');
        if (!base) return -1;
        ++base;  // skip '/'
        char sysfs[256];
        snprintf(sysfs, sizeof(sysfs), "/sys/class/drm/%s/device/vendor", base);
        FILE* f = fopen(sysfs, "r");
        if (!f) return -1;
        unsigned vendor = 0;
        if (fscanf(f, "%x", &vendor) != 1) { fclose(f); return -1; }
        fclose(f);
        if (vendor != 0x1002) return -1;  // not AMD
        int fd = open(path, O_RDWR | O_CLOEXEC);
        return fd;
    };

    /*
     * Try to find the HIP/ROCr runtime's DRM fd first.
     * This is critical: KFD acquires the VM from a DRM render-node fd
     * via AMDKFD_IOC_ACQUIRE_VM. GPU shaders run in that VM.  If we
     * open a *separate* DRM fd, VA mappings go into a different VM and
     * GPU kernels get aperture violations.
     *
     * Scan /proc/self/fd for an open AMD renderD node.
     */
    int fd = -1;
    {
        DIR* d = opendir("/proc/self/fd");
        if (d) {
            struct dirent* ent;
            while ((ent = readdir(d)) != NULL) {
                if (ent->d_name[0] == '.') continue;
                char fdpath[272], link[256];
                snprintf(fdpath, sizeof(fdpath), "/proc/self/fd/%s", ent->d_name);
                ssize_t n = readlink(fdpath, link, sizeof(link) - 1);
                if (n < 0) continue;
                link[n] = 0;
                if (!strstr(link, "renderD")) continue;
                /* Check it's AMD via sysfs */
                const char* base = strrchr(link, '/');
                if (!base) continue;
                ++base;
                char sysfs[256];
                snprintf(sysfs, sizeof(sysfs), "/sys/class/drm/%s/device/vendor", base);
                FILE* f = fopen(sysfs, "r");
                if (!f) continue;
                unsigned vendor = 0;
                if (fscanf(f, "%x", &vendor) != 1) { fclose(f); continue; }
                fclose(f);
                if (vendor != 0x1002) continue;
                fd = atoi(ent->d_name);
                LOG_DEBUG("init_backend_state: reusing HIP runtime's AMD DRM fd=%d (%s)",
                          fd, link);
                break;
            }
            closedir(d);
        }
    }

    /* Fallback: open our own fd (VA mappings won't be in HIP's VM) */
    if (fd < 0) {
        fd = try_open_amd(render_node);
        if (fd < 0) {
            for (int i = 128; i < 192 && fd < 0; ++i) {
                char path[64];
                snprintf(path, sizeof(path), "/dev/dri/renderD%d", i);
                fd = try_open_amd(path);
                if (fd >= 0) {
                    LOG_INFO("init_backend_state: opened new AMD render node %s (fd=%d)",
                             path, fd);
                }
            }
        }
    }

    if (fd < 0) {
        LOG_ERROR("init_backend_state: no AMD render node found (tried %s and scan)",
                  render_node);
        return HalResult::ERR_IOCTL_FAILED;
    }

    state->drm_fd = fd;
    state->initialized = true;
    LOG_DEBUG("init_backend_state: AMD backend ready (fd=%d)", fd);
    return HalResult::SUCCESS;
}

void cleanup_backend_state(AmdBackendState* state) {
    if (!state->initialized) return;

    if (state->gpgt.valid && state->gpgt.dev_ptr) {
        // Note: We don't hipFree the imported external memory here because
        // the lifetime is managed by the hipExternalMemory_t handle at a
        // higher layer.  Just mark as invalid.
        state->gpgt.valid = false;
        state->gpgt.dev_ptr = nullptr;
    }

    if (state->drm_fd >= 0) {
        close(state->drm_fd);
        state->drm_fd = -1;
    }

    state->initialized = false;
}

// =========================================================================
// get_fd_by_filename — scan /proc/<pid>/fd for device nodes
// =========================================================================
HalResult get_fd_by_filename(int pid, const std::string& target_filename, int* out_fd) {
    if (out_fd == nullptr) {
        return HalResult::ERR_INVALID_PARAM;
    }

    char proc_path[256];
    snprintf(proc_path, sizeof(proc_path), "/proc/%d/fd", pid);

    DIR* dir = opendir(proc_path);
    if (!dir) {
        LOG_ERROR("get_fd_by_filename: opendir(%s) failed: %s",
                  proc_path, strerror(errno));
        return HalResult::ERR_IOCTL_FAILED;
    }

    struct dirent* entry;
    while ((entry = readdir(dir)) != nullptr) {
        if (entry->d_name[0] == '.') continue;

        char link_path[512];
        char target[512];
        snprintf(link_path, sizeof(link_path), "%s/%s", proc_path, entry->d_name);

        ssize_t len = readlink(link_path, target, sizeof(target) - 1);
        if (len < 0) continue;
        target[len] = '\0';

        // Check if the link target contains the requested filename
        if (strstr(target, target_filename.c_str()) != nullptr) {
            int fd_num = atoi(entry->d_name);
            // Duplicate the fd so we own it
            int new_fd = dup(fd_num);
            if (new_fd < 0) {
                // If dup fails (e.g., cross-process), try opening the target directly
                new_fd = open(target, O_RDWR | O_CLOEXEC);
                if (new_fd < 0) {
                    LOG_WARN("get_fd_by_filename: cannot dup/open fd %d -> %s",
                             fd_num, target);
                    continue;
                }
            }
            *out_fd = new_fd;
            closedir(dir);
            LOG_DEBUG("get_fd_by_filename: found %s -> %s (fd=%d)",
                      target_filename.c_str(), target, new_fd);
            return HalResult::SUCCESS;
        }
    }

    closedir(dir);

    // Fallback: try opening known device paths directly
    if (target_filename == "kfd" || target_filename == "/dev/kfd") {
        int fd = open("/dev/kfd", O_RDWR | O_CLOEXEC);
        if (fd >= 0) {
            *out_fd = fd;
            LOG_DEBUG("get_fd_by_filename: direct open /dev/kfd (fd=%d)", fd);
            return HalResult::SUCCESS;
        }
    }
    if (target_filename.find("renderD") != std::string::npos ||
        target_filename.find("dri") != std::string::npos) {
        int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
        if (fd >= 0) {
            *out_fd = fd;
            LOG_DEBUG("get_fd_by_filename: direct open /dev/dri/renderD128 (fd=%d)", fd);
            return HalResult::SUCCESS;
        }
    }

    LOG_ERROR("get_fd_by_filename: target '%s' not found in /proc/%d/fd",
              target_filename.c_str(), pid);
    return HalResult::ERR_IOCTL_FAILED;
}

// =========================================================================
// get_device_handles — AMD has no RM handle hierarchy; return DRM fd
// =========================================================================
HalResult get_device_handles(int fd_ctl, Handle* out_root, Handle* out_parent) {
    if (out_root == nullptr || out_parent == nullptr) {
        return HalResult::ERR_INVALID_PARAM;
    }

    // On AMD, there's no RM handle hierarchy like NVIDIA.
    // We use the DRM fd as the "root handle" and a sentinel for "parent".
    // The fd_ctl parameter itself is the primary interface.
    //
    // Verify the fd is a valid DRM device by querying version.
    struct drm_version ver = {};
    char name[64] = {};
    ver.name = name;
    ver.name_len = sizeof(name) - 1;

    if (ioctl(fd_ctl, DRM_IOCTL_VERSION, &ver) != 0) {
        LOG_ERROR("get_device_handles: DRM_IOCTL_VERSION failed: %s",
                  strerror(errno));
        return HalResult::ERR_IOCTL_FAILED;
    }

    // Verify it's actually amdgpu
    if (strncmp(name, "amdgpu", 6) != 0) {
        LOG_ERROR("get_device_handles: not amdgpu driver (got '%s')", name);
        return HalResult::ERR_KMD_ERROR;
    }

    *out_root = static_cast<Handle>(fd_ctl);
    *out_parent = 0;  // AMD: no parent handle concept
    LOG_DEBUG("get_device_handles: amdgpu driver version %d.%d.%d",
              ver.version_major, ver.version_minor, ver.version_patchlevel);
    return HalResult::SUCCESS;
}

// =========================================================================
// get_gpu_uuid — query device info for UUID
// =========================================================================
HalResult get_gpu_uuid(int fd_ctl, Handle /*root*/, Handle /*subdevice*/,
                       AmdUuid* out_uuid) {
    if (out_uuid == nullptr) {
        return HalResult::ERR_INVALID_PARAM;
    }

    struct drm_amdgpu_info info_req = {};
    struct {
        uint32_t asic_id;
        uint32_t chip_rev;
        uint32_t external_rev;
        uint32_t pci_rev;
        uint32_t family;
        uint32_t num_shader_engines;
        uint32_t num_shader_arrays_per_engine;
        uint32_t gpu_counter_freq;
        uint64_t max_engine_clock;
        uint64_t max_memory_clock;
        uint32_t cu_active_number;
        uint32_t cu_ao_mask;
        uint32_t cu_bitmap[4][4];
        uint32_t enabled_rb_pipes_mask;
        uint32_t num_rb_pipes;
        uint32_t num_hw_gfx_contexts;
        uint32_t _pad;
        uint64_t ids_flags;
        uint64_t virtual_address_offset;
        uint64_t virtual_address_max;
        uint32_t virtual_address_alignment;
        uint32_t pte_fragment_size;
        uint32_t gart_page_size;
        uint32_t ce_ram_size;
        uint32_t vram_type;
        uint32_t vram_bit_width;
        uint32_t vce_harvest_config;
        uint32_t gc_double_offchip_lds_buf;
        uint64_t prim_buf_gpu_addr;
        uint64_t pos_buf_gpu_addr;
        uint64_t cntl_sb_buf_gpu_addr;
        uint64_t param_buf_gpu_addr;
        uint32_t wave_front_size;
        uint32_t num_shader_visible_vgprs;
        uint32_t num_cu_per_sh;
        uint32_t num_tcc_blocks;
        uint32_t gs_vgt_table_depth;
        uint32_t gs_prim_buffer_depth;
        uint32_t max_gs_waves_per_vgt;
        uint32_t _pad1;
        uint64_t cu_ao_bitmap[4][4];
        uint64_t high_va_offset;
        uint64_t high_va_max;
        uint32_t pa_sc_tile_steering_override;
        uint64_t tcc_disabled_mask;
    } dev_info = {};

    info_req.return_pointer = reinterpret_cast<uint64_t>(&dev_info);
    info_req.return_size = sizeof(dev_info);
    info_req.query = AMDGPU_INFO_DEV_INFO;

    if (ioctl(fd_ctl, DRM_IOCTL_AMDGPU_INFO, &info_req) != 0) {
        LOG_ERROR("get_gpu_uuid: AMDGPU_INFO_DEV_INFO ioctl failed: %s",
                  strerror(errno));
        return HalResult::ERR_IOCTL_FAILED;
    }

    // Construct a synthetic UUID from device info fields
    // AMD doesn't expose a "true" UUID like NVIDIA; we construct one from
    // asic_id + chip_rev + pci_rev + family to create a device-unique identifier.
    memset(out_uuid->bytes, 0, sizeof(out_uuid->bytes));
    memcpy(&out_uuid->bytes[0], &dev_info.asic_id, 4);
    memcpy(&out_uuid->bytes[4], &dev_info.chip_rev, 4);
    memcpy(&out_uuid->bytes[8], &dev_info.family, 4);
    memcpy(&out_uuid->bytes[12], &dev_info.pci_rev, 4);

    LOG_DEBUG("get_gpu_uuid: asic=0x%x chip_rev=0x%x family=%u",
              dev_info.asic_id, dev_info.chip_rev, dev_info.family);
    return HalResult::SUCCESS;
}

// =========================================================================
// alloc_video_mem — allocate VRAM via GEM create
// =========================================================================
HalResult alloc_video_mem(int fd_ctl, Handle /*root*/, Handle /*objparent*/,
                          Handle /*objnew*/, U64 size, U64 page_size,
                          Handle* out_handle) {
    if (out_handle == nullptr || size == 0) {
        return HalResult::ERR_INVALID_PARAM;
    }

    // Align size up to page_size
    if (page_size > 0 && (size % page_size) != 0) {
        size = ((size + page_size - 1) / page_size) * page_size;
    }

    union drm_amdgpu_gem_create gem = {};
    gem.in.bo_size = size;
    gem.in.alignment = page_size > 0 ? page_size : 4096;
    gem.in.domains = AMDGPU_GEM_DOMAIN_VRAM;
    gem.in.domain_flags = 0;

    if (ioctl(fd_ctl, DRM_IOCTL_AMDGPU_GEM_CREATE, &gem) != 0) {
        LOG_ERROR("alloc_video_mem: DRM_IOCTL_AMDGPU_GEM_CREATE failed: %s "
                  "(size=0x%llx alignment=0x%llx)",
                  strerror(errno), (unsigned long long)size,
                  (unsigned long long)gem.in.alignment);
        return HalResult::ERR_IOCTL_FAILED;
    }

    *out_handle = gem.out.handle;
    LOG_DEBUG("alloc_video_mem: handle=%u size=0x%llx", gem.out.handle,
              (unsigned long long)size);
    return HalResult::SUCCESS;
}

// =========================================================================
// free_object — close a GEM handle
// =========================================================================
HalResult free_object(int fd_ctl, Handle /*root*/, Handle /*parent*/,
                      Handle object) {
    if (object == 0) {
        return HalResult::ERR_INVALID_PARAM;
    }

    struct drm_gem_close close_req = {};
    close_req.handle = object;

    if (ioctl(fd_ctl, DRM_IOCTL_GEM_CLOSE, &close_req) != 0) {
        LOG_ERROR("free_object: DRM_IOCTL_GEM_CLOSE failed: %s (handle=%u)",
                  strerror(errno), object);
        return HalResult::ERR_IOCTL_FAILED;
    }

    return HalResult::SUCCESS;
}

// =========================================================================
// reserve_va_addr — reserve GPU virtual address range via HIP VMM
// =========================================================================
HalResult reserve_va_addr(int /*fd_uvm*/, U64 base, U64 length) {
    if (length == 0) {
        return HalResult::ERR_INVALID_PARAM;
    }

    // AMD uses HIP VMM API for VA reservation (wraps KFD underneath).
    // If base == 0, let the runtime choose the address.
    void* ptr = reinterpret_cast<void*>(base);
    hipError_t err = hipMemAddressReserve(&ptr, length, 0, ptr, 0);
    if (err != hipSuccess) {
        LOG_ERROR("reserve_va_addr: hipMemAddressReserve failed: %s "
                  "(base=0x%llx length=0x%llx)",
                  hipGetErrorString(err),
                  (unsigned long long)base, (unsigned long long)length);
        return HalResult::ERR_IOCTL_FAILED;
    }

    LOG_DEBUG("reserve_va_addr: reserved va=0x%llx length=0x%llx",
              (unsigned long long)(uintptr_t)ptr, (unsigned long long)length);
    return HalResult::SUCCESS;
}

// =========================================================================
// free_va_range — release VA reservation via HIP VMM
// =========================================================================
HalResult free_va_range(int /*fd_uvm*/, U64 base, U64 length) {
    if (base == 0 || length == 0) {
        return HalResult::ERR_INVALID_PARAM;
    }

    hipError_t err = hipMemAddressFree(reinterpret_cast<void*>(base), length);
    if (err != hipSuccess) {
        LOG_ERROR("free_va_range: hipMemAddressFree failed: %s "
                  "(base=0x%llx length=0x%llx)",
                  hipGetErrorString(err),
                  (unsigned long long)base, (unsigned long long)length);
        return HalResult::ERR_IOCTL_FAILED;
    }

    LOG_DEBUG("free_va_range: freed va=0x%llx length=0x%llx",
              (unsigned long long)base, (unsigned long long)length);
    return HalResult::SUCCESS;
}

// =========================================================================
// unmap_va_range — unmap a VA range for a GPU allocation
// =========================================================================
HalResult unmap_va_range(int fd_uvm, U64 base, U64 length,
                         const AmdUuid& /*uuid*/) {
    if (base == 0 || length == 0) {
        return HalResult::ERR_INVALID_PARAM;
    }

    // Use DRM GEM VA ioctl to unmap
    // Note: fd_uvm is the DRM fd in AMD context
    struct drm_amdgpu_gem_va va_req = {};
    va_req.handle = 0;  // Handle 0 = unmap only
    va_req.operation = AMDGPU_VA_OP_UNMAP;
    va_req.flags = 0;
    va_req.va_address = base;
    va_req.offset_in_bo = 0;
    va_req.map_size = length;

    if (ioctl(fd_uvm, DRM_IOCTL_AMDGPU_GEM_VA, &va_req) != 0) {
        LOG_DEBUG("unmap_va_range: DRM_IOCTL_AMDGPU_GEM_VA(UNMAP) failed: %s "
                  "(base=0x%llx length=0x%llx)",
                  strerror(errno),
                  (unsigned long long)base, (unsigned long long)length);
        // Non-fatal: the mapping may not exist or may be managed by HIP runtime
        return HalResult::SUCCESS;
    }

    LOG_DEBUG("unmap_va_range: unmapped va=0x%llx length=0x%llx",
              (unsigned long long)base, (unsigned long long)length);
    return HalResult::SUCCESS;
}

// =========================================================================
// create_pgt_for_va — export PD BO and create page table for VA range
//
// AMD approach: The page tables are managed by the amdgpu kernel driver.
// We use the MOON PD BO export ioctl (0x58) to get access to the existing
// page directory, then PRIME-export + HIP-import it for GPU-visible access.
//
// This is fundamentally different from NV where UVM creates page tables
// on-demand via ioctl. On AMD, the page tables already exist; we just
// expose them to userspace.
// =========================================================================
HalResult create_pgt_for_va(int /*fd_uvm*/, int fd_ctl, const AmdUuid& /*uuid*/,
                            Handle /*root*/, U64 /*gpuAttributesCount*/,
                            U64 v_addr, U64 length, U64 /*offset*/,
                            U64 pgt_ptr, S32* out_pgt_aperture,
                            uint32_t pgt_num, uint32_t page_size) {
    (void)v_addr;
    (void)length;
    (void)page_size;

    // Ensure backend state is initialized
    HalResult hr = init_backend_state(&g_amd_state);
    if (hr != HalResult::SUCCESS) return hr;

    int drm_fd = g_amd_state.drm_fd;

    /*
     * Reserve a VA range from HIP's address space for the PD BO mapping.
     * The kernel maps the PD BO at this VA inside the process's GPU VM.
     * Since HIP/KFD acquired this VM via AMDKFD_IOC_ACQUIRE_VM on the
     * same DRM fd, the VA will be accessible by GPU shaders.
     *
     * Without this, the kernel picks a VA in the reserved top-of-VA-space
     * area which HSA runtime rejects (aperture violation).
     */
    uint64_t requested_va = 0;
    if (!g_amd_state.gpgt.valid) {
        hipDeviceptr_t hip_va = 0;
        size_t reserve_sz = 0x200000;  /* 2MB aligned */
        hipError_t hip_err = hipSuccess;
        if (!reserve_preferred_hip_va(reserve_sz, 0x200000,
                                      kLowGpgtVaCandidates,
                                      sizeof(kLowGpgtVaCandidates) / sizeof(kLowGpgtVaCandidates[0]),
                                      &hip_va)) {
            hip_err = hipMemAddressReserve(&hip_va, reserve_sz,
                                           0x200000, 0, 0);
        }
        if (hip_err == hipSuccess && hip_va != 0) {
            requested_va = reinterpret_cast<uint64_t>(hip_va);
            g_amd_state.gpgt.reserved_va = requested_va;
            g_amd_state.gpgt.reserved_size = reserve_sz;
            LOG_DEBUG("create_pgt_for_va: reserved HIP VA 0x%llx (size=0x%lx)",
                      (unsigned long long)requested_va, reserve_sz);
        } else {
            LOG_WARN("create_pgt_for_va: hipMemAddressReserve failed (%d), "
                     "kernel will pick VA (may cause aperture violation)",
                     (int)hip_err);
        }
    }

    // Query PD BO via MOON ioctl, passing requested_va
    struct drm_amdgpu_info query = {};
    ::drm_amdgpu_info_moon_pd_bo pd = {};
    query.return_pointer = reinterpret_cast<uint64_t>(&pd);
    query.return_size = sizeof(pd);
    query.query = AMDGPU_INFO_MOON_PD_BO;
    /* Pass requested_va through the union's first 8 bytes (moon_pd.requested_va).
     * The system header may not have this field, so write it by offset.
     * The union starts at offsetof(drm_amdgpu_info, mode_crtc) which is the
     * first union member; all members alias the same memory. */
    static_assert(sizeof(query.mode_crtc) >= 8 || sizeof(query) >= 24,
                  "drm_amdgpu_info union too small");
    memcpy(&query.mode_crtc, &requested_va, sizeof(requested_va));

    if (ioctl(drm_fd, DRM_IOCTL_AMDGPU_INFO, &query) != 0) {
        LOG_ERROR("create_pgt_for_va: AMDGPU_INFO_MOON_PD_BO ioctl failed: %s",
                  strerror(errno));
        return HalResult::ERR_IOCTL_FAILED;
    }

    g_amd_state.gpgt.pd_addr = pd.pd_addr;
    g_amd_state.gpgt.num_levels = pd.num_levels;
    g_amd_state.gpgt.pte_size = pd.pte_size;
    g_amd_state.gpgt.map_size = pd.size;
    g_amd_state.gpgt.gpu_offset = pd.gpu_offset;

    // gpu_va is the GPU virtual address where the kernel mapped the PD BO.
    // GPU shaders use this address to directly read/write PTE entries.
    if (pd.gpu_va != 0) {
        g_amd_state.gpgt.dev_ptr = reinterpret_cast<void*>(pd.gpu_va);
        g_amd_state.gpgt.valid = true;
    }

    // Fill output: pgt_phys entries (AMD: single PD BO covers all levels)
    // The caller expects pgt_num physical addresses; we fill them all with
    // the PD BO GPU offset since AMD uses a unified page table BO.
    uint64_t* pgt_out = reinterpret_cast<uint64_t*>(pgt_ptr);
    if (pgt_out && pgt_num > 0) {
        for (uint32_t i = 0; i < pgt_num; ++i) {
            pgt_out[i] = pd.gpu_offset;
        }
    }

    if (out_pgt_aperture) {
        *out_pgt_aperture = 0;  // VRAM aperture
    }

    LOG_DEBUG("create_pgt_for_va: PD BO size=0x%llx gpu_offset=0x%llx "
              "gpu_va=0x%llx pd_addr=0x%llx levels=%u",
              (unsigned long long)pd.size,
              (unsigned long long)pd.gpu_offset,
              (unsigned long long)pd.gpu_va,
              (unsigned long long)pd.pd_addr, pd.num_levels);
    return HalResult::SUCCESS;
}

// =========================================================================
// make_pte_for_pa — build host-side PTE entries for a physical allocation
//
// Constructs GFX9 PTE entries: (phys_page_addr | flags)
// The physical addresses come from the GEM allocation's GPU offset.
// =========================================================================
HalResult make_pte_for_pa(int /*fd_uvm*/, int fd_ctl, const AmdUuid& /*uuid*/,
                          Handle /*root*/, U64 /*gpuAttributesCount*/,
                          Handle mem, U64 alloc_size, U64 page_size,
                          U64 u_pte_buf, U64 buf_size) {
    if (mem == 0 || alloc_size == 0 || page_size == 0 || u_pte_buf == 0) {
        return HalResult::ERR_INVALID_PARAM;
    }

    uint64_t num_pages = alloc_size / page_size;
    uint64_t needed = num_pages * sizeof(uint64_t);
    if (buf_size < needed) {
        LOG_ERROR("make_pte_for_pa: buffer too small (need %llu, got %llu)",
                  (unsigned long long)needed, (unsigned long long)buf_size);
        return HalResult::ERR_INVALID_PARAM;
    }

    uint64_t* pte_buf = reinterpret_cast<uint64_t*>(u_pte_buf);
    uint64_t flags = kPTEValid | kPTESnooped | kPTEReadable | kPTEWritable;
    drm_amdgpu_info_moon_bo_addr bo_info = {};
    if (!query_bo_addr(fd_ctl, mem, &bo_info)) {
        LOG_ERROR("make_pte_for_pa: AMDGPU_INFO_MOON_BO_ADDR failed for handle=%u: %s",
                  mem, strerror(errno));
        return HalResult::ERR_IOCTL_FAILED;
    }

    uint64_t base_phys = bo_info.phys_addr & kPTEPageAddrMask;
    for (uint64_t i = 0; i < num_pages; ++i) {
        uint64_t page_addr = (base_phys + i * page_size) & kPTEPageAddrMask;
        pte_buf[i] = page_addr | flags;
    }

    LOG_DEBUG("make_pte_for_pa: built %llu PTEs handle=%u phys=0x%llx page_size=0x%llx flags=0x%llx",
              (unsigned long long)num_pages, mem,
              (unsigned long long)base_phys, (unsigned long long)page_size,
              (unsigned long long)flags);
    return HalResult::SUCCESS;
}

// =========================================================================
// map_handle_to_va — map a GEM allocation to a VA range
// =========================================================================
HalResult map_handle_to_va(int fd_uvm, int /*fd_ctl*/, U64 base_va, U64 length,
                           Handle /*root*/, Handle mem, const AmdUuid& /*uuid*/) {
    if (base_va == 0 || length == 0 || mem == 0) {
        return HalResult::ERR_INVALID_PARAM;
    }

    struct drm_amdgpu_gem_va va_req = {};
    va_req.handle = mem;
    va_req.operation = AMDGPU_VA_OP_MAP;
    va_req.flags = AMDGPU_VM_PAGE_READABLE | AMDGPU_VM_PAGE_WRITEABLE |
                   AMDGPU_VM_PAGE_EXECUTABLE;
    va_req.va_address = base_va;
    va_req.offset_in_bo = 0;
    va_req.map_size = length;

    if (ioctl(fd_uvm, DRM_IOCTL_AMDGPU_GEM_VA, &va_req) != 0) {
        LOG_ERROR("map_handle_to_va: DRM_IOCTL_AMDGPU_GEM_VA(MAP) failed: %s "
                  "(va=0x%llx length=0x%llx handle=%u)",
                  strerror(errno),
                  (unsigned long long)base_va, (unsigned long long)length, mem);
        return HalResult::ERR_IOCTL_FAILED;
    }

    // Warm-up may emit many successful 2MB maps; keep success logging quiet.
    return HalResult::SUCCESS;
}

// =========================================================================
// expose_usr_pgt — export GPU page tables to user mode (the gPGT)
//
// AMD approach: single-ioctl Bootstrap per OSDI paper §3.1:
//
//   1. hipMemAddressReserve — reserve a clean VA range for gPGT (NO hipMemMap)
//   2. ioctl 0x5B (BOOTSTRAP_MAP) — kernel atomically:
//      a) collects target's leaf PTB MC addresses
//      b) builds a fresh PT chain (PDB2→PDB1→PDB0→PTB) for gPGT VA
//      c) writes PTB entries pointing to target's leaf BOs
//      d) writes PDE chain + flushes TLB
//
// Kernel rejects with EEXIST if the gPGT VA already has PT nodes,
// so there's no risk of corrupting existing mappings.
//
// Falls back to the old PD BO ioctl (0x58) if the Bootstrap fails.
// =========================================================================

HalResult expose_usr_pgt(int /*fd_uvm*/, int /*fd_ctl*/, const AmdUuid& /*uuid*/,
                         Handle /*root*/, Handle /*mem*/,
                         U64 /*gpuAttributesCount*/,
                         U64 v_addr, U64 length, U32 /*offset*/,
                         U64 /*pgt_ptr*/, S32 /*pgt_aperture*/, U32 /*pgt_num*/) {
    // Ensure backend state is initialized
    HalResult hr = init_backend_state(&g_amd_state);
    if (hr != HalResult::SUCCESS) return hr;

    int drm_fd = g_amd_state.drm_fd;

    /* Compute aligned target VA range */
    uint64_t leaf_cov = 0x200000ULL; /* 2MB */
    uint64_t aligned_start = v_addr & ~(leaf_cov - 1);
    uint64_t aligned_size = ((v_addr + length + leaf_cov - 1) & ~(leaf_cov - 1)) - aligned_start;
    uint32_t est_leaves = (uint32_t)(aligned_size / leaf_cov);
    size_t gpgt_total_size = (size_t)est_leaves * 4096ULL;

    // Return cached export only if it already matches the requested target range.
    // A prior create_pgt_for_va() may have populated gpgt with the raw PD BO
    // (is_flat=false). That state must not block the later BOOTSTRAP_MAP path.
    if (g_amd_state.gpgt.valid && g_amd_state.gpgt.is_flat &&
        g_amd_state.gpgt.target_va_start == aligned_start &&
        g_amd_state.gpgt.target_va_size == aligned_size) {
        LOG_DEBUG("expose_usr_pgt: returning cached FLAT gPGT dev_ptr=%p map_size=0x%llx target=[0x%llx,+0x%llx)",
                  g_amd_state.gpgt.dev_ptr,
                  (unsigned long long)g_amd_state.gpgt.map_size,
                  (unsigned long long)g_amd_state.gpgt.target_va_start,
                  (unsigned long long)g_amd_state.gpgt.target_va_size);
        return HalResult::SUCCESS;
    }

    if (g_amd_state.gpgt.valid && g_amd_state.gpgt.is_flat &&
        g_amd_state.gpgt.reserved_va && g_amd_state.gpgt.reserved_size) {
        hipDeviceptr_t old_gpgt_va =
            reinterpret_cast<hipDeviceptr_t>(g_amd_state.gpgt.reserved_va);
        hipError_t hip_err = hipMemAddressFree(old_gpgt_va, g_amd_state.gpgt.reserved_size);
        if (hip_err != hipSuccess) {
            LOG_WARN("expose_usr_pgt: releasing stale gPGT VA 0x%llx size=0x%zx failed: %s",
                     (unsigned long long)g_amd_state.gpgt.reserved_va,
                     g_amd_state.gpgt.reserved_size,
                     hipGetErrorString(hip_err));
        }
        g_amd_state.gpgt = GpgtState{};
    }

    LOG_INFO("expose_usr_pgt: Bootstrap target VA=[0x%llx, +0x%llx) "
             "est_leaves=%u gpgt_size=0x%lx",
             (unsigned long long)aligned_start,
             (unsigned long long)aligned_size,
             est_leaves, gpgt_total_size);

    /* =================================================================
     * Step 1: hipMemAddressReserve — reserve clean VA for gPGT
     *         NO hipMemMap — kernel builds PT chain from scratch.
     * ================================================================= */
    {
        hipDeviceptr_t gpgt_va = 0;
        size_t reserve_sz = ((gpgt_total_size + 0x1FFFFF) & ~0x1FFFFFULL);
        if (reserve_sz < 0x200000) reserve_sz = 0x200000;

        hipError_t hip_err = hipSuccess;
        if (!reserve_preferred_hip_va(reserve_sz, 0x200000,
                                      kLowGpgtVaCandidates,
                                      sizeof(kLowGpgtVaCandidates) / sizeof(kLowGpgtVaCandidates[0]),
                                      &gpgt_va)) {
            hip_err = hipMemAddressReserve(&gpgt_va, reserve_sz,
                                           0x200000, 0, 0);
        }
        if (hip_err != hipSuccess || gpgt_va == 0) {
            LOG_ERROR("expose_usr_pgt: hipMemAddressReserve for gPGT failed: %s",
                      hipGetErrorString(hip_err));
            goto fallback_pd_bo;
        }
        g_amd_state.gpgt.reserved_va = reinterpret_cast<uint64_t>(gpgt_va);
        g_amd_state.gpgt.reserved_size = reserve_sz;

        LOG_DEBUG("expose_usr_pgt: Step 1: reserved gPGT VA=0x%llx size=0x%lx "
                  "(no hipMemMap)",
                  (unsigned long long)g_amd_state.gpgt.reserved_va, reserve_sz);

        /* =================================================================
         * Step 2: ioctl 0x5B (BOOTSTRAP_MAP) — one-shot bootstrap
         * ================================================================= */
        struct drm_amdgpu_info_moon_bootstrap bs_out = {};
        struct {
            uint64_t return_pointer;
            uint32_t return_size;
            uint32_t query;
            uint64_t gpgt_va;
            uint64_t target_va;
            uint64_t target_size;
        } bs_query;
        memset(&bs_query, 0, sizeof(bs_query));

        bs_query.return_pointer = reinterpret_cast<uint64_t>(&bs_out);
        bs_query.return_size = sizeof(bs_out);
        bs_query.query = AMDGPU_INFO_MOON_BOOTSTRAP_MAP;
        bs_query.gpgt_va = reinterpret_cast<uint64_t>(gpgt_va);
        bs_query.target_va = aligned_start;
        bs_query.target_size = aligned_size;

        unsigned long ext_ioctl = _IOW('d', DRM_COMMAND_BASE + 0x05,
                                       decltype(bs_query));

        if (ioctl(drm_fd, ext_ioctl, &bs_query) != 0) {
            const int saved_errno = errno;
            if (saved_errno == EOPNOTSUPP || saved_errno == ENOTSUP) {
                LOG_WARN("expose_usr_pgt: ioctl 0x5B (BOOTSTRAP_MAP) rejected target leaf layout: %s",
                         strerror(saved_errno));
                (void)hipMemAddressFree(gpgt_va, reserve_sz);
                g_amd_state.gpgt = GpgtState{};
                return HalResult::ERR_NOT_IMPLEMENTED;
            }

            LOG_WARN("expose_usr_pgt: ioctl 0x5B (BOOTSTRAP_MAP) failed: %s — "
                     "falling back to PD BO ioctl (0x58)", strerror(saved_errno));
            (void)hipMemAddressFree(gpgt_va, reserve_sz);
            g_amd_state.gpgt.reserved_va = 0;
            goto fallback_pd_bo;
        }

        if (bs_out.num_leaves == 0) {
            LOG_WARN("expose_usr_pgt: ioctl 0x5B returned 0 leaves");
            (void)hipMemAddressFree(gpgt_va, reserve_sz);
            g_amd_state.gpgt = GpgtState{};
            return HalResult::ERR_NOT_IMPLEMENTED;
        }

        const uint64_t slot_coverage =
            (bs_out.entries_per_leaf == 0)
                ? 0
                : (bs_out.leaf_coverage_bytes / bs_out.entries_per_leaf);
        if (bs_out.leaf_level != 2 || slot_coverage != 0x200000ULL) {
            LOG_WARN("expose_usr_pgt: unsupported flat gPGT export leaf_level=%u slot_coverage=0x%llx leaves=%u entries=%u leaf_cov=0x%llx",
                     bs_out.leaf_level,
                     (unsigned long long)slot_coverage,
                     bs_out.num_leaves,
                     bs_out.entries_per_leaf,
                     (unsigned long long)bs_out.leaf_coverage_bytes);
            (void)hipMemAddressFree(gpgt_va, reserve_sz);
            g_amd_state.gpgt = GpgtState{};
            return HalResult::ERR_NOT_IMPLEMENTED;
        }

        /* =================================================================
         * Step 3: gPGT is ready
         * ================================================================= */
        g_amd_state.gpgt.dev_ptr = reinterpret_cast<void*>(gpgt_va);
        g_amd_state.gpgt.map_size = (size_t)bs_out.num_leaves * 4096ULL;
        g_amd_state.gpgt.num_leaves = bs_out.num_leaves;
        g_amd_state.gpgt.entries_per_leaf = bs_out.entries_per_leaf;
        g_amd_state.gpgt.leaf_coverage = bs_out.leaf_coverage_bytes;
        g_amd_state.gpgt.leaf_level = bs_out.leaf_level;
        g_amd_state.gpgt.pte_size = 8;
        g_amd_state.gpgt.valid = true;
        g_amd_state.gpgt.is_flat = true;
        g_amd_state.gpgt.target_va_start = aligned_start;
        g_amd_state.gpgt.target_va_size = aligned_size;

        LOG_DEBUG("expose_usr_pgt: Bootstrap COMPLETE: flat gPGT at %p "
                  "size=0x%llx leaves=%u entries_per_leaf=%u "
                  "leaf_cov=0x%llx leaf_level=%u target_va=[0x%llx, +0x%llx)",
                  g_amd_state.gpgt.dev_ptr,
                  (unsigned long long)g_amd_state.gpgt.map_size,
                  bs_out.num_leaves, bs_out.entries_per_leaf,
                  (unsigned long long)bs_out.leaf_coverage_bytes,
                  bs_out.leaf_level,
                  (unsigned long long)aligned_start,
                  (unsigned long long)aligned_size);

        return HalResult::SUCCESS;
    }

fallback_pd_bo:
    /* Fallback: old PD BO ioctl (0x58) — raw root PD mapping */
    {
        struct drm_amdgpu_info query = {};
        ::drm_amdgpu_info_moon_pd_bo pd = {};
        query.return_pointer = reinterpret_cast<uint64_t>(&pd);
        query.return_size = sizeof(pd);
        query.query = AMDGPU_INFO_MOON_PD_BO;
        uint64_t req_va = 0;
        memcpy(&query.mode_crtc, &req_va, sizeof(req_va));

        if (ioctl(drm_fd, DRM_IOCTL_AMDGPU_INFO, &query) != 0) {
            LOG_ERROR("expose_usr_pgt: AMDGPU_INFO_MOON_PD_BO failed: %s",
                      strerror(errno));
            return HalResult::ERR_IOCTL_FAILED;
        }

        if (pd.gpu_va == 0) {
            LOG_ERROR("expose_usr_pgt: kernel returned gpu_va=0");
            return HalResult::ERR_IOCTL_FAILED;
        }

        g_amd_state.gpgt.pd_addr = pd.pd_addr;
        g_amd_state.gpgt.num_levels = pd.num_levels;
        g_amd_state.gpgt.pte_size = pd.pte_size;
        g_amd_state.gpgt.map_size = pd.size;
        g_amd_state.gpgt.gpu_offset = pd.gpu_offset;
        g_amd_state.gpgt.dev_ptr = reinterpret_cast<void*>(pd.gpu_va);
        g_amd_state.gpgt.valid = true;
        g_amd_state.gpgt.is_flat = false;

        LOG_INFO("expose_usr_pgt: PD BO fallback: dev_ptr=%p map_size=0x%llx "
                 "gpu_offset=0x%llx pd_addr=0x%llx levels=%u",
                 g_amd_state.gpgt.dev_ptr,
                 (unsigned long long)g_amd_state.gpgt.map_size,
                 (unsigned long long)pd.gpu_offset,
                 (unsigned long long)g_amd_state.gpgt.pd_addr,
                 g_amd_state.gpgt.num_levels);
        return HalResult::SUCCESS;
    }
}

// =========================================================================
// tlb_flush — trigger TLB invalidation for a VA range
//
// AMD TLB flushing can be done via:
//   1. debugfs moon_mmio_target (write "flush <va> <size>")
//   2. AMDGPU GEM VA ioctl with AMDGPU_VA_OP_REPLACE (forces re-walk)
//   3. Direct PM4 INVALIDATE_TLBS packet via KIQ (for GPU-side flush)
//
// For the host-side HAL path, we use approach (2) which is the simplest
// and most reliable. The PM4 path is used by the self-healing kernel.
// =========================================================================
HalResult tlb_flush(int fd_uvm, const AmdUuid& /*uuid*/, U64 /*gpuAttributesCount*/,
                    U64 base, U64 length, U64 /*offset*/, U64 page_size) {
    if (base == 0 || length == 0 || page_size == 0) {
        return HalResult::ERR_INVALID_PARAM;
    }

    // Ensure backend state is initialized
    HalResult hr = init_backend_state(&g_amd_state);
    if (hr != HalResult::SUCCESS) return hr;

    struct {
        uint64_t return_pointer;
        uint32_t return_size;
        uint32_t query;
        uint64_t va_start;
        uint64_t va_size;
    } flush_query = {};
    uint64_t flush_ack = 0;

    flush_query.return_pointer = reinterpret_cast<uint64_t>(&flush_ack);
    flush_query.return_size = sizeof(flush_ack);
    flush_query.query = AMDGPU_INFO_MOON_TLB_FLUSH;
    flush_query.va_start = base;
    flush_query.va_size = length;

    if (ioctl(fd_uvm, DRM_IOCTL_AMDGPU_INFO, &flush_query) != 0) {
        LOG_ERROR("tlb_flush: AMDGPU_INFO_MOON_TLB_FLUSH failed: %s "
                  "(base=0x%llx length=0x%llx page_size=0x%llx)",
                  strerror(errno),
                  (unsigned long long)base,
                  (unsigned long long)length,
                  (unsigned long long)page_size);
        return HalResult::ERR_IOCTL_FAILED;
    }

    /* Success path is intentionally quiet; failures remain LOG_ERROR above. */
    return HalResult::SUCCESS;
}

HalResult query_pte_template(int fd_ctl, Handle mem, U64 page_size, U32 leaf_level,
                             U32 map_flags, PteTemplate* out_template) {
    if (fd_ctl < 0 || mem == 0 || page_size == 0 || out_template == nullptr) {
        return HalResult::ERR_INVALID_PARAM;
    }

    drm_amdgpu_info_moon_pte_template tpl = {};
    if (!query_pte_template_ioctl(fd_ctl, mem, page_size, leaf_level, map_flags, &tpl)) {
        LOG_ERROR("query_pte_template: AMDGPU_INFO_MOON_PTE_TEMPLATE failed for handle=%u leaf_level=%u page_size=0x%llx: %s",
                  mem, leaf_level, (unsigned long long)page_size, strerror(errno));
        return HalResult::ERR_IOCTL_FAILED;
    }

    out_template->addr = tpl.addr;
    out_template->flags = tpl.flags;
    out_template->first_qword = tpl.first_qword;
    out_template->stride_qword = tpl.stride_qword;
    out_template->leaf_level = tpl.leaf_level;
    return HalResult::SUCCESS;
}

// =========================================================================
// Accessor for the global AMD backend state (used by umd.cc)
// =========================================================================
AmdBackendState* get_backend_state() {
    return &g_amd_state;
}

}  // namespace hal
}  // namespace amd
}  // namespace pagemold
}  // namespace moonbright
