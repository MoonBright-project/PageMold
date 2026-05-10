#include <hip/hip_runtime.h>
#include <xf86drm.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <sys/ioctl.h>
#include <unistd.h>
#include <vector>

#include <libdrm/amdgpu_drm.h>

#ifndef AMDGPU_INFO_MOON_BOOTSTRAP_MAP
#define AMDGPU_INFO_MOON_BOOTSTRAP_MAP 0x5B
#endif

struct moon_drm_amdgpu_info_bootstrap_map {
    uint64_t gpgt_va;
    uint64_t target_va;
    uint64_t target_size;
};

struct moon_drm_amdgpu_info_bootstrap_out {
    uint32_t num_leaves;
    uint32_t entries_per_leaf;
    uint64_t leaf_coverage_bytes;
    uint32_t leaf_level;
    uint32_t pad;
};

struct moon_drm_amdgpu_info {
    uint64_t return_pointer;
    uint32_t return_size;
    uint32_t query;
    union {
        struct {
            uint32_t id;
            uint32_t pad;
        } mode_crtc;
        struct {
            uint32_t type;
            uint32_t ip_instance;
        } query_hw_ip;
        struct {
            uint32_t dword_offset;
            uint32_t count;
            uint32_t instance;
            uint32_t flags;
        } read_mmr_reg;
        struct drm_amdgpu_query_fw query_fw;
        struct {
            uint32_t type;
            uint32_t offset;
        } vbios_info;
        struct {
            uint32_t type;
        } sensor_info;
        struct {
            uint32_t type;
        } video_cap;
        moon_drm_amdgpu_info_bootstrap_map moon_bootstrap_map;
    };
};

#undef DRM_IOCTL_AMDGPU_INFO
#define DRM_IOCTL_AMDGPU_INFO DRM_IOW(DRM_COMMAND_BASE + DRM_AMDGPU_INFO, struct moon_drm_amdgpu_info)

#define CHECK_HIP(cmd)                                                          \
    do {                                                                        \
        hipError_t err__ = (cmd);                                               \
        if (err__ != hipSuccess) {                                              \
            std::cerr << "HIP Error: " << hipGetErrorString(err__)              \
                      << " at " << __LINE__ << std::endl;                       \
            return 1;                                                           \
        }                                                                       \
    } while (0)

__global__ void snapshot_shadow_kernel(uint64_t src_addr, uint64_t *dst, int count) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        const uint64_t *src = reinterpret_cast<const uint64_t *>(src_addr);
        dst[idx] = src[idx];
    }
}

int main() {
    hipError_t herr = hipInit(0);
    if (herr != hipSuccess) {
        std::printf("SKIP: hipInit failed: %d\n", static_cast<int>(herr));
        return 77;
    }

    herr = hipSetDevice(0);
    if (herr != hipSuccess) {
        std::printf("SKIP: hipSetDevice failed: %d\n", static_cast<int>(herr));
        return 77;
    }

    size_t target_size = 4 * 1024 * 1024;
    hipDeviceptr_t target_va = nullptr;
    hipMemGenericAllocationHandle_t target_handle = {};
    hipMemAllocationProp prop = {};
    prop.type = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id = 0;

    CHECK_HIP(hipMemCreate(&target_handle, target_size, &prop, 0));
    CHECK_HIP(hipMemAddressReserve(&target_va, target_size, 0, nullptr, 0));
    CHECK_HIP(hipMemMap(target_va, target_size, 0, target_handle, 0));

    hipMemAccessDesc access_desc = {};
    access_desc.location.type = hipMemLocationTypeDevice;
    access_desc.location.id = 0;
    access_desc.flags = hipMemAccessFlagsProtReadWrite;
    CHECK_HIP(hipMemSetAccess(target_va, target_size, &access_desc, 1));

    std::vector<uint8_t> h_data(target_size, 0xAA);
    CHECK_HIP(hipMemcpyHtoD(target_va, h_data.data(), target_size));

    hipDeviceptr_t gpgt_va = nullptr;
    constexpr size_t gpgt_reserve = 1024ull * 1024ull * 1024ull;
    constexpr uint64_t forced_gpgt_va = 0x100000000000ULL;
    std::vector<uint64_t> shadow_data(512, 0);
    uint64_t *d_shadow = nullptr;

    CHECK_HIP(hipMemAddressReserve(&gpgt_va, gpgt_reserve, 0x200000,
                                   reinterpret_cast<void *>(forced_gpgt_va), 0));
    CHECK_HIP(hipMalloc(&d_shadow, shadow_data.size() * sizeof(uint64_t)));

    std::cout << "[5] Target VA: " << std::hex << reinterpret_cast<uint64_t>(target_va)
              << " gPGT VA: " << forced_gpgt_va << std::dec << std::endl;

    int fd = open("/dev/dri/renderD128", O_RDWR);
    if (fd < 0) {
        std::perror("Failed to open renderD128");
        return 77;
    }

    moon_drm_amdgpu_info info = {};
    moon_drm_amdgpu_info_bootstrap_out out = {};
    info.return_pointer = reinterpret_cast<uint64_t>(&out);
    info.return_size = sizeof(out);
    info.query = AMDGPU_INFO_MOON_BOOTSTRAP_MAP;
    info.moon_bootstrap_map.gpgt_va = reinterpret_cast<uintptr_t>(gpgt_va);
    info.moon_bootstrap_map.target_va = reinterpret_cast<uintptr_t>(target_va);
    info.moon_bootstrap_map.target_size = static_cast<uint64_t>(target_size);

    std::cout << "[5] Calling BOOTSTRAP_MAP ioctl..." << std::endl;
    if (ioctl(fd, DRM_IOCTL_AMDGPU_INFO, &info) < 0) {
        std::perror("BOOTSTRAP_MAP failed");
        close(fd);
        return 1;
    }

    std::cout << "[5] BOOTSTRAP_MAP Success!" << std::endl;
    std::cout << "    Leaves: " << out.num_leaves << " Level: " << out.leaf_level << std::endl;

    hipLaunchKernelGGL(snapshot_shadow_kernel,
                       dim3((shadow_data.size() + 255) / 256),
                       dim3(256), 0, 0,
                       reinterpret_cast<uint64_t>(gpgt_va),
                       d_shadow,
                       static_cast<int>(shadow_data.size()));
    CHECK_HIP(hipGetLastError());
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpyDtoH(shadow_data.data(),
                            reinterpret_cast<hipDeviceptr_t>(d_shadow),
                            shadow_data.size() * sizeof(uint64_t)));

    bool found_content = false;
    for (int i = 0; i < 16; ++i) {
        if (shadow_data[i] != 0 && shadow_data[i] != 0xFFFFFFFFFFFFFFFFULL) {
            std::cout << "Shadow PTE[" << i << "] = 0x" << std::hex << shadow_data[i]
                      << std::dec << std::endl;
            found_content = true;
        }
    }

    if (!found_content) {
        std::cout << "FAILURE: gPGT shadow window read back zeros or FFs." << std::endl;
        close(fd);
        CHECK_HIP(hipFree(d_shadow));
        CHECK_HIP(hipMemUnmap(target_va, target_size));
        CHECK_HIP(hipMemRelease(target_handle));
        CHECK_HIP(hipMemAddressFree(target_va, target_size));
        CHECK_HIP(hipMemAddressFree(gpgt_va, gpgt_reserve));
        return 1;
    }

    std::cout << "SUCCESS: gPGT shadow window is active and reading target page tables!" << std::endl;

    close(fd);
    CHECK_HIP(hipFree(d_shadow));
    CHECK_HIP(hipMemUnmap(target_va, target_size));
    CHECK_HIP(hipMemRelease(target_handle));
    CHECK_HIP(hipMemAddressFree(target_va, target_size));
    CHECK_HIP(hipMemAddressFree(gpgt_va, gpgt_reserve));
    return 0;
}
