
#pragma once

#include <cstdint>
#include <vector>
#include <cstddef>

// =============================================================================
// Platform-Specific Type Definitions
// =============================================================================

#ifdef USE_ROCM
    // --- AMD ROCm (HIP) ---
    // HIP 接口通常使用 void* 作为设备指针
    using DevicePtr = void*;
    
    // AMD 显存句柄 (KFD buffer handle 等，视具体实现而定)
    using DeviceMemHandle = uint64_t; 
    
    // 默认页大小 (AMD GPU 通常支持混合页大小，这里定义基础大小)
    constexpr size_t HAL_PAGE_SIZE = 4096;
    constexpr size_t HAL_PAGE_SHIFT = 12;

#else
    // --- NVIDIA CUDA ---
    // CUDA Driver API (VMM) 使用 CUdeviceptr，本质是 unsigned long long
    using DevicePtr = unsigned long long; 
    
    // NVIDIA 显存句柄 (CUmemGenericAllocationHandle)
    using DeviceMemHandle = unsigned long long;
    
    // NVIDIA VMM 默认页大小
    constexpr size_t HAL_PAGE_SIZE = 4096;
    constexpr size_t HAL_PAGE_SHIFT = 12;
#endif

namespace pagemold {
namespace driver {

/**
 * @brief Hardware Abstraction Layer (HAL) for GPU Memory Management.
 * * 这一层定义了所有后端 (Backend) 必须实现的标准接口。
 * 实现文件位于:
 * - src/backend/nv/driver_impl.cc (NVIDIA)
 * - src/backend/amd/driver_impl.cc (AMD)
 */

// =============================================================================
// 1. Context & Initialization (Control Plane)
// =============================================================================

/**
 * @brief 初始化驱动上下文和必要的硬件资源。
 * * 对于 NVIDIA: 初始化 CUDA Driver, 打开 /dev/nvidiactl, 获取 Root Page Table Handle。
 * 对于 AMD: 初始化 HIP/KFD 上下文。
 * * @param device_id 目标 GPU 设备 ID (默认 0)
 * @return int 0 表示成功，非 0 表示错误码
 */
int init_context(int device_id = 0);

// =============================================================================
// 2. Physical Memory Management (Control Plane)
// =============================================================================

/**
 * @brief 批量申请物理页 (Physical Page Frames)。
 * * 对应 PageMold 论文中的 "Physical Page Pool"。
 * 这些页面此时处于“游离”状态，尚未映射到任何虚拟地址。
 * * @param num_pages 需要申请的页数量
 * @param out_pfns  [Output] 存储分配到的 PFN (Physical Frame Number) 或物理地址
 * @return int 0 on success
 */
int alloc_physical_pages(size_t num_pages, std::vector<uint64_t>& out_pfns);

/**
 * @brief 释放物理页。
 * * @param pfns 需要释放的 PFN 列表
 * @return int 0 on success
 */
int free_physical_pages(const std::vector<uint64_t>& pfns);

// =============================================================================
// 3. Virtual Address Management (Control Plane)
// =============================================================================

/**
 * @brief 预留一段虚拟地址空间 (VA Range)。
 * * 对应 DEFT 论文中的 "Always-Fresh VA" 策略或 PageMold 的 VMM Reserve。
 * 这段地址仅仅是预留了位置，尚未有物理内存（Backing Store）。
 * * @param size_bytes 预留大小 (必须对齐)
 * @param alignment  对齐要求
 * @param out_va     [Output] 预留的起始虚拟地址
 * @return int 0 on success
 */
int reserve_va_range(size_t size_bytes, size_t alignment, DevicePtr& out_va);

// =============================================================================
// 4. Mapping Operations (Data Plane / Critical Path)
// =============================================================================

/**
 * @brief 核心操作：在 GPU 上构建页表映射 (Map PFNs to VA)。
 * * 这是 PageMold 的核心魔法所在。
 * 实现必须尽可能快，通常通过 Launch 一个特定的 CUDA Kernel 来并行写入 PTE。
 * * @param va_base  起始虚拟地址 (必须已通过 reserve_va_range 预留)
 * @param pfns     物理页列表 (必须已通过 alloc_physical_pages 分配)
 * @return int 0 on success
 */
int map_gpu_pages(DevicePtr va_base, const std::vector<uint64_t>& pfns);

/**
 * @brief 解除映射 (Unmap) 并处理 TLB Invalidation。
 * * 对应 DEFT 论文中的 "Deferred TLB Coherence"。
 * 实现可以选择立即 Flush TLB，或者标记为 Lazy Flush。
 * * @param va_base 起始虚拟地址
 * @param size    解除映射的大小
 * @return int 0 on success
 */
int unmap_gpu_pages(DevicePtr va_base, size_t size);

} // namespace driver
} // namespace pagemold
#pragma once

#include <cstdint>
#include <vector>
#include <cstddef>

// =============================================================================
// Platform-Specific Type Definitions
// =============================================================================

#ifdef USE_ROCM
    // --- AMD ROCm (HIP) ---
    // HIP 接口通常使用 void* 作为设备指针
    using DevicePtr = void*;
    
    // AMD 显存句柄 (KFD buffer handle 等，视具体实现而定)
    using DeviceMemHandle = uint64_t; 
    
    // 默认页大小 (AMD GPU 通常支持混合页大小，这里定义基础大小)
    constexpr size_t HAL_PAGE_SIZE = 4096;
    constexpr size_t HAL_PAGE_SHIFT = 12;

#else
    // --- NVIDIA CUDA ---
    // CUDA Driver API (VMM) 使用 CUdeviceptr，本质是 unsigned long long
    using DevicePtr = unsigned long long; 
    
    // NVIDIA 显存句柄 (CUmemGenericAllocationHandle)
    using DeviceMemHandle = unsigned long long;
    
    // NVIDIA VMM 默认页大小
    constexpr size_t HAL_PAGE_SIZE = 4096;
    constexpr size_t HAL_PAGE_SHIFT = 12;
#endif

namespace pagemold {
namespace driver {

/**
 * @brief Hardware Abstraction Layer (HAL) for GPU Memory Management.
 * * 这一层定义了所有后端 (Backend) 必须实现的标准接口。
 * 实现文件位于:
 * - src/backend/nv/driver_impl.cc (NVIDIA)
 * - src/backend/amd/driver_impl.cc (AMD)
 */

// =============================================================================
// 1. Context & Initialization (Control Plane)
// =============================================================================

/**
 * @brief 初始化驱动上下文和必要的硬件资源。
 * * 对于 NVIDIA: 初始化 CUDA Driver, 打开 /dev/nvidiactl, 获取 Root Page Table Handle。
 * 对于 AMD: 初始化 HIP/KFD 上下文。
 * * @param device_id 目标 GPU 设备 ID (默认 0)
 * @return int 0 表示成功，非 0 表示错误码
 */
int init_context(int device_id = 0);

// =============================================================================
// 2. Physical Memory Management (Control Plane)
// =============================================================================

/**
 * @brief 批量申请物理页 (Physical Page Frames)。
 * * 对应 PageMold 论文中的 "Physical Page Pool"。
 * 这些页面此时处于“游离”状态，尚未映射到任何虚拟地址。
 * * @param num_pages 需要申请的页数量
 * @param out_pfns  [Output] 存储分配到的 PFN (Physical Frame Number) 或物理地址
 * @return int 0 on success
 */
int alloc_physical_pages(size_t num_pages, std::vector<uint64_t>& out_pfns);

/**
 * @brief 释放物理页。
 * * @param pfns 需要释放的 PFN 列表
 * @return int 0 on success
 */
int free_physical_pages(const std::vector<uint64_t>& pfns);

// =============================================================================
// 3. Virtual Address Management (Control Plane)
// =============================================================================

/**
 * @brief 预留一段虚拟地址空间 (VA Range)。
 * * 对应 DEFT 论文中的 "Always-Fresh VA" 策略或 PageMold 的 VMM Reserve。
 * 这段地址仅仅是预留了位置，尚未有物理内存（Backing Store）。
 * * @param size_bytes 预留大小 (必须对齐)
 * @param alignment  对齐要求
 * @param out_va     [Output] 预留的起始虚拟地址
 * @return int 0 on success
 */
int reserve_va_range(size_t size_bytes, size_t alignment, DevicePtr& out_va);

// =============================================================================
// 4. Mapping Operations (Data Plane / Critical Path)
// =============================================================================

/**
 * @brief 核心操作：在 GPU 上构建页表映射 (Map PFNs to VA)。
 * * 这是 PageMold 的核心魔法所在。
 * 实现必须尽可能快，通常通过 Launch 一个特定的 CUDA Kernel 来并行写入 PTE。
 * * @param va_base  起始虚拟地址 (必须已通过 reserve_va_range 预留)
 * @param pfns     物理页列表 (必须已通过 alloc_physical_pages 分配)
 * @return int 0 on success
 */
int map_gpu_pages(DevicePtr va_base, const std::vector<uint64_t>& pfns);


// host_drv_map()

// dev_parallel_map()

// UserCustomMap()
// UserCustomUnMap()
// =============================================================================
// 4. Mapping Operations (The 3 Mapping Strategies)
// =============================================================================

/**
 * @brief Strategy 1: Host-Side Batch Mapping (Safety: High)
 * * [BatchMap]
 * 完全在 CPU 端通过驱动 API (如 cuMemMap) 批量建立映射。
 * 不涉及 GPU 端的页表修改操作。
 * * @param batch_mappings 一组 (VA, PFN, Size) 的映射请求
 */
struct HostMapRequest {
    HalDevicePtr va;
    uint64_t pfn;
    size_t size;
};
HalResult map_on_host(const std::vector<HostMapRequest>& batch_mappings);


/**
 * @brief Strategy 2: Device-Side Parallel Mapping (Safety: System Trusted)
 * * [Paper's Map / PageMold Native]
 * 使用 PageMold 内置的高性能 Kernel (construct_pgt) 并行构建页表。
 * 这是论文中 "Data Plane" 的核心路径。
 * * @param va_base  起始虚拟地址
 * @param pfns     连续的物理页帧数组
 * @param stream   异步流
 */
HalResult map_on_device(HalDevicePtr va_base, 
                        const std::vector<uint64_t>& pfns, 
                        HalStream stream = nullptr);


/**
 * @brief Strategy 3: User-Defined Kernel Mapping (Safety: User Sandbox)
 * * [User Custom Map]
 * 允许用户传入一个自定义的 Kernel (或者 functor) 来定义映射逻辑。
 * 系统负责提供 PFN 资源，用户负责定义 Layout。
 * * @param user_kernel_handle  用户 Kernel 的句柄/指针
 * @param grid_dims           Grid 维度
 * @param block_dims          Block 维度
 * @param args                Kernel 参数包 (void**)
 * @param stream              异步流
 */
HalResult map_via_user_kernel(void* user_kernel_handle,
                              dim3 grid_dims, 
                              dim3 block_dims, 
                              void** args,
                              HalStream stream = nullptr);



/**
 * @brief 解除映射 (Unmap) 并处理 TLB Invalidation。
 * * 对应 DEFT 论文中的 "Deferred TLB Coherence"。
 * 实现可以选择立即 Flush TLB，或者标记为 Lazy Flush。
 * * @param va_base 起始虚拟地址
 * @param size    解除映射的大小
 * @return int 0 on success
 */
int unmap_gpu_pages(DevicePtr va_base, size_t size);

int tlb_flush(DevicePtr va_base, size_t size);

} // namespace driver
} // namespace pagemold