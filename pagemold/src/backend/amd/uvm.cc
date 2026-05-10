/*
 * uvm.cc — AMD UVM-equivalent layer for PageMold.
 *
 * AMD Architecture Note:
 * ----------------------
 * Unlike NVIDIA which has a dedicated UVM (Unified Virtual Memory) kernel driver
 * (/dev/nvidia-uvm) with its own ioctl interface for page table management,
 * AMD GPU memory management is handled by the unified amdgpu kernel driver.
 *
 * On AMD:
 *   - VA reservation: done via KFD ioctls or HIP VMM API (hipMemAddressReserve)
 *   - Page table creation: managed internally by amdgpu_vm in the kernel driver
 *   - Page table exposure: via custom MOON ioctls (AMDGPU_INFO_MOON_PD_BO 0x58)
 *   - TLB flush: implicit via BO update paths, or explicit via PM4 INVALIDATE_TLBS
 *   - Memory allocation: DRM GEM create ioctls
 *
 * Therefore, this file remains minimal. All functionality that would be in a
 * separate UVM driver on NVIDIA is handled by:
 *   - hal.cc (DRM/KFD ioctl wrappers)
 *   - umd.cc (user-mode driver logic using HIP + HAL)
 *
 * If AMD introduces a dedicated UVM-like subsystem in the future, this is
 * where that integration would go.
 */

#include "backend/amd/uvm.h"

#include "logger/logger.h"

namespace moonbright {
namespace pagemold {
namespace amd {

// No additional UVM functionality needed for AMD.
// See hal.cc and umd.cc for the full implementation.

}  // namespace amd
}  // namespace pagemold
}  // namespace moonbright
