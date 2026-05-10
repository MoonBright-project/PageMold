#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef PAGEMOLD_USE_HIP
#include <hip/hip_runtime_api.h>
using CUdeviceptr = hipDeviceptr_t;
using CUstream = hipStream_t;
#else
#include "cuda.h"
#endif

namespace moonbright {
namespace pagemold {
namespace umd {

enum class Status {
    kSuccess = 0,
    kInvalidParam,
    kNotImplemented,
    kDriverError,
    kInternalError
};

enum class ApiMode {
    kAuto = 0,
    kRaw,
    kRuntimeCompatible
};

enum class MemBackingKind {
    kPayload = 0,
    kPfn,
    kContigRun
};

struct ErrorInfo {
    Status code = Status::kSuccess;
    const char* message = "";
};

struct MapProfileInfo {
    bool valid = false;
    double host_total_us = 0.0;
    double host_launch_us = 0.0;
    double host_sync_us = 0.0;
    double gpu_kernel_us = -1.0;
    bool used_dedicated_stream = false;
    bool do_tlb_flush = false;

    // Finer-grained host-side breakdown for map path analysis.
    double ensure_range_us = 0.0;
    double export_pgt_us = 0.0;
    double scratch_us = 0.0;
    double payload_h2d_us = 0.0;
    double tlb_flush_us = 0.0;
    size_t map_pages = 0;
    size_t entry_qwords = 0;
    bool contig_path = false;
};

const ErrorInfo& GetLastError();
void ClearLastError();
bool GetLastMapProfile(MapProfileInfo* out);

Status InitForDevice(int device_ordinal);

// Process-wide API mode control to prevent mixing raw and runtime-compatible
// call paths in one run.
Status MemSetApiMode(ApiMode mode);
ApiMode MemGetApiMode();

// Internal call-context hint used by core/wrapper path.
void MemSetRuntimeCompatibleContext(bool enabled);
bool MemIsRuntimeCompatibleContext();

struct MemHandle {
    size_t size_bytes = 0;
    size_t page_size = 0;
    size_t pte_size = 8;
    uint64_t pte_flags = 0;
    uint64_t backend_handle = 0;
    MemBackingKind backing_kind = MemBackingKind::kPayload;
    uint64_t contig_base_pfn = 0;
    size_t contig_page_count = 0;
    uint64_t contig_first_qwords[2] = {0, 0};
    uint64_t contig_stride_qwords[2] = {0, 0};
    // Generic per-leaf payload consumed by MemMapPtePop*.
    // NVIDIA currently stores RM-built PTE qwords here; other backends may
    // store PFN-derived payloads.
    std::vector<uint64_t> map_payload_qwords;
    // Optional host-side copy of the backend PTE payload.
    std::vector<uint64_t> host_pte_qwords;

    MemHandle() = default;
    MemHandle(const MemHandle&) = delete;
    MemHandle& operator=(const MemHandle&) = delete;
    MemHandle(MemHandle&&) = default;
    MemHandle& operator=(MemHandle&&) = default;
};

struct MemMapOptions {
    bool allow_overwrite = false;
    bool do_tlb_flush = true;
};

// Reserve VA range only. By default this may install a runtime-visible dummy
// mapping for CUDA runtime interop; see backend behavior for details.
Status MemAddressReserve(size_t size_bytes, size_t alignment, CUdeviceptr* out_va);
Status MemAddressReserveEx(size_t size_bytes, size_t alignment, bool map_dummy_for_cuda_runtime,
                           CUdeviceptr* out_va);

Status MemAddressFree(CUdeviceptr va, size_t size_bytes);

// Explicit eager PT creation entrypoint.
Status MemPageTableEagerCreate(CUdeviceptr va, size_t size_bytes, size_t page_size);

// Export user-visible GPU page-table VA for user-managed leaf updates (OSDI path).
Status MemExportUserPageTable(CUdeviceptr va, size_t size_bytes, const MemHandle& handle,
                              CUdeviceptr* out_gpgt_va, size_t* out_gpgt_map_size);

// Create memory object with pre-built RM PTE payload for pte_fill path.
Status MemCreateWithPTE(size_t size_bytes, size_t page_size, MemHandle* out_handle);
// Create memory object with raw PFN payload for pte_pop path.
Status MemCreateWithPFN(size_t size_bytes, size_t page_size, MemHandle* out_handle);
// Create memory object backed by a single contiguous physical run descriptor.
Status MemCreateContig(size_t size_bytes, size_t page_size, MemHandle* out_handle);
Status MemRelease(MemHandle* handle);
Status MemHandleClone(const MemHandle& src, MemHandle* dst);

// OSDI path: async map via user-PGT leaf update.
Status MemMapAsync(CUdeviceptr va, size_t size_bytes, const MemHandle& handle,
                   size_t handle_offset_pages, CUstream stream,
                   const MemMapOptions& options);

// User-PGT leaf update path (kernel pte_pop).
Status MemMapPtePop(CUdeviceptr va, size_t size_bytes, const MemHandle& handle,
                    size_t handle_offset_pages, const MemMapOptions& options);
// Contiguous-run specialization: generate per-page leaf PTEs on GPU from
// base_pfn + page offset instead of copying prebuilt payloads from host.
Status MemMapPtePopContig(CUdeviceptr va, size_t size_bytes, const MemHandle& handle,
                          size_t handle_offset_pages, const MemMapOptions& options);
Status MemMapPtePopAsync(CUdeviceptr va, size_t size_bytes, const MemHandle& handle,
                         size_t handle_offset_pages, CUstream stream,
                         const MemMapOptions& options);

// OSDI path: kernel-zero leaf entries.
Status MemUnmap(CUdeviceptr va, size_t size_bytes, bool do_tlb_flush);
Status MemUnmapAsync(CUdeviceptr va, size_t size_bytes, CUstream stream,
                     bool do_tlb_flush);
Status MemTlbFlush(CUdeviceptr va, size_t size_bytes, size_t page_size);
Status MemTestCrossSem(CUstream stream, uint32_t signal_value);

// Raw copy path for PageMold-managed VA regions.
// NVIDIA backend is expected to use direct KMD/UVM ioctls (not cuMemcpy).
Status MemCopyH2D(CUdeviceptr dst, const void* src, size_t size_bytes);
Status MemCopyD2H(void* dst, CUdeviceptr src, size_t size_bytes);
Status MemCopyD2D(CUdeviceptr dst, CUdeviceptr src, size_t size_bytes);
Status MemCopyH2DAsync(CUdeviceptr dst, const void* src, size_t size_bytes, CUstream stream);
Status MemCopyD2HAsync(void* dst, CUdeviceptr src, size_t size_bytes, CUstream stream);
Status MemCopyD2DAsync(CUdeviceptr dst, CUdeviceptr src, size_t size_bytes, CUstream stream);

const std::vector<uint64_t>& MemHandleGetMapPayload(const MemHandle& handle);
const std::vector<uint64_t>& MemHandleGetHostPtePayload(const MemHandle& handle);

}  // namespace umd
}  // namespace pagemold
}  // namespace moonbright
