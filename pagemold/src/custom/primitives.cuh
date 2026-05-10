#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace moonbright {
namespace pagemold {
namespace custom {

constexpr uint64_t kPteFlagValid = 0x1;
constexpr uint64_t kPteFlagReadWrite = 0x2;
constexpr uint64_t kDefaultPteFlags = kPteFlagValid | kPteFlagReadWrite;

constexpr int kPteBlockSize = 64;
constexpr int kPteBlockShift = 6;

inline uint32_t PageShiftFromSize(size_t page_size) {
    uint32_t shift = 0;
    while ((1ULL << shift) < page_size && shift < 63) {
        ++shift;
    }
    return shift;
}

// Construct PTEs on GPU from raw PFNs: pte = (pfn << page_shift) | flags.
// Single qword output per page. Used by MemMapPtePop (paper §3.1 pte_pop).
cudaError_t pte_pop(uint64_t* gPGT, const uint64_t* pfns, size_t start_va_idx,
                    size_t num_pages, uint32_t page_shift, uint64_t flags,
                    cudaStream_t stream);

// Contiguous-run specialization: pte[i] = ((base_pfn + i) << page_shift) | flags.
// No H2D copy — PFN arithmetic + PTE construction as kernel parameters.
cudaError_t pte_pop_contig(uint64_t* gPGT, size_t start_va_idx,
                           size_t num_pages, uint64_t base_pfn,
                           uint32_t page_shift, uint64_t flags,
                           cudaStream_t stream);

// Copy pre-built PTE payloads from device buffer to gPGT.
// Used by MemMapPteFill for RM-built opaque PTEs (supports multi-qword entries).
cudaError_t pte_fill(uint64_t* gPGT, const uint64_t* pte_payload,
                     size_t start_va_idx, size_t num_pages,
                     cudaStream_t stream, uint32_t entry_qwords = 1);

cudaError_t write_value32(uint32_t* dst, uint32_t value, cudaStream_t stream);

}  // namespace custom
}  // namespace pagemold
}  // namespace moonbright
