#pragma once

#include <cstddef>
#include <cstdint>

#include <hip/hip_runtime.h>

namespace moonbright {
namespace pagemold {
namespace custom {

// AMD GFX9 PTE flag definitions
constexpr uint64_t kPteFlagValid     = 0x1;           // bit 0: valid
constexpr uint64_t kPteFlagSystem    = (1ULL << 1);   // bit 1: system
constexpr uint64_t kPteFlagSnooped   = (1ULL << 2);   // bit 2: snooped
constexpr uint64_t kPteFlagRead      = (1ULL << 5);   // bit 5: read
constexpr uint64_t kPteFlagWrite     = (1ULL << 6);   // bit 6: write
constexpr uint64_t kPteFlagReadWrite = 0x64;           // snooped | read | write
constexpr uint64_t kPteDefaultFlags  = kPteFlagValid | kPteFlagSnooped |
                                       kPteFlagRead  | kPteFlagWrite;

inline uint32_t PageShiftFromSize(size_t page_size) {
    uint32_t shift = 0;
    while ((1ULL << shift) < page_size && shift < 63) {
        ++shift;
    }
    return shift;
}

hipError_t pte_pop(uint64_t* gPGT, const uint64_t* pfns, size_t start_va_idx,
                   size_t num_pages, uint32_t page_shift, uint64_t flags,
                   hipStream_t stream, uint32_t entry_qwords = 1);
hipError_t pte_pop_inline_single(uint64_t* gPGT, size_t start_va_idx,
                                 uint64_t q0, uint64_t q1,
                                 hipStream_t stream, uint32_t entry_qwords = 1);
hipError_t pte_pop_contig(uint64_t* gPGT, size_t start_va_idx,
                          size_t num_pages, uint64_t first_q0,
                          uint64_t first_q1, uint64_t stride_q0,
                          uint64_t stride_q1, hipStream_t stream,
                          uint32_t entry_qwords = 1);
hipError_t copy_qwords(const uint64_t* src, uint64_t* dst, size_t count,
                       hipStream_t stream);
hipError_t write_value32(uint32_t* dst, uint32_t value, hipStream_t stream);

void build_ptes(const uint64_t* pfns, uint64_t* ptes, size_t num_pages,
                uint32_t page_shift, uint64_t flags, hipStream_t stream);

}  // namespace custom
}  // namespace pagemold
}  // namespace moonbright
