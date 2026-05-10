#include <cstdint>
#include <hip/hip_runtime.h>
#include "primitives.hip.h"

namespace moonbright {
namespace pagemold {
namespace custom {

__global__ void pte_pop_kernel(uint64_t* gPGT, const uint64_t* pfn_buffer,
                               size_t start_va_idx, size_t num_pages,
                               uint32_t page_shift, uint64_t flags,
                               uint32_t entry_qwords) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_pages) {
        const size_t dst_base = (start_va_idx + tid) * entry_qwords;
        const size_t src_base = tid * entry_qwords;
        if (entry_qwords == 1 && (page_shift != 0 || flags != 0)) {
            uint64_t pfn = pfn_buffer[tid];
            uint64_t pte = (pfn << page_shift) | flags;
            gPGT[start_va_idx + tid] = pte;
            return;
        }
        for (uint32_t w = 0; w < entry_qwords; ++w) {
            gPGT[dst_base + w] = pfn_buffer[src_base + w];
        }
    }
}

__global__ void pte_pop_inline_single_kernel(uint64_t* gPGT, size_t start_va_idx,
                                             uint64_t q0, uint64_t q1,
                                             uint32_t entry_qwords) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const size_t dst_base = start_va_idx * entry_qwords;
    gPGT[dst_base] = q0;
    if (entry_qwords > 1) {
        gPGT[dst_base + 1] = q1;
    }
}

__global__ void pte_pop_contig_kernel(uint64_t* gPGT, size_t start_va_idx,
                                      size_t num_pages, uint64_t first_q0,
                                      uint64_t first_q1, uint64_t stride_q0,
                                      uint64_t stride_q1, uint32_t entry_qwords) {
    size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_pages) return;
    const size_t dst_base = (start_va_idx + tid) * entry_qwords;
    gPGT[dst_base] = first_q0 + tid * stride_q0;
    if (entry_qwords > 1) {
        gPGT[dst_base + 1] = first_q1 + tid * stride_q1;
    }
}

__global__ void build_ptes_kernel(const uint64_t* pfns, uint64_t* ptes,
                                  size_t n, uint32_t page_shift, uint64_t flags) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        uint64_t pfn = pfns[idx];
        uint64_t pte_val = (pfn << page_shift) | flags;
        ptes[idx] = pte_val;
    }
}

__global__ void copy_qwords_kernel(const uint64_t* src, uint64_t* dst, size_t count) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = src[idx];
    }
}

__global__ void write_value32_kernel(uint32_t* dst, uint32_t value) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        __threadfence_system();
        *reinterpret_cast<volatile uint32_t*>(dst) = value;
    }
}

hipError_t pte_pop(uint64_t* gPGT, const uint64_t* pfns, size_t start_va_idx,
                   size_t num_pages, uint32_t page_shift, uint64_t flags,
                   hipStream_t stream, uint32_t entry_qwords) {
    int threads_per_block = 256;
    int blocks = (num_pages + threads_per_block - 1) / threads_per_block;
    pte_pop_kernel<<<blocks, threads_per_block, 0, stream>>>(
        gPGT, pfns, start_va_idx, num_pages, page_shift, flags, entry_qwords);
    return hipPeekAtLastError();
}

hipError_t pte_pop_inline_single(uint64_t* gPGT, size_t start_va_idx,
                                 uint64_t q0, uint64_t q1,
                                 hipStream_t stream, uint32_t entry_qwords) {
    pte_pop_inline_single_kernel<<<1, 1, 0, stream>>>(gPGT, start_va_idx, q0, q1, entry_qwords);
    return hipPeekAtLastError();
}

hipError_t pte_pop_contig(uint64_t* gPGT, size_t start_va_idx,
                          size_t num_pages, uint64_t first_q0,
                          uint64_t first_q1, uint64_t stride_q0,
                          uint64_t stride_q1, hipStream_t stream,
                          uint32_t entry_qwords) {
    int threads_per_block = 256;
    int blocks = static_cast<int>((num_pages + threads_per_block - 1) / threads_per_block);
    pte_pop_contig_kernel<<<blocks, threads_per_block, 0, stream>>>(
        gPGT, start_va_idx, num_pages, first_q0, first_q1, stride_q0, stride_q1, entry_qwords);
    return hipPeekAtLastError();
}

hipError_t copy_qwords(const uint64_t* src, uint64_t* dst, size_t count,
                       hipStream_t stream) {
    int threads_per_block = 256;
    int blocks = static_cast<int>((count + threads_per_block - 1) / threads_per_block);
    copy_qwords_kernel<<<blocks, threads_per_block, 0, stream>>>(src, dst, count);
    return hipPeekAtLastError();
}

hipError_t write_value32(uint32_t* dst, uint32_t value, hipStream_t stream) {
    write_value32_kernel<<<1, 1, 0, stream>>>(dst, value);
    return hipPeekAtLastError();
}

void build_ptes(const uint64_t* pfns, uint64_t* ptes, size_t num_pages,
                uint32_t page_shift, uint64_t flags, hipStream_t stream) {
    int threads_per_block = 256;
    int blocks = (num_pages + threads_per_block - 1) / threads_per_block;
    build_ptes_kernel<<<blocks, threads_per_block, 0, stream>>>(
        pfns, ptes, num_pages, page_shift, flags);
    (void)hipPeekAtLastError();
}

}  // namespace custom
}  // namespace pagemold
}  // namespace moonbright
