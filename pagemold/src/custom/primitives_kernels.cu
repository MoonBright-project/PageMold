#include <cstdint>

#include <cuda_runtime.h>

#include "primitives.cuh"

namespace moonbright {
namespace pagemold {
namespace custom {

__global__ void pte_pop_kernel(uint64_t* gPGT, const uint64_t* pfns,
                               size_t start_va_idx, size_t num_pages,
                               uint32_t page_shift, uint64_t flags) {
    size_t tid = (static_cast<size_t>(blockIdx.x) << kPteBlockShift) | threadIdx.x;
    if (tid < num_pages) {
        gPGT[start_va_idx + tid] = (pfns[tid] << page_shift) | flags;
    }
}

__global__ void pte_pop_contig_kernel(uint64_t* gPGT, size_t start_va_idx,
                                      size_t num_pages, uint64_t base_pfn,
                                      uint32_t page_shift, uint64_t flags) {
    size_t tid = (static_cast<size_t>(blockIdx.x) << kPteBlockShift) | threadIdx.x;
    if (tid >= num_pages) {
        return;
    }
    gPGT[start_va_idx + tid] = ((base_pfn + tid) << page_shift) | flags;
}

__global__ void pte_fill_kernel(uint64_t* gPGT, const uint64_t* pte_payload,
                                size_t start_va_idx, size_t num_pages,
                                uint32_t entry_qwords) {
    size_t tid = (static_cast<size_t>(blockIdx.x) << kPteBlockShift) | threadIdx.x;
    if (tid < num_pages) {
        const size_t dst_base = (start_va_idx + tid) * entry_qwords;
        const size_t src_base = tid * entry_qwords;
        for (uint32_t w = 0; w < entry_qwords; ++w) {
            gPGT[dst_base + w] = pte_payload[src_base + w];
        }
    }
}

__global__ void write_value32_kernel(uint32_t* dst, uint32_t value) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        __threadfence_system();
        *reinterpret_cast<volatile uint32_t*>(dst) = value;
    }
}

cudaError_t pte_pop(uint64_t* gPGT, const uint64_t* pfns, size_t start_va_idx,
                    size_t num_pages, uint32_t page_shift, uint64_t flags,
                    cudaStream_t stream) {
    int blocks = static_cast<int>((num_pages + kPteBlockSize - 1) >> kPteBlockShift);
    pte_pop_kernel<<<blocks, kPteBlockSize, 0, stream>>>(
        gPGT, pfns, start_va_idx, num_pages, page_shift, flags);
    return cudaPeekAtLastError();
}

cudaError_t pte_pop_contig(uint64_t* gPGT, size_t start_va_idx,
                           size_t num_pages, uint64_t base_pfn,
                           uint32_t page_shift, uint64_t flags,
                           cudaStream_t stream) {
    int blocks = static_cast<int>((num_pages + kPteBlockSize - 1) >> kPteBlockShift);
    pte_pop_contig_kernel<<<blocks, kPteBlockSize, 0, stream>>>(
        gPGT, start_va_idx, num_pages, base_pfn, page_shift, flags);
    return cudaPeekAtLastError();
}

cudaError_t pte_fill(uint64_t* gPGT, const uint64_t* pte_payload,
                     size_t start_va_idx, size_t num_pages,
                     cudaStream_t stream, uint32_t entry_qwords) {
    int blocks = static_cast<int>((num_pages + kPteBlockSize - 1) >> kPteBlockShift);
    pte_fill_kernel<<<blocks, kPteBlockSize, 0, stream>>>(
        gPGT, pte_payload, start_va_idx, num_pages, entry_qwords);
    return cudaPeekAtLastError();
}

cudaError_t write_value32(uint32_t* dst, uint32_t value, cudaStream_t stream) {
    write_value32_kernel<<<1, 1, 0, stream>>>(dst, value);
    return cudaPeekAtLastError();
}

}  // namespace custom
}  // namespace pagemold
}  // namespace moonbright
