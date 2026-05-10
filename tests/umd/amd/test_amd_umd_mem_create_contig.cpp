#include <cstdio>

#include <hip/hip_runtime_api.h>

#include "umd_api.h"

using moonbright::pagemold::umd::MemCreateContig;
using moonbright::pagemold::umd::MemHandle;
using moonbright::pagemold::umd::MemRelease;
using moonbright::pagemold::umd::MemBackingKind;
using moonbright::pagemold::umd::Status;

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

    const size_t page_size = 2ULL * 1024ULL * 1024ULL;
    const size_t alloc_size = 16ULL * 1024ULL * 1024ULL;  // 16MB = 8 pages

    MemHandle handle;
    Status st = MemCreateContig(alloc_size, page_size, &handle);
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemCreateContig failed: %d\n", static_cast<int>(st));
        return 1;
    }

    // Verify backing_kind == kContigRun
    if (handle.backing_kind != MemBackingKind::kContigRun) {
        std::printf("FAIL: backing_kind mismatch: got=%d expected=%d\n",
                    static_cast<int>(handle.backing_kind),
                    static_cast<int>(MemBackingKind::kContigRun));
        MemRelease(&handle);
        return 1;
    }

    // Verify contig_page_count == 8
    const size_t expected_page_count = alloc_size / page_size;
    if (handle.contig_page_count != expected_page_count) {
        std::printf("FAIL: contig_page_count mismatch: got=%zu expected=%zu\n",
                    handle.contig_page_count, expected_page_count);
        MemRelease(&handle);
        return 1;
    }

    // Verify contig_base_pfn != 0
    if (handle.contig_base_pfn == 0) {
        std::printf("FAIL: contig_base_pfn is zero\n");
        MemRelease(&handle);
        return 1;
    }

    // Verify map_payload_qwords and host_pte_qwords are empty (contig doesn't use payloads)
    if (!handle.map_payload_qwords.empty()) {
        std::printf("FAIL: map_payload_qwords should be empty for contig\n");
        MemRelease(&handle);
        return 1;
    }
    if (!handle.host_pte_qwords.empty()) {
        std::printf("FAIL: host_pte_qwords should be empty for contig\n");
        MemRelease(&handle);
        return 1;
    }

    const auto base_pfn = handle.contig_base_pfn;
    const auto page_count = handle.contig_page_count;

    st = MemRelease(&handle);
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemRelease failed: %d\n", static_cast<int>(st));
        return 1;
    }

    std::printf("OK base_pfn=%llu pages=%zu\n",
                static_cast<unsigned long long>(base_pfn),
                page_count);
    return 0;
}
