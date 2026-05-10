#include <cstdio>

#include <hip/hip_runtime_api.h>

#include "umd_api.h"

using moonbright::pagemold::umd::MemCreateWithPFN;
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
    const size_t alloc_size = page_size;

    MemHandle handle;
    Status st = MemCreateWithPFN(alloc_size, page_size, &handle);
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemCreateWithPFN failed: %d\n", static_cast<int>(st));
        return 1;
    }

    // Verify handle fields
    if (handle.size_bytes != alloc_size) {
        std::printf("FAIL: size_bytes mismatch: got=%zu expected=%zu\n",
                    handle.size_bytes, alloc_size);
        MemRelease(&handle);
        return 1;
    }
    if (handle.page_size != page_size) {
        std::printf("FAIL: page_size mismatch: got=%zu expected=%zu\n",
                    handle.page_size, page_size);
        MemRelease(&handle);
        return 1;
    }
    if (handle.backing_kind != MemBackingKind::kPayload) {
        std::printf("FAIL: backing_kind mismatch: got=%d expected=%d\n",
                    static_cast<int>(handle.backing_kind),
                    static_cast<int>(MemBackingKind::kPayload));
        MemRelease(&handle);
        return 1;
    }

    // Verify map_payload_qwords is non-empty (PTE entries were built)
    if (handle.map_payload_qwords.empty()) {
        std::printf("FAIL: map_payload_qwords is empty\n");
        MemRelease(&handle);
        return 1;
    }

    // Verify host_pte_qwords match payload
    if (handle.host_pte_qwords.empty()) {
        std::printf("FAIL: host_pte_qwords is empty\n");
        MemRelease(&handle);
        return 1;
    }
    if (handle.host_pte_qwords.size() != handle.map_payload_qwords.size()) {
        std::printf("FAIL: host_pte_qwords size mismatch with map_payload_qwords\n");
        MemRelease(&handle);
        return 1;
    }

    // Verify payload content matches expected size (1 page = 1 PTE entry)
    // Each PTE entry is 8 bytes (1 qword)
    size_t expected_qwords = alloc_size / page_size;
    if (handle.map_payload_qwords.size() != expected_qwords) {
        std::printf("FAIL: map_payload_qwords size mismatch: got=%zu expected=%zu\n",
                    handle.map_payload_qwords.size(), expected_qwords);
        MemRelease(&handle);
        return 1;
    }

    st = MemRelease(&handle);
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemRelease failed: %d\n", static_cast<int>(st));
        return 1;
    }

    std::printf("OK\n");
    return 0;
}
