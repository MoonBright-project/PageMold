#include <cstdio>

#include <hip/hip_runtime_api.h>

#include "umd_api.h"

using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemAddressReserve;
using moonbright::pagemold::umd::MemCreateWithPFN;
using moonbright::pagemold::umd::MemExportUserPageTable;
using moonbright::pagemold::umd::MemHandle;
using moonbright::pagemold::umd::MemRelease;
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

    // Reserve VA
    hipDeviceptr_t va = 0;
    Status st = MemAddressReserve(alloc_size, page_size, &va);
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemAddressReserve failed: %d\n", static_cast<int>(st));
        return 1;
    }

    // Create MemHandle
    MemHandle handle;
    st = MemCreateWithPFN(alloc_size, page_size, &handle);
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemCreateWithPFN failed: %d\n", static_cast<int>(st));
        MemAddressFree(va, alloc_size);
        return 1;
    }

    // Export user page table
    hipDeviceptr_t gpgt_va = 0;
    size_t gpgt_map_size = 0;
    st = MemExportUserPageTable(va, alloc_size, handle, &gpgt_va, &gpgt_map_size);
    if (st == Status::kNotImplemented) {
        std::printf("SKIP: MemExportUserPageTable requires supported flat gPGT export (leaf_level=2 / 2MB-slot)\n");
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 77;
    }
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemExportUserPageTable failed: %d\n", static_cast<int>(st));
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    // Verify gpgt_va != 0 and gpgt_map_size > 0
    if (gpgt_va == 0) {
        std::printf("FAIL: gpgt_va is zero\n");
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }
    if (gpgt_map_size == 0) {
        std::printf("FAIL: gpgt_map_size is zero\n");
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    // Clean up
    st = MemRelease(&handle);
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemRelease failed: %d\n", static_cast<int>(st));
        MemAddressFree(va, alloc_size);
        return 1;
    }

    st = MemAddressFree(va, alloc_size);
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemAddressFree failed: %d\n", static_cast<int>(st));
        return 1;
    }

    std::printf("OK gpgt_va=%p gpgt_map_size=%zu\n",
                gpgt_va, gpgt_map_size);
    return 0;
}
