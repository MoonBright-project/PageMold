#include <cstdio>
#include <vector>

#include <hip/hip_runtime_api.h>

#include "umd_api.h"
#include "raw_access_kernels.hip.h"

using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemAddressReserve;
using moonbright::pagemold::umd::MemCreateContig;
using moonbright::pagemold::umd::MemMapPtePopContig;
using moonbright::pagemold::umd::MemCopyH2D;
using moonbright::pagemold::umd::MemCopyD2H;
using moonbright::pagemold::umd::MemRelease;
using moonbright::pagemold::umd::MemUnmap;
using moonbright::pagemold::umd::MemHandle;
using moonbright::pagemold::umd::MemMapOptions;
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
    const size_t num_pages = alloc_size / page_size;

    // Reserve VA
    hipDeviceptr_t va = 0;
    Status st = MemAddressReserve(alloc_size, page_size, &va);
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemAddressReserve failed: %d\n", static_cast<int>(st));
        return 1;
    }

    // Create contig handle
    MemHandle handle;
    st = MemCreateContig(alloc_size, page_size, &handle);
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemCreateContig failed: %d\n", static_cast<int>(st));
        MemAddressFree(va, alloc_size);
        return 1;
    }

    // Map using contig path
    MemMapOptions opts;
    opts.allow_overwrite = false;
    opts.do_tlb_flush = true;
    st = MemMapPtePopContig(va, alloc_size, handle, 0, opts);
    if (st == Status::kNotImplemented) {
        std::printf("SKIP: MemMapPtePopContig requires supported flat gPGT export (leaf_level=2 / 2MB-slot)\n");
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 77;
    }
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemMapPtePopContig failed: %d\n", static_cast<int>(st));
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    unsigned char* staging_dev = nullptr;
    herr = hipMalloc(&staging_dev, alloc_size);
    if (herr != hipSuccess) {
        std::printf("FAIL: hipMalloc staging failed: %d\n", static_cast<int>(herr));
        MemUnmap(va, alloc_size, true);
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    herr = LaunchFillPages(reinterpret_cast<unsigned char*>(va), alloc_size, page_size, 0x30);
    if (herr != hipSuccess) {
        std::printf("FAIL: raw fill kernel failed: %d\n", static_cast<int>(herr));
        hipFree(staging_dev);
        MemUnmap(va, alloc_size, true);
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    herr = LaunchCopyBytes(staging_dev, reinterpret_cast<void*>(va), alloc_size);
    if (herr != hipSuccess) {
        std::printf("FAIL: raw copy-out kernel failed: %d\n", static_cast<int>(herr));
        hipFree(staging_dev);
        MemUnmap(va, alloc_size, true);
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    herr = hipDeviceSynchronize();
    if (herr != hipSuccess) {
        std::printf("FAIL: hipDeviceSynchronize failed: %d\n", static_cast<int>(herr));
        hipFree(staging_dev);
        MemUnmap(va, alloc_size, true);
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    std::vector<unsigned char> read_back(alloc_size, 0);
    herr = hipMemcpy(read_back.data(), staging_dev, alloc_size, hipMemcpyDeviceToHost);
    if (herr != hipSuccess) {
        std::printf("FAIL: staging hipMemcpy D2H failed: %d\n", static_cast<int>(herr));
        hipFree(staging_dev);
        MemUnmap(va, alloc_size, true);
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    for (size_t p = 0; p < num_pages; ++p) {
        unsigned char expected = static_cast<unsigned char>(0x30 + p);
        size_t head = p * page_size;
        size_t tail = head + page_size - 1;
        if (read_back[head] != expected || read_back[tail] != expected) {
            std::printf("FAIL: data mismatch for page %zu: head=0x%x tail=0x%x expected=0x%x\n",
                        p, static_cast<unsigned>(read_back[head]),
                        static_cast<unsigned>(read_back[tail]),
                        static_cast<unsigned>(expected));
            hipFree(staging_dev);
            MemUnmap(va, alloc_size, true);
            MemRelease(&handle);
            MemAddressFree(va, alloc_size);
            return 1;
        }
    }

    (void)hipFree(staging_dev);

    // Clean up
    st = MemUnmap(va, alloc_size, true);
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemUnmap failed: %d\n", static_cast<int>(st));
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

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

    std::printf("OK\n");
    return 0;
}
