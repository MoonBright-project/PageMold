#include <cstdio>
#include <vector>

#include <hip/hip_runtime_api.h>

#include "umd_api.h"
#include "raw_access_kernels.hip.h"

using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemAddressReserve;
using moonbright::pagemold::umd::MemCreateWithPFN;
using moonbright::pagemold::umd::MemMapPtePop2MBFast;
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
    const size_t alloc_size = page_size;
    const size_t elem_count = 1024;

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

    // Map using fast 2MB path
    MemMapOptions opts;
    opts.allow_overwrite = false;
    opts.do_tlb_flush = true;
    st = MemMapPtePop2MBFast(va, handle, 0, opts);
    if (st == Status::kNotImplemented) {
        std::printf("SKIP: MemMapPtePop2MBFast requires supported flat gPGT export (leaf_level=2 / 2MB-slot)\n");
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 77;
    }
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemMapPtePop2MBFast failed: %d\n", static_cast<int>(st));
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    // Use device kernels to access the raw-mapped VA.
    float* dev_ptr = reinterpret_cast<float*>(va);
    std::vector<float> h_src(elem_count, 1.25f);
    std::vector<float> h_dst(elem_count, 0.0f);
    float* staging_dev = nullptr;

    herr = hipMalloc(&staging_dev, elem_count * sizeof(float));
    if (herr != hipSuccess) {
        std::printf("FAIL: hipMalloc staging failed: %d\n", static_cast<int>(herr));
        MemUnmap(va, alloc_size, true);
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    herr = LaunchFillFloats(dev_ptr, elem_count, h_src[0]);
    if (herr != hipSuccess) {
        std::printf("FAIL: raw fill kernel failed: %d\n", static_cast<int>(herr));
        hipFree(staging_dev);
        MemUnmap(va, alloc_size, true);
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    herr = LaunchCopyBytes(staging_dev, dev_ptr, elem_count * sizeof(float));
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

    herr = hipMemcpy(h_dst.data(), staging_dev, elem_count * sizeof(float), hipMemcpyDeviceToHost);
    if (herr != hipSuccess) {
        std::printf("FAIL: staging hipMemcpy D2H failed: %d\n", static_cast<int>(herr));
        hipFree(staging_dev);
        MemUnmap(va, alloc_size, true);
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    // Verify data
    for (size_t i = 0; i < elem_count; ++i) {
        if (h_dst[i] != h_src[i]) {
            std::printf("FAIL: data mismatch at %zu: got=%f want=%f\n", i, h_dst[i], h_src[i]);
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
