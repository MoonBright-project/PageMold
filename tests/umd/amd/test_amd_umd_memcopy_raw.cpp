#include <cstdio>
#include <vector>

#include <hip/hip_runtime_api.h>

#include "umd_api.h"
#include "raw_access_kernels.hip.h"

using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemAddressReserve;
using moonbright::pagemold::umd::MemCreateWithPFN;
using moonbright::pagemold::umd::MemMapPtePop2MBFast;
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

    // Map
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

    // Use device copies between runtime-managed buffers and the raw-mapped VA.
    std::vector<float> h_src(elem_count, 2.5f);
    std::vector<float> h_dst(elem_count, 0.0f);
    float* src_dev = nullptr;
    float* dst_dev = nullptr;

    herr = hipMalloc(&src_dev, elem_count * sizeof(float));
    if (herr != hipSuccess) {
        std::printf("FAIL: hipMalloc src_dev failed: %d\n", static_cast<int>(herr));
        MemUnmap(va, alloc_size, true);
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    herr = hipMalloc(&dst_dev, elem_count * sizeof(float));
    if (herr != hipSuccess) {
        std::printf("FAIL: hipMalloc dst_dev failed: %d\n", static_cast<int>(herr));
        hipFree(src_dev);
        MemUnmap(va, alloc_size, true);
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    herr = hipMemcpy(src_dev, h_src.data(), elem_count * sizeof(float), hipMemcpyHostToDevice);
    if (herr != hipSuccess) {
        std::printf("FAIL: staging hipMemcpy H2D failed: %d\n", static_cast<int>(herr));
        hipFree(dst_dev);
        hipFree(src_dev);
        MemUnmap(va, alloc_size, true);
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    herr = LaunchCopyBytes(reinterpret_cast<void*>(va), src_dev, elem_count * sizeof(float));
    if (herr != hipSuccess) {
        std::printf("FAIL: raw copy-in kernel failed: %d\n", static_cast<int>(herr));
        hipFree(dst_dev);
        hipFree(src_dev);
        MemUnmap(va, alloc_size, true);
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    herr = LaunchCopyBytes(dst_dev, reinterpret_cast<void*>(va), elem_count * sizeof(float));
    if (herr != hipSuccess) {
        std::printf("FAIL: raw copy-out kernel failed: %d\n", static_cast<int>(herr));
        hipFree(dst_dev);
        hipFree(src_dev);
        MemUnmap(va, alloc_size, true);
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    herr = hipDeviceSynchronize();
    if (herr != hipSuccess) {
        std::printf("FAIL: hipDeviceSynchronize failed: %d\n", static_cast<int>(herr));
        hipFree(dst_dev);
        hipFree(src_dev);
        MemUnmap(va, alloc_size, true);
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    herr = hipMemcpy(h_dst.data(), dst_dev, elem_count * sizeof(float), hipMemcpyDeviceToHost);
    if (herr != hipSuccess) {
        std::printf("FAIL: staging hipMemcpy D2H failed: %d\n", static_cast<int>(herr));
        hipFree(dst_dev);
        hipFree(src_dev);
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

    (void)hipFree(dst_dev);
    (void)hipFree(src_dev);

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
