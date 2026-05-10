#include <cstdio>
#include <vector>

#include <hip/hip_runtime_api.h>

#include "umd_api.h"
#include "raw_access_kernels.hip.h"

using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemAddressReserve;
using moonbright::pagemold::umd::MemCreateWithPFN;
using moonbright::pagemold::umd::MemMapPtePop2MBFast;
using moonbright::pagemold::umd::MemTlbFlush;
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

    // Test TLB flush
    st = MemTlbFlush(va, alloc_size, page_size);
    if (st != Status::kSuccess) {
        std::printf("FAIL: MemTlbFlush failed: %d\n", static_cast<int>(st));
        MemUnmap(va, alloc_size, true);
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    const size_t elem_count = 256;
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

    herr = LaunchFillFloats(reinterpret_cast<float*>(va), elem_count, 4.5f);
    if (herr != hipSuccess) {
        std::printf("FAIL: raw fill kernel failed: %d\n", static_cast<int>(herr));
        hipFree(staging_dev);
        MemUnmap(va, alloc_size, true);
        MemRelease(&handle);
        MemAddressFree(va, alloc_size);
        return 1;
    }

    herr = LaunchCopyBytes(staging_dev, reinterpret_cast<void*>(va), elem_count * sizeof(float));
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

    for (float v : h_dst) {
        if (v != 4.5f) {
            std::printf("FAIL: post-flush verify failed: got=%f want=4.5\n", v);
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
