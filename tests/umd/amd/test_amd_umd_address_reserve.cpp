#include <cstdio>

#include <hip/hip_runtime_api.h>

#include "umd_api.h"

using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemAddressReserve;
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

    // Test 1: Reserve 2MB-aligned, verify va != 0, free it
    {
        hipDeviceptr_t va = 0;
        Status st = MemAddressReserve(page_size, page_size, &va);
        if (st != Status::kSuccess) {
            std::printf("FAIL: MemAddressReserve failed: %d\n", static_cast<int>(st));
            return 1;
        }
        if (va == 0) {
            std::printf("FAIL: Reserved VA is zero\n");
            return 1;
        }
        st = MemAddressFree(va, page_size);
        if (st != Status::kSuccess) {
            std::printf("FAIL: MemAddressFree failed: %d\n", static_cast<int>(st));
            return 1;
        }
        std::printf("PASS: Single reserve/free\n");
    }

    // Test 2: Reserve multiple times and free in reverse order
    {
        constexpr size_t num_allocs = 4;
        hipDeviceptr_t vas[num_allocs] = {};

        for (size_t i = 0; i < num_allocs; ++i) {
            Status st = MemAddressReserve(page_size, page_size, &vas[i]);
            if (st != Status::kSuccess) {
                std::printf("FAIL: MemAddressReserve[%zu] failed: %d\n", i, static_cast<int>(st));
                // Cleanup previous allocations
                for (size_t j = 0; j < i; ++j) {
                    MemAddressFree(vas[j], page_size);
                }
                return 1;
            }
            if (vas[i] == 0) {
                std::printf("FAIL: Reserved VA[%zu] is zero\n", i);
                for (size_t j = 0; j <= i; ++j) {
                    MemAddressFree(vas[j], page_size);
                }
                return 1;
            }
        }

        // Free in reverse order
        for (size_t i = num_allocs; i > 0; --i) {
            Status st = MemAddressFree(vas[i - 1], page_size);
            if (st != Status::kSuccess) {
                std::printf("FAIL: MemAddressFree[%zu] failed: %d\n", i - 1, static_cast<int>(st));
                return 1;
            }
        }
        std::printf("PASS: Multiple reserve/free in reverse order\n");
    }

    // Test 3: Test that invalid alignment returns error
    {
        hipDeviceptr_t va = 0;
        // Try with non-power-of-2 alignment
        Status st = MemAddressReserve(page_size, 3, &va);
        if (st == Status::kSuccess) {
            std::printf("FAIL: MemAddressReserve with invalid alignment should fail\n");
            MemAddressFree(va, page_size);
            return 1;
        }
        std::printf("PASS: Invalid alignment correctly rejected\n");
    }

    std::printf("OK\n");
    return 0;
}
