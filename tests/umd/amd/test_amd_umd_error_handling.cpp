#include <cstdio>
#include <cstring>

#include <hip/hip_runtime_api.h>

#include "umd_api.h"

using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemAddressReserve;
using moonbright::pagemold::umd::MemCreateWithPFN;
using moonbright::pagemold::umd::MemMapPtePop;
using moonbright::pagemold::umd::MemRelease;
using moonbright::pagemold::umd::MemHandle;
using moonbright::pagemold::umd::MemMapOptions;
using moonbright::pagemold::umd::Status;
using moonbright::pagemold::umd::GetLastError;
using moonbright::pagemold::umd::ClearLastError;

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

    // Test 1: MemAddressReserve with size=0 -> kInvalidParam
    {
        hipDeviceptr_t va = 0;
        Status st = MemAddressReserve(0, page_size, &va);
        if (st != Status::kInvalidParam) {
            std::printf("FAIL: MemAddressReserve with size=0 should return kInvalidParam, got %d\n",
                        static_cast<int>(st));
            return 1;
        }
        std::printf("PASS: MemAddressReserve with size=0 correctly rejected\n");
    }

    // Test 2: MemAddressFree with va=0 -> kInvalidParam
    {
        Status st = MemAddressFree(0, page_size);
        if (st != Status::kInvalidParam) {
            std::printf("FAIL: MemAddressFree with va=0 should return kInvalidParam, got %d\n",
                        static_cast<int>(st));
            return 1;
        }
        std::printf("PASS: MemAddressFree with va=0 correctly rejected\n");
    }

    // Test 3: MemMapPtePop with invalid va (0) -> error
    {
        MemHandle handle;
        // Create a valid handle first
        Status st = MemCreateWithPFN(page_size, page_size, &handle);
        if (st != Status::kSuccess) {
            std::printf("FAIL: MemCreateWithPFN failed: %d\n", static_cast<int>(st));
            return 1;
        }

        MemMapOptions opts;
        st = MemMapPtePop(0, page_size, handle, 0, opts);
        if (st == Status::kSuccess) {
            std::printf("FAIL: MemMapPtePop with va=0 should fail\n");
            MemRelease(&handle);
            return 1;
        }
        MemRelease(&handle);
        std::printf("PASS: MemMapPtePop with va=0 correctly rejected\n");
    }

    // Test 4: MemRelease on default-constructed handle -> check behavior (should be safe)
    {
        MemHandle handle;  // Default constructed
        // Should be safe to release even if not initialized
        Status st = MemRelease(&handle);
        // The behavior may vary - we just verify it doesn't crash
        std::printf("PASS: MemRelease on default-constructed handle did not crash (status=%d)\n",
                    static_cast<int>(st));
    }

    // Test 5: GetLastError/ClearLastError round-trip
    {
        // Clear any previous error
        ClearLastError();

        // Trigger an error
        hipDeviceptr_t va = 0;
        Status st = MemAddressReserve(0, page_size, &va);
        if (st != Status::kInvalidParam) {
            std::printf("FAIL: Expected kInvalidParam\n");
            return 1;
        }

        // Check GetLastError returns the error
        const auto& err = GetLastError();
        if (err.code != Status::kInvalidParam) {
            std::printf("FAIL: GetLastError code mismatch: got=%d expected=%d\n",
                        static_cast<int>(err.code), static_cast<int>(Status::kInvalidParam));
            return 1;
        }

        // Clear error
        ClearLastError();

        // Verify error was cleared
        const auto& err_cleared = GetLastError();
        if (err_cleared.code != Status::kSuccess) {
            std::printf("FAIL: GetLastError after ClearLastError should be kSuccess, got %d\n",
                        static_cast<int>(err_cleared.code));
            return 1;
        }

        std::printf("PASS: GetLastError/ClearLastError round-trip\n");
    }

    std::printf("OK\n");
    return 0;
}
