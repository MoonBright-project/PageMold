#include <cstdio>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "runtime.h"

namespace {

bool CheckCuda(cudaError_t err, const char* what) {
    if (err == cudaSuccess) {
        return true;
    }
    std::printf("%s failed: %s\n", what, cudaGetErrorString(err));
    return false;
}

bool CheckStatus(moonbright::pagemold::umd::Status st, const char* what) {
    if (st == moonbright::pagemold::umd::Status::kSuccess) {
        return true;
    }
    std::printf("%s failed: %d\n", what, static_cast<int>(st));
    return false;
}

bool RoundTrip(void* ptr, size_t bytes, unsigned char seed) {
    std::vector<unsigned char> host(bytes, seed);
    std::vector<unsigned char> back(bytes, 0);
    if (!CheckCuda(cudaMemcpy(ptr, host.data(), bytes, cudaMemcpyHostToDevice), "cudaMemcpy H2D")) {
        return false;
    }
    if (!CheckCuda(cudaMemcpy(back.data(), ptr, bytes, cudaMemcpyDeviceToHost), "cudaMemcpy D2H")) {
        return false;
    }
    for (size_t i = 0; i < bytes; ++i) {
        if (back[i] != seed) {
            std::printf("roundtrip mismatch at %zu: got=%u want=%u\n",
                        i, static_cast<unsigned>(back[i]), static_cast<unsigned>(seed));
            return false;
        }
    }
    return true;
}

}  // namespace

int main() {
    CUresult res = cuInit(0);
    if (res != CUDA_SUCCESS) {
        if (res == CUDA_ERROR_NO_DEVICE ||
            res == CUDA_ERROR_SYSTEM_DRIVER_MISMATCH ||
            res == CUDA_ERROR_OPERATING_SYSTEM
#ifdef CUDA_ERROR_SYSTEM_NOT_READY
            || res == CUDA_ERROR_SYSTEM_NOT_READY
#endif
        ) {
            std::printf("SKIP: cuInit infra/environment issue: %d\n", res);
            return 77;
        }
        std::printf("cuInit failed: %d\n", res);
        return 1;
    }

    CUdevice dev = 0;
    res = cuDeviceGet(&dev, 0);
    if (res != CUDA_SUCCESS) {
        std::printf("cuDeviceGet failed: %d\n", res);
        return 1;
    }

    CUcontext ctx;
    res = cuCtxCreate(&ctx, 0, dev);
    if (res != CUDA_SUCCESS) {
        std::printf("cuCtxCreate failed: %d\n", res);
        return 1;
    }

    const size_t sizes[] = {
        512,
        1024,
        4096,
        64 * 1024,
        512 * 1024,
        1024 * 1024,
    };

    bool ok = true;
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]) && ok; ++i) {
        void* ptr = nullptr;
        if (!CheckStatus(moonbright::pagemold::core::pm_malloc(&ptr, sizes[i]), "pm_malloc")) {
            ok = false;
            break;
        }
        ok = RoundTrip(ptr, sizes[i], static_cast<unsigned char>(0x10 + i));
        if (!CheckStatus(moonbright::pagemold::core::pm_free(ptr), "pm_free")) {
            ok = false;
            break;
        }
    }

    if (ok) {
        void* a = nullptr;
        void* b = nullptr;
        if (!CheckStatus(moonbright::pagemold::core::pm_malloc(&a, 256 * 1024), "pm_malloc(a)") ||
            !CheckStatus(moonbright::pagemold::core::pm_malloc(&b, 512 * 1024), "pm_malloc(b)")) {
            ok = false;
        } else {
            ok = RoundTrip(a, 256 * 1024, 0x3c) && RoundTrip(b, 512 * 1024, 0x5a);
            ok = CheckStatus(moonbright::pagemold::core::pm_free(a), "pm_free(a)") && ok;
            ok = CheckStatus(moonbright::pagemold::core::pm_free(b), "pm_free(b)") && ok;
        }
    }

    cuCtxDestroy(ctx);
    if (!ok) {
        return 1;
    }
    std::printf("OK\n");
    return 0;
}
