#include <cstdio>

#include <cuda.h>
#include <cuda_runtime.h>

#include "umd_api.h"

using moonbright::pagemold::umd::Status;

static bool CheckStatus(Status st, const char* what)
{
    if (st == Status::kSuccess) {
        return true;
    }
    const auto& err = moonbright::pagemold::umd::GetLastError();
    std::printf("%s failed: st=%d msg=%s\n",
                what,
                static_cast<int>(st),
                err.message ? err.message : "");
    return false;
}

int main()
{
    CUresult res = cuInit(0);
    if (res != CUDA_SUCCESS) {
        if (res == CUDA_ERROR_NO_DEVICE ||
            res == CUDA_ERROR_SYSTEM_DRIVER_MISMATCH ||
            res == CUDA_ERROR_OPERATING_SYSTEM
#ifdef CUDA_ERROR_SYSTEM_NOT_READY
            || res == CUDA_ERROR_SYSTEM_NOT_READY
#endif
        ) {
            std::printf("SKIP: cuInit infra/environment issue: %d\n", static_cast<int>(res));
            return 77;
        }
        std::printf("cuInit failed: %d\n", static_cast<int>(res));
        return 1;
    }

    CUdevice dev = 0;
    res = cuDeviceGet(&dev, 0);
    if (res != CUDA_SUCCESS) {
        std::printf("cuDeviceGet failed: %d\n", static_cast<int>(res));
        return 1;
    }

    CUcontext ctx = nullptr;
    res = cuCtxCreate(&ctx, 0, dev);
    if (res != CUDA_SUCCESS) {
        std::printf("cuCtxCreate failed: %d\n", static_cast<int>(res));
        return 1;
    }

    cudaStream_t stream = nullptr;
    cudaError_t cerr = cudaStreamCreate(&stream);
    if (cerr != cudaSuccess) {
        std::printf("cudaStreamCreate failed: %d\n", static_cast<int>(cerr));
        cuCtxDestroy(ctx);
        return 1;
    }

    const uint32_t signal_value = 1;
    bool ok = CheckStatus(moonbright::pagemold::umd::MemTestCrossSem(
                              reinterpret_cast<CUstream>(stream), signal_value),
                          "MemTestCrossSem");

    cudaStreamDestroy(stream);
    cuCtxDestroy(ctx);

    if (!ok) {
        return 1;
    }

    std::printf("OK signal=%u\n", signal_value);
    return 0;
}
