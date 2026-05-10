#include <cstdio>
#include <cstdlib>
#include <string>

#include <cuda.h>

#include "umd_api.h"

using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemAddressReserve;
using moonbright::pagemold::umd::MemCreateWithPFN;
using moonbright::pagemold::umd::MemExportUserPageTable;
using moonbright::pagemold::umd::MemHandle;
using moonbright::pagemold::umd::MemRelease;
using moonbright::pagemold::umd::Status;

namespace {

bool HasTargetedNvAssert(const std::string& dmesg_text) {
    return dmesg_text.find("nvAssertFailed") != std::string::npos &&
           (dmesg_text.find("field_desc.h:311") != std::string::npos ||
            dmesg_text.find("gmmu_fmt.h:387") != std::string::npos);
}

bool ReadDmesg(std::string* out) {
    FILE* pipe = popen("dmesg 2>/dev/null", "r");
    if (!pipe) {
        return false;
    }
    out->clear();
    char buf[1024];
    while (fgets(buf, sizeof(buf), pipe) != nullptr) {
        out->append(buf);
    }
    int rc = pclose(pipe);
    return rc == 0 && !out->empty();
}

}  // namespace

int main() {
    if (std::system("dmesg -C >/dev/null 2>&1") != 0) {
        std::printf("SKIP: failed to clear dmesg (permission required)\n");
        return 77;
    }

    if (cuInit(0) != CUDA_SUCCESS) {
        std::printf("cuInit failed\n");
        return 1;
    }

    CUdevice dev = 0;
    if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS) {
        std::printf("cuDeviceGet failed\n");
        return 1;
    }

    CUcontext ctx;
    if (cuCtxCreate(&ctx, 0, dev) != CUDA_SUCCESS) {
        std::printf("cuCtxCreate failed\n");
        return 1;
    }

    const size_t page_size = 2ULL * 1024ULL * 1024ULL;
    const size_t size_bytes = page_size;

    CUdeviceptr va = 0;
    if (MemAddressReserve(size_bytes, page_size, &va) != Status::kSuccess) {
        std::printf("MemAddressReserve failed\n");
        cuCtxDestroy(ctx);
        return 1;
    }

    MemHandle handle;
    if (MemCreateWithPFN(size_bytes, page_size, &handle) != Status::kSuccess) {
        std::printf("MemCreateWithPFN failed\n");
        MemAddressFree(va, size_bytes);
        cuCtxDestroy(ctx);
        return 1;
    }

    CUdeviceptr gpgt_va = 0;
    size_t gpgt_map_size = 0;
    if (MemExportUserPageTable(va, size_bytes, handle, &gpgt_va, &gpgt_map_size) != Status::kSuccess) {
        std::printf("MemExportUserPageTable failed\n");
        MemRelease(&handle);
        MemAddressFree(va, size_bytes);
        cuCtxDestroy(ctx);
        return 1;
    }

    int ret = 0;
    if (gpgt_va == 0 || gpgt_map_size == 0 || (gpgt_map_size % 4096ULL) != 0ULL) {
        std::printf("invalid gPGT export result: va=%llu map_size=%zu\n",
                    static_cast<unsigned long long>(gpgt_va), gpgt_map_size);
        ret = 1;
    }

    if (MemRelease(&handle) != Status::kSuccess) {
        std::printf("MemRelease failed\n");
        ret = 1;
    }
    if (MemAddressFree(va, size_bytes) != Status::kSuccess) {
        std::printf("MemAddressFree failed\n");
        ret = 1;
    }
    cuCtxDestroy(ctx);

    std::string dmesg_text;
    if (!ReadDmesg(&dmesg_text)) {
        std::printf("SKIP: failed to read dmesg (permission required)\n");
        return 77;
    }
    if (HasTargetedNvAssert(dmesg_text)) {
        std::printf("detected targeted NVRM assert in dmesg\n");
        return 1;
    }

    if (ret == 0) {
        std::printf("OK\n");
    }
    return ret;
}
