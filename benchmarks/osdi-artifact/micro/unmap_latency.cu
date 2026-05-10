#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda.h>

#include "core/runtime.h"
#include "umd_api.h"

namespace {

struct Stats {
    double mean_us = 0.0;
    double p50_us = 0.0;
    double p95_us = 0.0;
};

const char* CuName(CUresult r)
{
    const char* name = nullptr;
    cuGetErrorName(r, &name);
    return name ? name : "CUDA_ERROR_UNKNOWN";
}

bool CheckCu(CUresult r, const char* what)
{
    if (r == CUDA_SUCCESS)
        return true;
    std::printf("%s failed: %d (%s)\n", what, static_cast<int>(r), CuName(r));
    return false;
}

bool CheckPm(moonbright::pagemold::umd::Status s, const char* what)
{
    if (s == moonbright::pagemold::umd::Status::kSuccess)
        return true;
    const auto err = moonbright::pagemold::umd::GetLastError();
    std::printf("%s failed: status=%d msg=%s\n",
                what,
                static_cast<int>(s),
                err.message ? err.message : "");
    return false;
}

Stats ComputeStats(const std::vector<double>& v)
{
    Stats s;
    if (v.empty())
        return s;
    auto sorted = v;
    std::sort(sorted.begin(), sorted.end());
    double sum = 0.0;
    for (double x : sorted)
        sum += x;
    s.mean_us = sum / static_cast<double>(sorted.size());
    s.p50_us = sorted[sorted.size() / 2];
    s.p95_us = sorted[(sorted.size() * 95) / 100];
    return s;
}

std::vector<size_t> BuildSweepSizes(size_t max_bytes)
{
    std::vector<size_t> sizes;
    static const size_t kPointsMiB[] = {2, 16, 64, 128, 256, 512, 1024, 2048};
    for (size_t mib : kPointsMiB) {
        const size_t bytes = mib * 1024ULL * 1024ULL;
        if (bytes <= max_bytes)
            sizes.push_back(bytes);
    }
    return sizes;
}

bool RunCudaIter(size_t bytes, size_t page_size, double* out_unmap_us)
{
    const size_t map_pages = bytes / page_size;
    CUdeviceptr va = 0;
    CUmemGenericAllocationHandle handle = 0;
    bool reserved = false;
    bool created = false;
    size_t mapped_pages = 0;
    bool mapped_full_range = false;

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;

    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = 0;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    if (!CheckCu(cuMemAddressReserve(&va, bytes, page_size, 0, 0), "cuMemAddressReserve"))
        return false;
    reserved = true;

    if (!CheckCu(cuMemCreate(&handle, page_size, &prop, 0), "cuMemCreate"))
        goto cleanup;
    created = true;

    for (size_t i = 0; i < map_pages; ++i) {
        const CUdeviceptr map_va = va + static_cast<CUdeviceptr>(i * page_size);
        if (!CheckCu(cuMemMap(map_va, page_size, 0, handle, 0), "cuMemMap"))
            goto cleanup;
        mapped_pages = i + 1;
    }
    if (!CheckCu(cuMemSetAccess(va, bytes, &access, 1), "cuMemSetAccess"))
        goto cleanup;
    mapped_full_range = true;

    {
        auto t0 = std::chrono::steady_clock::now();
        if (!CheckCu(cuMemUnmap(va, bytes), "cuMemUnmap"))
            goto cleanup;
        auto t1 = std::chrono::steady_clock::now();
        *out_unmap_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    mapped_pages = 0;
    mapped_full_range = false;

    if (created)
        (void)cuMemRelease(handle);
    if (reserved)
        (void)cuMemAddressFree(va, bytes);
    return true;

cleanup:
    if (mapped_full_range) {
        (void)cuMemUnmap(va, bytes);
        mapped_full_range = false;
        mapped_pages = 0;
    }
    while (mapped_pages > 0) {
        mapped_pages--;
        const CUdeviceptr map_va = va + static_cast<CUdeviceptr>(mapped_pages * page_size);
        (void)cuMemUnmap(map_va, page_size);
    }
    if (created)
        (void)cuMemRelease(handle);
    if (reserved)
        (void)cuMemAddressFree(va, bytes);
    return false;
}

bool RunOsdiIter(size_t bytes, size_t page_size, double* out_unmap_us)
{
    namespace core = moonbright::pagemold::core;
    namespace umd = moonbright::pagemold::umd;

    CUdeviceptr va = 0;
    umd::MemHandle handle;
    bool reserved = false;
    bool created = false;
    bool mapped = false;
    CUdeviceptr gpgt_va = 0;
    size_t gpgt_map = 0;

    if (!CheckPm(umd::MemAddressReserveEx(bytes, page_size, false, &va), "MemAddressReserveEx"))
        return false;
    reserved = true;

    if (!CheckPm(core::pm_mem_create_with_pfn(bytes, page_size, &handle), "pm_mem_create_with_pfn"))
        goto cleanup;
    created = true;

    if (!CheckPm(umd::MemExportUserPageTable(va, bytes, handle, &gpgt_va, &gpgt_map),
                 "MemExportUserPageTable")) {
        goto cleanup;
    }

    {
        umd::MemMapOptions opts;
        opts.allow_overwrite = true;
        opts.do_tlb_flush = false;
        if (!CheckPm(umd::MemMapPtePop(va, bytes, handle, 0, opts), "MemMapPtePop"))
            goto cleanup;
    }
    mapped = true;

    {
        auto t0 = std::chrono::steady_clock::now();
        if (!CheckPm(umd::MemUnmap(va, bytes, true), "MemUnmap"))
            goto cleanup;
        auto t1 = std::chrono::steady_clock::now();
        *out_unmap_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    }
    mapped = false;

    if (created)
        (void)core::pm_mem_release(&handle);
    if (reserved)
        (void)umd::MemAddressFree(va, bytes);
    return true;

cleanup:
    if (mapped)
        (void)umd::MemUnmap(va, bytes, true);
    if (created)
        (void)core::pm_mem_release(&handle);
    if (reserved)
        (void)umd::MemAddressFree(va, bytes);
    return false;
}

} // namespace

int main(int argc, char** argv)
{
    int iters = 100;
    int warmup = 10;
    int max_mib = 2048;

    if (argc > 1)
        iters = std::atoi(argv[1]);
    if (argc > 2)
        warmup = std::atoi(argv[2]);
    if (argc > 3)
        max_mib = std::atoi(argv[3]);

    if (iters <= 0 || warmup < 0 || max_mib < 2) {
        std::printf("usage: %s [iters>0] [warmup>=0] [max_mib>=2]\n", argv[0]);
        return 1;
    }

    if (!CheckCu(cuInit(0), "cuInit"))
        return 1;
    CUdevice dev = 0;
    if (!CheckCu(cuDeviceGet(&dev, 0), "cuDeviceGet"))
        return 1;
    CUcontext ctx = nullptr;
    if (!CheckCu(cuCtxCreate(&ctx, 0, dev), "cuCtxCreate"))
        return 1;

    const size_t page_size = 2ULL * 1024ULL * 1024ULL;
    const size_t max_bytes = static_cast<size_t>(max_mib) * 1024ULL * 1024ULL;
    const auto sizes = BuildSweepSizes(max_bytes);

    std::printf("BENCH_CONFIG,iters=%d,warmup=%d,page_size_mib=2,max_mib=%d,kind=unmap,points=%zu\n",
                iters,
                warmup,
                max_mib,
                sizes.size());
    std::printf("size_mib,"
                "cuda_unmap_mean_us,cuda_unmap_p50_us,cuda_unmap_p95_us,"
                "osdi_unmap_mean_us,osdi_unmap_p50_us,osdi_unmap_p95_us\n");

    for (size_t bytes : sizes) {
        std::vector<double> cuda_samples;
        std::vector<double> osdi_samples;
        cuda_samples.reserve(static_cast<size_t>(iters));
        osdi_samples.reserve(static_cast<size_t>(iters));

        for (int i = 0; i < warmup; ++i) {
            double cuda_us = 0.0;
            double osdi_us = 0.0;
            if (!RunCudaIter(bytes, page_size, &cuda_us) || !RunOsdiIter(bytes, page_size, &osdi_us)) {
                cuCtxDestroy(ctx);
                return 1;
            }
        }

        for (int i = 0; i < iters; ++i) {
            double cuda_us = 0.0;
            double osdi_us = 0.0;
            if (!RunCudaIter(bytes, page_size, &cuda_us) || !RunOsdiIter(bytes, page_size, &osdi_us)) {
                cuCtxDestroy(ctx);
                return 1;
            }
            cuda_samples.push_back(cuda_us);
            osdi_samples.push_back(osdi_us);
        }

        const Stats cuda = ComputeStats(cuda_samples);
        const Stats osdi = ComputeStats(osdi_samples);

        std::printf("%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                    static_cast<size_t>(bytes / (1024ULL * 1024ULL)),
                    cuda.mean_us,
                    cuda.p50_us,
                    cuda.p95_us,
                    osdi.mean_us,
                    osdi.p50_us,
                    osdi.p95_us);
    }

    cuCtxDestroy(ctx);
    return 0;
}
