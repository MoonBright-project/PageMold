#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include "core/runtime.h"
#include "umd_api.h"

namespace {

enum class OsdiTriggerMode { kRange = 0, kAll = 1 };

struct Stats {
    double mean_us = 0.0;
    double p50_us = 0.0;
    double p95_us = 0.0;
};

struct MapTimes {
    double setup_us = 0.0;
    double trigger_us = 0.0;
    double trigger_gpu_us = -1.0;
    double map_us = 0.0;
    bool ok = false;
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

MapTimes RunCudaMapIter(size_t bytes, size_t page_size)
{
    MapTimes t;
    const size_t map_pages = bytes / page_size;

    CUdeviceptr va = 0;
    CUmemGenericAllocationHandle handle = 0;
    bool reserved = false;
    bool created = false;
    size_t mapped_pages = 0;
    auto ts = std::chrono::steady_clock::time_point{};
    auto tm = std::chrono::steady_clock::time_point{};
    auto tt = std::chrono::steady_clock::time_point{};

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = 0;

    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = 0;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    if (!CheckCu(cuMemAddressReserve(&va, bytes, page_size, 0, 0), "cuMemAddressReserve"))
        return t;
    reserved = true;

    if (!CheckCu(cuMemCreate(&handle, page_size, &prop, 0), "cuMemCreate"))
        goto cleanup;
    created = true;

    ts = std::chrono::steady_clock::now();
    for (size_t i = 0; i < map_pages; ++i) {
        const CUdeviceptr map_va = va + static_cast<CUdeviceptr>(i * page_size);
        if (!CheckCu(cuMemMap(map_va, page_size, 0, handle, 0), "cuMemMap"))
            goto cleanup;
        mapped_pages = i + 1;
    }
    tm = std::chrono::steady_clock::now();

    if (!CheckCu(cuMemSetAccess(va, bytes, &access, 1), "cuMemSetAccess"))
        goto cleanup;
    tt = std::chrono::steady_clock::now();

    t.setup_us = std::chrono::duration<double, std::micro>(tm - ts).count();
    t.trigger_us = std::chrono::duration<double, std::micro>(tt - tm).count();
    t.trigger_gpu_us = t.trigger_us;
    t.map_us = std::chrono::duration<double, std::micro>(tt - ts).count();
    t.ok = true;

cleanup:
    while (mapped_pages > 0) {
        mapped_pages--;
        const CUdeviceptr map_va = va + static_cast<CUdeviceptr>(mapped_pages * page_size);
        (void)cuMemUnmap(map_va, page_size);
    }
    if (created)
        (void)cuMemRelease(handle);
    if (reserved)
        (void)cuMemAddressFree(va, bytes);
    return t;
}

MapTimes RunOsdiMapIter(size_t bytes, size_t page_size, OsdiTriggerMode trigger_mode)
{
    namespace core = moonbright::pagemold::core;
    namespace umd = moonbright::pagemold::umd;

    MapTimes t;

    CUdeviceptr va = 0;
    umd::MemHandle handle;
    bool reserved = false;
    bool created = false;
    bool mapped = false;
    CUdeviceptr gpgt_va = 0;
    size_t gpgt_map = 0;

    if (!CheckPm(umd::MemAddressReserveEx(bytes, page_size, false, &va), "MemAddressReserveEx"))
        return t;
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
        opts.do_tlb_flush = false;
        opts.allow_overwrite = true;

        auto ts = std::chrono::steady_clock::now();
        umd::Status map_st = umd::MemMapPtePop(va, bytes, handle, 0, opts);
        auto tt = std::chrono::steady_clock::now();

        if (!CheckPm(map_st, "MemMapPtePop"))
            goto cleanup;
        mapped = true;

        t.setup_us = 0.0;
        t.trigger_us = std::chrono::duration<double, std::micro>(tt - ts).count();

        umd::MapProfileInfo prof = {};
        if (umd::GetLastMapProfile(&prof) && prof.valid && prof.gpu_kernel_us >= 0.0) {
            t.trigger_gpu_us = prof.gpu_kernel_us;
        } else {
            t.trigger_gpu_us = t.trigger_us;
        }
        t.map_us = t.trigger_us;
        t.ok = true;
    }

cleanup:
    if (mapped)
        (void)umd::MemUnmap(va, bytes, true);
    if (created)
        (void)core::pm_mem_release(&handle);
    if (reserved)
        (void)umd::MemAddressFree(va, bytes);
    return t;
}

template <typename Fn>
bool RunLoop(const char* name,
             int warmup,
             int iters,
             Fn&& fn,
             Stats* out_setup,
             Stats* out_trigger,
             Stats* out_trigger_gpu,
             Stats* out_map)
{
    std::vector<double> setup_samples;
    std::vector<double> trigger_samples;
    std::vector<double> trigger_gpu_samples;
    std::vector<double> map_samples;
    setup_samples.reserve(static_cast<size_t>(iters));
    trigger_samples.reserve(static_cast<size_t>(iters));
    trigger_gpu_samples.reserve(static_cast<size_t>(iters));
    map_samples.reserve(static_cast<size_t>(iters));

    for (int i = 0; i < warmup; ++i) {
        MapTimes t = fn();
        if (!t.ok) {
            std::printf("%s warmup failed at iter=%d\n", name, i);
            return false;
        }
    }

    for (int i = 0; i < iters; ++i) {
        MapTimes t = fn();
        if (!t.ok) {
            std::printf("%s failed at iter=%d\n", name, i);
            return false;
        }
        setup_samples.push_back(t.setup_us);
        trigger_samples.push_back(t.trigger_us);
        trigger_gpu_samples.push_back(t.trigger_gpu_us);
        map_samples.push_back(t.map_us);
    }

    *out_setup = ComputeStats(setup_samples);
    *out_trigger = ComputeStats(trigger_samples);
    *out_trigger_gpu = ComputeStats(trigger_gpu_samples);
    *out_map = ComputeStats(map_samples);
    return true;
}

} // namespace

int main(int argc, char** argv)
{
    int iters = 100;
    int warmup = 10;
    int max_mib = 2048;
    OsdiTriggerMode trigger_mode = OsdiTriggerMode::kRange;

    if (argc > 1)
        iters = std::atoi(argv[1]);
    if (argc > 2)
        warmup = std::atoi(argv[2]);
    if (argc > 3)
        max_mib = std::atoi(argv[3]);
    if (argc > 4) {
        const char* mode = argv[4];
        if (mode && mode[0] == 'a')
            trigger_mode = OsdiTriggerMode::kAll;
    }

    if (iters <= 0 || warmup < 0 || max_mib < 2) {
        std::printf("usage: %s [iters>0] [warmup>=0] [max_mib>=2] [osdi_trigger:range|all]\n", argv[0]);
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

    std::printf("BENCH_CONFIG,iters=%d,warmup=%d,page_size_mib=2,max_mib=%d,kind=map,osdi_trigger=%s,points=%zu\n",
                iters,
                warmup,
                max_mib,
                trigger_mode == OsdiTriggerMode::kAll ? "all" : "range",
                sizes.size());
    std::printf("size_mib,"
                "cuda_setup_mean_us,cuda_setup_p50_us,cuda_setup_p95_us,"
                "cuda_trigger_mean_us,cuda_trigger_p50_us,cuda_trigger_p95_us,"
                "cuda_map_mean_us,cuda_map_p50_us,cuda_map_p95_us,"
                "osdi_setup_mean_us,osdi_setup_p50_us,osdi_setup_p95_us,"
                "osdi_trigger_mean_us,osdi_trigger_p50_us,osdi_trigger_p95_us,"
                "osdi_trigger_gpu_mean_us,osdi_trigger_gpu_p50_us,osdi_trigger_gpu_p95_us,"
                "osdi_map_mean_us,osdi_map_p50_us,osdi_map_p95_us\n");

    for (size_t bytes : sizes) {
        Stats cuda_setup, cuda_trigger, cuda_trigger_gpu, cuda_map;
        Stats osdi_setup, osdi_trigger, osdi_trigger_gpu, osdi_map;

        const auto run_cuda = [&]() { return RunCudaMapIter(bytes, page_size); };
        const auto run_osdi = [&]() { return RunOsdiMapIter(bytes, page_size, trigger_mode); };

        if (!RunLoop("CUDA map", warmup, iters, run_cuda, &cuda_setup, &cuda_trigger, &cuda_trigger_gpu, &cuda_map) ||
            !RunLoop("OSDI map", warmup, iters, run_osdi, &osdi_setup, &osdi_trigger, &osdi_trigger_gpu, &osdi_map)) {
            cuCtxDestroy(ctx);
            return 1;
        }

        std::printf("%zu,"
                    "%.3f,%.3f,%.3f,"
                    "%.3f,%.3f,%.3f,"
                    "%.3f,%.3f,%.3f,"
                    "%.3f,%.3f,%.3f,"
                    "%.3f,%.3f,%.3f,"
                    "%.3f,%.3f,%.3f,"
                    "%.3f,%.3f,%.3f\n",
                    static_cast<size_t>(bytes / (1024ULL * 1024ULL)),
                    cuda_setup.mean_us, cuda_setup.p50_us, cuda_setup.p95_us,
                    cuda_trigger.mean_us, cuda_trigger.p50_us, cuda_trigger.p95_us,
                    cuda_map.mean_us, cuda_map.p50_us, cuda_map.p95_us,
                    osdi_setup.mean_us, osdi_setup.p50_us, osdi_setup.p95_us,
                    osdi_trigger.mean_us, osdi_trigger.p50_us, osdi_trigger.p95_us,
                    osdi_trigger_gpu.mean_us, osdi_trigger_gpu.p50_us, osdi_trigger_gpu.p95_us,
                    osdi_map.mean_us, osdi_map.p50_us, osdi_map.p95_us);
    }

    cuCtxDestroy(ctx);
    return 0;
}
