#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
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

struct GpuResult {
    bool ok = false;
    Stats stats;
};

const char* CuName(CUresult r)
{
    const char* name = nullptr;
    cuGetErrorName(r, &name);
    return name ? name : "CUDA_ERROR_UNKNOWN";
}

bool CheckCu(CUresult r, const char* what, int gpu = -1)
{
    if (r == CUDA_SUCCESS)
        return true;
    std::fprintf(stderr, "[%s][gpu=%d] failed: %d (%s)\n", what, gpu, static_cast<int>(r), CuName(r));
    return false;
}

std::mutex g_pm_err_mtx;

bool CheckPm(moonbright::pagemold::umd::Status s, const char* what, int gpu = -1)
{
    if (s == moonbright::pagemold::umd::Status::kSuccess)
        return true;
    std::lock_guard<std::mutex> lk(g_pm_err_mtx);
    const auto err = moonbright::pagemold::umd::GetLastError();
    std::fprintf(stderr, "[%s][gpu=%d] failed: status=%d msg=%s\n",
                what, gpu, static_cast<int>(s),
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

// Spin-barrier: each thread increments ready count, then spins until all are ready.
void BarrierWait(std::atomic<int>& ready, int total)
{
    ready.fetch_add(1, std::memory_order_release);
    while (ready.load(std::memory_order_acquire) < total)
        ;
}

// --- CUDA thread worker ---

void CudaWorker(int gpu, int iters, int warmup, size_t bytes,
                std::atomic<int>& barrier, int total_gpus, GpuResult* out)
{
    const size_t page_size = 2ULL * 1024ULL * 1024ULL;
    const size_t map_pages = bytes / page_size;

    CUdevice dev = 0;
    if (!CheckCu(cuDeviceGet(&dev, gpu), "cuDeviceGet", gpu))
        return;
    CUcontext ctx = nullptr;
    if (!CheckCu(cuCtxCreate(&ctx, 0, dev), "cuCtxCreate", gpu))
        return;

    CUdeviceptr va = 0;
    if (!CheckCu(cuMemAddressReserve(&va, bytes, page_size, 0, 0), "cuMemAddressReserve", gpu)) {
        cuCtxDestroy(ctx);
        return;
    }

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = gpu;

    CUmemGenericAllocationHandle handle = 0;
    if (!CheckCu(cuMemCreate(&handle, page_size, &prop, 0), "cuMemCreate", gpu)) {
        cuMemAddressFree(va, bytes);
        cuCtxDestroy(ctx);
        return;
    }

    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = gpu;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    auto map_iter = [&]() -> double {
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < map_pages; ++i) {
            CUdeviceptr map_va = va + static_cast<CUdeviceptr>(i * page_size);
            if (!CheckCu(cuMemMap(map_va, page_size, 0, handle, 0), "cuMemMap", gpu))
                return -1.0;
        }
        if (!CheckCu(cuMemSetAccess(va, bytes, &access, 1), "cuMemSetAccess", gpu))
            return -1.0;
        auto t1 = std::chrono::steady_clock::now();

        for (size_t i = 0; i < map_pages; ++i) {
            CUdeviceptr map_va = va + static_cast<CUdeviceptr>(i * page_size);
            (void)cuMemUnmap(map_va, page_size);
        }
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    };

    for (int i = 0; i < warmup; ++i) {
        if (map_iter() < 0.0) {
            cuMemRelease(handle);
            cuMemAddressFree(va, bytes);
            cuCtxDestroy(ctx);
            return;
        }
    }

    BarrierWait(barrier, total_gpus);

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        double us = map_iter();
        if (us < 0.0) {
            cuMemRelease(handle);
            cuMemAddressFree(va, bytes);
            cuCtxDestroy(ctx);
            return;
        }
        samples.push_back(us);
    }

    out->ok = true;
    out->stats = ComputeStats(samples);

    (void)cuMemRelease(handle);
    (void)cuMemAddressFree(va, bytes);
    (void)cuCtxDestroy(ctx);
}

// --- OSDI thread worker ---

void OsdiWorker(int gpu, int iters, int warmup, size_t bytes,
                std::atomic<int>& barrier, int total_gpus, GpuResult* out)
{
    namespace core = moonbright::pagemold::core;
    namespace umd = moonbright::pagemold::umd;

    const size_t page_size = 2ULL * 1024ULL * 1024ULL;

    if (!CheckPm(umd::InitForDevice(gpu), "InitForDevice", gpu))
        return;

    CUdeviceptr va = 0;
    if (!CheckPm(umd::MemAddressReserveEx(bytes, page_size, false, &va), "MemAddressReserveEx", gpu))
        return;

    umd::MemHandle handle;
    if (!CheckPm(core::pm_mem_create_with_pfn(bytes, page_size, &handle), "pm_mem_create_with_pfn", gpu)) {
        (void)umd::MemAddressFree(va, bytes);
        return;
    }

    CUdeviceptr gpgt_va = 0;
    size_t gpgt_map = 0;
    if (!CheckPm(umd::MemExportUserPageTable(va, bytes, handle, &gpgt_va, &gpgt_map),
                 "MemExportUserPageTable", gpu)) {
        (void)core::pm_mem_release(&handle);
        (void)umd::MemAddressFree(va, bytes);
        return;
    }

    umd::MemMapOptions opts;
    opts.allow_overwrite = true;
    opts.do_tlb_flush = false;

    auto map_iter = [&]() -> double {
        auto t0 = std::chrono::steady_clock::now();
        umd::Status st = umd::MemMapPtePop(va, bytes, handle, 0, opts);
        auto t1 = std::chrono::steady_clock::now();
        if (st != umd::Status::kSuccess) {
            CheckPm(st, "MemMapPtePop", gpu);
            return -1.0;
        }
        (void)umd::MemUnmap(va, bytes, true);
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    };

    for (int i = 0; i < warmup; ++i) {
        if (map_iter() < 0.0) {
            (void)core::pm_mem_release(&handle);
            (void)umd::MemAddressFree(va, bytes);
            return;
        }
    }

    BarrierWait(barrier, total_gpus);

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        double us = map_iter();
        if (us < 0.0) {
            (void)core::pm_mem_release(&handle);
            (void)umd::MemAddressFree(va, bytes);
            return;
        }
        samples.push_back(us);
    }

    out->ok = true;
    out->stats = ComputeStats(samples);

    (void)core::pm_mem_release(&handle);
    (void)umd::MemAddressFree(va, bytes);
}

} // namespace

int main(int argc, char** argv)
{
    int iters = 100;
    int warmup = 10;
    int use_gpus = 4;
    int max_mib = 2048;

    if (argc > 1)
        iters = std::atoi(argv[1]);
    if (argc > 2)
        warmup = std::atoi(argv[2]);
    if (argc > 3)
        use_gpus = std::atoi(argv[3]);
    if (argc > 4)
        max_mib = std::atoi(argv[4]);

    if (iters <= 0 || warmup < 0 || use_gpus <= 0 || max_mib < 2) {
        std::printf("usage: %s [iters>0] [warmup>=0] [gpus>0] [max_mib>=2]\n", argv[0]);
        return 1;
    }

    if (!CheckCu(cuInit(0), "cuInit"))
        return 1;
    int dev_count = 0;
    if (!CheckCu(cuDeviceGetCount(&dev_count), "cuDeviceGetCount"))
        return 1;
    if (dev_count < use_gpus) {
        std::fprintf(stderr, "requested %d GPUs, but only %d visible\n", use_gpus, dev_count);
        return 1;
    }

    const size_t max_bytes = static_cast<size_t>(max_mib) * 1024ULL * 1024ULL;
    const auto sizes = BuildSweepSizes(max_bytes);

    std::printf("BENCH_CONFIG,kind=map_multi_gpu_sweep,iters=%d,warmup=%d,gpus=%d,max_mib=%d,points=%zu\n",
                iters, warmup, use_gpus, max_mib, sizes.size());
    std::printf("size_mib,"
                "cuda_map_mean_us,cuda_map_p50_us,cuda_map_p95_us,"
                "osdi_map_mean_us,osdi_map_p50_us,osdi_map_p95_us\n");
    std::fflush(stdout);

    for (size_t bytes : sizes) {
        const size_t mib = bytes / (1024ULL * 1024ULL);

        // CUDA phase
        std::atomic<int> cuda_barrier{0};
        std::vector<GpuResult> cuda_results(static_cast<size_t>(use_gpus));
        {
            std::vector<std::thread> threads;
            for (int g = 0; g < use_gpus; ++g) {
                threads.emplace_back(CudaWorker, g, iters, warmup, bytes,
                                     std::ref(cuda_barrier), use_gpus,
                                     &cuda_results[static_cast<size_t>(g)]);
            }
            for (auto& t : threads)
                t.join();
        }

        bool cuda_ok = true;
        for (int g = 0; g < use_gpus; ++g) {
            if (!cuda_results[static_cast<size_t>(g)].ok) {
                std::fprintf(stderr, "CUDA gpu=%d failed size=%zuMiB\n", g, mib);
                cuda_ok = false;
            }
        }
        if (!cuda_ok)
            return 1;

        // OSDI phase
        std::atomic<int> osdi_barrier{0};
        std::vector<GpuResult> osdi_results(static_cast<size_t>(use_gpus));
        {
            std::vector<std::thread> threads;
            for (int g = 0; g < use_gpus; ++g) {
                threads.emplace_back(OsdiWorker, g, iters, warmup, bytes,
                                     std::ref(osdi_barrier), use_gpus,
                                     &osdi_results[static_cast<size_t>(g)]);
            }
            for (auto& t : threads)
                t.join();
        }

        bool osdi_ok = true;
        for (int g = 0; g < use_gpus; ++g) {
            if (!osdi_results[static_cast<size_t>(g)].ok) {
                std::fprintf(stderr, "OSDI gpu=%d failed size=%zuMiB\n", g, mib);
                osdi_ok = false;
            }
        }
        if (!osdi_ok)
            return 1;

        double cm = 0, cp50 = 0, cp95 = 0, om = 0, op50 = 0, op95 = 0;
        double n = static_cast<double>(use_gpus);
        for (int g = 0; g < use_gpus; ++g) {
            cm += cuda_results[static_cast<size_t>(g)].stats.mean_us;
            cp50 += cuda_results[static_cast<size_t>(g)].stats.p50_us;
            cp95 += cuda_results[static_cast<size_t>(g)].stats.p95_us;
            om += osdi_results[static_cast<size_t>(g)].stats.mean_us;
            op50 += osdi_results[static_cast<size_t>(g)].stats.p50_us;
            op95 += osdi_results[static_cast<size_t>(g)].stats.p95_us;
        }

        std::printf("%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                    mib,
                    cm / n, cp50 / n, cp95 / n,
                    om / n, op50 / n, op95 / n);
        std::fflush(stdout);
    }

    return 0;
}
