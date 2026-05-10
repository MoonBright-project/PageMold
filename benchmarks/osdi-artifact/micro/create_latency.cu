#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda.h>

#include "core/runtime.h"
#include "umd_api.h"

namespace {

struct Stats { double mean_us = 0.0; double p50_us = 0.0; double p95_us = 0.0; };

const char* CuName(CUresult r) {
    const char* name = nullptr;
    cuGetErrorName(r, &name);
    return name ? name : "CUDA_ERROR_UNKNOWN";
}

bool CheckCu(CUresult r, const char* what) {
    if (r == CUDA_SUCCESS) return true;
    std::printf("%s failed: %d (%s)\n", what, static_cast<int>(r), CuName(r));
    return false;
}

bool CheckPm(moonbright::pagemold::umd::Status s, const char* what) {
    if (s == moonbright::pagemold::umd::Status::kSuccess) return true;
    const auto err = moonbright::pagemold::umd::GetLastError();
    std::printf("%s failed: status=%d msg=%s\n", what, static_cast<int>(s), err.message ? err.message : "");
    return false;
}

Stats ComputeStats(const std::vector<double>& v) {
    Stats s;
    if (v.empty()) return s;
    auto sorted = v;
    std::sort(sorted.begin(), sorted.end());
    double sum = 0.0;
    for (double x : sorted) sum += x;
    s.mean_us = sum / static_cast<double>(sorted.size());
    s.p50_us = sorted[sorted.size() / 2];
    s.p95_us = sorted[(sorted.size() * 95) / 100];
    return s;
}

std::vector<size_t> BuildSweepSizes(size_t max_bytes) {
    std::vector<size_t> sizes;
    static const size_t kPointsMiB[] = {2, 4, 8, 16, 32, 64, 128, 256};
    for (size_t mib : kPointsMiB) {
        const size_t b = mib * 1024ULL * 1024ULL;
        if (b <= max_bytes) sizes.push_back(b);
    }
    return sizes;
}

bool RunCuda(int iters, int warmup, size_t bytes, Stats* out) {
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    auto iter = [&]() -> double {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = 0;
        CUmemGenericAllocationHandle h = 0;
        auto t0 = std::chrono::steady_clock::now();
        if (!CheckCu(cuMemCreate(&h, bytes, &prop, 0), "cuMemCreate")) return -1.0;
        auto t1 = std::chrono::steady_clock::now();
        if (!CheckCu(cuMemRelease(h), "cuMemRelease")) return -1.0;
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    };
    for (int i = 0; i < warmup; ++i) if (iter() < 0.0) return false;
    for (int i = 0; i < iters; ++i) {
        double us = iter();
        if (us < 0.0) return false;
        samples.push_back(us);
    }
    *out = ComputeStats(samples);
    return true;
}

bool RunOsdi(int iters, int warmup, size_t bytes, size_t page_size, Stats* out) {
    namespace core = moonbright::pagemold::core;
    namespace umd = moonbright::pagemold::umd;
    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    auto iter = [&]() -> double {
        umd::MemHandle h;
        auto t0 = std::chrono::steady_clock::now();
        if (!CheckPm(core::pm_mem_create_with_pfn(bytes, page_size, &h), "pm_mem_create_with_pfn")) return -1.0;
        auto t1 = std::chrono::steady_clock::now();
        if (!CheckPm(core::pm_mem_release(&h), "pm_mem_release")) return -1.0;
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    };
    for (int i = 0; i < warmup; ++i) if (iter() < 0.0) return false;
    for (int i = 0; i < iters; ++i) {
        double us = iter();
        if (us < 0.0) return false;
        samples.push_back(us);
    }
    *out = ComputeStats(samples);
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    int iters = 100;
    int warmup = 10;
    int max_mib = 256;
    if (argc > 1) iters = std::atoi(argv[1]);
    if (argc > 2) warmup = std::atoi(argv[2]);
    if (argc > 3) max_mib = std::atoi(argv[3]);
    if (iters <= 0 || warmup < 0 || max_mib < 2) {
        std::printf("usage: %s [iters>0] [warmup>=0] [max_mib>=2]\n", argv[0]);
        return 1;
    }

    if (!CheckCu(cuInit(0), "cuInit")) return 1;
    CUdevice dev = 0;
    if (!CheckCu(cuDeviceGet(&dev, 0), "cuDeviceGet")) return 1;
    CUcontext ctx = nullptr;
    if (!CheckCu(cuCtxCreate(&ctx, 0, dev), "cuCtxCreate")) return 1;

    const size_t page_size = 2ULL * 1024ULL * 1024ULL;
    const size_t max_bytes = static_cast<size_t>(max_mib) * 1024ULL * 1024ULL;
    auto sizes = BuildSweepSizes(max_bytes);

    std::printf("BENCH_CONFIG,iters=%d,warmup=%d,page_size_mib=2,max_mib=%d,kind=create,points=%zu\n", iters, warmup, max_mib, sizes.size());
    std::printf("size_mib,cuda_create_mean_us,cuda_create_p50_us,cuda_create_p95_us,osdi_create_mean_us,osdi_create_p50_us,osdi_create_p95_us\n");

    for (size_t bytes : sizes) {
        Stats c{}, o{};
        if (!RunCuda(iters, warmup, bytes, &c) || !RunOsdi(iters, warmup, bytes, page_size, &o)) {
            cuCtxDestroy(ctx);
            return 1;
        }
        std::printf("%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                    static_cast<size_t>(bytes / (1024ULL * 1024ULL)),
                    c.mean_us,
                    c.p50_us,
                    c.p95_us,
                    o.mean_us,
                    o.p50_us,
                    o.p95_us);
    }

    cuCtxDestroy(ctx);
    return 0;
}
