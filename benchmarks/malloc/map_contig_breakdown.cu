#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "umd_api.h"

#define CUDA_RT_CHECK(expr)                                                          \
    do {                                                                             \
        cudaError_t _err = (expr);                                                   \
        if (_err != cudaSuccess) {                                                   \
            std::fprintf(stderr, "CUDA runtime error: %s\n", cudaGetErrorString(_err)); \
            return 1;                                                                \
        }                                                                            \
    } while (0)

#define CUDA_DRV_CHECK(expr)                                                         \
    do {                                                                             \
        CUresult _err = (expr);                                                      \
        if (_err != CUDA_SUCCESS) {                                                  \
            std::fprintf(stderr, "CUDA driver error: %d\n", static_cast<int>(_err)); \
            return 1;                                                                \
        }                                                                            \
    } while (0)

namespace {

struct Config {
    int iters = 30;
    int warmup = 3;
    size_t min_bytes = 2ULL * 1024ULL * 1024ULL;
    size_t max_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
};

struct TimingRow {
    double payload_create_us = -1.0;
    double payload_map_us = -1.0;
    double payload_ensure_us = -1.0;
    double payload_export_us = -1.0;
    double payload_scratch_us = -1.0;
    double payload_h2d_us = -1.0;
    double payload_launch_us = -1.0;
    double payload_sync_us = -1.0;
    double payload_tlb_us = -1.0;
    double contig_create_us = -1.0;
    double contig_map_us = -1.0;
    double contig_ensure_us = -1.0;
    double contig_export_us = -1.0;
    double contig_launch_us = -1.0;
    double contig_sync_us = -1.0;
    double contig_tlb_us = -1.0;
    double create_speedup = -1.0;
    double map_speedup = -1.0;
};

using Clock = std::chrono::steady_clock;
using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemAddressReserveEx;
using moonbright::pagemold::umd::MemCreateContig;
using moonbright::pagemold::umd::MemCreateWithPFN;
using moonbright::pagemold::umd::GetLastMapProfile;
using moonbright::pagemold::umd::MemHandle;
using moonbright::pagemold::umd::MemMapOptions;
using moonbright::pagemold::umd::MemMapPtePop;
using moonbright::pagemold::umd::MemMapPtePopContig;
using moonbright::pagemold::umd::MapProfileInfo;
using moonbright::pagemold::umd::MemRelease;
using moonbright::pagemold::umd::MemUnmap;
using moonbright::pagemold::umd::Status;

bool ParseInt(const char* s, int* out)
{
    if (s == nullptr || out == nullptr)
        return false;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0')
        return false;
    *out = static_cast<int>(v);
    return true;
}

bool ParseSize(const char* s, size_t* out)
{
    if (s == nullptr || out == nullptr)
        return false;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (end == s || *end != '\0')
        return false;
    *out = static_cast<size_t>(v);
    return true;
}

bool ParseArgs(int argc, char** argv, Config* cfg)
{
    if (cfg == nullptr)
        return false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        auto next_int = [&](int* out) -> bool {
            if (i + 1 >= argc)
                return false;
            ++i;
            return ParseInt(argv[i], out);
        };
        auto next_size = [&](size_t* out) -> bool {
            if (i + 1 >= argc)
                return false;
            ++i;
            return ParseSize(argv[i], out);
        };
        if (arg == "--iters") {
            if (!next_int(&cfg->iters))
                return false;
        }
        else if (arg == "--warmup") {
            if (!next_int(&cfg->warmup))
                return false;
        }
        else if (arg == "--min-bytes") {
            if (!next_size(&cfg->min_bytes))
                return false;
        }
        else if (arg == "--max-bytes") {
            if (!next_size(&cfg->max_bytes))
                return false;
        }
        else {
            return false;
        }
    }
    return cfg->iters > 0 && cfg->warmup >= 0 && cfg->min_bytes > 0 &&
           cfg->max_bytes >= cfg->min_bytes;
}

void PrintUsage(const char* prog)
{
    std::fprintf(stderr,
                 "usage: %s [--iters N] [--warmup N] [--min-bytes N] [--max-bytes N]\n",
                 prog);
}

std::vector<size_t> BuildSweep(size_t min_bytes, size_t max_bytes)
{
    std::vector<size_t> out;
    size_t v = 2ULL * 1024ULL * 1024ULL;
    while (v < min_bytes)
        v <<= 1;
    while (v <= max_bytes) {
        out.push_back(v);
        if (v == max_bytes)
            break;
        v <<= 1;
    }
    return out;
}

bool RunOne(size_t bytes,
            bool contig,
            double* out_create_us,
            double* out_map_us,
            MapProfileInfo* out_profile)
{
    const size_t page_size = 2ULL * 1024ULL * 1024ULL;
    const size_t aligned = ((bytes + page_size - 1) / page_size) * page_size;
    CUdeviceptr va = 0;
    MemHandle handle;
    MemMapOptions opts;
    opts.allow_overwrite = false;
    opts.do_tlb_flush = true;

    auto st = MemAddressReserveEx(aligned, page_size, false, &va);
    if (st != Status::kSuccess) {
        std::fprintf(stderr, "MemAddressReserveEx failed size=%zu st=%d\n", bytes, static_cast<int>(st));
        return false;
    }

    auto t0 = Clock::now();
    st = contig ? MemCreateContig(aligned, page_size, &handle)
                : MemCreateWithPFN(aligned, page_size, &handle);
    auto t1 = Clock::now();
    if (st != Status::kSuccess) {
        std::fprintf(stderr, "%s failed size=%zu st=%d\n",
                     contig ? "MemCreateContig" : "MemCreateWithPFN",
                     bytes,
                     static_cast<int>(st));
        MemAddressFree(va, aligned);
        return false;
    }

    st = contig ? MemMapPtePopContig(va, aligned, handle, 0, opts)
                : MemMapPtePop(va, aligned, handle, 0, opts);
    auto t2 = Clock::now();
    if (st != Status::kSuccess) {
        std::fprintf(stderr, "%s failed size=%zu st=%d\n",
                     contig ? "MemMapPtePopContig" : "MemMapPtePop",
                     bytes,
                     static_cast<int>(st));
        MemRelease(&handle);
        MemAddressFree(va, aligned);
        return false;
    }

    *out_create_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    *out_map_us = std::chrono::duration<double, std::micro>(t2 - t1).count();
    if (out_profile != nullptr) {
        *out_profile = MapProfileInfo{};
        (void)GetLastMapProfile(out_profile);
    }

    (void)MemUnmap(va, aligned, true);
    (void)MemRelease(&handle);
    (void)MemAddressFree(va, aligned);
    return true;
}

TimingRow RunCompare(int iters, size_t bytes)
{
    TimingRow row{};
    double payload_create_total = 0.0;
    double payload_map_total = 0.0;
    double payload_ensure_total = 0.0;
    double payload_export_total = 0.0;
    double payload_scratch_total = 0.0;
    double payload_h2d_total = 0.0;
    double payload_launch_total = 0.0;
    double payload_sync_total = 0.0;
    double payload_tlb_total = 0.0;
    double contig_create_total = 0.0;
    double contig_map_total = 0.0;
    double contig_ensure_total = 0.0;
    double contig_export_total = 0.0;
    double contig_launch_total = 0.0;
    double contig_sync_total = 0.0;
    double contig_tlb_total = 0.0;

    for (int i = 0; i < iters; ++i) {
        double create_us = 0.0;
        double map_us = 0.0;
        MapProfileInfo profile{};
        if (!RunOne(bytes, false, &create_us, &map_us, &profile))
            return row;
        payload_create_total += create_us;
        payload_map_total += map_us;
        payload_ensure_total += profile.ensure_range_us;
        payload_export_total += profile.export_pgt_us;
        payload_scratch_total += profile.scratch_us;
        payload_h2d_total += profile.payload_h2d_us;
        payload_launch_total += profile.host_launch_us;
        payload_sync_total += profile.host_sync_us;
        payload_tlb_total += profile.tlb_flush_us;

        if (!RunOne(bytes, true, &create_us, &map_us, &profile))
            return row;
        contig_create_total += create_us;
        contig_map_total += map_us;
        contig_ensure_total += profile.ensure_range_us;
        contig_export_total += profile.export_pgt_us;
        contig_launch_total += profile.host_launch_us;
        contig_sync_total += profile.host_sync_us;
        contig_tlb_total += profile.tlb_flush_us;
    }

    const double denom = static_cast<double>(iters);
    row.payload_create_us = payload_create_total / denom;
    row.payload_map_us = payload_map_total / denom;
    row.payload_ensure_us = payload_ensure_total / denom;
    row.payload_export_us = payload_export_total / denom;
    row.payload_scratch_us = payload_scratch_total / denom;
    row.payload_h2d_us = payload_h2d_total / denom;
    row.payload_launch_us = payload_launch_total / denom;
    row.payload_sync_us = payload_sync_total / denom;
    row.payload_tlb_us = payload_tlb_total / denom;
    row.contig_create_us = contig_create_total / denom;
    row.contig_map_us = contig_map_total / denom;
    row.contig_ensure_us = contig_ensure_total / denom;
    row.contig_export_us = contig_export_total / denom;
    row.contig_launch_us = contig_launch_total / denom;
    row.contig_sync_us = contig_sync_total / denom;
    row.contig_tlb_us = contig_tlb_total / denom;
    row.create_speedup = row.payload_create_us / row.contig_create_us;
    row.map_speedup = row.payload_map_us / row.contig_map_us;
    return row;
}

}  // namespace

int main(int argc, char** argv)
{
    Config cfg;
    if (!ParseArgs(argc, argv, &cfg)) {
        PrintUsage(argv[0]);
        return 2;
    }

    CUDA_DRV_CHECK(cuInit(0));
    CUDA_RT_CHECK(cudaFree(0));

    const auto sweep = BuildSweep(cfg.min_bytes, cfg.max_bytes);
    std::puts("bytes,payload_create_us,payload_map_us,payload_ensure_us,payload_export_us,payload_scratch_us,payload_h2d_us,payload_launch_us,payload_sync_us,payload_tlb_us,contig_create_us,contig_map_us,contig_ensure_us,contig_export_us,contig_launch_us,contig_sync_us,contig_tlb_us,create_speedup,map_speedup");
    for (size_t bytes : sweep) {
        if (cfg.warmup > 0) {
            const auto warm = RunCompare(cfg.warmup, bytes);
            if (warm.payload_create_us < 0.0)
                return 1;
        }
        const auto row = RunCompare(cfg.iters, bytes);
        if (row.payload_create_us < 0.0)
            return 1;
        std::printf("%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                    bytes,
                    row.payload_create_us,
                    row.payload_map_us,
                    row.payload_ensure_us,
                    row.payload_export_us,
                    row.payload_scratch_us,
                    row.payload_h2d_us,
                    row.payload_launch_us,
                    row.payload_sync_us,
                    row.payload_tlb_us,
                    row.contig_create_us,
                    row.contig_map_us,
                    row.contig_ensure_us,
                    row.contig_export_us,
                    row.contig_launch_us,
                    row.contig_sync_us,
                    row.contig_tlb_us,
                    row.create_speedup,
                    row.map_speedup);
    }
    return 0;
}
