#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "runtime.h"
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
    int iters = 50;
    int warmup = 5;
    size_t min_bytes = 2ULL * 1024ULL * 1024ULL;
    size_t max_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    bool runtime_compatible = false;
    bool contig = false;
};

struct TimingRow {
    double reserve_us = -1.0;
    double create_us = -1.0;
    double map_us = -1.0;
    double malloc_us = -1.0;
    double unmap_us = -1.0;
    double release_us = -1.0;
    double free_va_us = -1.0;
    double free_total_us = -1.0;
};

using Clock = std::chrono::steady_clock;

bool ParseInt(const char* s, int* out) {
    if (s == nullptr || out == nullptr) return false;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0') return false;
    *out = static_cast<int>(v);
    return true;
}

bool ParseSize(const char* s, size_t* out) {
    if (s == nullptr || out == nullptr) return false;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (end == s || *end != '\0') return false;
    *out = static_cast<size_t>(v);
    return true;
}

bool ParseArgs(int argc, char** argv, Config* cfg) {
    if (cfg == nullptr) return false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        auto next_int = [&](int* out) -> bool {
            if (i + 1 >= argc) return false;
            ++i;
            return ParseInt(argv[i], out);
        };
        auto next_size = [&](size_t* out) -> bool {
            if (i + 1 >= argc) return false;
            ++i;
            return ParseSize(argv[i], out);
        };
        if (arg == "--iters") {
            if (!next_int(&cfg->iters)) return false;
        } else if (arg == "--warmup") {
            if (!next_int(&cfg->warmup)) return false;
        } else if (arg == "--min-bytes") {
            if (!next_size(&cfg->min_bytes)) return false;
        } else if (arg == "--max-bytes") {
            if (!next_size(&cfg->max_bytes)) return false;
        } else if (arg == "--runtime-compatible") {
            int v = 0;
            if (!next_int(&v)) return false;
            cfg->runtime_compatible = (v != 0);
        } else if (arg == "--contig") {
            int v = 0;
            if (!next_int(&v)) return false;
            cfg->contig = (v != 0);
        } else {
            return false;
        }
    }
    return cfg->iters > 0 && cfg->warmup >= 0 && cfg->min_bytes > 0 &&
           cfg->max_bytes >= cfg->min_bytes;
}

void PrintUsage(const char* prog) {
    std::fprintf(stderr,
                 "usage: %s [--iters N] [--warmup N] [--min-bytes N] [--max-bytes N]\\n"
                 "          [--runtime-compatible 0|1] [--contig 0|1]\\n",
                 prog);
}

std::vector<size_t> BuildSweep(size_t min_bytes, size_t max_bytes) {
    std::vector<size_t> out;
    size_t v = 2ULL * 1024ULL * 1024ULL;
    while (v < min_bytes) v <<= 1;
    while (v <= max_bytes) {
        out.push_back(v);
        if (v == max_bytes) break;
        v <<= 1;
    }
    return out;
}

TimingRow RunOsdi(int iters, size_t bytes, bool runtime_compatible, bool contig) {
    TimingRow row{};
    double reserve_total = 0.0;
    double create_total = 0.0;
    double map_total = 0.0;
    double malloc_total = 0.0;
    double unmap_total = 0.0;
    double release_total = 0.0;
    double free_va_total = 0.0;
    double free_total = 0.0;

    const size_t page_size = 2ULL * 1024ULL * 1024ULL;
    const size_t aligned = ((bytes + page_size - 1) / page_size) * page_size;

    for (int i = 0; i < iters; ++i) {
        CUdeviceptr va = 0;
        moonbright::pagemold::umd::MemHandle handle;
        moonbright::pagemold::umd::MemMapOptions map_opts;
        map_opts.allow_overwrite = false;
        map_opts.do_tlb_flush = true;

        auto t0 = Clock::now();
        auto st = moonbright::pagemold::umd::MemAddressReserveEx(aligned, page_size,
                                                                 runtime_compatible, &va);
        auto t1 = Clock::now();
        if (st != moonbright::pagemold::umd::Status::kSuccess) {
            std::fprintf(stderr, "MemAddressReserveEx failed size=%zu st=%d\n", bytes,
                         static_cast<int>(st));
            return row;
        }

        if (contig) {
            st = moonbright::pagemold::umd::MemCreateContig(aligned, page_size, &handle);
        }
        else {
            st = moonbright::pagemold::umd::MemCreateWithPFN(aligned, page_size, &handle);
        }
        auto t2 = Clock::now();
        if (st != moonbright::pagemold::umd::Status::kSuccess) {
            std::fprintf(stderr, "%s failed size=%zu st=%d\n",
                         contig ? "MemCreateContig" : "MemCreateWithPFN",
                         bytes,
                         static_cast<int>(st));
            moonbright::pagemold::umd::MemAddressFree(va, aligned);
            return row;
        }

        if (contig) {
            st = moonbright::pagemold::umd::MemMapPtePopContig(va, aligned, handle, 0, map_opts);
        }
        else {
            st = moonbright::pagemold::umd::MemMapPtePop(va, aligned, handle, 0, map_opts);
        }
        auto t3 = Clock::now();
        if (st != moonbright::pagemold::umd::Status::kSuccess) {
            std::fprintf(stderr, "%s failed size=%zu st=%d\n",
                         contig ? "MemMapPtePopContig" : "MemMapPtePop",
                         bytes,
                         static_cast<int>(st));
            moonbright::pagemold::umd::MemRelease(&handle);
            moonbright::pagemold::umd::MemAddressFree(va, aligned);
            return row;
        }

        st = moonbright::pagemold::umd::MemUnmap(va, aligned, true);
        auto t4 = Clock::now();
        if (st != moonbright::pagemold::umd::Status::kSuccess) {
            std::fprintf(stderr, "MemUnmap failed size=%zu st=%d\n", bytes,
                         static_cast<int>(st));
            return row;
        }

        st = moonbright::pagemold::umd::MemRelease(&handle);
        auto t5 = Clock::now();
        if (st != moonbright::pagemold::umd::Status::kSuccess) {
            std::fprintf(stderr, "MemRelease failed size=%zu st=%d\n", bytes,
                         static_cast<int>(st));
            return row;
        }

        st = moonbright::pagemold::umd::MemAddressFree(va, aligned);
        auto t6 = Clock::now();
        if (st != moonbright::pagemold::umd::Status::kSuccess) {
            std::fprintf(stderr, "MemAddressFree failed size=%zu st=%d\n", bytes,
                         static_cast<int>(st));
            return row;
        }

        reserve_total += std::chrono::duration<double, std::micro>(t1 - t0).count();
        create_total += std::chrono::duration<double, std::micro>(t2 - t1).count();
        map_total += std::chrono::duration<double, std::micro>(t3 - t2).count();
        malloc_total += std::chrono::duration<double, std::micro>(t3 - t0).count();
        unmap_total += std::chrono::duration<double, std::micro>(t4 - t3).count();
        release_total += std::chrono::duration<double, std::micro>(t5 - t4).count();
        free_va_total += std::chrono::duration<double, std::micro>(t6 - t5).count();
        free_total += std::chrono::duration<double, std::micro>(t6 - t3).count();
    }

    const double denom = static_cast<double>(iters);
    row.reserve_us = reserve_total / denom;
    row.create_us = create_total / denom;
    row.map_us = map_total / denom;
    row.malloc_us = malloc_total / denom;
    row.unmap_us = unmap_total / denom;
    row.release_us = release_total / denom;
    row.free_va_us = free_va_total / denom;
    row.free_total_us = free_total / denom;
    return row;
}

}  // namespace

int main(int argc, char** argv) {
    Config cfg;
    if (!ParseArgs(argc, argv, &cfg)) {
        PrintUsage(argv[0]);
        return 2;
    }

    if (cfg.contig && cfg.runtime_compatible) {
        std::fprintf(stderr, "contig breakdown only supports raw mode in this revision\n");
        return 2;
    }

    CUDA_DRV_CHECK(cuInit(0));
    CUDA_RT_CHECK(cudaFree(0));

    const auto sweep = BuildSweep(cfg.min_bytes, cfg.max_bytes);
    std::puts("bytes,reserve_us,create_us,map_us,malloc_total_us,unmap_us,release_us,free_va_us,free_total_us");
    for (size_t bytes : sweep) {
        if (cfg.warmup > 0) {
            const auto warm = RunOsdi(cfg.warmup, bytes, cfg.runtime_compatible, cfg.contig);
            if (warm.malloc_us < 0.0) return 1;
        }
        const auto row = RunOsdi(cfg.iters, bytes, cfg.runtime_compatible, cfg.contig);
        if (row.malloc_us < 0.0) return 1;
        std::printf("%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                    bytes, row.reserve_us, row.create_us, row.map_us, row.malloc_us,
                    row.unmap_us, row.release_us, row.free_va_us, row.free_total_us);
    }
    return 0;
}
