#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "runtime.h"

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

enum class BackendMode {
    kCuda,
    kOsdi,
    kBoth,
};

struct Config {
    BackendMode mode = BackendMode::kBoth;
    int iters = 100;
    int warmup = 10;
    size_t min_bytes = 2ULL * 1024ULL * 1024ULL;
    size_t max_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    bool osdi_runtime_compatible = false;
};

struct TimingRow {
    double malloc_us = -1.0;
    double free_us = -1.0;
};

using Clock = std::chrono::steady_clock;

bool ParseInt(const char* s, int* out) {
    if (s == nullptr || out == nullptr) {
        return false;
    }
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0') {
        return false;
    }
    *out = static_cast<int>(v);
    return true;
}

bool ParseSize(const char* s, size_t* out) {
    if (s == nullptr || out == nullptr) {
        return false;
    }
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (end == s || *end != '\0') {
        return false;
    }
    *out = static_cast<size_t>(v);
    return true;
}

bool ParseArgs(int argc, char** argv, Config* cfg) {
    if (cfg == nullptr) {
        return false;
    }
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
        if (arg == "--mode") {
            if (i + 1 >= argc) return false;
            ++i;
            const std::string mode(argv[i]);
            if (mode == "cuda") cfg->mode = BackendMode::kCuda;
            else if (mode == "osdi") cfg->mode = BackendMode::kOsdi;
            else if (mode == "both") cfg->mode = BackendMode::kBoth;
            else return false;
        } else if (arg == "--iters") {
            if (!next_int(&cfg->iters)) return false;
        } else if (arg == "--warmup") {
            if (!next_int(&cfg->warmup)) return false;
        } else if (arg == "--min-bytes") {
            if (!next_size(&cfg->min_bytes)) return false;
        } else if (arg == "--max-bytes") {
            if (!next_size(&cfg->max_bytes)) return false;
        } else if (arg == "--osdi-runtime-compatible") {
            int v = 0;
            if (!next_int(&v)) return false;
            cfg->osdi_runtime_compatible = (v != 0);
        } else {
            return false;
        }
    }
    return cfg->iters > 0 && cfg->warmup >= 0 && cfg->min_bytes > 0 &&
           cfg->max_bytes >= cfg->min_bytes;
}

void PrintUsage(const char* prog) {
    std::fprintf(stderr,
                 "usage: %s [--mode cuda|osdi|both] [--iters N] [--warmup N]\n"
                 "          [--min-bytes N] [--max-bytes N] [--osdi-runtime-compatible 0|1]\n",
                 prog);
}

std::vector<size_t> BuildSweep(size_t min_bytes, size_t max_bytes) {
    std::vector<size_t> out;
    size_t v = 2ULL * 1024ULL * 1024ULL;
    while (v < min_bytes) {
        v <<= 1;
    }
    while (v <= max_bytes) {
        out.push_back(v);
        if (v == max_bytes) {
            break;
        }
        v <<= 1;
    }
    return out;
}

TimingRow RunCuda(int iters, size_t bytes) {
    TimingRow row{};
    void* ptr = nullptr;
    double malloc_total_us = 0.0;
    double free_total_us = 0.0;
    for (int i = 0; i < iters; ++i) {
        auto t0 = Clock::now();
        cudaError_t alloc_err = cudaMalloc(&ptr, bytes);
        auto t1 = Clock::now();
        if (alloc_err != cudaSuccess) {
            std::fprintf(stderr, "cudaMalloc failed size=%zu err=%s\n", bytes,
                         cudaGetErrorString(alloc_err));
            row.malloc_us = -1.0;
            row.free_us = -1.0;
            return row;
        }
        cudaError_t free_err = cudaFree(ptr);
        auto t2 = Clock::now();
        if (free_err != cudaSuccess) {
            std::fprintf(stderr, "cudaFree failed size=%zu err=%s\n", bytes,
                         cudaGetErrorString(free_err));
            row.malloc_us = -1.0;
            row.free_us = -1.0;
            return row;
        }
        malloc_total_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        free_total_us += std::chrono::duration<double, std::micro>(t2 - t1).count();
    }
    row.malloc_us = malloc_total_us / static_cast<double>(iters);
    row.free_us = free_total_us / static_cast<double>(iters);
    return row;
}

TimingRow RunOsdi(int iters, size_t bytes, bool runtime_compatible) {
    TimingRow row{};
    void* ptr = nullptr;
    double malloc_total_us = 0.0;
    double free_total_us = 0.0;
    for (int i = 0; i < iters; ++i) {
        auto t0 = Clock::now();
        moonbright::pagemold::core::MallocOptions options;
        options.runtime_compatible = runtime_compatible;
        auto alloc_st = moonbright::pagemold::core::pm_malloc(&ptr, bytes, options);
        auto t1 = Clock::now();
        if (alloc_st != moonbright::pagemold::umd::Status::kSuccess) {
            std::fprintf(stderr, "pm_malloc failed size=%zu st=%d\n", bytes,
                         static_cast<int>(alloc_st));
            row.malloc_us = -1.0;
            row.free_us = -1.0;
            return row;
        }
        auto free_st = moonbright::pagemold::core::pm_free(ptr);
        auto t2 = Clock::now();
        if (free_st != moonbright::pagemold::umd::Status::kSuccess) {
            std::fprintf(stderr, "pm_free failed size=%zu st=%d\n", bytes,
                         static_cast<int>(free_st));
            row.malloc_us = -1.0;
            row.free_us = -1.0;
            return row;
        }
        malloc_total_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
        free_total_us += std::chrono::duration<double, std::micro>(t2 - t1).count();
    }
    row.malloc_us = malloc_total_us / static_cast<double>(iters);
    row.free_us = free_total_us / static_cast<double>(iters);
    return row;
}

}  // namespace

int main(int argc, char** argv) {
    Config cfg;
    if (!ParseArgs(argc, argv, &cfg)) {
        PrintUsage(argv[0]);
        return 2;
    }

    CUDA_DRV_CHECK(cuInit(0));
    CUDA_RT_CHECK(cudaFree(0));

    const auto sweep = BuildSweep(cfg.min_bytes, cfg.max_bytes);
    std::puts("bytes,cuda_malloc_us,cuda_free_us,osdi_malloc_us,osdi_free_us,malloc_speedup,free_speedup");

    for (size_t bytes : sweep) {
        if (cfg.mode == BackendMode::kCuda || cfg.mode == BackendMode::kBoth) {
            const TimingRow warm = RunCuda(cfg.warmup, bytes);
            if (warm.malloc_us < 0.0) {
                return 1;
            }
        }
        if (cfg.mode == BackendMode::kOsdi || cfg.mode == BackendMode::kBoth) {
            const TimingRow warm = RunOsdi(cfg.warmup, bytes, cfg.osdi_runtime_compatible);
            if (warm.malloc_us < 0.0) {
                return 1;
            }
        }

        TimingRow cuda_row{};
        TimingRow osdi_row{};
        if (cfg.mode == BackendMode::kCuda || cfg.mode == BackendMode::kBoth) {
            cuda_row = RunCuda(cfg.iters, bytes);
            if (cuda_row.malloc_us < 0.0) {
                return 1;
            }
        }
        if (cfg.mode == BackendMode::kOsdi || cfg.mode == BackendMode::kBoth) {
            osdi_row = RunOsdi(cfg.iters, bytes, cfg.osdi_runtime_compatible);
            if (osdi_row.malloc_us < 0.0) {
                return 1;
            }
        }

        const double malloc_speedup =
            (cuda_row.malloc_us > 0.0 && osdi_row.malloc_us > 0.0)
                ? (cuda_row.malloc_us / osdi_row.malloc_us)
                : -1.0;
        const double free_speedup =
            (cuda_row.free_us > 0.0 && osdi_row.free_us > 0.0)
                ? (cuda_row.free_us / osdi_row.free_us)
                : -1.0;

        std::printf("%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                    bytes,
                    cuda_row.malloc_us,
                    cuda_row.free_us,
                    osdi_row.malloc_us,
                    osdi_row.free_us,
                    malloc_speedup,
                    free_speedup);
    }

    return 0;
}
