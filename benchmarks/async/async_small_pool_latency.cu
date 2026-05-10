#include <cuda.h>
#include <cuda_runtime.h>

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
    int iters = 1000;
    int warmup = 100;
    int streams = 1;
    size_t min_bytes = 512;
    size_t max_bytes = 2ULL * 1024ULL * 1024ULL;
};

struct DeltaStats {
    unsigned long long alloc = 0;
    unsigned long long free = 0;
    unsigned long long cache_hit = 0;
    unsigned long long cache_miss = 0;
    unsigned long long small_pool_hit = 0;
    unsigned long long small_pool_segments = 0;
};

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
        } else if (arg == "--streams") {
            if (!next_int(&cfg->streams)) return false;
        } else if (arg == "--min-bytes") {
            if (!next_size(&cfg->min_bytes)) return false;
        } else if (arg == "--max-bytes") {
            if (!next_size(&cfg->max_bytes)) return false;
        } else {
            return false;
        }
    }
    return cfg->iters > 0 && cfg->warmup >= 0 && cfg->streams > 0 &&
           cfg->min_bytes > 0 && cfg->max_bytes >= cfg->min_bytes;
}

void PrintUsage(const char* prog) {
    std::fprintf(stderr,
                 "usage: %s [--mode cuda|osdi|both] [--iters N] [--warmup N] [--streams N]\n"
                 "          [--min-bytes N] [--max-bytes N]\n",
                 prog);
}

std::vector<size_t> BuildSweep(size_t min_bytes, size_t max_bytes) {
    std::vector<size_t> out;
    size_t v = 512;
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

moonbright::pagemold::core::AllocatorStats ReadStats() {
    moonbright::pagemold::core::AllocatorStats stats{};
    (void)moonbright::pagemold::core::pm_allocator_get_stats(&stats);
    return stats;
}

DeltaStats DiffStats(const moonbright::pagemold::core::AllocatorStats& before,
                     const moonbright::pagemold::core::AllocatorStats& after) {
    DeltaStats d{};
    d.alloc = after.alloc_count - before.alloc_count;
    d.free = after.free_count - before.free_count;
    d.cache_hit = after.cache_hit_count - before.cache_hit_count;
    d.cache_miss = after.cache_miss_count - before.cache_miss_count;
    d.small_pool_hit = after.small_pool_hit_count - before.small_pool_hit_count;
    d.small_pool_segments = after.small_pool_segment_count;
    return d;
}

double RunCuda(int iters, size_t bytes, const std::vector<cudaStream_t>& streams) {
    cudaEvent_t start = nullptr, stop = nullptr;
    CUDA_RT_CHECK(cudaEventCreate(&start));
    CUDA_RT_CHECK(cudaEventCreate(&stop));
    std::vector<void*> ptrs(streams.size(), nullptr);
    CUDA_RT_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        for (size_t s = 0; s < streams.size(); ++s) {
            CUDA_RT_CHECK(cudaMallocAsync(&ptrs[s], bytes, streams[s]));
            CUDA_RT_CHECK(cudaMemsetAsync(ptrs[s], 0, bytes, streams[s]));
            CUDA_RT_CHECK(cudaFreeAsync(ptrs[s], streams[s]));
        }
    }
    CUDA_RT_CHECK(cudaEventRecord(stop));
    CUDA_RT_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_RT_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_RT_CHECK(cudaEventDestroy(start));
    CUDA_RT_CHECK(cudaEventDestroy(stop));
    return static_cast<double>(ms) * 1000.0 / static_cast<double>(iters);
}

double RunOsdi(int iters, size_t bytes, const std::vector<cudaStream_t>& streams) {
    cudaEvent_t start = nullptr, stop = nullptr;
    CUDA_RT_CHECK(cudaEventCreate(&start));
    CUDA_RT_CHECK(cudaEventCreate(&stop));
    std::vector<void*> ptrs(streams.size(), nullptr);
    CUDA_RT_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) {
        for (size_t s = 0; s < streams.size(); ++s) {
            auto st = moonbright::pagemold::core::pm_malloc_async(&ptrs[s], bytes, streams[s]);
            if (st != moonbright::pagemold::umd::Status::kSuccess) {
                std::fprintf(stderr, "pm_malloc_async failed size=%zu stream=%zu st=%d\n",
                             bytes, s, static_cast<int>(st));
                return -1.0;
            }
            CUDA_RT_CHECK(cudaMemsetAsync(ptrs[s], 0, bytes, streams[s]));
            st = moonbright::pagemold::core::pm_free_async(ptrs[s], streams[s]);
            if (st != moonbright::pagemold::umd::Status::kSuccess) {
                std::fprintf(stderr, "pm_free_async failed size=%zu stream=%zu st=%d\n",
                             bytes, s, static_cast<int>(st));
                return -1.0;
            }
        }
    }
    CUDA_RT_CHECK(cudaEventRecord(stop));
    CUDA_RT_CHECK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CUDA_RT_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_RT_CHECK(cudaEventDestroy(start));
    CUDA_RT_CHECK(cudaEventDestroy(stop));
    return static_cast<double>(ms) * 1000.0 / static_cast<double>(iters);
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

    std::vector<cudaStream_t> streams(static_cast<size_t>(cfg.streams));
    for (int i = 0; i < cfg.streams; ++i) {
        CUDA_RT_CHECK(cudaStreamCreateWithFlags(&streams[static_cast<size_t>(i)], cudaStreamNonBlocking));
    }

    const auto sweep = BuildSweep(cfg.min_bytes, cfg.max_bytes);
    std::puts("bytes,cuda_us,osdi_us,alloc_delta,free_delta,cache_hit_delta,cache_miss_delta,small_pool_hit_delta,small_pool_segments");

    for (size_t bytes : sweep) {
        if (cfg.mode == BackendMode::kCuda || cfg.mode == BackendMode::kBoth) {
            (void)RunCuda(cfg.warmup, bytes, streams);
        }
        moonbright::pagemold::core::AllocatorStats before = ReadStats();
        if (cfg.mode == BackendMode::kOsdi || cfg.mode == BackendMode::kBoth) {
            (void)RunOsdi(cfg.warmup, bytes, streams);
        }

        for (cudaStream_t s : streams) {
            CUDA_RT_CHECK(cudaStreamSynchronize(s));
        }

        double cuda_us = -1.0;
        double osdi_us = -1.0;
        if (cfg.mode == BackendMode::kCuda || cfg.mode == BackendMode::kBoth) {
            cuda_us = RunCuda(cfg.iters, bytes, streams);
        }
        if (cfg.mode == BackendMode::kOsdi || cfg.mode == BackendMode::kBoth) {
            osdi_us = RunOsdi(cfg.iters, bytes, streams);
            if (osdi_us < 0.0) {
                return 1;
            }
        }

        for (cudaStream_t s : streams) {
            CUDA_RT_CHECK(cudaStreamSynchronize(s));
        }
        const auto after = ReadStats();
        const auto delta = DiffStats(before, after);
        std::printf("%zu,%.3f,%.3f,%llu,%llu,%llu,%llu,%llu,%llu\n",
                    bytes,
                    cuda_us,
                    osdi_us,
                    delta.alloc,
                    delta.free,
                    delta.cache_hit,
                    delta.cache_miss,
                    delta.small_pool_hit,
                    delta.small_pool_segments);
    }

    for (cudaStream_t s : streams) {
        CUDA_RT_CHECK(cudaStreamDestroy(s));
    }
    return 0;
}
