#include <cuda.h>
#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "umd_api.h"

namespace {
using Clock = std::chrono::steady_clock;
using moonbright::pagemold::umd::GetLastMapProfile;
using moonbright::pagemold::umd::MapProfileInfo;
using moonbright::pagemold::umd::MemAddressFree;
using moonbright::pagemold::umd::MemAddressReserveEx;
using moonbright::pagemold::umd::MemCreateWithPFN;
using moonbright::pagemold::umd::MemHandle;
using moonbright::pagemold::umd::MemMapOptions;
using moonbright::pagemold::umd::MemMapPtePop;
using moonbright::pagemold::umd::MemRelease;
using moonbright::pagemold::umd::MemUnmap;
using moonbright::pagemold::umd::Status;

struct Config {
    int iters = 50;
    int warmup = 5;
    size_t min_bytes = 2ULL * 1024ULL * 1024ULL;
    size_t max_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
};

bool ParseInt(const char* s, int* out) {
    char* e = nullptr;
    long v = strtol(s, &e, 10);
    if (e == s || *e != '\0') return false;
    *out = (int)v;
    return true;
}
bool ParseSize(const char* s, size_t* out) {
    char* e = nullptr;
    unsigned long long v = strtoull(s, &e, 10);
    if (e == s || *e != '\0') return false;
    *out = (size_t)v;
    return true;
}

bool ParseArgs(int argc, char** argv, Config* cfg) {
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        auto next_int = [&](int* o) {
            if (i + 1 >= argc) return false;
            ++i;
            return ParseInt(argv[i], o);
        };
        auto next_size = [&](size_t* o) {
            if (i + 1 >= argc) return false;
            ++i;
            return ParseSize(argv[i], o);
        };
        if (a == "--iters") { if (!next_int(&cfg->iters)) return false; }
        else if (a == "--warmup") { if (!next_int(&cfg->warmup)) return false; }
        else if (a == "--min-bytes") { if (!next_size(&cfg->min_bytes)) return false; }
        else if (a == "--max-bytes") { if (!next_size(&cfg->max_bytes)) return false; }
        else return false;
    }
    return cfg->iters > 0 && cfg->warmup >= 0 &&
           cfg->min_bytes > 0 && cfg->max_bytes >= cfg->min_bytes;
}

void PrintUsage(const char* prog) {
    std::fprintf(stderr,
                 "usage: %s [--iters N] [--warmup N] [--min-bytes N] [--max-bytes N]\n",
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

bool EnsureCtx() {
    if (cuInit(0) != CUDA_SUCCESS) return false;
    if (cudaFree(0) != cudaSuccess) return false;
    return true;
}

// Allocate VA + handle once, then run repeated map-with-flush iterations.
// Returns false on fatal error.
bool RunSweepEntry(size_t bytes, int warmup, int iters, double* out_avg_us) {
    const size_t page = 2ULL * 1024ULL * 1024ULL;

    // 1. Reserve VA (raw mode → cross-engine v2 path)
    CUdeviceptr va = 0;
    auto st = MemAddressReserveEx(bytes, page, false, &va);
    if (st != Status::kSuccess) {
        std::fprintf(stderr, "MemAddressReserveEx failed st=%d\n", (int)st);
        return false;
    }

    // 2. Create physical backing
    MemHandle handle;
    st = MemCreateWithPFN(bytes, page, &handle);
    if (st != Status::kSuccess) {
        std::fprintf(stderr, "MemCreateWithPFN failed st=%d\n", (int)st);
        (void)MemAddressFree(va, bytes);
        return false;
    }

    MemMapOptions opts_flush;
    opts_flush.allow_overwrite = true;
    opts_flush.do_tlb_flush = true;

    // 3. Warmup: map-with-flush to prime EnsureCrossSem and caches
    for (int i = 0; i < warmup; ++i) {
        cudaDeviceSynchronize();
        st = MemMapPtePop(va, bytes, handle, 0, opts_flush);
        if (st != Status::kSuccess) {
            std::fprintf(stderr, "warmup MemMapPtePop failed st=%d\n", (int)st);
            (void)MemRelease(&handle);
            (void)MemAddressFree(va, bytes);
            return false;
        }
    }

    // 4. Timed iterations: re-map with overwrite + flush each time
    double total_us = 0.0;
    for (int i = 0; i < iters; ++i) {
        cudaDeviceSynchronize();

        st = MemMapPtePop(va, bytes, handle, 0, opts_flush);
        if (st != Status::kSuccess) {
            std::fprintf(stderr, "MemMapPtePop failed at iter %d st=%d\n", i, (int)st);
            (void)MemRelease(&handle);
            (void)MemAddressFree(va, bytes);
            return false;
        }

        MapProfileInfo prof;
        if (GetLastMapProfile(&prof) && prof.valid) {
            total_us += prof.tlb_flush_us;
        } else {
            std::fprintf(stderr, "GetLastMapProfile failed at iter %d\n", i);
            (void)MemRelease(&handle);
            (void)MemAddressFree(va, bytes);
            return false;
        }
    }

    *out_avg_us = total_us / (double)iters;

    // 5. Cleanup
    (void)MemUnmap(va, bytes, false);
    (void)MemRelease(&handle);
    (void)MemAddressFree(va, bytes);
    return true;
}
}  // namespace

int main(int argc, char** argv) {
    Config cfg;
    if (!ParseArgs(argc, argv, &cfg)) {
        PrintUsage(argv[0]);
        return 2;
    }
    if (!EnsureCtx()) return 1;

    auto sweep = BuildSweep(cfg.min_bytes, cfg.max_bytes);
    std::puts("bytes,tlb_flush_v2_us");
    for (size_t bytes : sweep) {
        double avg_us = 0.0;
        if (!RunSweepEntry(bytes, cfg.warmup, cfg.iters, &avg_us)) return 1;
        std::printf("%zu,%.3f\n", bytes, avg_us);
    }
    return 0;
}
