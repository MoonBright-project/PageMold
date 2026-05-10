#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "runtime.h"

namespace {

enum class BackendMode {
    kOsdi,
    kCuda,
    kBoth,
};

struct Config {
    BackendMode mode = BackendMode::kBoth;
    int iters = 2000;
    int warmup = 200;
    int seed = 42;
    int budget_gb = 10;
    int probe_mb = 256;
    int probe_interval = 50;
    int size_min_mb = 16;
    int size_max_mb = 64;
    int size_step_mb = 16;
};

struct Block {
    void* ptr = nullptr;
    size_t size = 0;
};

struct Stats {
    const char* name = "";
    int alloc_ok = 0;
    int alloc_fail = 0;
    int free_ok = 0;
    int free_fail = 0;
    int probe_ok = 0;
    int probe_fail = 0;
    int frag_suspect = 0;
    int touch_fail = 0;
    int probe_touch_fail = 0;
    size_t live_peak = 0;
    size_t live_end = 0;
    double elapsed_ms = 0.0;
    moonbright::pagemold::core::AllocatorStats pm_stats{};
    bool has_pm_stats = false;
};

size_t MB(size_t x) { return x * 1024ULL * 1024ULL; }
size_t GB(size_t x) { return x * 1024ULL * 1024ULL * 1024ULL; }

bool ParseInt(const char* s, int* out) {
    if (s == nullptr || out == nullptr) return false;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0') return false;
    *out = static_cast<int>(v);
    return true;
}

bool ParseArgs(int argc, char** argv, Config* cfg) {
    if (cfg == nullptr) return false;
    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        auto next = [&](int* out) -> bool {
            if (i + 1 >= argc) return false;
            ++i;
            return ParseInt(argv[i], out);
        };

        if (std::strcmp(arg, "--mode") == 0) {
            if (i + 1 >= argc) return false;
            ++i;
            if (std::strcmp(argv[i], "osdi") == 0) cfg->mode = BackendMode::kOsdi;
            else if (std::strcmp(argv[i], "cuda") == 0) cfg->mode = BackendMode::kCuda;
            else if (std::strcmp(argv[i], "both") == 0) cfg->mode = BackendMode::kBoth;
            else return false;
        } else if (std::strcmp(arg, "--iters") == 0) {
            if (!next(&cfg->iters)) return false;
        } else if (std::strcmp(arg, "--warmup") == 0) {
            if (!next(&cfg->warmup)) return false;
        } else if (std::strcmp(arg, "--seed") == 0) {
            if (!next(&cfg->seed)) return false;
        } else if (std::strcmp(arg, "--budget-gb") == 0) {
            if (!next(&cfg->budget_gb)) return false;
        } else if (std::strcmp(arg, "--probe-mb") == 0) {
            if (!next(&cfg->probe_mb)) return false;
        } else if (std::strcmp(arg, "--probe-interval") == 0) {
            if (!next(&cfg->probe_interval)) return false;
        } else if (std::strcmp(arg, "--size-min-mb") == 0) {
            if (!next(&cfg->size_min_mb)) return false;
        } else if (std::strcmp(arg, "--size-max-mb") == 0) {
            if (!next(&cfg->size_max_mb)) return false;
        } else if (std::strcmp(arg, "--size-step-mb") == 0) {
            if (!next(&cfg->size_step_mb)) return false;
        } else if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
            return false;
        } else {
            return false;
        }
    }
    if (cfg->iters <= 0 || cfg->warmup < 0 || cfg->budget_gb <= 0 || cfg->probe_mb <= 0 ||
        cfg->probe_interval <= 0 || cfg->size_min_mb <= 0 || cfg->size_max_mb < cfg->size_min_mb ||
        cfg->size_step_mb <= 0) {
        return false;
    }
    return true;
}

void PrintUsage(const char* prog) {
    std::fprintf(stderr,
                 "usage: %s [--mode osdi|cuda|both] [--iters N] [--warmup N] [--seed N]\n"
                 "          [--budget-gb N] [--probe-mb N] [--probe-interval N]\n"
                 "          [--size-min-mb N] [--size-max-mb N] [--size-step-mb N]\n",
                 prog);
}

class Backend {
public:
    virtual ~Backend() = default;
    virtual const char* Name() const = 0;
    virtual bool Alloc(void** ptr, size_t bytes, cudaStream_t stream) = 0;
    virtual bool Free(void* ptr, cudaStream_t stream) = 0;
    virtual void FillExtraStats(Stats*) const {}
};

class OsdiBackend final : public Backend {
public:
    const char* Name() const override { return "osdi_async"; }
    bool Alloc(void** ptr, size_t bytes, cudaStream_t stream) override {
        auto st = moonbright::pagemold::core::pm_malloc_async(ptr, bytes, stream);
        return st == moonbright::pagemold::umd::Status::kSuccess && *ptr != nullptr;
    }
    bool Free(void* ptr, cudaStream_t stream) override {
        auto st = moonbright::pagemold::core::pm_free_async(ptr, stream);
        return st == moonbright::pagemold::umd::Status::kSuccess;
    }
    void FillExtraStats(Stats* s) const override {
        if (s == nullptr) return;
        moonbright::pagemold::core::AllocatorStats out{};
        auto st = moonbright::pagemold::core::pm_allocator_get_stats(&out);
        if (st == moonbright::pagemold::umd::Status::kSuccess) {
            s->pm_stats = out;
            s->has_pm_stats = true;
        }
    }
};

class CudaBackend final : public Backend {
public:
    const char* Name() const override { return "cudaMallocAsync"; }
    bool Alloc(void** ptr, size_t bytes, cudaStream_t stream) override {
        return cudaMallocAsync(ptr, bytes, stream) == cudaSuccess && *ptr != nullptr;
    }
    bool Free(void* ptr, cudaStream_t stream) override {
        return cudaFreeAsync(ptr, stream) == cudaSuccess;
    }
};

std::vector<size_t> BuildSizeClasses(const Config& cfg) {
    std::vector<size_t> out;
    for (int mb = cfg.size_min_mb; mb <= cfg.size_max_mb; mb += cfg.size_step_mb) {
        out.push_back(MB(static_cast<size_t>(mb)));
    }
    return out;
}

bool DriverTouchAsync(void* ptr, size_t bytes, CUstream stream) {
    if (ptr == nullptr || bytes == 0) {
        return true;
    }
    // Touch only a small prefix to validate map accessibility without
    // turning this stress test into a pure memcpy benchmark.
    constexpr size_t kTouchBytes = 4096;
    const size_t touch = std::min(bytes, kTouchBytes);
    static thread_local std::vector<char> hbuf(kTouchBytes, static_cast<char>(0x3f));
    auto st = moonbright::pagemold::umd::MemCopyH2DAsync(
        reinterpret_cast<CUdeviceptr>(ptr), hbuf.data(), touch, stream);
    return st == moonbright::pagemold::umd::Status::kSuccess;
}

Stats RunStress(Backend& backend, const Config& cfg) {
    Stats st{};
    st.name = backend.Name();

    const size_t budget_bytes = GB(static_cast<size_t>(cfg.budget_gb));
    const size_t probe_bytes = MB(static_cast<size_t>(cfg.probe_mb));
    const auto sizes = BuildSizeClasses(cfg);

    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
        st.alloc_fail = cfg.iters;
        return st;
    }

    // Keep CUDA pool from hoarding beyond test budget too aggressively.
    cudaMemPool_t default_pool = nullptr;
    if (cudaDeviceGetDefaultMemPool(&default_pool, 0) == cudaSuccess) {
        uint64_t threshold = static_cast<uint64_t>(budget_bytes);
        (void)cudaMemPoolSetAttribute(default_pool, cudaMemPoolAttrReleaseThreshold, &threshold);
    }

    std::mt19937 rng(static_cast<uint32_t>(cfg.seed));
    std::uniform_int_distribution<size_t> pick_size(0, sizes.size() - 1);
    std::uniform_int_distribution<int> coin(0, 99);

    std::vector<Block> live;
    live.reserve(4096);
    size_t live_bytes = 0;

    auto step = [&](int i, bool measure) {
        const bool force_free = (live_bytes + sizes.front() > budget_bytes);
        const bool do_alloc = live.empty() || (!force_free && coin(rng) < 65);
        if (do_alloc) {
            const size_t req = sizes[pick_size(rng)];
            if (live_bytes + req > budget_bytes) {
                return;
            }
            void* p = nullptr;
            if (!backend.Alloc(&p, req, stream)) {
                ++st.alloc_fail;
                if (budget_bytes >= live_bytes + req) {
                    ++st.frag_suspect;
                }
                return;
            }
            ++st.alloc_ok;
            if (!DriverTouchAsync(p, req, stream)) {
                ++st.touch_fail;
            }
            live.push_back(Block{p, req});
            live_bytes += req;
            st.live_peak = std::max(st.live_peak, live_bytes);
        } else {
            std::uniform_int_distribution<size_t> pick_live(0, live.size() - 1);
            size_t idx = pick_live(rng);
            Block b = live[idx];
            live[idx] = live.back();
            live.pop_back();
            if (!backend.Free(b.ptr, stream)) {
                ++st.free_fail;
                return;
            }
            ++st.free_ok;
            live_bytes -= b.size;
        }

        if (measure && ((i + 1) % cfg.probe_interval == 0) && budget_bytes >= live_bytes + probe_bytes) {
            void* probe = nullptr;
            if (!backend.Alloc(&probe, probe_bytes, stream)) {
                ++st.probe_fail;
                ++st.frag_suspect;
            } else {
                ++st.probe_ok;
                if (!DriverTouchAsync(probe, probe_bytes, stream)) {
                    ++st.probe_touch_fail;
                }
                if (!backend.Free(probe, stream)) {
                    ++st.free_fail;
                }
            }
        }
    };

    for (int i = 0; i < cfg.warmup; ++i) {
        step(i, false);
    }
    (void)cudaStreamSynchronize(stream);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < cfg.iters; ++i) {
        step(i, true);
    }

    for (const auto& b : live) {
        if (!backend.Free(b.ptr, stream)) {
            ++st.free_fail;
        } else {
            ++st.free_ok;
        }
    }
    live.clear();
    live_bytes = 0;
    (void)cudaStreamSynchronize(stream);
    auto t1 = std::chrono::steady_clock::now();

    st.live_end = live_bytes;
    st.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    backend.FillExtraStats(&st);
    (void)cudaStreamDestroy(stream);
    return st;
}

void PrintStats(const Stats& s, const Config& cfg) {
    const double ops = static_cast<double>(cfg.iters);
    const double us_per_iter = (ops > 0.0) ? (s.elapsed_ms * 1000.0 / ops) : 0.0;
    std::printf("backend=%s iters=%d warmup=%d budget_gb=%d sizes_mb=[%d:%d:%d] probe_mb=%d interval=%d\n",
                s.name, cfg.iters, cfg.warmup, cfg.budget_gb,
                cfg.size_min_mb, cfg.size_max_mb, cfg.size_step_mb,
                cfg.probe_mb, cfg.probe_interval);
    std::printf("alloc_ok=%d alloc_fail=%d free_ok=%d free_fail=%d probe_ok=%d probe_fail=%d frag_suspect=%d\n",
                s.alloc_ok, s.alloc_fail, s.free_ok, s.free_fail, s.probe_ok, s.probe_fail,
                s.frag_suspect);
    std::printf("touch_fail=%d probe_touch_fail=%d\n", s.touch_fail, s.probe_touch_fail);
    std::printf("live_peak_mb=%.1f elapsed_ms=%.3f us_per_iter=%.3f\n",
                static_cast<double>(s.live_peak) / (1024.0 * 1024.0),
                s.elapsed_ms, us_per_iter);
    if (s.has_pm_stats) {
        const auto& ps = s.pm_stats;
        std::printf("pagemold_stats alloc=%llu free=%llu slow=%llu cache_hit=%llu cache_miss=%llu cached_mb=%.1f inflight_free=%llu\n",
                    static_cast<unsigned long long>(ps.alloc_count),
                    static_cast<unsigned long long>(ps.free_count),
                    static_cast<unsigned long long>(ps.slow_path_count),
                    static_cast<unsigned long long>(ps.cache_hit_count),
                    static_cast<unsigned long long>(ps.cache_miss_count),
                    static_cast<double>(ps.cached_bytes) / (1024.0 * 1024.0),
                    static_cast<unsigned long long>(ps.inflight_async_free_count));
    }
}

}  // namespace

int main(int argc, char** argv) {
    Config cfg;
    if (!ParseArgs(argc, argv, &cfg)) {
        PrintUsage(argv[0]);
        return 1;
    }

    if (cuInit(0) != CUDA_SUCCESS) {
        std::fprintf(stderr, "cuInit failed\n");
        return 1;
    }
    if (cudaFree(0) != cudaSuccess) {
        std::fprintf(stderr, "cudaFree(0) failed\n");
        return 1;
    }

    // Bound PageMold cache by the same budget unless user explicitly set it.
    if (std::getenv("PAGEMOLD_ASYNC_CACHE_MAX_BYTES") == nullptr) {
        const size_t cap = GB(static_cast<size_t>(cfg.budget_gb));
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%zu", cap);
        setenv("PAGEMOLD_ASYNC_CACHE_MAX_BYTES", buf, 1);
    }
    // Fragmentation stress uses multi-MiB objects; disable multi-page dummy mapping by default
    // to avoid stale external-range conflicts during frequent reserve/free churn.
    if (std::getenv("PAGEMOLD_ASYNC_RESERVE_DUMMY_MAP_MULTI_PAGE") == nullptr) {
        setenv("PAGEMOLD_ASYNC_RESERVE_DUMMY_MAP_MULTI_PAGE", "0", 1);
    }

    int ret = 0;
    if (cfg.mode == BackendMode::kOsdi || cfg.mode == BackendMode::kBoth) {
        OsdiBackend backend;
        const Stats s = RunStress(backend, cfg);
        PrintStats(s, cfg);
        if (s.alloc_fail > 0 || s.free_fail > 0) {
            ret = 2;
        }
    }
    if (cfg.mode == BackendMode::kCuda || cfg.mode == BackendMode::kBoth) {
        CudaBackend backend;
        const Stats s = RunStress(backend, cfg);
        PrintStats(s, cfg);
        if (s.alloc_fail > 0 || s.free_fail > 0) {
            ret = 2;
        }
    }
    return ret;
}
