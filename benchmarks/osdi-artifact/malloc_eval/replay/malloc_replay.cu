#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include <cuda.h>
#include <cuda_runtime_api.h>

#include "core/runtime.h"
#include "umd_api.h"

namespace {

struct TraceEntry {
    uint64_t seq;
    char api[40];
    size_t size_bytes;
    uint64_t ptr;
    uint64_t arg0;
    uint64_t arg1;
    int64_t latency_ns;
};

struct ReplayResult {
    size_t num_allocs = 0;
    size_t num_frees = 0;
    size_t total_alloc_bytes = 0;
    double total_alloc_us = 0.0;
    double total_free_us = 0.0;
    std::vector<double> alloc_latencies_us;
};

bool IsAllocApi(const char* api)
{
    return std::strcmp(api, "cudaMalloc") == 0 || std::strcmp(api, "cuMemAlloc_v2") == 0;
}

bool IsFreeApi(const char* api)
{
    return std::strcmp(api, "cudaFree") == 0 || std::strcmp(api, "cuMemFree_v2") == 0;
}

std::vector<TraceEntry> LoadTrace(const char* path)
{
    std::vector<TraceEntry> entries;
    FILE* f = std::fopen(path, "r");
    if (!f) {
        std::fprintf(stderr, "Cannot open trace: %s\n", path);
        return entries;
    }

    char line[1024];
    while (std::fgets(line, sizeof(line), f)) {
        // Skip metadata comments and CSV header
        if (line[0] == '#')
            continue;
        if (std::strncmp(line, "seq,", 4) == 0)
            continue;

        TraceEntry e = {};
        char api_buf[64] = {};
        unsigned long long ptr_val = 0, arg0_val = 0, arg1_val = 0;
        // New format: seq,api,size_bytes,ptr,arg0,arg1,latency_ns
        if (std::sscanf(line, "%lu,%63[^,],%zu,0x%llx,0x%llx,0x%llx,%ld",
                        reinterpret_cast<unsigned long*>(&e.seq),
                        api_buf,
                        &e.size_bytes,
                        &ptr_val, &arg0_val, &arg1_val,
                        &e.latency_ns) >= 7) {
            std::strncpy(e.api, api_buf, sizeof(e.api) - 1);
            e.ptr = static_cast<uint64_t>(ptr_val);
            e.arg0 = static_cast<uint64_t>(arg0_val);
            e.arg1 = static_cast<uint64_t>(arg1_val);
            entries.push_back(e);
        }
    }
    std::fclose(f);
    return entries;
}

ReplayResult ReplayCudaMalloc(const std::vector<TraceEntry>& trace, int warmup_iters)
{
    ReplayResult result;

    for (int w = 0; w < warmup_iters; ++w) {
        std::unordered_map<uint64_t, void*> ptr_map;
        for (const auto& e : trace) {
            if (IsAllocApi(e.api)) {
                void* ptr = nullptr;
                cudaMalloc(&ptr, e.size_bytes);
                ptr_map[e.ptr] = ptr;
            } else if (IsFreeApi(e.api)) {
                auto it = ptr_map.find(e.ptr);
                if (it != ptr_map.end()) {
                    cudaFree(it->second);
                    ptr_map.erase(it);
                }
            }
        }
        for (auto& kv : ptr_map)
            cudaFree(kv.second);
    }

    std::unordered_map<uint64_t, void*> ptr_map;
    for (const auto& e : trace) {
        if (IsAllocApi(e.api)) {
            void* ptr = nullptr;
            auto t0 = std::chrono::steady_clock::now();
            cudaError_t err = cudaMalloc(&ptr, e.size_bytes);
            auto t1 = std::chrono::steady_clock::now();
            if (err != cudaSuccess) {
                std::fprintf(stderr, "cudaMalloc(%zu) failed: %s\n",
                             e.size_bytes, cudaGetErrorString(err));
                continue;
            }
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            result.alloc_latencies_us.push_back(us);
            result.total_alloc_us += us;
            result.total_alloc_bytes += e.size_bytes;
            result.num_allocs++;
            ptr_map[e.ptr] = ptr;
        } else if (IsFreeApi(e.api)) {
            auto it = ptr_map.find(e.ptr);
            if (it != ptr_map.end()) {
                auto t0 = std::chrono::steady_clock::now();
                cudaFree(it->second);
                auto t1 = std::chrono::steady_clock::now();
                result.total_free_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
                result.num_frees++;
                ptr_map.erase(it);
            }
        }
    }

    for (auto& kv : ptr_map)
        cudaFree(kv.second);

    return result;
}

ReplayResult ReplayPageMold(const std::vector<TraceEntry>& trace, int warmup_iters)
{
    namespace core = moonbright::pagemold::core;
    namespace umd = moonbright::pagemold::umd;

    ReplayResult result;

    for (int w = 0; w < warmup_iters; ++w) {
        std::unordered_map<uint64_t, void*> ptr_map;
        for (const auto& e : trace) {
            if (IsAllocApi(e.api)) {
                void* ptr = nullptr;
                core::pm_malloc(&ptr, e.size_bytes);
                ptr_map[e.ptr] = ptr;
            } else if (IsFreeApi(e.api)) {
                auto it = ptr_map.find(e.ptr);
                if (it != ptr_map.end()) {
                    core::pm_free(it->second);
                    ptr_map.erase(it);
                }
            }
        }
        for (auto& kv : ptr_map)
            core::pm_free(kv.second);
    }

    std::unordered_map<uint64_t, void*> ptr_map;
    for (const auto& e : trace) {
        if (IsAllocApi(e.api)) {
            void* ptr = nullptr;
            auto t0 = std::chrono::steady_clock::now();
            umd::Status st = core::pm_malloc(&ptr, e.size_bytes);
            auto t1 = std::chrono::steady_clock::now();
            if (st != umd::Status::kSuccess) {
                auto err = umd::GetLastError();
                std::fprintf(stderr, "pm_malloc(%zu) failed: %s\n",
                             e.size_bytes, err.message ? err.message : "");
                continue;
            }
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
            result.alloc_latencies_us.push_back(us);
            result.total_alloc_us += us;
            result.total_alloc_bytes += e.size_bytes;
            result.num_allocs++;
            ptr_map[e.ptr] = ptr;
        } else if (IsFreeApi(e.api)) {
            auto it = ptr_map.find(e.ptr);
            if (it != ptr_map.end()) {
                auto t0 = std::chrono::steady_clock::now();
                core::pm_free(it->second);
                auto t1 = std::chrono::steady_clock::now();
                result.total_free_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
                result.num_frees++;
                ptr_map.erase(it);
            }
        }
    }

    for (auto& kv : ptr_map)
        core::pm_free(kv.second);

    return result;
}

void PrintStats(const char* label, const ReplayResult& r)
{
    double avg_us = r.num_allocs > 0 ? r.total_alloc_us / static_cast<double>(r.num_allocs) : 0.0;

    double p50 = 0, p95 = 0, p99 = 0;
    if (!r.alloc_latencies_us.empty()) {
        auto sorted = r.alloc_latencies_us;
        std::sort(sorted.begin(), sorted.end());
        p50 = sorted[sorted.size() / 2];
        p95 = sorted[(sorted.size() * 95) / 100];
        p99 = sorted[(sorted.size() * 99) / 100];
    }

    std::printf("  [%s] allocs=%zu frees=%zu total_bytes=%zu\n",
                label, r.num_allocs, r.num_frees, r.total_alloc_bytes);
    std::printf("  [%s] alloc: total=%.3fus avg=%.3fus p50=%.3fus p95=%.3fus p99=%.3fus\n",
                label, r.total_alloc_us, avg_us, p50, p95, p99);
    std::printf("  [%s] free:  total=%.3fus\n", label, r.total_free_us);
}

}  // namespace

int main(int argc, char** argv)
{
    if (argc < 2) {
        std::printf("usage: %s <trace.csv> [warmup=2] [--csv-out=file.csv]\n", argv[0]);
        return 1;
    }

    const char* trace_path = argv[1];
    int warmup = 2;
    const char* csv_out = nullptr;

    for (int i = 2; i < argc; ++i) {
        if (std::strncmp(argv[i], "--csv-out=", 10) == 0)
            csv_out = argv[i] + 10;
        else
            warmup = std::atoi(argv[i]);
    }

    auto trace = LoadTrace(trace_path);
    if (trace.empty()) {
        std::fprintf(stderr, "Empty or invalid trace: %s\n", trace_path);
        return 1;
    }

    size_t alloc_count = 0;
    for (const auto& e : trace)
        if (IsAllocApi(e.api))
            alloc_count++;

    std::printf("Trace: %s (%zu entries, %zu allocs, warmup=%d)\n",
                trace_path, trace.size(), alloc_count, warmup);

    if (alloc_count == 0) {
        std::printf("No allocation calls in trace, skipping.\n");
        return 0;
    }

    // Warmup CUDA context
    cudaFree(0);
    CUresult cu_init = cuInit(0);
    if (cu_init != CUDA_SUCCESS) {
        std::fprintf(stderr, "cuInit failed: %d\n", static_cast<int>(cu_init));
        return 1;
    }

    namespace umd = moonbright::pagemold::umd;
    umd::Status init_st = umd::InitForDevice(0);
    if (init_st != umd::Status::kSuccess) {
        auto err = umd::GetLastError();
        std::fprintf(stderr, "PageMold InitForDevice failed: %s\n",
                     err.message ? err.message : "");
        return 1;
    }

    std::printf("\n--- cudaMalloc ---\n");
    auto cuda_result = ReplayCudaMalloc(trace, warmup);
    PrintStats("cudaMalloc", cuda_result);

    std::printf("\n--- PageMold (pm_malloc) ---\n");
    auto pm_result = ReplayPageMold(trace, warmup);
    PrintStats("pm_malloc", pm_result);

    double speedup = (pm_result.total_alloc_us > 0.0)
                         ? cuda_result.total_alloc_us / pm_result.total_alloc_us
                         : 0.0;
    std::printf("\nSpeedup: %.3fx (cudaMalloc/pm_malloc alloc time)\n", speedup);

    if (csv_out) {
        FILE* f = std::fopen(csv_out, "w");
        if (f) {
            std::fprintf(f, "benchmark,num_allocs,total_alloc_bytes,"
                            "cuda_total_us,cuda_avg_us,cuda_p50_us,cuda_p95_us,"
                            "pm_total_us,pm_avg_us,pm_p50_us,pm_p95_us,speedup\n");

            auto percentile = [](const std::vector<double>& v, int pct) -> double {
                if (v.empty()) return 0.0;
                auto s = v;
                std::sort(s.begin(), s.end());
                return s[(s.size() * static_cast<size_t>(pct)) / 100];
            };

            double cuda_avg = cuda_result.num_allocs > 0
                                  ? cuda_result.total_alloc_us / static_cast<double>(cuda_result.num_allocs) : 0.0;
            double pm_avg = pm_result.num_allocs > 0
                                ? pm_result.total_alloc_us / static_cast<double>(pm_result.num_allocs) : 0.0;

            std::fprintf(f, "%s,%zu,%zu,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
                         trace_path,
                         cuda_result.num_allocs,
                         cuda_result.total_alloc_bytes,
                         cuda_result.total_alloc_us, cuda_avg,
                         percentile(cuda_result.alloc_latencies_us, 50),
                         percentile(cuda_result.alloc_latencies_us, 95),
                         pm_result.total_alloc_us, pm_avg,
                         percentile(pm_result.alloc_latencies_us, 50),
                         percentile(pm_result.alloc_latencies_us, 95),
                         speedup);
            std::fclose(f);
            std::printf("CSV written: %s\n", csv_out);
        }
    }

    return 0;
}
