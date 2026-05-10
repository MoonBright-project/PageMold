#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include <cuda.h>

#include <sys/wait.h>
#include <unistd.h>

#include "core/runtime.h"
#include "umd_api.h"

namespace {

enum class Mode : int {
    kCudaMap = 0,
    kOsdiMap = 1,
};

struct Stats {
    double mean_us = 0.0;
    double p50_us = 0.0;
    double p95_us = 0.0;
};

struct ResultPod {
    int ok = 0;
    int gpu = -1;
    int mode = 0;
    double mean_us = 0.0;
    double p50_us = 0.0;
    double p95_us = 0.0;
};

const char* CuName(CUresult r)
{
    const char* name = nullptr;
    cuGetErrorName(r, &name);
    return name ? name : "CUDA_ERROR_UNKNOWN";
}

bool CheckCu(CUresult r, const char* what, int gpu)
{
    if (r == CUDA_SUCCESS)
        return true;
    std::printf("[%s][gpu=%d] failed: %d (%s)\n", what, gpu, static_cast<int>(r), CuName(r));
    return false;
}

bool CheckPm(moonbright::pagemold::umd::Status s, const char* what, int gpu)
{
    if (s == moonbright::pagemold::umd::Status::kSuccess)
        return true;
    const auto err = moonbright::pagemold::umd::GetLastError();
    std::printf("[%s][gpu=%d] failed: status=%d msg=%s\n",
                what,
                gpu,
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

bool WaitStartSignal(int start_fd)
{
    char token = 0;
    return read(start_fd, &token, 1) == 1;
}

bool RunCudaMapChild(int gpu, int iters, size_t bytes, int warmup, int start_fd, ResultPod* out)
{
    const size_t page_size = 2ULL * 1024ULL * 1024ULL;
    const size_t map_pages = bytes / page_size;

    CUdevice dev = 0;
    if (!CheckCu(cuDeviceGet(&dev, gpu), "cuDeviceGet", gpu))
        return false;
    CUcontext ctx = nullptr;
    if (!CheckCu(cuCtxCreate(&ctx, 0, dev), "cuCtxCreate", gpu))
        return false;

    CUdeviceptr va = 0;
    if (!CheckCu(cuMemAddressReserve(&va, bytes, page_size, 0, 0), "cuMemAddressReserve", gpu)) {
        cuCtxDestroy(ctx);
        return false;
    }

    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = gpu;

    CUmemGenericAllocationHandle handle = 0;
    if (!CheckCu(cuMemCreate(&handle, page_size, &prop, 0), "cuMemCreate", gpu)) {
        cuMemAddressFree(va, bytes);
        cuCtxDestroy(ctx);
        return false;
    }

    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = gpu;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

    auto map_iter = [&]() -> double {
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < map_pages; ++i) {
            const CUdeviceptr map_va = va + static_cast<CUdeviceptr>(i * page_size);
            if (!CheckCu(cuMemMap(map_va, page_size, 0, handle, 0), "cuMemMap", gpu))
                return -1.0;
        }
        if (!CheckCu(cuMemSetAccess(va, bytes, &access, 1), "cuMemSetAccess", gpu))
            return -1.0;
        auto t1 = std::chrono::steady_clock::now();

        for (size_t i = 0; i < map_pages; ++i) {
            const CUdeviceptr map_va = va + static_cast<CUdeviceptr>(i * page_size);
            if (!CheckCu(cuMemUnmap(map_va, page_size), "cuMemUnmap", gpu))
                return -1.0;
        }
        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    };

    for (int i = 0; i < warmup; ++i) {
        if (map_iter() < 0.0) {
            cuMemRelease(handle);
            cuMemAddressFree(va, bytes);
            cuCtxDestroy(ctx);
            return false;
        }
    }

    if (!WaitStartSignal(start_fd)) {
        cuMemRelease(handle);
        cuMemAddressFree(va, bytes);
        cuCtxDestroy(ctx);
        return false;
    }

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        double us = map_iter();
        if (us < 0.0) {
            cuMemRelease(handle);
            cuMemAddressFree(va, bytes);
            cuCtxDestroy(ctx);
            return false;
        }
        samples.push_back(us);
    }

    const Stats s = ComputeStats(samples);
    out->ok = 1;
    out->gpu = gpu;
    out->mode = static_cast<int>(Mode::kCudaMap);
    out->mean_us = s.mean_us;
    out->p50_us = s.p50_us;
    out->p95_us = s.p95_us;

    (void)cuMemRelease(handle);
    (void)cuMemAddressFree(va, bytes);
    (void)cuCtxDestroy(ctx);
    return true;
}

bool RunOsdiMapChild(int gpu, int iters, size_t bytes, int warmup, int start_fd, ResultPod* out)
{
    namespace core = moonbright::pagemold::core;
    namespace umd = moonbright::pagemold::umd;

    const size_t page_size = 2ULL * 1024ULL * 1024ULL;
    const size_t map_pages = bytes / page_size;

    CUdevice dev = 0;
    if (!CheckCu(cuDeviceGet(&dev, gpu), "cuDeviceGet", gpu))
        return false;
    CUcontext ctx = nullptr;
    if (!CheckCu(cuCtxCreate(&ctx, 0, dev), "cuCtxCreate", gpu))
        return false;

    CUdeviceptr va = 0;
    if (!CheckPm(umd::MemAddressReserveEx(bytes, page_size, false, &va), "MemAddressReserveEx", gpu)) {
        cuCtxDestroy(ctx);
        return false;
    }

    umd::MemHandle handle;
    if (!CheckPm(core::pm_mem_create_with_pfn(page_size, page_size, &handle), "pm_mem_create_with_pfn", gpu)) {
        (void)umd::MemAddressFree(va, bytes);
        cuCtxDestroy(ctx);
        return false;
    }

    CUdeviceptr gpgt_va = 0;
    size_t gpgt_map = 0;
    if (!CheckPm(umd::MemExportUserPageTable(va, bytes, handle, &gpgt_va, &gpgt_map),
                 "MemExportUserPageTable",
                 gpu)) {
        (void)core::pm_mem_release(&handle);
        (void)umd::MemAddressFree(va, bytes);
        cuCtxDestroy(ctx);
        return false;
    }

    auto map_iter = [&]() -> double {
        auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < map_pages; ++i) {
            const CUdeviceptr map_va = va + static_cast<CUdeviceptr>(i * page_size);
            if (!CheckPm(core::pm_vmm_map_setup(map_va, page_size, &handle, 0, true), "pm_vmm_map_setup", gpu))
                return -1.0;
        }
        if (!CheckPm(core::pm_vmm_set_access(va, bytes, false), "pm_vmm_set_access", gpu))
            return -1.0;
        auto t1 = std::chrono::steady_clock::now();

        if (!CheckPm(core::pm_vmm_unmap(va, bytes, true), "pm_vmm_unmap", gpu))
            return -1.0;

        return std::chrono::duration<double, std::micro>(t1 - t0).count();
    };

    for (int i = 0; i < warmup; ++i) {
        if (map_iter() < 0.0) {
            (void)core::pm_mem_release(&handle);
            (void)umd::MemAddressFree(va, bytes);
            cuCtxDestroy(ctx);
            return false;
        }
    }

    if (!WaitStartSignal(start_fd)) {
        (void)core::pm_mem_release(&handle);
        (void)umd::MemAddressFree(va, bytes);
        cuCtxDestroy(ctx);
        return false;
    }

    std::vector<double> samples;
    samples.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        double us = map_iter();
        if (us < 0.0) {
            (void)core::pm_mem_release(&handle);
            (void)umd::MemAddressFree(va, bytes);
            cuCtxDestroy(ctx);
            return false;
        }
        samples.push_back(us);
    }

    const Stats s = ComputeStats(samples);
    out->ok = 1;
    out->gpu = gpu;
    out->mode = static_cast<int>(Mode::kOsdiMap);
    out->mean_us = s.mean_us;
    out->p50_us = s.p50_us;
    out->p95_us = s.p95_us;

    (void)core::pm_mem_release(&handle);
    (void)umd::MemAddressFree(va, bytes);
    (void)cuCtxDestroy(ctx);
    return true;
}

bool RunModeParallel(Mode mode,
                     int use_gpus,
                     int iters,
                     size_t bytes,
                     int warmup,
                     double* out_wall_us,
                     std::vector<ResultPod>* out_results)
{
    std::vector<pid_t> pids;
    std::vector<int> result_read_fds;
    std::vector<int> start_write_fds;

    pids.reserve(static_cast<size_t>(use_gpus));
    result_read_fds.reserve(static_cast<size_t>(use_gpus));
    start_write_fds.reserve(static_cast<size_t>(use_gpus));

    for (int g = 0; g < use_gpus; ++g) {
        int result_pipe[2] = {-1, -1};
        int start_pipe[2] = {-1, -1};
        if (pipe(result_pipe) != 0 || pipe(start_pipe) != 0) {
            std::perror("pipe");
            return false;
        }

        const pid_t pid = fork();
        if (pid < 0) {
            std::perror("fork");
            return false;
        }

        if (pid == 0) {
            close(result_pipe[0]);
            close(start_pipe[1]);

            ResultPod pod = {};
            pod.gpu = g;
            pod.mode = static_cast<int>(mode);

            bool ok = false;
            if (mode == Mode::kCudaMap)
                ok = RunCudaMapChild(g, iters, bytes, warmup, start_pipe[0], &pod);
            else
                ok = RunOsdiMapChild(g, iters, bytes, warmup, start_pipe[0], &pod);

            close(start_pipe[0]);
            if (!ok)
                pod.ok = 0;

            (void)write(result_pipe[1], &pod, sizeof(pod));
            close(result_pipe[1]);
            _exit(ok ? 0 : 1);
        }

        close(result_pipe[1]);
        close(start_pipe[0]);
        pids.push_back(pid);
        result_read_fds.push_back(result_pipe[0]);
        start_write_fds.push_back(start_pipe[1]);
    }

    auto t0 = std::chrono::steady_clock::now();
    for (int fd : start_write_fds) {
        char token = 1;
        (void)write(fd, &token, 1);
        close(fd);
    }

    out_results->clear();
    out_results->reserve(static_cast<size_t>(use_gpus));

    bool all_ok = true;
    for (int fd : result_read_fds) {
        ResultPod pod = {};
        const ssize_t n = read(fd, &pod, sizeof(pod));
        close(fd);
        if (n != static_cast<ssize_t>(sizeof(pod))) {
            all_ok = false;
            continue;
        }
        out_results->push_back(pod);
        if (!pod.ok)
            all_ok = false;
    }

    for (pid_t pid : pids) {
        int status = 0;
        (void)waitpid(pid, &status, 0);
        if (!(WIFEXITED(status) && WEXITSTATUS(status) == 0))
            all_ok = false;
    }

    auto t1 = std::chrono::steady_clock::now();
    *out_wall_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
    return all_ok;
}

void PrintModeResult(const char* name,
                     int iters,
                     int use_gpus,
                     double wall_us,
                     const std::vector<ResultPod>& results)
{
    double avg_mean = 0.0;
    for (const auto& r : results)
        avg_mean += r.mean_us;
    if (!results.empty())
        avg_mean /= static_cast<double>(results.size());

    std::printf("[%s] gpus=%d iters=%d wall_us=%.3f wall_per_iter_us=%.3f avg_gpu_mean_us=%.3f\n",
                name,
                use_gpus,
                iters,
                wall_us,
                wall_us / static_cast<double>(iters),
                avg_mean);
    for (const auto& r : results) {
        std::printf("  gpu=%d mean=%.3f p50=%.3f p95=%.3f\n",
                    r.gpu,
                    r.mean_us,
                    r.p50_us,
                    r.p95_us);
    }
}

} // namespace

int main(int argc, char** argv)
{
    int iters = 200;
    int warmup = 20;
    int use_gpus = 4;
    int size_mib = 2048;

    if (argc > 1)
        iters = std::atoi(argv[1]);
    if (argc > 2)
        warmup = std::atoi(argv[2]);
    if (argc > 3)
        use_gpus = std::atoi(argv[3]);
    if (argc > 4)
        size_mib = std::atoi(argv[4]);

    if (iters <= 0 || warmup < 0 || use_gpus <= 0 || size_mib < 2) {
        std::printf("usage: %s [iters>0] [warmup>=0] [gpus>0 default=4] [size_mib>=2 default=2048]\n", argv[0]);
        return 1;
    }

    if (!CheckCu(cuInit(0), "cuInit", -1))
        return 1;

    int dev_count = 0;
    if (!CheckCu(cuDeviceGetCount(&dev_count), "cuDeviceGetCount", -1))
        return 1;

    if (dev_count < use_gpus) {
        std::printf("requested %d GPUs, but only %d visible\n", use_gpus, dev_count);
        return 1;
    }

    const size_t bytes = static_cast<size_t>(size_mib) * 1024ULL * 1024ULL;
    if ((bytes % (2ULL * 1024ULL * 1024ULL)) != 0) {
        std::printf("size_mib must be a multiple of 2 MiB\n");
        return 1;
    }

    std::vector<ResultPod> cuda_results;
    std::vector<ResultPod> osdi_results;
    double cuda_wall_us = 0.0;
    double osdi_wall_us = 0.0;

    if (!RunModeParallel(Mode::kCudaMap, use_gpus, iters, bytes, warmup, &cuda_wall_us, &cuda_results)) {
        std::printf("CUDA multi-GPU map benchmark failed\n");
        return 1;
    }
    if (!RunModeParallel(Mode::kOsdiMap, use_gpus, iters, bytes, warmup, &osdi_wall_us, &osdi_results)) {
        std::printf("OSDI multi-GPU map benchmark failed\n");
        return 1;
    }

    std::printf("BENCH_CONFIG,kind=map_multi_gpu,iters=%d,warmup=%d,gpus=%d,size_mib=%d\n",
                iters,
                warmup,
                use_gpus,
                size_mib);
    PrintModeResult("CUDA_MAP", iters, use_gpus, cuda_wall_us, cuda_results);
    PrintModeResult("OSDI_MAP", iters, use_gpus, osdi_wall_us, osdi_results);
    std::printf("[speedup] cuda_wall/osdi_wall=%.3f\n", cuda_wall_us / osdi_wall_us);

    return 0;
}
