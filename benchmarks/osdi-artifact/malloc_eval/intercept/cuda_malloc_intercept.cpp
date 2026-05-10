// LD_PRELOAD interceptor for CUDA memory APIs.
//
// Intercepts:
//   Runtime API:    cudaMalloc, cudaFree, cudaMallocAsync, cudaFreeAsync
//   Driver alloc:   cuMemAlloc_v2, cuMemFree_v2, cuMemAllocAsync, cuMemFreeAsync
//   VMM:            cuMemAddressReserve, cuMemAddressFree, cuMemCreate, cuMemRelease,
//                   cuMemMap, cuMemUnmap, cuMemSetAccess
//
// Trace CSV columns (one row per call):
//   seq,api,size_bytes,ptr,arg0,arg1,latency_ns
//
// Per-API meaning of fields:
//   cudaMalloc / cuMemAlloc_v2:     size_bytes=size, ptr=*devPtr
//   cudaMallocAsync / cuMemAllocAsync: size_bytes=size, ptr=*devPtr, arg0=stream
//   cudaFree / cuMemFree_v2:        size_bytes=0,    ptr=devPtr
//   cudaFreeAsync / cuMemFreeAsync: size_bytes=0,    ptr=devPtr, arg0=stream
//   cuMemAddressReserve:            size_bytes=size, ptr=*ptr,   arg0=alignment, arg1=flags
//   cuMemAddressFree:               size_bytes=size, ptr=ptr
//   cuMemCreate:                    size_bytes=size, ptr=*handle (handle as opaque uint64), arg1=flags
//   cuMemRelease:                   size_bytes=0,    ptr=handle
//   cuMemMap:                       size_bytes=size, ptr=ptr,    arg0=handle, arg1=offset
//   cuMemUnmap:                     size_bytes=size, ptr=ptr
//   cuMemSetAccess:                 size_bytes=size, ptr=ptr,    arg0=count
//
// Re-entrancy guard: when a runtime-API call (cudaMalloc) internally invokes
// driver APIs (cuMemAlloc_v2 etc.), the inner calls are forwarded without
// being logged so we don't double-count.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <mutex>
#include <unistd.h>

#include <cuda.h>
#include <cuda_runtime_api.h>

namespace {

thread_local bool g_in_intercept = false;

std::mutex g_log_mutex;
FILE* g_log_file = nullptr;
uint64_t g_seq = 0;
bool g_initialized = false;

// Real function pointers
using FnCudaMalloc = cudaError_t (*)(void**, size_t);
using FnCudaFree = cudaError_t (*)(void*);
using FnCudaMallocAsync = cudaError_t (*)(void**, size_t, cudaStream_t);
using FnCudaFreeAsync = cudaError_t (*)(void*, cudaStream_t);
using FnCuMemAlloc = CUresult (*)(CUdeviceptr*, size_t);
using FnCuMemFree = CUresult (*)(CUdeviceptr);
using FnCuMemAllocAsync = CUresult (*)(CUdeviceptr*, size_t, CUstream);
using FnCuMemFreeAsync = CUresult (*)(CUdeviceptr, CUstream);
using FnCuMemAddressReserve = CUresult (*)(CUdeviceptr*, size_t, size_t, CUdeviceptr,
                                           unsigned long long);
using FnCuMemAddressFree = CUresult (*)(CUdeviceptr, size_t);
using FnCuMemCreate = CUresult (*)(CUmemGenericAllocationHandle*, size_t,
                                   const CUmemAllocationProp*, unsigned long long);
using FnCuMemRelease = CUresult (*)(CUmemGenericAllocationHandle);
using FnCuMemMap = CUresult (*)(CUdeviceptr, size_t, size_t,
                                CUmemGenericAllocationHandle, unsigned long long);
using FnCuMemUnmap = CUresult (*)(CUdeviceptr, size_t);
using FnCuMemSetAccess = CUresult (*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);

FnCudaMalloc r_cudaMalloc = nullptr;
FnCudaFree r_cudaFree = nullptr;
FnCudaMallocAsync r_cudaMallocAsync = nullptr;
FnCudaFreeAsync r_cudaFreeAsync = nullptr;
FnCuMemAlloc r_cuMemAlloc_v2 = nullptr;
FnCuMemFree r_cuMemFree_v2 = nullptr;
FnCuMemAllocAsync r_cuMemAllocAsync = nullptr;
FnCuMemFreeAsync r_cuMemFreeAsync = nullptr;
FnCuMemAddressReserve r_cuMemAddressReserve = nullptr;
FnCuMemAddressFree r_cuMemAddressFree = nullptr;
FnCuMemCreate r_cuMemCreate = nullptr;
FnCuMemRelease r_cuMemRelease = nullptr;
FnCuMemMap r_cuMemMap = nullptr;
FnCuMemUnmap r_cuMemUnmap = nullptr;
FnCuMemSetAccess r_cuMemSetAccess = nullptr;

template <typename T>
T LoadSym(T& cache, const char* name)
{
    if (!cache)
        cache = reinterpret_cast<T>(dlsym(RTLD_NEXT, name));
    return cache;
}

void EnsureInit()
{
    if (g_initialized)
        return;
    g_initialized = true;

    // Resolve all symbols up-front
    LoadSym(r_cudaMalloc, "cudaMalloc");
    LoadSym(r_cudaFree, "cudaFree");
    LoadSym(r_cudaMallocAsync, "cudaMallocAsync");
    LoadSym(r_cudaFreeAsync, "cudaFreeAsync");
    LoadSym(r_cuMemAlloc_v2, "cuMemAlloc_v2");
    LoadSym(r_cuMemFree_v2, "cuMemFree_v2");
    LoadSym(r_cuMemAllocAsync, "cuMemAllocAsync");
    LoadSym(r_cuMemFreeAsync, "cuMemFreeAsync");
    LoadSym(r_cuMemAddressReserve, "cuMemAddressReserve");
    LoadSym(r_cuMemAddressFree, "cuMemAddressFree");
    LoadSym(r_cuMemCreate, "cuMemCreate");
    LoadSym(r_cuMemRelease, "cuMemRelease");
    LoadSym(r_cuMemMap, "cuMemMap");
    LoadSym(r_cuMemUnmap, "cuMemUnmap");
    LoadSym(r_cuMemSetAccess, "cuMemSetAccess");

    const char* trace_path = std::getenv("CUDA_MALLOC_TRACE_FILE");
    char default_path[256];
    if (!trace_path || trace_path[0] == '\0') {
        std::snprintf(default_path, sizeof(default_path), "cuda_malloc_trace_%d.csv",
                      static_cast<int>(getpid()));
        trace_path = default_path;
    }

    g_log_file = std::fopen(trace_path, "w");
    if (g_log_file) {
        std::fprintf(g_log_file, "seq,api,size_bytes,ptr,arg0,arg1,latency_ns\n");
        std::fflush(g_log_file);
    }
}

void LogEntry(const char* api, size_t size_bytes, uint64_t ptr,
              uint64_t arg0, uint64_t arg1, int64_t latency_ns)
{
    std::lock_guard<std::mutex> lk(g_log_mutex);
    if (!g_log_file)
        return;
    std::fprintf(g_log_file, "%lu,%s,%zu,0x%lx,0x%lx,0x%lx,%ld\n",
                 static_cast<unsigned long>(g_seq++), api, size_bytes,
                 ptr, arg0, arg1, latency_ns);
    std::fflush(g_log_file);
}

void Cleanup() __attribute__((destructor));
void Cleanup()
{
    std::lock_guard<std::mutex> lk(g_log_mutex);
    if (g_log_file) {
        std::fclose(g_log_file);
        g_log_file = nullptr;
    }
}

class ScopedReentrancy {
public:
    ScopedReentrancy() : was_in_(g_in_intercept) { g_in_intercept = true; }
    ~ScopedReentrancy() { g_in_intercept = was_in_; }
private:
    bool was_in_;
};

inline int64_t ElapsedNs(const std::chrono::steady_clock::time_point& t0,
                        const std::chrono::steady_clock::time_point& t1)
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
}

}  // namespace

extern "C" {

// ---------------- Runtime API ----------------

cudaError_t cudaMalloc(void** devPtr, size_t size)
{
    EnsureInit();
    if (!r_cudaMalloc) return cudaErrorUnknown;
    if (g_in_intercept) return r_cudaMalloc(devPtr, size);

    ScopedReentrancy guard;
    auto t0 = std::chrono::steady_clock::now();
    cudaError_t ret = r_cudaMalloc(devPtr, size);
    auto t1 = std::chrono::steady_clock::now();
    LogEntry("cudaMalloc", size,
             reinterpret_cast<uint64_t>(devPtr ? *devPtr : nullptr),
             0, 0, ElapsedNs(t0, t1));
    return ret;
}

cudaError_t cudaFree(void* devPtr)
{
    EnsureInit();
    if (!r_cudaFree) return cudaErrorUnknown;
    if (g_in_intercept) return r_cudaFree(devPtr);

    ScopedReentrancy guard;
    auto t0 = std::chrono::steady_clock::now();
    cudaError_t ret = r_cudaFree(devPtr);
    auto t1 = std::chrono::steady_clock::now();
    LogEntry("cudaFree", 0, reinterpret_cast<uint64_t>(devPtr), 0, 0, ElapsedNs(t0, t1));
    return ret;
}

cudaError_t cudaMallocAsync(void** devPtr, size_t size, cudaStream_t stream)
{
    EnsureInit();
    if (!r_cudaMallocAsync) return cudaErrorUnknown;
    if (g_in_intercept) return r_cudaMallocAsync(devPtr, size, stream);

    ScopedReentrancy guard;
    auto t0 = std::chrono::steady_clock::now();
    cudaError_t ret = r_cudaMallocAsync(devPtr, size, stream);
    auto t1 = std::chrono::steady_clock::now();
    LogEntry("cudaMallocAsync", size,
             reinterpret_cast<uint64_t>(devPtr ? *devPtr : nullptr),
             reinterpret_cast<uint64_t>(stream), 0, ElapsedNs(t0, t1));
    return ret;
}

cudaError_t cudaFreeAsync(void* devPtr, cudaStream_t stream)
{
    EnsureInit();
    if (!r_cudaFreeAsync) return cudaErrorUnknown;
    if (g_in_intercept) return r_cudaFreeAsync(devPtr, stream);

    ScopedReentrancy guard;
    auto t0 = std::chrono::steady_clock::now();
    cudaError_t ret = r_cudaFreeAsync(devPtr, stream);
    auto t1 = std::chrono::steady_clock::now();
    LogEntry("cudaFreeAsync", 0,
             reinterpret_cast<uint64_t>(devPtr),
             reinterpret_cast<uint64_t>(stream), 0, ElapsedNs(t0, t1));
    return ret;
}

// ---------------- Driver allocation API ----------------

CUresult cuMemAlloc_v2(CUdeviceptr* dptr, size_t bytesize)
{
    EnsureInit();
    if (!r_cuMemAlloc_v2) return CUDA_ERROR_UNKNOWN;
    if (g_in_intercept) return r_cuMemAlloc_v2(dptr, bytesize);

    ScopedReentrancy guard;
    auto t0 = std::chrono::steady_clock::now();
    CUresult ret = r_cuMemAlloc_v2(dptr, bytesize);
    auto t1 = std::chrono::steady_clock::now();
    LogEntry("cuMemAlloc_v2", bytesize,
             dptr ? static_cast<uint64_t>(*dptr) : 0, 0, 0, ElapsedNs(t0, t1));
    return ret;
}

CUresult cuMemFree_v2(CUdeviceptr dptr)
{
    EnsureInit();
    if (!r_cuMemFree_v2) return CUDA_ERROR_UNKNOWN;
    if (g_in_intercept) return r_cuMemFree_v2(dptr);

    ScopedReentrancy guard;
    auto t0 = std::chrono::steady_clock::now();
    CUresult ret = r_cuMemFree_v2(dptr);
    auto t1 = std::chrono::steady_clock::now();
    LogEntry("cuMemFree_v2", 0, static_cast<uint64_t>(dptr), 0, 0, ElapsedNs(t0, t1));
    return ret;
}

CUresult cuMemAllocAsync(CUdeviceptr* dptr, size_t bytesize, CUstream stream)
{
    EnsureInit();
    if (!r_cuMemAllocAsync) return CUDA_ERROR_UNKNOWN;
    if (g_in_intercept) return r_cuMemAllocAsync(dptr, bytesize, stream);

    ScopedReentrancy guard;
    auto t0 = std::chrono::steady_clock::now();
    CUresult ret = r_cuMemAllocAsync(dptr, bytesize, stream);
    auto t1 = std::chrono::steady_clock::now();
    LogEntry("cuMemAllocAsync", bytesize,
             dptr ? static_cast<uint64_t>(*dptr) : 0,
             reinterpret_cast<uint64_t>(stream), 0, ElapsedNs(t0, t1));
    return ret;
}

CUresult cuMemFreeAsync(CUdeviceptr dptr, CUstream stream)
{
    EnsureInit();
    if (!r_cuMemFreeAsync) return CUDA_ERROR_UNKNOWN;
    if (g_in_intercept) return r_cuMemFreeAsync(dptr, stream);

    ScopedReentrancy guard;
    auto t0 = std::chrono::steady_clock::now();
    CUresult ret = r_cuMemFreeAsync(dptr, stream);
    auto t1 = std::chrono::steady_clock::now();
    LogEntry("cuMemFreeAsync", 0, static_cast<uint64_t>(dptr),
             reinterpret_cast<uint64_t>(stream), 0, ElapsedNs(t0, t1));
    return ret;
}

// ---------------- VMM API ----------------

CUresult cuMemAddressReserve(CUdeviceptr* ptr, size_t size, size_t alignment,
                             CUdeviceptr addr, unsigned long long flags)
{
    EnsureInit();
    if (!r_cuMemAddressReserve) return CUDA_ERROR_UNKNOWN;
    if (g_in_intercept) return r_cuMemAddressReserve(ptr, size, alignment, addr, flags);

    ScopedReentrancy guard;
    auto t0 = std::chrono::steady_clock::now();
    CUresult ret = r_cuMemAddressReserve(ptr, size, alignment, addr, flags);
    auto t1 = std::chrono::steady_clock::now();
    LogEntry("cuMemAddressReserve", size,
             ptr ? static_cast<uint64_t>(*ptr) : 0,
             alignment, flags, ElapsedNs(t0, t1));
    return ret;
}

CUresult cuMemAddressFree(CUdeviceptr ptr, size_t size)
{
    EnsureInit();
    if (!r_cuMemAddressFree) return CUDA_ERROR_UNKNOWN;
    if (g_in_intercept) return r_cuMemAddressFree(ptr, size);

    ScopedReentrancy guard;
    auto t0 = std::chrono::steady_clock::now();
    CUresult ret = r_cuMemAddressFree(ptr, size);
    auto t1 = std::chrono::steady_clock::now();
    LogEntry("cuMemAddressFree", size, static_cast<uint64_t>(ptr), 0, 0, ElapsedNs(t0, t1));
    return ret;
}

CUresult cuMemCreate(CUmemGenericAllocationHandle* handle, size_t size,
                     const CUmemAllocationProp* prop, unsigned long long flags)
{
    EnsureInit();
    if (!r_cuMemCreate) return CUDA_ERROR_UNKNOWN;
    if (g_in_intercept) return r_cuMemCreate(handle, size, prop, flags);

    ScopedReentrancy guard;
    auto t0 = std::chrono::steady_clock::now();
    CUresult ret = r_cuMemCreate(handle, size, prop, flags);
    auto t1 = std::chrono::steady_clock::now();
    LogEntry("cuMemCreate", size,
             handle ? static_cast<uint64_t>(*handle) : 0,
             0, flags, ElapsedNs(t0, t1));
    return ret;
}

CUresult cuMemRelease(CUmemGenericAllocationHandle handle)
{
    EnsureInit();
    if (!r_cuMemRelease) return CUDA_ERROR_UNKNOWN;
    if (g_in_intercept) return r_cuMemRelease(handle);

    ScopedReentrancy guard;
    auto t0 = std::chrono::steady_clock::now();
    CUresult ret = r_cuMemRelease(handle);
    auto t1 = std::chrono::steady_clock::now();
    LogEntry("cuMemRelease", 0, static_cast<uint64_t>(handle), 0, 0, ElapsedNs(t0, t1));
    return ret;
}

CUresult cuMemMap(CUdeviceptr ptr, size_t size, size_t offset,
                  CUmemGenericAllocationHandle handle, unsigned long long flags)
{
    EnsureInit();
    if (!r_cuMemMap) return CUDA_ERROR_UNKNOWN;
    if (g_in_intercept) return r_cuMemMap(ptr, size, offset, handle, flags);

    ScopedReentrancy guard;
    auto t0 = std::chrono::steady_clock::now();
    CUresult ret = r_cuMemMap(ptr, size, offset, handle, flags);
    auto t1 = std::chrono::steady_clock::now();
    LogEntry("cuMemMap", size, static_cast<uint64_t>(ptr),
             static_cast<uint64_t>(handle), offset, ElapsedNs(t0, t1));
    return ret;
}

CUresult cuMemUnmap(CUdeviceptr ptr, size_t size)
{
    EnsureInit();
    if (!r_cuMemUnmap) return CUDA_ERROR_UNKNOWN;
    if (g_in_intercept) return r_cuMemUnmap(ptr, size);

    ScopedReentrancy guard;
    auto t0 = std::chrono::steady_clock::now();
    CUresult ret = r_cuMemUnmap(ptr, size);
    auto t1 = std::chrono::steady_clock::now();
    LogEntry("cuMemUnmap", size, static_cast<uint64_t>(ptr), 0, 0, ElapsedNs(t0, t1));
    return ret;
}

CUresult cuMemSetAccess(CUdeviceptr ptr, size_t size,
                        const CUmemAccessDesc* desc, size_t count)
{
    EnsureInit();
    if (!r_cuMemSetAccess) return CUDA_ERROR_UNKNOWN;
    if (g_in_intercept) return r_cuMemSetAccess(ptr, size, desc, count);

    ScopedReentrancy guard;
    auto t0 = std::chrono::steady_clock::now();
    CUresult ret = r_cuMemSetAccess(ptr, size, desc, count);
    auto t1 = std::chrono::steady_clock::now();
    LogEntry("cuMemSetAccess", size, static_cast<uint64_t>(ptr),
             count, 0, ElapsedNs(t0, t1));
    return ret;
}

}  // extern "C"
