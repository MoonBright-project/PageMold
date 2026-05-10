#include "core/stream_ops.h"

#ifdef PAGEMOLD_USE_HIP
#include <hip/hip_runtime_api.h>
#else
#include <cuda_runtime_api.h>
#endif

namespace moonbright {
namespace pagemold {
namespace core {

namespace {

#ifdef PAGEMOLD_USE_HIP
static thread_local hipError_t g_last_stream_err = hipSuccess;
#else
static thread_local cudaError_t g_last_stream_err = cudaSuccess;
#endif

}  // namespace

umd::Status stream_launch_host_func(CUstream stream, void (*fn)(void*), void* user_data) {
    if (fn == nullptr) {
        return umd::Status::kInvalidParam;
    }
#ifdef PAGEMOLD_USE_HIP
    g_last_stream_err = hipLaunchHostFunc(stream, fn, user_data);
    return (g_last_stream_err == hipSuccess) ? umd::Status::kSuccess
                                             : umd::Status::kDriverError;
#else
    g_last_stream_err = cudaLaunchHostFunc(stream, fn, user_data);
    return (g_last_stream_err == cudaSuccess) ? umd::Status::kSuccess
                                              : umd::Status::kDriverError;
#endif
}

umd::Status stream_event_create(stream_event_handle_t* out_event) {
    if (out_event == nullptr) {
        return umd::Status::kInvalidParam;
    }
#ifdef PAGEMOLD_USE_HIP
    hipEvent_t ev = nullptr;
    g_last_stream_err = hipEventCreateWithFlags(&ev, hipEventDisableTiming);
    if (g_last_stream_err != hipSuccess) {
        return umd::Status::kDriverError;
    }
    *out_event = reinterpret_cast<stream_event_handle_t>(ev);
    return umd::Status::kSuccess;
#else
    cudaEvent_t ev = nullptr;
    g_last_stream_err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (g_last_stream_err != cudaSuccess) {
        return umd::Status::kDriverError;
    }
    *out_event = reinterpret_cast<stream_event_handle_t>(ev);
    return umd::Status::kSuccess;
#endif
}

umd::Status stream_event_record(stream_event_handle_t event, CUstream stream) {
    if (event == nullptr) {
        return umd::Status::kInvalidParam;
    }
#ifdef PAGEMOLD_USE_HIP
    g_last_stream_err =
        hipEventRecord(reinterpret_cast<hipEvent_t>(event), reinterpret_cast<hipStream_t>(stream));
    return (g_last_stream_err == hipSuccess) ? umd::Status::kSuccess
                                             : umd::Status::kDriverError;
#else
    g_last_stream_err =
        cudaEventRecord(reinterpret_cast<cudaEvent_t>(event), reinterpret_cast<cudaStream_t>(stream));
    return (g_last_stream_err == cudaSuccess) ? umd::Status::kSuccess
                                              : umd::Status::kDriverError;
#endif
}

umd::Status stream_event_query(stream_event_handle_t event, bool* out_ready) {
    if (event == nullptr || out_ready == nullptr) {
        return umd::Status::kInvalidParam;
    }
#ifdef PAGEMOLD_USE_HIP
    hipError_t err = hipEventQuery(reinterpret_cast<hipEvent_t>(event));
    if (err == hipSuccess) {
        *out_ready = true;
        return umd::Status::kSuccess;
    }
    if (err == hipErrorNotReady) {
        *out_ready = false;
        return umd::Status::kSuccess;
    }
    g_last_stream_err = err;
    return umd::Status::kDriverError;
#else
    cudaError_t err = cudaEventQuery(reinterpret_cast<cudaEvent_t>(event));
    if (err == cudaSuccess) {
        *out_ready = true;
        return umd::Status::kSuccess;
    }
    if (err == cudaErrorNotReady) {
        *out_ready = false;
        return umd::Status::kSuccess;
    }
    g_last_stream_err = err;
    return umd::Status::kDriverError;
#endif
}

void stream_event_destroy(stream_event_handle_t event) {
    if (event == nullptr) {
        return;
    }
#ifdef PAGEMOLD_USE_HIP
    (void)hipEventDestroy(reinterpret_cast<hipEvent_t>(event));
#else
    (void)cudaEventDestroy(reinterpret_cast<cudaEvent_t>(event));
#endif
}

const char* stream_last_error_string() {
#ifdef PAGEMOLD_USE_HIP
    return hipGetErrorString(g_last_stream_err);
#else
    return cudaGetErrorString(g_last_stream_err);
#endif
}

const char* stream_peek_error_string() {
#ifdef PAGEMOLD_USE_HIP
    return hipGetErrorString(hipPeekAtLastError());
#else
    return cudaGetErrorString(cudaPeekAtLastError());
#endif
}

}  // namespace core
}  // namespace pagemold
}  // namespace moonbright
