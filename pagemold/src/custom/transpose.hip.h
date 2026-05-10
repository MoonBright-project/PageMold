#pragma once

#include <cstddef>

#include <hip/hip_runtime.h>

namespace moonbright {
namespace pagemold {
namespace custom {

hipError_t invoke_trans_d2d(char* dst, const char* src, size_t size, hipStream_t stream = 0);
hipError_t invoke_trans_h2d(char* dst, const char* src, size_t size, hipStream_t stream = 0);
hipError_t invoke_trans_d2h(char* dst, const char* src, size_t size, hipStream_t stream = 0);

}  // namespace custom
}  // namespace pagemold
}  // namespace moonbright
