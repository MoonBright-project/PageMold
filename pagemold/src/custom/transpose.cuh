#pragma once

#include <cstddef>

#include <cuda_runtime.h>

namespace moonbright {
namespace pagemold {
namespace custom {

cudaError_t invoke_trans_d2d(char* dst, const char* src, size_t size, cudaStream_t stream = 0);
cudaError_t invoke_trans_h2d(char* dst, const char* src, size_t size, cudaStream_t stream = 0);
cudaError_t invoke_trans_d2h(char* dst, const char* src, size_t size, cudaStream_t stream = 0);

}  // namespace custom
}  // namespace pagemold
}  // namespace moonbright

