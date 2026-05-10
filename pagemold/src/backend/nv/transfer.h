#pragma once

#include <cstddef>

#include "cuda.h"
#include "cuda_runtime.h"
#include "umd_api.h"

namespace moonbright {
namespace pagemold {
namespace nvidia {
namespace transfer {

struct CopyResult {
    umd::Status status = umd::Status::kSuccess;
    size_t bytes_done = 0;
};

CopyResult CopyH2D(int fd_uvm, int fd_ctl, const CUuuid& uuid, uint32_t root,
                   uint32_t mem, size_t mem_offset, const void* src, size_t bytes);
CopyResult CopyD2H(int fd_uvm, int fd_ctl, const CUuuid& uuid, uint32_t root,
                   uint32_t mem, size_t mem_offset, void* dst, size_t bytes);
CopyResult CopyD2D(int fd_uvm, int fd_ctl, const CUuuid& uuid, uint32_t root,
                   uint32_t dst_mem, size_t dst_mem_offset,
                   uint32_t src_mem, size_t src_mem_offset, size_t bytes);

}  // namespace transfer
}  // namespace nvidia
}  // namespace pagemold
}  // namespace moonbright
