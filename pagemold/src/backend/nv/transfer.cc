#include "backend/nv/transfer.h"

#include <vector>

#include "backend/nv/hal.h"

namespace moonbright {
namespace pagemold {
namespace nvidia {
namespace transfer {

namespace {

CopyResult InvalidParam() {
    CopyResult out;
    out.status = umd::Status::kInvalidParam;
    return out;
}

}  // namespace

CopyResult CopyH2D(int fd_uvm, int fd_ctl, const CUuuid& uuid, uint32_t root,
                   uint32_t mem, size_t mem_offset, const void* src, size_t bytes) {
    if (fd_uvm < 0 || fd_ctl < 0 || mem == 0 || src == nullptr) {
        return InvalidParam();
    }
    CopyResult out;
    if (bytes == 0) {
        return out;
    }
    auto hr = moonbright::pagemold::nvidia::hal::pagemold_copy_h2d(
        fd_uvm,
        fd_ctl,
        uuid,
        root,
        mem,
        static_cast<NvU64>(mem_offset),
        src,
        static_cast<NvU64>(bytes));
    if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
        out.status = umd::Status::kDriverError;
    } else {
        out.bytes_done = bytes;
    }
    return out;
}

CopyResult CopyD2H(int fd_uvm, int fd_ctl, const CUuuid& uuid, uint32_t root,
                   uint32_t mem, size_t mem_offset, void* dst, size_t bytes) {
    if (fd_uvm < 0 || fd_ctl < 0 || mem == 0 || dst == nullptr) {
        return InvalidParam();
    }
    CopyResult out;
    if (bytes == 0) {
        return out;
    }
    auto hr = moonbright::pagemold::nvidia::hal::pagemold_copy_d2h(
        fd_uvm,
        fd_ctl,
        uuid,
        root,
        mem,
        static_cast<NvU64>(mem_offset),
        dst,
        static_cast<NvU64>(bytes));
    if (hr != moonbright::pagemold::nvidia::hal::HalResult::SUCCESS) {
        out.status = umd::Status::kDriverError;
    } else {
        out.bytes_done = bytes;
    }
    return out;
}

CopyResult CopyD2D(int fd_uvm, int fd_ctl, const CUuuid& uuid, uint32_t root,
                   uint32_t dst_mem, size_t dst_mem_offset,
                   uint32_t src_mem, size_t src_mem_offset, size_t bytes) {
    if (fd_uvm < 0 || fd_ctl < 0 || dst_mem == 0 || src_mem == 0) {
        return InvalidParam();
    }
    CopyResult out;
    if (bytes == 0) {
        return out;
    }

    std::vector<unsigned char> host(bytes);
    CopyResult rd = CopyD2H(fd_uvm, fd_ctl, uuid, root, src_mem, src_mem_offset, host.data(), bytes);
    if (rd.status != umd::Status::kSuccess) {
        out.status = rd.status;
        return out;
    }
    CopyResult wr = CopyH2D(fd_uvm, fd_ctl, uuid, root, dst_mem, dst_mem_offset, host.data(), bytes);
    out.status = wr.status;
    out.bytes_done = wr.bytes_done;
    return out;
}

}  // namespace transfer
}  // namespace nvidia
}  // namespace pagemold
}  // namespace moonbright
