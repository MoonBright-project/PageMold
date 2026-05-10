#pragma once

#include <cstddef>
#include <vector>

#include "core/allocator/types.h"

namespace moonbright {
namespace pagemold {
namespace core {
namespace allocator {

class ISubAllocator {
public:
    virtual ~ISubAllocator() = default;
    virtual bool Alloc(const AllocRequest& request, PageBlock* out_block) = 0;
    virtual void Free(PageBlock&& block) = 0;
    virtual double FragmentationScore() const = 0;
};

class ICachePolicy {
public:
    virtual ~ICachePolicy() = default;
    virtual bool KeepOnFree(const PageBlock& block) = 0;
    virtual bool ShouldReclaim(size_t cached_bytes, size_t live_bytes) const = 0;
};

class IPageStore {
public:
    virtual ~IPageStore() = default;
    virtual umd::Status Acquire(const AllocRequest& request, PageBlock* out_block) = 0;
    virtual umd::Status Release(PageBlock&& block) = 0;
};

class IRemapManager {
public:
    virtual ~IRemapManager() = default;
    virtual umd::Status TryDefrag(size_t need_bytes, CUstream stream) = 0;
};

}  // namespace allocator
}  // namespace core
}  // namespace pagemold
}  // namespace moonbright
