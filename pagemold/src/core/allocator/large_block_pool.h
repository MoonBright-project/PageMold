#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <set>
#include <vector>

#include "core/allocator/types.h"

namespace moonbright {
namespace pagemold {
namespace core {
namespace allocator {

class LargeBlockPool {
public:
    struct AllocResult {
        CUdeviceptr ptr = 0;
        void* token = nullptr;
        bool reused = false;
    };

    LargeBlockPool() = default;

    bool TryAllocate(size_t size_bytes, size_t page_size,
                     uint64_t stream_key, AllocResult* out);

    void AddSegment(PageBlock&& page, size_t alloc_bytes,
                    uint64_t stream_key, AllocResult* out);

    void Free(void* token, uint64_t stream_key);

    void ReleaseWholeSegments(std::vector<PageBlock>* out);

    void Evict(size_t target_bytes, std::vector<PageBlock>* out);

    bool HarvestForDefrag(size_t need_bytes, std::vector<PageBlock>* out);

    size_t cached_bytes() const { return cached_bytes_; }
    size_t segment_count() const { return segments_.size(); }

private:
    struct Segment;

    struct Block {
        Segment* segment = nullptr;
        size_t offset = 0;
        size_t size = 0;
        uint64_t stream_key = 0;
        bool allocated = false;
        Block* prev = nullptr;
        Block* next = nullptr;
    };

    struct SizeCompare {
        bool operator()(const Block* a, const Block* b) const {
            if (a->size != b->size) return a->size < b->size;
            CUdeviceptr va_a = a->segment->page.va + static_cast<CUdeviceptr>(a->offset);
            CUdeviceptr va_b = b->segment->page.va + static_cast<CUdeviceptr>(b->offset);
            return va_a < va_b;
        }
    };

    struct Segment {
        PageBlock page;
        Block* head = nullptr;
    };

    Block* SplitBlock(Block* block, size_t alloc_bytes, size_t page_size);
    Block* MergeWithNeighbors(Block* block);
    bool IsWholeSegment(const Block* block) const;
    void RemoveSegment(Segment* seg, Block* sole_block, std::vector<PageBlock>* out);
    void EraseBlock(Block* block);

    std::list<Segment> segments_;
    std::list<Block> blocks_;
    std::set<Block*, SizeCompare> free_set_;
    size_t cached_bytes_ = 0;
};

}  // namespace allocator
}  // namespace core
}  // namespace pagemold
}  // namespace moonbright
