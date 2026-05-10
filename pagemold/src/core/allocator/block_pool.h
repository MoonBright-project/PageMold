#pragma once

#include <cstddef>
#include <cstdint>
#include <list>
#include <vector>

#include "core/allocator/types.h"
#include "core/stream_ops.h"

namespace moonbright {
namespace pagemold {
namespace core {
namespace allocator {

// Block-pool allocator for sub-page allocations backed by 2MB segments.
// The small-pool mainline uses segment-backed blocks with split/merge and
// stream-aware reuse.
class SmallBlockPool {
public:
    struct TokenDebugInfo {
        CUdeviceptr ptr = 0;
        CUdeviceptr segment_base = 0;
        size_t offset = 0;
        size_t size = 0;
        size_t requested_size = 0;
        uint64_t stream_key = 0;
        bool allocated = false;
        bool pending_reuse = false;
    };

    struct AllocResult {
        CUdeviceptr ptr = 0;
        void* token = nullptr;
        bool reused = false;
    };

    SmallBlockPool() = default;

    void Initialize(const std::vector<size_t>& bin_sizes);
    bool Initialized() const { return !bin_sizes_.empty(); }

    bool TryAllocate(size_t size_bytes, uint64_t stream_key, AllocResult* out);
    void AddSegment(PageBlock&& segment_block, size_t requested_bytes, uint64_t stream_key,
                    AllocResult* out);

    // Queue a free operation after stream-ordered completion. DrainPending()
    // materializes the reuse/release transition.
    void EnqueueFree(void* token, uint64_t stream_key, stream_event_handle_t event);
    void DrainPending(std::vector<PageBlock>* released_segments);
    bool DescribeToken(void* token, TokenDebugInfo* out) const;

    size_t SegmentCount() const { return segments_.size(); }
    size_t BinCount() const { return bin_sizes_.size(); }

private:
    static constexpr size_t kMinSplitRemainder = 512;

    struct Segment;

    struct Block {
        Segment* segment = nullptr;
        size_t offset = 0;
        size_t size = 0;
        size_t requested_size = 0;
        uint64_t stream_key = 0;
        bool allocated = false;
        bool pending_reuse = false;
        bool on_free_list = false;
        size_t free_bin = 0;
        Block* prev = nullptr;
        Block* next = nullptr;
    };

    struct Segment {
        PageBlock page;
        Block* head = nullptr;
    };

    struct PendingBlock {
        Block* block = nullptr;
        stream_event_handle_t event = nullptr;
    };

    size_t BinIndexForSize(size_t size_bytes) const;
    size_t NormalizeRequest(size_t requested_bytes) const;
    Block* PickFreeBlock(size_t need, uint64_t stream_key);
    void InsertFree(Block* block);
    void RemoveFree(Block* block);
    Block* SplitBlock(Block* block, size_t requested_bytes);
    Block* MergeWithNeighbors(Block* block);
    void EraseBlock(Block* block);
    bool IsWholeFreeSegment(const Block* block) const;

    std::vector<size_t> bin_sizes_;
    std::vector<std::vector<Block*>> free_bins_;
    std::list<Segment> segments_;
    std::list<Block> blocks_;
    std::vector<PendingBlock> pending_blocks_;
};

}  // namespace allocator
}  // namespace core
}  // namespace pagemold
}  // namespace moonbright
