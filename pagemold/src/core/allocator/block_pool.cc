#include "core/allocator/block_pool.h"

#include <algorithm>
#include <cstdint>
#include <utility>

namespace moonbright {
namespace pagemold {
namespace core {
namespace allocator {

static inline CUdeviceptr VA_ADD(CUdeviceptr base, size_t offset) {
    return reinterpret_cast<CUdeviceptr>(reinterpret_cast<uintptr_t>(base) + offset);
}

void SmallBlockPool::Initialize(const std::vector<size_t>& bin_sizes) {
    bin_sizes_ = bin_sizes;
    free_bins_.clear();
    free_bins_.resize(bin_sizes_.size());
}

size_t SmallBlockPool::BinIndexForSize(size_t size_bytes) const {
    for (size_t i = 0; i < bin_sizes_.size(); ++i) {
        if (size_bytes <= bin_sizes_[i]) {
            return i;
        }
    }
    return bin_sizes_.empty() ? 0 : (bin_sizes_.size() - 1);
}

size_t SmallBlockPool::NormalizeRequest(size_t requested_bytes) const {
    if (bin_sizes_.empty()) {
        return requested_bytes;
    }
    return bin_sizes_[BinIndexForSize(requested_bytes)];
}

void SmallBlockPool::InsertFree(Block* block) {
    if (block == nullptr || block->allocated || block->pending_reuse ||
        block->on_free_list || bin_sizes_.empty()) {
        return;
    }
    block->free_bin = BinIndexForSize(block->size);
    free_bins_[block->free_bin].push_back(block);
    block->on_free_list = true;
}

void SmallBlockPool::RemoveFree(Block* block) {
    if (block == nullptr || !block->on_free_list || block->free_bin >= free_bins_.size()) {
        return;
    }
    auto& bin = free_bins_[block->free_bin];
    bin.erase(std::remove(bin.begin(), bin.end(), block), bin.end());
    block->on_free_list = false;
}

SmallBlockPool::Block* SmallBlockPool::PickFreeBlock(size_t need, uint64_t stream_key) {
    if (bin_sizes_.empty()) {
        return nullptr;
    }
    for (size_t bin = BinIndexForSize(need); bin < free_bins_.size(); ++bin) {
        auto& free_list = free_bins_[bin];
        if (free_list.empty()) {
            continue;
        }

        Block* same_stream = nullptr;
        Block* fallback = nullptr;
        for (Block* block : free_list) {
            if (block == nullptr || block->allocated || block->pending_reuse ||
                block->size < need) {
                continue;
            }
            if (fallback == nullptr || block->size < fallback->size) {
                fallback = block;
            }
            if (block->stream_key == stream_key &&
                (same_stream == nullptr || block->size < same_stream->size)) {
                same_stream = block;
            }
        }

        Block* picked = same_stream != nullptr ? same_stream : fallback;
        if (picked != nullptr) {
            RemoveFree(picked);
            return picked;
        }
    }
    return nullptr;
}

SmallBlockPool::Block* SmallBlockPool::SplitBlock(Block* block, size_t requested_bytes) {
    if (block == nullptr || block->size < requested_bytes + kMinSplitRemainder) {
        return block;
    }

    auto tail_it = blocks_.insert(blocks_.end(), Block{});
    Block* tail = &(*tail_it);
    tail->segment = block->segment;
    tail->offset = block->offset + requested_bytes;
    tail->size = block->size - requested_bytes;
    tail->requested_size = 0;
    tail->stream_key = block->stream_key;
    tail->allocated = false;
    tail->prev = block;
    tail->next = block->next;
    if (tail->next != nullptr) {
        tail->next->prev = tail;
    }

    block->size = requested_bytes;
    block->next = tail;
    InsertFree(tail);
    return block;
}

void SmallBlockPool::EraseBlock(Block* block) {
    if (block == nullptr) {
        return;
    }
    auto it = std::find_if(blocks_.begin(), blocks_.end(), [block](const Block& cand) {
        return &cand == block;
    });
    if (it != blocks_.end()) {
        blocks_.erase(it);
    }
}

SmallBlockPool::Block* SmallBlockPool::MergeWithNeighbors(Block* block) {
    if (block == nullptr) {
        return nullptr;
    }

    if (block->prev != nullptr && !block->prev->allocated && !block->prev->pending_reuse) {
        Block* prev = block->prev;
        RemoveFree(prev);
        prev->size += block->size;
        prev->next = block->next;
        if (block->next != nullptr) {
            block->next->prev = prev;
        }
        if (block->segment->head == block) {
            block->segment->head = prev;
        }
        EraseBlock(block);
        block = prev;
    }

    if (block->next != nullptr && !block->next->allocated && !block->next->pending_reuse) {
        Block* next = block->next;
        RemoveFree(next);
        block->size += next->size;
        block->next = next->next;
        if (block->next != nullptr) {
            block->next->prev = block;
        }
        EraseBlock(next);
    }
    return block;
}

bool SmallBlockPool::IsWholeFreeSegment(const Block* block) const {
    return block != nullptr && block->segment != nullptr && block->segment->head == block &&
           !block->allocated && block->prev == nullptr && block->next == nullptr &&
           block->offset == 0 && block->size == block->segment->page.size_bytes;
}

bool SmallBlockPool::TryAllocate(size_t size_bytes, uint64_t stream_key, AllocResult* out) {
    if (out == nullptr || bin_sizes_.empty()) {
        return false;
    }

    const size_t alloc_size = NormalizeRequest(size_bytes);
    Block* block = PickFreeBlock(alloc_size, stream_key);
    if (block == nullptr) {
        return false;
    }

    block = SplitBlock(block, alloc_size);
    block->allocated = true;
    block->pending_reuse = false;
    block->requested_size = size_bytes;
    block->stream_key = stream_key;

    out->ptr = VA_ADD(block->segment->page.va, block->offset);
    out->token = block;
    out->reused = true;
    return true;
}

void SmallBlockPool::AddSegment(PageBlock&& segment_block, size_t requested_bytes,
                                uint64_t stream_key, AllocResult* out) {
    const size_t alloc_size = NormalizeRequest(requested_bytes);
    auto seg_it = segments_.insert(segments_.end(), Segment{});
    Segment* seg = &(*seg_it);
    seg->page = std::move(segment_block);

    auto blk_it = blocks_.insert(blocks_.end(), Block{});
    Block* block = &(*blk_it);
    block->segment = seg;
    block->offset = 0;
    block->size = seg->page.size_bytes;
    block->stream_key = stream_key;
    block->pending_reuse = false;
    seg->head = block;

    block = SplitBlock(block, alloc_size);
    block->allocated = true;
    block->pending_reuse = false;
    block->requested_size = requested_bytes;
    block->stream_key = stream_key;

    if (out != nullptr) {
        out->ptr = seg->page.va;
        out->token = block;
        out->reused = false;
    }
}

void SmallBlockPool::EnqueueFree(void* token, uint64_t stream_key, stream_event_handle_t event) {
    Block* block = static_cast<Block*>(token);
    if (block == nullptr) {
        stream_event_destroy(event);
        return;
    }
    if (!block->allocated || block->pending_reuse) {
        stream_event_destroy(event);
        return;
    }

    block->allocated = false;
    block->pending_reuse = true;
    block->requested_size = 0;
    block->stream_key = stream_key;
    pending_blocks_.push_back(PendingBlock{block, event});
}

void SmallBlockPool::DrainPending(std::vector<PageBlock>* released_segments) {
    if (pending_blocks_.empty()) {
        return;
    }

    std::vector<PendingBlock> local;
    local.swap(pending_blocks_);
    for (PendingBlock& pending : local) {
        bool ready = true;
        if (pending.event != nullptr) {
            if (stream_event_query(pending.event, &ready) != umd::Status::kSuccess) {
                ready = true;
            }
        }
        if (!ready) {
            pending_blocks_.push_back(pending);
            continue;
        }
        stream_event_destroy(pending.event);
        Block* block = pending.block;
        if (block == nullptr) {
            continue;
        }
        block->pending_reuse = false;
        block = MergeWithNeighbors(block);
        if (block == nullptr) {
            continue;
        }
        InsertFree(block);

        if (!IsWholeFreeSegment(block)) {
            continue;
        }

        RemoveFree(block);
        if (released_segments != nullptr) {
            released_segments->push_back(std::move(block->segment->page));
        }
        segments_.erase(std::find_if(
            segments_.begin(), segments_.end(), [seg = block->segment](const Segment& cand) {
                return &cand == seg;
            }));
        blocks_.erase(std::find_if(blocks_.begin(), blocks_.end(), [block](const Block& cand) {
            return &cand == block;
        }));
    }
}

bool SmallBlockPool::DescribeToken(void* token, TokenDebugInfo* out) const {
    if (token == nullptr || out == nullptr) {
        return false;
    }
    const Block* block = static_cast<const Block*>(token);
    if (block->segment == nullptr) {
        return false;
    }

    out->segment_base = block->segment->page.va;
    out->offset = block->offset;
    out->size = block->size;
    out->requested_size = block->requested_size;
    out->stream_key = block->stream_key;
    out->allocated = block->allocated;
    out->pending_reuse = block->pending_reuse;
    out->ptr = VA_ADD(block->segment->page.va, block->offset);
    return true;
}

}  // namespace allocator
}  // namespace core
}  // namespace pagemold
}  // namespace moonbright
