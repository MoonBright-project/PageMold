#include "core/allocator/large_block_pool.h"

#include <algorithm>

namespace moonbright {
namespace pagemold {
namespace core {
namespace allocator {

LargeBlockPool::Block* LargeBlockPool::SplitBlock(Block* block, size_t alloc_bytes,
                                                   size_t page_size) {
    if (block == nullptr || block->size < alloc_bytes + page_size) {
        return block;
    }

    auto tail_it = blocks_.insert(blocks_.end(), Block{});
    Block* tail = &(*tail_it);
    tail->segment = block->segment;
    tail->offset = block->offset + alloc_bytes;
    tail->size = block->size - alloc_bytes;
    tail->stream_key = block->stream_key;
    tail->allocated = false;
    tail->prev = block;
    tail->next = block->next;
    if (tail->next != nullptr) {
        tail->next->prev = tail;
    }

    block->size = alloc_bytes;
    block->next = tail;

    free_set_.insert(tail);
    cached_bytes_ += tail->size;
    return block;
}

LargeBlockPool::Block* LargeBlockPool::MergeWithNeighbors(Block* block) {
    if (block == nullptr) {
        return nullptr;
    }

    if (block->prev != nullptr && !block->prev->allocated) {
        Block* prev = block->prev;
        free_set_.erase(prev);
        cached_bytes_ -= prev->size;

        prev->size += block->size;
        prev->next = block->next;
        if (block->next != nullptr) {
            block->next->prev = prev;
        }
        EraseBlock(block);
        block = prev;
    }

    if (block->next != nullptr && !block->next->allocated) {
        Block* next = block->next;
        free_set_.erase(next);
        cached_bytes_ -= next->size;

        block->size += next->size;
        block->next = next->next;
        if (block->next != nullptr) {
            block->next->prev = block;
        }
        EraseBlock(next);
    }
    return block;
}

bool LargeBlockPool::IsWholeSegment(const Block* block) const {
    return block != nullptr && block->segment != nullptr &&
           block->segment->head == block && !block->allocated &&
           block->prev == nullptr && block->next == nullptr &&
           block->offset == 0 && block->size == block->segment->page.size_bytes;
}

void LargeBlockPool::EraseBlock(Block* block) {
    if (block == nullptr) {
        return;
    }
    auto it = std::find_if(blocks_.begin(), blocks_.end(),
                           [block](const Block& b) { return &b == block; });
    if (it != blocks_.end()) {
        blocks_.erase(it);
    }
}

void LargeBlockPool::RemoveSegment(Segment* seg, Block* sole_block,
                                    std::vector<PageBlock>* out) {
    if (seg == nullptr) {
        return;
    }
    if (sole_block != nullptr) {
        free_set_.erase(sole_block);
        cached_bytes_ -= sole_block->size;
        EraseBlock(sole_block);
    }
    if (out != nullptr) {
        out->push_back(std::move(seg->page));
    }
    segments_.erase(std::find_if(segments_.begin(), segments_.end(),
                                 [seg](const Segment& s) { return &s == seg; }));
}

bool LargeBlockPool::TryAllocate(size_t size_bytes, size_t page_size,
                                  uint64_t stream_key, AllocResult* out) {
    if (out == nullptr || free_set_.empty()) {
        return false;
    }

    Block probe{};
    Segment probe_seg{};
    probe_seg.page.va = 0;
    probe.segment = &probe_seg;
    probe.offset = 0;
    probe.size = size_bytes;
    auto it = free_set_.lower_bound(&probe);
    if (it == free_set_.end()) {
        return false;
    }

    constexpr size_t kProbe = 8;
    Block* same_stream = nullptr;
    Block* fallback = *it;
    size_t probed = 0;
    for (auto scan = it; scan != free_set_.end() && probed < kProbe; ++scan, ++probed) {
        Block* cand = *scan;
        if (cand->size < size_bytes) {
            continue;
        }
        if (fallback == nullptr || cand->size < fallback->size) {
            fallback = cand;
        }
        if (cand->stream_key == stream_key) {
            if (same_stream == nullptr || cand->size < same_stream->size) {
                same_stream = cand;
            }
        }
    }

    Block* picked = same_stream != nullptr ? same_stream : fallback;
    if (picked == nullptr || picked->size < size_bytes) {
        return false;
    }

    free_set_.erase(picked);
    cached_bytes_ -= picked->size;

    picked = SplitBlock(picked, size_bytes, page_size);
    picked->allocated = true;
    picked->stream_key = stream_key;

    out->ptr = picked->segment->page.va + static_cast<CUdeviceptr>(picked->offset);
    out->token = picked;
    out->reused = true;
    return true;
}

void LargeBlockPool::AddSegment(PageBlock&& page, size_t alloc_bytes,
                                 uint64_t stream_key, AllocResult* out) {
    auto seg_it = segments_.insert(segments_.end(), Segment{});
    Segment* seg = &(*seg_it);
    seg->page = std::move(page);

    auto blk_it = blocks_.insert(blocks_.end(), Block{});
    Block* block = &(*blk_it);
    block->segment = seg;
    block->offset = 0;
    block->size = seg->page.size_bytes;
    block->stream_key = stream_key;
    block->allocated = false;
    seg->head = block;

    block = SplitBlock(block, alloc_bytes, seg->page.page_size);
    block->allocated = true;
    block->stream_key = stream_key;

    if (out != nullptr) {
        out->ptr = seg->page.va;
        out->token = block;
        out->reused = false;
    }
}

void LargeBlockPool::Free(void* token, uint64_t stream_key) {
    Block* block = static_cast<Block*>(token);
    if (block == nullptr || !block->allocated) {
        return;
    }

    block->allocated = false;
    block->stream_key = stream_key;
    block = MergeWithNeighbors(block);
    if (block == nullptr) {
        return;
    }

    free_set_.insert(block);
    cached_bytes_ += block->size;
}

void LargeBlockPool::ReleaseWholeSegments(std::vector<PageBlock>* out) {
    for (auto seg_it = segments_.begin(); seg_it != segments_.end();) {
        Block* head = seg_it->head;
        if (head != nullptr && IsWholeSegment(head)) {
            Segment* seg = &(*seg_it);
            ++seg_it;
            RemoveSegment(seg, head, out);
        } else {
            ++seg_it;
        }
    }
}

void LargeBlockPool::Evict(size_t target_bytes, std::vector<PageBlock>* out) {
    size_t freed = 0;
    for (auto seg_it = segments_.begin(); seg_it != segments_.end() && freed < target_bytes;) {
        Block* head = seg_it->head;
        if (head != nullptr && IsWholeSegment(head)) {
            freed += head->size;
            Segment* seg = &(*seg_it);
            ++seg_it;
            RemoveSegment(seg, head, out);
        } else {
            ++seg_it;
        }
    }
}

bool LargeBlockPool::HarvestForDefrag(size_t need_bytes, std::vector<PageBlock>* out) {
    size_t available = 0;
    for (auto& seg : segments_) {
        if (seg.head != nullptr && IsWholeSegment(seg.head)) {
            available += seg.head->size;
        }
    }
    if (available < need_bytes) {
        return false;
    }

    size_t harvested = 0;
    for (auto seg_it = segments_.begin(); seg_it != segments_.end() && harvested < need_bytes;) {
        Block* head = seg_it->head;
        if (head != nullptr && IsWholeSegment(head)) {
            harvested += head->size;
            Segment* seg = &(*seg_it);
            ++seg_it;
            RemoveSegment(seg, head, out);
        } else {
            ++seg_it;
        }
    }
    return true;
}

}  // namespace allocator
}  // namespace core
}  // namespace pagemold
}  // namespace moonbright
