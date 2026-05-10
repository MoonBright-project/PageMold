#pragma once

#include <cstddef>
#include <cstdint>

namespace pagemold::torch_integration {

struct Config {
  int device = 0;
  std::size_t reserve_bytes = 0;
  std::size_t grow_bytes = 0;
  bool runtime_compatible = true;
};

struct Stats {
  std::size_t reserved_bytes = 0;
  std::size_t mapped_bytes = 0;
  std::size_t live_bytes = 0;
  std::size_t allocation_count = 0;
  std::size_t free_count = 0;
  std::size_t slow_path_count = 0;
  std::size_t cache_hit_count = 0;
  std::size_t cache_miss_count = 0;
  std::size_t inflight_async_free_count = 0;
};

struct DebugState {
  Config config{};
  Stats stats{};
  const char* last_error = nullptr;
  uint64_t cache_max_bytes = 0;
  uint64_t small_pool_max_alloc_bytes = 0;
  bool reserve_dummy_map_for_runtime = true;
  bool reserve_dummy_map_multi_page = true;
};

class Allocator {
 public:
  Allocator() = default;
  ~Allocator();

  Allocator(const Allocator&) = delete;
  Allocator& operator=(const Allocator&) = delete;

  bool Init(const Config& config);
  void* AllocAsync(std::size_t size_bytes, void* stream);
  bool FreeAsync(void* ptr, std::size_t size_bytes, void* stream);
  bool RecordStream(void* ptr, void* stream);
  bool EmptyCache();

  Stats GetStats() const;
  DebugState GetDebugState() const;
  bool SupportsRuntimeCompatiblePointers() const;
  const char* LastErrorMessage() const;

 private:
  struct Impl;
  Impl* impl_ = nullptr;
};

}  // namespace pagemold::torch_integration
