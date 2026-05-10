#include "pagemold_torch_allocator.h"

#include "runtime.h"

#include <cstdlib>
#include <mutex>
#include <string>

#ifndef PAGEMOLD_USE_HIP
#include "cuda.h"
#include "cuda_runtime_api.h"
#endif

namespace pagemold::torch_integration {

struct Allocator::Impl {
  Config config{};
  Stats stats{};
  std::string last_error;
  mutable std::mutex mu;
};

#ifndef PAGEMOLD_USE_HIP
namespace {

bool SeedRuntimeRootHandles(int device, std::string* err) {
  cudaError_t rt = cudaSetDevice(device);
  if (rt != cudaSuccess) {
    if (err != nullptr) {
      *err = std::string("cudaSetDevice failed: ") + cudaGetErrorString(rt);
    }
    return false;
  }

  cudaError_t clear = cudaGetLastError();
  (void)clear;

  void* tmp = nullptr;
  rt = cudaMalloc(&tmp, 1);
  if (rt != cudaSuccess) {
    if (err != nullptr) {
      *err = std::string("cudaMalloc(seed) failed: ") + cudaGetErrorString(rt);
    }
    return false;
  }

  rt = cudaFree(tmp);
  if (rt != cudaSuccess) {
    if (err != nullptr) {
      *err = std::string("cudaFree(seed) failed: ") + cudaGetErrorString(rt);
    }
    return false;
  }

  return true;
}

}  // namespace
#endif

Allocator::~Allocator() {
  delete impl_;
}

bool Allocator::Init(const Config& config) {
  if (impl_ != nullptr) {
    return false;
  }
  if (!config.runtime_compatible) {
    return false;
  }

  auto* impl = new Impl();
  impl->config = config;
  impl->stats.reserved_bytes = config.reserve_bytes;
#ifndef PAGEMOLD_USE_HIP
  if (!SeedRuntimeRootHandles(config.device, &impl->last_error)) {
    delete impl;
    return false;
  }
#endif
  impl_ = impl;
  return true;
}

void* Allocator::AllocAsync(std::size_t size_bytes, void* stream_arg) {
  if (impl_ == nullptr || size_bytes == 0) {
    return nullptr;
  }

  moonbright::pagemold::core::MallocOptions options;
  options.page_size = 2 * 1024 * 1024;

  void* ptr = nullptr;
  auto stream = reinterpret_cast<CUstream>(stream_arg);
  const auto st = moonbright::pagemold::core::pm_malloc_async(&ptr, size_bytes, stream, options);
  if (st != moonbright::pagemold::umd::Status::kSuccess) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->last_error = "pm_malloc_async failed";
    return nullptr;
  }

  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->stats.live_bytes += size_bytes;
  impl_->stats.mapped_bytes += size_bytes;
  impl_->stats.allocation_count += 1;
  impl_->last_error.clear();
  return ptr;
}

bool Allocator::FreeAsync(void* ptr, std::size_t size_bytes, void* stream_arg) {
  if (impl_ == nullptr || ptr == nullptr) {
    return false;
  }

  auto stream = reinterpret_cast<CUstream>(stream_arg);
  const auto st = moonbright::pagemold::core::pm_free_async(ptr, stream);
  if (st != moonbright::pagemold::umd::Status::kSuccess) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->last_error = "pm_free_async failed";
    return false;
  }

  std::lock_guard<std::mutex> lock(impl_->mu);
  if (impl_->stats.live_bytes >= size_bytes) {
    impl_->stats.live_bytes -= size_bytes;
  } else {
    impl_->stats.live_bytes = 0;
  }
  impl_->last_error.clear();
  return true;
}

bool Allocator::RecordStream(void* ptr, void* stream_arg) {
  if (impl_ == nullptr || ptr == nullptr || stream_arg == nullptr) {
    return false;
  }

  auto stream = reinterpret_cast<CUstream>(stream_arg);
  const auto st = moonbright::pagemold::core::pm_allocator_record_stream(ptr, stream);
  if (st != moonbright::pagemold::umd::Status::kSuccess) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->last_error = "pm_allocator_record_stream failed";
    return false;
  }

  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->last_error.clear();
  return true;
}

bool Allocator::EmptyCache() {
  if (impl_ == nullptr) {
    return false;
  }

  const auto st = moonbright::pagemold::core::pm_allocator_release_cached_blocks();
  if (st != moonbright::pagemold::umd::Status::kSuccess) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->last_error = "pm_allocator_release_cached_blocks failed";
    return false;
  }

  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->last_error.clear();
  return true;
}

Stats Allocator::GetStats() const {
  if (impl_ == nullptr) {
    return {};
  }

  std::lock_guard<std::mutex> lock(impl_->mu);
  moonbright::pagemold::core::AllocatorStats core_stats{};
  if (moonbright::pagemold::core::pm_allocator_get_stats(&core_stats) ==
      moonbright::pagemold::umd::Status::kSuccess) {
    impl_->stats.live_bytes = static_cast<std::size_t>(core_stats.live_bytes);
    impl_->stats.mapped_bytes = static_cast<std::size_t>(core_stats.cached_bytes + core_stats.live_bytes);
    impl_->stats.allocation_count = static_cast<std::size_t>(core_stats.alloc_count);
    impl_->stats.free_count = static_cast<std::size_t>(core_stats.free_count);
    impl_->stats.slow_path_count = static_cast<std::size_t>(core_stats.slow_path_count);
    impl_->stats.cache_hit_count = static_cast<std::size_t>(core_stats.cache_hit_count);
    impl_->stats.cache_miss_count = static_cast<std::size_t>(core_stats.cache_miss_count);
    impl_->stats.inflight_async_free_count =
        static_cast<std::size_t>(core_stats.inflight_async_free_count);
  }
  return impl_->stats;
}

DebugState Allocator::GetDebugState() const {
  DebugState out{};
  if (impl_ == nullptr) {
    return out;
  }

  std::lock_guard<std::mutex> lock(impl_->mu);
  out.config = impl_->config;
  out.stats = impl_->stats;
  out.last_error = impl_->last_error.empty() ? nullptr : impl_->last_error.c_str();

  moonbright::pagemold::core::AllocatorDebugConfig cfg{};
  if (moonbright::pagemold::core::pm_allocator_get_debug_config(&cfg) ==
      moonbright::pagemold::umd::Status::kSuccess) {
    out.cache_max_bytes = cfg.cache_max_bytes;
    out.small_pool_max_alloc_bytes = cfg.small_pool_max_alloc_bytes;
    out.reserve_dummy_map_for_runtime = cfg.reserve_dummy_map_for_runtime;
    out.reserve_dummy_map_multi_page = cfg.reserve_dummy_map_multi_page;
  }
  return out;
}

bool Allocator::SupportsRuntimeCompatiblePointers() const {
  return impl_ != nullptr && impl_->config.runtime_compatible;
}

const char* Allocator::LastErrorMessage() const {
  if (impl_ == nullptr) {
    return "allocator not initialized";
  }

  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->last_error.empty() ? nullptr : impl_->last_error.c_str();
}

}  // namespace pagemold::torch_integration
