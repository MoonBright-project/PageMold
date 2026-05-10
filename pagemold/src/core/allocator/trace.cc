#include "core/allocator/trace.h"

#include <cstdlib>
#include <cstring>

namespace moonbright {
namespace pagemold {
namespace core {
namespace allocator {

EventTracer& EventTracer::Instance() {
    static EventTracer tracer;
    return tracer;
}

EventTracer::EventTracer()
    : epoch_(std::chrono::steady_clock::now()) {
    const char* path = std::getenv("PAGEMOLD_TRACE_EVENTS");
    if (path == nullptr || path[0] == '\0') {
        return;
    }
    file_ = std::fopen(path, "w");
    if (file_ == nullptr) {
        return;
    }
    std::fprintf(file_, "timestamp_ns,event,size_bytes,latency_us,extra\n");
    std::fflush(file_);
    enabled_.store(true, std::memory_order_release);
}

EventTracer::~EventTracer() {
    if (file_ != nullptr) {
        std::fclose(file_);
        file_ = nullptr;
    }
}

int64_t EventTracer::NowNs() const {
    auto now = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(now - epoch_).count();
}

void EventTracer::Record(const char* event, size_t size_bytes,
                          double latency_us, int64_t extra) {
    if (!enabled_.load(std::memory_order_relaxed) || file_ == nullptr) {
        return;
    }
    int64_t ts = NowNs();
    std::lock_guard<std::mutex> lock(mu_);
    std::fprintf(file_, "%lld,%s,%zu,%.2f,%lld\n",
                 static_cast<long long>(ts), event,
                 size_bytes, latency_us,
                 static_cast<long long>(extra));
}

}  // namespace allocator
}  // namespace core
}  // namespace pagemold
}  // namespace moonbright
