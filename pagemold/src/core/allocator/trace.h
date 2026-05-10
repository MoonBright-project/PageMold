#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <mutex>

namespace moonbright {
namespace pagemold {
namespace core {
namespace allocator {

class EventTracer {
public:
    static EventTracer& Instance();

    bool Enabled() const { return enabled_.load(std::memory_order_relaxed); }

    void Record(const char* event, size_t size_bytes,
                double latency_us, int64_t extra = 0);

private:
    EventTracer();
    ~EventTracer();

    int64_t NowNs() const;

    std::atomic<bool> enabled_{false};
    FILE* file_ = nullptr;
    std::mutex mu_;
    std::chrono::steady_clock::time_point epoch_;
};

struct ScopedTimer {
    std::chrono::steady_clock::time_point t0;
    ScopedTimer() : t0(std::chrono::steady_clock::now()) {}
    double ElapsedUs() const {
        auto now = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::micro>(now - t0).count();
    }
};

#define PM_TRACE(ev, sz, lat, ex) \
    do { if (::moonbright::pagemold::core::allocator::EventTracer::Instance().Enabled()) \
         ::moonbright::pagemold::core::allocator::EventTracer::Instance().Record(ev, sz, lat, ex); } while(0)

}  // namespace allocator
}  // namespace core
}  // namespace pagemold
}  // namespace moonbright
