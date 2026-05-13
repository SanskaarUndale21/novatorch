#pragma once
#include <cuda_runtime.h>
#include <vector>
#include <mutex>
#include "../core/device.h"

namespace titancore {
namespace cuda {

// RAII wrapper for a CUDA stream
class Stream {
public:
    explicit Stream(int device = 0, bool high_priority = false) : device_(device) {
        CUDA_CHECK(cudaSetDevice(device));
        if (high_priority) {
            int lo, hi;
            CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&lo, &hi));
            CUDA_CHECK(cudaStreamCreateWithPriority(&stream_, cudaStreamNonBlocking, hi));
        } else {
            CUDA_CHECK(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
        }
    }

    ~Stream() {
        if (stream_) cudaStreamDestroy(stream_);
    }

    Stream(const Stream&)            = delete;
    Stream& operator=(const Stream&) = delete;
    Stream(Stream&& o) noexcept : stream_(o.stream_), device_(o.device_) {
        o.stream_ = nullptr;
    }

    cudaStream_t handle() const { return stream_; }
    int          device() const { return device_; }

    void synchronize() const { CUDA_CHECK(cudaStreamSynchronize(stream_)); }
    bool is_done()     const { return cudaStreamQuery(stream_) == cudaSuccess; }

    void wait_event(cudaEvent_t event) const {
        CUDA_CHECK(cudaStreamWaitEvent(stream_, event, 0));
    }

private:
    cudaStream_t stream_ = nullptr;
    int          device_ = 0;
};

// RAII CUDA event
class Event {
public:
    explicit Event(bool enable_timing = false) {
        unsigned flags = enable_timing ? cudaEventDefault : cudaEventDisableTiming;
        CUDA_CHECK(cudaEventCreateWithFlags(&event_, flags));
        timing_ = enable_timing;
    }

    ~Event() { if (event_) cudaEventDestroy(event_); }

    Event(const Event&)            = delete;
    Event& operator=(const Event&) = delete;

    cudaEvent_t handle() const { return event_; }

    void record(const Stream& s) { CUDA_CHECK(cudaEventRecord(event_, s.handle())); }
    void record(cudaStream_t s = 0) { CUDA_CHECK(cudaEventRecord(event_, s)); }
    void synchronize() { CUDA_CHECK(cudaEventSynchronize(event_)); }

    // Returns elapsed time in milliseconds between this and a start event
    float elapsed_ms(const Event& start) const {
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start.event_, event_));
        return ms;
    }

private:
    cudaEvent_t event_   = nullptr;
    bool        timing_  = false;
};

// Per-device stream pool (multiple streams for pipelining)
class StreamPool {
public:
    static StreamPool& instance(int dev = 0) {
        static StreamPool pools[8];
        return pools[dev];
    }

    // Returns a stream in round-robin fashion
    Stream& get() {
        std::lock_guard<std::mutex> lk(mu_);
        if (streams_.empty()) {
            for (int i = 0; i < kPoolSize; ++i)
                streams_.emplace_back(std::make_unique<Stream>(device_));
        }
        size_t idx = next_++ % kPoolSize;
        return *streams_[idx];
    }

    cudaStream_t raw() { return get().handle(); }

    void sync_all() {
        for (auto& s : streams_) s->synchronize();
    }

private:
    static constexpr int kPoolSize = 4;
    int device_ = 0;
    size_t next_ = 0;
    std::vector<std::unique_ptr<Stream>> streams_;
    std::mutex mu_;
};

// Scoped device guard - restores previous device on exit
class DeviceGuard {
public:
    explicit DeviceGuard(int dev) {
        CUDA_CHECK(cudaGetDevice(&prev_));
        if (dev != prev_) CUDA_CHECK(cudaSetDevice(dev));
        curr_ = dev;
    }
    ~DeviceGuard() {
        if (curr_ != prev_) cudaSetDevice(prev_);
    }
private:
    int prev_, curr_;
};

} // namespace cuda
} // namespace titancore
