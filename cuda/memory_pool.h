#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <map>
#include <unordered_map>
#include <vector>
#include <mutex>
#include <memory>
#include "../core/device.h"

namespace titancore {
namespace cuda {

// Single block of GPU memory
struct Block {
    void*  ptr       = nullptr;
    size_t size      = 0;
    size_t allocated = 0;   // requested size
    int    device    = 0;
    bool   in_use    = false;
    bool   pinned    = false;
};

// Caching memory allocator - pools freed blocks by size bucket
class CachingAllocator {
public:
    // Alignment for all allocations
    static constexpr size_t kAlignment = 512;
    // Minimum block size to keep in cache (avoid tiny fragments)
    static constexpr size_t kMinCacheSize = 512;
    // Split blocks smaller than this fraction are kept whole
    static constexpr double kSplitThreshold = 0.5;

    static CachingAllocator& instance(int device_id = 0) {
        static std::unordered_map<int, std::unique_ptr<CachingAllocator>> instances;
        static std::mutex mu;
        std::lock_guard<std::mutex> lock(mu);
        auto it = instances.find(device_id);
        if (it == instances.end()) {
            instances.emplace(device_id, std::make_unique<CachingAllocator>(device_id));
            return *instances.at(device_id);
        }
        return *it->second;
    }

    explicit CachingAllocator(int dev) : device_(dev) {}

    ~CachingAllocator() { empty_cache(); }

    void* allocate(size_t size) {
        if (size == 0) return nullptr;
        size_t aligned = align_up(size);

        std::lock_guard<std::mutex> lock(mu_);
        CUDA_CHECK(cudaSetDevice(device_));

        // Search free list for best-fit block
        auto it = free_blocks_.lower_bound(aligned);
        if (it != free_blocks_.end()) {
            Block* blk = it->second;
            free_blocks_.erase(it);
            blk->in_use    = true;
            blk->allocated = size;
            active_blocks_[blk->ptr] = blk;
            stats_.num_alloc++;
            stats_.current_bytes += blk->size;
            stats_.peak_bytes = std::max(stats_.peak_bytes, stats_.current_bytes);
            return blk->ptr;
        }

        // No cached block - allocate fresh
        void* ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&ptr, aligned));

        Block* blk    = new Block();
        blk->ptr       = ptr;
        blk->size      = aligned;
        blk->allocated = size;
        blk->device    = device_;
        blk->in_use    = true;
        active_blocks_[ptr] = blk;

        stats_.num_alloc++;
        stats_.total_reserved += aligned;
        stats_.current_bytes  += aligned;
        stats_.peak_bytes = std::max(stats_.peak_bytes, stats_.current_bytes);
        return ptr;
    }

    void free(void* ptr) {
        if (!ptr) return;
        std::lock_guard<std::mutex> lock(mu_);

        auto it = active_blocks_.find(ptr);
        if (it == active_blocks_.end()) {
            // Fall back to raw free for untracked pointers
            cudaFree(ptr);
            return;
        }
        Block* blk = it->second;
        active_blocks_.erase(it);

        blk->in_use = false;
        stats_.current_bytes -= blk->size;

        if (blk->size >= kMinCacheSize) {
            free_blocks_.emplace(blk->size, blk);
        } else {
            cudaFree(blk->ptr);
            stats_.total_reserved -= blk->size;
            delete blk;
        }
    }

    void* allocate_pinned(size_t size) {
        void* ptr = nullptr;
        CUDA_CHECK(cudaMallocHost(&ptr, size));
        return ptr;
    }

    void free_pinned(void* ptr) {
        if (ptr) cudaFreeHost(ptr);
    }

    void empty_cache() {
        std::lock_guard<std::mutex> lock(mu_);
        for (auto& [sz, blk] : free_blocks_) {
            cudaFree(blk->ptr);
            stats_.total_reserved -= blk->size;
            delete blk;
        }
        free_blocks_.clear();
    }

    struct Stats {
        size_t num_alloc      = 0;
        size_t current_bytes  = 0;
        size_t peak_bytes     = 0;
        size_t total_reserved = 0;
    };
    Stats stats() const { return stats_; }

private:
    static size_t align_up(size_t n) {
        return ((n + kAlignment - 1) / kAlignment) * kAlignment;
    }

    int device_;
    std::multimap<size_t, Block*> free_blocks_;
    std::unordered_map<void*, Block*> active_blocks_;
    Stats stats_;
    std::mutex mu_;
};

// Convenience wrappers
inline void* cuda_malloc(size_t bytes, int dev = -1) {
    if (dev < 0) cudaGetDevice(&dev);
    return CachingAllocator::instance(dev).allocate(bytes);
}

inline void cuda_free(void* ptr, int dev = -1) {
    if (dev < 0) cudaGetDevice(&dev);
    CachingAllocator::instance(dev).free(ptr);
}

inline void empty_cache(int dev = -1) {
    if (dev < 0) cudaGetDevice(&dev);
    CachingAllocator::instance(dev).empty_cache();
}

// RAII GPU buffer
template<typename T>
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    explicit DeviceBuffer(size_t n, int dev = -1) : n_(n) {
        if (dev < 0) cudaGetDevice(&dev);
        dev_ = dev;
        ptr_ = static_cast<T*>(cuda_malloc(n * sizeof(T), dev));
    }
    ~DeviceBuffer() { if (ptr_) cuda_free(ptr_, dev_); }

    // Non-copyable, moveable
    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& o) noexcept : ptr_(o.ptr_), n_(o.n_), dev_(o.dev_) {
        o.ptr_ = nullptr; o.n_ = 0;
    }

    T*     data()   const { return ptr_; }
    size_t size()   const { return n_;   }
    int    device() const { return dev_; }

private:
    T*     ptr_ = nullptr;
    size_t n_   = 0;
    int    dev_ = 0;
};

} // namespace cuda
} // namespace titancore
