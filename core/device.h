#pragma once
#include <cuda_runtime.h>
#include <string>
#include <vector>
#include <stdexcept>

#define CUDA_CHECK(call)                                                          \
    do {                                                                           \
        cudaError_t err = (call);                                                  \
        if (err != cudaSuccess) {                                                  \
            throw std::runtime_error(std::string("CUDA error at ")               \
                + __FILE__ + ":" + std::to_string(__LINE__)                       \
                + " -> " + cudaGetErrorString(err));                              \
        }                                                                          \
    } while (0)

#define CUDA_CHECK_LAST()  CUDA_CHECK(cudaGetLastError())

namespace titancore {

enum class DeviceType : uint8_t { CPU = 0, CUDA = 1 };

struct Device {
    DeviceType type;
    int        index;  // GPU index for CUDA, 0 for CPU

    Device() : type(DeviceType::CPU), index(0) {}
    explicit Device(DeviceType t, int idx = 0) : type(t), index(idx) {}

    static Device cpu()           { return Device(DeviceType::CPU, 0); }
    static Device cuda(int idx=0) { return Device(DeviceType::CUDA, idx); }

    bool is_cuda() const { return type == DeviceType::CUDA; }
    bool is_cpu()  const { return type == DeviceType::CPU;  }

    bool operator==(const Device& o) const { return type == o.type && index == o.index; }
    bool operator!=(const Device& o) const { return !(*this == o); }

    std::string str() const {
        if (type == DeviceType::CPU)  return "cpu";
        return "cuda:" + std::to_string(index);
    }
};

// Global device manager
class DeviceManager {
public:
    static DeviceManager& instance() {
        static DeviceManager dm;
        return dm;
    }

    int num_gpus() const { return num_gpus_; }

    void set_device(int idx) {
        CUDA_CHECK(cudaSetDevice(idx));
        current_ = idx;
    }

    int current_device() const { return current_; }

    struct GPUProperties {
        std::string name;
        size_t      total_memory;
        int         sm_count;
        int         max_threads_per_block;
        int         warp_size;
        int         compute_major;
        int         compute_minor;
        bool        tensor_cores;
        size_t      shared_mem_per_block;
        size_t      shared_mem_per_sm;
    };

    GPUProperties props(int idx = -1) const {
        if (idx < 0) idx = current_;
        cudaDeviceProp p;
        CUDA_CHECK(cudaGetDeviceProperties(&p, idx));
        GPUProperties g;
        g.name                 = p.name;
        g.total_memory         = p.totalGlobalMem;
        g.sm_count             = p.multiProcessorCount;
        g.max_threads_per_block= p.maxThreadsPerBlock;
        g.warp_size            = p.warpSize;
        g.compute_major        = p.major;
        g.compute_minor        = p.minor;
        g.tensor_cores         = (p.major >= 7);
        g.shared_mem_per_block = p.sharedMemPerBlock;
        g.shared_mem_per_sm    = p.sharedMemPerMultiprocessor;
        return g;
    }

    size_t free_memory(int idx = -1) const {
        if (idx < 0) idx = current_;
        int saved; cudaGetDevice(&saved);
        cudaSetDevice(idx);
        size_t free, total;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        cudaSetDevice(saved);
        return free;
    }

    size_t total_memory(int idx = -1) const {
        if (idx < 0) idx = current_;
        int saved; cudaGetDevice(&saved);
        cudaSetDevice(idx);
        size_t free, total;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        cudaSetDevice(saved);
        return total;
    }

    void synchronize(int idx = -1) const {
        if (idx < 0) {
            CUDA_CHECK(cudaDeviceSynchronize());
        } else {
            int saved; cudaGetDevice(&saved);
            cudaSetDevice(idx);
            CUDA_CHECK(cudaDeviceSynchronize());
            cudaSetDevice(saved);
        }
    }

private:
    DeviceManager() {
        int n = 0;
        cudaGetDeviceCount(&n);
        num_gpus_ = n;
        current_  = 0;
    }

    int num_gpus_;
    int current_;
};

inline void set_device(int idx)        { DeviceManager::instance().set_device(idx); }
inline int  current_device()           { return DeviceManager::instance().current_device(); }
inline void synchronize(int idx = -1)  { DeviceManager::instance().synchronize(idx); }

} // namespace titancore
