#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <chrono>
#include <mutex>
#include <memory>
#include <iostream>
#include <iomanip>
#include <cuda_runtime.h>
#include "../core/device.h"
#include "../cuda/streams.h"

namespace titancore {
namespace profiler {

// ---------------------------------------------------------------
// Kernel timing record
// ---------------------------------------------------------------
struct KernelRecord {
    std::string name;
    float       time_ms    = 0.f;
    float       total_ms   = 0.f;
    int         count      = 0;
    float       occupancy  = 0.f;
    size_t      shared_mem = 0;
    size_t      input_bytes  = 0;
    size_t      output_bytes = 0;

    float avg_ms() const { return count > 0 ? total_ms / count : 0.f; }
    float bandwidth_gb() const {
        if (time_ms <= 0.f) return 0.f;
        return (input_bytes + output_bytes) / (1e9f * time_ms * 1e-3f);
    }
};

// ---------------------------------------------------------------
// GPU Metrics snapshot
// ---------------------------------------------------------------
struct GPUMetrics {
    int    device_id;
    float  utilization_pct;    // 0-100
    size_t used_vram;
    size_t total_vram;
    float  temperature_c;
    float  power_w;
    float  sm_clock_mhz;
    float  mem_clock_mhz;
    double timestamp;          // wall clock
};

// ---------------------------------------------------------------
// Profiler scope (RAII timer)
// ---------------------------------------------------------------
class ScopedTimer {
public:
    ScopedTimer(const std::string& name, class Profiler* prof);
    ~ScopedTimer();

private:
    std::string name_;
    class Profiler* prof_;
    cuda::Event start_event_, stop_event_;
    cudaStream_t stream_;
};

// ---------------------------------------------------------------
// Main profiler singleton
// ---------------------------------------------------------------
class Profiler {
public:
    static Profiler& instance() {
        static Profiler p;
        return p;
    }

    void enable()  { enabled_ = true; }
    void disable() { enabled_ = false; }
    bool is_enabled() const { return enabled_; }

    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        records_.clear();
        gpu_metrics_.clear();
        step_times_.clear();
    }

    // Record a kernel execution time
    void record(const std::string& name, float ms,
                size_t in_bytes = 0, size_t out_bytes = 0,
                float occupancy = 0.f, size_t shmem = 0) {
        if (!enabled_) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto& r = records_[name];
        r.name         = name;
        r.time_ms      = ms;
        r.total_ms    += ms;
        r.count++;
        r.input_bytes  = in_bytes;
        r.output_bytes = out_bytes;
        r.occupancy    = occupancy;
        r.shared_mem   = shmem;
    }

    // Record training step
    void record_step(float loss, float lr, float throughput_samples_per_sec = 0.f) {
        std::lock_guard<std::mutex> lk(mu_);
        step_times_.push_back({loss, lr, throughput_samples_per_sec,
                                get_timestamp()});
    }

    // Sample GPU metrics (requires nvml or nvidia-smi)
    GPUMetrics sample_gpu(int device_id = 0) {
        GPUMetrics m{};
        m.device_id  = device_id;
        m.timestamp  = get_timestamp();

        // Use CUDA runtime for basic memory stats
        int saved; cudaGetDevice(&saved);
        cudaSetDevice(device_id);
        size_t free, total;
        cudaMemGetInfo(&free, &total);
        m.used_vram  = total - free;
        m.total_vram = total;
        cudaSetDevice(saved);

        // Temperature/power/clocks require nvml (optional)
        m.utilization_pct = 0.f;
        m.temperature_c   = 0.f;
        m.power_w         = 0.f;
        m.sm_clock_mhz    = 0.f;
        m.mem_clock_mhz   = 0.f;

        return m;
    }

    // Print profiling report
    void print_report() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::cout << "\n" << std::string(70, '=') << "\n";
        std::cout << "TitanCore Profiler Report\n";
        std::cout << std::string(70, '=') << "\n";
        std::cout << std::setw(30) << std::left  << "Kernel"
                  << std::setw(10) << std::right << "Calls"
                  << std::setw(12) << std::right << "Total(ms)"
                  << std::setw(12) << std::right << "Avg(ms)"
                  << std::setw(12) << std::right << "BW(GB/s)"
                  << "\n";
        std::cout << std::string(70, '-') << "\n";

        // Sort by total time
        std::vector<const KernelRecord*> sorted;
        for (auto& [k, v] : records_) sorted.push_back(&v);
        std::sort(sorted.begin(), sorted.end(),
                  [](auto* a, auto* b) { return a->total_ms > b->total_ms; });

        for (auto* r : sorted) {
            std::cout << std::setw(30) << std::left  << r->name
                      << std::setw(10) << std::right << r->count
                      << std::setw(12) << std::right << std::fixed << std::setprecision(3) << r->total_ms
                      << std::setw(12) << std::right << r->avg_ms()
                      << std::setw(12) << std::right << r->bandwidth_gb()
                      << "\n";
        }
        std::cout << std::string(70, '=') << "\n\n";
    }

    // Get all records as JSON for dashboard
    std::string to_json() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::ostringstream oss;
        oss << "{\"kernels\":[";
        bool first = true;
        for (auto& [k, v] : records_) {
            if (!first) oss << ",";
            oss << "{\"name\":\"" << v.name << "\","
                << "\"count\":" << v.count << ","
                << "\"total_ms\":" << v.total_ms << ","
                << "\"avg_ms\":" << v.avg_ms() << "}";
            first = false;
        }
        oss << "],\"steps\":[";
        first = true;
        for (auto& s : step_times_) {
            if (!first) oss << ",";
            oss << "{\"loss\":" << s.loss << ","
                << "\"lr\":" << s.lr << ","
                << "\"throughput\":" << s.throughput << "}";
            first = false;
        }
        oss << "]}";
        return oss.str();
    }

    const std::unordered_map<std::string, KernelRecord>& records() const { return records_; }

    struct StepRecord {
        float loss, lr, throughput;
        double timestamp;
    };
    const std::vector<StepRecord>& step_records() const { return step_times_; }

private:
    Profiler() = default;

    static double get_timestamp() {
        auto now = std::chrono::system_clock::now();
        return std::chrono::duration<double>(now.time_since_epoch()).count();
    }

    bool enabled_ = false;
    mutable std::mutex mu_;
    std::unordered_map<std::string, KernelRecord> records_;
    std::vector<GPUMetrics> gpu_metrics_;
    std::vector<StepRecord> step_times_;
};

// ---------------------------------------------------------------
// RAII profiling scope
// ---------------------------------------------------------------
class ProfileScope {
public:
    explicit ProfileScope(const std::string& name, size_t in_b = 0, size_t out_b = 0)
        : name_(name), in_bytes_(in_b), out_bytes_(out_b)
    {
        if (!Profiler::instance().is_enabled()) return;
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
        CUDA_CHECK(cudaEventRecord(start_));
    }

    ~ProfileScope() {
        if (!Profiler::instance().is_enabled()) return;
        CUDA_CHECK(cudaEventRecord(stop_));
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_, stop_));
        Profiler::instance().record(name_, ms, in_bytes_, out_bytes_);
        cudaEventDestroy(start_);
        cudaEventDestroy(stop_);
    }

private:
    std::string name_;
    size_t in_bytes_, out_bytes_;
    cudaEvent_t start_ = nullptr, stop_ = nullptr;
};

// Convenience macro
#define TITAN_PROFILE(name) ProfileScope _profile_scope_(name)
#define TITAN_PROFILE_BW(name, in_b, out_b) ProfileScope _profile_scope_(name, in_b, out_b)

} // namespace profiler
} // namespace titancore
