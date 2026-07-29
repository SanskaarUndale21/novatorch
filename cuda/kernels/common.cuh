#pragma once
#include <cuda_runtime.h>
#include <cstdint>
#include <algorithm>

namespace novatorch {
namespace kernels {

// ---------------------------------------------------------------
// Launch configuration helpers
// ---------------------------------------------------------------
constexpr int kBlockSize = 256;
constexpr int kMaxGrid   = 65535;
constexpr int kWarpSize  = 32;
constexpr int kMaxDimsK  = 8;   // must match novatorch::kMaxDims

inline int grid1d(int64_t n, int block = kBlockSize) {
    int64_t g = (n + block - 1) / block;
    if (g < 1) g = 1;
    if (g > kMaxGrid) g = kMaxGrid;
    return static_cast<int>(g);
}

// Fixed-size array passed by value to kernels (avoids device allocations)
struct DimArray {
    int64_t v[kMaxDimsK];
    __host__ __device__ int64_t& operator[](int i)             { return v[i]; }
    __host__ __device__ const int64_t& operator[](int i) const { return v[i]; }
};

// Convert a linear index in `shape` to an offset using `strides`
__device__ __forceinline__ int64_t offset_from_linear(
    int64_t linear, const DimArray& shape, const DimArray& strides, int ndim)
{
    int64_t off = 0;
    for (int d = ndim - 1; d >= 0; --d) {
        int64_t coord = linear % shape[d];
        linear /= shape[d];
        off += coord * strides[d];
    }
    return off;
}

// ---------------------------------------------------------------
// Warp / block reduction primitives
// ---------------------------------------------------------------
template<typename T>
__device__ __forceinline__ T warp_reduce_sum(T val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

template<typename T>
__device__ __forceinline__ T warp_reduce_max(T val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        T other = __shfl_down_sync(0xffffffff, val, offset);
        val = other > val ? other : val;
    }
    return val;
}

template<typename T>
__device__ __forceinline__ T warp_reduce_min(T val) {
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        T other = __shfl_down_sync(0xffffffff, val, offset);
        val = other < val ? other : val;
    }
    return val;
}

// Block-wide sum. Requires blockDim.x <= 1024. Result valid in thread 0.
template<typename T>
__device__ __forceinline__ T block_reduce_sum(T val, T* shared) {
    int lane = threadIdx.x % kWarpSize;
    int wid  = threadIdx.x / kWarpSize;
    val = warp_reduce_sum(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();
    int num_warps = (blockDim.x + kWarpSize - 1) / kWarpSize;
    val = (threadIdx.x < num_warps) ? shared[lane] : T(0);
    if (wid == 0) val = warp_reduce_sum(val);
    return val;
}

template<typename T>
__device__ __forceinline__ T block_reduce_max(T val, T* shared, T identity) {
    int lane = threadIdx.x % kWarpSize;
    int wid  = threadIdx.x / kWarpSize;
    val = warp_reduce_max(val);
    if (lane == 0) shared[wid] = val;
    __syncthreads();
    int num_warps = (blockDim.x + kWarpSize - 1) / kWarpSize;
    val = (threadIdx.x < num_warps) ? shared[lane] : identity;
    if (wid == 0) val = warp_reduce_max(val);
    return val;
}

} // namespace kernels
} // namespace novatorch
