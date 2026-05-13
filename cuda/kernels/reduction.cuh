#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <float.h>
#include <cmath>

namespace titancore {
namespace kernels {

using ::max;
using ::min;

// ---------------------------------------------------------------
// Warp-level reduction primitives
// ---------------------------------------------------------------
template<typename T>
__device__ __forceinline__ T warp_reduce_sum(T val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffff, val, offset);
    return val;
}

template<typename T>
__device__ __forceinline__ T warp_reduce_max(T val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val = max(val, __shfl_down_sync(0xffffffff, val, offset));
    return val;
}

template<typename T>
__device__ __forceinline__ T warp_reduce_min(T val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        val = min(val, __shfl_down_sync(0xffffffff, val, offset));
    return val;
}

// ---------------------------------------------------------------
// Block-level sum reduction using shared memory
// ---------------------------------------------------------------
template<typename T, int BLOCK>
__device__ T block_reduce_sum(T val) {
    __shared__ T smem[BLOCK / 32];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;

    val = warp_reduce_sum(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();

    val = (threadIdx.x < BLOCK / 32) ? smem[lane] : T(0);
    if (warp == 0) val = warp_reduce_sum(val);
    return val;
}

template<typename T, int BLOCK>
__device__ T block_reduce_max(T val) {
    __shared__ T smem[BLOCK / 32];
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;

    val = warp_reduce_max(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();

    val = (threadIdx.x < BLOCK / 32) ? smem[lane] : T(-1e30f);
    if (warp == 0) val = warp_reduce_max(val);
    return val;
}

// ---------------------------------------------------------------
// Global reduction: sum over entire tensor
// ---------------------------------------------------------------
template<typename T, int BLOCK = 256>
__global__ void reduce_sum_kernel(T* out, const T* in, int64_t n) {
    T acc = T(0);
    int64_t idx = static_cast<int64_t>(blockIdx.x) * BLOCK + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * BLOCK;
    for (; idx < n; idx += stride) acc += in[idx];
    acc = block_reduce_sum<T, BLOCK>(acc);
    if (threadIdx.x == 0) atomicAdd(out, acc);
}

// ---------------------------------------------------------------
// Row-wise reduction (reduce along dim=last) - shape [M, N] -> [M]
// ---------------------------------------------------------------
template<typename T, int BLOCK = 256>
__global__ void row_reduce_sum_kernel(T* out, const T* in, int M, int N) {
    int row = blockIdx.x;
    if (row >= M) return;
    const T* row_ptr = in + row * N;
    T acc = T(0);
    for (int j = threadIdx.x; j < N; j += BLOCK) acc += row_ptr[j];
    acc = block_reduce_sum<T, BLOCK>(acc);
    if (threadIdx.x == 0) out[row] = acc;
}

template<typename T, int BLOCK = 256>
__global__ void row_reduce_max_kernel(T* out, int* argmax, const T* in, int M, int N) {
    int row = blockIdx.x;
    if (row >= M) return;
    const T* row_ptr = in + row * N;
    T   best_val = T(-1e30f);
    int best_idx = 0;
    for (int j = threadIdx.x; j < N; j += BLOCK) {
        if (row_ptr[j] > best_val) { best_val = row_ptr[j]; best_idx = j; }
    }
    // warp reduce max
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        T   v = __shfl_down_sync(0xffffffff, best_val, off);
        int i = __shfl_down_sync(0xffffffff, best_idx, off);
        if (v > best_val) { best_val = v; best_idx = i; }
    }
    __shared__ T   smem_v[BLOCK / 32];
    __shared__ int smem_i[BLOCK / 32];
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    if (lane == 0) { smem_v[warp] = best_val; smem_i[warp] = best_idx; }
    __syncthreads();
    if (warp == 0) {
        best_val = (threadIdx.x < BLOCK / 32) ? smem_v[lane] : T(-1e30f);
        best_idx = (threadIdx.x < BLOCK / 32) ? smem_i[lane] : 0;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            T   v = __shfl_down_sync(0xffffffff, best_val, off);
            int i = __shfl_down_sync(0xffffffff, best_idx, off);
            if (v > best_val) { best_val = v; best_idx = i; }
        }
        if (threadIdx.x == 0) {
            if (out)    out[row]    = best_val;
            if (argmax) argmax[row] = best_idx;
        }
    }
}

// ---------------------------------------------------------------
// Column-wise reduction: [M, N] -> [N]
// ---------------------------------------------------------------
template<typename T>
__global__ void col_reduce_sum_kernel(T* out, const T* in, int M, int N) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= N) return;
    T acc = T(0);
    for (int row = 0; row < M; ++row) acc += in[row * N + col];
    out[col] = acc;
}

// ---------------------------------------------------------------
// Softmax (numerically stable) - operates on last dimension
// Shape: [batch, seq_len, d] -> each row of size d
// ---------------------------------------------------------------
template<typename T, int BLOCK = 256>
__global__ void softmax_kernel(T* out, const T* in, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const T* x = in  + row * cols;
    T*       y = out + row * cols;

    // Step 1: find max
    T mx = T(-1e30f);
    for (int j = threadIdx.x; j < cols; j += BLOCK)
        mx = max(mx, x[j]);
    mx = block_reduce_max<T, BLOCK>(mx);
    mx = __shfl_sync(0xffffffff, mx, 0);

    // Step 2: exp(x - max) and sum
    T sum = T(0);
    for (int j = threadIdx.x; j < cols; j += BLOCK) {
        T v = expf(static_cast<float>(x[j]) - static_cast<float>(mx));
        y[j] = v;
        sum += v;
    }
    sum = block_reduce_sum<T, BLOCK>(sum);
    sum = __shfl_sync(0xffffffff, sum, 0);

    // Step 3: normalize
    for (int j = threadIdx.x; j < cols; j += BLOCK)
        y[j] = y[j] / sum;
}

// ---------------------------------------------------------------
// Log-softmax
// ---------------------------------------------------------------
template<typename T, int BLOCK = 256>
__global__ void log_softmax_kernel(T* out, const T* in, int rows, int cols) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const T* x = in  + row * cols;
    T*       y = out + row * cols;

    T mx = T(-1e30f);
    for (int j = threadIdx.x; j < cols; j += BLOCK) mx = max(mx, x[j]);
    mx = block_reduce_max<T, BLOCK>(mx);
    mx = __shfl_sync(0xffffffff, mx, 0);

    T sum = T(0);
    for (int j = threadIdx.x; j < cols; j += BLOCK)
        sum += expf(static_cast<float>(x[j]) - static_cast<float>(mx));
    sum = block_reduce_sum<T, BLOCK>(sum);
    sum = __shfl_sync(0xffffffff, sum, 0);
    T log_sum = logf(sum);

    for (int j = threadIdx.x; j < cols; j += BLOCK)
        y[j] = static_cast<T>(static_cast<float>(x[j]) - static_cast<float>(mx) - log_sum);
}

// ---------------------------------------------------------------
// Layer normalization:  out = (x - mean) / sqrt(var + eps) * gamma + beta
// ---------------------------------------------------------------
template<typename T, int BLOCK = 256>
__global__ void layernorm_fwd_kernel(
    T* out, const T* in, const T* gamma, const T* beta,
    int rows, int cols, float eps)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    const T* x = in  + row * cols;
    T*       y = out + row * cols;

    // Compute mean
    float mean = 0.f;
    for (int j = threadIdx.x; j < cols; j += BLOCK)
        mean += static_cast<float>(x[j]);
    mean = block_reduce_sum<float, BLOCK>(mean);
    mean = __shfl_sync(0xffffffff, mean, 0);
    mean /= static_cast<float>(cols);

    // Compute variance
    float var = 0.f;
    for (int j = threadIdx.x; j < cols; j += BLOCK) {
        float d = static_cast<float>(x[j]) - mean;
        var += d * d;
    }
    var = block_reduce_sum<float, BLOCK>(var);
    var = __shfl_sync(0xffffffff, var, 0);
    var = var / static_cast<float>(cols);
    float inv_std = rsqrtf(var + eps);

    for (int j = threadIdx.x; j < cols; j += BLOCK) {
        float norm = (static_cast<float>(x[j]) - mean) * inv_std;
        y[j] = static_cast<T>(norm * static_cast<float>(gamma[j]) + static_cast<float>(beta[j]));
    }
}

// ---------------------------------------------------------------
// Batch normalization (inference mode)
// ---------------------------------------------------------------
template<typename T>
__global__ void batchnorm_inf_kernel(
    T* out, const T* in,
    const T* gamma, const T* beta,
    const T* running_mean, const T* running_var,
    int N, int C, int HW, float eps)
{
    int c   = blockIdx.x;
    int idx = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= C || idx >= N * HW) return;

    float mean = static_cast<float>(running_mean[c]);
    float var  = static_cast<float>(running_var[c]);
    float inv  = rsqrtf(var + eps);
    float g    = static_cast<float>(gamma[c]);
    float b    = static_cast<float>(beta[c]);

    int n = idx / HW, hw = idx % HW;
    int linear = (n * C + c) * HW + hw;
    float x = static_cast<float>(in[linear]);
    out[linear] = static_cast<T>((x - mean) * inv * g + b);
}

} // namespace kernels
} // namespace titancore
