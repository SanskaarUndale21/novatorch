#pragma once
#include <cuda_runtime.h>
#include <cfloat>
#include "common.cuh"

namespace novatorch {
namespace kernels {

// ---------------------------------------------------------------
// Full reduction (two stage: one partial per block, then one block)
// ---------------------------------------------------------------
static __global__ void reduce_sum_partial(float* __restrict__ partial,
                                          const float* __restrict__ in, int64_t n) {
    __shared__ float smem[kBlockSize / kWarpSize];
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float acc = 0.f;
    for (; idx < n; idx += stride) acc += in[idx];
    acc = block_reduce_sum(acc, smem);
    if (threadIdx.x == 0) partial[blockIdx.x] = acc;
}

static __global__ void reduce_max_partial(float* __restrict__ partial,
                                          const float* __restrict__ in, int64_t n) {
    __shared__ float smem[kBlockSize / kWarpSize];
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float acc = -FLT_MAX;
    for (; idx < n; idx += stride) acc = fmaxf(acc, in[idx]);
    acc = block_reduce_max(acc, smem, -FLT_MAX);
    if (threadIdx.x == 0) partial[blockIdx.x] = acc;
}

// min via max of negated values
static __global__ void reduce_min_partial(float* __restrict__ partial,
                                          const float* __restrict__ in, int64_t n) {
    __shared__ float smem[kBlockSize / kWarpSize];
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float acc = -FLT_MAX;
    for (; idx < n; idx += stride) acc = fmaxf(acc, -in[idx]);
    acc = block_reduce_max(acc, smem, -FLT_MAX);
    if (threadIdx.x == 0) partial[blockIdx.x] = -acc;
}

static __global__ void reduce_prod_partial(float* __restrict__ partial,
                                           const float* __restrict__ in, int64_t n) {
    __shared__ float smem[kBlockSize];
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float acc = 1.f;
    for (; idx < n; idx += stride) acc *= in[idx];
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) smem[threadIdx.x] *= smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) partial[blockIdx.x] = smem[0];
}

// ---------------------------------------------------------------
// Dim reduction: input viewed as [outer, D, inner], output [outer, inner]
// ---------------------------------------------------------------
static __global__ void reduce_dim_sum(float* __restrict__ out, const float* __restrict__ in,
                                      int64_t outer, int64_t D, int64_t inner) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total  = outer * inner;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < total; idx += stride) {
        int64_t o = idx / inner, i = idx % inner;
        const float* base = in + o * D * inner + i;
        float acc = 0.f;
        for (int64_t d = 0; d < D; ++d) acc += base[d * inner];
        out[idx] = acc;
    }
}

// One block per output element: better when D is large and inner is small
static __global__ void reduce_dim_sum_block(float* __restrict__ out, const float* __restrict__ in,
                                            int64_t D, int64_t inner) {
    __shared__ float smem[kBlockSize / kWarpSize];
    int64_t idx = blockIdx.x;
    int64_t o = idx / inner, i = idx % inner;
    const float* base = in + o * D * inner + i;
    float acc = 0.f;
    for (int64_t d = threadIdx.x; d < D; d += blockDim.x) acc += base[d * inner];
    acc = block_reduce_sum(acc, smem);
    if (threadIdx.x == 0) out[idx] = acc;
}

// max/min with optional index output (argmax/argmin)
static __global__ void reduce_dim_max(float* __restrict__ out, int32_t* __restrict__ out_idx,
                                      const float* __restrict__ in,
                                      int64_t outer, int64_t D, int64_t inner, bool is_min) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total  = outer * inner;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < total; idx += stride) {
        int64_t o = idx / inner, i = idx % inner;
        const float* base = in + o * D * inner + i;
        float best = is_min ? FLT_MAX : -FLT_MAX;
        int32_t best_i = 0;
        for (int64_t d = 0; d < D; ++d) {
            float v = base[d * inner];
            bool better = is_min ? (v < best) : (v > best);
            if (better) { best = v; best_i = static_cast<int32_t>(d); }
        }
        if (out)     out[idx]     = best;
        if (out_idx) out_idx[idx] = best_i;
    }
}

// Backward of max/min over a dim: route the gradient to the arg position
static __global__ void reduce_dim_max_backward(float* __restrict__ grad_in,
                                               const float* __restrict__ grad_out,
                                               const int32_t* __restrict__ arg,
                                               int64_t outer, int64_t D, int64_t inner) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total  = outer * inner;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < total; idx += stride) {
        int64_t o = idx / inner, i = idx % inner;
        int32_t d = arg[idx];
        grad_in[o * D * inner + d * inner + i] = grad_out[idx];
    }
}

// Broadcast a [outer, inner] gradient back across the reduced dim
static __global__ void expand_dim_backward(float* __restrict__ grad_in,
                                           const float* __restrict__ grad_out,
                                           int64_t D, int64_t inner, int64_t total, float scale) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < total; idx += stride) {
        int64_t i = idx % inner;
        int64_t o = idx / (D * inner);
        grad_in[idx] = grad_out[o * inner + i] * scale;
    }
}

// ---------------------------------------------------------------
// Row-wise softmax / log-softmax over the last dim: input [rows, cols]
// ---------------------------------------------------------------
static __global__ void softmax_kernel(float* __restrict__ out, const float* __restrict__ in,
                                      int64_t cols, bool log_mode) {
    __shared__ float smem[kBlockSize / kWarpSize];
    __shared__ float row_max, row_sum;

    int64_t row = blockIdx.x;
    const float* x = in  + row * cols;
    float*       y = out + row * cols;

    float local_max = -FLT_MAX;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x)
        local_max = fmaxf(local_max, x[c]);
    local_max = block_reduce_max(local_max, smem, -FLT_MAX);
    if (threadIdx.x == 0) row_max = local_max;
    __syncthreads();

    float local_sum = 0.f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x)
        local_sum += expf(x[c] - row_max);
    __syncthreads();
    local_sum = block_reduce_sum(local_sum, smem);
    if (threadIdx.x == 0) row_sum = local_sum;
    __syncthreads();

    if (log_mode) {
        float log_sum = logf(row_sum);
        for (int64_t c = threadIdx.x; c < cols; c += blockDim.x)
            y[c] = (x[c] - row_max) - log_sum;
    } else {
        float inv = 1.f / row_sum;
        for (int64_t c = threadIdx.x; c < cols; c += blockDim.x)
            y[c] = expf(x[c] - row_max) * inv;
    }
}

// softmax:     grad_in = y * (grad - sum(grad * y))
// log softmax: grad_in = grad - exp(y) * sum(grad)
static __global__ void softmax_backward_kernel(float* __restrict__ grad_in,
                                               const float* __restrict__ grad_out,
                                               const float* __restrict__ y,
                                               int64_t cols, bool log_mode) {
    __shared__ float smem[kBlockSize / kWarpSize];
    __shared__ float row_dot;

    int64_t row = blockIdx.x;
    const float* g  = grad_out + row * cols;
    const float* yy = y        + row * cols;
    float*       gi = grad_in  + row * cols;

    float acc = 0.f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x)
        acc += log_mode ? g[c] : g[c] * yy[c];
    acc = block_reduce_sum(acc, smem);
    if (threadIdx.x == 0) row_dot = acc;
    __syncthreads();

    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        if (log_mode) gi[c] = g[c] - expf(yy[c]) * row_dot;
        else          gi[c] = yy[c] * (g[c] - row_dot);
    }
}

// ---------------------------------------------------------------
// Negative log likelihood over log-probabilities [rows, cols]
// ---------------------------------------------------------------
static __global__ void nll_loss_kernel(float* __restrict__ out_per_row,
                                       const float* __restrict__ log_probs,
                                       const int32_t* __restrict__ targets,
                                       int64_t rows, int64_t cols,
                                       int ignore_index, float label_smoothing) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < rows; idx += stride) {
        int32_t t = targets[idx];
        if (t == ignore_index || t < 0 || t >= cols) { out_per_row[idx] = 0.f; continue; }
        const float* lp = log_probs + idx * cols;
        float loss = -lp[t];
        if (label_smoothing > 0.f) {
            float smooth = 0.f;
            for (int64_t c = 0; c < cols; ++c) smooth -= lp[c];
            smooth /= static_cast<float>(cols);
            loss = (1.f - label_smoothing) * loss + label_smoothing * smooth;
        }
        out_per_row[idx] = loss;
    }
}

// grad_log_probs[r, c] = scale * (-(1 - ls) * [c == t] - ls / C)
static __global__ void nll_loss_backward_kernel(float* __restrict__ grad_log_probs,
                                                const float* __restrict__ grad_out,
                                                const int32_t* __restrict__ targets,
                                                int64_t rows, int64_t cols,
                                                int ignore_index, float label_smoothing,
                                                float norm) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total  = rows * cols;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float g = grad_out[0] * norm;
    for (; idx < total; idx += stride) {
        int64_t r = idx / cols, c = idx % cols;
        int32_t t = targets[r];
        if (t == ignore_index || t < 0 || t >= cols) { grad_log_probs[idx] = 0.f; continue; }
        float v = (c == t) ? -(1.f - label_smoothing) : 0.f;
        if (label_smoothing > 0.f) v -= label_smoothing / static_cast<float>(cols);
        grad_log_probs[idx] = v * g;
    }
}

// Count how many non-ignored rows contribute to the loss
static __global__ void count_valid_targets(int32_t* __restrict__ count,
                                           const int32_t* __restrict__ targets,
                                           int64_t rows, int ignore_index) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int local = 0;
    for (; idx < rows; idx += stride) local += (targets[idx] == ignore_index) ? 0 : 1;
    local = warp_reduce_sum(local);
    if ((threadIdx.x % kWarpSize) == 0 && local) atomicAdd(count, local);
}

// Accuracy helper: count matches between predicted and target class ids
static __global__ void count_correct_kernel(int32_t* __restrict__ count,
                                            const int32_t* __restrict__ pred,
                                            const int32_t* __restrict__ target,
                                            int64_t n) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int local = 0;
    for (; idx < n; idx += stride) local += (pred[idx] == target[idx]) ? 1 : 0;
    local = warp_reduce_sum(local);
    if ((threadIdx.x % kWarpSize) == 0 && local) atomicAdd(count, local);
}

} // namespace kernels
} // namespace novatorch
