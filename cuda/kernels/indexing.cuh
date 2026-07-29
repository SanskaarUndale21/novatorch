#pragma once
#include <cuda_runtime.h>
#include "common.cuh"

namespace novatorch {
namespace kernels {

// ---------------------------------------------------------------
// Embedding / row gather:  out[i, :] = table[idx[i], :]
// ---------------------------------------------------------------
static __global__ void embedding_forward_kernel(float* __restrict__ out,
                                                const float* __restrict__ table,
                                                const int32_t* __restrict__ idx,
                                                int64_t rows, int64_t dim, int64_t num_rows) {
    int64_t i      = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total  = rows * dim;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; i < total; i += stride) {
        int64_t r = i / dim, c = i % dim;
        int32_t t = idx[r];
        out[i] = (t >= 0 && t < num_rows) ? table[static_cast<int64_t>(t) * dim + c] : 0.f;
    }
}

static __global__ void embedding_backward_kernel(float* __restrict__ grad_table,
                                                 const float* __restrict__ grad_out,
                                                 const int32_t* __restrict__ idx,
                                                 int64_t rows, int64_t dim, int64_t num_rows,
                                                 int padding_idx) {
    int64_t i      = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total  = rows * dim;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; i < total; i += stride) {
        int64_t r = i / dim, c = i % dim;
        int32_t t = idx[r];
        if (t < 0 || t >= num_rows || t == padding_idx) continue;
        atomicAdd(&grad_table[static_cast<int64_t>(t) * dim + c], grad_out[i]);
    }
}

// ---------------------------------------------------------------
// index_select along an arbitrary dim.
// The tensor is viewed as [outer, D, inner]; output is [outer, L, inner].
// ---------------------------------------------------------------
static __global__ void index_select_kernel(float* __restrict__ out,
                                           const float* __restrict__ in,
                                           const int32_t* __restrict__ index,
                                           int64_t outer, int64_t D, int64_t inner, int64_t L) {
    int64_t i      = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total  = outer * L * inner;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; i < total; i += stride) {
        int64_t c = i % inner;
        int64_t l = (i / inner) % L;
        int64_t o = i / (inner * L);
        int32_t d = index[l];
        out[i] = (d >= 0 && d < D) ? in[(o * D + d) * inner + c] : 0.f;
    }
}

static __global__ void index_select_backward_kernel(float* __restrict__ grad_in,
                                                    const float* __restrict__ grad_out,
                                                    const int32_t* __restrict__ index,
                                                    int64_t outer, int64_t D, int64_t inner, int64_t L) {
    int64_t i      = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total  = outer * L * inner;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; i < total; i += stride) {
        int64_t c = i % inner;
        int64_t l = (i / inner) % L;
        int64_t o = i / (inner * L);
        int32_t d = index[l];
        if (d < 0 || d >= D) continue;
        atomicAdd(&grad_in[(o * D + d) * inner + c], grad_out[i]);
    }
}

// ---------------------------------------------------------------
// One-hot encoding of int32 class ids
// ---------------------------------------------------------------
static __global__ void one_hot_kernel(float* __restrict__ out,
                                      const int32_t* __restrict__ idx,
                                      int64_t rows, int64_t classes) {
    int64_t i      = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total  = rows * classes;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; i < total; i += stride) {
        int64_t r = i / classes, c = i % classes;
        out[i] = (idx[r] == static_cast<int32_t>(c)) ? 1.f : 0.f;
    }
}

} // namespace kernels
} // namespace novatorch
