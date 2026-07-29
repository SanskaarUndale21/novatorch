#pragma once
#include <cuda_runtime.h>
#include "common.cuh"

namespace novatorch {
namespace kernels {

// ---------------------------------------------------------------
// SGD (optionally with momentum / Nesterov / decoupled weight decay)
// ---------------------------------------------------------------
static __global__ void sgd_step_kernel(float* __restrict__ param,
                                       const float* __restrict__ grad,
                                       float* __restrict__ momentum_buf,
                                       float lr, float momentum, float dampening,
                                       float weight_decay, bool nesterov,
                                       bool first_step, int64_t n) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) {
        float g = grad[idx];
        float p = param[idx];
        if (weight_decay != 0.f) g += weight_decay * p;
        if (momentum != 0.f) {
            float buf = first_step ? g : momentum_buf[idx] * momentum + (1.f - dampening) * g;
            momentum_buf[idx] = buf;
            g = nesterov ? g + momentum * buf : buf;
        }
        param[idx] = p - lr * g;
    }
}

// ---------------------------------------------------------------
// Adam / AdamW.  decoupled == true gives AdamW semantics.
// bias_correction1 = 1 - beta1^t, bias_correction2 = 1 - beta2^t
// ---------------------------------------------------------------
static __global__ void adam_step_kernel(float* __restrict__ param,
                                        const float* __restrict__ grad,
                                        float* __restrict__ exp_avg,
                                        float* __restrict__ exp_avg_sq,
                                        float lr, float beta1, float beta2, float eps,
                                        float weight_decay, bool decoupled,
                                        float bias_correction1, float bias_correction2,
                                        bool amsgrad, float* __restrict__ max_exp_avg_sq,
                                        int64_t n) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) {
        float p = param[idx];
        float g = grad[idx];

        if (weight_decay != 0.f) {
            if (decoupled) p -= lr * weight_decay * p;
            else           g += weight_decay * p;
        }

        float m = exp_avg[idx]    = beta1 * exp_avg[idx]    + (1.f - beta1) * g;
        float v = exp_avg_sq[idx] = beta2 * exp_avg_sq[idx] + (1.f - beta2) * g * g;

        if (amsgrad) {
            float vmax = fmaxf(max_exp_avg_sq[idx], v);
            max_exp_avg_sq[idx] = vmax;
            v = vmax;
        }

        float m_hat = m / bias_correction1;
        float v_hat = v / bias_correction2;
        param[idx]  = p - lr * m_hat / (sqrtf(v_hat) + eps);
    }
}

// ---------------------------------------------------------------
// RMSprop
// ---------------------------------------------------------------
static __global__ void rmsprop_step_kernel(float* __restrict__ param,
                                           const float* __restrict__ grad,
                                           float* __restrict__ square_avg,
                                           float lr, float alpha, float eps,
                                           float weight_decay, int64_t n) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) {
        float p = param[idx];
        float g = grad[idx];
        if (weight_decay != 0.f) g += weight_decay * p;
        float s = square_avg[idx] = alpha * square_avg[idx] + (1.f - alpha) * g * g;
        param[idx] = p - lr * g / (sqrtf(s) + eps);
    }
}

// ---------------------------------------------------------------
// Gradient clipping helpers
// ---------------------------------------------------------------
static __global__ void sum_of_squares_kernel(float* __restrict__ acc,
                                             const float* __restrict__ x, int64_t n) {
    __shared__ float smem[kBlockSize / kWarpSize];
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float local = 0.f;
    for (; idx < n; idx += stride) local += x[idx] * x[idx];
    local = block_reduce_sum(local, smem);
    if (threadIdx.x == 0) atomicAdd(acc, local);
}

static __global__ void scale_kernel(float* __restrict__ x, float scale, int64_t n) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) x[idx] *= scale;
}

} // namespace kernels
} // namespace novatorch
