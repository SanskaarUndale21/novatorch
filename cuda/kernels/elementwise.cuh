#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <curand_kernel.h>
#include <cmath>

#include "common.cuh"

namespace novatorch {
namespace kernels {

// ---------------------------------------------------------------
// Binary functors
// ---------------------------------------------------------------
struct AddOp     { __device__ float operator()(float a, float b) const { return a + b; } };
struct SubOp     { __device__ float operator()(float a, float b) const { return a - b; } };
struct MulOp     { __device__ float operator()(float a, float b) const { return a * b; } };
struct DivOp     { __device__ float operator()(float a, float b) const { return a / b; } };
struct MaxBinOp  { __device__ float operator()(float a, float b) const { return a > b ? a : b; } };
struct MinBinOp  { __device__ float operator()(float a, float b) const { return a < b ? a : b; } };
struct EqOp      { __device__ float operator()(float a, float b) const { return a == b ? 1.f : 0.f; } };
struct GtBinOp   { __device__ float operator()(float a, float b) const { return a >  b ? 1.f : 0.f; } };
struct LtBinOp   { __device__ float operator()(float a, float b) const { return a <  b ? 1.f : 0.f; } };
// grad * (x > 0)
struct MaskMulOp { __device__ float operator()(float g, float x) const { return x > 0.f ? g : 0.f; } };

struct AxpbyOp {
    float alpha, beta;
    __device__ float operator()(float a, float b) const { return alpha * a + beta * b; }
};

// ---------------------------------------------------------------
// Unary functors
// ---------------------------------------------------------------
struct NegOp        { __device__ float operator()(float x) const { return -x; } };
struct AbsOp        { __device__ float operator()(float x) const { return fabsf(x); } };
struct SqrtOp       { __device__ float operator()(float x) const { return sqrtf(x); } };
struct RsqrtOp      { __device__ float operator()(float x) const { return rsqrtf(x); } };
struct ExpOp        { __device__ float operator()(float x) const { return __expf(x); } };
struct LogOp        { __device__ float operator()(float x) const { return __logf(x); } };
struct ReciprocalOp { __device__ float operator()(float x) const { return 1.f / x; } };
struct SignOp       { __device__ float operator()(float x) const { return x > 0.f ? 1.f : (x < 0.f ? -1.f : 0.f); } };
struct SigmoidOp    { __device__ float operator()(float x) const { return 1.f / (1.f + expf(-x)); } };
struct TanhOp       { __device__ float operator()(float x) const { return tanhf(x); } };
struct ReluOp       { __device__ float operator()(float x) const { return x > 0.f ? x : 0.f; } };
struct SiluOp       { __device__ float operator()(float x) const { return x / (1.f + expf(-x)); } };

struct GeluOp {
    // tanh approximation (matches PyTorch's approximate='tanh')
    __device__ float operator()(float x) const {
        float x3 = x * x * x;
        return 0.5f * x * (1.f + tanhf(0.7978845608028654f * (x + 0.044715f * x3)));
    }
};
struct GeluGradOp {
    __device__ float operator()(float g, float x) const {
        const float k0 = 0.7978845608028654f;
        const float k1 = 0.044715f;
        float x3    = x * x * x;
        float inner = k0 * (x + k1 * x3);
        float t     = tanhf(inner);
        float dt    = (1.f - t * t) * k0 * (1.f + 3.f * k1 * x * x);
        return g * (0.5f * (1.f + t) + 0.5f * x * dt);
    }
};
struct SiluGradOp {
    __device__ float operator()(float g, float x) const {
        float s = 1.f / (1.f + expf(-x));
        return g * (s * (1.f + x * (1.f - s)));
    }
};
struct LeakyReluOp {
    float slope;
    __device__ float operator()(float x) const { return x > 0.f ? x : slope * x; }
};
struct LeakyReluGradOp {
    float slope;
    __device__ float operator()(float g, float x) const { return x > 0.f ? g : slope * g; }
};
struct PowOp {
    float e;
    __device__ float operator()(float x) const { return powf(x, e); }
};
struct ClampOp {
    float lo, hi;
    __device__ float operator()(float x) const { return x < lo ? lo : (x > hi ? hi : x); }
};
struct ClampGradOp {
    float lo, hi;
    __device__ float operator()(float g, float x) const { return (x < lo || x > hi) ? 0.f : g; }
};
struct AddScalarOp { float s; __device__ float operator()(float x) const { return x + s; } };
struct MulScalarOp { float s; __device__ float operator()(float x) const { return x * s; } };
struct RsubOp      { float s; __device__ float operator()(float x) const { return s - x; } };
struct RdivOp      { float s; __device__ float operator()(float x) const { return s / x; } };
struct GtScalarOp  { float s; __device__ float operator()(float x) const { return x >  s ? 1.f : 0.f; } };
struct LtScalarOp  { float s; __device__ float operator()(float x) const { return x <  s ? 1.f : 0.f; } };
struct GeScalarOp  { float s; __device__ float operator()(float x) const { return x >= s ? 1.f : 0.f; } };
struct LeScalarOp  { float s; __device__ float operator()(float x) const { return x <= s ? 1.f : 0.f; } };

// ---------------------------------------------------------------
// Dense (contiguous) elementwise kernels
// ---------------------------------------------------------------
template<typename Op>
__global__ void unary_kernel(float* __restrict__ out, const float* __restrict__ in,
                             int64_t n, Op op) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) out[idx] = op(in[idx]);
}

template<typename Op>
__global__ void binary_kernel(float* __restrict__ out, const float* __restrict__ a,
                              const float* __restrict__ b, int64_t n, Op op) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) out[idx] = op(a[idx], b[idx]);
}

// ---------------------------------------------------------------
// Broadcasting binary kernel: strides of 0 replicate along a dim
// ---------------------------------------------------------------
template<typename Op>
__global__ void broadcast_binary_kernel(
    float* __restrict__ out,
    const float* __restrict__ a,
    const float* __restrict__ b,
    DimArray out_shape, DimArray a_strides, DimArray b_strides,
    int ndim, int64_t n, Op op)
{
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) {
        int64_t rem = idx, ao = 0, bo = 0;
        #pragma unroll
        for (int d = kMaxDimsK - 1; d >= 0; --d) {
            if (d >= ndim) continue;
            int64_t coord = rem % out_shape[d];
            rem /= out_shape[d];
            ao += coord * a_strides[d];
            bo += coord * b_strides[d];
        }
        out[idx] = op(a[ao], b[bo]);
    }
}

// ---------------------------------------------------------------
// Strided gather: materialize an arbitrarily strided view as contiguous
// ---------------------------------------------------------------
template<typename T>
__global__ void strided_copy_kernel(
    T* __restrict__ out, const T* __restrict__ in,
    DimArray shape, DimArray in_strides, int ndim, int64_t n)
{
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) {
        int64_t rem = idx, off = 0;
        for (int d = ndim - 1; d >= 0; --d) {
            int64_t coord = rem % shape[d];
            rem /= shape[d];
            off += coord * in_strides[d];
        }
        out[idx] = in[off];
    }
}

// Scatter a contiguous buffer into a strided destination (used by copy_/slice-assign)
template<typename T>
__global__ void strided_scatter_kernel(
    T* __restrict__ out, const T* __restrict__ in,
    DimArray shape, DimArray out_strides, int ndim, int64_t n)
{
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) {
        int64_t rem = idx, off = 0;
        for (int d = ndim - 1; d >= 0; --d) {
            int64_t coord = rem % shape[d];
            rem /= shape[d];
            off += coord * out_strides[d];
        }
        out[off] = in[idx];
    }
}

// ---------------------------------------------------------------
// Type conversion
// ---------------------------------------------------------------
template<typename Src, typename Dst>
__global__ void cast_kernel(Dst* __restrict__ out, const Src* __restrict__ in, int64_t n) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) out[idx] = static_cast<Dst>(in[idx]);
}

// half/bfloat16 need explicit conversion helpers
static __global__ void cast_f32_to_f16(__half* out, const float* in, int64_t n) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) out[idx] = __float2half(in[idx]);
}
static __global__ void cast_f16_to_f32(float* out, const __half* in, int64_t n) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) out[idx] = __half2float(in[idx]);
}
static __global__ void cast_f32_to_bf16(__nv_bfloat16* out, const float* in, int64_t n) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) out[idx] = __float2bfloat16(in[idx]);
}
static __global__ void cast_bf16_to_f32(float* out, const __nv_bfloat16* in, int64_t n) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) out[idx] = __bfloat162float(in[idx]);
}

// ---------------------------------------------------------------
// Fill / random
// ---------------------------------------------------------------
template<typename T>
__global__ void fill_kernel(T* __restrict__ out, T value, int64_t n) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) out[idx] = value;
}

static __global__ void uniform_random_kernel(float* __restrict__ out, int64_t n,
                                             float lo, float hi, unsigned long long seed) {
    int64_t tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, tid, 0, &state);
    for (int64_t idx = tid; idx < n; idx += stride)
        out[idx] = lo + (hi - lo) * curand_uniform(&state);
}

static __global__ void normal_random_kernel(float* __restrict__ out, int64_t n,
                                            float mean, float stddev, unsigned long long seed) {
    int64_t tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, tid, 0, &state);
    for (int64_t idx = tid; idx < n; idx += stride)
        out[idx] = mean + stddev * curand_normal(&state);
}

static __global__ void randint_kernel(int32_t* __restrict__ out, int64_t n,
                                      int64_t lo, int64_t high, unsigned long long seed) {
    int64_t tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, tid, 0, &state);
    int64_t range = high - lo;
    for (int64_t idx = tid; idx < n; idx += stride) {
        unsigned int r = curand(&state);
        out[idx] = static_cast<int32_t>(lo + (r % range));
    }
}

// ---------------------------------------------------------------
// Dropout: writes a 0/1 mask (scaled) and applies it
// ---------------------------------------------------------------
static __global__ void dropout_kernel(float* __restrict__ out, float* __restrict__ mask,
                                      const float* __restrict__ in,
                                      float p, int64_t n, unsigned long long seed) {
    int64_t tid    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    curandStatePhilox4_32_10_t state;
    curand_init(seed, tid, 0, &state);
    float scale = 1.f / (1.f - p);
    for (int64_t idx = tid; idx < n; idx += stride) {
        float keep = (curand_uniform(&state) >= p) ? scale : 0.f;
        mask[idx]  = keep;
        out[idx]   = in[idx] * keep;
    }
}

// ---------------------------------------------------------------
// where(cond, a, b) with cond as a float mask
// ---------------------------------------------------------------
static __global__ void where_kernel(float* __restrict__ out, const float* __restrict__ cond,
                                    const float* __restrict__ a, const float* __restrict__ b,
                                    int64_t n) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) out[idx] = cond[idx] != 0.f ? a[idx] : b[idx];
}

// Additive causal mask on [B*H, S, S] attention scores
static __global__ void causal_mask_kernel(float* __restrict__ scores,
                                          int64_t rows, int seq_q, int seq_k, float neg_inf) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total  = rows * seq_q * seq_k;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < total; idx += stride) {
        int k = static_cast<int>(idx % seq_k);
        int q = static_cast<int>((idx / seq_k) % seq_q);
        // allow key positions up to the query position (aligned to the end)
        if (k > q + (seq_k - seq_q)) scores[idx] = neg_inf;
    }
}

} // namespace kernels
} // namespace novatorch
