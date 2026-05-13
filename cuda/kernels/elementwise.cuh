#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <curand_kernel.h>

namespace novatorch {
namespace kernels {

// ---------------------------------------------------------------
// Grid/block sizing utilities
// ---------------------------------------------------------------
constexpr int kBlockSize = 256;
constexpr int kMaxGrid   = 65535;

inline int grid1d(int64_t n) {
    return static_cast<int>(std::min<int64_t>((n + kBlockSize - 1) / kBlockSize, kMaxGrid));
}

// ---------------------------------------------------------------
// Vectorized load/store helpers (128-bit loads for alignment)
// ---------------------------------------------------------------
template<typename T> struct Vec4 { T x, y, z, w; };

// ---------------------------------------------------------------
// Generic elementwise binary kernel
// ---------------------------------------------------------------
template<typename T, typename Op>
__global__ void elementwise_binary_kernel(
    T* __restrict__ out,
    const T* __restrict__ a,
    const T* __restrict__ b,
    int64_t n,
    Op op)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) {
        out[idx] = op(a[idx], b[idx]);
    }
}

// Generic elementwise unary kernel
template<typename T, typename Op>
__global__ void elementwise_unary_kernel(
    T* __restrict__ out,
    const T* __restrict__ in,
    int64_t n,
    Op op)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) {
        out[idx] = op(in[idx]);
    }
}

// Scalar broadcast version
template<typename T, typename Op>
__global__ void elementwise_scalar_kernel(
    T* __restrict__ out,
    const T* __restrict__ a,
    T scalar,
    int64_t n,
    Op op)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) {
        out[idx] = op(a[idx], scalar);
    }
}

// ---------------------------------------------------------------
// Operation functors (device-callable)
// ---------------------------------------------------------------
struct AddOp {
    template<typename T> __device__ T operator()(T a, T b) const { return a + b; }
};
struct SubOp {
    template<typename T> __device__ T operator()(T a, T b) const { return a - b; }
};
struct MulOp {
    template<typename T> __device__ T operator()(T a, T b) const { return a * b; }
};
struct DivOp {
    template<typename T> __device__ T operator()(T a, T b) const { return a / b; }
};
struct MaxBinOp {
    template<typename T> __device__ T operator()(T a, T b) const { return a > b ? a : b; }
};
struct MinBinOp {
    template<typename T> __device__ T operator()(T a, T b) const { return a < b ? a : b; }
};
struct NegOp {
    template<typename T> __device__ T operator()(T a) const { return -a; }
};
struct AbsOp {
    template<typename T> __device__ T operator()(T a) const { return a < T(0) ? -a : a; }
};
struct SqrtOp {
    __device__ float  operator()(float x)  const { return ::sqrtf(x); }
    __device__ double operator()(double x) const { return ::sqrt(x); }
    __device__ __half operator()(__half x) const { return hsqrt(x); }
};
struct ExpOp {
    __device__ float  operator()(float x)  const { return ::expf(x); }
    __device__ double operator()(double x) const { return ::exp(x); }
    __device__ __half operator()(__half x) const { return hexp(x); }
};
struct LogOp {
    __device__ float  operator()(float x)  const { return ::logf(x); }
    __device__ double operator()(double x) const { return ::log(x); }
    __device__ __half operator()(__half x) const { return hlog(x); }
};
struct SigmoidOp {
    __device__ float  operator()(float x)  const { return 1.f / (1.f + expf(-x)); }
    __device__ __half operator()(__half x) const {
        return __hdiv(__float2half(1.f),
                      __hadd(__float2half(1.f), hexp(__hneg(x))));
    }
};
struct TanhOp {
    __device__ float  operator()(float x)  const { return tanhf(x); }
    __device__ __half operator()(__half x) const { return __float2half(tanhf(__half2float(x))); }
};
struct ReluOp {
    __device__ float  operator()(float x)  const { return x > 0.f ? x : 0.f; }
    __device__ __half operator()(__half x) const { return __hgt(x, __float2half(0.f)) ? x : __float2half(0.f); }
};
struct GeluOp {
    __device__ float operator()(float x) const {
        return 0.5f * x * (1.f + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
    }
    __device__ __half operator()(__half x) const { return __float2half((*this)(__half2float(x))); }
};
struct SiluOp {
    __device__ float operator()(float x) const { return x / (1.f + expf(-x)); }
    __device__ __half operator()(__half x) const { return __float2half((*this)(__half2float(x))); }
};
struct LeakyReluOp {
    float negative_slope;
    __device__ float  operator()(float x)  const { return x > 0.f ? x : negative_slope * x; }
    __device__ __half operator()(__half x) const { return __float2half((*this)(__half2float(x))); }
};
struct PowOp {
    float exp;
    __device__ float  operator()(float x)  const { return powf(x, exp); }
    __device__ __half operator()(__half x) const { return __float2half(powf(__half2float(x), exp)); }
};
struct ClampOp {
    float lo, hi;
    __device__ float operator()(float x) const { return x < lo ? lo : (x > hi ? hi : x); }
    __device__ __half operator()(__half x) const {
        float v = __half2float(x);
        return __float2half(v < lo ? lo : (v > hi ? hi : v));
    }
};
struct FillOp {
    float val;
    __device__ float  operator()(float, float)   const { return val; }
    __device__ __half operator()(__half, __half) const { return __float2half(val); }
};

// ---------------------------------------------------------------
// Fused multiply-add:  out = a * b + c
// ---------------------------------------------------------------
template<typename T>
__global__ void fma_kernel(T* out, const T* a, const T* b, const T* c, int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) {
        out[idx] = a[idx] * b[idx] + c[idx];
    }
}

// ---------------------------------------------------------------
// Fused  out[i] = alpha * a[i] + beta * b[i]
// ---------------------------------------------------------------
template<typename T>
__global__ void axpby_kernel(T* out, const T* a, const T* b, float alpha, float beta, int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) {
        out[idx] = static_cast<T>(alpha) * a[idx] + static_cast<T>(beta) * b[idx];
    }
}

// ---------------------------------------------------------------
// Broadcasting binary: handles dim-wise broadcast via stride tricks
// ---------------------------------------------------------------
static __global__ void broadcast_add_kernel(
    float* out,
    const float* a, const float* b,
    const int64_t* a_strides, const int64_t* b_strides,
    const int64_t* out_shape,
    int ndim, int64_t numel)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;

    int64_t remaining = idx;
    int64_t a_idx = 0, b_idx = 0;
    for (int d = ndim - 1; d >= 0; --d) {
        int64_t coord = remaining % out_shape[d];
        remaining /= out_shape[d];
        a_idx += (a_strides[d] > 0 ? coord : 0) * (a_strides[d] > 0 ? a_strides[d] : 0);
        b_idx += (b_strides[d] > 0 ? coord : 0) * (b_strides[d] > 0 ? b_strides[d] : 0);
    }
    out[idx] = a[a_idx] + b[b_idx];
}

// ---------------------------------------------------------------
// Type-cast kernel
// ---------------------------------------------------------------
template<typename Src, typename Dst>
__global__ void cast_kernel(Dst* out, const Src* in, int64_t n) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) {
        out[idx] = static_cast<Dst>(in[idx]);
    }
}

// ---------------------------------------------------------------
// Random fill kernels
// ---------------------------------------------------------------
static __global__ void uniform_random_kernel(float* out, int64_t n, unsigned long long seed) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    curandState state;
    curand_init(seed, idx, 0, &state);
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) {
        out[idx] = curand_uniform(&state);
        curand_init(seed, idx, 0, &state);
    }
}

static __global__ void normal_random_kernel(float* out, int64_t n, float mean, float std,
                                      unsigned long long seed) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    curandState state;
    curand_init(seed, idx, 0, &state);
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) {
        out[idx] = curand_normal(&state) * std + mean;
        curand_init(seed, idx, 0, &state);
    }
}

// ---------------------------------------------------------------
// Dropout kernel
// ---------------------------------------------------------------
static __global__ void dropout_kernel(float* out, const float* in, float* mask,
                                 float p, int64_t n, unsigned long long seed) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    curandState state;
    curand_init(seed, idx, 0, &state);
    float inv = 1.f / (1.f - p);
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < n; idx += stride) {
        float r = curand_uniform(&state);
        mask[idx] = (r > p) ? 1.f : 0.f;
        out[idx]  = in[idx] * mask[idx] * inv;
        curand_init(seed, idx, 0, &state);
    }
}

} // namespace kernels
} // namespace novatorch
