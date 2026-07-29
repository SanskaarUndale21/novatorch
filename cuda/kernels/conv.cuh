#pragma once
#include <cuda_runtime.h>
#include <cfloat>
#include "common.cuh"

namespace novatorch {
namespace kernels {

// ---------------------------------------------------------------
// im2col: [N, C, H, W] -> [N, C*KH*KW, OH*OW]
// ---------------------------------------------------------------
static __global__ void im2col_kernel(float* __restrict__ col,
                                     const float* __restrict__ im,
                                     int N, int C, int H, int W,
                                     int KH, int KW, int OH, int OW,
                                     int stride_h, int stride_w,
                                     int pad_h, int pad_w,
                                     int dil_h, int dil_w) {
    const int64_t patch = static_cast<int64_t>(C) * KH * KW;
    const int64_t hw    = static_cast<int64_t>(OH) * OW;
    const int64_t total = static_cast<int64_t>(N) * patch * hw;
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (; idx < total; idx += stride) {
        int64_t o = idx % hw;
        int64_t p = (idx / hw) % patch;
        int64_t n = idx / (hw * patch);
        int ow = static_cast<int>(o % OW);
        int oh = static_cast<int>(o / OW);
        int kw = static_cast<int>(p % KW);
        int kh = static_cast<int>((p / KW) % KH);
        int c  = static_cast<int>(p / (static_cast<int64_t>(KW) * KH));

        int ih = oh * stride_h - pad_h + kh * dil_h;
        int iw = ow * stride_w - pad_w + kw * dil_w;
        float v = 0.f;
        if (ih >= 0 && ih < H && iw >= 0 && iw < W)
            v = im[(((n * C + c) * H) + ih) * W + iw];
        col[idx] = v;
    }
}

// ---------------------------------------------------------------
// col2im: scatter-add a column buffer back into image space
// ---------------------------------------------------------------
static __global__ void col2im_kernel(float* __restrict__ im,
                                     const float* __restrict__ col,
                                     int N, int C, int H, int W,
                                     int KH, int KW, int OH, int OW,
                                     int stride_h, int stride_w,
                                     int pad_h, int pad_w,
                                     int dil_h, int dil_w) {
    const int64_t patch = static_cast<int64_t>(C) * KH * KW;
    const int64_t hw    = static_cast<int64_t>(OH) * OW;
    const int64_t total = static_cast<int64_t>(N) * patch * hw;
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;

    for (; idx < total; idx += stride) {
        int64_t o = idx % hw;
        int64_t p = (idx / hw) % patch;
        int64_t n = idx / (hw * patch);
        int ow = static_cast<int>(o % OW);
        int oh = static_cast<int>(o / OW);
        int kw = static_cast<int>(p % KW);
        int kh = static_cast<int>((p / KW) % KH);
        int c  = static_cast<int>(p / (static_cast<int64_t>(KW) * KH));

        int ih = oh * stride_h - pad_h + kh * dil_h;
        int iw = ow * stride_w - pad_w + kw * dil_w;
        if (ih >= 0 && ih < H && iw >= 0 && iw < W)
            atomicAdd(&im[(((n * C + c) * H) + ih) * W + iw], col[idx]);
    }
}

// ---------------------------------------------------------------
// Max pooling 2D
// ---------------------------------------------------------------
static __global__ void maxpool2d_kernel(float* __restrict__ out, int32_t* __restrict__ argmax,
                                        const float* __restrict__ in,
                                        int N, int C, int H, int W,
                                        int KH, int KW, int OH, int OW,
                                        int stride_h, int stride_w, int pad_h, int pad_w) {
    const int64_t total = static_cast<int64_t>(N) * C * OH * OW;
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < total; idx += stride) {
        int ow = static_cast<int>(idx % OW);
        int oh = static_cast<int>((idx / OW) % OH);
        int64_t plane = idx / (static_cast<int64_t>(OH) * OW);   // n * C + c

        float best = -FLT_MAX;
        int32_t best_i = -1;
        for (int kh = 0; kh < KH; ++kh) {
            int ih = oh * stride_h - pad_h + kh;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < KW; ++kw) {
                int iw = ow * stride_w - pad_w + kw;
                if (iw < 0 || iw >= W) continue;
                float v = in[plane * H * W + ih * W + iw];
                if (v > best) { best = v; best_i = ih * W + iw; }
            }
        }
        out[idx]    = (best_i >= 0) ? best : 0.f;
        argmax[idx] = best_i;
    }
}

static __global__ void maxpool2d_backward_kernel(float* __restrict__ grad_in,
                                                 const float* __restrict__ grad_out,
                                                 const int32_t* __restrict__ argmax,
                                                 int H, int W, int OH, int OW, int64_t total) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < total; idx += stride) {
        int32_t src = argmax[idx];
        if (src < 0) continue;
        int64_t plane = idx / (static_cast<int64_t>(OH) * OW);
        atomicAdd(&grad_in[plane * H * W + src], grad_out[idx]);
    }
}

// ---------------------------------------------------------------
// Average pooling 2D (divides by the in-bounds count)
// ---------------------------------------------------------------
static __global__ void avgpool2d_kernel(float* __restrict__ out,
                                        const float* __restrict__ in,
                                        int H, int W, int KH, int KW, int OH, int OW,
                                        int stride_h, int stride_w, int pad_h, int pad_w,
                                        int64_t total) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < total; idx += stride) {
        int ow = static_cast<int>(idx % OW);
        int oh = static_cast<int>((idx / OW) % OH);
        int64_t plane = idx / (static_cast<int64_t>(OH) * OW);
        float acc = 0.f;
        int count = 0;
        for (int kh = 0; kh < KH; ++kh) {
            int ih = oh * stride_h - pad_h + kh;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < KW; ++kw) {
                int iw = ow * stride_w - pad_w + kw;
                if (iw < 0 || iw >= W) continue;
                acc += in[plane * H * W + ih * W + iw];
                ++count;
            }
        }
        out[idx] = count ? acc / count : 0.f;
    }
}

static __global__ void avgpool2d_backward_kernel(float* __restrict__ grad_in,
                                                 const float* __restrict__ grad_out,
                                                 int H, int W, int KH, int KW, int OH, int OW,
                                                 int stride_h, int stride_w,
                                                 int pad_h, int pad_w, int64_t total) {
    int64_t idx    = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (; idx < total; idx += stride) {
        int ow = static_cast<int>(idx % OW);
        int oh = static_cast<int>((idx / OW) % OH);
        int64_t plane = idx / (static_cast<int64_t>(OH) * OW);
        int count = 0;
        for (int kh = 0; kh < KH; ++kh) {
            int ih = oh * stride_h - pad_h + kh;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < KW; ++kw) {
                int iw = ow * stride_w - pad_w + kw;
                if (iw >= 0 && iw < W) ++count;
            }
        }
        if (!count) continue;
        float g = grad_out[idx] / count;
        for (int kh = 0; kh < KH; ++kh) {
            int ih = oh * stride_h - pad_h + kh;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < KW; ++kw) {
                int iw = ow * stride_w - pad_w + kw;
                if (iw < 0 || iw >= W) continue;
                atomicAdd(&grad_in[plane * H * W + ih * W + iw], g);
            }
        }
    }
}

} // namespace kernels
} // namespace novatorch
