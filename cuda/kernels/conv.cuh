#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace titancore {
namespace kernels {

// ---------------------------------------------------------------
// Direct Conv2D (naive reference)
// Input:  [N, C_in, H, W]
// Weight: [C_out, C_in, KH, KW]
// Output: [N, C_out, OH, OW]
// ---------------------------------------------------------------
__global__ void conv2d_direct_kernel(
    float* __restrict__ output,
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int N, int C_in, int H, int W,
    int C_out, int KH, int KW,
    int OH, int OW,
    int stride_h, int stride_w,
    int pad_h,    int pad_w,
    int dil_h,    int dil_w,
    int groups)
{
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int nc = blockIdx.z;

    if (ow >= OW || oh >= OH) return;
    int n   = nc / C_out;
    int co  = nc % C_out;
    int g   = co / (C_out / groups);
    int c_per_group = C_in / groups;
    int co_in_g     = co % (C_out / groups);

    float acc = (bias != nullptr) ? bias[co] : 0.f;

    for (int ci = 0; ci < c_per_group; ++ci) {
        int ci_global = g * c_per_group + ci;
        for (int kh = 0; kh < KH; ++kh) {
            for (int kw = 0; kw < KW; ++kw) {
                int ih = oh * stride_h - pad_h + kh * dil_h;
                int iw = ow * stride_w - pad_w + kw * dil_w;
                if (ih < 0 || ih >= H || iw < 0 || iw >= W) continue;
                float in_val = input[((n * C_in + ci_global) * H + ih) * W + iw];
                float w_val  = weight[((co * c_per_group + ci) * KH + kh) * KW + kw];
                acc += in_val * w_val;
            }
        }
    }
    output[((n * C_out + co) * OH + oh) * OW + ow] = acc;
}

// ---------------------------------------------------------------
// Optimized Conv2D with shared memory tiling
// Block: processes TILE_OH x TILE_OW output pixels per block
// ---------------------------------------------------------------
template<int TILE_OH = 4, int TILE_OW = 8>
__global__ void conv2d_shared_kernel(
    float* __restrict__ output,
    const float* __restrict__ input,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    int N, int C_in, int H, int W,
    int C_out, int KH, int KW,
    int OH, int OW,
    int stride_h, int stride_w,
    int pad_h,    int pad_w)
{
    // Shared input tile
    extern __shared__ float sdata[];
    float* sinput  = sdata;
    float* sweight = sinput + (TILE_OH * stride_h + KH - 1) * (TILE_OW * stride_w + KW - 1);

    int n  = blockIdx.z / C_out;
    int co = blockIdx.z % C_out;
    int ow_base = blockIdx.x * TILE_OW;
    int oh_base = blockIdx.y * TILE_OH;

    float acc[TILE_OH][TILE_OW] = {};

    int IH_tile = TILE_OH * stride_h + KH - 1;
    int IW_tile = TILE_OW * stride_w + KW - 1;

    if (bias) {
        for (int th = 0; th < TILE_OH; ++th)
            for (int tw = 0; tw < TILE_OW; ++tw)
                acc[th][tw] = bias[co];
    }

    for (int ci = 0; ci < C_in; ++ci) {
        // Load input patch into shared memory
        int tid = threadIdx.y * blockDim.x + threadIdx.x;
        for (int i = tid; i < IH_tile * IW_tile; i += blockDim.x * blockDim.y) {
            int ih_local = i / IW_tile, iw_local = i % IW_tile;
            int ih = oh_base * stride_h - pad_h + ih_local;
            int iw = ow_base * stride_w - pad_w + iw_local;
            sinput[i] = (ih >= 0 && ih < H && iw >= 0 && iw < W)
                        ? input[(n * C_in + ci) * H * W + ih * W + iw] : 0.f;
        }
        // Load weight for this (co, ci)
        for (int i = tid; i < KH * KW; i += blockDim.x * blockDim.y)
            sweight[i] = weight[(co * C_in + ci) * KH * KW + i];
        __syncthreads();

        // Compute convolution for output tile
        for (int th = threadIdx.y; th < TILE_OH; th += blockDim.y) {
            for (int tw = threadIdx.x; tw < TILE_OW; tw += blockDim.x) {
                float s = 0.f;
                for (int kh = 0; kh < KH; ++kh)
                    for (int kw = 0; kw < KW; ++kw)
                        s += sinput[(th * stride_h + kh) * IW_tile + tw * stride_w + kw]
                           * sweight[kh * KW + kw];
                acc[th][tw] += s;
            }
        }
        __syncthreads();
    }

    // Write output
    for (int th = threadIdx.y; th < TILE_OH; th += blockDim.y) {
        for (int tw = threadIdx.x; tw < TILE_OW; tw += blockDim.x) {
            int oh = oh_base + th, ow = ow_base + tw;
            if (oh < OH && ow < OW)
                output[((n * C_out + co) * OH + oh) * OW + ow] = acc[th][tw];
        }
    }
}

// ---------------------------------------------------------------
// Im2Col transformation: input -> column matrix for GEMM-based conv
// Input:  [N, C, H, W]
// Col:    [N*OH*OW, C*KH*KW]
// ---------------------------------------------------------------
__global__ void im2col_kernel(
    float* col,
    const float* input,
    int N, int C, int H, int W,
    int KH, int KW,
    int OH, int OW,
    int stride_h, int stride_w,
    int pad_h,    int pad_w,
    int dil_h,    int dil_w)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * OH * OW * C * KH * KW;
    if (idx >= total) return;

    int kw_idx = idx % KW; idx /= KW;
    int kh_idx = idx % KH; idx /= KH;
    int c_idx  = idx % C;  idx /= C;
    int ow_idx = idx % OW; idx /= OW;
    int oh_idx = idx % OH;
    int n_idx  = idx / OH;

    int ih = oh_idx * stride_h - pad_h + kh_idx * dil_h;
    int iw = ow_idx * stride_w - pad_w + kw_idx * dil_w;

    float val = 0.f;
    if (ih >= 0 && ih < H && iw >= 0 && iw < W)
        val = input[((n_idx * C + c_idx) * H + ih) * W + iw];

    // col shape: [N*OH*OW, C*KH*KW]
    int col_row = (n_idx * OH + oh_idx) * OW + ow_idx;
    int col_col = (c_idx * KH + kh_idx) * KW + kw_idx;
    col[col_row * (C * KH * KW) + col_col] = val;
}

// ---------------------------------------------------------------
// Depthwise Conv2D
// Input:  [N, C, H, W]
// Weight: [C, 1, KH, KW]
// Output: [N, C, OH, OW]
// ---------------------------------------------------------------
__global__ void depthwise_conv2d_kernel(
    float* output,
    const float* input,
    const float* weight,
    const float* bias,
    int N, int C, int H, int W,
    int KH, int KW,
    int OH, int OW,
    int stride_h, int stride_w,
    int pad_h, int pad_w)
{
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int nc = blockIdx.z;
    if (ow >= OW || oh >= OH) return;

    int n = nc / C, c = nc % C;
    float acc = bias ? bias[c] : 0.f;

    for (int kh = 0; kh < KH; ++kh)
        for (int kw = 0; kw < KW; ++kw) {
            int ih = oh * stride_h - pad_h + kh;
            int iw = ow * stride_w - pad_w + kw;
            if (ih >= 0 && ih < H && iw >= 0 && iw < W)
                acc += input[((n * C + c) * H + ih) * W + iw]
                     * weight[(c * KH + kh) * KW + kw];
        }
    output[((n * C + c) * OH + oh) * OW + ow] = acc;
}

// ---------------------------------------------------------------
// Maxpool2D
// ---------------------------------------------------------------
__global__ void maxpool2d_kernel(
    float* output, int* indices,
    const float* input,
    int N, int C, int H, int W,
    int OH, int OW,
    int KH, int KW,
    int stride_h, int stride_w,
    int pad_h, int pad_w)
{
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int nc = blockIdx.z;
    if (ow >= OW || oh >= OH) return;

    int n = nc / C, c = nc % C;
    float best = -1e30f;
    int   best_idx = -1;

    for (int kh = 0; kh < KH; ++kh)
        for (int kw = 0; kw < KW; ++kw) {
            int ih = oh * stride_h - pad_h + kh;
            int iw = ow * stride_w - pad_w + kw;
            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                float v = input[((n * C + c) * H + ih) * W + iw];
                if (v > best) { best = v; best_idx = ih * W + iw; }
            }
        }
    output[((n * C + c) * OH + oh) * OW + ow]  = best;
    if (indices) indices[((n * C + c) * OH + oh) * OW + ow] = best_idx;
}

// ---------------------------------------------------------------
// AvgPool2D
// ---------------------------------------------------------------
__global__ void avgpool2d_kernel(
    float* output,
    const float* input,
    int N, int C, int H, int W,
    int OH, int OW,
    int KH, int KW,
    int stride_h, int stride_w,
    int pad_h, int pad_w,
    bool count_include_pad)
{
    int ow = blockIdx.x * blockDim.x + threadIdx.x;
    int oh = blockIdx.y * blockDim.y + threadIdx.y;
    int nc = blockIdx.z;
    if (ow >= OW || oh >= OH) return;

    int n = nc / C, c = nc % C;
    float acc = 0.f;
    int   cnt = 0;

    for (int kh = 0; kh < KH; ++kh)
        for (int kw = 0; kw < KW; ++kw) {
            int ih = oh * stride_h - pad_h + kh;
            int iw = ow * stride_w - pad_w + kw;
            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                acc += input[((n * C + c) * H + ih) * W + iw];
                ++cnt;
            } else if (count_include_pad) ++cnt;
        }
    float denom = count_include_pad ? (float)(KH * KW) : (float)cnt;
    output[((n * C + c) * OH + oh) * OW + ow] = acc / (denom + 1e-6f);
}

// ---------------------------------------------------------------
// Conv2D launch helper
// ---------------------------------------------------------------
inline void launch_conv2d(
    float* output, const float* input, const float* weight, const float* bias,
    int N, int C_in, int H, int W,
    int C_out, int KH, int KW,
    int OH, int OW,
    int stride_h = 1, int stride_w = 1,
    int pad_h = 0, int pad_w = 0,
    int dil_h = 1, int dil_w = 1,
    int groups = 1,
    cudaStream_t stream = 0)
{
    dim3 block(16, 16);
    dim3 grid((OW + 15) / 16, (OH + 15) / 16, N * C_out);
    conv2d_direct_kernel<<<grid, block, 0, stream>>>(
        output, input, weight, bias,
        N, C_in, H, W, C_out, KH, KW, OH, OW,
        stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, groups);
}

} // namespace kernels
} // namespace titancore
