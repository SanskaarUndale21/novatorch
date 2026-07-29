#pragma once
/*
 * FlashAttention-2 style forward kernel.
 * Reference: Dao et al., "FlashAttention-2" (2023).
 *
 *   Attention(Q, K, V) = softmax(Q K^T / sqrt(d)) V
 *
 * The N x N score matrix is never materialized in HBM: the kernel walks the
 * key/value blocks and keeps a running max (m) and sum-of-exponentials (l) per
 * query row, rescaling the accumulated output as those statistics change.
 *
 * This is a forward-only (inference) kernel. Training uses the composed
 * matmul/softmax path in ops::scaled_dot_product_attention, which is
 * differentiable.
 */
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include "common.cuh"

namespace novatorch {
namespace kernels {

// Tile sizes chosen so that shared memory stays under 48 KB for head_dim <= 64
constexpr int FA_Br      = 32;   // query rows per block
constexpr int FA_Bc      = 32;   // key/value rows per tile
constexpr int FA_THREADS = 128;
constexpr int FA_MAX_HEAD_DIM = 64;

// Q, K, V, O: [batch, heads, seq, head_dim] contiguous
// L (optional): [batch, heads, seq] log-sum-exp, useful for a future backward
static __global__ void flash_attention_fwd_kernel(
    float* __restrict__ O,
    float* __restrict__ L,
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    int heads, int seq_len, int head_dim,
    float scale, bool causal)
{
    extern __shared__ float smem[];
    float* sQ = smem;                          // [Br, d]
    float* sK = sQ + FA_Br * head_dim;         // [Bc, d]
    float* sV = sK + FA_Bc * head_dim;         // [Bc, d]
    float* sO = sV + FA_Bc * head_dim;         // [Br, d]
    float* sS = sO + FA_Br * head_dim;         // [Br, Bc]
    float* sM = sS + FA_Br * FA_Bc;            // [Br]
    float* sL = sM + FA_Br;                    // [Br]
    float* sA = sL + FA_Br;                    // [Br] rescale factor per row

    const int bh = blockIdx.x;
    const int qb = blockIdx.y;
    const int b  = bh / heads;
    const int h  = bh % heads;
    const int tid = threadIdx.x;

    const int q_start = qb * FA_Br;
    if (q_start >= seq_len) return;
    const int q_len = (FA_Br < seq_len - q_start) ? FA_Br : (seq_len - q_start);

    const int64_t stride_h = static_cast<int64_t>(seq_len) * head_dim;
    const int64_t stride_b = static_cast<int64_t>(heads) * stride_h;
    const float* Qb = Q + b * stride_b + h * stride_h;
    const float* Kb = K + b * stride_b + h * stride_h;
    const float* Vb = V + b * stride_b + h * stride_h;
    float*       Ob = O + b * stride_b + h * stride_h;
    float*       Lb = L ? (L + (static_cast<int64_t>(b) * heads + h) * seq_len) : nullptr;

    for (int i = tid; i < q_len * head_dim; i += FA_THREADS) {
        sQ[i] = Qb[static_cast<int64_t>(q_start + i / head_dim) * head_dim + (i % head_dim)];
        sO[i] = 0.f;
    }
    for (int i = tid; i < q_len; i += FA_THREADS) {
        sM[i] = -FLT_MAX;
        sL[i] = 0.f;
    }
    __syncthreads();

    const int num_kv = (seq_len + FA_Bc - 1) / FA_Bc;
    for (int kb = 0; kb < num_kv; ++kb) {
        const int k_start = kb * FA_Bc;
        const int k_len   = (FA_Bc < seq_len - k_start) ? FA_Bc : (seq_len - k_start);

        // Skip key blocks that are entirely in the future
        if (causal && k_start > q_start + q_len - 1) break;

        for (int i = tid; i < k_len * head_dim; i += FA_THREADS) {
            int64_t src = static_cast<int64_t>(k_start + i / head_dim) * head_dim + (i % head_dim);
            sK[i] = Kb[src];
            sV[i] = Vb[src];
        }
        __syncthreads();

        // S = scale * Q K^T with causal masking
        for (int i = tid; i < q_len * k_len; i += FA_THREADS) {
            int qr = i / k_len, kc = i % k_len;
            float acc = 0.f;
            for (int d = 0; d < head_dim; ++d)
                acc += sQ[qr * head_dim + d] * sK[kc * head_dim + d];
            acc *= scale;
            if (causal && (k_start + kc) > (q_start + qr)) acc = -FLT_MAX;
            sS[qr * FA_Bc + kc] = acc;
        }
        __syncthreads();

        // Online softmax statistics: one query row per thread.
        // S is overwritten in place with the exponentiated probabilities.
        for (int qr = tid; qr < q_len; qr += FA_THREADS) {
            float m_prev = sM[qr];
            float l_prev = sL[qr];

            float m_blk = -FLT_MAX;
            for (int kc = 0; kc < k_len; ++kc)
                m_blk = fmaxf(m_blk, sS[qr * FA_Bc + kc]);

            float m_new = fmaxf(m_prev, m_blk);
            if (m_new == -FLT_MAX) {                 // row is fully masked so far
                sA[qr] = 1.f;
                for (int kc = 0; kc < k_len; ++kc) sS[qr * FA_Bc + kc] = 0.f;
                continue;
            }

            float alpha   = (m_prev == -FLT_MAX) ? 0.f : __expf(m_prev - m_new);
            float row_sum = 0.f;
            for (int kc = 0; kc < k_len; ++kc) {
                float s = sS[qr * FA_Bc + kc];
                float p = (s == -FLT_MAX) ? 0.f : __expf(s - m_new);
                sS[qr * FA_Bc + kc] = p;
                row_sum += p;
            }

            sA[qr] = alpha;
            sM[qr] = m_new;
            sL[qr] = alpha * l_prev + row_sum;
        }
        __syncthreads();

        // Accumulate O += P @ V, spread across every thread (row, channel)
        for (int i = tid; i < q_len * head_dim; i += FA_THREADS) {
            int qr = i / head_dim, d = i % head_dim;
            float acc = 0.f;
            for (int kc = 0; kc < k_len; ++kc)
                acc += sS[qr * FA_Bc + kc] * sV[kc * head_dim + d];
            sO[i] = sA[qr] * sO[i] + acc;
        }
        __syncthreads();
    }

    // Normalize and write back
    for (int i = tid; i < q_len * head_dim; i += FA_THREADS) {
        int qr = i / head_dim, d = i % head_dim;
        float l = sL[qr];
        float inv = (l > 0.f) ? 1.f / l : 0.f;
        Ob[static_cast<int64_t>(q_start + qr) * head_dim + d] = sO[i] * inv;
    }
    if (Lb) {
        for (int qr = tid; qr < q_len; qr += FA_THREADS)
            Lb[q_start + qr] = (sL[qr] > 0.f) ? (__logf(sL[qr]) + sM[qr]) : -FLT_MAX;
    }
}

inline size_t flash_attention_smem(int head_dim) {
    return (static_cast<size_t>(FA_Br) * head_dim * 2      // sQ + sO
          + static_cast<size_t>(FA_Bc) * head_dim * 2      // sK + sV
          + static_cast<size_t>(FA_Br) * FA_Bc             // sS
          + 3 * FA_Br) * sizeof(float);                    // sM + sL + sA
}

// Returns false when the shape is not supported (caller should fall back)
inline bool launch_flash_attention(float* O, float* L,
                                   const float* Q, const float* K, const float* V,
                                   int batch, int heads, int seq_len, int head_dim,
                                   bool causal = false, cudaStream_t stream = 0) {
    if (head_dim > FA_MAX_HEAD_DIM || head_dim <= 0) return false;
    size_t shmem = flash_attention_smem(head_dim);
    if (shmem > 48 * 1024) return false;

    dim3 grid(batch * heads, (seq_len + FA_Br - 1) / FA_Br);
    float scale = 1.f / sqrtf(static_cast<float>(head_dim));
    flash_attention_fwd_kernel<<<grid, FA_THREADS, shmem, stream>>>(
        O, L, Q, K, V, heads, seq_len, head_dim, scale, causal);
    return true;
}

} // namespace kernels
} // namespace novatorch
