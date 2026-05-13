#pragma once
#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_fp16.h>
#include <cooperative_groups.h>

namespace novatorch {
namespace kernels {

using namespace nvcuda::wmma;

// ---------------------------------------------------------------
// Naive FP32 GEMM  (fallback, correctness reference)
// C = alpha * A * B + beta * C
// A: [M, K]  B: [K, N]  C: [M, N]
// ---------------------------------------------------------------
template<int TILE = 16>
__global__ void sgemm_naive(
    float* C, const float* A, const float* B,
    int M, int N, int K,
    float alpha, float beta)
{
    __shared__ float sA[TILE][TILE];
    __shared__ float sB[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.f;

    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int ak = t * TILE + threadIdx.x;
        int bk = t * TILE + threadIdx.y;
        sA[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? A[row * K + ak] : 0.f;
        sB[threadIdx.y][threadIdx.x] = (bk < K && col < N) ? B[bk * N + col] : 0.f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) acc += sA[threadIdx.y][k] * sB[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) {
        float old = (beta != 0.f) ? beta * C[row * N + col] : 0.f;
        C[row * N + col] = alpha * acc + old;
    }
}

// ---------------------------------------------------------------
// Optimized FP32 GEMM with larger tiles and register blocking
// Tile: 128x128 per block, 8x8 per thread
// ---------------------------------------------------------------
template<int BM=128, int BN=128, int BK=16, int TM=8, int TN=8>
__global__ void sgemm_optimized(
    float* __restrict__ C,
    const float* __restrict__ A,
    const float* __restrict__ B,
    int M, int N, int K,
    float alpha, float beta)
{
    __shared__ float sA[BK][BM];
    __shared__ float sB[BK][BN];

    int brow = blockIdx.y * BM;
    int bcol = blockIdx.x * BN;
    int tid  = threadIdx.y * blockDim.x + threadIdx.x;
    int num_threads = blockDim.x * blockDim.y;

    // Thread tile offsets
    int trow = (tid / (BN / TN)) * TM;
    int tcol = (tid % (BN / TN)) * TN;

    float rC[TM][TN] = {};
    float rA[TM], rB[TN];

    int num_tiles = (K + BK - 1) / BK;
    for (int tile = 0; tile < num_tiles; ++tile) {
        // Load A tile: [BM, BK] -> shared [BK, BM]
        for (int i = tid; i < BM * BK; i += num_threads) {
            int r = i / BK, c = i % BK;
            int ga = brow + r, gk = tile * BK + c;
            sA[c][r] = (ga < M && gk < K) ? A[ga * K + gk] : 0.f;
        }
        // Load B tile: [BK, BN]
        for (int i = tid; i < BK * BN; i += num_threads) {
            int r = i / BN, c = i % BN;
            int gk = tile * BK + r, gb = bcol + c;
            sB[r][c] = (gk < K && gb < N) ? B[gk * N + gb] : 0.f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int m = 0; m < TM; ++m) rA[m] = sA[k][trow + m];
            #pragma unroll
            for (int n = 0; n < TN; ++n) rB[n] = sB[k][tcol + n];
            #pragma unroll
            for (int m = 0; m < TM; ++m)
                #pragma unroll
                for (int n = 0; n < TN; ++n)
                    rC[m][n] += rA[m] * rB[n];
        }
        __syncthreads();
    }

    // Write results
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        int gr = brow + trow + m;
        if (gr >= M) break;
        #pragma unroll
        for (int n = 0; n < TN; ++n) {
            int gc = bcol + tcol + n;
            if (gc >= N) break;
            float old = (beta != 0.f) ? beta * C[gr * N + gc] : 0.f;
            C[gr * N + gc] = alpha * rC[m][n] + old;
        }
    }
}

// ---------------------------------------------------------------
// Tensor Core WMMA GEMM (FP16 in, FP32 accumulate)
// Tile: 16x16x16 WMMA fragment per warp
// ---------------------------------------------------------------
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

static __global__ void hgemm_tensor_core(
    float* __restrict__ C,
    const __half* __restrict__ A,
    const __half* __restrict__ B,
    int M, int N, int K,
    float alpha, float beta)
{
    // Each warp owns one 16x16 output tile
    int warp_row = (blockIdx.y * blockDim.y + threadIdx.y / 32) * WMMA_M;
    int warp_col = (blockIdx.x * (blockDim.x / 32)) * WMMA_N
                 + (threadIdx.x / 32 + threadIdx.y * (blockDim.x / 32)) * WMMA_N;

    if (warp_row >= M || warp_col >= N) return;

    fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
    fill_fragment(c_frag, 0.f);

    for (int k = 0; k < K; k += WMMA_K) {
        fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, row_major> a_frag;
        fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, row_major> b_frag;

        if (warp_row + WMMA_M <= M && k + WMMA_K <= K)
            load_matrix_sync(a_frag, A + warp_row * K + k, K);
        else {
            // Boundary: zero-fill
            fill_fragment(a_frag, __float2half(0.f));
            for (int i = 0; i < a_frag.num_elements; ++i) {
                int r = (threadIdx.x % 16), c = (threadIdx.x / 16) * 2;
                if (warp_row + r < M && k + c < K)
                    a_frag.x[i] = A[(warp_row + r) * K + k + c];
            }
        }

        if (warp_col + WMMA_N <= N && k + WMMA_K <= K)
            load_matrix_sync(b_frag, B + k * N + warp_col, N);
        else {
            fill_fragment(b_frag, __float2half(0.f));
        }

        mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    // Scale and store
    for (int i = 0; i < c_frag.num_elements; ++i)
        c_frag.x[i] *= alpha;

    if (beta != 0.f) {
        fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float> old_frag;
        load_matrix_sync(old_frag, C + warp_row * N + warp_col, N, mem_row_major);
        for (int i = 0; i < c_frag.num_elements; ++i)
            c_frag.x[i] += beta * old_frag.x[i];
    }

    store_matrix_sync(C + warp_row * N + warp_col, c_frag, N, mem_row_major);
}

// ---------------------------------------------------------------
// Batched GEMM for bmm: [B, M, K] x [B, K, N] -> [B, M, N]
// ---------------------------------------------------------------
static __global__ void batched_sgemm(
    float* C, const float* A, const float* B,
    int batch, int M, int N, int K,
    float alpha, float beta)
{
    int b    = blockIdx.z;
    int brow = blockIdx.y * 16;
    int bcol = blockIdx.x * 16;
    int row  = brow + threadIdx.y;
    int col  = bcol + threadIdx.x;

    __shared__ float sA[16][16];
    __shared__ float sB[16][16];

    const float* Ab = A + b * M * K;
    const float* Bb = B + b * K * N;
    float*       Cb = C + b * M * N;

    float acc = 0.f;
    for (int t = 0; t < (K + 15) / 16; ++t) {
        int ak = t * 16 + threadIdx.x;
        int bk = t * 16 + threadIdx.y;
        sA[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? Ab[row * K + ak] : 0.f;
        sB[threadIdx.y][threadIdx.x] = (bk < K && col < N) ? Bb[bk * N + col] : 0.f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) acc += sA[threadIdx.y][k] * sB[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) {
        float old = (beta != 0.f) ? beta * Cb[row * N + col] : 0.f;
        Cb[row * N + col] = alpha * acc + old;
    }
}

// ---------------------------------------------------------------
// Dispatch helpers
// ---------------------------------------------------------------
inline void launch_sgemm(
    float* C, const float* A, const float* B,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f,
    cudaStream_t stream = 0)
{
    // Use optimized kernel for large matrices
    if (M >= 64 && N >= 64) {
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        dim3 block(16, 16);
        sgemm_optimized<128,128,16,8,8><<<grid, block, 0, stream>>>(
            C, A, B, M, N, K, alpha, beta);
    } else {
        dim3 grid((N + 15) / 16, (M + 15) / 16);
        dim3 block(16, 16);
        sgemm_naive<16><<<grid, block, 0, stream>>>(
            C, A, B, M, N, K, alpha, beta);
    }
}

inline void launch_hgemm_tc(
    float* C, const __half* A, const __half* B,
    int M, int N, int K,
    float alpha = 1.f, float beta = 0.f,
    cudaStream_t stream = 0)
{
    dim3 block(32, 4);
    dim3 grid((N + WMMA_N - 1) / WMMA_N, (M + WMMA_M - 1) / WMMA_M);
    hgemm_tensor_core<<<grid, block, 0, stream>>>(C, A, B, M, N, K, alpha, beta);
}

inline void launch_batched_sgemm(
    float* C, const float* A, const float* B,
    int batch, int M, int N, int K,
    float alpha = 1.f, float beta = 0.f,
    cudaStream_t stream = 0)
{
    dim3 grid((N + 15) / 16, (M + 15) / 16, batch);
    dim3 block(16, 16);
    batched_sgemm<<<grid, block, 0, stream>>>(C, A, B, batch, M, N, K, alpha, beta);
}

} // namespace kernels
} // namespace novatorch
