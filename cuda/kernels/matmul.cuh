#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include "common.cuh"

namespace novatorch {
namespace kernels {

// ---------------------------------------------------------------
// GEMM:  C[M,N] = alpha * op(A)[M,K] @ op(B)[K,N] + beta * C
//   op(A) = A^T when TA, A is stored [K,M];  otherwise A is [M,K]
//   op(B) = B^T when TB, B is stored [N,K];  otherwise B is [K,N]
// Every matrix is row-major and contiguous.
// ---------------------------------------------------------------
template<bool TA>
__device__ __forceinline__ float load_a(const float* __restrict__ A,
                                        int64_t m, int64_t k, int64_t M, int64_t K) {
    return TA ? A[k * M + m] : A[m * K + k];
}
template<bool TB>
__device__ __forceinline__ float load_b(const float* __restrict__ B,
                                        int64_t k, int64_t n, int64_t K, int64_t N) {
    return TB ? B[n * K + k] : B[k * N + n];
}

// Simple tiled kernel: correctness reference and small-matrix path
template<bool TA, bool TB, int TILE = 16>
__global__ void sgemm_tiled(float* __restrict__ C,
                            const float* __restrict__ A,
                            const float* __restrict__ B,
                            int M, int N, int K, float alpha, float beta) {
    __shared__ float sA[TILE][TILE];
    __shared__ float sB[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.f;

    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int ak = t * TILE + threadIdx.x;
        int bk = t * TILE + threadIdx.y;
        sA[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? load_a<TA>(A, row, ak, M, K) : 0.f;
        sB[threadIdx.y][threadIdx.x] = (bk < K && col < N) ? load_b<TB>(B, bk, col, K, N) : 0.f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) acc += sA[threadIdx.y][k] * sB[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) {
        float prev = (beta != 0.f) ? beta * C[static_cast<int64_t>(row) * N + col] : 0.f;
        C[static_cast<int64_t>(row) * N + col] = alpha * acc + prev;
    }
}

// Register-blocked kernel: 128x128 block tile, 8x8 per thread, 256 threads
template<bool TA, bool TB, int BM = 128, int BN = 128, int BK = 16, int TM = 8, int TN = 8>
__global__ void sgemm_blocked(float* __restrict__ C,
                              const float* __restrict__ A,
                              const float* __restrict__ B,
                              int M, int N, int K, float alpha, float beta) {
    __shared__ float sA[BK][BM];
    __shared__ float sB[BK][BN];

    const int brow = blockIdx.y * BM;
    const int bcol = blockIdx.x * BN;
    const int tid  = threadIdx.y * blockDim.x + threadIdx.x;
    const int nthreads = blockDim.x * blockDim.y;

    const int trow = (tid / (BN / TN)) * TM;
    const int tcol = (tid % (BN / TN)) * TN;

    float rC[TM][TN] = {};
    float rA[TM], rB[TN];

    const int num_tiles = (K + BK - 1) / BK;
    for (int tile = 0; tile < num_tiles; ++tile) {
        for (int i = tid; i < BM * BK; i += nthreads) {
            int r = i / BK, c = i % BK;
            int ga = brow + r, gk = tile * BK + c;
            sA[c][r] = (ga < M && gk < K) ? load_a<TA>(A, ga, gk, M, K) : 0.f;
        }
        for (int i = tid; i < BK * BN; i += nthreads) {
            int r = i / BN, c = i % BN;
            int gk = tile * BK + r, gb = bcol + c;
            sB[r][c] = (gk < K && gb < N) ? load_b<TB>(B, gk, gb, K, N) : 0.f;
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

    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        int gr = brow + trow + m;
        if (gr >= M) break;
        #pragma unroll
        for (int n = 0; n < TN; ++n) {
            int gc = bcol + tcol + n;
            if (gc >= N) break;
            int64_t o = static_cast<int64_t>(gr) * N + gc;
            float prev = (beta != 0.f) ? beta * C[o] : 0.f;
            C[o] = alpha * rC[m][n] + prev;
        }
    }
}

// Batched GEMM. Strides let a batch dimension be broadcast (stride 0).
template<bool TA, bool TB, int TILE = 16>
__global__ void bgemm_tiled(float* __restrict__ C,
                            const float* __restrict__ A,
                            const float* __restrict__ B,
                            int M, int N, int K,
                            int64_t strideA, int64_t strideB, int64_t strideC,
                            float alpha, float beta) {
    __shared__ float sA[TILE][TILE];
    __shared__ float sB[TILE][TILE];

    const int64_t b = blockIdx.z;
    const float* Ab = A + b * strideA;
    const float* Bb = B + b * strideB;
    float*       Cb = C + b * strideC;

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    float acc = 0.f;

    for (int t = 0; t < (K + TILE - 1) / TILE; ++t) {
        int ak = t * TILE + threadIdx.x;
        int bk = t * TILE + threadIdx.y;
        sA[threadIdx.y][threadIdx.x] = (row < M && ak < K) ? load_a<TA>(Ab, row, ak, M, K) : 0.f;
        sB[threadIdx.y][threadIdx.x] = (bk < K && col < N) ? load_b<TB>(Bb, bk, col, K, N) : 0.f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k) acc += sA[threadIdx.y][k] * sB[k][threadIdx.x];
        __syncthreads();
    }
    if (row < M && col < N) {
        int64_t o = static_cast<int64_t>(row) * N + col;
        float prev = (beta != 0.f) ? beta * Cb[o] : 0.f;
        Cb[o] = alpha * acc + prev;
    }
}

// ---------------------------------------------------------------
// Tensor Core GEMM (FP16 inputs, FP32 accumulate).
// Requires M, N, K to be multiples of 16 and row-major operands.
// ---------------------------------------------------------------
#define WMMA_M 16
#define WMMA_N 16
#define WMMA_K 16

static __global__ void hgemm_wmma(float* __restrict__ C,
                                  const __half* __restrict__ A,
                                  const __half* __restrict__ B,
                                  int M, int N, int K, float alpha, float beta) {
    using namespace nvcuda::wmma;

    // one warp per 16x16 output tile
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / kWarpSize;
    int tiles_n = N / WMMA_N;
    int tile_m  = warp_id / tiles_n;
    int tile_n  = warp_id % tiles_n;
    if (tile_m >= M / WMMA_M) return;

    fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float> c_frag;
    fill_fragment(c_frag, 0.f);

    for (int k = 0; k < K; k += WMMA_K) {
        fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, __half, row_major> a_frag;
        fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, __half, row_major> b_frag;
        load_matrix_sync(a_frag, A + (tile_m * WMMA_M) * K + k, K);
        load_matrix_sync(b_frag, B + k * N + tile_n * WMMA_N, N);
        mma_sync(c_frag, a_frag, b_frag, c_frag);
    }

    float* c_ptr = C + (tile_m * WMMA_M) * N + tile_n * WMMA_N;
    if (beta != 0.f) {
        fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float> prev;
        load_matrix_sync(prev, c_ptr, N, mem_row_major);
        for (int i = 0; i < c_frag.num_elements; ++i)
            c_frag.x[i] = alpha * c_frag.x[i] + beta * prev.x[i];
    } else {
        for (int i = 0; i < c_frag.num_elements; ++i)
            c_frag.x[i] *= alpha;
    }
    store_matrix_sync(c_ptr, c_frag, N, mem_row_major);
}

// ---------------------------------------------------------------
// Host dispatch
// ---------------------------------------------------------------
inline void launch_gemm(float* C, const float* A, const float* B,
                        int M, int N, int K, bool transA, bool transB,
                        float alpha = 1.f, float beta = 0.f, cudaStream_t stream = 0) {
    const bool big = (M >= 128 && N >= 128 && K >= 32);
    if (big) {
        dim3 grid((N + 127) / 128, (M + 127) / 128);
        dim3 block(16, 16);
        if (!transA && !transB) sgemm_blocked<false,false><<<grid, block, 0, stream>>>(C,A,B,M,N,K,alpha,beta);
        else if (transA && !transB) sgemm_blocked<true ,false><<<grid, block, 0, stream>>>(C,A,B,M,N,K,alpha,beta);
        else if (!transA && transB) sgemm_blocked<false,true ><<<grid, block, 0, stream>>>(C,A,B,M,N,K,alpha,beta);
        else                        sgemm_blocked<true ,true ><<<grid, block, 0, stream>>>(C,A,B,M,N,K,alpha,beta);
    } else {
        dim3 grid((N + 15) / 16, (M + 15) / 16);
        dim3 block(16, 16);
        if (!transA && !transB) sgemm_tiled<false,false><<<grid, block, 0, stream>>>(C,A,B,M,N,K,alpha,beta);
        else if (transA && !transB) sgemm_tiled<true ,false><<<grid, block, 0, stream>>>(C,A,B,M,N,K,alpha,beta);
        else if (!transA && transB) sgemm_tiled<false,true ><<<grid, block, 0, stream>>>(C,A,B,M,N,K,alpha,beta);
        else                        sgemm_tiled<true ,true ><<<grid, block, 0, stream>>>(C,A,B,M,N,K,alpha,beta);
    }
}

inline void launch_batched_gemm(float* C, const float* A, const float* B,
                                int batch, int M, int N, int K,
                                bool transA, bool transB,
                                int64_t strideA, int64_t strideB, int64_t strideC,
                                float alpha = 1.f, float beta = 0.f, cudaStream_t stream = 0) {
    dim3 grid((N + 15) / 16, (M + 15) / 16, batch);
    dim3 block(16, 16);
    if (!transA && !transB)
        bgemm_tiled<false,false><<<grid,block,0,stream>>>(C,A,B,M,N,K,strideA,strideB,strideC,alpha,beta);
    else if (transA && !transB)
        bgemm_tiled<true ,false><<<grid,block,0,stream>>>(C,A,B,M,N,K,strideA,strideB,strideC,alpha,beta);
    else if (!transA && transB)
        bgemm_tiled<false,true ><<<grid,block,0,stream>>>(C,A,B,M,N,K,strideA,strideB,strideC,alpha,beta);
    else
        bgemm_tiled<true ,true ><<<grid,block,0,stream>>>(C,A,B,M,N,K,strideA,strideB,strideC,alpha,beta);
}

// FP16 tensor-core path. Returns false when the shape is unsupported.
inline bool launch_hgemm_tensor_core(float* C, const __half* A, const __half* B,
                                     int M, int N, int K,
                                     float alpha = 1.f, float beta = 0.f,
                                     cudaStream_t stream = 0) {
    if (M % WMMA_M || N % WMMA_N || K % WMMA_K) return false;
    int warps = (M / WMMA_M) * (N / WMMA_N);
    int threads = warps * kWarpSize;
    int block = 128;
    int grid  = (threads + block - 1) / block;
    hgemm_wmma<<<grid, block, 0, stream>>>(C, A, B, M, N, K, alpha, beta);
    return true;
}

} // namespace kernels
} // namespace novatorch
