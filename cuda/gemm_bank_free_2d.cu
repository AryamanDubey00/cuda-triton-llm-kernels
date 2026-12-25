#include <cuda_runtime.h>

#include <c10/cuda/CUDAException.h>

namespace {
constexpr int THREADS_X = 16;
constexpr int THREADS_Y = 16;
constexpr int THREAD_TILE_M = 2;
constexpr int THREAD_TILE_N = 2;
constexpr int TILE_M = THREADS_Y * THREAD_TILE_M;
constexpr int TILE_N = THREADS_X * THREAD_TILE_N;
constexpr int TILE_K = 32;
}  // namespace

__global__ void gemm_bank_free_2d_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M,
    int N,
    int K) {
    __shared__ float As[TILE_M][TILE_K];
    // Transpose B in shared memory; padding avoids bank conflicts on reads.
    __shared__ float Bs[TILE_N][TILE_K + 1];

    const int thread_id = threadIdx.y * THREADS_X + threadIdx.x;
    const int thread_count = THREADS_X * THREADS_Y;
    const int row = blockIdx.y * TILE_M + threadIdx.y * THREAD_TILE_M;
    const int col = blockIdx.x * TILE_N + threadIdx.x * THREAD_TILE_N;
    float accum00 = 0.0f;
    float accum01 = 0.0f;
    float accum10 = 0.0f;
    float accum11 = 0.0f;

    const int tile_count = K / TILE_K + (K % TILE_K != 0);
    for (int tile = 0; tile < tile_count; ++tile) {
        const int a_tile_start = tile * TILE_K;
        for (int index = thread_id; index < TILE_M * TILE_K; index += thread_count) {
            const int tile_row = index / TILE_K;
            const int tile_col = index % TILE_K;
            const int global_row = blockIdx.y * TILE_M + tile_row;
            const int global_k = a_tile_start + tile_col;
            As[tile_row][tile_col] =
                (global_row < M && global_k < K)
                    ? A[static_cast<size_t>(global_row) * K + global_k]
                    : 0.0f;
        }

        const int b_tile_start = tile * TILE_K;
        for (int index = thread_id; index < TILE_K * TILE_N; index += thread_count) {
            const int tile_k = index / TILE_N;
            const int tile_col = index % TILE_N;
            const int global_k = b_tile_start + tile_k;
            const int global_col = blockIdx.x * TILE_N + tile_col;
            Bs[tile_col][tile_k] =
                (global_k < K && global_col < N)
                    ? B[static_cast<size_t>(global_k) * N + global_col]
                    : 0.0f;
        }
        __syncthreads();

#pragma unroll
        for (int k = 0; k < TILE_K; ++k) {
            const float a0 = As[threadIdx.y * THREAD_TILE_M][k];
            const float a1 = As[threadIdx.y * THREAD_TILE_M + 1][k];
            const float b0 = Bs[threadIdx.x * THREAD_TILE_N][k];
            const float b1 = Bs[threadIdx.x * THREAD_TILE_N + 1][k];
            accum00 += a0 * b0;
            accum01 += a0 * b1;
            accum10 += a1 * b0;
            accum11 += a1 * b1;
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[static_cast<size_t>(row) * N + col] = accum00;
    }
    if (row < M && col + 1 < N) {
        C[static_cast<size_t>(row) * N + col + 1] = accum01;
    }
    if (row + 1 < M && col < N) {
        C[static_cast<size_t>(row + 1) * N + col] = accum10;
    }
    if (row + 1 < M && col + 1 < N) {
        C[static_cast<size_t>(row + 1) * N + col + 1] = accum11;
    }
}

void launch_gemm_bank_free_2d(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
    dim3 block(THREADS_X, THREADS_Y);
    dim3 grid(N / TILE_N + (N % TILE_N != 0),
              M / TILE_M + (M % TILE_M != 0));
    gemm_bank_free_2d_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
