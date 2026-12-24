#include <cuda_runtime.h>

#include <c10/cuda/CUDAException.h>

namespace {
constexpr int TILE_SIZE = 16;
}  // namespace

__global__ void gemm_tiled_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M,
    int N,
    int K) {
    __shared__ float As[TILE_SIZE][TILE_SIZE];
    __shared__ float Bs[TILE_SIZE][TILE_SIZE];

    const int row = blockIdx.y * TILE_SIZE + threadIdx.y;
    const int col = blockIdx.x * TILE_SIZE + threadIdx.x;
    float sum = 0.0f;

    const int tile_count = K / TILE_SIZE + (K % TILE_SIZE != 0);
    for (int tile = 0; tile < tile_count; ++tile) {
        const int a_col = tile * TILE_SIZE + threadIdx.x;
        const int b_row = tile * TILE_SIZE + threadIdx.y;

        As[threadIdx.y][threadIdx.x] =
            (row < M && a_col < K)
                ? A[static_cast<size_t>(row) * K + a_col]
                : 0.0f;
        Bs[threadIdx.y][threadIdx.x] =
            (b_row < K && col < N)
                ? B[static_cast<size_t>(b_row) * N + col]
                : 0.0f;
        __syncthreads();

        for (int k = 0; k < TILE_SIZE; ++k) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[static_cast<size_t>(row) * N + col] = sum;
    }
}

void launch_gemm_tiled(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
    dim3 block(TILE_SIZE, TILE_SIZE);
    dim3 grid(N / TILE_SIZE + (N % TILE_SIZE != 0),
              M / TILE_SIZE + (M % TILE_SIZE != 0));
    gemm_tiled_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}