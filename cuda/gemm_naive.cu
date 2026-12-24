#include <cuda_runtime.h>

#include <c10/cuda/CUDAException.h>

__global__ void gemm_naive_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M,
    int N,
    int K) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            sum += A[static_cast<size_t>(row) * K + k] *
                   B[static_cast<size_t>(k) * N + col];
        }
        C[static_cast<size_t>(row) * N + col] = sum;
    }
}

void launch_gemm_naive(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    cudaStream_t stream) {
    dim3 block(16, 16);
    dim3 grid(N / block.x + (N % block.x != 0),
              M / block.y + (M % block.y != 0));
    gemm_naive_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}