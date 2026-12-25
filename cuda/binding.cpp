#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <cuda_runtime.h>
#include <limits>

void launch_gemm_naive(const float* A,
                       const float* B,
                       float* C,
                       int M,
                       int N,
                       int K,
                       cudaStream_t stream);

void launch_gemm_tiled(const float* A,
                       const float* B,
                       float* C,
                       int M,
                       int N,
                       int K,
                       cudaStream_t stream);

void launch_gemm_bank_free_2d(const float* A,
                              const float* B,
                              float* C,
                              int M,
                              int N,
                              int K,
                              cudaStream_t stream);

namespace {

void check_gemm_inputs(const torch::Tensor& A, const torch::Tensor& B) {
    TORCH_CHECK(A.scalar_type() == torch::kFloat32,
                "A must be a float32 tensor");
    TORCH_CHECK(B.scalar_type() == torch::kFloat32,
                "B must be a float32 tensor");
    TORCH_CHECK(A.is_cuda() && B.is_cuda(),
                "A and B must be CUDA tensors");
    TORCH_CHECK(A.dim() == 2, "A must be a 2D tensor");
    TORCH_CHECK(B.dim() == 2, "B must be a 2D tensor");
    TORCH_CHECK(A.size(1) == B.size(0),
                "A and B must have matching inner dimensions (A.size(1) == B.size(0))");
    TORCH_CHECK(A.device() == B.device(),
                "A and B must be on the same CUDA device");
    TORCH_CHECK(A.is_contiguous(),
                "A must be contiguous");
    TORCH_CHECK(B.is_contiguous(),
                "B must be contiguous");
    const auto max_dim = std::numeric_limits<int>::max();
    TORCH_CHECK(A.size(0) <= max_dim && A.size(1) <= max_dim &&
                    B.size(1) <= max_dim,
                "matrix dimensions must fit in a 32-bit integer");
}

}  // namespace

torch::Tensor gemm_naive(const torch::Tensor& A, const torch::Tensor& B) {
    check_gemm_inputs(A, B);

    const int M = static_cast<int>(A.size(0));
    const int K = static_cast<int>(A.size(1));
    const int N = static_cast<int>(B.size(1));

    c10::cuda::CUDAGuard guard(A.device());
    torch::Tensor C = torch::empty(
        {M, N}, torch::TensorOptions().dtype(torch::kFloat32).device(A.device()));
    if (M == 0 || N == 0) {
        return C;
    }

    launch_gemm_naive(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M,
        N,
        K,
        c10::cuda::getCurrentCUDAStream());
    return C;
}

torch::Tensor gemm_tiled(const torch::Tensor& A, const torch::Tensor& B) {
    check_gemm_inputs(A, B);

    const int M = static_cast<int>(A.size(0));
    const int K = static_cast<int>(A.size(1));
    const int N = static_cast<int>(B.size(1));

    c10::cuda::CUDAGuard guard(A.device());
    torch::Tensor C = torch::empty(
        {M, N}, torch::TensorOptions().dtype(torch::kFloat32).device(A.device()));
    if (M == 0 || N == 0) {
        return C;
    }

    launch_gemm_tiled(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M,
        N,
        K,
        c10::cuda::getCurrentCUDAStream());
    return C;
}

torch::Tensor gemm_bank_free_2d(const torch::Tensor& A, const torch::Tensor& B) {
    check_gemm_inputs(A, B);

    const int M = static_cast<int>(A.size(0));
    const int K = static_cast<int>(A.size(1));
    const int N = static_cast<int>(B.size(1));

    c10::cuda::CUDAGuard guard(A.device());
    torch::Tensor C = torch::empty(
        {M, N}, torch::TensorOptions().dtype(torch::kFloat32).device(A.device()));
    if (M == 0 || N == 0) {
        return C;
    }

    launch_gemm_bank_free_2d(
        A.data_ptr<float>(),
        B.data_ptr<float>(),
        C.data_ptr<float>(),
        M,
        N,
        K,
        c10::cuda::getCurrentCUDAStream());
    return C;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemm_naive", &gemm_naive, "Naive CUDA GEMM");
    m.def("gemm_tiled", &gemm_tiled, "Tiled CUDA GEMM");
    m.def("gemm_bank_free_2d", &gemm_bank_free_2d, "2D register-blocked CUDA GEMM");
}