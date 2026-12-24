import argparse
from pathlib import Path

import torch
from torch.utils.cpp_extension import load


ROOT = Path(__file__).resolve().parents[1]


def load_gemm_extension():
    cuda_dir = ROOT / "cuda"
    return load(
        name="cuda_gemm_ext",
        sources=[
            str(cuda_dir / "binding.cpp"),
            str(cuda_dir / "gemm_naive.cu"),
            str(cuda_dir / "gemm_tiled.cu"),
        ],
        extra_cflags=["/std:c++17"],
        extra_cuda_cflags=["-O3", "-arch=sm_120"],
        verbose=True,
    )


def assert_fp32_gemm_close(actual, expected, A, B):
    if actual.numel() == 0:
        return 0.0

    k = A.size(1)
    unit_roundoff = torch.finfo(torch.float32).eps / 2
    operation_count = 2 * k + 1
    if operation_count * unit_roundoff >= 1:
        raise ValueError("K is too large for the FP32 error-bound check")

    gamma = (operation_count * unit_roundoff) / (
        1 - operation_count * unit_roundoff
    )
    scale = A.to(torch.float64).abs() @ B.to(torch.float64).abs()
    error = (actual.to(torch.float64) - expected).abs()
    error_bound = gamma * scale

    if not torch.all(error <= error_bound).item():
        worst_error = error.max().item()
        worst_bound = error_bound.max().item()
        raise AssertionError(
            f"FP32 GEMM exceeded the dot-product error bound: "
            f"max error {worst_error:.3e}, max bound {worst_bound:.3e}"
        )
    return error.max().item()


def check_correctness(gemm):
    for m, n, k in [(17, 19, 23), (16, 16, 16), (0, 7, 5), (5, 0, 7), (4, 7, 0)]:
        A = torch.randn((m, k), device="cuda", dtype=torch.float32)
        B = torch.randn((k, n), device="cuda", dtype=torch.float32)
        expected = A.to(torch.float64) @ B.to(torch.float64)
        assert_fp32_gemm_close(gemm.gemm_naive(A, B), expected, A, B)
        assert_fp32_gemm_close(gemm.gemm_tiled(A, B), expected, A, B)

    invalid_inputs = [
        (torch.randn((2, 3), device="cuda"), torch.randn((4, 2), device="cuda")),
        (
            torch.randn((3, 4), device="cuda")[:, ::2],
            torch.randn((2, 3), device="cuda"),
        ),
        (
            torch.randn((2, 3), device="cuda", dtype=torch.float64),
            torch.randn((3, 2), device="cuda"),
        ),
        (torch.randn((2, 3)), torch.randn((3, 2))),
    ]
    for operation in (gemm.gemm_naive, gemm.gemm_tiled):
        for A, B in invalid_inputs:
            try:
                operation(A, B)
            except RuntimeError:
                continue
            raise AssertionError("GEMM accepted invalid inputs")


def check_acceptance_criteria(gemm):
    torch.manual_seed(0)
    failures = []

    def make_inputs(m, n, k):
        A = torch.randn((m, k), device="cuda", dtype=torch.float32)
        B = torch.randn((k, n), device="cuda", dtype=torch.float32)
        return A, B, A @ B

    def require_allclose(label, actual, expected):
        if not torch.allclose(actual, expected, rtol=1e-4, atol=1e-4):
            difference = (actual - expected).abs()
            tolerance = 1e-4 + 1e-4 * expected.abs()
            ratios = difference / tolerance
            index = tuple(torch.unravel_index(ratios.argmax(), ratios.shape))
            index = tuple(int(coordinate.item()) for coordinate in index)
            failing = (difference > tolerance).sum().item()
            print(
                f"{label} failed torch.allclose(rtol=1e-4, atol=1e-4): "
                f"{failing} elements fail; max abs diff={difference.max().item():.3e}; "
                f"worst ratio={ratios[index].item():.3e} at {index}; "
                f"actual={actual[index].item():.6g}, "
                f"expected={expected[index].item():.6g}"
            )
            failures.append(label)
            return False
        print(f"PASS: {label}")
        return True

    for size in (512, 2048):
        A, B, expected = make_inputs(size, size, size)
        actual = gemm.gemm_naive(A, B)
        passed = require_allclose(
            f"naive vs torch.matmul at {size}x{size}",
            actual,
            expected,
        )
        if not passed:
            fp64 = A.to(torch.float64) @ B.to(torch.float64)
            print(
                f"FP64 max abs errors at {size}: "
                f"naive={(actual.double() - fp64).abs().max().item():.3e}, "
                f"torch={(expected.double() - fp64).abs().max().item():.3e}"
            )
        del A, B, expected

    for m, n, k in ((1024, 1024, 1024), (257, 193, 131), (4096, 4096, 4096)):
        A, B, expected = make_inputs(m, n, k)
        naive = gemm.gemm_naive(A, B)
        tiled = gemm.gemm_tiled(A, B)
        shape = f"M={m}, N={n}, K={k}"
        require_allclose(f"tiled vs naive ({shape})", tiled, naive)
        passed = require_allclose(f"tiled vs torch.matmul ({shape})", tiled, expected)
        if not passed and k == 4096:
            fp64 = A.to(torch.float64) @ B.to(torch.float64)
            print(
                f"FP64 max abs errors at 4096: "
                f"tiled={(tiled.double() - fp64).abs().max().item():.3e}, "
                f"torch={(expected.double() - fp64).abs().max().item():.3e}"
            )
        del A, B, expected, naive, tiled
        torch.cuda.empty_cache()

    if failures:
        raise AssertionError(
            "Acceptance criteria failed: " + "; ".join(failures)
        )


def benchmark(operation, A, B, iterations):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    for _ in range(5):
        operation(A, B)
    torch.cuda.synchronize()

    start.record()
    for _ in range(iterations):
        operation(A, B)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def profile_kernel(gemm, kernel_name, size):
    operation = {
        "naive": gemm.gemm_naive,
        "tiled": gemm.gemm_tiled,
    }[kernel_name]
    A = torch.randn((size, size), device="cuda", dtype=torch.float32)
    B = torch.randn((size, size), device="cuda", dtype=torch.float32)
    torch.cuda.synchronize()
    operation(A, B)
    torch.cuda.synchronize()
    print(f"Profiled {kernel_name}: M=N=K={size}, dtype=float32")


def main():
    parser = argparse.ArgumentParser(description="Build and benchmark the CUDA GEMM kernels.")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument(
        "--profile-kernel",
        choices=("naive", "tiled"),
        help="Launch only the selected GEMM once, for focused ncu profiling",
    )
    parser.add_argument(
        "--validate-criteria",
        action="store_true",
        help="Run the stated naive and tiled GEMM acceptance comparisons",
    )
    args = parser.parse_args()
    if args.size <= 0 or args.iterations <= 0:
        parser.error("--size and --iterations must be positive")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; activate the CUDA-enabled PyTorch environment")

    torch.manual_seed(0)
    gemm = load_gemm_extension()
    if args.profile_kernel:
        profile_kernel(gemm, args.profile_kernel, args.size)
        return
    if args.validate_criteria:
        check_acceptance_criteria(gemm)
        return
    check_correctness(gemm)

    A = torch.randn((args.size, args.size), device="cuda", dtype=torch.float32)
    B = torch.randn((args.size, args.size), device="cuda", dtype=torch.float32)
    reference = A.to(torch.float64) @ B.to(torch.float64)
    torch_reference = A @ B
    for name, operation in [
        ("naive", gemm.gemm_naive),
        ("tiled", gemm.gemm_tiled),
    ]:
        actual = operation(A, B)
        max_error = assert_fp32_gemm_close(actual, reference, A, B)
        print(f"{name}: max abs error vs FP64 reference = {max_error:.3e}")
        torch_error = (actual - torch_reference).abs().max().item()
        print(f"{name}: max abs difference vs PyTorch FP32 = {torch_error:.3e}")
        elapsed_ms = benchmark(operation, A, B, args.iterations)
        gflops = (2 * args.size**3) / (elapsed_ms * 1e6)
        print(f"{name}: {elapsed_ms:.3f} ms, {gflops:.1f} GFLOP/s")


if __name__ == "__main__":
    main()