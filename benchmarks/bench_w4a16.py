import argparse
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from triton_kernels.w4a16_matmul import (
    dequantize_w4a16,
    quantize_w4a16,
    w4a16_matmul,
)


def assert_fp16_dot_close(actual, activations, dequantized_weight):
    reference = activations.double() @ dequantized_weight.double()
    magnitude = activations.double().abs() @ dequantized_weight.double().abs()
    unit_roundoff = torch.finfo(torch.float32).eps / 2
    operation_count = 2 * activations.shape[1] + 1
    gamma = (operation_count * unit_roundoff) / (
        1 - operation_count * unit_roundoff
    )
    half_unit_roundoff = torch.finfo(torch.float16).eps / 2
    half_min_subnormal = (
        torch.finfo(torch.float16).tiny * torch.finfo(torch.float16).eps / 2
    )
    error_bound = (
        gamma * magnitude
        + half_unit_roundoff * reference.abs()
        + half_min_subnormal
    )
    error = (actual.double() - reference).abs()
    if not torch.all(error <= error_bound).item():
        worst_ratio = (error / error_bound).max().item()
        raise AssertionError(
            f"FP16 GEMM exceeded the FP32-dot/output-rounding error bound: "
            f"max error {error.max().item():.3e}, "
            f"max bound {error_bound.max().item():.3e}, "
            f"worst error/bound {worst_ratio:.3e}"
        )
    return error.max().item()


def check_correctness():
    torch.manual_seed(0)
    for m, k, n in ((3, 127, 7), (5, 129, 35), (16, 256, 64)):
        activations = torch.randn((m, k), device="cuda", dtype=torch.float16)
        source_weight = torch.randn((k, n), device="cuda", dtype=torch.float16)
        quantized = quantize_w4a16(source_weight)
        dequantized = dequantize_w4a16(quantized)
        actual = w4a16_matmul(activations, quantized)
        torch_result = activations @ dequantized
        max_error = assert_fp16_dot_close(actual, activations, dequantized)
        assert_fp16_dot_close(torch_result, activations, dequantized)
        assert quantized.packed.shape == ((k + 1) // 2, n)
        assert quantized.scales.shape == ((k + 127) // 128, n)
        print(
            f"PASS: M={m}, K={k}, N={n}; "
            f"max abs error vs FP64={max_error:.3e}"
        )

    known = torch.tensor(
        [[-8.0, -7.0, -0.5, 0.0, 0.5, 7.0, 8.0]],
        device="cuda",
        dtype=torch.float16,
    )
    encoded = quantize_w4a16(known, group_size=7)
    decoded = dequantize_w4a16(encoded)
    assert torch.isfinite(decoded).all().item()
    assert decoded.abs().max().item() <= 8.0
    print("PASS: signed nibble encoding, rounding/clamping range, and finite scales")


def benchmark(operation, iterations):
    for _ in range(10):
        operation()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        operation()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def peak_extra_allocation(operation):
    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    result = operation()
    torch.cuda.synchronize()
    peak_extra = torch.cuda.max_memory_allocated() - baseline
    del result
    return peak_extra


def run_benchmark(m, k, n, iterations):
    torch.manual_seed(0)
    activations = torch.randn((m, k), device="cuda", dtype=torch.float16)
    source_weight = torch.randn((k, n), device="cuda", dtype=torch.float16)
    quantized = quantize_w4a16(source_weight)
    dequantized = dequantize_w4a16(quantized)

    actual = w4a16_matmul(activations, quantized)
    torch_result = activations @ dequantized
    max_error = assert_fp16_dot_close(actual, activations, dequantized)
    assert_fp16_dot_close(torch_result, activations, dequantized)
    max_torch_difference = (actual - torch_result).abs().max().item()
    del actual, torch_result
    packed_ms = benchmark(lambda: w4a16_matmul(activations, quantized), iterations)
    dense_ms = benchmark(lambda: activations @ dequantized, iterations)
    packed_peak = peak_extra_allocation(
        lambda: w4a16_matmul(activations, quantized)
    )
    dense_peak = peak_extra_allocation(lambda: activations @ dequantized)
    operations = 2 * m * n * k
    packed_bytes = quantized.packed.numel() + quantized.scales.numel() * quantized.scales.element_size()
    dense_bytes = dequantized.numel() * dequantized.element_size()
    print(
        f"GPU: {torch.cuda.get_device_name(0)}; shape M={m}, K={k}, N={n}; "
        f"iterations={iterations}; dtype=fp16; group_size={quantized.group_size}; seed=0"
    )
    print(
        f"W4A16 Triton: {packed_ms:.4f} ms, "
        f"{operations / (packed_ms * 1e6):.1f} GFLOP/s; "
        f"packed weights+scales={packed_bytes:,} B"
    )
    print(
        f"dequantized torch.matmul: {dense_ms:.4f} ms, "
        f"{operations / (dense_ms * 1e6):.1f} GFLOP/s; "
        f"FP16 weights={dense_bytes:,} B"
    )
    print(
        f"max abs difference vs dequantized torch.matmul="
        f"{max_torch_difference:.3e}; "
        f"max abs error vs FP64={max_error:.3e}; "
        f"peak extra allocation W4A16/torch.matmul="
        f"{packed_peak:,}/{dense_peak:,} B; "
        f"weight storage reduction={100 * (1 - packed_bytes / dense_bytes):.1f}%"
    )


def main():
    parser = argparse.ArgumentParser(description="Check and benchmark the W4A16 Triton GEMM.")
    parser.add_argument("--m", type=int, default=128)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--profile-only",
        action="store_true",
        help="Launch the W4A16 Triton kernel once for Nsight Compute",
    )
    args = parser.parse_args()
    if min(args.m, args.k, args.n, args.iterations) <= 0:
        parser.error("M, K, N, and iterations must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    if args.check:
        check_correctness()
    elif args.profile_only:
        activations = torch.randn((args.m, args.k), device="cuda", dtype=torch.float16)
        source_weight = torch.randn((args.k, args.n), device="cuda", dtype=torch.float16)
        quantized = quantize_w4a16(source_weight)
        w4a16_matmul(activations, quantized)
        torch.cuda.synchronize()
        print(f"Profiled W4A16: M={args.m}, K={args.k}, N={args.n}, dtype=fp16")
    else:
        run_benchmark(args.m, args.k, args.n, args.iterations)


if __name__ == "__main__":
    main()
