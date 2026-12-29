import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from triton_kernels.fused_rmsnorm_res import fused_rmsnorm_res


EPS = 1e-6
DRAM_PEAK_GBPS = 384.0


def dtype_from_name(name):
    return {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }[name]


def reference(x, residual, weight, eps=EPS):
    merged = x + residual
    output = F.rms_norm(merged, (merged.shape[-1],), weight, eps)
    return output, merged


def tolerance_for(dtype):
    return {
        torch.float16: (2e-3, 2e-3),
        torch.bfloat16: (1e-2, 1e-2),
        torch.float32: (2e-5, 2e-5),
    }[dtype]


def check_correctness():
    torch.manual_seed(0)
    for rows, width in ((3, 513), (128, 4096)):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.randn((rows, width), device="cuda", dtype=dtype)
            residual = torch.randn_like(x)
            weight = torch.randn((width,), device="cuda", dtype=dtype)
            actual, actual_merged = fused_rmsnorm_res(x, residual, weight, EPS)
            expected, expected_merged = reference(x, residual, weight)
            rtol, atol = tolerance_for(dtype)
            torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
            torch.testing.assert_close(actual_merged, expected_merged, rtol=0, atol=0)
            print(f"PASS: rows={rows}, width={width}, dtype={dtype}")


def benchmark(operation, x, residual, weight, iterations):
    for _ in range(10):
        operation(x, residual, weight, EPS)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations):
        operation(x, residual, weight, EPS)
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / iterations


def run_benchmark(rows, width, dtype, iterations):
    torch.manual_seed(0)
    x = torch.randn((rows, width), device="cuda", dtype=dtype)
    residual = torch.randn_like(x)
    weight = torch.randn((width,), device="cuda", dtype=dtype)

    expected, expected_merged = reference(x, residual, weight)
    actual, actual_merged = fused_rmsnorm_res(x, residual, weight, EPS)
    rtol, atol = tolerance_for(dtype)
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    torch.testing.assert_close(actual_merged, expected_merged, rtol=0, atol=0)

    fused_ms = benchmark(fused_rmsnorm_res, x, residual, weight, iterations)
    eager_ms = benchmark(reference, x, residual, weight, iterations)
    element_bytes = x.element_size()
    logical_bytes = (4 * rows * width + width) * element_bytes
    fused_gbps = logical_bytes / (fused_ms * 1e6)
    eager_gbps = logical_bytes / (eager_ms * 1e6)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Input: rows={rows}, width={width}, dtype={dtype}, seed=0")
    print(f"Iterations: {iterations}; logical bytes/op: {logical_bytes:,}")
    print(f"Nominal DRAM ceiling: {DRAM_PEAK_GBPS:.1f} GB/s")
    print(
        f"fused Triton: {fused_ms:.4f} ms, {fused_gbps:.1f} GB/s logical "
        f"({100 * fused_gbps / DRAM_PEAK_GBPS:.1f}% of nominal ceiling)"
    )
    print(
        f"PyTorch eager: {eager_ms:.4f} ms, {eager_gbps:.1f} GB/s minimum "
        f"logical traffic"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark fused Triton residual-add RMSNorm."
    )
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument(
        "--dtype", choices=("fp16", "bf16", "fp32"), default="fp16"
    )
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--check", action="store_true")
    parser.add_argument(
        "--profile-only",
        action="store_true",
        help="Launch the Triton kernel once for Nsight Compute",
    )
    args = parser.parse_args()
    if args.rows < 0 or args.width <= 0 or args.iterations <= 0:
        parser.error("--rows must be nonnegative; width and iterations must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    if args.check:
        check_correctness()
        return
    if args.profile_only:
        x = torch.randn(
            (args.rows, args.width), device="cuda", dtype=dtype_from_name(args.dtype)
        )
        residual = torch.randn_like(x)
        weight = torch.randn((args.width,), device="cuda", dtype=x.dtype)
        fused_rmsnorm_res(x, residual, weight, EPS)
        torch.cuda.synchronize()
        print(f"Profiled fused RMSNorm + residual: {args.rows}x{args.width} {args.dtype}")
        return
    run_benchmark(
        args.rows,
        args.width,
        dtype_from_name(args.dtype),
        args.iterations,
    )


if __name__ == "__main__":
    main()