# CUDA / Triton LLM Kernels

A GPU performance-engineering project exploring the memory hierarchy behind LLM primitives.
It implements and profiles CUDA FP32 GEMM kernels and fused Triton kernels, with correctness checks,
five-trial benchmarks, and Nsight Compute captures.

> **Goal:** understand *why* kernels improve or stall, not simply maximize a benchmark number.
> The results compare custom implementations with PyTorch/cuBLAS and retain matched profiler evidence
> for reuse, DRAM traffic, shared-memory conflicts, occupancy, registers, and local-memory spills.

## Highlights

| Workload | Result |
|---|---|
| CUDA FP32 GEMM, 1024³ | 2D register-blocked + padded shared memory reached **4.14 TFLOP/s** median, 2.30× faster than tiled and 2.30× slower than `torch.matmul` |
| CUDA decode-like GEMM, 16×4096×4096 | Tiled GEMM was fastest of the custom kernels; vendor cuBLAS remained faster |
| Fused RMSNorm + residual, 4096×4096 FP16 | **18% lower median latency** than eager PyTorch while eliminating intermediate writes and kernel launches |
| W4A16 GEMM, 128×4096×4096 FP16 | Packed weights + FP16 scales reduce weight storage by **74.2%**, at 2.10× the dense cuBLAS latency |

The custom kernels are educational and experimental. Vendor libraries are the recommended
default for production GEMM.

## Implementations

- [`cuda/gemm_naive.cu`](cuda/gemm_naive.cu) - direct global-memory FP32 GEMM baseline
- [`cuda/gemm_tiled.cu`](cuda/gemm_tiled.cu) - shared-memory tiling with edge handling
- [`cuda/gemm_bank_free_2d.cu`](cuda/gemm_bank_free_2d.cu) - padded shared memory, register blocking,
  and 2×2 output accumulation per thread
- [`triton_kernels/fused_rmsnorm_res.py`](triton_kernels/fused_rmsnorm_res.py) - fused residual add
  and RMSNorm for FP16, BF16, and FP32
- [`triton_kernels/w4a16_matmul.py`](triton_kernels/w4a16_matmul.py) - symmetric signed INT4 weights,
  dequantized inside FP32 dot-product accumulation, and FP16 output

The CUDA PyTorch extension and launch glue live in
[`cuda/binding.cpp`](cuda/binding.cpp).

## Benchmark Summary

Reference hardware: **NVIDIA GeForce RTX 5070 Laptop GPU, Blackwell `sm_120`**.
Reference environment: CUDA 12.9, PyTorch 2.9.1+cu128, Triton 3.9.0,
and Nsight Compute 2025.2.1.

**[Read the full results analysis](results/README.md)** for five-trial statistics,
Nsight Compute counters, methodology, and raw captures.

### CUDA GEMM

Five-trial median of 100 CUDA-event iterations; square shape is 1024³.

| Implementation | Median | Throughput |
|---|---:|---:|
| Naive CUDA | 1.631 ms | 1.319 TFLOP/s |
| Tiled CUDA | 1.198 ms | 1.798 TFLOP/s |
| Bank-free 2D CUDA | 0.521 ms | 4.139 TFLOP/s |
| `torch.matmul` / cuBLAS | 0.226 ms | 9.501 TFLOP/s |

The 2D kernel cut matched NCU L1/TEX global-load requests from 4.295 GB to 268 MB compared with
the naive implementation. DRAM read traffic remained close to 8.4 MB, showing that improved reuse
was the main source of the speedup, not reduced off-chip traffic.

At the decode-like shape **M=16, K=N=4096**, the tiled kernel reached 1.451 TFLOP/s versus
1.262 TFLOP/s for bank-free 2D and 2.111 TFLOP/s for cuBLAS. The larger register tile is less
efficient for small M.

### Triton RMSNorm + Residual

At 4096×4096 FP16, fused Triton had a **0.514 ms** median versus **0.628 ms** for eager PyTorch.
NCU measured 67.1 MB DRAM read and 46.3 MB DRAM write traffic for the fused launch.
Logical effective bandwidth is a minimum-payload estimate, not a physical counter.

### Triton W4A16

The format uses low-nibble-first K packing, signed symmetric INT4 values (`-8..7`),
128-element K groups, and one FP16 scale per group and output column.

| Shape M×K×N | W4A16 Triton | Dense FP16 `torch.matmul` |
|---|---:|---:|
| 128×4096×4096 | 0.283 ms / 15.08 TFLOP/s | 0.135 ms / 32.44 TFLOP/s |
| 16×4096×4096 | 0.075 ms / 7.01 TFLOP/s | 0.056 ms / 9.43 TFLOP/s |

The packed weight data and scales use 8.65 MB versus 33.55 MB for FP16 dense weights.
Quantization and dense dequantization are outside the timed calls; W4 nibble decoding is inside
the Triton kernel. W4A16 therefore trades storage for decode work and currently does not beat
dense cuBLAS.

Full data, environment snapshots, and profiler captures are in
[`results/`](results/) and summarized in [`results/README.md`](results/README.md).

## Quick Start

### Prerequisites

- NVIDIA GPU and driver with a supported CUDA architecture
- CUDA Toolkit with `nvcc`
- PyTorch with CUDA support
- NumPy
- Triton (`triton-windows` on Windows; `triton` on Linux)
- Nsight Compute only for profiling

The repository's reference build uses `sm_120`; CUDA users on other architectures must change
`-arch=sm_XX` in [`benchmarks/bench_gemm.py`](benchmarks/bench_gemm.py).

### Setup

```bash
git clone https://github.com/AryamanDubey00/cuda-triton-llm-kernels.git
cd cuda-triton-llm-kernels
python -m venv .venv
source .venv/bin/activate       # Linux or WSL
# .\.venv\Scripts\Activate.ps1  # Windows PowerShell

pip install numpy
pip install --index-url https://download.pytorch.org/whl/cu128 torch
pip install triton              # Linux
# pip install triton-windows    # Windows
```

Adjust PyTorch wheel and Triton package choices to match your platform and CUDA/driver versions.

## Run and Reproduce

```bash
# CUDA correctness and timing
python benchmarks/bench_gemm.py

# Triton RMSNorm correctness and benchmark
python benchmarks/bench_triton.py --check
python benchmarks/bench_triton.py --rows 4096 --width 4096 --dtype fp16 --iterations 100

# W4A16 correctness, prefill benchmark, and decode-like benchmark
python benchmarks/bench_w4a16.py --check
python benchmarks/bench_w4a16.py --m 128 --k 4096 --n 4096 --iterations 100
python benchmarks/bench_w4a16.py --m 16 --k 4096 --n 4096 --iterations 100
```

Run the complete GEMM and Triton benchmark/profiling suite from Git Bash:

```bash
bash benchmarks/profile_ncu.sh
```

The script writes benchmark text and Nsight Compute CSV captures under `results/`.
It accepts `GPU_TAG`, `SIZE`, `ITERATIONS`, `RMS_ROWS`, `RMS_WIDTH`,
`W4_M`, `W4_K`, and `W4_N` environment overrides.

## Verification

- FP32 CUDA GEMM is checked against FP64 dot products and PyTorch FP32.
- RMSNorm is checked against `torch.nn.functional.rms_norm`, for FP16, BF16, and FP32.
- W4A16 is checked across odd/even K and group boundaries against FP64 dot products,
  dequantized PyTorch GEMM, and FP32-dot/FP16-output error bounds.
- Timings use median and mean statistics from five independent trials, with no discarded outliers.
- NCU captures use matching shapes and kernels; physical counter durations are separate from
  CUDA-event timing.

## License

MIT. See [`LICENSE`](LICENSE).
