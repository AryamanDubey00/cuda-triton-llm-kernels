# Benchmark Results

This page summarizes the fresh, matched 2026-12-30 runs. Earlier captures remain in this directory but are not mixed into these comparisons.

## Setup and isolation

- GPU: NVIDIA GeForce RTX 5070 Laptop GPU, compute capability 12.0
- Driver/CUDA: 576.76 / 12.9; PyTorch 2.9.1+cu128; Triton 3.9.0; Nsight Compute 2025.2.1
- Inputs use seed 0. Event timings use 100 iterations after warmup; NCU profiles one selected launch.
- Before and after the benchmark/profile suite, `nvidia-smi` showed 0% GPU utilization and 0 MiB in use. The only listed process was Brave as a C+G process; no competing compute workload was visible. Since the browser remained open, this was not a literally process-free desktop.
- Timing rows below are medians of five independent process trials; the mean and sample SD are shown too. Each trial averages 100 CUDA-event iterations, except decode-like CUDA GEMM, which uses 20. No trial was discarded.

## CUDA FP32 GEMM

The square comparison uses `M=N=K=1024`. NCU durations are from one separate instrumented capture, not an average of the event trials.

| Kernel | Median latency | Mean ± sample SD | Mean throughput | NCU duration |
|---|---:|---:|---:|---:|
| Naive | 1.631 ms | 1.6284 ± 0.0172 ms | 1,318.8 GFLOP/s | 4.344 ms |
| Tiled | 1.198 ms | 1.1940 ± 0.0103 ms | 1,798.2 GFLOP/s | 3.170 ms |
| Bank-free 2D | 0.521 ms | 0.5190 ± 0.0108 ms | 4,139.4 GFLOP/s | 1.258 ms |
| `torch.matmul` | 0.226 ms | 0.2260 ± 0.0027 ms | 9,501.4 GFLOP/s | — |

Bank-free 2D is 2.30× faster than tiled on this square case; cuBLAS remains 2.30× faster than the best custom kernel. The matched counters explain the custom-kernel improvement:

| Kernel | L1/TEX global-load requests | DRAM read / write | Shared read / write wavefront utilization | LSU bank conflicts, read / write | Active warps | Registers/thread | Local-memory traffic |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive | 4,294,967,296 B | 8,532,736 / 0 B | 0% / 0% | 32,955,992 / 34,151 | 97.97% | 40.03 | 0 B |
| Tiled | 536,870,912 B | 8,402,944 / 0 B | 48.40% / 4.03% | 4,088,147 / 40,951 | 97.80% | 40.01 | 0 B |
| Bank-free 2D | 268,435,456 B | 8,402,432 / 0 B | 62.49% / 5.64% | 26,937 / 217,504 | 92.89% | 40.00 | 0 B |

Tiling and register reuse cut L1/TEX load requests by 8× and 16× respectively, while DRAM reads stay near 8.4 MB. This indicates the repeated requests largely hit cache at this size. The LSU bank-conflict counters aggregate L1/TEX pipeline conflicts; they are not shared-memory-only measurements. No local-memory spills were observed.

The 0 B DRAM-write counters do not mean the kernels skipped output stores: L1/TEX records 4 MiB stores for naive/tiled and 8 MiB for bank-free 2D. Those writes did not reach DRAM during the profiled kernel.

At the decode-like `M=16, K=N=4096` shape:

| Kernel | Median latency | Mean ± sample SD | Mean throughput |
|---|---:|---:|---:|
| Naive | 0.530 ms | 0.5300 ± 0.0012 ms | 1,012.8 GFLOP/s |
| Tiled | 0.372 ms | 0.3704 ± 0.0131 ms | 1,450.8 GFLOP/s |
| Bank-free 2D | 0.427 ms | 0.4254 ± 0.0048 ms | 1,262.1 GFLOP/s |
| `torch.matmul` | 0.264 ms | 0.2556 ± 0.0199 ms | 2,110.6 GFLOP/s |

The larger register tile does not win for skinny M. The `torch.matmul` mean is pulled down by one 0.220 ms trial; its median is less sensitive to that run.

## Fused Triton RMSNorm + residual

At `4096×4096` FP16, fused Triton had a 0.5138 ms median (0.4962 ± 0.0394 ms mean ± sample SD); eager had a 0.6282 ms median (0.6215 ± 0.0154 ms). At median latency, their logical effective bandwidths are 261.2 and 213.7 GB/s respectively. Logical bandwidth is a minimum-payload estimate, not the physical counter. One fused trial was 0.4257 ms while the other four were 0.5136–0.5140 ms; no trial was dropped.

NCU successfully collected physical traffic for this kernel: 67,134,208 B DRAM read and 46,309,888 B DRAM write, with 436,800 ns instrumented duration. L1/TEX requests were 100,663,296 B load and 67,108,864 B store; local-memory traffic was zero. Do not compare the NCU duration directly with event timing.

## W4A16 Triton GEMM

Weights use signed symmetric two's-complement INT4 (`-8..7`), packed low-nibble-first by K. Each 128-element K group has an FP16 scale per output column (`max(abs(weight))/7`, or zero for an all-zero group). The kernel fuses unpack/dequantization with the FP16 GEMM, accumulates in FP32, and returns FP16. Odd K/N, group boundaries, quantization range, PyTorch GEMM, and an FP64 reference are checked.

| Shape `M×K×N` | Implementation | Median latency | Mean ± sample SD | Mean throughput |
|---|---|---:|---:|---:|
| 128×4096×4096 | W4A16 Triton | 0.2833 ms | 0.2848 ± 0.0043 ms | 15.08 TFLOP/s |
| 128×4096×4096 | Dense FP16 `torch.matmul` | 0.1348 ms | 0.1326 ± 0.0056 ms | 32.44 TFLOP/s |
| 16×4096×4096 | W4A16 Triton | 0.0750 ms | 0.0767 ± 0.0041 ms | 7.01 TFLOP/s |
| 16×4096×4096 | Dense FP16 `torch.matmul` | 0.0557 ms | 0.0570 ± 0.0029 ms | 9.43 TFLOP/s |

The packed representation uses 8,650,752 B including scales versus 33,554,432 B dense (74.2% less). Peak PyTorch extra allocation above resident tensors was 1,048,576 B at prefill and 131,072 B at decode—the output buffer only, excluding driver/library-private memory. Max absolute FP64 errors were 0.1216 at prefill and 0.1087 at decode; both passed the FP32-dot/FP16-output error bound. W4A16 is 2.10× slower than dense cuBLAS at prefill and 1.35× slower at decode. Quantization and dense dequantization are outside the timed GEMM calls. NCU reports 680,992 ns instrumented duration, 9,837,568 B DRAM read, 0 B DRAM write, 402,653,184 B L1/TEX global-load requests, and 1,048,576 B L1/TEX global-store requests. The output stores did not reach DRAM during the profiled kernel.

The raw trials show isolated variation in W4 decode (0.0840 ms vs. 0.0746–0.0751 ms for the other four) and the RMSNorm run above. The five-trial median is the headline; the arithmetic mean, sample SD, range, and every observation are retained rather than removing suspected outliers.

## Analysis

- On square GEMM, register tiling is 2.3× faster than shared-memory tiling, but cuBLAS is still 2.3× faster than the best custom kernel. The custom kernel cuts L1/TEX load requests 16× while DRAM reads stay near 8.4 MB: the gain comes from reusing data on-chip, not reducing off-chip traffic. The remaining gap shows that reuse alone does not match a vendor GEMM's hardware-tuned execution.
- Fused RMSNorm's median is 18% faster than eager PyTorch, consistent with fusion avoiding intermediate tensor traffic and launches. Since eager was not profiled with NCU, the timing does not quantify the traffic saved.
- W4A16 reduces weight capacity, not the FP16 dot-product work: each packed nibble is decoded and scaled before the dot. Its indexing requests a scale for every K element (repeating each 128-element group's scale), addresses the same packed byte for adjacent K values, and reloads input/weight tiles across output CTAs. That is consistent with 402.7 MB of L1/TEX requests but only 9.84 MB of DRAM reads: most requested data does not reach DRAM. At prefill it reaches 15.1 TFLOP/s versus dense cuBLAS's 32.4. NCU reports 29.82% active warps and 72.93 registers/thread; the launch has 256 four-warp CTAs, each looping over 128 K tiles. This limits independent warp-level work, while zero local-memory traffic rules out register spills. The dense comparison is GEMM-only: dense dequantization is outside timing, while W4 decoding is inside its kernel.

## Captures and reproduction

- [Five-trial raw observations](./combined/rtx5070_20261230_five_trial_raw.csv) and [summary statistics](./combined/rtx5070_20261230_five_trial_summary.csv)
- 1024³ NCU captures: [naive](./cuda_gemm/rtx5070_20261230_gemm_1024_naive_ncu.csv), [tiled](./cuda_gemm/rtx5070_20261230_gemm_1024_tiled_ncu.csv), and [bank-free 2D](./cuda_gemm/rtx5070_20261230_gemm_1024_bank_free_2d_ncu.csv)
- [RMSNorm correctness](./triton/rtx5070_20261230_rmsnorm_correctness.txt) and [NCU counters](./triton/rtx5070_20261230_rmsnorm_4096x4096_ncu.csv)
- [W4A16 correctness](./triton/rtx5070_20261230_w4a16_correctness.txt) and [NCU counters](./triton/rtx5070_20261230_w4a16_128x4096x4096_ncu.csv)
- GPU state [before](./combined/rtx5070_20261230_five_trial_environment_before.txt) and [after](./combined/rtx5070_20261230_five_trial_environment_after.txt) the trials

Run [`benchmarks/profile_ncu.sh`](../benchmarks/profile_ncu.sh) from the repository root to reproduce the event runs and matched counters. Set `GPU_TAG`, `SIZE`, `ITERATIONS`, `RMS_ROWS`, `RMS_WIDTH`, `W4_M`, `W4_K`, and `W4_N` as needed; use `W4_M=16` for the decode-like shape. On Windows, use Git Bash from a Visual Studio Developer shell.
