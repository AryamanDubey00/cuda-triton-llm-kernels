# Results

This directory collects benchmark outputs and analysis from the repository's CUDA and Triton kernel work. Reports are organized by experiment; this page documents one CUDA GEMM case study comparing the naive and shared-memory tiled implementations.

## CUDA GEMM: Naive vs. Tiled

### Summary

The first shared-memory tiled kernel improves the 1024x1024x1024 FP32 GEMM latency by about 1.36x over the naive global-memory kernel. NCU shows an 8x reduction in L1/TEX global-load request bytes. DRAM read traffic, however, remains about the same for this shape, indicating that the repeated accesses in the naive kernel are largely served by cache rather than repeatedly fetched from DRAM.

The measured FP64 drift at 4096 is not, by itself, evidence of a kernel bug: on the recorded seeded input, both custom kernels match PyTorch FP32 exactly while both differ from the FP64 reference by the same maximum amount.

### Test Setup

- GPU: NVIDIA GeForce RTX 5070 Laptop GPU, compute capability 12.0
- Driver: 576.76
- CUDA toolkit: 12.9
- PyTorch: 2.9.1+cu128
- Nsight Compute: 2025.2.1.0
- Input type: contiguous FP32
- Benchmark seed: 0
- Main comparison: M=N=K=1024
- CUDA-event timing: 100 iterations; reported latency is the batch time divided by the iteration count
- NCU: one filtered kernel launch per process, with identical dimensions and dtype

The GPU was at 0% utilization before the capture; Brave held about 402 MiB of GPU memory. Browser audio itself is usually a minor compute load, but avoiding active browser/video work is still preferable for repeatable measurements.

### CUDA-Event Results

| Kernel | Mean latency | Throughput |
|---|---:|---:|
| Naive | 1.557 ms | 1378.9 GFLOP/s |
| Tiled | 1.147 ms | 1872.1 GFLOP/s |

This is a 1.36x speedup, or about 26% lower latency, for the tiled kernel on this shape.

### Nsight Compute Results

The profiler duration is longer than the CUDA-event timing because NCU instruments and replays the kernel to collect counters. Compare the naive and tiled NCU values with each other, and the CUDA-event values with each other; do not treat the two timing methods as interchangeable.

| Metric | Naive | Tiled | Interpretation |
|---|---:|---:|---|
| NCU kernel duration | 4.357 ms | 3.170 ms | Tiled is about 1.37x faster under the same NCU capture |
| L1/TEX global-load request bytes | 4,294,967,296 B (4 GiB) | 536,870,912 B (512 MiB) | Tiling reduces requested global-load traffic by 8x |
| L1/TEX global-store request bytes | 4,194,304 B (4 MiB) | 4,194,304 B (4 MiB) | Both write the same FP32 output |
| DRAM bytes read | 8,418,560 B | 8,423,680 B | Nearly identical; close to one read of the A and B inputs |
| DRAM bytes written during the kernel | 0 B | 0 B | This does not mean there were no stores; the L1/TEX store counter records 4 MiB for each kernel |
| L1/TEX throughput | 94.39% of peak | 96.95% of peak | Both heavily use the L1/TEX pipeline |
| Shared-memory read wavefront utilization | 0% | 48.39% of peak | The tiled kernel uses shared memory for operand reuse |
| Shared-memory write wavefront utilization | 0% | 4.03% of peak | The tiled kernel cooperatively fills shared tiles |

The global-load-request metric is traffic requested through L1/TEX, not DRAM traffic. The large difference there, alongside nearly unchanged DRAM reads, suggests the naive kernel repeatedly requests operands that are being served from cache. Tiling reduces those requests and improves latency, but at 1024 the working set does not cause a corresponding reduction in off-chip reads.

The DRAM write counter measures writes reaching DRAM during the profiled kernel. The output stores can remain in cache and be written back later, so interpret it alongside the nonzero L1/TEX global-store count.

### Numerical Drift and Correctness

All comparisons below use the benchmark's deterministic seed and FP32 inputs:

- At 1024, each kernel's maximum absolute error against the FP64 reference is `2.083e-4`; maximum difference from PyTorch FP32 is `2.136e-4`.
- At 4096, each kernel's maximum absolute error against the FP64 reference is `1.107e-3`, while the custom outputs match PyTorch FP32 exactly for that input.
- At 2048, the naive kernel's strict `torch.allclose(rtol=1e-4, atol=1e-4)` check fails for 17 of 4,194,304 outputs. Its maximum absolute difference from PyTorch is `5.798e-4`; maximum absolute errors against FP64 are `5.372e-4` for naive and `1.937e-4` for PyTorch.

These results reflect FP32 accumulation order: the naive kernel accumulates sequentially, while cuBLAS may use a different blocked reduction. Small disagreements, especially for near-zero outputs, are expected even when indexing is correct. The 4096 result is a useful example of why FP64 drift should be recorded alongside tiled results rather than treated alone as proof of a defect.

A temporary FP64-accumulator experiment improved mathematical accuracy, but made the 512 kernels roughly 12–16x slower and still did not guarantee the strict comparison against PyTorch FP32. It was reverted; the current kernels keep FP32 accumulation. The acceptance check remains useful for finding outliers, but at larger K it should be interpreted alongside the FP64 reference and error scale.

### Why This Baseline Matters

This comparison isolates the first optimization step before adding register blocking or bank-conflict work. Tiling clearly reduces L1/TEX global-load requests and improves latency, while the similar DRAM-read counts show that cache reuse already helps the naive kernel at 1024. This distinction helps identify what a later optimization actually improves: global-load instruction/request pressure, shared-memory behavior, or off-chip bandwidth.

For the next kernel iteration, keep the same input seed, shape, dtype, event-timing method, NCU metric list, and kernel filtering. Also profile a larger shape with NCU to see whether the DRAM-traffic relationship changes once the working set is larger.

### Reproduce

From the repository root, run `benchmarks/profile_ncu.sh`. It runs the paired event benchmark and captures one NCU launch for each kernel, saving the benchmark output and CSVs here. Set `SIZE`, `ITERATIONS`, and `GPU_TAG` to customize the run.

On Windows, invoke the script from a Visual Studio Developer shell using Git Bash; see the [profiling instructions](../README.md#2-capture-nsight-compute-ncu-counters).

### Captured Files

These four files are the original pre-ablation baseline, retained for context. The dated ablation files below are the matched three-kernel comparison; use those rather than mixing these older runs into the same timing table.

- [1024 CUDA-event benchmark](./rtx5070_gemm_1024_benchmark.txt)
- [1024 naive NCU metrics](./rtx5070_gemm_1024_naive_ncu.csv)
- [1024 tiled NCU metrics](./rtx5070_gemm_1024_tiled_ncu.csv)
- [4096 CUDA-event benchmark and FP64 drift](./rtx5070_gemm_4096_benchmark.txt)

## Matched 1024³ Three-Kernel Ablation

This fresh run adds `bank_free_2d` to the naive → tiled comparison and reports `torch.matmul` as a cuBLAS ceiling. All event timings use the same FP32 input tensors, seed, 100 measured iterations, and five warmups. NCU captured one matching kernel launch per process with the same shape and metric set. The GPU was idle at 0% utilization before profiling, with 241 MiB in use and Brave processes present.

| Kernel | CUDA-event latency | GFLOP/s | NCU kernel time |
|---|---:|---:|---:|
| Naive | 1.673 ms | 1283.2 | 4.340 ms |
| Tiled | 1.228 ms | 1748.8 | 3.170 ms |
| Bank-free 2D | 0.545 ms | 3939.1 | 1.249 ms |
| `torch.matmul` / cuBLAS | 0.235 ms | 9151.3 | — |

The recorded naive and tiled times are somewhat faster than the earlier 1.717 ms and 1.247 ms samples. Use the same-run rows above for the ablation; clock and run-to-run variation make cross-run timing comparisons less reliable.

| Kernel | L1/TEX global-load requests | DRAM read / write | Shared read / write wavefront utilization | L1/TEX throughput | Active warps | Registers/thread | Local-memory load / store |
|---|---:|---:|---:|---:|---:|---:|---:|
| Naive | 4,294,967,296 B | 8,410,112 / 0 B | 0% / 0% | 94.36% | 97.70% | 36 | 0 / 0 B |
| Tiled | 536,870,912 B | 8,394,752 / 0 B | 48.39% / 4.03% | 96.97% | 97.83% | 38 | 0 / 0 B |
| Bank-free 2D | 268,435,456 B | 8,396,032 / 0 B | 62.64% / 5.65% | 85.00% | 92.79% | 40 | 0 / 0 B |

The L1/TEX LSU bank-conflict counters (read / write) were 32,945,124 / 34,124 for naive, 4,089,419 / 41,045 for tiled, and 27,199 / 216,844 for bank-free 2D. These counters are aggregate LSU conflicts, not a shared-memory-only counter; interpret them alongside the shared-wavefront metrics rather than as a direct measurement of shared-memory bank conflicts.

The L1/TEX global-store request counter records 8,388,608 B for bank-free 2D versus a 4 MiB output tensor. Treat this as request-pipeline traffic, not as unique output payload or DRAM write traffic; NCU measured 0 DRAM write bytes during each kernel.

Bank-free 2D is 2.25× faster than tiled in CUDA-event timing and halves the L1/TEX global-load request bytes, while DRAM reads stay effectively unchanged. This is consistent with the 2×2 per-thread register tile reusing loaded values and reducing per-output global requests. It is not evidence that bank-conflict reduction alone caused the speedup: the aggregate read conflicts decrease sharply, write conflicts increase, L1/TEX throughput falls, and active warps are lower. Static shared-memory allocation grows from 2,048 bytes/block for tiled to 8,320 bytes/block for bank-free 2D because of its larger tile and padded B layout. The register count rises from 38 to 40/thread; local-memory traffic is zero, so there are no observed spills. `torch.matmul` remains about 2.3× faster than this custom kernel.

### Correctness and Sanitizer

The bank-free kernel matched both `gemm_tiled` and `torch.matmul` at `257×193×131`, `35×67×49`, and `4096×4096×4096` using `rtol=1e-4, atol=1e-4`. At 4096, the custom result exactly matched both references for this seeded input, and all three had maximum absolute drift `1.107e-3` from the FP64 reference. Compute Sanitizer memcheck reported zero errors on the two odd-sized cases.

### Matched Capture Files

- [Ablation summary CSV](./rtx5070_20261225_gemm_1024_ablation.csv)
- [CUDA-event timing and GFLOP/s](./rtx5070_20261225_gemm_1024_benchmark.txt)
- [Naive NCU metrics](./rtx5070_20261225_gemm_1024_naive_ncu.csv)
- [Tiled NCU metrics](./rtx5070_20261225_gemm_1024_tiled_ncu.csv)
- [Bank-free 2D NCU metrics](./rtx5070_20261225_gemm_1024_bank_free_2d_ncu.csv)
- [4096 and odd-shape correctness output](./rtx5070_20261225_gemm_bank_free_correctness.txt)
- [Odd-shape Compute Sanitizer output](./rtx5070_20261225_gemm_bank_free_memcheck.txt)

## Fused Triton RMSNorm + Residual Add

The Triton operator fuses residual addition, row-wise RMS reduction, normalization, and scale multiplication. It returns both the normalized values and the summed residual, so the residual path does not require a separate add kernel. The implementation uses FP32 accumulation for the reduction and supports FP16, BF16, and FP32 tensors.

### Correctness and Bandwidth

Validation passed for widths 513 and 4096 with FP16, BF16, and FP32 inputs. This run used PyTorch 2.9.1+cu128 and Triton 3.9.0 on Windows. The measured bandwidth case used 4096 rows × 4096 values per row, FP16, seed 0, ten warmups, and 500 CUDA-event iterations. `torch.nn.functional.rms_norm` after a separate residual add is the eager baseline.

| Implementation | Latency | Logical effective bandwidth |
|---|---:|---:|
| Fused Triton | 0.4023 ms | 333.7 GB/s (86.9% of nominal DRAM ceiling) |
| PyTorch eager | 0.4904 ms | 273.7 GB/s minimum logical traffic |

The minimum-payload estimate counts one read each of the two input tensors, one write each of the normalized and merged-residual outputs, and one weight vector: 134,225,920 bytes per invocation. It is a useful effective-bandwidth comparison, not a measured DRAM byte count; the kernel loads the weight vector per row, caching may serve those repeated loads, and the eager implementation creates additional intermediate traffic.

The RTX 5070 Laptop GPU has a 128-bit memory interface and 24-Gbps GDDR7 ([specification](https://www.techpowerup.com/gpu-specs/nvidia-geforce-rtx-5070-mobile.b13089)); the nominal ceiling is `24 Gbit/s × 128 / 8 = 384 GB/s` (decimal). The event-derived 333.7 GB/s is therefore about 86.9% of that theoretical interface ceiling. Nsight Compute could not collect physical DRAM counters in this run because the driver returned `ERR_NVGPUCTRPERM`; no claim about measured DRAM bandwidth is made.

### Decode-Like GEMM Shape Check

A single shape-shift check used `M=16, K=N=4096`, seed 0, and 20 timed iterations. The custom kernels passed the FP32 dot-product error-bound validation. Results show the larger 2D tile no longer improves over the 16×16 tiled kernel when M is skinny:

| Kernel | Latency | GFLOP/s |
|---|---:|---:|
| Naive | 0.577 ms | 930.4 |
| Tiled | 0.414 ms | 1296.4 |
| Bank-free 2D | 0.417 ms | 1288.4 |
| `torch.matmul` / cuBLAS | 0.249 ms | 2160.3 |

This is one shape check, not a tuning sweep. It suggests that the wider bank-free tile's benefit on square GEMM does not carry over automatically when the M dimension is small.

### Captures

- [RMSNorm CUDA-event benchmark](./rtx5070_20261228_rmsnorm_res_4096x4096.txt)
- [RMSNorm correctness checks](./rtx5070_20261228_rmsnorm_res_correctness.txt)
- [Decode-like GEMM check](./rtx5070_20261228_gemm_decode_shape.txt)
