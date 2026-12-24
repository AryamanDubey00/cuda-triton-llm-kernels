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

- [1024 CUDA-event benchmark](./rtx5070_gemm_1024_benchmark.txt)
- [1024 naive NCU metrics](./rtx5070_gemm_1024_naive_ncu.csv)
- [1024 tiled NCU metrics](./rtx5070_gemm_1024_tiled_ncu.csv)
- [4096 CUDA-event benchmark and FP64 drift](./rtx5070_gemm_4096_benchmark.txt)
