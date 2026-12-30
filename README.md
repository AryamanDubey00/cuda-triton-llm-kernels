# CUDA / Triton Kernels & Memory-Hierarchy Profiling

On-silicon GPU performance engineering and PyTorch extension benchmarks built for **observability, Roofline trade-offs, and memory-hierarchy profiling**. This repository implements a progressive ladder of custom CUDA C++ GEMM kernels (`naive` → `tiled` → `bank-conflict-free / 2D register-blocked`) alongside targeted Triton inference kernels, comparing every step against `cuBLAS` (`torch.matmul`) using NVIDIA Nsight Compute (`ncu`).

> **Philosophy:** In production, you almost always use vendor libraries like `cuBLAS` or `CUTLASS` for standard GEMMs. Custom kernels here exist to expose *why* hardware bottlenecks happen—DRAM bandwidth saturation, uncoalesced accesses, shared-memory bank conflicts, warp stalls, and numerical drift—with reproducible before/after profiler evidence.

Feel free to clone, fork, adapt, and run these benchmarks on your own GPU.

---

## What's Inside

```text
.
├── cuda/
│   ├── gemm_naive.cu           # Global-memory FP32 baseline
│   ├── gemm_tiled.cu           # Shared-memory tiled GEMM (edge-padded for non-multiples)
│   ├── gemm_bank_free_2d.cu    # Shared-memory padding/swizzling + 2D register blocking
│   └── binding.cpp             # PyTorch C++ extension validation & launch glue
├── triton_kernels/
│   ├── fused_rmsnorm_res.py    # Fused RMSNorm + residual add (memory-bandwidth bound)
│   └── w4a16_matmul.py         # Fused signed-INT4 weight decode + FP16-activation GEMM
├── benchmarks/
│   ├── bench_gemm.py           # Correctness, FP64 drift checks, CUDA Event timing, GFLOP/s
│   ├── bench_triton.py         # Fused RMSNorm correctness and eager-baseline bandwidth
│   ├── bench_w4a16.py          # W4A16 reference checks, timing, and memory comparison
│   └── profile_ncu.sh          # Reproducible Nsight Compute capture script
└── results/
    ├── cuda_gemm/              # CUDA GEMM runs, correctness, and NCU captures
    ├── triton/                 # RMSNorm and W4A16 runs and NCU captures
    └── combined/               # Cross-kernel trials and environment snapshots

```

### Hardware Fit

Individual layer and matrix benchmarks are sized to run comfortably inside **8 GB VRAM**, making it accessible on laptop and consumer GPUs as well as datacenter cards.

---

## Prerequisites & Setup

### Reference Environment

* **GPU:** NVIDIA RTX 5070 (Blackwell, `sm_120`, 8 GB VRAM) — *other NVIDIA GPUs work by adjusting `-arch=sm_XX`*
* **CUDA Toolkit:** `12.9` (`nvcc`)
* **Profiler:** NVIDIA Nsight Compute `2025.2.1.0` (`ncu`)
* **Python:** `3.10+` with PyTorch `2.9.1+cu128` and `numpy`
* **Host C++ Compiler:** `g++` (Linux/WSL2) or MSVC `cl.exe` (Windows)

### Quick Install

1. **Clone the repository and create a virtual environment:**
```bash
git clone [https://github.com/](https://github.com/)AryamanDubey00/cuda-triton-llm-kernels.git
cd cuda-triton-llm-kernels
python -m venv .venv

```


Activate it:
* **Linux / WSL2:** `source .venv/bin/activate`
* **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`


2. **Install PyTorch (with CUDA) and NumPy:**
```bash
pip install --index-url [https://download.pytorch.org/whl/cu128](https://download.pytorch.org/whl/cu128) torch
pip install numpy
```

For Triton kernels, install the platform-specific package:

```bash
# Windows
pip install triton-windows

# Linux
pip install triton
```

*(Adjust the wheel index to match your local CUDA/driver version.)*
3. **Verify your GPU and tooling:**
```bash
nvcc --version
ncu --version
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"

```



> **Windows tip:** Ensure `nvcc`, `ncu`, and MSVC (`cl.exe` via Developer PowerShell or `PATH`) are accessible before compiling extensions. Pass `-lineinfo` (and avoid `-G` device-debug flags) when profiling with `ncu`.

---

## Running Benchmarks & Profiling

### 1. Build & Benchmark GEMM Kernels

The benchmark script compiles the CUDA extension via `torch.utils.cpp_extension.load`, runs correctness checks, and measures CUDA-event latency and GFLOP/s against `torch.matmul`:

```bash
python benchmarks/bench_gemm.py

```

### 2. Capture Nsight Compute (`ncu`) Counters

```bash
bash benchmarks/profile_ncu.sh

```

This runs the event benchmark and captures one matching Nsight Compute kernel launch for each implementation. The CSVs under `results/` include kernel duration, global-load/store requests, DRAM reads/writes, L1/TEX throughput, and shared-memory wavefront utilization. Set `SIZE`, `ITERATIONS`, or `GPU_TAG` to customize the run.

The same script also benchmarks and profiles fused RMSNorm and W4A16. Configure their shapes with `RMS_ROWS`, `RMS_WIDTH`, `W4_M`, `W4_K`, and `W4_N`.

On Windows, run this from a Visual Studio Developer shell using **Git Bash**. For example, from the repository root:

```cmd
"C:\Program Files\Git\bin\bash.exe" benchmarks/profile_ncu.sh
```

The `bash` command may resolve to WSL instead, which requires an installed Linux distribution.

### 3. Benchmark the Fused Triton Operator

Run the fused RMSNorm + residual-add correctness checks and a memory-bound benchmark:

```bash
python benchmarks/bench_triton.py --check
python benchmarks/bench_triton.py --rows 4096 --width 4096 --dtype fp16 --iterations 100
```

The event benchmark reports logical effective bandwidth against the GPU's nominal DRAM bandwidth; it is not a hardware counter. `profile_ncu.sh` also captures physical DRAM counters. On Windows, Triton requires the `triton-windows` package.

### 4. Benchmark W4A16

```bash
python benchmarks/bench_w4a16.py --check
python benchmarks/bench_w4a16.py --m 128 --k 4096 --n 4096 --iterations 100
```

W4A16 packs signed symmetric INT4 weights two per byte (low K index in the low nibble), groups along K in blocks of 128, and stores one FP16 scale per group and output column. The Triton kernel fuses unpacking and dequantization with the GEMM, accumulates in FP32, and returns FP16. The checker covers odd K/N, group boundaries, quantization range, a high-precision reference, and PyTorch GEMM.

> **Using Linux `perf`?** For CPU-side host overhead or companion C++ workloads, run `perf stat` on a Linux machine and keep those results separate from the GPU captures so measurements aren't mixed across hardware.

---

## Benchmarking & Verification Methodology

1. **Numerical correctness:** CUDA GEMM reports error against an FP64 reference and PyTorch FP32. W4A16 checks the quantized/dequantized weights against both an FP64 dot-product reference and PyTorch GEMM, with bounds that account for FP32 accumulation and FP16 output rounding.
2. **Timing:** `bench_gemm.py` uses 5 warmups; the Triton benchmarks use 10. Each trial reports mean CUDA-event latency over its measured iterations; result summaries use the median of five independent trials and include the mean and sample SD. GEMM reports `2 * M * N * K / seconds / 1e9`; RMSNorm's effective bandwidth is a logical-payload estimate, not physical DRAM traffic.
3. **Profiling hygiene:** Metrics are compared on identical shapes and dtypes, tagged with the exact GPU architecture and driver/toolkit versions.

---

## Roadmap

* [x] Environment verification & repository scaffold (`sm_120`, CUDA 12.9, Nsight Compute)
* [x] `gemm_naive.cu` + `binding.cpp` harness and `cuBLAS` comparison
* [x] `gemm_tiled.cu` (shared-memory tiling with edge handling)
* [x] `gemm_bank_free_2d.cu` (2D per-thread register blocking and padded shared-memory layout)
* [x] `fused_rmsnorm_res.py` (Triton fused normalization + residual add)
* [x] `w4a16_matmul.py` (group-wise signed INT4 weights, fused decode/GEMM, FP32 accumulation)
* [x] Matched 1024³ GEMM NCU captures and results analysis
* [x] Physical DRAM-counter capture for Triton RMSNorm

### W4A16 Contract

Weights are symmetric, signed two's-complement INT4 (`-8..7`), packed low-nibble-first by K. Each 128-value K group has an FP16 scale per output column (`max(abs(weight))/7`, zero for an all-zero group); there are no zero-points. Packing and quantization are explicit inputs to the fused GEMM contract, and benchmarks compare accuracy, storage, latency, and per-call PyTorch peak allocation with a dequantized FP16 `torch.matmul` baseline.

---

## Contributing & License

Issues, pull requests, and benchmark runs from other GPU architectures are welcome! If you submit results under `results/`, please include your GPU model, compute capability, CUDA/PyTorch versions, and exact matrix shapes.

Licensed under the [MIT License](https://www.google.com/search?q=LICENSE) — free to use, modify, and share with attribution.
