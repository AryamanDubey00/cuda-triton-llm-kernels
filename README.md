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
│   └── w4a16_matmul.py         # Stretch: INT4 weights / FP16 activations dequant-GEMM
├── benchmarks/
│   ├── bench_gemm.py           # Correctness, FP64 drift checks, CUDA Event timing, GFLOP/s
│   ├── bench_triton.py         # Comparisons against PyTorch eager / torch.compile
│   └── profile_ncu.sh          # Reproducible Nsight Compute capture script
└── results/                    # Saved ncu CSVs, Roofline notes, and hardware-tagged outputs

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

The benchmark reports logical effective bandwidth against the GPU's nominal DRAM bandwidth; it is not a hardware DRAM counter. On Windows, Triton requires the `triton-windows` package.

> **Using Linux `perf`?** For CPU-side host overhead or companion C++ workloads, run `perf stat` on a Linux machine and store results in a machine-tagged subfolder (e.g., `results/linux_cpu/` vs. `results/rtx5070_ncu/`) so measurements aren't mixed across hardware.

---

## Benchmarking & Verification Methodology

1. **Numerical correctness & drift:** Small shapes are verified with `torch.allclose`. At larger inner dimensions (e.g., `K = 2048`), sequential FP32 accumulation naturally drifts slightly from `cuBLAS`'s blocked/tiled reduction order. Benchmarks report `max_abs_err`, relative error, and an FP64 CPU reference `(A.double() @ B.double()).float()` so indexing bugs aren't confused with floating-point non-associativity.
2. **Timing:** Each kernel runs `20–25` warmup iterations followed by `100` timed iterations using `torch.cuda.Event(enable_timing=True)`. Median latency is used to compute achieved `GFLOP/s` (`2 * M * N * K / median_sec / 1e9`).
3. **Profiling hygiene:** Metrics are compared on identical shapes and dtypes, tagged with the exact GPU architecture and driver/toolkit versions.

---

## Roadmap

* [x] Environment verification & repository scaffold (`sm_120`, CUDA 12.9, Nsight Compute)
* [ ] `gemm_naive.cu` + `binding.cpp` harness & `cuBLAS` baseline
* [ ] `gemm_tiled.cu` (shared-memory tiling with edge-tile handling)
* [ ] `gemm_bank_free_2d.cu` (bank-conflict elimination & 2D register blocking)
* [ ] `fused_rmsnorm_res.py` (Triton fused normalization + residual add)
* [ ] *Stretch:* `w4a16_matmul.py` (INT4/FP16 dequant-GEMM in Triton)
* [ ] Saved `ncu` CSVs & Roofline analysis write-up under `results/`

---

## Contributing & License

Issues, pull requests, and benchmark runs from other GPU architectures are welcome! If you submit results under `results/`, please include your GPU model, compute capability, CUDA/PyTorch versions, and exact matrix shapes.

Licensed under the [MIT License](https://www.google.com/search?q=LICENSE) — free to use, modify, and share with attribution.
