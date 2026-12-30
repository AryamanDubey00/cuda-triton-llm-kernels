#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT_DIR/.venv/Scripts/python.exe}"
SIZE="${SIZE:-1024}"
ITERATIONS="${ITERATIONS:-100}"
GPU_TAG="${GPU_TAG:-rtx5070}"
RMS_ROWS="${RMS_ROWS:-4096}"
RMS_WIDTH="${RMS_WIDTH:-4096}"
W4_M="${W4_M:-128}"
W4_K="${W4_K:-4096}"
W4_N="${W4_N:-4096}"
RESULTS_DIR="$ROOT_DIR/results"
GEMM_DIR="$RESULTS_DIR/cuda_gemm"
TRITON_DIR="$RESULTS_DIR/triton"
RESULT_PREFIX="${GPU_TAG}_gemm_${SIZE}"
RMS_PREFIX="${GPU_TAG}_rmsnorm_${RMS_ROWS}x${RMS_WIDTH}"
W4_PREFIX="${GPU_TAG}_w4a16_${W4_M}x${W4_K}x${W4_N}"
NCU_METRICS="${NCU_METRICS:-gpu__time_duration.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum,l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_global_op_st.sum,l1tex__throughput.avg.pct_of_peak_sustained_active,l1tex__data_pipe_lsu_wavefronts_mem_shared_cmd_read.sum.pct_of_peak_sustained_active,l1tex__data_pipe_lsu_wavefronts_mem_shared_cmd_write.sum.pct_of_peak_sustained_active,l1tex__data_bank_conflicts_pipe_lsu_cmd_read.sum,l1tex__data_bank_conflicts_pipe_lsu_cmd_write.sum,sm__warps_active.avg.pct_of_peak_sustained_active,tpc__average_registers_per_thread_shader_cs.ratio,l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum,l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum}"

if command -v ncu >/dev/null 2>&1; then
    NCU=ncu
elif command -v ncu.bat >/dev/null 2>&1; then
    NCU=ncu.bat
else
    echo "ncu is not available on PATH" >&2
    exit 1
fi

if [[ ! -x "$PYTHON" ]]; then
    echo "Python executable not found: $PYTHON" >&2
    exit 1
fi

mkdir -p "$GEMM_DIR" "$TRITON_DIR"
cd "$ROOT_DIR"

"$PYTHON" benchmarks/bench_gemm.py \
    --size "$SIZE" \
    --iterations "$ITERATIONS" \
    > "$GEMM_DIR/${RESULT_PREFIX}_benchmark.txt"

for kernel in naive tiled bank_free_2d; do
    csv_path="$GEMM_DIR/${RESULT_PREFIX}_${kernel}_ncu.csv"
    "$NCU" \
        --metrics "$NCU_METRICS" \
        --section LaunchStats \
        --section Occupancy \
        --kernel-name-base demangled \
        --kernel-name "regex:gemm_${kernel}_kernel" \
        --launch-count 1 \
        --csv \
        "$PYTHON" benchmarks/bench_gemm.py \
        --profile-kernel "$kernel" \
        --size "$SIZE" \
        | awk '/^"/ { print }' > "$csv_path"
done

"$PYTHON" benchmarks/bench_triton.py \
    --rows "$RMS_ROWS" \
    --width "$RMS_WIDTH" \
    --dtype fp16 \
    --iterations "$ITERATIONS" \
    > "$TRITON_DIR/${RMS_PREFIX}_benchmark.txt"
"$NCU" \
    --metrics "$NCU_METRICS" \
    --kernel-name-base demangled \
    --kernel-name "regex:_fused_rmsnorm_res_kernel" \
    --launch-count 1 \
    --csv \
    "$PYTHON" benchmarks/bench_triton.py \
    --profile-only \
    --rows "$RMS_ROWS" \
    --width "$RMS_WIDTH" \
    --dtype fp16 \
    | awk '/^"/ { print }' > "$TRITON_DIR/${RMS_PREFIX}_ncu.csv"

"$PYTHON" benchmarks/bench_w4a16.py --check \
    > "$TRITON_DIR/${GPU_TAG}_w4a16_correctness.txt"
"$PYTHON" benchmarks/bench_w4a16.py \
    --m "$W4_M" \
    --k "$W4_K" \
    --n "$W4_N" \
    --iterations "$ITERATIONS" \
    > "$TRITON_DIR/${W4_PREFIX}_benchmark.txt"
"$NCU" \
    --metrics "$NCU_METRICS" \
    --kernel-name-base demangled \
    --kernel-name "regex:_w4a16_matmul_kernel" \
    --launch-count 1 \
    --csv \
    "$PYTHON" benchmarks/bench_w4a16.py \
    --profile-only \
    --m "$W4_M" \
    --k "$W4_K" \
    --n "$W4_N" \
    | awk '/^"/ { print }' > "$TRITON_DIR/${W4_PREFIX}_ncu.csv"

echo "Benchmark and NCU CSVs saved under $GEMM_DIR and $TRITON_DIR"