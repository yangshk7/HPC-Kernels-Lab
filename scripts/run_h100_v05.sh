#!/usr/bin/env bash
set -euo pipefail

# End-to-end reproducible NVIDIA H100 runner for HPC-Kernels-Lab v0.5:
#   1. Compile native CUDA C++20/C++17 extension (all 18 launchers across 10 .cu modules)
#   2. Verify all 18 CUDA launchers + 13 Triton kernels against pure-NumPy FP64 oracles
#   3. Benchmark the 3 flagship GPU operators (FlashDecoding, PagedAttention, FP8 GEMM)
#   4. Optionally collect Nsight Compute (ncu) SM/DRAM throughput metrics (non-fatal)

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export PYTHONPATH="${REPO_ROOT}/src:${PYTHONPATH:-}"

OUT_DIR="${REPO_ROOT}/benchmarks/results/h100"
mkdir -p "${OUT_DIR}"

echo "[H100 v0.5] Repo root: ${REPO_ROOT}"
echo "[H100 v0.5] Python: ${PYTHON_BIN} | TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}"

echo "[H100 v0.5] Step 1/4: Building native CUDA extension (setup_cuda.py)..."
"${PYTHON_BIN}" setup_cuda.py build_ext --inplace

echo "[H100 v0.5] Step 2/4: Running full 18-launcher + 13-Triton GPU numerical self-test..."
"${PYTHON_BIN}" scripts/gpu_selftest.py --json-out "${OUT_DIR}/gpu_selftest.json"

echo "[H100 v0.5] Step 3/4: Running 3-flagship live H100 GPU benchmark suite..."
"${PYTHON_BIN}" benchmarks/run_gpu_flagship.py \
  --require-cuda-ext \
  --json-out "${OUT_DIR}/flagship_benchmarks.json" \
  --md-out "${OUT_DIR}/flagship_benchmarks.md"

echo "[H100 v0.5] Step 4/4: Optional Nsight Compute (ncu) SM/DRAM Roofline throughput check..."
if command -v ncu >/dev/null 2>&1; then
  if ncu --metrics sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed \
    --target-processes all \
    --launch-count 6 \
    "${PYTHON_BIN}" benchmarks/run_gpu_flagship.py --smoke --warmup 1 --iters 1 \
    >"${OUT_DIR}/ncu_roofline.txt" 2>&1; then
    echo "[H100 v0.5] Saved Nsight Compute metrics to ${OUT_DIR}/ncu_roofline.txt"
  else
    echo "[H100 v0.5] ncu returned non-zero (container likely lacks CAP_SYS_ADMIN / GPU perf counters); continuing cleanly."
  fi
else
  echo "[H100 v0.5] ncu not found on PATH; skipping optional hardware counter capture."
fi

echo "[H100 v0.5] Complete. Artifacts written under ${OUT_DIR}/"
