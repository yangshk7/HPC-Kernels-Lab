#!/usr/bin/env bash
set -euo pipefail

# Reproducible NVIDIA H100 benchmark & Roofline runner.
# Execute on a Linux GPU host after `pip install -e ".[dev,gpu]"`.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

HARDWARE_PRESET="${HPC_KERNELS_HARDWARE:-H100_PCIE}"

echo "[H100 Bench] Running hard gate check (ruff + pytest + decoupling)..."
python scripts/gate_check.py

echo "[H100 Bench] Environment summary:"
python -c "import torch, triton; print('PyTorch:', torch.__version__, 'Triton:', triton.__version__, 'CUDA:', torch.cuda.is_available(), 'Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

echo "[H100 Bench] Running CPU/Analytical/GPU Triton benchmark suite (preset=${HARDWARE_PRESET})..."
python benchmarks/run_benchmarks.py --hardware "${HARDWARE_PRESET}" --json-out benchmarks/latest_h100_report.json

echo "[H100 Bench] Done. Optional Nsight Compute Roofline capture:"
echo "  ncu --set full --section SpeedOfLight_RooflineChart -o hpc_kernels_roofline python benchmarks/run_benchmarks.py --hardware ${HARDWARE_PRESET}"
