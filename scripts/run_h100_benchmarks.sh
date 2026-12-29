#!/usr/bin/env bash
set -euo pipefail

# Reproducible NVIDIA H100 benchmark & Roofline runner template.
# Execute on a Linux GPU host after `pip install -e ".[dev,gpu]"`.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

echo "[H100 Bench] Running gate check..."
python scripts/gate_check.py

echo "[H100 Bench] Environment summary:"
python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), 'Device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

echo "[H100 Bench] Backbone ready. Add kernel benchmark modules under benchmarks/ as kernels land."
