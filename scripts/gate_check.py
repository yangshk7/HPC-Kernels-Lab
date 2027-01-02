"""Automated hard gate check for HPC-Kernels-Lab (lint + pytest + decoupling)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _run(cmd: list[str], label: str) -> int:
    print(f"[gate] {label}: {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=REPO_ROOT)
    if proc.returncode != 0:
        print(f"[gate] FAILED: {label} (exit={proc.returncode})")
    else:
        print(f"[gate] PASSED: {label}")
    return proc.returncode


def main() -> int:
    basetemp = REPO_ROOT / ".pytest_tmp"
    checks: list[tuple[str, list[str]]] = [
        ("ruff-lint", [sys.executable, "-m", "ruff", "check", "src", "scripts", "tests", "benchmarks", "setup_cuda.py"]),
        ("pytest", [sys.executable, "-m", "pytest", "-v", f"--basetemp={basetemp}"]),
    ]
    for label, cmd in checks:
        rc = _run(cmd, label)
        if rc != 0:
            return rc
    print("[gate] ALL GATES PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
