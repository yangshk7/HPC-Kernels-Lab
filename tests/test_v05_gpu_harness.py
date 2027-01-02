"""Tests for HPC-Kernels-Lab v0.5 CUDA-first GPU harness, Ascend C demotion, and H100 runner scripts."""

from __future__ import annotations

import math
import re
import subprocess
import sys
from pathlib import Path

import hpc_kernels
from hpc_kernels.core import analyze_roofline, list_kernels

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_v05_version_consistency() -> None:
    assert hpc_kernels.__version__ == "0.5.0"
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    setup_cuda = (REPO_ROOT / "setup_cuda.py").read_text(encoding="utf-8")
    assert 'version = "0.5.0"' in pyproject
    assert 'version="0.5.0"' in setup_cuda


def test_ascendc_demoted_to_uncompiled_design_notes() -> None:
    assert not (REPO_ROOT / "csrc" / "ascendc").exists(), "csrc/ascendc/ must be deleted in v0.5"

    notes_dir = REPO_ROOT / "docs" / "ascend_design_notes"
    assert notes_dir.is_dir()
    readme_path = notes_dir / "README.md"
    assert readme_path.is_file()
    assert (notes_dir / "fused_rmsnorm_ascendc.cpp").is_file()
    assert (notes_dir / "fused_keys_cubic_ascendc.cpp").is_file()

    readme_text = readme_path.read_text(encoding="utf-8")
    assert "Design Notes Only" in readme_text
    assert "Uncompiled" in readme_text
    assert "no CANN hardware verification" in readme_text


def test_setup_cuda_and_bindings_h100_hardening() -> None:
    setup_src = (REPO_ROOT / "setup_cuda.py").read_text(encoding="utf-8")
    assert "TORCH_CUDA_ARCH_LIST" in setup_src
    assert '"-std=c++20"' in setup_src
    assert '"-std=c++17"' in setup_src
    assert 'package_dir={"": "src"}' in setup_src
    assert '"--use_fast_math"' not in setup_src

    bindings_src = (REPO_ROOT / "csrc" / "bindings.cpp").read_text(encoding="utf-8")
    assert "c10::optional" not in bindings_src
    assert "std::optional" in bindings_src
    assert "#include <optional>" in bindings_src
    assert "#include <cmath>" in bindings_src
    assert "CUDAGuard" in bindings_src
    assert "flash_decoding_splitk_f32" in bindings_src
    assert "flash_decoding_reduce_f32" in bindings_src
    assert "tiled_gemm_vec4_f32" in bindings_src

    declared = set(re.findall(r"\b(launch_[a-zA-Z0-9_]+)\s*\(", bindings_src))
    assert len(declared) == 18


def test_gpu_selftest_list_only_enumerates_all_18_launchers_and_all_triton_kernels() -> None:
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "gpu_selftest.py"), "--list-only"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

    bindings_src = (REPO_ROOT / "csrc" / "bindings.cpp").read_text(encoding="utf-8")
    expected_launchers = sorted(set(re.findall(r"\b(launch_[a-zA-Z0-9_]+)\s*\(", bindings_src)))
    assert len(expected_launchers) == 18
    for sym in expected_launchers:
        assert f"`{sym}`" in proc.stdout, f"gpu_selftest.py --list-only missing CUDA launcher {sym}"

    expected_triton = sorted(k for k in list_kernels() if k.endswith("/triton"))
    assert len(expected_triton) >= 13
    for key in expected_triton:
        assert f"`{key}`" in proc.stdout, f"gpu_selftest.py --list-only missing Triton kernel {key}"

    # Verify --allow-skip exits 0 cleanly on CPU-only hosts.
    skip_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "gpu_selftest.py"), "--allow-skip"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert skip_proc.returncode == 0, f"stderr:\n{skip_proc.stderr}\nstdout:\n{skip_proc.stdout}"


def test_run_gpu_flagship_cli_help_and_list_only_on_cpu() -> None:
    help_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "run_gpu_flagship.py"), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--smoke" in help_proc.stdout
    assert "--json-out" in help_proc.stdout
    assert "--md-out" in help_proc.stdout

    list_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "benchmarks" / "run_gpu_flagship.py"), "--list-only"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert list_proc.returncode == 0, list_proc.stderr
    assert "FlashDecoding" in list_proc.stdout
    assert "PagedAttention" in list_proc.stdout
    assert "FP8" in list_proc.stdout


def test_run_h100_v05_shell_script_unix_lf_and_pipeline_steps() -> None:
    sh_path = REPO_ROOT / "scripts" / "run_h100_v05.sh"
    assert sh_path.is_file()
    raw = sh_path.read_bytes()
    assert b"\r\n" not in raw, "scripts/run_h100_v05.sh must use Unix LF line endings only"
    assert raw.startswith(b"#!/usr/bin/env bash\n")

    text = raw.decode("utf-8")
    assert "TORCH_CUDA_ARCH_LIST" in text
    assert "setup_cuda.py build_ext --inplace" in text
    assert "scripts/gpu_selftest.py" in text
    assert "benchmarks/run_gpu_flagship.py" in text
    assert "ncu" in text


def test_roofline_supports_fp8_hopper_precision() -> None:
    rf = analyze_roofline(
        flops=1512e12,
        bytes_moved=1512e9,
        elapsed_ms=1000.0,
        hardware="H100_PCIE",
        precision="fp8",
    )
    assert rf.regime == "compute-bound"
    assert math.isclose(rf.roofline_ceiling_tflops, 1512.0, rel_tol=1e-9)
    assert math.isclose(rf.roofline_efficiency_pct, 100.0, rel_tol=1e-9)
