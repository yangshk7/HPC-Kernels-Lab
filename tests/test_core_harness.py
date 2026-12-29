"""Unit tests for HPC-Kernels-Lab core registry, Roofline model, numerical verifier, and benchmarking."""

from __future__ import annotations

import numpy as np
import pytest

from hpc_kernels.core import (
    HARDWARE_PRESETS,
    analyze_roofline,
    assert_numerical_close,
    benchmark_callable,
    compare_arrays,
    get_kernel,
    list_kernels,
    register_kernel,
    render_markdown_table,
)


def test_kernel_registry_roundtrip() -> None:
    @register_kernel(
        name="_smoke_axpy",
        domain="common",
        backend="numpy_ref",
        description="Smoke test reference kernel",
    )
    def _axpy(a: float, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return a * x + y

    key = "common/_smoke_axpy/numpy_ref"
    assert key in list_kernels("common")
    spec = get_kernel(key)
    out = spec.fn(2.0, np.array([1.0, 2.0]), np.array([3.0, 4.0]))
    assert_numerical_close(out, np.array([5.0, 8.0]), label="smoke_axpy")


def test_roofline_memory_and_compute_regimes() -> None:
    h100 = HARDWARE_PRESETS["H100_PCIE"]
    assert h100.ridge_point_fp32 > 10.0

    # Low arithmetic intensity (AI = 1 FLOP/Byte) -> strictly memory-bound on H100 PCIe
    mem_rep = analyze_roofline(
        flops=1e9,
        bytes_moved=1e9,
        elapsed_ms=1.0,
        hardware="H100_PCIE",
        precision="fp32",
    )
    assert mem_rep.regime == "memory-bound"
    assert pytest.approx(mem_rep.achieved_bandwidth_gbs, rel=1e-6) == 1000.0
    assert 40.0 < mem_rep.roofline_efficiency_pct < 60.0

    # High arithmetic intensity (AI = 1000 FLOP/Byte) -> compute-bound on H100 PCIe FP32
    comp_rep = analyze_roofline(
        flops=25.6e12,
        bytes_moved=25.6e9,
        elapsed_ms=1000.0,
        hardware="H100_PCIE",
        precision="fp32",
    )
    assert comp_rep.regime == "compute-bound"
    assert pytest.approx(comp_rep.roofline_efficiency_pct, rel=1e-6) == 50.0


def test_numerical_comparison_detects_nan_and_mismatch() -> None:
    ref = np.array([1.0 + 2.0j, -3.0 + 0.5j], dtype=np.complex128)
    ok = compare_arrays(ref + 1e-7, ref, atol=1e-5, rtol=1e-4)
    assert ok.passed and ok.all_finite and ok.cosine_sim > 0.999999

    bad_nan = np.array([np.nan, 0.0], dtype=np.float64)
    rep_nan = compare_arrays(bad_nan, np.zeros(2))
    assert not rep_nan.passed and not rep_nan.all_finite

    with pytest.raises(AssertionError):
        assert_numerical_close(np.array([1.0, 2.0]), np.array([1.0, 3.0]), atol=1e-4, rtol=1e-4)


def test_benchmark_callable_and_markdown_rendering() -> None:
    x = np.ones((64, 64), dtype=np.float32)
    res = benchmark_callable(
        "numpy_matmul_64",
        lambda: x @ x,
        warmup=2,
        iters=5,
        flops=2 * (64**3),
        bytes_moved=3 * 64 * 64 * 4,
        ref_median_ms=1.0,
    )
    assert res.median_ms > 0.0
    assert res.roofline is not None
    md = render_markdown_table([res])
    assert "| `numpy_matmul_64` |" in md
    assert "Roofline %" in md
