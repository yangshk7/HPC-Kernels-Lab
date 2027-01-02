"""Strict numerical correctness and optional PyTorch autograd gradcheck utilities."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class NumericalReport:
    """Detailed numerical error statistics comparing candidate output against a reference."""

    max_abs_err: float
    rel_l2_err: float
    cosine_sim: float
    all_finite: bool
    passed: bool


def _to_numpy(arr: Any) -> np.ndarray:
    if hasattr(arr, "detach") and hasattr(arr, "cpu"):
        return np.asarray(arr.detach().cpu().numpy())
    return np.asarray(arr)


def compare_arrays(
    candidate: Any,
    reference: Any,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> NumericalReport:
    """Compute max absolute error, relative L2 error, cosine similarity, and finiteness."""
    cand_raw = _to_numpy(candidate)
    ref_raw = _to_numpy(reference)
    target_dtype = np.complex128 if (np.iscomplexobj(cand_raw) or np.iscomplexobj(ref_raw)) else np.float64
    cand = cand_raw.astype(target_dtype)
    ref = ref_raw.astype(target_dtype)
    if cand.shape != ref.shape:
        raise ValueError(f"Shape mismatch: candidate {cand.shape} != reference {ref.shape}")

    all_finite = bool(np.all(np.isfinite(cand)) and np.all(np.isfinite(ref)))
    if not all_finite:
        return NumericalReport(
            max_abs_err=float("inf"),
            rel_l2_err=float("inf"),
            cosine_sim=float("nan"),
            all_finite=False,
            passed=False,
        )

    diff = cand - ref
    max_abs = float(np.max(np.abs(diff))) if diff.size else 0.0
    ref_norm = float(np.linalg.norm(ref.ravel()))
    diff_norm = float(np.linalg.norm(diff.ravel()))
    rel_l2 = diff_norm / max(ref_norm, 1e-12)
    cand_norm = float(np.linalg.norm(cand.ravel()))
    if ref_norm == 0.0 and cand_norm == 0.0:
        cos = 1.0
    else:
        cos = float(np.real(np.vdot(ref.ravel(), cand.ravel())) / max(ref_norm * cand_norm, 1e-12))
    passed = bool(np.allclose(cand, ref, atol=atol, rtol=rtol))
    return NumericalReport(
        max_abs_err=max_abs,
        rel_l2_err=rel_l2,
        cosine_sim=cos,
        all_finite=True,
        passed=passed,
    )


def assert_numerical_close(
    candidate: Any,
    reference: Any,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-4,
    label: str = "kernel",
) -> NumericalReport:
    """Raise ``AssertionError`` with diagnostic metrics if ``candidate`` diverges from ``reference``."""
    rep = compare_arrays(candidate, reference, atol=atol, rtol=rtol)
    if not rep.passed:
        raise AssertionError(
            f"{label} numerical check failed: max_abs={rep.max_abs_err:.3e}, "
            f"rel_l2={rep.rel_l2_err:.3e}, cos={rep.cosine_sim:.6f}, finite={rep.all_finite}"
        )
    return rep


def run_autograd_gradcheck(
    fn: Callable[..., Any],
    inputs: tuple[Any, ...],
    *,
    eps: float = 1e-6,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> bool:
    """Run ``torch.autograd.gradcheck`` when PyTorch is available."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to run autograd gradcheck.") from exc
    return bool(torch.autograd.gradcheck(fn, inputs, eps=eps, atol=atol, rtol=rtol))
