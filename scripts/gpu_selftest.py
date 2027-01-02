"""Comprehensive GPU numerical self-test for all 18 native CUDA launchers and all Triton kernels.

Verifies every compiled CUDA C++ launcher in ``hpc_kernels._cuda_ext`` and every registered
Triton kernel in ``hpc_kernels`` against pure-NumPy FP64 reference oracles on CUDA.

Usage:
    # Inspect complete check inventory on any CPU host (no CUDA required):
    python scripts/gpu_selftest.py --list-only

    # Run full GPU self-test on an NVIDIA CUDA host:
    python scripts/gpu_selftest.py --json-out benchmarks/results/h100/gpu_selftest.json

    # Allow clean exit=0 skip on CPU-only CI hosts:
    python scripts/gpu_selftest.py --allow-skip
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import hpc_kernels  # noqa: E402
from hpc_kernels.common import (  # noqa: E402
    build_rope_cos_sin,
    flash_attention_triton,
    flash_decoding_splitk_numpy_ref,
    flash_decoding_triton,
    fp8_block_gemm_numpy_ref,
    fp8_block_gemm_triton,
    gemm_numpy_ref,
    gemm_triton,
    online_softmax_backward_numpy_ref,
    online_softmax_numpy_ref,
    online_softmax_triton,
    paged_attention_numpy_ref,
    paged_attention_triton,
    quantize_fp8_blockwise,
    quantize_per_channel_int8,
    rmsnorm_backward_numpy_ref,
    rmsnorm_numpy_ref,
    rmsnorm_triton,
    rope_backward_numpy_ref,
    rope_numpy_ref,
    rope_triton,
    standard_attention_numpy_ref,
    swiglu_backward_numpy_ref,
    swiglu_numpy_ref,
    swiglu_triton,
    w8a8_gemm_numpy_ref,
    w8a8_gemm_triton,
)
from hpc_kernels.core import NumericalReport, compare_arrays, list_kernels  # noqa: E402
from hpc_kernels.diff_sar import (  # noqa: E402
    backprojection_backward_numpy_ref,
    backprojection_numpy_ref,
    backprojection_triton,
    keys_cubic_interp_backward_numpy_ref,
    keys_cubic_interp_numpy_ref,
    keys_cubic_interp_triton,
    synthesize_point_target_echo,
    weighted_laplacian_2d_numpy_ref,
    weighted_laplacian_2d_triton,
)


@dataclass(frozen=True)
class CheckResult:
    """Numerical self-test outcome for a single CUDA launcher or Triton kernel."""

    kernel: str
    backend: str
    shape: str
    max_abs_err: float
    rel_l2_err: float
    cosine_sim: float
    all_finite: bool
    status: str  # "PASS" | "FAIL"
    detail: str = ""


@dataclass(frozen=True)
class CheckSpec:
    """Declarative specification for one GPU self-test entry."""

    kernel: str
    backend: str  # "cuda_cpp" | "triton"
    shape: str
    runner: Callable[[Any, Any], CheckResult]


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return "unknown"


def _combine_reports(
    kernel: str,
    backend: str,
    shape: str,
    reports: list[tuple[str, NumericalReport]],
) -> CheckResult:
    worst_abs = max(r.max_abs_err for _, r in reports)
    worst_l2 = max(r.rel_l2_err for _, r in reports)
    min_cos = min(r.cosine_sim for _, r in reports)
    all_fin = all(r.all_finite for _, r in reports)
    passed = all(r.passed for _, r in reports)
    failed_parts = [name for name, r in reports if not r.passed]
    detail = "" if passed else f"failed: {', '.join(failed_parts)}"
    return CheckResult(
        kernel=kernel,
        backend=backend,
        shape=shape,
        max_abs_err=float(worst_abs),
        rel_l2_err=float(worst_l2),
        cosine_sim=float(min_cos),
        all_finite=bool(all_fin),
        status="PASS" if passed else "FAIL",
        detail=detail,
    )


def _flash_decoding_stage1_oracle(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    num_splits: int,
    scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact FP64 Stage-1 Split-K partials (partial_out, partial_m, partial_l)."""
    batch, num_heads, head_dim = q.shape
    num_kv_heads, kv_len = k.shape[1], k.shape[2]
    gqa_group = num_heads // num_kv_heads
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)

    partial_out = np.zeros((batch, num_heads, num_splits, head_dim), dtype=np.float64)
    partial_m = np.full((batch, num_heads, num_splits), -np.inf, dtype=np.float64)
    partial_l = np.zeros((batch, num_heads, num_splits), dtype=np.float64)
    split_len = (kv_len + num_splits - 1) // num_splits

    for b in range(batch):
        for h in range(num_heads):
            kv_h = h // gqa_group
            for s in range(num_splits):
                start = s * split_len
                end = min(kv_len, start + split_len)
                if start >= end:
                    continue
                scores = (k64[b, kv_h, start:end] @ q64[b, h]) * scale
                m_s = float(np.max(scores))
                p_exp = np.exp(scores - m_s)
                l_s = float(np.sum(p_exp))
                partial_m[b, h, s] = m_s
                partial_l[b, h, s] = l_s
                partial_out[b, h, s] = (p_exp @ v64[b, kv_h, start:end]) / l_s
    return partial_out, partial_m, partial_l


def _make_bp_synthetic_problem(seed: int = 7001) -> dict[str, Any]:
    """Build synthetic FP32 backprojection geometry matching FP32 trigonometric conditioning."""
    rng = np.random.default_rng(seed)
    na, nr, k = 16, 64, 48
    apc_pos = np.stack(
        [
            np.linspace(-8.0, 8.0, na) + rng.uniform(-0.15, 0.15, size=na),
            np.full(na, -40.0) + rng.uniform(-0.2, 0.2, size=na),
            np.full(na, 30.0) + rng.uniform(-0.2, 0.2, size=na),
        ],
        axis=1,
    ).astype(np.float32)
    grid_xyz = np.stack(
        [
            rng.uniform(-3.0, 3.0, size=k),
            rng.uniform(-3.0, 3.0, size=k),
            rng.uniform(-0.5, 0.5, size=k),
        ],
        axis=1,
    ).astype(np.float32)
    r0, dr, wavenumber = 42.0, 0.5, 20.0
    echo_re, echo_im = synthesize_point_target_echo(
        apc_pos,
        np.array([[0.5, -0.25, 0.0]]),
        np.array([1.2 - 0.6j]),
        r0=r0,
        dr=dr,
        nr=nr,
        wavenumber=wavenumber,
        dtype=np.float32,
    )
    echo_re = (echo_re + 0.1 * rng.standard_normal((na, nr))).astype(np.float32)
    echo_im = (echo_im + 0.1 * rng.standard_normal((na, nr))).astype(np.float32)
    g_slc_re = rng.standard_normal((k,)).astype(np.float32)
    g_slc_im = rng.standard_normal((k,)).astype(np.float32)
    return {
        "echo_re": echo_re,
        "echo_im": echo_im,
        "apc_pos": apc_pos,
        "grid_xyz": grid_xyz,
        "g_slc_re": g_slc_re,
        "g_slc_im": g_slc_im,
        "r0": r0,
        "dr": dr,
        "wavenumber": wavenumber,
    }


def _make_paged_attention_problem(
    seed: int = 7002,
    *,
    batch: int = 3,
    num_heads: int = 8,
    num_kv_heads: int = 2,
    head_dim: int = 64,
    block_size: int = 16,
    ctx_lens: tuple[int, ...] = (17, 48, 35),
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    max_blocks = max(math.ceil(c / block_size) for c in ctx_lens)
    num_phys_blocks = max(32, batch * max_blocks + 8)
    q = rng.standard_normal((batch, num_heads, head_dim)).astype(np.float32)
    k_cache = rng.standard_normal((num_phys_blocks, num_kv_heads, block_size, head_dim)).astype(np.float32)
    v_cache = rng.standard_normal((num_phys_blocks, num_kv_heads, block_size, head_dim)).astype(np.float32)
    perm = rng.permutation(num_phys_blocks)
    block_tables = np.zeros((batch, max_blocks), dtype=np.int32)
    cursor = 0
    for b, clen in enumerate(ctx_lens):
        nb = math.ceil(clen / block_size)
        block_tables[b, :nb] = perm[cursor : cursor + nb]
        cursor += nb
    return {
        "q": q,
        "k_cache": k_cache,
        "v_cache": v_cache,
        "block_tables": block_tables,
        "context_lens": np.array(ctx_lens, dtype=np.int32),
        "scale": 1.0 / math.sqrt(head_dim),
    }


# ---------------------------------------------------------------------------
# 18 Native CUDA Launcher Checks (hpc_kernels._cuda_ext)
# ---------------------------------------------------------------------------


def _cuda_check_tiled_gemm_f32(torch: Any, ext: Any) -> CheckResult:
    rng = np.random.default_rng(1001)
    a = rng.standard_normal((97, 71)).astype(np.float32)
    b = rng.standard_normal((71, 83)).astype(np.float32)
    ref = gemm_numpy_ref(a, b, accumulate_fp64=True)
    out = ext.tiled_gemm_f32(torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda(), False)
    rep = compare_arrays(out, ref, atol=1e-3, rtol=1e-3)
    return _combine_reports("launch_tiled_gemm_f32", "cuda_cpp", "97x83x71", [("C", rep)])


def _cuda_check_tiled_gemm_vec4_f32(torch: Any, ext: Any) -> CheckResult:
    rng = np.random.default_rng(1002)
    a = rng.standard_normal((128, 128)).astype(np.float32)
    b = rng.standard_normal((128, 128)).astype(np.float32)
    ref = gemm_numpy_ref(a, b, accumulate_fp64=True)
    a_t, b_t = torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda()
    out1 = ext.tiled_gemm_f32(a_t, b_t, True)
    out2 = ext.tiled_gemm_vec4_f32(a_t, b_t)
    r1 = compare_arrays(out1, ref, atol=1e-3, rtol=1e-3)
    r2 = compare_arrays(out2, ref, atol=1e-3, rtol=1e-3)
    return _combine_reports("launch_tiled_gemm_vec4_f32", "cuda_cpp", "128x128x128", [("vec4", r1), ("alias", r2)])


def _cuda_check_online_softmax_f32(torch: Any, ext: Any) -> CheckResult:
    rng = np.random.default_rng(1003)
    x = (rng.standard_normal((64, 333)) * 5.0).astype(np.float32)
    ref = online_softmax_numpy_ref(x)
    out = ext.fused_online_softmax_f32(torch.from_numpy(x).cuda())
    rep = compare_arrays(out, ref, atol=1e-5, rtol=1e-4)
    return _combine_reports("launch_fused_online_softmax_f32", "cuda_cpp", "64x333", [("Y", rep)])


def _cuda_check_rmsnorm_f32(torch: Any, ext: Any) -> CheckResult:
    rng = np.random.default_rng(1004)
    x = rng.standard_normal((64, 333)).astype(np.float32)
    w = rng.uniform(0.5, 1.5, size=(333,)).astype(np.float32)
    ref = rmsnorm_numpy_ref(x, w, eps=1e-6)
    out = ext.fused_rmsnorm_f32(torch.from_numpy(x).cuda(), torch.from_numpy(w).cuda(), 1e-6)
    rep = compare_arrays(out, ref, atol=1e-4, rtol=1e-4)
    return _combine_reports("launch_fused_rmsnorm_f32", "cuda_cpp", "64x333", [("Y", rep)])


def _cuda_check_rope_fwd_f32(torch: Any, ext: Any) -> CheckResult:
    rng = np.random.default_rng(1005)
    x = rng.standard_normal((2, 4, 32, 64)).astype(np.float32)
    cos_t, sin_t = build_rope_cos_sin(32, 64, dtype=np.float32)
    ref = rope_numpy_ref(x, cos_t, sin_t)
    out = ext.fused_rope_fwd_f32(
        torch.from_numpy(x).cuda(),
        torch.from_numpy(cos_t).cuda(),
        torch.from_numpy(sin_t).cuda(),
    )
    rep = compare_arrays(out, ref, atol=1e-5, rtol=1e-4)
    return _combine_reports("launch_fused_rope_fwd_f32", "cuda_cpp", "2x4x32x64", [("Y", rep)])


def _cuda_check_rope_bwd_f32(torch: Any, ext: Any) -> CheckResult:
    rng = np.random.default_rng(1006)
    gy = rng.standard_normal((2, 4, 32, 64)).astype(np.float32)
    cos_t, sin_t = build_rope_cos_sin(32, 64, dtype=np.float32)
    ref = rope_backward_numpy_ref(gy, cos_t, sin_t)
    out = ext.fused_rope_bwd_f32(
        torch.from_numpy(gy).cuda(),
        torch.from_numpy(cos_t).cuda(),
        torch.from_numpy(sin_t).cuda(),
    )
    rep = compare_arrays(out, ref, atol=1e-5, rtol=1e-4)
    return _combine_reports("launch_fused_rope_bwd_f32", "cuda_cpp", "2x4x32x64", [("grad_X", rep)])


def _cuda_check_swiglu_fwd_f32(torch: Any, ext: Any) -> CheckResult:
    rng = np.random.default_rng(1007)
    # Test both float4-aligned (64x256) and non-multiple-of-4 scalar path (17x19).
    g1 = rng.standard_normal((64, 256)).astype(np.float32)
    u1 = rng.standard_normal((64, 256)).astype(np.float32)
    g2 = rng.standard_normal((17, 19)).astype(np.float32)
    u2 = rng.standard_normal((17, 19)).astype(np.float32)
    o1 = ext.fused_swiglu_fwd_f32(torch.from_numpy(g1).cuda(), torch.from_numpy(u1).cuda())
    o2 = ext.fused_swiglu_fwd_f32(torch.from_numpy(g2).cuda(), torch.from_numpy(u2).cuda())
    r1 = compare_arrays(o1, swiglu_numpy_ref(g1, u1), atol=1e-4, rtol=1e-4)
    r2 = compare_arrays(o2, swiglu_numpy_ref(g2, u2), atol=1e-4, rtol=1e-4)
    return _combine_reports("launch_fused_swiglu_fwd_f32", "cuda_cpp", "64x256+17x19", [("vec4", r1), ("scalar", r2)])


def _cuda_check_swiglu_bwd_f32(torch: Any, ext: Any) -> CheckResult:
    rng = np.random.default_rng(1008)
    go = rng.standard_normal((64, 256)).astype(np.float32)
    g = rng.standard_normal((64, 256)).astype(np.float32)
    u = rng.standard_normal((64, 256)).astype(np.float32)
    ref_gg, ref_gu = swiglu_backward_numpy_ref(go, g, u)
    gg, gu = ext.fused_swiglu_bwd_f32(
        torch.from_numpy(go).cuda(),
        torch.from_numpy(g).cuda(),
        torch.from_numpy(u).cuda(),
    )
    r1 = compare_arrays(gg, ref_gg, atol=1e-4, rtol=1e-4)
    r2 = compare_arrays(gu, ref_gu, atol=1e-4, rtol=1e-4)
    return _combine_reports("launch_fused_swiglu_bwd_f32", "cuda_cpp", "64x256", [("grad_gate", r1), ("grad_up", r2)])


def _cuda_check_int8_gemm_dp4a(torch: Any, ext: Any) -> CheckResult:
    rng = np.random.default_rng(1009)
    a_f = rng.standard_normal((96, 128)).astype(np.float32)
    b_f = rng.standard_normal((128, 80)).astype(np.float32)
    a_q, sa = quantize_per_channel_int8(a_f, axis=1)
    b_q, sb = quantize_per_channel_int8(b_f, axis=0)
    ref = w8a8_gemm_numpy_ref(a_q, b_q, sa, sb)
    out = ext.int8_gemm_dp4a(
        torch.from_numpy(a_q).cuda(),
        torch.from_numpy(b_q).cuda(),
        torch.from_numpy(sa).cuda(),
        torch.from_numpy(sb).cuda(),
    )
    rep = compare_arrays(out, ref, atol=1e-4, rtol=1e-4)
    return _combine_reports("launch_int8_gemm_dp4a", "cuda_cpp", "96x80x128", [("C", rep)])


def _cuda_check_paged_attention_f32(torch: Any, ext: Any) -> CheckResult:
    prob = _make_paged_attention_problem(seed=1010)
    ref = paged_attention_numpy_ref(
        prob["q"], prob["k_cache"], prob["v_cache"], prob["block_tables"], prob["context_lens"], scale=prob["scale"]
    )
    out = ext.paged_attention_f32(
        torch.from_numpy(prob["q"]).cuda(),
        torch.from_numpy(prob["k_cache"]).cuda(),
        torch.from_numpy(prob["v_cache"]).cuda(),
        torch.from_numpy(prob["block_tables"]).cuda(),
        torch.from_numpy(prob["context_lens"]).cuda(),
        prob["scale"],
    )
    rep = compare_arrays(out, ref, atol=1e-4, rtol=1e-3)
    return _combine_reports("launch_paged_attention_f32", "cuda_cpp", "B=3,H=8/2,D=64,blk=16", [("out", rep)])


def _cuda_check_fp8_block_gemm_f32(torch: Any, ext: Any) -> CheckResult:
    rng = np.random.default_rng(1011)
    a = rng.standard_normal((64, 128)).astype(np.float32)
    b = rng.standard_normal((128, 128)).astype(np.float32)
    a_u8, sa = quantize_fp8_blockwise(a, block_rows=1, block_cols=64)
    b_u8, sb = quantize_fp8_blockwise(b, block_rows=64, block_cols=64)
    ref = fp8_block_gemm_numpy_ref(a_u8, b_u8, sa, sb, block_k=64, block_n=64)
    out = ext.fp8_block_gemm_f32(
        torch.from_numpy(a_u8).cuda(),
        torch.from_numpy(b_u8).cuda(),
        torch.from_numpy(sa).cuda(),
        torch.from_numpy(sb).cuda(),
        64,
        64,
    )
    rep = compare_arrays(out, ref, atol=1e-3, rtol=1e-3)
    return _combine_reports("launch_fp8_block_gemm_f32", "cuda_cpp", "64x128x128(blk64)", [("C", rep)])


def _cuda_check_flash_decoding_splitk_f32(torch: Any, ext: Any) -> CheckResult:
    rng = np.random.default_rng(1012)
    b, h, h_kv, s_kv, d, splits = 2, 8, 2, 93, 64, 8
    scale = 1.0 / math.sqrt(d)
    q = rng.standard_normal((b, h, d)).astype(np.float32)
    k = rng.standard_normal((b, h_kv, s_kv, d)).astype(np.float32)
    v = rng.standard_normal((b, h_kv, s_kv, d)).astype(np.float32)
    ref_po, ref_pm, ref_pl = _flash_decoding_stage1_oracle(q, k, v, num_splits=splits, scale=scale)
    po, pm, pl = ext.flash_decoding_splitk_f32(
        torch.from_numpy(q).cuda(),
        torch.from_numpy(k).cuda(),
        torch.from_numpy(v).cuda(),
        splits,
        scale,
    )
    r_o = compare_arrays(po, ref_po, atol=1e-4, rtol=1e-3)
    r_m = compare_arrays(pm, ref_pm, atol=1e-4, rtol=1e-3)
    r_l = compare_arrays(pl, ref_pl, atol=1e-3, rtol=1e-3)
    return _combine_reports(
        "launch_flash_decoding_splitk_f32",
        "cuda_cpp",
        "B=2,H=8/2,S=93,D=64,K=8",
        [("partial_out", r_o), ("partial_m", r_m), ("partial_l", r_l)],
    )


def _cuda_check_flash_decoding_reduce_f32(torch: Any, ext: Any) -> CheckResult:
    rng = np.random.default_rng(1013)
    b, h, h_kv, s_kv, d, splits = 2, 8, 2, 93, 64, 8
    scale = 1.0 / math.sqrt(d)
    q = rng.standard_normal((b, h, d)).astype(np.float32)
    k = rng.standard_normal((b, h_kv, s_kv, d)).astype(np.float32)
    v = rng.standard_normal((b, h_kv, s_kv, d)).astype(np.float32)
    ref = flash_decoding_splitk_numpy_ref(q, k, v, num_splits=splits, scale=scale)
    po, pm, pl = ext.flash_decoding_splitk_f32(
        torch.from_numpy(q).cuda(),
        torch.from_numpy(k).cuda(),
        torch.from_numpy(v).cuda(),
        splits,
        scale,
    )
    out = ext.flash_decoding_reduce_f32(po, pm, pl)
    r_main = compare_arrays(out, ref, atol=1e-4, rtol=1e-3)

    # Edge case: num_splits > kv_len (empty splits must produce finite exact output).
    k_short = k[:, :, :5, :].copy()
    v_short = v[:, :, :5, :].copy()
    ref_short = flash_decoding_splitk_numpy_ref(q, k_short, v_short, num_splits=8, scale=scale)
    po2, pm2, pl2 = ext.flash_decoding_splitk_f32(
        torch.from_numpy(q).cuda(),
        torch.from_numpy(k_short).cuda(),
        torch.from_numpy(v_short).cuda(),
        8,
        scale,
    )
    out_short = ext.flash_decoding_reduce_f32(po2, pm2, pl2)
    r_edge = compare_arrays(out_short, ref_short, atol=1e-4, rtol=1e-3)
    return _combine_reports(
        "launch_flash_decoding_reduce_f32",
        "cuda_cpp",
        "B=2,H=8/2,S=93+5,D=64,K=8",
        [("main", r_main), ("empty_splits", r_edge)],
    )


def _cuda_check_keys_cubic_fwd_f32(torch: Any, ext: Any) -> CheckResult:
    rng = np.random.default_rng(1014)
    na, nr, k = 16, 128, 256
    sig_re = rng.standard_normal((na, nr)).astype(np.float32)
    sig_im = rng.standard_normal((na, nr)).astype(np.float32)
    idx_f = rng.uniform(1.2, nr - 2.2, size=(na, k)).astype(np.float32)
    idx_f[0, :4] = np.array([-1.0, 0.5, float(nr - 2), float(nr + 1)], dtype=np.float32)
    ref_re, ref_im = keys_cubic_interp_numpy_ref(sig_re, sig_im, idx_f)
    out_re, out_im = ext.fused_keys_cubic_fwd_f32(
        torch.from_numpy(sig_re).cuda(),
        torch.from_numpy(sig_im).cuda(),
        torch.from_numpy(idx_f).cuda(),
    )
    r1 = compare_arrays(out_re, ref_re, atol=1e-5, rtol=1e-4)
    r2 = compare_arrays(out_im, ref_im, atol=1e-5, rtol=1e-4)
    return _combine_reports("launch_fused_keys_cubic_fwd_f32", "cuda_cpp", "16x128->256", [("re", r1), ("im", r2)])


def _cuda_check_keys_cubic_bwd_f32(torch: Any, ext: Any) -> CheckResult:
    rng = np.random.default_rng(1015)
    na, nr, k = 16, 128, 256
    sig_re = rng.standard_normal((na, nr)).astype(np.float32)
    sig_im = rng.standard_normal((na, nr)).astype(np.float32)
    idx_f = rng.uniform(1.2, nr - 2.2, size=(na, k)).astype(np.float32)
    idx_f[0, :3] = np.array([10.2, 10.25, 10.3], dtype=np.float32)  # colliding atomicAdd bins
    gor = rng.standard_normal((na, k)).astype(np.float32)
    goi = rng.standard_normal((na, k)).astype(np.float32)
    ref_gsr, ref_gsi, ref_gix = keys_cubic_interp_backward_numpy_ref(gor, goi, sig_re, sig_im, idx_f)
    gsr, gsi, gix = ext.fused_keys_cubic_bwd_f32(
        torch.from_numpy(gor).cuda(),
        torch.from_numpy(goi).cuda(),
        torch.from_numpy(sig_re).cuda(),
        torch.from_numpy(sig_im).cuda(),
        torch.from_numpy(idx_f).cuda(),
    )
    return _combine_reports(
        "launch_fused_keys_cubic_bwd_f32",
        "cuda_cpp",
        "16x128->256",
        [
            ("grad_sig_re", compare_arrays(gsr, ref_gsr, atol=1e-4, rtol=1e-3)),
            ("grad_sig_im", compare_arrays(gsi, ref_gsi, atol=1e-4, rtol=1e-3)),
            ("grad_idx_f", compare_arrays(gix, ref_gix, atol=1e-4, rtol=1e-3)),
        ],
    )


def _cuda_check_bp_fwd_f32(torch: Any, ext: Any) -> CheckResult:
    p = _make_bp_synthetic_problem(seed=1016)
    ref_re, ref_im = backprojection_numpy_ref(
        p["echo_re"], p["echo_im"], p["apc_pos"], p["grid_xyz"],
        r0=p["r0"], dr=p["dr"], wavenumber=p["wavenumber"],
    )
    out_re, out_im = ext.fused_bp_fwd_f32(
        torch.from_numpy(p["echo_re"]).cuda(),
        torch.from_numpy(p["echo_im"]).cuda(),
        torch.from_numpy(p["apc_pos"]).cuda(),
        torch.from_numpy(p["grid_xyz"]).cuda(),
        p["r0"],
        p["dr"],
        p["wavenumber"],
    )
    return _combine_reports(
        "launch_fused_bp_fwd_f32",
        "cuda_cpp",
        "Na=16,Nr=64,K=48",
        [
            ("slc_re", compare_arrays(out_re, ref_re, atol=2e-3, rtol=2e-3)),
            ("slc_im", compare_arrays(out_im, ref_im, atol=2e-3, rtol=2e-3)),
        ],
    )


def _cuda_check_bp_bwd_f32(torch: Any, ext: Any) -> CheckResult:
    p = _make_bp_synthetic_problem(seed=1017)
    ref_er, ref_ei, ref_apc = backprojection_backward_numpy_ref(
        p["g_slc_re"], p["g_slc_im"], p["echo_re"], p["echo_im"], p["apc_pos"], p["grid_xyz"],
        r0=p["r0"], dr=p["dr"], wavenumber=p["wavenumber"],
    )
    g_er, g_ei, g_apc = ext.fused_bp_bwd_f32(
        torch.from_numpy(p["g_slc_re"]).cuda(),
        torch.from_numpy(p["g_slc_im"]).cuda(),
        torch.from_numpy(p["echo_re"]).cuda(),
        torch.from_numpy(p["echo_im"]).cuda(),
        torch.from_numpy(p["apc_pos"]).cuda(),
        torch.from_numpy(p["grid_xyz"]).cuda(),
        p["r0"],
        p["dr"],
        p["wavenumber"],
    )
    return _combine_reports(
        "launch_fused_bp_bwd_f32",
        "cuda_cpp",
        "Na=16,Nr=64,K=48",
        [
            ("grad_echo_re", compare_arrays(g_er, ref_er, atol=2e-3, rtol=2e-3)),
            ("grad_echo_im", compare_arrays(g_ei, ref_ei, atol=2e-3, rtol=2e-3)),
            ("grad_apc_pos", compare_arrays(g_apc, ref_apc, atol=5e-3, rtol=2e-3)),
        ],
    )


def _cuda_check_weighted_laplacian_2d_f32(torch: Any, ext: Any) -> CheckResult:
    rng = np.random.default_rng(1018)
    nx, ny = 48, 53
    u = rng.standard_normal((nx, ny)).astype(np.float32)
    wx = rng.uniform(0.1, 1.0, size=(nx - 1, ny)).astype(np.float32)
    wy = rng.uniform(0.1, 1.0, size=(nx, ny - 1)).astype(np.float32)
    pin = rng.uniform(0.0, 0.5, size=(nx, ny)).astype(np.float32)

    u_t, wx_t, wy_t, pin_t = (
        torch.from_numpy(u).cuda(),
        torch.from_numpy(wx).cuda(),
        torch.from_numpy(wy).cuda(),
        torch.from_numpy(pin).cuda(),
    )
    out_pin = ext.weighted_laplacian_2d_f32(u_t, wx_t, wy_t, pin_t)
    out_nopin = ext.weighted_laplacian_2d_f32(u_t, wx_t, wy_t, None)
    r1 = compare_arrays(out_pin, weighted_laplacian_2d_numpy_ref(u, wx, wy, diag_pin=pin), atol=1e-4, rtol=1e-4)
    r2 = compare_arrays(out_nopin, weighted_laplacian_2d_numpy_ref(u, wx, wy, diag_pin=None), atol=1e-4, rtol=1e-4)
    return _combine_reports(
        "launch_weighted_laplacian_2d_f32",
        "cuda_cpp",
        "48x53(pin+nopin)",
        [("with_pin", r1), ("no_pin", r2)],
    )


# ---------------------------------------------------------------------------
# All Registered Triton Kernel Checks (13 Triton Kernels)
# ---------------------------------------------------------------------------


def _triton_check_gemm(torch: Any, _ext: Any) -> CheckResult:
    rng = np.random.default_rng(2001)
    a = rng.standard_normal((96, 72)).astype(np.float32)
    b = rng.standard_normal((72, 80)).astype(np.float32)
    ref = gemm_numpy_ref(a, b, accumulate_fp64=True)
    out = gemm_triton(torch.from_numpy(a).cuda(), torch.from_numpy(b).cuda(), allow_tf32=False)
    return _combine_reports("common/gemm/triton", "triton", "96x80x72(FP32)", [("C", compare_arrays(out, ref, atol=1e-3, rtol=1e-3))])


def _triton_check_online_softmax(torch: Any, _ext: Any) -> CheckResult:
    rng = np.random.default_rng(2002)
    x = (rng.standard_normal((64, 333)) * 4.0).astype(np.float32)
    dy = rng.standard_normal((64, 333)).astype(np.float32)
    y_ref = online_softmax_numpy_ref(x)
    dx_ref = online_softmax_backward_numpy_ref(dy, y_ref)

    x_t = torch.from_numpy(x).cuda().requires_grad_(True)
    y_t = online_softmax_triton(x_t)
    y_t.backward(torch.from_numpy(dy).cuda())
    return _combine_reports(
        "common/online_softmax/triton",
        "triton",
        "64x333(fwd+bwd)",
        [
            ("fwd", compare_arrays(y_t, y_ref, atol=1e-5, rtol=1e-4)),
            ("bwd", compare_arrays(x_t.grad, dx_ref, atol=1e-5, rtol=1e-4)),
        ],
    )


def _triton_check_rmsnorm(torch: Any, _ext: Any) -> CheckResult:
    rng = np.random.default_rng(2003)
    x = rng.standard_normal((64, 333)).astype(np.float32)
    w = rng.uniform(0.5, 1.5, size=(333,)).astype(np.float32)
    dy = rng.standard_normal((64, 333)).astype(np.float32)
    y_ref = rmsnorm_numpy_ref(x, w, eps=1e-6)
    dx_ref, dw_ref = rmsnorm_backward_numpy_ref(dy, x, w, eps=1e-6)

    x_t = torch.from_numpy(x).cuda().requires_grad_(True)
    w_t = torch.from_numpy(w).cuda().requires_grad_(True)
    y_t = rmsnorm_triton(x_t, w_t, eps=1e-6)
    y_t.backward(torch.from_numpy(dy).cuda())
    return _combine_reports(
        "common/rmsnorm/triton",
        "triton",
        "64x333(fwd+bwd)",
        [
            ("fwd", compare_arrays(y_t, y_ref, atol=1e-4, rtol=1e-4)),
            ("dx", compare_arrays(x_t.grad, dx_ref, atol=1e-4, rtol=1e-3)),
            ("dw", compare_arrays(w_t.grad, dw_ref, atol=1e-3, rtol=1e-3)),
        ],
    )


def _triton_check_flash_attention(torch: Any, _ext: Any) -> CheckResult:
    rng = np.random.default_rng(2004)
    q = rng.standard_normal((2, 4, 128, 64)).astype(np.float32)
    k = rng.standard_normal((2, 4, 128, 64)).astype(np.float32)
    v = rng.standard_normal((2, 4, 128, 64)).astype(np.float32)
    q_t, k_t, v_t = torch.from_numpy(q).cuda(), torch.from_numpy(k).cuda(), torch.from_numpy(v).cuda()
    o_full = flash_attention_triton(q_t, k_t, v_t, causal=False)
    o_causal = flash_attention_triton(q_t, k_t, v_t, causal=True)
    r_full = compare_arrays(o_full, standard_attention_numpy_ref(q, k, v, causal=False), atol=1e-3, rtol=1e-3)
    r_causal = compare_arrays(o_causal, standard_attention_numpy_ref(q, k, v, causal=True), atol=1e-3, rtol=1e-3)
    return _combine_reports(
        "common/flash_attention/triton",
        "triton",
        "2x4x128x64(full+causal)",
        [("full", r_full), ("causal", r_causal)],
    )


def _triton_check_rope(torch: Any, _ext: Any) -> CheckResult:
    rng = np.random.default_rng(2005)
    x = rng.standard_normal((2, 4, 32, 64)).astype(np.float32)
    cos_t, sin_t = build_rope_cos_sin(32, 64, dtype=np.float32)
    ref = rope_numpy_ref(x, cos_t, sin_t)
    out = rope_triton(torch.from_numpy(x).cuda(), torch.from_numpy(cos_t).cuda(), torch.from_numpy(sin_t).cuda())
    return _combine_reports("common/rope/triton", "triton", "2x4x32x64", [("Y", compare_arrays(out, ref, atol=1e-5, rtol=1e-4))])


def _triton_check_swiglu(torch: Any, _ext: Any) -> CheckResult:
    rng = np.random.default_rng(2006)
    g = rng.standard_normal((64, 256)).astype(np.float32)
    u = rng.standard_normal((64, 256)).astype(np.float32)
    ref = swiglu_numpy_ref(g, u)
    out = swiglu_triton(torch.from_numpy(g).cuda(), torch.from_numpy(u).cuda())
    return _combine_reports("common/swiglu/triton", "triton", "64x256", [("out", compare_arrays(out, ref, atol=1e-4, rtol=1e-4))])


def _triton_check_w8a8_int8_gemm(torch: Any, _ext: Any) -> CheckResult:
    rng = np.random.default_rng(2007)
    a_f = rng.standard_normal((96, 128)).astype(np.float32)
    b_f = rng.standard_normal((128, 80)).astype(np.float32)
    a_q, sa = quantize_per_channel_int8(a_f, axis=1)
    b_q, sb = quantize_per_channel_int8(b_f, axis=0)
    ref = w8a8_gemm_numpy_ref(a_q, b_q, sa, sb)
    out = w8a8_gemm_triton(
        torch.from_numpy(a_q).cuda(),
        torch.from_numpy(b_q).cuda(),
        torch.from_numpy(sa).cuda(),
        torch.from_numpy(sb).cuda(),
    )
    return _combine_reports("common/w8a8_int8_gemm/triton", "triton", "96x80x128", [("C", compare_arrays(out, ref, atol=1e-4, rtol=1e-4))])


def _triton_check_paged_attention(torch: Any, _ext: Any) -> CheckResult:
    prob = _make_paged_attention_problem(seed=2008)
    ref = paged_attention_numpy_ref(
        prob["q"], prob["k_cache"], prob["v_cache"], prob["block_tables"], prob["context_lens"], scale=prob["scale"]
    )
    out = paged_attention_triton(
        torch.from_numpy(prob["q"]).cuda(),
        torch.from_numpy(prob["k_cache"]).cuda(),
        torch.from_numpy(prob["v_cache"]).cuda(),
        torch.from_numpy(prob["block_tables"]).cuda(),
        torch.from_numpy(prob["context_lens"]).cuda(),
        scale=prob["scale"],
    )
    return _combine_reports(
        "common/paged_attention/triton",
        "triton",
        "B=3,H=8/2,D=64,blk=16",
        [("out", compare_arrays(out, ref, atol=1e-4, rtol=1e-3))],
    )


def _triton_check_fp8_block_gemm(torch: Any, _ext: Any) -> CheckResult:
    rng = np.random.default_rng(2009)
    a = rng.standard_normal((64, 128)).astype(np.float32)
    b = rng.standard_normal((128, 128)).astype(np.float32)
    a_u8, sa = quantize_fp8_blockwise(a, block_rows=1, block_cols=64)
    b_u8, sb = quantize_fp8_blockwise(b, block_rows=64, block_cols=64)
    ref = fp8_block_gemm_numpy_ref(a_u8, b_u8, sa, sb, block_k=64, block_n=64)
    a_fp8 = torch.from_numpy(a_u8).cuda().view(torch.float8_e4m3fn)
    # Column-major view of identical B matrix values for Hopper native FP8 wgmma compatibility.
    b_fp8_col = torch.from_numpy(np.ascontiguousarray(b_u8.T)).cuda().view(torch.float8_e4m3fn).t()
    out = fp8_block_gemm_triton(
        a_fp8,
        b_fp8_col,
        torch.from_numpy(sa).cuda(),
        torch.from_numpy(sb).cuda(),
        block_m=64,
        block_n=64,
        block_k=64,
    )
    # Hopper FP8 WGMMA uses ~14-bit internal mantissa before per-K-block FP32 promotion.
    return _combine_reports(
        "common/fp8_block_gemm/triton",
        "triton",
        "64x128x128(E4M3FN,blk64)",
        [("C", compare_arrays(out, ref, atol=2e-2, rtol=1e-2))],
    )


def _triton_check_flash_decoding(torch: Any, _ext: Any) -> CheckResult:
    rng = np.random.default_rng(2010)
    b, h, h_kv, s_kv, d, splits = 2, 8, 2, 93, 64, 8
    scale = 1.0 / math.sqrt(d)
    q = rng.standard_normal((b, h, d)).astype(np.float32)
    k = rng.standard_normal((b, h_kv, s_kv, d)).astype(np.float32)
    v = rng.standard_normal((b, h_kv, s_kv, d)).astype(np.float32)
    ref = flash_decoding_splitk_numpy_ref(q, k, v, num_splits=splits, scale=scale)
    out = flash_decoding_triton(
        torch.from_numpy(q).cuda(),
        torch.from_numpy(k).cuda(),
        torch.from_numpy(v).cuda(),
        num_splits=splits,
        scale=scale,
    )
    return _combine_reports(
        "common/flash_decoding/triton",
        "triton",
        "B=2,H=8/2,S=93,D=64,K=8",
        [("out", compare_arrays(out, ref, atol=1e-4, rtol=1e-3))],
    )


def _triton_check_keys_cubic(torch: Any, _ext: Any) -> CheckResult:
    rng = np.random.default_rng(2011)
    na, nr, k = 8, 64, 128
    sig_re = rng.standard_normal((na, nr)).astype(np.float32)
    sig_im = rng.standard_normal((na, nr)).astype(np.float32)
    idx_f = rng.uniform(1.2, nr - 2.2, size=(na, k)).astype(np.float32)
    gor = rng.standard_normal((na, k)).astype(np.float32)
    goi = rng.standard_normal((na, k)).astype(np.float32)

    ref_re, ref_im = keys_cubic_interp_numpy_ref(sig_re, sig_im, idx_f)
    ref_gsr, ref_gsi, ref_gix = keys_cubic_interp_backward_numpy_ref(gor, goi, sig_re, sig_im, idx_f)

    sr_t = torch.from_numpy(sig_re).cuda().requires_grad_(True)
    si_t = torch.from_numpy(sig_im).cuda().requires_grad_(True)
    ix_t = torch.from_numpy(idx_f).cuda().requires_grad_(True)
    out_re, out_im = keys_cubic_interp_triton(sr_t, si_t, ix_t)
    loss = (out_re * torch.from_numpy(gor).cuda() + out_im * torch.from_numpy(goi).cuda()).sum()
    loss.backward()
    return _combine_reports(
        "diff_sar/keys_cubic_interp/triton",
        "triton",
        "8x64->128(fwd+bwd)",
        [
            ("out_re", compare_arrays(out_re, ref_re, atol=1e-4, rtol=1e-4)),
            ("out_im", compare_arrays(out_im, ref_im, atol=1e-4, rtol=1e-4)),
            ("grad_sig_re", compare_arrays(sr_t.grad, ref_gsr, atol=1e-4, rtol=1e-3)),
            ("grad_sig_im", compare_arrays(si_t.grad, ref_gsi, atol=1e-4, rtol=1e-3)),
            ("grad_idx_f", compare_arrays(ix_t.grad, ref_gix, atol=1e-4, rtol=1e-3)),
        ],
    )


def _triton_check_backprojection(torch: Any, _ext: Any) -> CheckResult:
    p = _make_bp_synthetic_problem(seed=2012)
    ref_re, ref_im = backprojection_numpy_ref(
        p["echo_re"], p["echo_im"], p["apc_pos"], p["grid_xyz"],
        r0=p["r0"], dr=p["dr"], wavenumber=p["wavenumber"],
    )
    ref_er, ref_ei, ref_apc = backprojection_backward_numpy_ref(
        p["g_slc_re"], p["g_slc_im"], p["echo_re"], p["echo_im"], p["apc_pos"], p["grid_xyz"],
        r0=p["r0"], dr=p["dr"], wavenumber=p["wavenumber"],
    )
    er_t = torch.from_numpy(p["echo_re"]).cuda().requires_grad_(True)
    ei_t = torch.from_numpy(p["echo_im"]).cuda().requires_grad_(True)
    apc_t = torch.from_numpy(p["apc_pos"]).cuda().requires_grad_(True)
    grid_t = torch.from_numpy(p["grid_xyz"]).cuda()
    slc_re, slc_im = backprojection_triton(
        er_t, ei_t, apc_t, grid_t, r0=p["r0"], dr=p["dr"], wavenumber=p["wavenumber"]
    )
    loss = (
        slc_re * torch.from_numpy(p["g_slc_re"]).cuda()
        + slc_im * torch.from_numpy(p["g_slc_im"]).cuda()
    ).sum()
    loss.backward()
    return _combine_reports(
        "diff_sar/backprojection/triton",
        "triton",
        "Na=16,Nr=64,K=48(fwd+bwd)",
        [
            ("slc_re", compare_arrays(slc_re, ref_re, atol=2e-3, rtol=2e-3)),
            ("slc_im", compare_arrays(slc_im, ref_im, atol=2e-3, rtol=2e-3)),
            ("grad_echo_re", compare_arrays(er_t.grad, ref_er, atol=2e-3, rtol=2e-3)),
            ("grad_echo_im", compare_arrays(ei_t.grad, ref_ei, atol=2e-3, rtol=2e-3)),
            ("grad_apc_pos", compare_arrays(apc_t.grad, ref_apc, atol=5e-3, rtol=2e-3)),
        ],
    )


def _triton_check_weighted_laplacian(torch: Any, _ext: Any) -> CheckResult:
    rng = np.random.default_rng(2013)
    nx, ny = 48, 53
    u = rng.standard_normal((nx, ny)).astype(np.float32)
    wx = rng.uniform(0.1, 1.0, size=(nx - 1, ny)).astype(np.float32)
    wy = rng.uniform(0.1, 1.0, size=(nx, ny - 1)).astype(np.float32)
    pin = rng.uniform(0.0, 0.5, size=(nx, ny)).astype(np.float32)
    out = weighted_laplacian_2d_triton(
        torch.from_numpy(u).cuda(),
        torch.from_numpy(wx).cuda(),
        torch.from_numpy(wy).cuda(),
        diag_pin=torch.from_numpy(pin).cuda(),
    )
    ref = weighted_laplacian_2d_numpy_ref(u, wx, wy, diag_pin=pin)
    return _combine_reports(
        "diff_sar/weighted_laplacian_2d/triton",
        "triton",
        "48x53(with_pin)",
        [("out", compare_arrays(out, ref, atol=1e-4, rtol=1e-4))],
    )


CUDA_CHECKS: tuple[CheckSpec, ...] = (
    CheckSpec("launch_tiled_gemm_f32", "cuda_cpp", "97x83x71", _cuda_check_tiled_gemm_f32),
    CheckSpec("launch_tiled_gemm_vec4_f32", "cuda_cpp", "128x128x128", _cuda_check_tiled_gemm_vec4_f32),
    CheckSpec("launch_fused_online_softmax_f32", "cuda_cpp", "64x333", _cuda_check_online_softmax_f32),
    CheckSpec("launch_fused_rmsnorm_f32", "cuda_cpp", "64x333", _cuda_check_rmsnorm_f32),
    CheckSpec("launch_fused_rope_fwd_f32", "cuda_cpp", "2x4x32x64", _cuda_check_rope_fwd_f32),
    CheckSpec("launch_fused_rope_bwd_f32", "cuda_cpp", "2x4x32x64", _cuda_check_rope_bwd_f32),
    CheckSpec("launch_fused_swiglu_fwd_f32", "cuda_cpp", "64x256+17x19", _cuda_check_swiglu_fwd_f32),
    CheckSpec("launch_fused_swiglu_bwd_f32", "cuda_cpp", "64x256", _cuda_check_swiglu_bwd_f32),
    CheckSpec("launch_int8_gemm_dp4a", "cuda_cpp", "96x80x128", _cuda_check_int8_gemm_dp4a),
    CheckSpec("launch_paged_attention_f32", "cuda_cpp", "B=3,H=8/2,D=64,blk=16", _cuda_check_paged_attention_f32),
    CheckSpec("launch_fp8_block_gemm_f32", "cuda_cpp", "64x128x128(blk64)", _cuda_check_fp8_block_gemm_f32),
    CheckSpec("launch_flash_decoding_splitk_f32", "cuda_cpp", "B=2,H=8/2,S=93,D=64,K=8", _cuda_check_flash_decoding_splitk_f32),
    CheckSpec("launch_flash_decoding_reduce_f32", "cuda_cpp", "B=2,H=8/2,S=93+5,D=64,K=8", _cuda_check_flash_decoding_reduce_f32),
    CheckSpec("launch_fused_keys_cubic_fwd_f32", "cuda_cpp", "16x128->256", _cuda_check_keys_cubic_fwd_f32),
    CheckSpec("launch_fused_keys_cubic_bwd_f32", "cuda_cpp", "16x128->256", _cuda_check_keys_cubic_bwd_f32),
    CheckSpec("launch_fused_bp_fwd_f32", "cuda_cpp", "Na=16,Nr=64,K=48", _cuda_check_bp_fwd_f32),
    CheckSpec("launch_fused_bp_bwd_f32", "cuda_cpp", "Na=16,Nr=64,K=48", _cuda_check_bp_bwd_f32),
    CheckSpec("launch_weighted_laplacian_2d_f32", "cuda_cpp", "48x53(pin+nopin)", _cuda_check_weighted_laplacian_2d_f32),
)

TRITON_CHECKS: tuple[CheckSpec, ...] = (
    CheckSpec("common/gemm/triton", "triton", "96x80x72(FP32)", _triton_check_gemm),
    CheckSpec("common/online_softmax/triton", "triton", "64x333(fwd+bwd)", _triton_check_online_softmax),
    CheckSpec("common/rmsnorm/triton", "triton", "64x333(fwd+bwd)", _triton_check_rmsnorm),
    CheckSpec("common/flash_attention/triton", "triton", "2x4x128x64(full+causal)", _triton_check_flash_attention),
    CheckSpec("common/rope/triton", "triton", "2x4x32x64", _triton_check_rope),
    CheckSpec("common/swiglu/triton", "triton", "64x256", _triton_check_swiglu),
    CheckSpec("common/w8a8_int8_gemm/triton", "triton", "96x80x128", _triton_check_w8a8_int8_gemm),
    CheckSpec("common/paged_attention/triton", "triton", "B=3,H=8/2,D=64,blk=16", _triton_check_paged_attention),
    CheckSpec("common/fp8_block_gemm/triton", "triton", "64x128x128(E4M3FN,blk64)", _triton_check_fp8_block_gemm),
    CheckSpec("common/flash_decoding/triton", "triton", "B=2,H=8/2,S=93,D=64,K=8", _triton_check_flash_decoding),
    CheckSpec("diff_sar/keys_cubic_interp/triton", "triton", "8x64->128(fwd+bwd)", _triton_check_keys_cubic),
    CheckSpec("diff_sar/backprojection/triton", "triton", "Na=16,Nr=64,K=48(fwd+bwd)", _triton_check_backprojection),
    CheckSpec("diff_sar/weighted_laplacian_2d/triton", "triton", "48x53(with_pin)", _triton_check_weighted_laplacian),
)


def get_all_check_specs(backend: str = "all") -> list[CheckSpec]:
    """Return ordered list of GPU self-test specifications for the requested backend(s)."""
    # Verify Triton check list covers every registered Triton kernel in the registry.
    registered_triton = {k for k in list_kernels() if k.endswith("/triton")}
    covered_triton = {c.kernel for c in TRITON_CHECKS}
    missing = sorted(registered_triton - covered_triton)
    if missing:
        raise RuntimeError(f"gpu_selftest.py missing registered Triton kernels: {missing}")

    if backend == "cuda_cpp":
        return list(CUDA_CHECKS)
    if backend == "triton":
        return list(TRITON_CHECKS)
    return list(CUDA_CHECKS) + list(TRITON_CHECKS)


def _render_markdown(results: list[CheckResult]) -> str:
    lines = [
        "| kernel | backend | shape | max_abs_err | rel_l2_err | status |",
        "| :--- | :---: | :--- | ---: | ---: | :---: |",
    ]
    for r in results:
        status_cell = r.status if not r.detail else f"{r.status} ({r.detail})"
        lines.append(
            f"| `{r.kernel}` | `{r.backend}` | `{r.shape}` "
            f"| {r.max_abs_err:.3e} | {r.rel_l2_err:.3e} | {status_cell} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="HPC-Kernels-Lab GPU numerical self-test for all 18 CUDA launchers + all Triton kernels."
    )
    parser.add_argument(
        "--backend",
        choices=("all", "cuda_cpp", "triton"),
        default="all",
        help="Subset of backends to verify.",
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Enumerate all registered CUDA and Triton checks without requiring a GPU.",
    )
    parser.add_argument(
        "--allow-skip",
        action="store_true",
        help="Exit 0 instead of 2 when CUDA or hpc_kernels._cuda_ext is unavailable.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write machine-readable JSON provenance and check results.",
    )
    args = parser.parse_args(argv)

    specs = get_all_check_specs(args.backend)
    if args.list_only:
        print(f"# HPC-Kernels-Lab v{hpc_kernels.__version__} GPU Self-Test Inventory ({len(specs)} checks)")
        print(f"CUDA C++ launchers: {sum(1 for s in specs if s.backend == 'cuda_cpp')}")
        print(f"Triton kernels:     {sum(1 for s in specs if s.backend == 'triton')}")
        print("")
        print("| kernel | backend | shape |")
        print("| :--- | :---: | :--- |")
        for spec in specs:
            print(f"| `{spec.kernel}` | `{spec.backend}` | `{spec.shape}` |")
        return 0

    try:
        import torch
    except ImportError as exc:
        print(f"[gpu_selftest] PyTorch not installed ({exc}). Cannot run GPU self-test.")
        return 0 if args.allow_skip else 2

    if not torch.cuda.is_available():
        print("[gpu_selftest] CUDA device not available on this host. Cannot run GPU self-test.")
        return 0 if args.allow_skip else 2

    triton_version = "not-installed"
    if args.backend in {"all", "triton"}:
        try:
            import triton

            triton_version = str(getattr(triton, "__version__", "unknown"))
        except ImportError as exc:
            print(f"[gpu_selftest] Triton not installed ({exc}). Cannot verify Triton kernels.")
            return 0 if args.allow_skip else 2

    cuda_ext = None
    if args.backend in {"all", "cuda_cpp"}:
        try:
            from hpc_kernels import _cuda_ext as cuda_ext
        except ImportError as exc:
            print(
                f"[gpu_selftest] Native extension hpc_kernels._cuda_ext not built ({exc}). "
                "Build first with: python setup_cuda.py build_ext --inplace"
            )
            return 0 if args.allow_skip else 2

    gpu_name = torch.cuda.get_device_name(0)
    cuda_version = str(torch.version.cuda or "unknown")
    torch_version = str(torch.__version__)
    git_commit = _git_commit()

    print(
        f"# HPC-Kernels-Lab v{hpc_kernels.__version__} GPU Self-Test\n"
        f"- GPU: `{gpu_name}`\n"
        f"- PyTorch: `{torch_version}` | CUDA: `{cuda_version}` | Triton: `{triton_version}` | Git: `{git_commit}`\n"
    )

    results: list[CheckResult] = []
    for spec in specs:
        try:
            res = spec.runner(torch, cuda_ext)
            torch.cuda.synchronize()
        except Exception as exc:  # noqa: BLE001 - report exact failure in table/JSON
            res = CheckResult(
                kernel=spec.kernel,
                backend=spec.backend,
                shape=spec.shape,
                max_abs_err=float("inf"),
                rel_l2_err=float("inf"),
                cosine_sim=float("nan"),
                all_finite=False,
                status="FAIL",
                detail=f"{type(exc).__name__}: {exc}",
            )
        results.append(res)

    passed = sum(1 for r in results if r.status == "PASS")
    failed = len(results) - passed

    print(_render_markdown(results))
    print(f"\nSummary: **{passed}/{len(results)} PASSED**, **{failed} FAILED**.")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": hpc_kernels.__version__,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "gpu_name": gpu_name,
            "cuda_version": cuda_version,
            "torch_version": torch_version,
            "triton_version": triton_version,
            "git_commit": git_commit,
            "passed": passed,
            "failed": failed,
            "total": len(results),
            "checks": [asdict(r) for r in results],
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {args.json_out}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
