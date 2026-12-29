"""Numerical, analytical-backward, quantization, Roofline, and C++/CUDA binding tests for v0.2 operators."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from hpc_kernels.common import (
    build_rope_cos_sin,
    compute_quantization_error,
    dequantize_per_channel_int8,
    quant_gemm_traffic_analysis,
    quantize_per_channel_int8,
    rope_backward_numpy_ref,
    rope_numpy_ref,
    rope_traffic_analysis,
    swiglu_backward_numpy_ref,
    swiglu_numpy_ref,
    swiglu_traffic_analysis,
    w8a8_gemm_numpy_ref,
    w8a16_gemm_numpy_ref,
)
from hpc_kernels.core.correctness import compare_arrays
from hpc_kernels.core.spec import list_kernels

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_rope_orthogonality_and_analytical_backward_matches_finite_diff() -> None:
    rng = np.random.default_rng(101)
    x = rng.standard_normal((2, 4, 16, 12)).astype(np.float64)
    cos, sin = build_rope_cos_sin(16, 12, dtype=np.float64)

    y = rope_numpy_ref(x, cos, sin)
    # RoPE is an exact 2D orthogonal rotation: applying -sin must recover x to machine precision.
    x_rec = rope_numpy_ref(y, cos, -sin)
    rep_inv = compare_arrays(x_rec, x, atol=1e-12, rtol=1e-12)
    assert rep_inv.passed, rep_inv

    # Verify analytical backward against central finite differences.
    grad_y = rng.standard_normal(y.shape).astype(np.float64)
    grad_x = rope_backward_numpy_ref(grad_y, cos, sin)

    eps = 1e-6
    grad_fd = np.zeros_like(x)
    flat_x = x.ravel()
    flat_fd = grad_fd.ravel()
    for i in range(flat_x.size):
        xp = flat_x.copy()
        xm = flat_x.copy()
        xp[i] += eps
        xm[i] -= eps
        lp = float(np.sum(rope_numpy_ref(xp.reshape(x.shape), cos, sin) * grad_y))
        lm = float(np.sum(rope_numpy_ref(xm.reshape(x.shape), cos, sin) * grad_y))
        flat_fd[i] = (lp - lm) / (2.0 * eps)

    rep_grad = compare_arrays(grad_x, grad_fd, atol=1e-8, rtol=1e-7)
    assert rep_grad.passed and rep_grad.rel_l2_err < 1e-8, rep_grad


def test_swiglu_forward_backward_and_hbm_traffic_reduction() -> None:
    rng = np.random.default_rng(202)
    gate = rng.uniform(-6.0, 6.0, size=(8, 12)).astype(np.float64)
    up = rng.standard_normal((8, 12)).astype(np.float64)
    grad_out = rng.standard_normal((8, 12)).astype(np.float64)

    out = swiglu_numpy_ref(gate, up)
    expected = (gate / (1.0 + np.exp(-gate))) * up
    assert compare_arrays(out, expected, atol=1e-12, rtol=1e-12).passed

    grad_gate, grad_up = swiglu_backward_numpy_ref(grad_out, gate, up)
    eps = 1e-6
    fd_gate = np.zeros_like(gate)
    fd_up = np.zeros_like(up)
    for idx in np.ndindex(gate.shape):
        gp = gate.copy()
        gm = gate.copy()
        gp[idx] += eps
        gm[idx] -= eps
        fd_gate[idx] = float(np.sum((swiglu_numpy_ref(gp, up) - swiglu_numpy_ref(gm, up)) * grad_out)) / (2.0 * eps)

        up_p = up.copy()
        up_m = up.copy()
        up_p[idx] += eps
        up_m[idx] -= eps
        fd_up[idx] = float(np.sum((swiglu_numpy_ref(gate, up_p) - swiglu_numpy_ref(gate, up_m)) * grad_out)) / (2.0 * eps)

    rep_g = compare_arrays(grad_gate, fd_gate, atol=1e-8, rtol=1e-7)
    rep_u = compare_arrays(grad_up, fd_up, atol=1e-8, rtol=1e-7)
    assert rep_g.passed and rep_g.rel_l2_err < 1e-8, rep_g
    assert rep_u.passed and rep_u.rel_l2_err < 1e-8, rep_u

    # Analytical HBM reduction: SwiGLU 7N -> 3N = 2.333x; RoPE ~2.9x.
    sw_rep = swiglu_traffic_analysis(4096, 11008, dtype_bytes=2)
    rp_rep = rope_traffic_analysis(4096, 32, 128, dtype_bytes=2)
    assert abs(sw_rep.hbm_traffic_reduction - (7.0 / 3.0)) < 1e-6
    assert rp_rep.hbm_traffic_reduction > 2.5


def test_int8_per_channel_quantization_w8a8_w8a16_and_decode_roofline() -> None:
    rng = np.random.default_rng(303)
    a = rng.standard_normal((32, 128)).astype(np.float32)
    b = rng.standard_normal((128, 64)).astype(np.float32)
    ref_c = a.astype(np.float64) @ b.astype(np.float64)

    a_q, sa = quantize_per_channel_int8(a, axis=1)
    b_q, sb = quantize_per_channel_int8(b, axis=0)
    assert a_q.dtype == np.int8 and b_q.dtype == np.int8
    assert sa.shape == (32,) and sb.shape == (64,)

    # Reconstruction fidelity of per-channel symmetric INT8 must exceed 38 dB SQNR on Gaussian tensors.
    q_err_w = compute_quantization_error(b, dequantize_per_channel_int8(b_q, sb, axis=0))
    assert q_err_w.sqnr_db > 38.0, q_err_w

    c_w8a8 = w8a8_gemm_numpy_ref(a_q, b_q, sa, sb)
    c_w8a16 = w8a16_gemm_numpy_ref(a, b_q, sb)
    err_w8a8 = compute_quantization_error(ref_c, c_w8a8)
    err_w8a16 = compute_quantization_error(ref_c, c_w8a16)
    assert err_w8a8.sqnr_db > 35.0 and err_w8a8.rel_l2_err < 0.02, err_w8a8
    assert err_w8a16.sqnr_db > 38.0 and err_w8a16.rel_l2_err < 0.015, err_w8a16

    # Analytical H100 Roofline: memory-bound LLM decode (M=1, 4096x4096) achieves ~2x speedup with W8A16.
    decode = quant_gemm_traffic_analysis(1, 4096, 4096, hardware="H100_PCIE")
    prefill = quant_gemm_traffic_analysis(2048, 4096, 4096, hardware="H100_PCIE")
    assert decode.w8a16_regime == "memory-bound"
    assert 1.95 <= decode.w8a16_roofline_speedup <= 2.01
    assert prefill.w8a8_roofline_speedup > 1.80

    # Verify v0.2 operators are cleanly registered in KernelRegistry.
    registered = set(list_kernels(domain="common"))
    for op in ("rope", "swiglu", "w8a8_int8_gemm", "w8a16_int8_gemm"):
        assert any(k.startswith(f"common/{op}/") for k in registered), f"Missing {op} in {registered}"


def test_cuda_bindings_launchers_match_cu_definitions_and_cmake() -> None:
    """Statically audit that every CUDA launcher declared in bindings.cpp exists in csrc/**/*.cu and CMakeLists.txt."""
    csrc_dir = REPO_ROOT / "csrc"
    bindings = (csrc_dir / "bindings.cpp").read_text(encoding="utf-8")
    cmake = (csrc_dir / "CMakeLists.txt").read_text(encoding="utf-8")
    setup_cuda = (REPO_ROOT / "setup_cuda.py").read_text(encoding="utf-8")

    cu_files = sorted(csrc_dir.rglob("*.cu"))
    assert len(cu_files) == 6
    all_cu_src = "\n".join(p.read_text(encoding="utf-8") for p in cu_files)

    # Every .cu source must appear in both CMakeLists.txt and setup_cuda.py.
    for cu in cu_files:
        rel_csrc = cu.relative_to(csrc_dir).as_posix()
        assert rel_csrc in cmake, f"Missing {rel_csrc} in csrc/CMakeLists.txt"
        assert f"csrc/{rel_csrc}" in setup_cuda, f"Missing csrc/{rel_csrc} in setup_cuda.py"

    # Every launch_* symbol declared in bindings.cpp must be defined in a .cu file.
    declared = set(re.findall(r"\b(launch_[a-zA-Z0-9_]+)\s*\(", bindings))
    assert len(declared) >= 13, f"Expected >=13 CUDA launchers, found {sorted(declared)}"
    for sym in sorted(declared):
        assert f"cudaError_t {sym}(" in all_cu_src, f"Launcher {sym} declared in bindings.cpp not found in .cu sources"
