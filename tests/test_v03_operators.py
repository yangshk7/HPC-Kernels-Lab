"""Comprehensive tests for HPC-Kernels-Lab v0.3: PagedAttention, FP8 E4M3FN GEMM, and 2D Weighted Laplacian/PCG."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from hpc_kernels.common import (
    FP8_E4M3FN_MAX,
    compute_quantization_error,
    dequantize_fp8_blockwise,
    fp8_block_gemm_numpy_ref,
    fp8_e4m3fn_decode,
    fp8_e4m3fn_encode,
    fp8_gemm_traffic_analysis,
    paged_attention_numpy_ref,
    paged_attention_traffic_analysis,
    quantize_fp8_blockwise,
)
from hpc_kernels.core.correctness import compare_arrays
from hpc_kernels.core.spec import list_kernels
from hpc_kernels.diff_sar import (
    solve_weighted_poisson_pcg_numpy_ref,
    weighted_laplacian_2d_numpy_ref,
    weighted_laplacian_traffic_analysis,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_paged_attention_matches_contiguous_gqa_attention_to_machine_precision() -> None:
    rng = np.random.default_rng(3001)
    batch, num_heads, num_kv_heads, head_dim = 3, 8, 2, 32
    block_size = 8
    context_lens = np.array([5, 19, 24], dtype=np.int32)
    max_blocks = 4
    num_phys_blocks = 20

    q = rng.standard_normal((batch, num_heads, head_dim)).astype(np.float64)
    k_cache = rng.standard_normal((num_phys_blocks, num_kv_heads, block_size, head_dim)).astype(np.float64)
    v_cache = rng.standard_normal((num_phys_blocks, num_kv_heads, block_size, head_dim)).astype(np.float64)

    # Shuffled non-contiguous physical block assignment per sequence.
    perm = rng.permutation(num_phys_blocks)
    block_tables = np.zeros((batch, max_blocks), dtype=np.int32)
    cursor = 0
    for b in range(batch):
        nb = math.ceil(int(context_lens[b]) / block_size)
        block_tables[b, :nb] = perm[cursor : cursor + nb]
        cursor += nb

    out_paged = paged_attention_numpy_ref(q, k_cache, v_cache, block_tables, context_lens)

    # Reference: reconstruct contiguous K, V per sequence and compute exact GQA softmax attention.
    out_ref = np.zeros_like(q)
    scale = 1.0 / math.sqrt(head_dim)
    gqa_group = num_heads // num_kv_heads
    for b in range(batch):
        clen = int(context_lens[b])
        nb = math.ceil(clen / block_size)
        k_seq = np.concatenate([k_cache[int(block_tables[b, p])] for p in range(nb)], axis=1)[:, :clen, :]
        v_seq = np.concatenate([v_cache[int(block_tables[b, p])] for p in range(nb)], axis=1)[:, :clen, :]
        for h in range(num_heads):
            kv_h = h // gqa_group
            logits = (k_seq[kv_h] @ q[b, h]) * scale
            logits -= np.max(logits)
            probs = np.exp(logits) / np.sum(np.exp(logits))
            out_ref[b, h] = probs @ v_seq[kv_h]

    rep = compare_arrays(out_paged, out_ref, atol=1e-12, rtol=1e-12)
    assert rep.passed, rep

    # Analytical KV-cache capacity gain under realistic mixed lengths (avg 512 vs max 4096).
    pa_rf = paged_attention_traffic_analysis(
        batch_size=32, num_heads=32, num_kv_heads=8, head_dim=128, avg_context_len=512, max_seq_len=4096
    )
    assert pa_rf.memory_capacity_gain >= 7.5
    assert pa_rf.regime == "memory-bound"


def test_fp8_e4m3fn_codec_block_gemm_and_hopper_roofline() -> None:
    # Bit-exact E4M3FN spot checks (OCP FP8 spec): 0x00=0, 0x01=2^-9, 0x38=1.0, 0x7E=448.0, 0x7F=NaN.
    decoded = fp8_e4m3fn_decode(np.array([0x00, 0x01, 0x38, 0x7E, 0xFE], dtype=np.uint8))
    assert decoded[0] == 0.0
    assert math.isclose(float(decoded[1]), 2.0**-9, rel_tol=1e-6)
    assert float(decoded[2]) == 1.0
    assert float(decoded[3]) == FP8_E4M3FN_MAX
    assert float(decoded[4]) == -FP8_E4M3FN_MAX
    assert np.isnan(fp8_e4m3fn_decode(np.array([0x7F], dtype=np.uint8))[0])

    # Round-trip exact representable values.
    exact_vals = np.array([-448.0, -3.5, -0.5, 0.0, 0.25, 1.0, 14.0, 448.0], dtype=np.float32)
    assert np.allclose(fp8_e4m3fn_decode(fp8_e4m3fn_encode(exact_vals)), exact_vals, atol=0.0)

    # DeepSeek-V3 style block-scaled FP8 GEMM beats per-tensor FP8 strongly under localized outlier spikes!
    rng = np.random.default_rng(3002)
    a = rng.standard_normal((32, 256)).astype(np.float32)
    b = rng.standard_normal((256, 128)).astype(np.float32)
    # Inject an extreme outlier (>448 / 2^-6 ~ 28,672) pushing per-tensor FP8 E4M3FN into subnormal underflow!
    a[0, :4] *= 1.0e5
    ref = a.astype(np.float64) @ b.astype(np.float64)

    a_blk, sa_blk = quantize_fp8_blockwise(a, block_rows=1, block_cols=64)
    b_blk, sb_blk = quantize_fp8_blockwise(b, block_rows=64, block_cols=64)
    a_ten, sa_ten = quantize_fp8_blockwise(a, block_rows=32, block_cols=256)
    b_ten, sb_ten = quantize_fp8_blockwise(b, block_rows=256, block_cols=128)

    c_blk = fp8_block_gemm_numpy_ref(a_blk, b_blk, sa_blk, sb_blk, block_k=64, block_n=64)
    c_ten = fp8_block_gemm_numpy_ref(a_ten, b_ten, sa_ten, sb_ten, block_k=256, block_n=128)

    # Compare non-outlier rows (1:) where per-tensor FP8 suffers severe subnormal collapse.
    err_blk = compute_quantization_error(ref[1:], c_blk[1:])
    err_ten = compute_quantization_error(ref[1:], c_ten[1:])
    assert err_blk.sqnr_db > 25.0, err_blk
    assert err_blk.sqnr_db > err_ten.sqnr_db + 5.0, f"blk={err_blk}, ten={err_ten}"

    # Verify dequantize helper consistency.
    a_deq = dequantize_fp8_blockwise(a_blk, sa_blk, block_rows=1, block_cols=64)
    assert compute_quantization_error(a, a_deq).sqnr_db > 24.0

    # Hopper H100 FP8 Roofline speedup on large compute-bound GEMM approaches 2.0x.
    rf = fp8_gemm_traffic_analysis(2048, 4096, 4096, hardware="H100_PCIE")
    assert rf.fp8_regime == "compute-bound"
    assert rf.roofline_speedup >= 1.95


def test_weighted_laplacian_self_adjoint_and_masked_poisson_harmonic_inpaint() -> None:
    rng = np.random.default_rng(3003)
    nx, ny = 24, 28
    u = rng.standard_normal((nx, ny)).astype(np.float64)
    v = rng.standard_normal((nx, ny)).astype(np.float64)
    wx = rng.uniform(0.05, 1.0, size=(nx - 1, ny)).astype(np.float64)
    wy = rng.uniform(0.05, 1.0, size=(nx, ny - 1)).astype(np.float64)
    pin = rng.uniform(0.0, 0.5, size=(nx, ny)).astype(np.float64)

    au = weighted_laplacian_2d_numpy_ref(u, wx, wy, diag_pin=pin)
    av = weighted_laplacian_2d_numpy_ref(v, wx, wy, diag_pin=pin)

    # Exact discrete self-adjointness <A u, v> == <u, A v> and PSD <A u, u> >= 0.
    lhs = float(np.sum(au * v))
    rhs = float(np.sum(u * av))
    assert math.isclose(lhs, rhs, rel_tol=1e-12, abs_tol=1e-12)
    assert float(np.sum(au * u)) >= 0.0

    # Reconstruct an exact discrete-harmonic field u(x,y) = x^2 - y^2 on an isotropic square grid across a hole!
    n_sq = 24
    xs = np.linspace(-1.0, 1.0, n_sq)
    ys = np.linspace(-1.0, 1.0, n_sq)
    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    u_true = xx**2 - yy**2  # Exact discrete 5-point harmonic function when dx == dy!
    valid = np.ones((n_sq, n_sq), dtype=bool)
    valid[8:16, 8:16] = False  # Masked interior cavity

    gx = np.diff(u_true, axis=0)
    gy = np.diff(u_true, axis=1)
    wx_m = (valid[1:, :] & valid[:-1, :]).astype(np.float64)
    wy_m = (valid[:, 1:] & valid[:, :-1]).astype(np.float64)
    pin_w = np.where(valid, 0.1, 0.0)

    # Weak harmonic continuation (hole_stiffness=1e-3) avoids flat-membrane boundary drag vs hole_stiffness=1.0!
    u_rec, info = solve_weighted_poisson_pcg_numpy_ref(
        gx, gy, wx_m, wy_m, pin_val=u_true, pin_weight=pin_w, hole_stiffness=1e-3, maxiter=200, tol=1e-9
    )
    u_drag, _ = solve_weighted_poisson_pcg_numpy_ref(
        gx, gy, wx_m, wy_m, pin_val=u_true, pin_weight=pin_w, hole_stiffness=1.0, maxiter=200, tol=1e-9
    )
    assert info == 0
    err_harmonic = float(np.max(np.abs(u_rec - u_true)))
    err_drag = float(np.max(np.abs(u_drag - u_true)))
    assert err_harmonic < 5e-3, f"harmonic err={err_harmonic}"
    assert err_harmonic < 0.1 * err_drag, f"harmonic={err_harmonic}, drag={err_drag}"

    # Analytical Halo-Tiled SMEM HBM reduction (~2.1x vs naive 5-point gather).
    lap_rf = weighted_laplacian_traffic_analysis(512, 512, hardware="H100_PCIE")
    assert lap_rf.hbm_traffic_reduction > 2.0


def test_v03_registry_and_complete_cuda_launcher_audit() -> None:
    reg_common = set(list_kernels(domain="common"))
    reg_diff = set(list_kernels(domain="diff_sar"))
    assert any(k.startswith("common/paged_attention/") for k in reg_common)
    assert any(k.startswith("common/fp8_block_gemm/") for k in reg_common)
    assert any(k.startswith("diff_sar/weighted_laplacian_2d/") for k in reg_diff)
    assert any(k.startswith("diff_sar/masked_poisson_pcg/") for k in reg_diff)

    csrc_dir = REPO_ROOT / "csrc"
    bindings = (csrc_dir / "bindings.cpp").read_text(encoding="utf-8")
    cmake = (csrc_dir / "CMakeLists.txt").read_text(encoding="utf-8")
    setup_cuda = (REPO_ROOT / "setup_cuda.py").read_text(encoding="utf-8")

    cu_files = sorted(csrc_dir.rglob("*.cu"))
    assert len(cu_files) >= 9
    all_cu_src = "\n".join(p.read_text(encoding="utf-8") for p in cu_files)

    for cu in cu_files:
        rel_csrc = cu.relative_to(csrc_dir).as_posix()
        assert rel_csrc in cmake, f"Missing {rel_csrc} in csrc/CMakeLists.txt"
        assert f"csrc/{rel_csrc}" in setup_cuda, f"Missing csrc/{rel_csrc} in setup_cuda.py"

    declared = set(re.findall(r"\b(launch_[a-zA-Z0-9_]+)\s*\(", bindings))
    assert len(declared) >= 16, f"Expected >=16 CUDA launchers, found {len(declared)}: {sorted(declared)}"
    for sym in sorted(declared):
        assert f"cudaError_t {sym}(" in all_cu_src, f"Launcher {sym} missing from .cu files"
