"""Comprehensive tests for HPC-Kernels-Lab v0.4: FlashDecoding Split-K, Ascend 910B/Ascend C, and CUDA Graphs."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest

import hpc_kernels
from hpc_kernels.common import (
    HARDWARE_SM_COUNTS,
    flash_decoding_flops,
    flash_decoding_occupancy_analysis,
    flash_decoding_splitk_numpy_ref,
)
from hpc_kernels.core import (
    ASCEND_910B_UB_CAPACITY_BYTES,
    HARDWARE_PRESETS,
    CudaGraphRunner,
    align32,
    analyze_ascend_ub_tiling,
    analyze_cuda_graph_amortization,
    analyze_roofline,
    compare_arrays,
    list_kernels,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _contiguous_gqa_attention_ref(q: np.ndarray, k: np.ndarray, v: np.ndarray, scale: float) -> np.ndarray:
    """Reference contiguous FP64 GQA decode attention without KV splitting."""
    batch, num_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    gqa_group = num_heads // num_kv_heads
    out = np.zeros((batch, num_heads, head_dim), dtype=np.float64)
    for b in range(batch):
        for h in range(num_heads):
            kv_h = h // gqa_group
            logits = (k[b, kv_h] @ q[b, h]) * scale
            logits -= np.max(logits)
            probs = np.exp(logits) / np.sum(np.exp(logits))
            out[b, h] = probs @ v[b, kv_h]
    return out


def test_flash_decoding_splitk_exactness_across_splits_and_edge_cases() -> None:
    rng = np.random.default_rng(4001)
    batch, num_heads, num_kv_heads, head_dim = 2, 8, 2, 32
    scale = 1.0 / math.sqrt(head_dim)

    # Non-divisible KV length S_kv = 37 across splits {1, 2, 4, 8, 16}.
    kv_len = 37
    q = rng.standard_normal((batch, num_heads, head_dim)).astype(np.float64)
    k = rng.standard_normal((batch, num_kv_heads, kv_len, head_dim)).astype(np.float64)
    v = rng.standard_normal((batch, num_kv_heads, kv_len, head_dim)).astype(np.float64)
    ref = _contiguous_gqa_attention_ref(q, k, v, scale)

    for num_splits in (1, 2, 4, 8, 16):
        out = flash_decoding_splitk_numpy_ref(q, k, v, num_splits=num_splits, scale=scale)
        rep = compare_arrays(out, ref, atol=1e-12, rtol=1e-12)
        assert rep.passed, f"num_splits={num_splits}: {rep}"

    # Edge case: num_splits > S_kv (more splits than tokens -> empty splits must not yield NaN).
    kv_short = 5
    k_short = rng.standard_normal((batch, num_kv_heads, kv_short, head_dim)).astype(np.float64)
    v_short = rng.standard_normal((batch, num_kv_heads, kv_short, head_dim)).astype(np.float64)
    ref_short = _contiguous_gqa_attention_ref(q, k_short, v_short, scale)
    out_short = flash_decoding_splitk_numpy_ref(q, k_short, v_short, num_splits=16, scale=scale)
    rep_short = compare_arrays(out_short, ref_short, atol=1e-12, rtol=1e-12)
    assert rep_short.passed and rep_short.all_finite, rep_short

    # Verify FLOPs helper matches exact 4 * B * H * S_kv * D.
    assert flash_decoding_flops(batch, num_heads, kv_len, head_dim) == float(
        4 * batch * num_heads * kv_len * head_dim
    )


def test_flash_decoding_h100_sm_occupancy_speedup_and_stage2_overhead() -> None:
    # Small-batch decode: B=1, H=8, H_kv=2, S_kv=4096, D=128, num_splits=16 on H100 PCIe (114 SMs).
    rep = flash_decoding_occupancy_analysis(
        batch_size=1,
        num_heads=8,
        num_kv_heads=2,
        kv_len=4096,
        head_dim=128,
        num_splits=16,
        dtype_bytes=2,
        hardware="H100_PCIE",
    )
    assert rep.num_sms == HARDWARE_SM_COUNTS["H100_PCIE"] == 114
    assert math.isclose(rep.standard_sm_utilization, 8.0 / 114.0, rel_tol=1e-9)
    assert math.isclose(rep.splitk_sm_utilization, 1.0, rel_tol=1e-9)
    expected_stage2 = float(2 * 1 * 8 * 16 * (128 + 2) * 4)
    assert rep.stage2_overhead_bytes == expected_stage2
    assert rep.net_bandwidth_speedup > 5.0, rep
    assert rep.effective_bw_gbs > 1500.0, rep

    # Over-splitting past SM saturation increases Stage 2 overhead and lowers net speedup.
    rep_oversplit = flash_decoding_occupancy_analysis(
        batch_size=1,
        num_heads=8,
        num_kv_heads=2,
        kv_len=4096,
        head_dim=128,
        num_splits=256,
        dtype_bytes=2,
        hardware="H100_PCIE",
    )
    assert rep_oversplit.net_bandwidth_speedup < rep.net_bandwidth_speedup


def test_ascend_910b_roofline_ub_tiling_and_ascendc_static_audit() -> None:
    # 1. ASCEND_910B preset in HARDWARE_PRESETS alongside all existing presets.
    for key in ("H100_PCIE", "H100_SXM5", "A100_80GB", "RTX_4090", "ASCEND_910B"):
        assert key in HARDWARE_PRESETS
    ascend = HARDWARE_PRESETS["ASCEND_910B"]
    assert ascend.peak_fp32_tflops == 80.0
    assert ascend.peak_fp16_tensor_tflops == 320.0
    assert ascend.hbm_bandwidth_gbs == 1200.0
    rf = analyze_roofline(
        flops=120e12,
        bytes_moved=120e9,
        elapsed_ms=1000.0,
        hardware="ASCEND_910B",
        precision="fp16",
    )
    assert rf.regime == "compute-bound"
    assert math.isclose(rf.roofline_ceiling_tflops, 320.0, rel_tol=1e-9)

    # 2. Ascend 910B 256 KB UB tiling & 32-byte alignment verification.
    assert align32(0) == 0
    assert align32(1) == 32
    assert align32(32) == 32
    assert align32(33) == 64

    fit_rep = analyze_ascend_ub_tiling(
        "fused_rmsnorm",
        tile_elements=4096,
        dtype_bytes=4,
        num_input_buffers=2,
        num_output_buffers=1,
        num_scratch_buffers=2,
        double_buffer=True,
    )
    assert fit_rep.is_32b_aligned
    assert fit_rep.fits_in_ub
    assert fit_rep.ub_capacity_bytes == ASCEND_910B_UB_CAPACITY_BYTES == 262144
    assert fit_rep.total_ub_bytes == 8 * 16384  # (2+1)*2 + 2 = 8 slots of 16 KB
    assert math.isclose(fit_rep.ub_utilization_pct, 50.0, rel_tol=1e-9)
    assert fit_rep.recommended_max_tile_elements == 8192

    # Unaligned & overflowing tile must report is_32b_aligned=False and fits_in_ub=False.
    overflow_rep = analyze_ascend_ub_tiling(
        "fused_rmsnorm",
        tile_elements=9001,
        dtype_bytes=4,
        num_input_buffers=2,
        num_output_buffers=1,
        num_scratch_buffers=2,
        double_buffer=True,
    )
    assert not overflow_rep.is_32b_aligned
    assert not overflow_rep.fits_in_ub
    assert overflow_rep.aligned_tile_bytes % 32 == 0
    assert overflow_rep.recommended_max_tile_elements == 8192

    # 3. Static audit of Ascend C design-note sources archived under docs/ascend_design_notes/.
    ascend_dir = REPO_ROOT / "docs" / "ascend_design_notes"
    assert (ascend_dir / "README.md").is_file()
    cpp_files = sorted(ascend_dir.glob("*.cpp"))
    assert len(cpp_files) >= 2
    for cpp in cpp_files:
        src = cpp.read_text(encoding="utf-8")
        for required_token in (
            '#include "kernel_operator.h"',
            "TPipe",
            "TQue",
            "TBuf",
            "CopyIn",
            "Compute",
            "CopyOut",
            "DataCopy",
            "BUFFER_NUM",
        ):
            assert required_token in src, f"{cpp.name} missing Ascend C token {required_token!r}"


def test_cuda_graph_runner_eager_fallback_and_amortization_model() -> None:
    # 1. CudaGraphRunner eager CPU fallback contract.
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    scale = np.array([2.0], dtype=np.float32)
    call_counter = {"n": 0}

    def step(buf: np.ndarray, factor: np.ndarray) -> np.ndarray:
        call_counter["n"] += 1
        return buf * factor + 1.0

    runner = CudaGraphRunner(step)
    with pytest.raises(RuntimeError):
        runner.replay()

    out0 = runner.capture(x, scale)
    assert runner.is_captured
    assert runner.backend == "eager_fallback"
    assert runner.replay_count == 0
    assert np.allclose(out0, np.array([3.0, 5.0, 7.0, 9.0], dtype=np.float32))

    # Mutate static input buffer in-place and replay (exact static-shape graph contract).
    x[:] = np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
    out1 = runner.replay()
    assert runner.replay_count == 1
    assert call_counter["n"] == 2
    assert np.allclose(out1, np.array([21.0, 41.0, 61.0, 81.0], dtype=np.float32))

    # 2. Host launch-overhead amortization on 120 micro-kernels of 2 us compute.
    amort = analyze_cuda_graph_amortization(
        num_kernels_per_step=120,
        kernel_compute_us=2.0,
        eager_launch_overhead_us=6.0,
        graph_launch_overhead_us=12.0,
    )
    assert amort.regime == "launch-bound"
    assert math.isclose(amort.eager_total_us, 960.0, rel_tol=1e-9)
    assert math.isclose(amort.graph_total_us, 252.0, rel_tol=1e-9)
    assert amort.speedup > 3.0, amort
    assert math.isclose(amort.launch_overhead_reduction, 60.0, rel_tol=1e-9)


def test_v04_registry_version_and_complete_10_cu_18_launcher_audit() -> None:
    version = hpc_kernels.__version__
    major_minor = tuple(int(p) for p in version.split(".")[:2])
    assert major_minor >= (0, 4)

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    setup_cuda = (REPO_ROOT / "setup_cuda.py").read_text(encoding="utf-8")
    assert f'version = "{version}"' in pyproject
    assert f'version="{version}"' in setup_cuda

    reg_common = set(list_kernels(domain="common"))
    assert "common/flash_decoding/numpy_ref" in reg_common
    assert "common/flash_decoding/triton" in reg_common

    csrc_dir = REPO_ROOT / "csrc"
    bindings = (csrc_dir / "bindings.cpp").read_text(encoding="utf-8")
    cmake = (csrc_dir / "CMakeLists.txt").read_text(encoding="utf-8")

    cu_files = sorted(csrc_dir.rglob("*.cu"))
    assert len(cu_files) == 10, f"Expected 10 .cu files, found {len(cu_files)}: {cu_files}"
    all_cu_src = "\n".join(p.read_text(encoding="utf-8") for p in cu_files)

    for cu in cu_files:
        rel_csrc = cu.relative_to(csrc_dir).as_posix()
        assert rel_csrc in cmake, f"Missing {rel_csrc} in csrc/CMakeLists.txt"
        assert f"csrc/{rel_csrc}" in setup_cuda, f"Missing csrc/{rel_csrc} in setup_cuda.py"

    declared = set(re.findall(r"\b(launch_[a-zA-Z0-9_]+)\s*\(", bindings))
    assert len(declared) == 18, f"Expected 18 CUDA launchers, found {len(declared)}: {sorted(declared)}"
    assert "launch_flash_decoding_splitk_f32" in declared
    assert "launch_flash_decoding_reduce_f32" in declared
    for sym in sorted(declared):
        assert f"cudaError_t {sym}(" in all_cu_src, f"Launcher {sym} missing from .cu files"
