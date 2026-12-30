"""Reproducible CPU reference, analytical H100 Roofline, and optional GPU Triton benchmark runner.

Runs cleanly on CPU-only hosts (measuring verified NumPy reference timings and exact analytical
HBM traffic / Roofline projections) and automatically unlocks CUDA-event-timed Triton vs PyTorch
benchmarks when PyTorch + Triton + an NVIDIA GPU are available.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from hpc_kernels.common import (  # noqa: E402
    attention_flops,
    build_rope_cos_sin,
    flash_attention_numpy_ref,
    flash_attention_traffic_analysis,
    flash_attention_triton,
    flash_decoding_flops,
    flash_decoding_occupancy_analysis,
    flash_decoding_splitk_numpy_ref,
    fp8_block_gemm_numpy_ref,
    fp8_gemm_traffic_analysis,
    gemm_bytes,
    gemm_flops,
    gemm_numpy_ref,
    gemm_roofline_spec,
    gemm_triton,
    online_softmax_bytes,
    online_softmax_flops,
    online_softmax_numpy_ref,
    online_softmax_triton,
    paged_attention_flops,
    paged_attention_numpy_ref,
    paged_attention_traffic_analysis,
    quant_gemm_traffic_analysis,
    quantize_fp8_blockwise,
    quantize_per_channel_int8,
    rmsnorm_bytes,
    rmsnorm_flops,
    rmsnorm_numpy_ref,
    rmsnorm_triton,
    rope_bytes,
    rope_flops,
    rope_numpy_ref,
    rope_traffic_analysis,
    standard_attention_numpy_ref,
    swiglu_bytes,
    swiglu_flops,
    swiglu_numpy_ref,
    swiglu_traffic_analysis,
    w8a8_gemm_numpy_ref,
    w8a16_gemm_numpy_ref,
)
from hpc_kernels.core import (  # noqa: E402
    HARDWARE_PRESETS,
    BenchmarkResult,
    analyze_ascend_ub_tiling,
    analyze_cuda_graph_amortization,
    benchmark_callable,
    render_markdown_table,
)
from hpc_kernels.diff_sar import (  # noqa: E402
    backprojection_flops,
    backprojection_numpy_ref,
    backprojection_traffic_analysis,
    backprojection_triton,
    keys_cubic_flops,
    keys_cubic_interp_numpy_ref,
    keys_cubic_interp_triton,
    keys_cubic_traffic_analysis,
    synthesize_point_target_echo,
    two_way_wavenumber,
    weighted_laplacian_2d_numpy_ref,
    weighted_laplacian_flops,
    weighted_laplacian_traffic_analysis,
)


def _format_mb(n_bytes: float) -> str:
    return f"{n_bytes / (1024.0 * 1024.0):.2f} MB"


def run_cpu_reference_benchmarks(iters: int = 10, warmup: int = 3) -> list[BenchmarkResult]:
    """Benchmark NumPy CPU reference oracles for Module A and Module B."""
    rng = np.random.default_rng(42)
    results: list[BenchmarkResult] = []

    # Module A: GEMM 256x256x256 FP32
    m, n, k = 256, 256, 256
    a = rng.standard_normal((m, k)).astype(np.float32)
    b = rng.standard_normal((k, n)).astype(np.float32)
    results.append(
        benchmark_callable(
            "common/gemm/numpy_ref (256x256x256 FP32)",
            lambda: gemm_numpy_ref(a, b, accumulate_fp64=False),
            warmup=warmup,
            iters=iters,
            flops=gemm_flops(m, n, k),
            bytes_moved=gemm_bytes(m, n, k, dtype_bytes=4),
        )
    )

    # Module A: Online Softmax 512x1024 FP32
    s_rows, s_cols = 512, 1024
    x_sm = rng.standard_normal((s_rows, s_cols)).astype(np.float32)
    results.append(
        benchmark_callable(
            "common/online_softmax/numpy_ref (512x1024 FP32)",
            lambda: online_softmax_numpy_ref(x_sm, block_size=128),
            warmup=warmup,
            iters=iters,
            flops=online_softmax_flops(s_rows, s_cols),
            bytes_moved=online_softmax_bytes(s_rows, s_cols, dtype_bytes=4, fused=True),
        )
    )

    # Module A: RMSNorm 512x1024 FP32
    w_rms = rng.uniform(0.5, 1.5, size=(s_cols,)).astype(np.float32)
    results.append(
        benchmark_callable(
            "common/rmsnorm/numpy_ref (512x1024 FP32)",
            lambda: rmsnorm_numpy_ref(x_sm, w_rms),
            warmup=warmup,
            iters=iters,
            flops=rmsnorm_flops(s_rows, s_cols),
            bytes_moved=rmsnorm_bytes(s_rows, s_cols, dtype_bytes=4, fused=True),
        )
    )

    # Module A: FlashAttention-2 vs Standard Attention (B=1, H=4, N=128, D=64)
    bs, nh, seq_n, hd = 1, 4, 128, 64
    q = rng.standard_normal((bs, nh, seq_n, hd)).astype(np.float32)
    kv_k = rng.standard_normal((bs, nh, seq_n, hd)).astype(np.float32)
    v = rng.standard_normal((bs, nh, seq_n, hd)).astype(np.float32)
    std_res = benchmark_callable(
        "common/standard_attention/numpy_ref (1x4x128x64)",
        lambda: standard_attention_numpy_ref(q, kv_k, v, causal=True),
        warmup=warmup,
        iters=iters,
        flops=attention_flops(bs, nh, seq_n, hd, causal=True),
        bytes_moved=flash_attention_traffic_analysis(
            bs, nh, seq_n, hd, causal=True, block_m=32, dtype_bytes=4
        ).standard_hbm_bytes,
    )
    results.append(std_res)
    results.append(
        benchmark_callable(
            "common/flash_attention/numpy_ref (1x4x128x64)",
            lambda: flash_attention_numpy_ref(q, kv_k, v, causal=True, block_m=32, block_n=32),
            warmup=warmup,
            iters=iters,
            flops=attention_flops(bs, nh, seq_n, hd, causal=True),
            bytes_moved=flash_attention_traffic_analysis(
                bs, nh, seq_n, hd, causal=True, block_m=32, dtype_bytes=4
            ).flash_hbm_bytes,
            ref_median_ms=std_res.median_ms,
        )
    )

    # Module A v0.2: Fused RoPE (1x8x256x128 FP32), SwiGLU (512x2048 FP32), W8A8/W8A16 INT8 GEMM (256x256x256)
    x_rope = rng.standard_normal((1, 8, 256, 128)).astype(np.float32)
    cos_r, sin_r = build_rope_cos_sin(256, 128, dtype=np.float32)
    results.append(
        benchmark_callable(
            "common/rope/numpy_ref (1x8x256x128 FP32)",
            lambda: rope_numpy_ref(x_rope, cos_r, sin_r),
            warmup=warmup,
            iters=iters,
            flops=rope_flops(256, 8, 128),
            bytes_moved=rope_bytes(256, 8, 128, dtype_bytes=4, fused=True),
        )
    )
    gate_sw = rng.standard_normal((512, 2048)).astype(np.float32)
    up_sw = rng.standard_normal((512, 2048)).astype(np.float32)
    results.append(
        benchmark_callable(
            "common/swiglu/numpy_ref (512x2048 FP32)",
            lambda: swiglu_numpy_ref(gate_sw, up_sw),
            warmup=warmup,
            iters=iters,
            flops=swiglu_flops(512, 2048),
            bytes_moved=swiglu_bytes(512, 2048, dtype_bytes=4, fused=True),
        )
    )
    a_q, sa = quantize_per_channel_int8(a, axis=1)
    b_q, sb = quantize_per_channel_int8(b, axis=0)
    results.append(
        benchmark_callable(
            "common/w8a8_int8_gemm/numpy_ref (256x256x256 INT8)",
            lambda: w8a8_gemm_numpy_ref(a_q, b_q, sa, sb),
            warmup=warmup,
            iters=iters,
            flops=gemm_flops(m, n, k),
            bytes_moved=quant_gemm_traffic_analysis(m, n, k).w8a8_bytes,
        )
    )
    results.append(
        benchmark_callable(
            "common/w8a16_int8_gemm/numpy_ref (256x256x256 W8A16)",
            lambda: w8a16_gemm_numpy_ref(a, b_q, sb),
            warmup=warmup,
            iters=iters,
            flops=gemm_flops(m, n, k),
            bytes_moved=quant_gemm_traffic_analysis(m, n, k).w8a16_bytes,
        )
    )

    # Module A v0.3: PagedAttention GQA Decode (B=4, H=8/2, ctx=128, D=64) & FP8 E4M3FN Block GEMM (128x128x128)
    pa_q = rng.standard_normal((4, 8, 64)).astype(np.float32)
    pa_k = rng.standard_normal((64, 2, 16, 64)).astype(np.float32)
    pa_v = rng.standard_normal((64, 2, 16, 64)).astype(np.float32)
    pa_bt = np.arange(32, dtype=np.int32).reshape(4, 8)
    pa_cl = np.full(4, 128, dtype=np.int32)
    pa_rf = paged_attention_traffic_analysis(4, 8, 2, 64, 128, 1024, block_size=16, dtype_bytes=4)
    results.append(
        benchmark_callable(
            "common/paged_attention/numpy_ref (B=4,H=8/2,ctx=128)",
            lambda: paged_attention_numpy_ref(pa_q, pa_k, pa_v, pa_bt, pa_cl),
            warmup=warmup,
            iters=iters,
            flops=paged_attention_flops(4, 8, 128, 64),
            bytes_moved=pa_rf.decode_hbm_bytes,
        )
    )
    fp8_a, fp8_sa = quantize_fp8_blockwise(a[:128, :128], block_rows=1, block_cols=64)
    fp8_b, fp8_sb = quantize_fp8_blockwise(b[:128, :128], block_rows=64, block_cols=64)
    fp8_rf = fp8_gemm_traffic_analysis(128, 128, 128, block_k=64, block_n=64)
    results.append(
        benchmark_callable(
            "common/fp8_block_gemm/numpy_ref (128x128x128 E4M3)",
            lambda: fp8_block_gemm_numpy_ref(fp8_a, fp8_b, fp8_sa, fp8_sb, block_k=64, block_n=64),
            warmup=warmup,
            iters=iters,
            flops=fp8_rf.flops,
            bytes_moved=fp8_rf.fp8_bytes,
        )
    )

    # Module A v0.4: FlashDecoding Split-K GQA Decode (B=1, H=8/2, S_kv=256, D=64, splits=8)
    fd_q = rng.standard_normal((1, 8, 64)).astype(np.float32)
    fd_k = rng.standard_normal((1, 2, 256, 64)).astype(np.float32)
    fd_v = rng.standard_normal((1, 2, 256, 64)).astype(np.float32)
    fd_occ = flash_decoding_occupancy_analysis(1, 8, 2, 256, 64, num_splits=8, dtype_bytes=4)
    results.append(
        benchmark_callable(
            "common/flash_decoding/numpy_ref (B=1,H=8/2,S=256,K=8)",
            lambda: flash_decoding_splitk_numpy_ref(fd_q, fd_k, fd_v, num_splits=8),
            warmup=warmup,
            iters=iters,
            flops=flash_decoding_flops(1, 8, 256, 64),
            bytes_moved=fd_occ.splitk_total_hbm_bytes,
        )
    )

    # Module B v0.3: Generic 2D Weighted Neumann Laplacian (256x256 FP32)
    wl_u = rng.standard_normal((256, 256)).astype(np.float32)
    wl_wx = rng.uniform(0.1, 1.0, size=(255, 256)).astype(np.float32)
    wl_wy = rng.uniform(0.1, 1.0, size=(256, 255)).astype(np.float32)
    wl_rf = weighted_laplacian_traffic_analysis(256, 256, dtype_bytes=4)
    results.append(
        benchmark_callable(
            "diff_sar/weighted_laplacian_2d/numpy_ref (256x256 FP32)",
            lambda: weighted_laplacian_2d_numpy_ref(wl_u, wl_wx, wl_wy),
            warmup=warmup,
            iters=iters,
            flops=weighted_laplacian_flops(256, 256),
            bytes_moved=wl_rf.halo_tiled_hbm_bytes_per_iter,
        )
    )

    # Module B: Keys Cubic 1D Complex Interpolation (Na=64, Nr=512, K=1024)
    na_c, nr_c, k_c = 64, 512, 1024
    sig_re = rng.standard_normal((na_c, nr_c)).astype(np.float32)
    sig_im = rng.standard_normal((na_c, nr_c)).astype(np.float32)
    idx_f = rng.uniform(2.0, nr_c - 4.0, size=(na_c, k_c)).astype(np.float32)
    cubic_tr = keys_cubic_traffic_analysis(na_c, nr_c, k_c, dtype_bytes=4)
    results.append(
        benchmark_callable(
            "diff_sar/keys_cubic_interp/numpy_ref (64x512->1024)",
            lambda: keys_cubic_interp_numpy_ref(sig_re, sig_im, idx_f),
            warmup=warmup,
            iters=iters,
            flops=cubic_tr.flops,
            bytes_moved=cubic_tr.fused_hbm_bytes,
        )
    )

    # Module B: Time-Domain Complex Backprojection (Na=64, Nr=256, K=32x32=1024)
    na_bp, nr_bp = 64, 256
    apc = np.stack(
        [
            np.linspace(-20.0, 20.0, na_bp),
            np.full(na_bp, -200.0),
            np.full(na_bp, 150.0),
        ],
        axis=1,
    ).astype(np.float32)
    gx, gy = np.meshgrid(np.linspace(-10.0, 10.0, 32), np.linspace(-10.0, 10.0, 32), indexing="xy")
    grid_xyz = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1).astype(np.float32)
    r0, dr = 200.0, 0.5
    wn = two_way_wavenumber(5.0e9)
    echo_re, echo_im = synthesize_point_target_echo(
        apc,
        np.array([[0.0, 0.0, 0.0]]),
        np.array([1.0 + 0.0j]),
        r0=r0,
        dr=dr,
        nr=nr_bp,
        wavenumber=wn,
        dtype=np.float32,
    )
    bp_tr = backprojection_traffic_analysis(na_bp, nr_bp, grid_xyz.shape[0], dtype_bytes=4)
    results.append(
        benchmark_callable(
            "diff_sar/backprojection/numpy_ref (Na=64, K=1024)",
            lambda: backprojection_numpy_ref(
                echo_re, echo_im, apc, grid_xyz, r0=r0, dr=dr, wavenumber=wn
            ),
            warmup=warmup,
            iters=iters,
            flops=bp_tr.flops,
            bytes_moved=bp_tr.fused_compulsory_hbm_bytes,
        )
    )
    return results


def render_analytical_tables(hardware: str = "H100_PCIE") -> tuple[str, dict[str, Any]]:
    """Build exact analytical H100 Roofline & HBM traffic-reduction Markdown tables."""
    hw = HARDWARE_PRESETS[hardware]
    lines: list[str] = []
    payload: dict[str, Any] = {
        "hardware": hw.name,
        "gemm": [],
        "flash_attention": [],
        "llm_fusion": [],
        "quant_gemm": [],
        "v03_serving_pde": [],
        "v04_decode_ascend_graph": [],
        "backprojection": [],
    }

    # 1. Analytical GEMM Roofline table
    lines.append(f"### Analytical Roofline — Tiled GEMM ({hw.name}, FP32 / FP16 Tensor)")
    lines.append(
        "| Shape (M x N x K) | Precision | FLOPs (G) | Compulsory HBM | AI (FLOP/B) "
        "| Ceiling (TFLOP/s) | Regime | Min Time (ms) |"
    )
    lines.append("| :--- | :---: | ---: | ---: | ---: | ---: | :---: | ---: |")
    for m, n, k, prec, db in [
        (1024, 1024, 1024, "fp32", 4),
        (4096, 4096, 4096, "fp32", 4),
        (4096, 4096, 4096, "fp16", 2),
    ]:
        spec = gemm_roofline_spec(m, n, k, dtype_bytes=db, hardware=hardware, precision=prec)
        payload["gemm"].append(asdict(spec))
        lines.append(
            f"| `{m}x{n}x{k}` | {prec.upper()} | {spec.flops / 1e9:.2f} | {_format_mb(spec.bytes_moved)} "
            f"| {spec.arithmetic_intensity:.1f} | {spec.roofline_ceiling_tflops:.1f} "
            f"| {spec.regime} | {spec.theoretical_min_ms:.4f} |"
        )

    # 2. FlashAttention-2 vs Standard Attention HBM Proof
    lines.append("")
    lines.append("### Analytical HBM Traffic Proof — FlashAttention-2 vs. Standard Attention (B=1, H=8, D=64, FP16)")
    lines.append(
        "| Seq Len (N) | Mode | Std Interm. O(N^2) | Flash Interm. O(N) | Interm. Reduction "
        "| Std HBM Traffic | Flash HBM Traffic | Traffic Reduction |"
    )
    lines.append("| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for seq_n, causal in [(512, False), (2048, False), (4096, False), (4096, True), (8192, True)]:
        rep = flash_attention_traffic_analysis(
            1, 8, seq_n, 64, causal=causal, block_m=128, dtype_bytes=2
        )
        payload["flash_attention"].append(asdict(rep))
        mode = "causal" if causal else "full"
        lines.append(
            f"| {seq_n} | {mode} | {_format_mb(rep.standard_intermediate_bytes)} "
            f"| {_format_mb(rep.flash_intermediate_bytes)} | {rep.intermediate_memory_reduction:.0f}x "
            f"| {_format_mb(rep.standard_hbm_bytes)} | {_format_mb(rep.flash_hbm_bytes)} "
            f"| {rep.hbm_traffic_reduction:.2f}x |"
        )

    # 3. Module A v0.2: LLM Elementwise Fusion (RoPE & SwiGLU) + INT8 Decode/Prefill Roofline
    lines.append("")
    lines.append(f"### Analytical HBM Fusion & INT8 Quantized Decode Roofline ({hw.name}, FP16/INT8)")
    lines.append(
        "| Operator / Shape | Unfused / FP16 HBM | Fused / Quant HBM | HBM Reduction | Roofline Speedup | Regime |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | :---: |")
    for rep_f in (
        rope_traffic_analysis(4096, 32, 128, dtype_bytes=2, hardware=hardware),
        swiglu_traffic_analysis(4096, 11008, dtype_bytes=2, hardware=hardware),
    ):
        payload["llm_fusion"].append(asdict(rep_f))
        lines.append(
            f"| `{rep_f.operator} ({rep_f.shape_desc})` | {_format_mb(rep_f.unfused_hbm_bytes)} "
            f"| {_format_mb(rep_f.fused_hbm_bytes)} | **{rep_f.hbm_traffic_reduction:.2f}x** "
            f"| **{rep_f.hbm_traffic_reduction:.2f}x** | memory-bound |"
        )
    for mq, nq, kq, phase in [(1, 4096, 4096, "decode M=1"), (16, 4096, 4096, "decode M=16"), (2048, 4096, 4096, "prefill M=2048")]:
        qrep = quant_gemm_traffic_analysis(mq, nq, kq, hardware=hardware)
        payload["quant_gemm"].append(asdict(qrep))
        lines.append(
            f"| `W8A16 GEMM ({phase}, 4096x4096)` | {_format_mb(qrep.fp16_bytes)} "
            f"| {_format_mb(qrep.w8a16_bytes)} | **{qrep.w8a16_hbm_reduction:.2f}x** "
            f"| **{qrep.w8a16_roofline_speedup:.2f}x** | {qrep.w8a16_regime} |"
        )
        lines.append(
            f"| `W8A8 INT8 GEMM ({phase}, 4096x4096)` | {_format_mb(qrep.fp16_bytes)} "
            f"| {_format_mb(qrep.w8a8_bytes)} | **{qrep.w8a8_hbm_reduction:.2f}x** "
            f"| **{qrep.w8a8_roofline_speedup:.2f}x** | int8-tc |"
        )

    # 4. Module A/B v0.3: PagedAttention KV Capacity, FP8 Hopper Tensor Core & 2D Halo-Tiled Stencil
    lines.append("")
    lines.append(f"### Analytical v0.3 Serving, FP8 Hopper Tensor Core & 2D PDE Stencil Roofline ({hw.name})")
    lines.append("| Operator / Workload | Baseline Metric | Optimized Metric | Gain / Reduction | Regime |")
    lines.append("| :--- | ---: | ---: | ---: | :---: |")
    pa_rep = paged_attention_traffic_analysis(32, 32, 8, 128, 512, 4096, block_size=16, dtype_bytes=2, hardware=hardware)
    fp8_rep = fp8_gemm_traffic_analysis(2048, 4096, 4096, block_k=128, block_n=128, hardware=hardware)
    wl_rep = weighted_laplacian_traffic_analysis(1024, 1024, tile_xy=16, dtype_bytes=4, hardware=hardware)
    payload["v03_serving_pde"].extend([asdict(pa_rep), asdict(fp8_rep), asdict(wl_rep)])
    lines.append(
        f"| `PagedAttention KV-Cache (B=32, avg=512/max=4096)` | {_format_mb(pa_rep.static_kv_reserved_bytes)} "
        f"| {_format_mb(pa_rep.paged_kv_allocated_bytes)} | **{pa_rep.memory_capacity_gain:.2f}x capacity** | {pa_rep.regime} |"
    )
    lines.append(
        f"| `FP8 E4M3FN Block GEMM (2048x4096x4096)` | {fp8_rep.fp16_min_ms:.4f} ms (FP16) "
        f"| {fp8_rep.fp8_min_ms:.4f} ms (FP8) | **{fp8_rep.roofline_speedup:.2f}x TC speedup** | {fp8_rep.fp8_regime} |"
    )
    lines.append(
        f"| `2D Weighted Laplacian SMEM Halo (1024x1024)` | {_format_mb(wl_rep.naive_hbm_bytes_per_iter)}/it "
        f"| {_format_mb(wl_rep.halo_tiled_hbm_bytes_per_iter)}/it | **{wl_rep.hbm_traffic_reduction:.2f}x HBM cut** | {wl_rep.regime} |"
    )

    # 4b. Module A/Core v0.4: FlashDecoding Split-K Occupancy, Ascend 910B Roofline & UB Tiling, CUDA Graph
    lines.append("")
    lines.append(
        f"### Analytical v0.4 FlashDecoding Split-K, Ascend 910B UB/Roofline & CUDA Graph Amortization ({hw.name} + Ascend 910B)"
    )
    lines.append("| Operator / Architecture | Workload / Config | Baseline | Optimized | Gain / Utilization |")
    lines.append("| :--- | :--- | ---: | ---: | ---: |")
    fd_h100 = flash_decoding_occupancy_analysis(
        1, 8, 2, 4096, 128, num_splits=16, dtype_bytes=2, hardware=hardware
    )
    fd_ascend = flash_decoding_occupancy_analysis(
        1, 8, 2, 4096, 128, num_splits=4, dtype_bytes=2, hardware="ASCEND_910B"
    )
    asc_gemm = gemm_roofline_spec(
        4096, 4096, 4096, dtype_bytes=2, hardware="ASCEND_910B", precision="fp16"
    )
    asc_rms_ub = analyze_ascend_ub_tiling(
        "fused_rmsnorm",
        4096,
        4,
        num_input_buffers=2,
        num_output_buffers=1,
        num_scratch_buffers=2,
        double_buffer=True,
    )
    asc_cubic_ub = analyze_ascend_ub_tiling(
        "fused_keys_cubic",
        1024,
        4,
        num_input_buffers=9,
        num_output_buffers=2,
        num_scratch_buffers=4,
        double_buffer=True,
    )
    cg_rep = analyze_cuda_graph_amortization(
        120, 2.0, eager_launch_overhead_us=6.0, graph_launch_overhead_us=12.0
    )
    payload["v04_decode_ascend_graph"].extend(
        [
            asdict(fd_h100),
            asdict(fd_ascend),
            asdict(asc_gemm),
            asdict(asc_rms_ub),
            asdict(asc_cubic_ub),
            asdict(cg_rep),
        ]
    )
    lines.append(
        f"| `FlashDecoding Split-K ({hw.name})` | `B=1, H=8/2, S=4096, D=128, K=16` "
        f"| {fd_h100.standard_effective_bw_gbs:.1f} GB/s ({fd_h100.standard_sm_utilization * 100:.1f}% SM) "
        f"| {fd_h100.effective_bw_gbs:.1f} GB/s ({fd_h100.splitk_sm_utilization * 100:.0f}% SM) "
        f"| **{fd_h100.net_bandwidth_speedup:.2f}x BW speedup** |"
    )
    lines.append(
        f"| `FlashDecoding Split-K (Ascend 910B)` | `B=1, H=8/2, S=4096, D=128, K=4` "
        f"| {fd_ascend.standard_effective_bw_gbs:.1f} GB/s ({fd_ascend.standard_sm_utilization * 100:.1f}% Core) "
        f"| {fd_ascend.effective_bw_gbs:.1f} GB/s ({fd_ascend.splitk_sm_utilization * 100:.0f}% Core) "
        f"| **{fd_ascend.net_bandwidth_speedup:.2f}x BW speedup** |"
    )
    lines.append(
        f"| `Ascend 910B FP16 Cube Roofline` | `4096x4096x4096 FP16` "
        f"| Ridge {HARDWARE_PRESETS['ASCEND_910B'].ridge_point_fp16:.1f} FLOP/B "
        f"| AI {asc_gemm.arithmetic_intensity:.1f} FLOP/B ({asc_gemm.theoretical_min_ms:.4f} ms) "
        f"| **{asc_gemm.roofline_ceiling_tflops:.0f} TFLOP/s ({asc_gemm.regime})** |"
    )
    lines.append(
        f"| `Ascend 910B UB Tiling (RMSNorm)` | `tile=4096 FP32, BUFFER_NUM=2` "
        f"| 256.0 KB UB cap "
        f"| {asc_rms_ub.total_ub_bytes / 1024.0:.1f} KB (32B aligned) "
        f"| **{asc_rms_ub.ub_utilization_pct:.1f}% UB (max {asc_rms_ub.recommended_max_tile_elements})** |"
    )
    lines.append(
        f"| `Ascend 910B UB Tiling (Keys Cubic)` | `tile=1024 FP32, BUFFER_NUM=2` "
        f"| 256.0 KB UB cap "
        f"| {asc_cubic_ub.total_ub_bytes / 1024.0:.1f} KB (32B aligned) "
        f"| **{asc_cubic_ub.ub_utilization_pct:.1f}% UB (max {asc_cubic_ub.recommended_max_tile_elements})** |"
    )
    lines.append(
        f"| `CUDA Graph Launch Amortization` | `120 kernels x 2.0 us (6us -> 12us)` "
        f"| {cg_rep.eager_total_us:.1f} us ({cg_rep.eager_launch_fraction * 100:.1f}% launch) "
        f"| {cg_rep.graph_total_us:.1f} us ({cg_rep.graph_launch_fraction * 100:.1f}% launch) "
        f"| **{cg_rep.speedup:.2f}x step speedup** |"
    )

    # 5. Fused BP vs Naive Gather-Based BP Roofline Shift
    lines.append("")
    lines.append(f"### Analytical HBM Traffic & Roofline Shift — Fused BP vs. Naive Gather BP ({hw.name}, FP32)")
    lines.append(
        "| Problem (Na, Nr, K) | Naive Peak Interm. | Naive HBM | Fused Compulsory HBM "
        "| HBM Reduction | Naive AI | Fused AI | Regime Shift |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for na, nr, k_side in [(256, 1024, 128), (512, 1024, 256), (1024, 2048, 512)]:
        k_pix = k_side * k_side
        rep = backprojection_traffic_analysis(
            na, nr, k_pix, dtype_bytes=4, block_k=128, hardware=hardware
        )
        payload["backprojection"].append(asdict(rep))
        lines.append(
            f"| `Na={na}, Nr={nr}, {k_side}x{k_side}` | {_format_mb(rep.naive_peak_intermediate_bytes)} "
            f"| {_format_mb(rep.naive_hbm_bytes)} | {_format_mb(rep.fused_compulsory_hbm_bytes)} "
            f"| **{rep.compulsory_hbm_reduction:.1f}x** | {rep.naive_ai:.2f} "
            f"| {rep.fused_compulsory_ai:.1f} | {rep.naive_regime} -> {rep.fused_compulsory_regime} |"
        )

    return "\n".join(lines), payload


def run_gpu_triton_benchmarks(hardware: str = "H100_PCIE") -> list[BenchmarkResult] | None:
    """Run CUDA-event-timed Triton vs PyTorch benchmarks automatically when CUDA + Triton exist."""
    try:
        import torch
        import triton  # noqa: F401
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None

    device = torch.device("cuda")
    results: list[BenchmarkResult] = []

    # 1. GEMM 2048x2048x2048 FP16
    m = n = k = 2048
    a = torch.randn((m, k), device=device, dtype=torch.float16)
    b = torch.randn((k, n), device=device, dtype=torch.float16)
    ref_gemm = benchmark_callable(
        "torch.matmul (2048x2048x2048 FP16)",
        lambda: torch.matmul(a, b),
        warmup=10,
        iters=30,
        use_cuda_events=True,
        flops=gemm_flops(m, n, k),
        bytes_moved=gemm_bytes(m, n, k, dtype_bytes=2),
        hardware=hardware,
        precision="fp16",
    )
    results.append(ref_gemm)
    results.append(
        benchmark_callable(
            "common/gemm/triton (2048x2048x2048 FP16)",
            lambda: gemm_triton(a, b),
            warmup=10,
            iters=30,
            use_cuda_events=True,
            flops=gemm_flops(m, n, k),
            bytes_moved=gemm_bytes(m, n, k, dtype_bytes=2),
            hardware=hardware,
            precision="fp16",
            ref_median_ms=ref_gemm.median_ms,
        )
    )

    # 2. Online Softmax & RMSNorm 4096x2048 FP32
    rows, cols = 4096, 2048
    x = torch.randn((rows, cols), device=device, dtype=torch.float32)
    w = torch.ones((cols,), device=device, dtype=torch.float32)
    ref_sm = benchmark_callable(
        "torch.softmax (4096x2048 FP32)",
        lambda: torch.softmax(x, dim=-1),
        warmup=10,
        iters=30,
        use_cuda_events=True,
        flops=online_softmax_flops(rows, cols),
        bytes_moved=online_softmax_bytes(rows, cols, dtype_bytes=4, fused=True),
        hardware=hardware,
    )
    results.append(ref_sm)
    results.append(
        benchmark_callable(
            "common/online_softmax/triton (4096x2048 FP32)",
            lambda: online_softmax_triton(x),
            warmup=10,
            iters=30,
            use_cuda_events=True,
            flops=online_softmax_flops(rows, cols),
            bytes_moved=online_softmax_bytes(rows, cols, dtype_bytes=4, fused=True),
            hardware=hardware,
            ref_median_ms=ref_sm.median_ms,
        )
    )
    results.append(
        benchmark_callable(
            "common/rmsnorm/triton (4096x2048 FP32)",
            lambda: rmsnorm_triton(x, w),
            warmup=10,
            iters=30,
            use_cuda_events=True,
            flops=rmsnorm_flops(rows, cols),
            bytes_moved=rmsnorm_bytes(rows, cols, dtype_bytes=4, fused=True),
            hardware=hardware,
        )
    )

    # 3. FlashAttention-2 (B=2, H=8, N=1024, D=64, FP16, causal)
    q = torch.randn((2, 8, 1024, 64), device=device, dtype=torch.float16)
    kv_k = torch.randn_like(q)
    v = torch.randn_like(q)
    fa_rep = flash_attention_traffic_analysis(2, 8, 1024, 64, causal=True, block_m=64, dtype_bytes=2)
    results.append(
        benchmark_callable(
            "common/flash_attention/triton (2x8x1024x64 FP16 causal)",
            lambda: flash_attention_triton(q, kv_k, v, causal=True),
            warmup=10,
            iters=30,
            use_cuda_events=True,
            flops=fa_rep.flops,
            bytes_moved=fa_rep.flash_hbm_bytes,
            hardware=hardware,
            precision="fp16",
        )
    )

    # 4. Keys Cubic Interp & Fused BP (Na=512, Nr=1024, K=256x256=65536, FP32)
    na, nr, k_pix = 512, 1024, 256 * 256
    sig_re = torch.randn((na, nr), device=device, dtype=torch.float32)
    sig_im = torch.randn((na, nr), device=device, dtype=torch.float32)
    idx_f = torch.empty((na, k_pix), device=device, dtype=torch.float32).uniform_(2.0, nr - 4.0)
    cubic_rep = keys_cubic_traffic_analysis(na, nr, k_pix, dtype_bytes=4)
    results.append(
        benchmark_callable(
            "diff_sar/keys_cubic_interp/triton (512x1024->65536 FP32)",
            lambda: keys_cubic_interp_triton(sig_re, sig_im, idx_f),
            warmup=10,
            iters=30,
            use_cuda_events=True,
            flops=keys_cubic_flops(na, k_pix),
            bytes_moved=cubic_rep.fused_hbm_bytes,
            hardware=hardware,
        )
    )

    apc = torch.stack(
        [
            torch.linspace(-50.0, 50.0, na, device=device),
            torch.full((na,), -400.0, device=device),
            torch.full((na,), 250.0, device=device),
        ],
        dim=1,
    )
    gx = torch.linspace(-25.0, 25.0, 256, device=device)
    gy = torch.linspace(-25.0, 25.0, 256, device=device)
    mgx, mgy = torch.meshgrid(gx, gy, indexing="xy")
    grid_xyz = torch.stack([mgx.reshape(-1), mgy.reshape(-1), torch.zeros_like(mgx.reshape(-1))], dim=1)
    bp_rep = backprojection_traffic_analysis(na, nr, k_pix, dtype_bytes=4, hardware=hardware)
    results.append(
        benchmark_callable(
            "diff_sar/backprojection/triton (Na=512, Nr=1024, 256x256 FP32)",
            lambda: backprojection_triton(
                sig_re, sig_im, apc, grid_xyz, r0=350.0, dr=0.5, wavenumber=two_way_wavenumber(5.0e9)
            ),
            warmup=10,
            iters=30,
            use_cuda_events=True,
            flops=backprojection_flops(na, k_pix),
            bytes_moved=bp_rep.fused_compulsory_hbm_bytes,
            hardware=hardware,
        )
    )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="HPC-Kernels-Lab CPU/Analytical/GPU Benchmark Runner")
    parser.add_argument(
        "--hardware",
        default="H100_PCIE",
        choices=sorted(HARDWARE_PRESETS),
        help="Target hardware Roofline preset.",
    )
    parser.add_argument("--iters", type=int, default=10, help="CPU benchmark timed iterations.")
    parser.add_argument("--warmup", type=int, default=3, help="CPU benchmark warmup iterations.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path.")
    args = parser.parse_args()

    print(f"# HPC-Kernels-Lab v0.4 Benchmark Report ({platform.system()} / {platform.machine()})\n")
    print("## 1. Local CPU Reference Benchmarks (Verified Execution)\n")
    cpu_results = run_cpu_reference_benchmarks(iters=args.iters, warmup=args.warmup)
    print(render_markdown_table(cpu_results))

    print("\n## 2. Analytical H100 Roofline & HBM Traffic-Reduction Models\n")
    analytical_md, analytical_payload = render_analytical_tables(hardware=args.hardware)
    print(analytical_md)

    print("\n## 3. GPU Triton vs. PyTorch Benchmarks\n")
    gpu_results = run_gpu_triton_benchmarks(hardware=args.hardware)
    if gpu_results is None:
        print(
            "_Skipped on this host (PyTorch/Triton/CUDA not available). "
            "Run `bash scripts/run_h100_benchmarks.sh` on an NVIDIA GPU host to measure live GPU timings._"
        )
    else:
        print(render_markdown_table(gpu_results))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        out_data = {
            "host": {"system": platform.system(), "machine": platform.machine()},
            "cpu_reference": [asdict(r) for r in cpu_results],
            "analytical": analytical_payload,
            "gpu_triton": [asdict(r) for r in gpu_results] if gpu_results is not None else None,
        }
        args.json_out.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
        print(f"\nSaved JSON report to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
