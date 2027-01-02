"""Focused live GPU benchmark suite for HPC-Kernels-Lab v0.5's 3 flagship operators.

Measures real CUDA-event latency (warmup + median / p90 / min ms), achieved TFLOP/s,
achieved HBM bandwidth (GB/s), Roofline efficiency %, and speedup vs. PyTorch baselines for:
  1. FlashDecoding Split-K GQA Decode (Triton + Native CUDA) vs. PyTorch SDPA
  2. PagedAttention Block-Table GQA Decode (Triton + Native CUDA) vs. Contiguous-KV SDPA
  3. FP8 E4M3FN Block-Scaled GEMM (Triton + Native CUDA) vs. torch.matmul (FP16) & torch._scaled_mm

Usage:
    # Full H100 benchmark suite:
    python benchmarks/run_gpu_flagship.py \
        --json-out benchmarks/results/h100/flagship_benchmarks.json \
        --md-out benchmarks/results/h100/flagship_benchmarks.md

    # Fast smoke run (small shapes, 5 iterations):
    python benchmarks/run_gpu_flagship.py --smoke
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = str(REPO_ROOT / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import hpc_kernels  # noqa: E402
from hpc_kernels.common import (  # noqa: E402
    flash_decoding_flops,
    flash_decoding_triton,
    fp8_block_gemm_triton,
    gemm_flops,
    paged_attention_flops,
    paged_attention_triton,
)
from hpc_kernels.core import HARDWARE_PRESETS, analyze_roofline  # noqa: E402

# Exact flagship problem shapes (full H100 suite vs. fast --smoke suite).
FLASH_DECODING_FULL_SHAPES: tuple[tuple[int, int, int, int, int, int], ...] = (
    # (B, H, H_kv, S_kv, D, splits)
    (1, 32, 8, 2048, 128, 16),
    (1, 32, 8, 8192, 128, 16),
    (1, 32, 8, 16384, 128, 16),
    (4, 32, 8, 4096, 128, 8),
)
FLASH_DECODING_SMOKE_SHAPES: tuple[tuple[int, int, int, int, int, int], ...] = (
    (1, 8, 2, 512, 64, 8),
    (2, 8, 2, 512, 64, 4),
)

PAGED_ATTENTION_FULL_SHAPES: tuple[tuple[int, int, int, int, int, int], ...] = (
    # (B, H, H_kv, ctx, block_size, D)
    (1, 32, 8, 1024, 16, 128),
    (8, 32, 8, 1024, 16, 128),
    (32, 32, 8, 512, 16, 128),
)
PAGED_ATTENTION_SMOKE_SHAPES: tuple[tuple[int, int, int, int, int, int], ...] = (
    (1, 8, 2, 256, 16, 64),
    (4, 8, 2, 256, 16, 64),
)

FP8_GEMM_FULL_SHAPES: tuple[tuple[int, int, int, int, int], ...] = (
    # (M, N, K, block_k, block_n)
    (1024, 4096, 4096, 128, 128),
    (2048, 4096, 4096, 128, 128),
    (4096, 4096, 4096, 128, 128),
)
FP8_GEMM_SMOKE_SHAPES: tuple[tuple[int, int, int, int, int], ...] = (
    (256, 512, 512, 128, 128),
    (512, 512, 512, 128, 128),
)


@dataclass(frozen=True)
class FlagshipEntry:
    """Measured CUDA-event latency and Roofline telemetry for one benchmark row."""

    suite: str
    shape: str
    implementation: str
    dtype: str
    status: str  # "OK" | "SKIPPED"
    median_ms: float | None = None
    p90_ms: float | None = None
    min_ms: float | None = None
    achieved_tflops: float | None = None
    achieved_bw_gbs: float | None = None
    roofline_efficiency_pct: float | None = None
    regime: str = ""
    baseline_label: str = ""
    speedup_vs_baseline: float | None = None
    note: str = ""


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


def _detect_hardware_preset(gpu_name: str, requested: str) -> str:
    if requested != "auto":
        return requested
    upper = gpu_name.upper()
    if "H100" in upper:
        return "H100_SXM5" if ("SXM" in upper or "NVL" in upper) else "H100_PCIE"
    if "A100" in upper:
        return "A100_80GB"
    if "4090" in upper:
        return "RTX_4090"
    return "H100_PCIE"


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return float("nan")
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(pct * len(sorted_vals))) - 1))
    return float(sorted_vals[idx])


def _time_cuda_events(
    torch: Any,
    fn: Callable[[], Any],
    *,
    warmup: int,
    iters: int,
) -> tuple[float, float, float]:
    """Measure (median_ms, p90_ms, min_ms) using hardware CUDA events."""
    for _ in range(max(warmup, 1)):
        fn()
    torch.cuda.synchronize()

    samples: list[float] = []
    for _ in range(max(iters, 1)):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples.append(float(start.elapsed_time(end)))

    samples.sort()
    return (
        float(statistics.median(samples)),
        _percentile(samples, 0.90),
        float(samples[0]),
    )


def _make_entry(
    *,
    suite: str,
    shape: str,
    implementation: str,
    dtype: str,
    median_ms: float,
    p90_ms: float,
    min_ms: float,
    flops: float,
    bytes_moved: float,
    hardware: str,
    precision: str,
    baseline_label: str = "",
    baseline_ms: float | None = None,
    note: str = "",
) -> FlagshipEntry:
    rf = analyze_roofline(
        flops=flops,
        bytes_moved=bytes_moved,
        elapsed_ms=median_ms,
        hardware=hardware,
        precision=precision,
    )
    speedup = (baseline_ms / median_ms) if (baseline_ms is not None and median_ms > 0.0) else None
    return FlagshipEntry(
        suite=suite,
        shape=shape,
        implementation=implementation,
        dtype=dtype,
        status="OK",
        median_ms=median_ms,
        p90_ms=p90_ms,
        min_ms=min_ms,
        achieved_tflops=rf.achieved_tflops,
        achieved_bw_gbs=rf.achieved_bandwidth_gbs,
        roofline_efficiency_pct=rf.roofline_efficiency_pct,
        regime=rf.regime,
        baseline_label=baseline_label,
        speedup_vs_baseline=speedup,
        note=note,
    )


def _make_sdpa_gqa_runner(
    torch: Any,
    q_4d: Any,
    k_4d: Any,
    v_4d: Any,
) -> tuple[Callable[[], Any], str]:
    """Return a PyTorch SDPA callable using native enable_gqa=True when supported, else repeat_interleave."""
    sdpa = torch.nn.functional.scaled_dot_product_attention
    try:
        out = sdpa(q_4d, k_4d, v_4d, enable_gqa=True)
        torch.cuda.synchronize()
        if out.shape == q_4d.shape:
            return (lambda: sdpa(q_4d, k_4d, v_4d, enable_gqa=True)), "enable_gqa=True"
    except Exception:
        pass
    gqa_group = q_4d.shape[1] // k_4d.shape[1]
    k_rep = k_4d.repeat_interleave(gqa_group, dim=1).contiguous()
    v_rep = v_4d.repeat_interleave(gqa_group, dim=1).contiguous()
    return (lambda: sdpa(q_4d, k_rep, v_rep)), "repeat_kv"


def _benchmark_flash_decoding(
    torch: Any,
    cuda_ext: Any | None,
    *,
    shapes: tuple[tuple[int, int, int, int, int, int], ...],
    hardware: str,
    warmup: int,
    iters: int,
) -> list[FlagshipEntry]:
    entries: list[FlagshipEntry] = []
    device = torch.device("cuda")
    torch.manual_seed(5001)

    for b, h, h_kv, s_kv, d, splits in shapes:
        shape_str = f"B={b},H={h}/{h_kv},S={s_kv},D={d},K={splits}"
        scale = 1.0 / math.sqrt(d)
        flops = flash_decoding_flops(b, h, s_kv, d)

        # Compulsory decode HBM bytes: Q (B,H,D) + O (B,H,D) + K,V (2 * B,H_kv,S_kv,D).
        bytes_fp16 = float(2 * (2 * b * h * d + 2 * b * h_kv * s_kv * d))
        bytes_fp32 = float(4 * (2 * b * h * d + 2 * b * h_kv * s_kv * d))

        q16 = torch.randn((b, h, d), device=device, dtype=torch.float16)
        k16 = torch.randn((b, h_kv, s_kv, d), device=device, dtype=torch.float16)
        v16 = torch.randn((b, h_kv, s_kv, d), device=device, dtype=torch.float16)

        q16_sdpa = q16.unsqueeze(2)
        sdpa16_fn, sdpa16_mode = _make_sdpa_gqa_runner(torch, q16_sdpa, k16, v16)

        # Sanity verification before timing
        ref16 = sdpa16_fn().squeeze(2)
        tri16 = flash_decoding_triton(q16, k16, v16, num_splits=splits, scale=scale)
        torch.cuda.synchronize()
        max_diff16 = float((tri16.float() - ref16.float()).abs().max().item())
        if not math.isfinite(max_diff16) or max_diff16 > 5e-2:
            raise RuntimeError(f"FlashDecoding Triton mismatch on {shape_str}: max_abs={max_diff16}")

        med_sdpa16, p90_sdpa16, min_sdpa16 = _time_cuda_events(torch, sdpa16_fn, warmup=warmup, iters=iters)
        entries.append(
            _make_entry(
                suite="flash_decoding",
                shape=shape_str,
                implementation="PyTorch SDPA",
                dtype="fp16",
                median_ms=med_sdpa16,
                p90_ms=p90_sdpa16,
                min_ms=min_sdpa16,
                flops=flops,
                bytes_moved=bytes_fp16,
                hardware=hardware,
                precision="fp16",
                baseline_label="self",
                baseline_ms=med_sdpa16,
                note=sdpa16_mode,
            )
        )

        med_tri, p90_tri, min_tri = _time_cuda_events(
            torch,
            lambda: flash_decoding_triton(q16, k16, v16, num_splits=splits, scale=scale),
            warmup=warmup,
            iters=iters,
        )
        entries.append(
            _make_entry(
                suite="flash_decoding",
                shape=shape_str,
                implementation="Triton FlashDecoding Split-K",
                dtype="fp16",
                median_ms=med_tri,
                p90_ms=p90_tri,
                min_ms=min_tri,
                flops=flops,
                bytes_moved=bytes_fp16,
                hardware=hardware,
                precision="fp16",
                baseline_label="PyTorch SDPA (fp16)",
                baseline_ms=med_sdpa16,
                note=f"max_diff={max_diff16:.2e}",
            )
        )

        # FP32 baseline + Native CUDA 2-stage Split-K
        q32 = q16.float().contiguous()
        k32 = k16.float().contiguous()
        v32 = v16.float().contiguous()
        sdpa32_fn, sdpa32_mode = _make_sdpa_gqa_runner(torch, q32.unsqueeze(2), k32, v32)
        med_sdpa32, p90_sdpa32, min_sdpa32 = _time_cuda_events(torch, sdpa32_fn, warmup=warmup, iters=iters)
        entries.append(
            _make_entry(
                suite="flash_decoding",
                shape=shape_str,
                implementation="PyTorch SDPA",
                dtype="fp32",
                median_ms=med_sdpa32,
                p90_ms=p90_sdpa32,
                min_ms=min_sdpa32,
                flops=flops,
                bytes_moved=bytes_fp32,
                hardware=hardware,
                precision="fp32",
                baseline_label="self",
                baseline_ms=med_sdpa32,
                note=sdpa32_mode,
            )
        )

        if cuda_ext is not None:

            def _cuda_fd() -> Any:
                po, pm, pl = cuda_ext.flash_decoding_splitk_f32(q32, k32, v32, splits, scale)
                return cuda_ext.flash_decoding_reduce_f32(po, pm, pl)

            ref32 = sdpa32_fn().squeeze(2)
            out_cuda = _cuda_fd()
            torch.cuda.synchronize()
            max_diff32 = float((out_cuda - ref32).abs().max().item())
            if not math.isfinite(max_diff32) or max_diff32 > 5e-3:
                raise RuntimeError(f"FlashDecoding CUDA mismatch on {shape_str}: max_abs={max_diff32}")

            med_cu, p90_cu, min_cu = _time_cuda_events(torch, _cuda_fd, warmup=warmup, iters=iters)
            entries.append(
                _make_entry(
                    suite="flash_decoding",
                    shape=shape_str,
                    implementation="Native CUDA FlashDecoding Split-K",
                    dtype="fp32",
                    median_ms=med_cu,
                    p90_ms=p90_cu,
                    min_ms=min_cu,
                    flops=flops,
                    bytes_moved=bytes_fp32,
                    hardware=hardware,
                    precision="fp32",
                    baseline_label="PyTorch SDPA (fp32)",
                    baseline_ms=med_sdpa32,
                    note=f"vs_fp16={med_sdpa16 / med_cu:.2f}x, max_diff={max_diff32:.2e}",
                )
            )
        else:
            entries.append(
                FlagshipEntry(
                    suite="flash_decoding",
                    shape=shape_str,
                    implementation="Native CUDA FlashDecoding Split-K",
                    dtype="fp32",
                    status="SKIPPED",
                    note="hpc_kernels._cuda_ext not built",
                )
            )

    return entries


def _benchmark_paged_attention(
    torch: Any,
    cuda_ext: Any | None,
    *,
    shapes: tuple[tuple[int, int, int, int, int, int], ...],
    hardware: str,
    warmup: int,
    iters: int,
) -> list[FlagshipEntry]:
    entries: list[FlagshipEntry] = []
    device = torch.device("cuda")
    torch.manual_seed(5002)

    for b, h, h_kv, ctx, block_size, d in shapes:
        shape_str = f"B={b},H={h}/{h_kv},ctx={ctx},blk={block_size},D={d}"
        scale = 1.0 / math.sqrt(d)
        flops = paged_attention_flops(b, h, ctx, d)
        bytes_fp16 = float(2 * (2 * b * h * d + 2 * b * h_kv * ctx * d))
        bytes_fp32 = float(4 * (2 * b * h * d + 2 * b * h_kv * ctx * d))

        blocks_per_seq = math.ceil(ctx / block_size)
        num_phys_blocks = b * blocks_per_seq + 32

        q16 = torch.randn((b, h, d), device=device, dtype=torch.float16)
        k_cache16 = torch.randn((num_phys_blocks, h_kv, block_size, d), device=device, dtype=torch.float16)
        v_cache16 = torch.randn((num_phys_blocks, h_kv, block_size, d), device=device, dtype=torch.float16)

        perm = torch.randperm(num_phys_blocks, device=device, dtype=torch.int32)
        block_tables = perm[: b * blocks_per_seq].view(b, blocks_per_seq).contiguous()
        context_lens = torch.full((b,), ctx, device=device, dtype=torch.int32)

        # Gather exact contiguous KV view for apples-to-apples SDPA baseline comparison.
        flat_bt = block_tables.long().view(-1)
        k_contig16 = (
            k_cache16.index_select(0, flat_bt)
            .view(b, blocks_per_seq, h_kv, block_size, d)
            .permute(0, 2, 1, 3, 4)
            .reshape(b, h_kv, blocks_per_seq * block_size, d)[:, :, :ctx, :]
            .contiguous()
        )
        v_contig16 = (
            v_cache16.index_select(0, flat_bt)
            .view(b, blocks_per_seq, h_kv, block_size, d)
            .permute(0, 2, 1, 3, 4)
            .reshape(b, h_kv, blocks_per_seq * block_size, d)[:, :, :ctx, :]
            .contiguous()
        )

        sdpa16_fn, sdpa16_mode = _make_sdpa_gqa_runner(torch, q16.unsqueeze(2), k_contig16, v_contig16)
        ref16 = sdpa16_fn().squeeze(2)
        tri16 = paged_attention_triton(q16, k_cache16, v_cache16, block_tables, context_lens, scale=scale)
        torch.cuda.synchronize()
        max_diff16 = float((tri16.float() - ref16.float()).abs().max().item())
        if not math.isfinite(max_diff16) or max_diff16 > 5e-2:
            raise RuntimeError(f"PagedAttention Triton mismatch on {shape_str}: max_abs={max_diff16}")

        med_sdpa16, p90_sdpa16, min_sdpa16 = _time_cuda_events(torch, sdpa16_fn, warmup=warmup, iters=iters)
        entries.append(
            _make_entry(
                suite="paged_attention",
                shape=shape_str,
                implementation="PyTorch Contiguous-KV SDPA",
                dtype="fp16",
                median_ms=med_sdpa16,
                p90_ms=p90_sdpa16,
                min_ms=min_sdpa16,
                flops=flops,
                bytes_moved=bytes_fp16,
                hardware=hardware,
                precision="fp16",
                baseline_label="self",
                baseline_ms=med_sdpa16,
                note=sdpa16_mode,
            )
        )

        med_tri, p90_tri, min_tri = _time_cuda_events(
            torch,
            lambda: paged_attention_triton(q16, k_cache16, v_cache16, block_tables, context_lens, scale=scale),
            warmup=warmup,
            iters=iters,
        )
        entries.append(
            _make_entry(
                suite="paged_attention",
                shape=shape_str,
                implementation="Triton PagedAttention GQA",
                dtype="fp16",
                median_ms=med_tri,
                p90_ms=p90_tri,
                min_ms=min_tri,
                flops=flops,
                bytes_moved=bytes_fp16,
                hardware=hardware,
                precision="fp16",
                baseline_label="PyTorch Contiguous-KV SDPA (fp16)",
                baseline_ms=med_sdpa16,
                note=f"max_diff={max_diff16:.2e}",
            )
        )

        # FP32 baseline + Native CUDA PagedAttention
        q32 = q16.float().contiguous()
        k_cache32 = k_cache16.float().contiguous()
        v_cache32 = v_cache16.float().contiguous()
        k_contig32 = k_contig16.float().contiguous()
        v_contig32 = v_contig16.float().contiguous()
        sdpa32_fn, sdpa32_mode = _make_sdpa_gqa_runner(torch, q32.unsqueeze(2), k_contig32, v_contig32)
        med_sdpa32, p90_sdpa32, min_sdpa32 = _time_cuda_events(torch, sdpa32_fn, warmup=warmup, iters=iters)
        entries.append(
            _make_entry(
                suite="paged_attention",
                shape=shape_str,
                implementation="PyTorch Contiguous-KV SDPA",
                dtype="fp32",
                median_ms=med_sdpa32,
                p90_ms=p90_sdpa32,
                min_ms=min_sdpa32,
                flops=flops,
                bytes_moved=bytes_fp32,
                hardware=hardware,
                precision="fp32",
                baseline_label="self",
                baseline_ms=med_sdpa32,
                note=sdpa32_mode,
            )
        )

        if cuda_ext is not None:
            ref32 = sdpa32_fn().squeeze(2)
            out_cuda = cuda_ext.paged_attention_f32(q32, k_cache32, v_cache32, block_tables, context_lens, scale)
            torch.cuda.synchronize()
            max_diff32 = float((out_cuda - ref32).abs().max().item())
            if not math.isfinite(max_diff32) or max_diff32 > 5e-3:
                raise RuntimeError(f"PagedAttention CUDA mismatch on {shape_str}: max_abs={max_diff32}")

            med_cu, p90_cu, min_cu = _time_cuda_events(
                torch,
                lambda: cuda_ext.paged_attention_f32(q32, k_cache32, v_cache32, block_tables, context_lens, scale),
                warmup=warmup,
                iters=iters,
            )
            entries.append(
                _make_entry(
                    suite="paged_attention",
                    shape=shape_str,
                    implementation="Native CUDA PagedAttention GQA",
                    dtype="fp32",
                    median_ms=med_cu,
                    p90_ms=p90_cu,
                    min_ms=min_cu,
                    flops=flops,
                    bytes_moved=bytes_fp32,
                    hardware=hardware,
                    precision="fp32",
                    baseline_label="PyTorch Contiguous-KV SDPA (fp32)",
                    baseline_ms=med_sdpa32,
                    note=f"vs_fp16={med_sdpa16 / med_cu:.2f}x, max_diff={max_diff32:.2e}",
                )
            )
        else:
            entries.append(
                FlagshipEntry(
                    suite="paged_attention",
                    shape=shape_str,
                    implementation="Native CUDA PagedAttention GQA",
                    dtype="fp32",
                    status="SKIPPED",
                    note="hpc_kernels._cuda_ext not built",
                )
            )

    return entries


def _quantize_fp8_gpu_blockwise(
    torch: Any,
    a_f32: Any,
    b_f32: Any,
    block_k: int,
    block_n: int,
) -> tuple[Any, Any, Any, Any, Any]:
    """Fast vectorized GPU block-scaled FP8 E4M3FN quantization matching DeepSeek-V3 1xK / KxN layout."""
    m, k = a_f32.shape
    _, n = b_f32.shape
    fp8_max = 448.0

    a_blk = a_f32.view(m, k // block_k, block_k)
    sa = (a_blk.abs().amax(dim=-1) / fp8_max).clamp(min=1e-12).contiguous()
    a_fp8 = (a_blk / sa.unsqueeze(-1)).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).view(m, k).contiguous()

    b_blk = b_f32.view(k // block_k, block_k, n // block_n, block_n)
    sb = (b_blk.abs().amax(dim=(1, 3)) / fp8_max).clamp(min=1e-12).contiguous()
    b_fp8_row = (
        (b_blk / sb[:, None, :, None]).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn).view(k, n).contiguous()
    )
    # Column-major view of identical B values (stride=(1, K)) for Hopper FP8 wgmma / torch._scaled_mm.
    b_fp8_col = b_fp8_row.t().contiguous().t()
    return a_fp8, b_fp8_row, b_fp8_col, sa, sb


def _benchmark_fp8_gemm(
    torch: Any,
    cuda_ext: Any | None,
    *,
    shapes: tuple[tuple[int, int, int, int, int], ...],
    hardware: str,
    warmup: int,
    iters: int,
) -> list[FlagshipEntry]:
    entries: list[FlagshipEntry] = []
    device = torch.device("cuda")
    torch.manual_seed(5003)

    for m, n, k, block_k, block_n in shapes:
        shape_str = f"{m}x{n}x{k}(blk={block_k})"
        flops = gemm_flops(m, n, k)
        bytes_fp16 = float(2 * (m * k + k * n + m * n))
        scale_bytes = float(4 * (m * (k // block_k) + (k // block_k) * (n // block_n)))
        bytes_fp8_f32out = float(1 * m * k + 1 * k * n + scale_bytes + 4 * m * n)
        bytes_fp8_f16out = float(1 * m * k + 1 * k * n + 8 + 2 * m * n)

        a_f32 = torch.randn((m, k), device=device, dtype=torch.float32) * 0.5
        b_f32 = torch.randn((k, n), device=device, dtype=torch.float32) * 0.5
        a16 = a_f32.half().contiguous()
        b16 = b_f32.half().contiguous()

        # 1. PyTorch FP16 cuBLAS Tensor Core baseline
        ref_fp16 = torch.matmul(a16, b16)
        torch.cuda.synchronize()
        med_fp16, p90_fp16, min_fp16 = _time_cuda_events(
            torch, lambda: torch.matmul(a16, b16), warmup=warmup, iters=iters
        )
        entries.append(
            _make_entry(
                suite="fp8_block_gemm",
                shape=shape_str,
                implementation="PyTorch torch.matmul",
                dtype="fp16",
                median_ms=med_fp16,
                p90_ms=p90_fp16,
                min_ms=min_fp16,
                flops=flops,
                bytes_moved=bytes_fp16,
                hardware=hardware,
                precision="fp16",
                baseline_label="self",
                baseline_ms=med_fp16,
                note="cuBLAS FP16 Tensor Core",
            )
        )

        # Quantize A, B on GPU into FP8 E4M3FN with per-(1,128) & (128,128) block scales.
        a_fp8, b_fp8_row, b_fp8_col, sa, sb = _quantize_fp8_gpu_blockwise(torch, a_f32, b_f32, block_k, block_n)

        # 2. Optional Hopper PyTorch torch._scaled_mm (per-tensor FP8 Tensor Core reference ceiling)
        if hasattr(torch, "_scaled_mm"):
            try:
                sa_1 = (a_f32.abs().max() / 448.0).clamp(min=1e-12).to(torch.float32)
                sb_1 = (b_f32.abs().max() / 448.0).clamp(min=1e-12).to(torch.float32)
                a_pt = (a_f32 / sa_1).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
                b_pt_col = (b_f32 / sb_1).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).t().contiguous().t()

                def _call_scaled_mm() -> Any:
                    res = torch._scaled_mm(a_pt, b_pt_col, scale_a=sa_1, scale_b=sb_1, out_dtype=torch.float16)
                    return res[0] if isinstance(res, tuple) else res

                out_smm = _call_scaled_mm()
                torch.cuda.synchronize()
                if not torch.isfinite(out_smm).all():
                    raise RuntimeError("torch._scaled_mm produced non-finite output")
                med_smm, p90_smm, min_smm = _time_cuda_events(torch, _call_scaled_mm, warmup=warmup, iters=iters)
                entries.append(
                    _make_entry(
                        suite="fp8_block_gemm",
                        shape=shape_str,
                        implementation="PyTorch torch._scaled_mm",
                        dtype="fp8_e4m3fn",
                        median_ms=med_smm,
                        p90_ms=p90_smm,
                        min_ms=min_smm,
                        flops=flops,
                        bytes_moved=bytes_fp8_f16out,
                        hardware=hardware,
                        precision="fp8",
                        baseline_label="PyTorch torch.matmul (fp16)",
                        baseline_ms=med_fp16,
                        note="cuBLASLt per-tensor FP8 TC",
                    )
                )
            except Exception as exc:  # noqa: BLE001 - graceful fallback across PyTorch/CUDA builds
                entries.append(
                    FlagshipEntry(
                        suite="fp8_block_gemm",
                        shape=shape_str,
                        implementation="PyTorch torch._scaled_mm",
                        dtype="fp8_e4m3fn",
                        status="SKIPPED",
                        note=f"unavailable: {type(exc).__name__}: {exc}",
                    )
                )
        else:
            entries.append(
                FlagshipEntry(
                    suite="fp8_block_gemm",
                    shape=shape_str,
                    implementation="PyTorch torch._scaled_mm",
                    dtype="fp8_e4m3fn",
                    status="SKIPPED",
                    note="torch._scaled_mm not exposed in this PyTorch build",
                )
            )

        # 3. Triton DeepSeek-V3 style Block-Scaled FP8 E4M3FN GEMM
        try:
            out_tri = fp8_block_gemm_triton(
                a_fp8, b_fp8_col, sa, sb, block_m=64, block_n=block_n, block_k=block_k
            )
            torch.cuda.synchronize()
            cos_sim = float(
                torch.nn.functional.cosine_similarity(
                    out_tri.float().reshape(1, -1), ref_fp16.float().reshape(1, -1)
                ).item()
            )
            if not math.isfinite(cos_sim) or cos_sim < 0.98:
                raise RuntimeError(f"Triton FP8 block GEMM accuracy check failed: cos={cos_sim}")

            med_tri, p90_tri, min_tri = _time_cuda_events(
                torch,
                lambda: fp8_block_gemm_triton(
                    a_fp8, b_fp8_col, sa, sb, block_m=64, block_n=block_n, block_k=block_k
                ),
                warmup=warmup,
                iters=iters,
            )
            entries.append(
                _make_entry(
                    suite="fp8_block_gemm",
                    shape=shape_str,
                    implementation="Triton FP8 Block-Scaled GEMM",
                    dtype="fp8_e4m3fn",
                    median_ms=med_tri,
                    p90_ms=p90_tri,
                    min_ms=min_tri,
                    flops=flops,
                    bytes_moved=bytes_fp8_f32out,
                    hardware=hardware,
                    precision="fp8",
                    baseline_label="PyTorch torch.matmul (fp16)",
                    baseline_ms=med_fp16,
                    note=f"block 1x{block_k}/{block_k}x{block_n}, cos={cos_sim:.5f}",
                )
            )
        except Exception as exc:  # noqa: BLE001 - capture any Triton Hopper compile diagnostics cleanly
            entries.append(
                FlagshipEntry(
                    suite="fp8_block_gemm",
                    shape=shape_str,
                    implementation="Triton FP8 Block-Scaled GEMM",
                    dtype="fp8_e4m3fn",
                    status="SKIPPED",
                    note=f"{type(exc).__name__}: {exc}",
                )
            )

        # 4. Native CUDA Block-Scaled FP8 E4M3FN GEMM (SIMT software decode + FP32 FMA)
        if cuda_ext is not None:
            cuda_iters = min(iters, 10) if (m * n * k >= 2048 * 4096 * 4096) else iters
            cuda_warmup = min(warmup, 3) if (m * n * k >= 2048 * 4096 * 4096) else warmup
            a_u8 = a_fp8.view(torch.uint8).contiguous()
            b_u8 = b_fp8_row.view(torch.uint8).contiguous()

            out_cu = cuda_ext.fp8_block_gemm_f32(a_u8, b_u8, sa, sb, block_k, block_n)
            torch.cuda.synchronize()
            cos_cu = float(
                torch.nn.functional.cosine_similarity(
                    out_cu.float().reshape(1, -1), ref_fp16.float().reshape(1, -1)
                ).item()
            )
            if not math.isfinite(cos_cu) or cos_cu < 0.98:
                raise RuntimeError(f"Native CUDA FP8 block GEMM accuracy check failed: cos={cos_cu}")

            med_cu, p90_cu, min_cu = _time_cuda_events(
                torch,
                lambda: cuda_ext.fp8_block_gemm_f32(a_u8, b_u8, sa, sb, block_k, block_n),
                warmup=cuda_warmup,
                iters=cuda_iters,
            )
            entries.append(
                _make_entry(
                    suite="fp8_block_gemm",
                    shape=shape_str,
                    implementation="Native CUDA FP8 Block-Scaled GEMM (SIMT FP32)",
                    dtype="fp8_e4m3fn->fp32",
                    median_ms=med_cu,
                    p90_ms=p90_cu,
                    min_ms=min_cu,
                    flops=flops,
                    bytes_moved=bytes_fp8_f32out,
                    hardware=hardware,
                    precision="fp32",
                    baseline_label="PyTorch torch.matmul (fp16)",
                    baseline_ms=med_fp16,
                    note=f"SIMT decode/FMA (non-TC), cos={cos_cu:.5f}",
                )
            )
        else:
            entries.append(
                FlagshipEntry(
                    suite="fp8_block_gemm",
                    shape=shape_str,
                    implementation="Native CUDA FP8 Block-Scaled GEMM (SIMT FP32)",
                    dtype="fp8_e4m3fn->fp32",
                    status="SKIPPED",
                    note="hpc_kernels._cuda_ext not built",
                )
            )

    return entries


def _render_suite_table(title: str, rows: list[FlagshipEntry]) -> str:
    lines = [
        f"## {title}",
        "",
        "| Shape | Implementation | Dtype | Median (ms) | P90 (ms) | TFLOP/s | BW (GB/s) | Roofline % | Speedup | Notes |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        if r.status != "OK":
            lines.append(
                f"| `{r.shape}` | {r.implementation} | `{r.dtype}` | -- | -- | -- | -- | -- | -- | SKIPPED: {r.note} |"
            )
            continue
        spd = f"{r.speedup_vs_baseline:.2f}x" if r.speedup_vs_baseline is not None else "--"
        lines.append(
            f"| `{r.shape}` | {r.implementation} | `{r.dtype}` "
            f"| {r.median_ms:.4f} | {r.p90_ms:.4f} "
            f"| {r.achieved_tflops:.2f} | {r.achieved_bw_gbs:.1f} "
            f"| {r.roofline_efficiency_pct:.1f}% | {spd} | {r.note} |"
        )
    return "\n".join(lines)


def _render_markdown_report(meta: dict[str, Any], entries: list[FlagshipEntry]) -> str:
    fd_rows = [e for e in entries if e.suite == "flash_decoding"]
    pa_rows = [e for e in entries if e.suite == "paged_attention"]
    fp8_rows = [e for e in entries if e.suite == "fp8_block_gemm"]
    parts = [
        f"# HPC-Kernels-Lab v{meta['version']} Live GPU Flagship Benchmark Report",
        "",
        f"- **GPU**: `{meta['gpu_name']}` (Roofline preset: `{meta['hardware_preset']}`)",
        f"- **Software**: PyTorch `{meta['torch_version']}` | CUDA `{meta['cuda_version']}` | Triton `{meta['triton_version']}` | Git `{meta['git_commit']}`",
        f"- **Mode**: `{'smoke' if meta['smoke'] else 'full'}` (warmup={meta['warmup']}, iters={meta['iters']})",
        f"- **Timestamp (UTC)**: `{meta['timestamp_utc']}`",
        "",
        _render_suite_table("1. FlashDecoding Split-K GQA Decode vs. PyTorch SDPA", fd_rows),
        "",
        _render_suite_table("2. PagedAttention Block-Table GQA Decode vs. Contiguous-KV SDPA", pa_rows),
        "",
        _render_suite_table("3. FP8 E4M3FN Block-Scaled GEMM vs. FP16 matmul & torch._scaled_mm", fp8_rows),
        "",
    ]
    return "\n".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="HPC-Kernels-Lab v0.5 live GPU benchmark for 3 flagship operators (CUDA events)."
    )
    parser.add_argument(
        "--hardware",
        default="auto",
        choices=("auto", *sorted(HARDWARE_PRESETS)),
        help="Roofline hardware preset ('auto' detects from GPU name).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast smoke shapes (5 iters, 2 warmup) completing in seconds.",
    )
    parser.add_argument("--warmup", type=int, default=None, help="Warmup iterations before timing.")
    parser.add_argument("--iters", type=int, default=None, help="Timed CUDA-event iterations.")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write JSON benchmark report (e.g. benchmarks/results/h100/flagship_benchmarks.json).",
    )
    parser.add_argument(
        "--md-out",
        type=Path,
        default=None,
        help="Optional path to write Markdown report (e.g. benchmarks/results/h100/flagship_benchmarks.md).",
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="List all configured flagship benchmark shapes without requiring a GPU.",
    )
    parser.add_argument(
        "--allow-skip",
        action="store_true",
        help="Exit 0 instead of 2 when CUDA is unavailable on CPU-only hosts.",
    )
    parser.add_argument(
        "--require-cuda-ext",
        action="store_true",
        help="Fail with exit 2 if hpc_kernels._cuda_ext is not compiled.",
    )
    args = parser.parse_args(argv)

    fd_shapes = FLASH_DECODING_SMOKE_SHAPES if args.smoke else FLASH_DECODING_FULL_SHAPES
    pa_shapes = PAGED_ATTENTION_SMOKE_SHAPES if args.smoke else PAGED_ATTENTION_FULL_SHAPES
    fp8_shapes = FP8_GEMM_SMOKE_SHAPES if args.smoke else FP8_GEMM_FULL_SHAPES
    warmup = args.warmup if args.warmup is not None else (2 if args.smoke else 15)
    iters = args.iters if args.iters is not None else (5 if args.smoke else 50)

    if args.list_only:
        print(f"HPC-Kernels-Lab v{hpc_kernels.__version__} Flagship Benchmark Shapes (smoke={args.smoke}):")
        print(f"  1. FlashDecoding Split-K: {fd_shapes}")
        print(f"  2. PagedAttention GQA:    {pa_shapes}")
        print(f"  3. FP8 Block GEMM:        {fp8_shapes}")
        return 0

    try:
        import torch
        import triton
    except ImportError as exc:
        print(f"[flagship_bench] PyTorch + Triton required ({exc}). Cannot run GPU benchmarks.")
        return 0 if args.allow_skip else 2

    if not torch.cuda.is_available():
        print("[flagship_bench] CUDA device not available on this host. Cannot run GPU benchmarks.")
        return 0 if args.allow_skip else 2

    cuda_ext = None
    try:
        from hpc_kernels import _cuda_ext as cuda_ext
    except ImportError as exc:
        if args.require_cuda_ext:
            print(
                f"[flagship_bench] --require-cuda-ext set, but hpc_kernels._cuda_ext is missing ({exc}). "
                "Build first with: python setup_cuda.py build_ext --inplace"
            )
            return 2
        print(f"[flagship_bench] Note: hpc_kernels._cuda_ext not found ({exc}); Native CUDA rows will be skipped.")

    gpu_name = torch.cuda.get_device_name(0)
    hw_preset = _detect_hardware_preset(gpu_name, args.hardware)
    meta = {
        "version": hpc_kernels.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_name": gpu_name,
        "hardware_preset": hw_preset,
        "cuda_version": str(torch.version.cuda or "unknown"),
        "torch_version": str(torch.__version__),
        "triton_version": str(getattr(triton, "__version__", "unknown")),
        "git_commit": _git_commit(),
        "smoke": bool(args.smoke),
        "warmup": warmup,
        "iters": iters,
    }

    entries: list[FlagshipEntry] = []
    entries.extend(
        _benchmark_flash_decoding(torch, cuda_ext, shapes=fd_shapes, hardware=hw_preset, warmup=warmup, iters=iters)
    )
    entries.extend(
        _benchmark_paged_attention(torch, cuda_ext, shapes=pa_shapes, hardware=hw_preset, warmup=warmup, iters=iters)
    )
    entries.extend(
        _benchmark_fp8_gemm(torch, cuda_ext, shapes=fp8_shapes, hardware=hw_preset, warmup=warmup, iters=iters)
    )

    md_report = _render_markdown_report(meta, entries)
    print(md_report)

    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_report, encoding="utf-8")
        print(f"Saved Markdown report to {args.md_out}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {**meta, "benchmarks": [asdict(e) for e in entries]}
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
