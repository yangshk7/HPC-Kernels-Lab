"""Unified CPU / CUDA timing and Markdown table rendering for kernel benchmarks."""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from hpc_kernels.core.roofline import HardwareSpec, RooflineReport, analyze_roofline


@dataclass(frozen=True)
class BenchmarkResult:
    """Timing and optional Roofline summary for one kernel configuration."""

    label: str
    median_ms: float
    min_ms: float
    p95_ms: float
    speedup_vs_ref: float | None = None
    roofline: RooflineReport | None = None


def benchmark_callable(
    label: str,
    fn: Callable[[], Any],
    *,
    warmup: int = 5,
    iters: int = 20,
    use_cuda_events: bool = False,
    flops: float | None = None,
    bytes_moved: float | None = None,
    hardware: HardwareSpec | str = "H100_PCIE",
    precision: str = "fp32",
    ref_median_ms: float | None = None,
) -> BenchmarkResult:
    """Measure median/min/p95 latency of ``fn`` with optional CUDA event timing and Roofline analysis."""
    if iters < 1:
        raise ValueError("iters must be >= 1")

    torch_mod = None
    if use_cuda_events:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("use_cuda_events=True requested but CUDA is not available")
        torch_mod = torch

    for _ in range(max(warmup, 0)):
        fn()
    if torch_mod is not None:
        torch_mod.cuda.synchronize()

    samples_ms: list[float] = []
    for _ in range(iters):
        if torch_mod is not None:
            start = torch_mod.cuda.Event(enable_timing=True)
            end = torch_mod.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch_mod.cuda.synchronize()
            samples_ms.append(float(start.elapsed_time(end)))
        else:
            t0 = time.perf_counter()
            fn()
            samples_ms.append((time.perf_counter() - t0) * 1e3)

    samples_ms.sort()
    median_ms = float(statistics.median(samples_ms))
    min_ms = float(samples_ms[0])
    p95_idx = min(len(samples_ms) - 1, int(round(0.95 * (len(samples_ms) - 1))))
    p95_ms = float(samples_ms[p95_idx])

    roof = None
    if flops is not None and bytes_moved is not None:
        roof = analyze_roofline(
            flops=flops,
            bytes_moved=bytes_moved,
            elapsed_ms=median_ms,
            hardware=hardware,
            precision=precision,
        )
    speedup = (ref_median_ms / median_ms) if (ref_median_ms is not None and median_ms > 0.0) else None
    return BenchmarkResult(
        label=label,
        median_ms=median_ms,
        min_ms=min_ms,
        p95_ms=p95_ms,
        speedup_vs_ref=speedup,
        roofline=roof,
    )


def render_markdown_table(results: list[BenchmarkResult]) -> str:
    """Format benchmark results into a clean GitHub-flavored Markdown table."""
    header = [
        "| Implementation | Median (ms) | Min (ms) | Speedup | TFLOP/s | BW (GB/s) | Roofline % | Regime |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    rows: list[str] = []
    for r in results:
        spd = f"{r.speedup_vs_ref:.2f}x" if r.speedup_vs_ref is not None else "--"
        if r.roofline is not None:
            tflops = f"{r.roofline.achieved_tflops:.2f}"
            bw = f"{r.roofline.achieved_bandwidth_gbs:.1f}"
            eff = f"{r.roofline.roofline_efficiency_pct:.1f}%"
            regime = r.roofline.regime
        else:
            tflops = bw = eff = regime = "--"
        rows.append(
            f"| `{r.label}` | {r.median_ms:.3f} | {r.min_ms:.3f} | {spd} | {tflops} | {bw} | {eff} | {regime} |"
        )
    return "\n".join(header + rows)
