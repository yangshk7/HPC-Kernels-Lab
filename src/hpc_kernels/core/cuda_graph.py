"""CUDA Graph static-shape capture/replay wrapper and host launch-overhead amortization model."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only environment
    torch = None  # type: ignore[assignment]


@dataclass(frozen=True)
class CudaGraphAmortizationReport:
    """Analytical host launch-overhead amortization report for static-shape CUDA Graphs."""

    num_kernels_per_step: int
    kernel_compute_us: float
    eager_launch_overhead_us: float
    graph_launch_overhead_us: float
    total_compute_us: float
    eager_launch_total_us: float
    eager_total_us: float
    graph_total_us: float
    speedup: float
    launch_overhead_reduction: float
    eager_launch_fraction: float
    graph_launch_fraction: float
    regime: str  # "launch-bound" | "compute-bound"


def analyze_cuda_graph_amortization(
    num_kernels_per_step: int,
    kernel_compute_us: float,
    *,
    eager_launch_overhead_us: float = 6.0,
    graph_launch_overhead_us: float = 12.0,
) -> CudaGraphAmortizationReport:
    """Quantify CUDA Graph speedup by amortizing host launch overhead across micro-kernels.

    In small-batch LLM decode, a single token step invokes dozens to hundreds of micro-kernels
    (RMSNorm, RoPE, QKV projections, KV cache updates, Split-K decode, SwiGLU) whose individual
    GPU compute duration (1-5 us) is smaller than Python/CUDA host dispatch latency (~5-10 us).
    Capturing the static decode step into a CUDA Graph collapses ``N`` host launches into a
    single ``cudaGraphLaunch`` submission.
    """
    if num_kernels_per_step <= 0:
        raise ValueError(f"num_kernels_per_step must be > 0, got {num_kernels_per_step}")
    if kernel_compute_us < 0.0 or eager_launch_overhead_us < 0.0 or graph_launch_overhead_us < 0.0:
        raise ValueError("Latency parameters must be non-negative")

    total_compute_us = float(num_kernels_per_step) * float(kernel_compute_us)
    eager_launch_total_us = float(num_kernels_per_step) * float(eager_launch_overhead_us)
    eager_total_us = total_compute_us + eager_launch_total_us
    graph_total_us = total_compute_us + float(graph_launch_overhead_us)
    if eager_total_us <= 0.0 or graph_total_us <= 0.0:
        raise ValueError("Total eager and graph step times must be > 0")

    speedup = eager_total_us / graph_total_us
    launch_overhead_reduction = (
        eager_launch_total_us / float(graph_launch_overhead_us)
        if graph_launch_overhead_us > 0.0
        else float("inf")
    )
    eager_launch_fraction = eager_launch_total_us / eager_total_us
    graph_launch_fraction = float(graph_launch_overhead_us) / graph_total_us
    regime = "launch-bound" if eager_launch_total_us > total_compute_us else "compute-bound"

    return CudaGraphAmortizationReport(
        num_kernels_per_step=num_kernels_per_step,
        kernel_compute_us=float(kernel_compute_us),
        eager_launch_overhead_us=float(eager_launch_overhead_us),
        graph_launch_overhead_us=float(graph_launch_overhead_us),
        total_compute_us=total_compute_us,
        eager_launch_total_us=eager_launch_total_us,
        eager_total_us=eager_total_us,
        graph_total_us=graph_total_us,
        speedup=speedup,
        launch_overhead_reduction=launch_overhead_reduction,
        eager_launch_fraction=eager_launch_fraction,
        graph_launch_fraction=graph_launch_fraction,
        regime=regime,
    )


def _supports_cuda_graph_capture(args: tuple[Any, ...], kwargs: dict[str, Any]) -> bool:
    """Return True iff PyTorch CUDA is active and all tensor arguments reside on CUDA."""
    if torch is None or not torch.cuda.is_available():
        return False
    all_vals = list(args) + list(kwargs.values())
    found_cuda_tensor = False
    for val in all_vals:
        if isinstance(val, torch.Tensor):
            if not val.is_cuda:
                return False
            found_cuda_tensor = True
        elif hasattr(val, "__array__"):
            # NumPy arrays require CPU eager fallback.
            return False
    return found_cuda_tensor or len(all_vals) == 0


class CudaGraphRunner:
    """Static-shape CUDA Graph capture/replay wrapper with seamless CPU eager fallback.

    Usage::

        runner = CudaGraphRunner(step_fn)
        out0 = runner.capture(x, w)
        out1 = runner.replay()
    """

    def __init__(self, fn: Callable[..., Any], *, warmup_iters: int = 3) -> None:
        if warmup_iters < 0:
            raise ValueError(f"warmup_iters must be >= 0, got {warmup_iters}")
        self._fn = fn
        self._warmup_iters = warmup_iters
        self._backend: str = "uninitialized"
        self._captured: bool = False
        self._replay_count: int = 0
        self._static_args: tuple[Any, ...] = ()
        self._static_kwargs: dict[str, Any] = {}
        self._static_output: Any = None
        self._graph: Any = None

    @property
    def backend(self) -> str:
        """Execution backend selected during capture: ``'cuda_graph'`` or ``'eager_fallback'``."""
        return self._backend

    @property
    def is_captured(self) -> bool:
        """Whether ``capture()`` has completed successfully."""
        return self._captured

    @property
    def replay_count(self) -> int:
        """Number of times ``replay()`` has been executed since capture."""
        return self._replay_count

    def capture(self, *args: Any, **kwargs: Any) -> Any:
        """Capture the static-shape execution graph (or bind static inputs in CPU eager mode)."""
        self._static_args = args
        self._static_kwargs = dict(kwargs)
        self._replay_count = 0

        if _supports_cuda_graph_capture(args, self._static_kwargs):  # pragma: no cover - GPU path
            assert torch is not None
            side_stream = torch.cuda.Stream()
            side_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side_stream):
                for _ in range(max(1, self._warmup_iters)):
                    _ = self._fn(*self._static_args, **self._static_kwargs)
            torch.cuda.current_stream().wait_stream(side_stream)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self._static_output = self._fn(*self._static_args, **self._static_kwargs)
            self._graph = graph
            self._backend = "cuda_graph"
            self._captured = True
            return self._static_output

        # CPU-only or non-CUDA tensor fallback: keep identical static-shape API contract.
        self._graph = None
        self._backend = "eager_fallback"
        self._static_output = self._fn(*self._static_args, **self._static_kwargs)
        self._captured = True
        return self._static_output

    def replay(self) -> Any:
        """Replay the captured CUDA Graph (or re-execute eagerly on CPU-only hosts)."""
        if not self._captured:
            raise RuntimeError("CudaGraphRunner.capture() must be called before replay().")
        self._replay_count += 1
        if self._backend == "cuda_graph" and self._graph is not None:  # pragma: no cover - GPU path
            self._graph.replay()
            return self._static_output
        self._static_output = self._fn(*self._static_args, **self._static_kwargs)
        return self._static_output
