"""Core kernel registry, Roofline modeling, numerical verification, and benchmarking utilities."""

from hpc_kernels.core.benchmark import BenchmarkResult, benchmark_callable, render_markdown_table
from hpc_kernels.core.correctness import (
    NumericalReport,
    assert_numerical_close,
    compare_arrays,
    run_autograd_gradcheck,
)
from hpc_kernels.core.roofline import (
    HARDWARE_PRESETS,
    HardwareSpec,
    RooflineReport,
    analyze_roofline,
)
from hpc_kernels.core.spec import KernelSpec, get_kernel, list_kernels, register_kernel

__all__ = [
    "BenchmarkResult",
    "HARDWARE_PRESETS",
    "HardwareSpec",
    "KernelSpec",
    "NumericalReport",
    "RooflineReport",
    "analyze_roofline",
    "assert_numerical_close",
    "benchmark_callable",
    "compare_arrays",
    "get_kernel",
    "list_kernels",
    "register_kernel",
    "render_markdown_table",
    "run_autograd_gradcheck",
]
