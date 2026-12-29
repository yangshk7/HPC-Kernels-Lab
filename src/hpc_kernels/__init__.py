"""HPC-Kernels-Lab: Triton & CUDA C++ kernels for AI Infra and differentiable physics."""

from hpc_kernels import common, diff_sar
from hpc_kernels.core import (
    HARDWARE_PRESETS,
    BenchmarkResult,
    HardwareSpec,
    KernelSpec,
    NumericalReport,
    RooflineReport,
    analyze_roofline,
    assert_numerical_close,
    benchmark_callable,
    compare_arrays,
    get_kernel,
    list_kernels,
    register_kernel,
    render_markdown_table,
)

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
    "common",
    "compare_arrays",
    "diff_sar",
    "get_kernel",
    "list_kernels",
    "register_kernel",
    "render_markdown_table",
]
__version__ = "0.1.0"
