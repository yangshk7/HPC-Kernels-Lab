"""Core kernel registry, Roofline modeling, Ascend UB tiling, CUDA Graph, verification, and benchmarking."""

from hpc_kernels.core.ascend_tiling import (
    ASCEND_910B_UB_CAPACITY_BYTES,
    ASCEND_UB_ALIGN_BYTES,
    AscendUBTilingReport,
    align32,
    analyze_ascend_ub_tiling,
)
from hpc_kernels.core.benchmark import BenchmarkResult, benchmark_callable, render_markdown_table
from hpc_kernels.core.correctness import (
    NumericalReport,
    assert_numerical_close,
    compare_arrays,
    run_autograd_gradcheck,
)
from hpc_kernels.core.cuda_graph import (
    CudaGraphAmortizationReport,
    CudaGraphRunner,
    analyze_cuda_graph_amortization,
)
from hpc_kernels.core.roofline import (
    HARDWARE_PRESETS,
    HardwareSpec,
    RooflineReport,
    analyze_roofline,
)
from hpc_kernels.core.spec import KernelSpec, get_kernel, list_kernels, register_kernel

__all__ = [
    "ASCEND_910B_UB_CAPACITY_BYTES",
    "ASCEND_UB_ALIGN_BYTES",
    "AscendUBTilingReport",
    "BenchmarkResult",
    "CudaGraphAmortizationReport",
    "CudaGraphRunner",
    "HARDWARE_PRESETS",
    "HardwareSpec",
    "KernelSpec",
    "NumericalReport",
    "RooflineReport",
    "align32",
    "analyze_ascend_ub_tiling",
    "analyze_cuda_graph_amortization",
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
