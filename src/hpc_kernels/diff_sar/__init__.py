"""Module B: Desensitized differentiable radar & scientific physics operators.

Provides general-purpose C^1 Keys cubic 1D complex interpolation and register-fused
differentiable time-domain complex backprojection, validated on synthetic geometries.
"""

from hpc_kernels.diff_sar.backprojection import (
    SPEED_OF_LIGHT_MPS,
    BackprojectionTrafficReport,
    FusedBackprojectionFunction,
    backprojection_backward_numpy_ref,
    backprojection_flops,
    backprojection_numpy_ref,
    backprojection_traffic_analysis,
    backprojection_triton,
    synthesize_point_target_echo,
    two_way_wavenumber,
)
from hpc_kernels.diff_sar.cubic_interp import (
    FusedKeysCubicFunction,
    KeysCubicTrafficReport,
    keys_cubic_flops,
    keys_cubic_interp_backward_numpy_ref,
    keys_cubic_interp_numpy_ref,
    keys_cubic_interp_triton,
    keys_cubic_traffic_analysis,
    keys_cubic_weight_derivs,
    keys_cubic_weights,
)
from hpc_kernels.diff_sar.weighted_poisson import (
    WeightedLaplacianRooflineReport,
    dct_neumann_poisson_numpy_ref,
    solve_weighted_poisson_pcg_numpy_ref,
    weighted_laplacian_2d_numpy_ref,
    weighted_laplacian_2d_triton,
    weighted_laplacian_flops,
    weighted_laplacian_traffic_analysis,
)

__all__ = [
    "BackprojectionTrafficReport",
    "FusedBackprojectionFunction",
    "FusedKeysCubicFunction",
    "KeysCubicTrafficReport",
    "SPEED_OF_LIGHT_MPS",
    "WeightedLaplacianRooflineReport",
    "backprojection_backward_numpy_ref",
    "backprojection_flops",
    "backprojection_numpy_ref",
    "backprojection_traffic_analysis",
    "backprojection_triton",
    "dct_neumann_poisson_numpy_ref",
    "keys_cubic_flops",
    "keys_cubic_interp_backward_numpy_ref",
    "keys_cubic_interp_numpy_ref",
    "keys_cubic_interp_triton",
    "keys_cubic_traffic_analysis",
    "keys_cubic_weight_derivs",
    "keys_cubic_weights",
    "solve_weighted_poisson_pcg_numpy_ref",
    "synthesize_point_target_echo",
    "two_way_wavenumber",
    "weighted_laplacian_2d_numpy_ref",
    "weighted_laplacian_2d_triton",
    "weighted_laplacian_flops",
    "weighted_laplacian_traffic_analysis",
]
