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

__all__ = [
    "BackprojectionTrafficReport",
    "FusedBackprojectionFunction",
    "FusedKeysCubicFunction",
    "KeysCubicTrafficReport",
    "SPEED_OF_LIGHT_MPS",
    "backprojection_backward_numpy_ref",
    "backprojection_flops",
    "backprojection_numpy_ref",
    "backprojection_traffic_analysis",
    "backprojection_triton",
    "keys_cubic_flops",
    "keys_cubic_interp_backward_numpy_ref",
    "keys_cubic_interp_numpy_ref",
    "keys_cubic_interp_triton",
    "keys_cubic_traffic_analysis",
    "keys_cubic_weight_derivs",
    "keys_cubic_weights",
    "synthesize_point_target_echo",
    "two_way_wavenumber",
]
