"""Module A: Universal AI Infrastructure operators (GEMM, Online Softmax, RMSNorm, FlashAttention-2)."""

from hpc_kernels.common.flash_attention import (
    FlashAttentionTrafficReport,
    attention_flops,
    flash_attention_numpy_ref,
    flash_attention_traffic_analysis,
    flash_attention_triton,
    standard_attention_numpy_ref,
)
from hpc_kernels.common.fused_norm_softmax import (
    online_softmax_backward_numpy_ref,
    online_softmax_bytes,
    online_softmax_flops,
    online_softmax_numpy_ref,
    online_softmax_triton,
    rmsnorm_backward_numpy_ref,
    rmsnorm_bytes,
    rmsnorm_flops,
    rmsnorm_numpy_ref,
    rmsnorm_triton,
)
from hpc_kernels.common.gemm import (
    GemmRooflineSpec,
    gemm_bytes,
    gemm_flops,
    gemm_numpy_ref,
    gemm_roofline_spec,
    gemm_triton,
)

__all__ = [
    "FlashAttentionTrafficReport",
    "GemmRooflineSpec",
    "attention_flops",
    "flash_attention_numpy_ref",
    "flash_attention_traffic_analysis",
    "flash_attention_triton",
    "gemm_bytes",
    "gemm_flops",
    "gemm_numpy_ref",
    "gemm_roofline_spec",
    "gemm_triton",
    "online_softmax_backward_numpy_ref",
    "online_softmax_bytes",
    "online_softmax_flops",
    "online_softmax_numpy_ref",
    "online_softmax_triton",
    "rmsnorm_backward_numpy_ref",
    "rmsnorm_bytes",
    "rmsnorm_flops",
    "rmsnorm_numpy_ref",
    "rmsnorm_triton",
    "standard_attention_numpy_ref",
]
