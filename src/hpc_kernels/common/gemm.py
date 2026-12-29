"""Tiled General Matrix Multiplication (GEMM): NumPy FP64/FP32 oracle, Roofline model, and Triton kernel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from hpc_kernels.core.roofline import HARDWARE_PRESETS, HardwareSpec
from hpc_kernels.core.spec import register_kernel

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only environment
    torch = None  # type: ignore[assignment]

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only environment
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]


@dataclass(frozen=True)
class GemmRooflineSpec:
    """Analytical Roofline characteristics for a dense C[M, N] = A[M, K] @ B[K, N] GEMM."""

    m: int
    n: int
    k: int
    dtype_bytes: int
    flops: float
    bytes_moved: float
    arithmetic_intensity: float
    hardware: str
    precision: str
    roofline_ceiling_tflops: float
    theoretical_min_ms: float
    regime: str


def gemm_flops(m: int, n: int, k: int) -> float:
    """Exact floating-point operation count ``2 * M * N * K`` for dense matrix multiplication."""
    if m <= 0 or n <= 0 or k <= 0:
        raise ValueError(f"GEMM dimensions must be positive, got M={m}, N={n}, K={k}")
    return float(2 * m * n * k)


def gemm_bytes(m: int, n: int, k: int, *, dtype_bytes: int = 4) -> float:
    """Minimum compulsory HBM traffic ``dtype_bytes * (M*K + K*N + M*N)`` (FP32 default: 4 bytes)."""
    if m <= 0 or n <= 0 or k <= 0 or dtype_bytes <= 0:
        raise ValueError(
            f"GEMM dimensions and dtype_bytes must be positive, got {(m, n, k, dtype_bytes)}"
        )
    return float(dtype_bytes * (m * k + k * n + m * n))


def gemm_roofline_spec(
    m: int,
    n: int,
    k: int,
    *,
    dtype_bytes: int = 4,
    hardware: HardwareSpec | str = "H100_PCIE",
    precision: str = "fp32",
) -> GemmRooflineSpec:
    """Compute analytical Roofline ceiling and theoretical minimum latency for GEMM."""
    hw = HARDWARE_PRESETS[hardware] if isinstance(hardware, str) else hardware
    flops = gemm_flops(m, n, k)
    bytes_moved = gemm_bytes(m, n, k, dtype_bytes=dtype_bytes)
    ai = flops / bytes_moved

    prec = precision.lower()
    if prec in {"fp16", "bf16", "tensor"}:
        peak_tflops = hw.peak_fp16_tensor_tflops
    elif prec == "fp32":
        peak_tflops = hw.peak_fp32_tflops
    else:
        raise ValueError(f"Unsupported precision {precision!r}; expected 'fp32' or 'fp16'")

    mem_ceiling = (hw.hbm_bandwidth_gbs * 1e9 * ai) / 1e12
    ceiling = min(peak_tflops, mem_ceiling)
    regime = "memory-bound" if mem_ceiling < peak_tflops else "compute-bound"
    min_ms = (flops / (ceiling * 1e12)) * 1e3

    return GemmRooflineSpec(
        m=m,
        n=n,
        k=k,
        dtype_bytes=dtype_bytes,
        flops=flops,
        bytes_moved=bytes_moved,
        arithmetic_intensity=ai,
        hardware=hw.name,
        precision=prec,
        roofline_ceiling_tflops=ceiling,
        theoretical_min_ms=min_ms,
        regime=regime,
    )


@register_kernel(
    name="gemm",
    domain="common",
    backend="numpy_ref",
    dtypes=("float32", "float64"),
    supports_backward=False,
    description="Dense matrix multiplication C = A @ B with FP64-accumulated NumPy oracle.",
)
def gemm_numpy_ref(
    a: np.ndarray,
    b: np.ndarray,
    *,
    accumulate_fp64: bool = True,
    out_dtype: np.dtype[Any] | type[Any] | None = None,
) -> np.ndarray:
    """Reference GEMM oracle ``C[M, N] = A[M, K] @ B[K, N]``."""
    arr_a = np.asarray(a)
    arr_b = np.asarray(b)
    if arr_a.ndim != 2 or arr_b.ndim != 2:
        raise ValueError(f"Expected 2D arrays, got shapes {arr_a.shape} and {arr_b.shape}")
    if arr_a.shape[1] != arr_b.shape[0]:
        raise ValueError(f"Inner dimension mismatch: {arr_a.shape} @ {arr_b.shape}")

    target_dtype = np.result_type(arr_a.dtype, arr_b.dtype) if out_dtype is None else np.dtype(out_dtype)
    if accumulate_fp64:
        out = np.matmul(arr_a.astype(np.float64), arr_b.astype(np.float64))
        return out.astype(target_dtype, copy=False)
    return np.matmul(arr_a, arr_b).astype(target_dtype, copy=False)


if triton is not None:

    @triton.autotune(
        configs=[
            triton.Config(
                {"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8},
                num_stages=3,
                num_warps=8,
            ),
            triton.Config(
                {"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_SIZE_M": 8},
                num_stages=4,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8},
                num_stages=4,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_SIZE_M": 8},
                num_stages=4,
                num_warps=4,
            ),
            triton.Config(
                {"BLOCK_M": 32, "BLOCK_N": 32, "BLOCK_K": 32, "GROUP_SIZE_M": 4},
                num_stages=2,
                num_warps=4,
            ),
        ],
        key=["M", "N", "K"],
    )
    @triton.jit
    def _tiled_gemm_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        M,
        N,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        ALLOW_TF32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_SIZE_M: tl.constexpr,
    ) -> None:
        """L2-swizzled tiled GEMM computing C[M, N] = A[M, K] @ B[K, N] in FP32 accumulation."""
        pid = tl.program_id(axis=0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_start in range(0, K, BLOCK_K):
            k_mask = (k_start + offs_k) < K
            a_tile = tl.load(
                a_ptrs,
                mask=(offs_m[:, None] < M) & k_mask[None, :],
                other=0.0,
            )
            b_tile = tl.load(
                b_ptrs,
                mask=k_mask[:, None] & (offs_n[None, :] < N),
                other=0.0,
            )
            acc = tl.dot(a_tile, b_tile, acc, allow_tf32=ALLOW_TF32)
            a_ptrs += BLOCK_K * stride_ak
            b_ptrs += BLOCK_K * stride_bk

        c_ptrs = c_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=c_mask)

else:  # pragma: no cover - CPU-only environment
    _tiled_gemm_kernel = None


@register_kernel(
    name="gemm",
    domain="common",
    backend="triton",
    dtypes=("float16", "bfloat16", "float32"),
    supports_backward=False,
    description="Auto-tuned L2-swizzled Triton Tiled GEMM kernel (requires PyTorch + Triton + CUDA).",
)
def gemm_triton(a: Any, b: Any, *, allow_tf32: bool = False) -> Any:
    """Launch the auto-tuned Triton tiled GEMM kernel on CUDA tensors."""
    if torch is None or triton is None or _tiled_gemm_kernel is None:
        raise RuntimeError("gemm_triton requires PyTorch and Triton with CUDA support.")
    if not (a.is_cuda and b.is_cuda):
        raise ValueError("gemm_triton expects CUDA tensors.")
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError(f"Incompatible shapes for GEMM: {tuple(a.shape)} @ {tuple(b.shape)}")

    m, k = a.shape
    _, n = b.shape
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)

    def _grid(meta: dict[str, int]) -> tuple[int]:
        return (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)

    _tiled_gemm_kernel[_grid](
        a,
        b,
        c,
        m,
        n,
        k,
        a.stride(0),
        a.stride(1),
        b.stride(0),
        b.stride(1),
        c.stride(0),
        c.stride(1),
        ALLOW_TF32=allow_tf32,
    )
    return c


__all__ = [
    "GemmRooflineSpec",
    "gemm_bytes",
    "gemm_flops",
    "gemm_numpy_ref",
    "gemm_roofline_spec",
    "gemm_triton",
]
