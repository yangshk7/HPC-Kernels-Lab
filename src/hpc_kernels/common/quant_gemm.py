"""Per-Channel Symmetric INT8 Quantization & W8A8 / W8A16 Dequantized GEMM with Roofline Analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from hpc_kernels.common.gemm import gemm_flops
from hpc_kernels.core.roofline import HARDWARE_PRESETS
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
class QuantErrorReport:
    """Quantization fidelity diagnostics comparing dequantized / INT8 output to FP64 reference."""

    sqnr_db: float
    max_abs_err: float
    rel_l2_err: float


@dataclass(frozen=True)
class QuantGemmRooflineReport:
    """Analytical H100 Roofline speedup comparison: FP16 vs W8A16 Weight-Only vs W8A8 INT8 GEMM."""

    m: int
    n: int
    k: int
    hardware: str
    flops: float
    fp16_bytes: float
    w8a16_bytes: float
    w8a8_bytes: float
    w8a16_hbm_reduction: float
    w8a8_hbm_reduction: float
    fp16_min_ms: float
    w8a16_min_ms: float
    w8a8_min_ms: float
    w8a16_roofline_speedup: float
    w8a8_roofline_speedup: float
    fp16_regime: str
    w8a16_regime: str


# ---------------------------------------------------------------------------
# Per-Channel Symmetric INT8 Quantization Primitives
# ---------------------------------------------------------------------------


def quantize_per_channel_int8(
    tensor: np.ndarray,
    *,
    axis: int = -1,
) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-channel INT8 quantization ``q = round(clamp(x / scale, -127, 127))``.

    For a 2D weight matrix ``W`` of shape ``(K, N)``, ``axis=0`` computes one scale per output
    column (length ``N``); for an activation matrix ``A`` of shape ``(M, K)``, ``axis=1`` computes
    one scale per token row (length ``M``).
    """
    arr = np.asarray(tensor, dtype=np.float64)
    if arr.ndim < 1:
        raise ValueError("quantize_per_channel_int8 expects at least 1D tensor")
    max_abs = np.max(np.abs(arr), axis=axis, keepdims=True)
    scale = np.where(max_abs > 1e-12, max_abs / 127.0, 1.0)
    q = np.clip(np.rint(arr / scale), -127.0, 127.0).astype(np.int8)
    return q, np.squeeze(scale, axis=axis).astype(np.float32)


def dequantize_per_channel_int8(
    q_int8: np.ndarray,
    scale: np.ndarray,
    *,
    axis: int = -1,
) -> np.ndarray:
    """Invert symmetric per-channel INT8 quantization into FP32."""
    q = np.asarray(q_int8, dtype=np.float32)
    sc = np.expand_dims(np.asarray(scale, dtype=np.float32), axis=axis)
    return q * sc


def compute_quantization_error(ref: np.ndarray, approx: np.ndarray) -> QuantErrorReport:
    """Compute Signal-to-Quantization-Noise Ratio (SQNR dB), max-abs error, and relative L2 error."""
    r = np.asarray(ref, dtype=np.float64).ravel()
    a = np.asarray(approx, dtype=np.float64).ravel()
    if r.shape != a.shape:
        raise ValueError(f"Shape mismatch: {r.shape} vs {a.shape}")
    diff = r - a
    sig_pow = float(np.dot(r, r))
    noise_pow = float(np.dot(diff, diff))
    sqnr_db = float("inf") if noise_pow == 0.0 else float(10.0 * np.log10(max(sig_pow, 1e-30) / noise_pow))
    rel_l2 = float(np.linalg.norm(diff) / max(float(np.linalg.norm(r)), 1e-12))
    return QuantErrorReport(
        sqnr_db=sqnr_db,
        max_abs_err=float(np.max(np.abs(diff))) if diff.size else 0.0,
        rel_l2_err=rel_l2,
    )


# ---------------------------------------------------------------------------
# NumPy Reference Oracles (Exact INT32 Accumulation)
# ---------------------------------------------------------------------------


@register_kernel(
    name="w8a8_int8_gemm",
    domain="common",
    backend="numpy_ref",
    dtypes=("int8",),
    supports_backward=False,
    description="Per-token/per-channel symmetric W8A8 INT8 GEMM with exact INT32 accumulation.",
)
def w8a8_gemm_numpy_ref(
    a_int8: np.ndarray,
    b_int8: np.ndarray,
    scale_a: np.ndarray,
    scale_b: np.ndarray,
) -> np.ndarray:
    """Compute ``C[m, n] = scale_a[m] * scale_b[n] * sum_k int32(A[m, k]) * int32(B[k, n])``."""
    a_q = np.asarray(a_int8)
    b_q = np.asarray(b_int8)
    if a_q.dtype != np.int8 or b_q.dtype != np.int8:
        raise TypeError(f"Expected int8 operands, got {a_q.dtype} and {b_q.dtype}")
    if a_q.ndim != 2 or b_q.ndim != 2 or a_q.shape[1] != b_q.shape[0]:
        raise ValueError(f"Incompatible GEMM shapes: {a_q.shape} @ {b_q.shape}")
    m, n = a_q.shape[0], b_q.shape[1]
    sa = np.asarray(scale_a, dtype=np.float64)
    sb = np.asarray(scale_b, dtype=np.float64)
    if sa.shape != (m,) or sb.shape != (n,):
        raise ValueError(f"Expected scale shapes {(m,)} and {(n,)}, got {sa.shape} and {sb.shape}")

    # Exact int64/int32 integer dot product preventing FP rounding drift during reduction.
    acc_i64 = a_q.astype(np.int64) @ b_q.astype(np.int64)
    out = (sa[:, None] * acc_i64.astype(np.float64)) * sb[None, :]
    return out.astype(np.float32)


@register_kernel(
    name="w8a16_int8_gemm",
    domain="common",
    backend="numpy_ref",
    dtypes=("float16", "float32"),
    supports_backward=False,
    description="Weight-only per-channel INT8 GEMM (W8A16) for memory-bound LLM decode.",
)
def w8a16_gemm_numpy_ref(
    a_fp: np.ndarray,
    b_int8: np.ndarray,
    scale_b: np.ndarray,
) -> np.ndarray:
    """Compute ``C = A @ (B_int8 * scale_b[None, :])`` matching fused on-the-fly dequantization."""
    a_arr = np.asarray(a_fp, dtype=np.float64)
    b_q = np.asarray(b_int8)
    if b_q.dtype != np.int8:
        raise TypeError(f"Expected int8 weights, got {b_q.dtype}")
    if a_arr.ndim != 2 or b_q.ndim != 2 or a_arr.shape[1] != b_q.shape[0]:
        raise ValueError(f"Incompatible shapes: {a_arr.shape} @ {b_q.shape}")
    sb = np.asarray(scale_b, dtype=np.float64)
    if sb.shape != (b_q.shape[1],):
        raise ValueError(f"Expected scale_b shape {(b_q.shape[1],)}, got {sb.shape}")
    b_deq = b_q.astype(np.float64) * sb[None, :]
    return (a_arr @ b_deq).astype(np.float32)


# ---------------------------------------------------------------------------
# Analytical Roofline Speedup Analysis (LLM Decode vs Prefill)
# ---------------------------------------------------------------------------


def quant_gemm_traffic_analysis(
    m: int,
    n: int,
    k: int,
    *,
    hardware: str = "H100_PCIE",
) -> QuantGemmRooflineReport:
    """Analyze HBM traffic and Roofline speedup of W8A16 (weight-only INT8) & W8A8 over FP16."""
    fl = gemm_flops(m, n, k)
    hw = HARDWARE_PRESETS[hardware]

    # Compulsory HBM bytes: A (M*K) + B (K*N) + scales + C (M*N in FP16)
    fp16_bytes = float(2 * (m * k + k * n + m * n))
    w8a16_bytes = float(2 * m * k + 1 * k * n + 4 * n + 2 * m * n)
    w8a8_bytes = float(1 * m * k + 1 * k * n + 4 * (m + n) + 2 * m * n)

    bw_gbs = hw.hbm_bandwidth_gbs * 1e9
    fp16_peak = hw.peak_fp16_tensor_tflops * 1e12
    # W8A8 executes on INT8 Tensor Cores (~2x peak TOPS of FP16 Tensor Core on Hopper/Ampere).
    int8_peak = fp16_peak * 2.0

    fp16_bw_ms = (fp16_bytes / bw_gbs) * 1e3
    fp16_cmp_ms = (fl / fp16_peak) * 1e3
    fp16_min_ms = max(fp16_bw_ms, fp16_cmp_ms)
    fp16_regime = "memory-bound" if fp16_bw_ms > fp16_cmp_ms else "compute-bound"

    w8a16_bw_ms = (w8a16_bytes / bw_gbs) * 1e3
    w8a16_cmp_ms = fp16_cmp_ms  # W8A16 dequantizes on the fly into FP16 Tensor Cores
    w8a16_min_ms = max(w8a16_bw_ms, w8a16_cmp_ms)
    w8a16_regime = "memory-bound" if w8a16_bw_ms > w8a16_cmp_ms else "compute-bound"

    w8a8_bw_ms = (w8a8_bytes / bw_gbs) * 1e3
    w8a8_cmp_ms = (fl / int8_peak) * 1e3
    w8a8_min_ms = max(w8a8_bw_ms, w8a8_cmp_ms)

    return QuantGemmRooflineReport(
        m=m,
        n=n,
        k=k,
        hardware=hw.name,
        flops=fl,
        fp16_bytes=fp16_bytes,
        w8a16_bytes=w8a16_bytes,
        w8a8_bytes=w8a8_bytes,
        w8a16_hbm_reduction=fp16_bytes / w8a16_bytes,
        w8a8_hbm_reduction=fp16_bytes / w8a8_bytes,
        fp16_min_ms=fp16_min_ms,
        w8a16_min_ms=w8a16_min_ms,
        w8a8_min_ms=w8a8_min_ms,
        w8a16_roofline_speedup=fp16_min_ms / max(w8a16_min_ms, 1e-12),
        w8a8_roofline_speedup=fp16_min_ms / max(w8a8_min_ms, 1e-12),
        fp16_regime=fp16_regime,
        w8a16_regime=w8a16_regime,
    )


# ---------------------------------------------------------------------------
# Triton GPU W8A8 INT8 GEMM Kernel (Lazy-Defined Only When Triton Is Installed)
# ---------------------------------------------------------------------------


if triton is not None and tl is not None:  # pragma: no cover - GPU execution path

    @triton.jit
    def _w8a8_gemm_kernel(
        a_ptr,
        b_ptr,
        sa_ptr,
        sb_ptr,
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
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        for k0 in range(0, K, BLOCK_K):
            k_idx = k0 + offs_k
            a_mask = (offs_m[:, None] < M) & (k_idx[None, :] < K)
            b_mask = (k_idx[:, None] < K) & (offs_n[None, :] < N)
            a_tile = tl.load(a_ptr + offs_m[:, None] * stride_am + k_idx[None, :] * stride_ak, mask=a_mask, other=0)
            b_tile = tl.load(b_ptr + k_idx[:, None] * stride_bk + offs_n[None, :] * stride_bn, mask=b_mask, other=0)
            acc += tl.dot(a_tile, b_tile, out_dtype=tl.int32)

        sa = tl.load(sa_ptr + offs_m, mask=offs_m < M, other=1.0).to(tl.float32)
        sb = tl.load(sb_ptr + offs_n, mask=offs_n < N, other=1.0).to(tl.float32)
        c_val = acc.to(tl.float32) * (sa[:, None] * sb[None, :])
        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, c_val, mask=c_mask)


@register_kernel(
    name="w8a8_int8_gemm",
    domain="common",
    backend="triton",
    dtypes=("int8",),
    supports_backward=False,
    description="Tiled Triton W8A8 INT8 Tensor Core GEMM with fused per-channel FP32 dequant epilogue.",
)
def w8a8_gemm_triton(a_int8: Any, b_int8: Any, scale_a: Any, scale_b: Any) -> Any:
    """Launch tiled Triton W8A8 INT8 GEMM on CUDA tensors."""
    if torch is None or triton is None:
        raise RuntimeError("w8a8_gemm_triton requires PyTorch and Triton with a CUDA device.")
    if not (a_int8.is_cuda and b_int8.is_cuda):
        raise ValueError("w8a8_gemm_triton expects CUDA int8 tensors.")
    a_c = a_int8.contiguous()
    b_c = b_int8.contiguous()
    sa_c = scale_a.contiguous()
    sb_c = scale_b.contiguous()
    m, k = a_c.shape
    _, n = b_c.shape
    out = torch.empty((m, n), device=a_c.device, dtype=torch.float32)
    block_m, block_n, block_k = 64, 64, 64
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    _w8a8_gemm_kernel[grid](
        a_c,
        b_c,
        sa_c,
        sb_c,
        out,
        m,
        n,
        k,
        a_c.stride(0),
        a_c.stride(1),
        b_c.stride(0),
        b_c.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
    )
    return out
