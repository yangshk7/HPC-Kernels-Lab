"""FP8 (E4M3FN) Block-Scaled GEMM: Bit-Exact Software E4M3FN Codec, DeepSeek-Style Tile Scaling, Triton, and Roofline."""

from __future__ import annotations

import math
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

FP8_E4M3FN_MAX: float = 448.0


@dataclass(frozen=True)
class FP8GemmRooflineReport:
    """Analytical Hopper/Ada FP8 Tensor Core Roofline speedup vs FP16 GEMM."""

    m: int
    n: int
    k: int
    block_k: int
    hardware: str
    flops: float
    fp16_bytes: float
    fp8_bytes: float
    hbm_reduction: float
    fp16_min_ms: float
    fp8_min_ms: float
    roofline_speedup: float
    fp8_regime: str


def _build_e4m3fn_lut() -> np.ndarray:
    """Build exact 256-entry IEEE/OCP FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mantissa, no Inf) decode table."""
    lut = np.zeros(256, dtype=np.float32)
    for code in range(256):
        sign = -1.0 if (code & 0x80) else 1.0
        exp = (code >> 3) & 0x0F
        mant = code & 0x07
        if exp == 15 and mant == 7:
            lut[code] = np.nan  # Only 0x7F / 0xFF are NaN in E4M3FN
        elif exp == 0:
            # Subnormal: (-1)^s * 2^(-6) * (mant / 8)
            lut[code] = sign * (2.0**-6) * (mant / 8.0)
        else:
            # Normal: (-1)^s * 2^(exp - 7) * (1 + mant / 8)
            lut[code] = sign * (2.0 ** (exp - 7)) * (1.0 + mant / 8.0)
    return lut


E4M3FN_DECODE_LUT: np.ndarray = _build_e4m3fn_lut()
# Sorted non-negative finite representable magnitudes (codes 0..126) for nearest-value encoding.
_E4M3_POS_VALS: np.ndarray = E4M3FN_DECODE_LUT[:127].astype(np.float64)


def fp8_e4m3fn_encode(x: np.ndarray) -> np.ndarray:
    """Encode real array into bit-exact OCP FP8 E4M3FN uint8 codes (round-to-nearest representable value)."""
    arr = np.asarray(x, dtype=np.float64)
    sign_bit = np.where(arr < 0.0, np.uint8(0x80), np.uint8(0x00))
    mag = np.clip(np.abs(arr), 0.0, FP8_E4M3FN_MAX)
    idx_hi = np.clip(np.searchsorted(_E4M3_POS_VALS, mag, side="left"), 0, 126)
    idx_lo = np.maximum(idx_hi - 1, 0)
    d_hi = np.abs(_E4M3_POS_VALS[idx_hi] - mag)
    d_lo = np.abs(mag - _E4M3_POS_VALS[idx_lo])
    best = np.where(d_lo <= d_hi, idx_lo, idx_hi).astype(np.uint8)
    return (sign_bit | best).astype(np.uint8)


def fp8_e4m3fn_decode(codes: np.ndarray) -> np.ndarray:
    """Decode OCP FP8 E4M3FN uint8 codes into FP32."""
    c = np.asarray(codes, dtype=np.uint8)
    return E4M3FN_DECODE_LUT[c]


def quantize_fp8_blockwise(
    tensor: np.ndarray,
    *,
    block_rows: int = 1,
    block_cols: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    """Block-scaled FP8 E4M3FN quantization (DeepSeek-V3 style: 1x128 activations, 128x128 weights).

    Returns ``(codes_uint8, scales_fp32)`` where ``scales`` has shape
    ``(ceil(R / block_rows), ceil(C / block_cols))``.
    """
    arr = np.asarray(tensor, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {arr.shape}")
    rows, cols = arr.shape
    nr = math.ceil(rows / block_rows)
    nc = math.ceil(cols / block_cols)
    scales = np.ones((nr, nc), dtype=np.float32)
    codes = np.zeros((rows, cols), dtype=np.uint8)

    for br in range(nr):
        r0, r1 = br * block_rows, min(rows, (br + 1) * block_rows)
        for bc in range(nc):
            c0, c1 = bc * block_cols, min(cols, (bc + 1) * block_cols)
            tile = arr[r0:r1, c0:c1]
            amax = float(np.max(np.abs(tile)))
            sc = max(amax / FP8_E4M3FN_MAX, 1e-12) if amax > 0.0 else 1.0
            scales[br, bc] = np.float32(sc)
            codes[r0:r1, c0:c1] = fp8_e4m3fn_encode(tile / sc)
    return codes, scales


def dequantize_fp8_blockwise(
    codes: np.ndarray,
    scales: np.ndarray,
    *,
    block_rows: int = 1,
    block_cols: int = 128,
) -> np.ndarray:
    """Invert block-scaled FP8 E4M3FN quantization into FP32."""
    raw = fp8_e4m3fn_decode(codes).astype(np.float64)
    rows, cols = raw.shape
    out = np.empty_like(raw)
    nr, nc = scales.shape
    for br in range(nr):
        r0, r1 = br * block_rows, min(rows, (br + 1) * block_rows)
        for bc in range(nc):
            c0, c1 = bc * block_cols, min(cols, (bc + 1) * block_cols)
            out[r0:r1, c0:c1] = raw[r0:r1, c0:c1] * float(scales[br, bc])
    return out.astype(np.float32)


@register_kernel(
    name="fp8_block_gemm",
    domain="common",
    backend="numpy_ref",
    dtypes=("uint8",),
    supports_backward=False,
    description="DeepSeek-V3 style block-scaled FP8 E4M3FN GEMM with FP32/FP64 K-block accumulation.",
)
def fp8_block_gemm_numpy_ref(
    a_fp8: np.ndarray,
    b_fp8: np.ndarray,
    scale_a: np.ndarray,
    scale_b: np.ndarray,
    *,
    block_k: int = 128,
    block_n: int = 128,
) -> np.ndarray:
    """Compute block-scaled FP8 GEMM: A (M,K) with (1, block_k) scales @ B (K,N) with (block_k, block_n) scales."""
    a_c = np.asarray(a_fp8, dtype=np.uint8)
    b_c = np.asarray(b_fp8, dtype=np.uint8)
    sa = np.asarray(scale_a, dtype=np.float64)
    sb = np.asarray(scale_b, dtype=np.float64)
    if a_c.ndim != 2 or b_c.ndim != 2 or a_c.shape[1] != b_c.shape[0]:
        raise ValueError(f"Incompatible FP8 GEMM shapes: {a_c.shape} @ {b_c.shape}")
    m, k = a_c.shape
    _, n = b_c.shape

    a_val = fp8_e4m3fn_decode(a_c).astype(np.float64)
    b_val = fp8_e4m3fn_decode(b_c).astype(np.float64)
    acc = np.zeros((m, n), dtype=np.float64)

    n_kb = math.ceil(k / block_k)
    n_nb = math.ceil(n / block_n)
    for kb in range(n_kb):
        k0, k1 = kb * block_k, min(k, (kb + 1) * block_k)
        a_tile = a_val[:, k0:k1]  # (M, bk)
        sa_k = sa[:, kb]  # (M,)
        for nb in range(n_nb):
            n0, n1 = nb * block_n, min(n, (nb + 1) * block_n)
            b_tile = b_val[k0:k1, n0:n1]  # (bk, bn)
            partial = a_tile @ b_tile
            acc[:, n0:n1] += partial * (sa_k[:, None] * sb[kb, nb])

    return acc.astype(np.float32)


def fp8_gemm_traffic_analysis(
    m: int,
    n: int,
    k: int,
    *,
    block_k: int = 128,
    block_n: int = 128,
    hardware: str = "H100_PCIE",
) -> FP8GemmRooflineReport:
    """Analyze Hopper H100 FP8 Tensor Core Roofline speedup vs FP16 GEMM."""
    hw = HARDWARE_PRESETS[hardware]
    fl = gemm_flops(m, n, k)

    fp16_bytes = float(2 * (m * k + k * n + m * n))
    scale_bytes = float(4 * (m * math.ceil(k / block_k) + math.ceil(k / block_k) * math.ceil(n / block_n)))
    fp8_bytes = float(1 * m * k + 1 * k * n + scale_bytes + 2 * m * n)

    bw_gbs = hw.hbm_bandwidth_gbs * 1e9
    fp16_peak = hw.peak_fp16_tensor_tflops * 1e12
    fp8_peak = fp16_peak * 2.0  # Hopper/Ada FP8 Tensor Core peak = 2x FP16 Tensor Core peak

    fp16_min_ms = max((fp16_bytes / bw_gbs) * 1e3, (fl / fp16_peak) * 1e3)
    fp8_bw_ms = (fp8_bytes / bw_gbs) * 1e3
    fp8_cmp_ms = (fl / fp8_peak) * 1e3
    fp8_min_ms = max(fp8_bw_ms, fp8_cmp_ms)

    return FP8GemmRooflineReport(
        m=m,
        n=n,
        k=k,
        block_k=block_k,
        hardware=hw.name,
        flops=fl,
        fp16_bytes=fp16_bytes,
        fp8_bytes=fp8_bytes,
        hbm_reduction=fp16_bytes / fp8_bytes,
        fp16_min_ms=fp16_min_ms,
        fp8_min_ms=fp8_min_ms,
        roofline_speedup=fp16_min_ms / max(fp8_min_ms, 1e-12),
        fp8_regime="memory-bound" if fp8_bw_ms > fp8_cmp_ms else "compute-bound",
    )


if triton is not None and tl is not None:  # pragma: no cover - GPU execution path

    @triton.jit
    def _fp8_block_gemm_kernel(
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
        stride_sam,
        stride_sak,
        stride_sbk,
        stride_sbn,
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

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        n_kb = tl.cdiv(K, BLOCK_K)
        for kb in range(0, n_kb):
            k_idx = kb * BLOCK_K + offs_k
            a_mask = (offs_m[:, None] < M) & (k_idx[None, :] < K)
            b_mask = (k_idx[:, None] < K) & (offs_n[None, :] < N)
            a_tile = tl.load(a_ptr + offs_m[:, None] * stride_am + k_idx[None, :] * stride_ak, mask=a_mask, other=0.0)
            b_tile = tl.load(b_ptr + k_idx[:, None] * stride_bk + offs_n[None, :] * stride_bn, mask=b_mask, other=0.0)
            sa = tl.load(sa_ptr + offs_m * stride_sam + kb * stride_sak, mask=offs_m < M, other=1.0).to(tl.float32)
            sb = tl.load(sb_ptr + kb * stride_sbk + pid_n * stride_sbn).to(tl.float32)
            acc += tl.dot(a_tile, b_tile, out_dtype=tl.float32) * (sa[:, None] * sb)

        c_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn, acc, mask=c_mask)


@register_kernel(
    name="fp8_block_gemm",
    domain="common",
    backend="triton",
    dtypes=("float8_e4m3fn",),
    supports_backward=False,
    description="Hopper/Ada Triton block-scaled FP8 E4M3FN GEMM with per-K-block FP32 dequant accumulation.",
)
def fp8_block_gemm_triton(
    a_fp8: Any,
    b_fp8: Any,
    scale_a: Any,
    scale_b: Any,
    *,
    block_m: int = 64,
    block_n: int = 128,
    block_k: int = 128,
) -> Any:
    """Launch block-scaled FP8 E4M3FN GEMM Triton kernel on Hopper/Ada CUDA tensors."""
    if torch is None or triton is None:
        raise RuntimeError("fp8_block_gemm_triton requires PyTorch and Triton with a CUDA device.")
    if not (a_fp8.is_cuda and b_fp8.is_cuda):
        raise ValueError("fp8_block_gemm_triton expects CUDA FP8 tensors.")
    a_c = a_fp8.contiguous()
    # Preserve column-major (K-contiguous) layout when provided for optimal Hopper FP8 wgmma.
    b_c = b_fp8 if (b_fp8.is_contiguous() or b_fp8.t().is_contiguous()) else b_fp8.contiguous()
    sa_c = scale_a.contiguous()
    sb_c = scale_b.contiguous()
    m, k = a_c.shape
    _, n = b_c.shape
    out = torch.empty((m, n), device=a_c.device, dtype=torch.float32)
    grid = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
    _fp8_block_gemm_kernel[grid](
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
        sa_c.stride(0),
        sa_c.stride(1),
        sb_c.stride(0),
        sb_c.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
    )
    return out
