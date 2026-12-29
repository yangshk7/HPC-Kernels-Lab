"""FlashAttention-2: Exact NumPy multi-head oracle, tiled online-softmax reference, HBM proof & Triton."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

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
class FlashAttentionTrafficReport:
    """Analytical comparison of HBM traffic and intermediate footprint: Standard vs FlashAttention-2."""

    batch: int
    heads: int
    seq_len: int
    head_dim: int
    causal: bool
    block_m: int
    dtype_bytes: int
    flops: float
    standard_hbm_bytes: float
    flash_hbm_bytes: float
    hbm_traffic_reduction: float
    standard_intermediate_bytes: float
    flash_intermediate_bytes: float
    intermediate_memory_reduction: float


def attention_flops(
    batch: int,
    heads: int,
    seq_len: int,
    head_dim: int,
    *,
    causal: bool = False,
) -> float:
    """Exact attention matmul FLOPs: ``4 * B * H * N^2 * D`` (halved for causal lower triangle)."""
    if min(batch, heads, seq_len, head_dim) <= 0:
        raise ValueError("Attention dimensions must all be positive.")
    base = 4.0 * batch * heads * seq_len * seq_len * head_dim
    return 0.5 * base if causal else base


def flash_attention_traffic_analysis(
    batch: int,
    heads: int,
    seq_len: int,
    head_dim: int,
    *,
    causal: bool = False,
    block_m: int = 128,
    dtype_bytes: int = 2,
) -> FlashAttentionTrafficReport:
    """Prove exact HBM intermediate memory reduction ``O(N^2) -> O(N)`` and HBM traffic savings.

    Standard unfused multi-head attention materializes the ``(B, H, N, N)`` score matrix ``S``
    and attention probability matrix ``P`` in HBM:
      - Intermediate HBM footprint: ``2 * B * H * N^2 * dtype_bytes`` (``O(N^2)``)
      - Total HBM bytes: ``dtype_bytes * B * H * (4 * N * D + 4 * N^2)``

    FlashAttention-2 streams ``K, V`` blocks through on-chip SRAM per ``Q`` block of size ``block_m``
    using online softmax rescaling, materializing ONLY the ``O(N)`` logsumexp vector ``L`` in HBM:
      - Intermediate HBM footprint: ``4 * B * H * N`` bytes (FP32 logsumexp, ``O(N)``)
      - Worst-case streaming HBM bytes (assuming zero L2 reuse across Q blocks):
        ``dtype_bytes * B * H * (2 * N * D + 2 * num_q_blocks * kv_fraction * N * D) + 4 * B * H * N``
    """
    if min(batch, heads, seq_len, head_dim, block_m, dtype_bytes) <= 0:
        raise ValueError("All dimensions, block_m, and dtype_bytes must be positive.")

    bh = float(batch * heads)
    flops = attention_flops(batch, heads, seq_len, head_dim, causal=causal)

    # Standard attention: read Q,K (2ND), write S (N^2), read S (N^2), write P (N^2),
    # read P (N^2) + V (ND), write O (ND).
    standard_hbm = dtype_bytes * bh * (4.0 * seq_len * head_dim + 4.0 * seq_len * seq_len)
    standard_interm = dtype_bytes * bh * (2.0 * seq_len * seq_len)

    num_q_blocks = math.ceil(seq_len / block_m)
    kv_fraction = 0.5 * (1.0 + 1.0 / num_q_blocks) if causal else 1.0
    flash_lse_bytes = 4.0 * bh * seq_len
    flash_hbm = (
        dtype_bytes * bh * (2.0 * seq_len * head_dim + 2.0 * num_q_blocks * kv_fraction * seq_len * head_dim)
        + flash_lse_bytes
    )

    return FlashAttentionTrafficReport(
        batch=batch,
        heads=heads,
        seq_len=seq_len,
        head_dim=head_dim,
        causal=causal,
        block_m=block_m,
        dtype_bytes=dtype_bytes,
        flops=flops,
        standard_hbm_bytes=standard_hbm,
        flash_hbm_bytes=flash_hbm,
        hbm_traffic_reduction=standard_hbm / flash_hbm,
        standard_intermediate_bytes=standard_interm,
        flash_intermediate_bytes=flash_lse_bytes,
        intermediate_memory_reduction=standard_interm / flash_lse_bytes,
    )


def _validate_qkv(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    qa, ka, va = np.asarray(q), np.asarray(k), np.asarray(v)
    if qa.ndim != 4 or ka.ndim != 4 or va.ndim != 4:
        raise ValueError(f"Expected 4D (B, H, N, D) tensors, got {qa.shape}, {ka.shape}, {va.shape}")
    if qa.shape != ka.shape or qa.shape != va.shape:
        raise ValueError(f"Q, K, V shapes must match, got {qa.shape}, {ka.shape}, {va.shape}")
    return qa, ka, va


@register_kernel(
    name="standard_attention",
    domain="common",
    backend="numpy_ref",
    dtypes=("float32", "float64"),
    supports_backward=False,
    description="Exact FP64 standard multi-head scaled dot-product attention oracle.",
)
def standard_attention_numpy_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    causal: bool = False,
    scale: float | None = None,
) -> np.ndarray:
    """Exact NumPy FP64 multi-head attention: ``softmax((Q @ K^T) * scale + mask) @ V``."""
    qa, ka, va = _validate_qkv(q, k, v)
    out_dtype = np.result_type(qa.dtype, ka.dtype, va.dtype)
    if not np.issubdtype(out_dtype, np.floating):
        out_dtype = np.float64

    q64 = qa.astype(np.float64, copy=False)
    k64 = ka.astype(np.float64, copy=False)
    v64 = va.astype(np.float64, copy=False)

    seq_len, head_dim = q64.shape[-2], q64.shape[-1]
    sm_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)

    scores = np.matmul(q64, np.swapaxes(k64, -1, -2)) * sm_scale
    if causal:
        tri_mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        scores = np.where(tri_mask[None, None, :, :], -np.inf, scores)

    row_max = np.max(scores, axis=-1, keepdims=True)
    probs = np.exp(scores - row_max)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    out = np.matmul(probs, v64)
    return out.astype(out_dtype, copy=False)


@register_kernel(
    name="flash_attention",
    domain="common",
    backend="numpy_ref",
    dtypes=("float32", "float64"),
    supports_backward=False,
    description="Tiled online-softmax FlashAttention-2 algorithmic reference (zero N x N materialization).",
)
def flash_attention_numpy_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    causal: bool = False,
    scale: float | None = None,
    block_m: int = 32,
    block_n: int = 32,
) -> np.ndarray:
    """Exact FlashAttention-2 tiled online-softmax reference in NumPy FP64."""
    qa, ka, va = _validate_qkv(q, k, v)
    if block_m <= 0 or block_n <= 0:
        raise ValueError(f"Tile sizes must be positive, got block_m={block_m}, block_n={block_n}")

    out_dtype = np.result_type(qa.dtype, ka.dtype, va.dtype)
    if not np.issubdtype(out_dtype, np.floating):
        out_dtype = np.float64

    q64 = qa.astype(np.float64, copy=False)
    k64 = ka.astype(np.float64, copy=False)
    v64 = va.astype(np.float64, copy=False)

    batch, heads, seq_len, head_dim = q64.shape
    sm_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    out = np.empty_like(q64)

    for m_start in range(0, seq_len, block_m):
        m_end = min(m_start + block_m, seq_len)
        q_tile = q64[:, :, m_start:m_end, :]  # (B, H, bm, D)
        bm = m_end - m_start

        acc = np.zeros((batch, heads, bm, head_dim), dtype=np.float64)
        m_i = np.full((batch, heads, bm, 1), -np.inf, dtype=np.float64)
        l_i = np.zeros((batch, heads, bm, 1), dtype=np.float64)

        n_limit = m_end if causal else seq_len
        q_rows = np.arange(m_start, m_end)[:, None]

        for n_start in range(0, n_limit, block_n):
            n_end = min(n_start + block_n, n_limit)
            k_tile = k64[:, :, n_start:n_end, :]
            v_tile = v64[:, :, n_start:n_end, :]

            s_ij = np.matmul(q_tile, np.swapaxes(k_tile, -1, -2)) * sm_scale
            if causal and n_end > m_start:
                k_cols = np.arange(n_start, n_end)[None, :]
                s_ij = np.where((k_cols > q_rows)[None, None, :, :], -np.inf, s_ij)

            block_max = np.max(s_ij, axis=-1, keepdims=True)
            m_new = np.maximum(m_i, block_max)
            alpha = np.where(np.isfinite(m_i), np.exp(m_i - m_new), 0.0)
            p_ij = np.exp(s_ij - m_new)

            l_i = l_i * alpha + np.sum(p_ij, axis=-1, keepdims=True)
            acc = acc * alpha + np.matmul(p_ij, v_tile)
            m_i = m_new

        out[:, :, m_start:m_end, :] = acc / l_i

    return out.astype(out_dtype, copy=False)


# ---------------------------------------------------------------------------
# Triton FlashAttention-2 Forward Kernel (Causal & Non-Causal)
# ---------------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _flash_attention_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_ob,
        stride_oh,
        stride_om,
        stride_od,
        n_heads,
        seq_len,
        head_dim,
        sm_scale,
        IS_CAUSAL: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ) -> None:
        """FlashAttention-2 forward kernel fusing Q@K^T, online softmax, and P@V in SRAM."""
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        batch_idx = pid_bh // n_heads
        head_idx = pid_bh % n_heads

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        d_mask = offs_d < head_dim
        m_mask = offs_m < seq_len

        q_base = q_ptr + batch_idx * stride_qb + head_idx * stride_qh
        k_base = k_ptr + batch_idx * stride_kb + head_idx * stride_kh
        v_base = v_ptr + batch_idx * stride_vb + head_idx * stride_vh
        o_base = o_ptr + batch_idx * stride_ob + head_idx * stride_oh

        q_ptrs = q_base + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        q_tile = tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0)

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)

        hi = tl.minimum(seq_len, (pid_m + 1) * BLOCK_M) if IS_CAUSAL else seq_len
        offs_n_base = tl.arange(0, BLOCK_N)

        for n_start in range(0, hi, BLOCK_N):
            offs_n = n_start + offs_n_base
            n_mask = offs_n < seq_len

            k_ptrs = k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd
            k_tile = tl.load(k_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)

            s_ij = tl.dot(q_tile, tl.trans(k_tile), allow_tf32=False) * sm_scale
            valid_mask = m_mask[:, None] & n_mask[None, :]
            if IS_CAUSAL:
                valid_mask = valid_mask & (offs_n[None, :] <= offs_m[:, None])
            s_ij = tl.where(valid_mask, s_ij, -float("inf"))

            block_max = tl.max(s_ij, axis=1)
            m_new = tl.maximum(m_i, block_max)
            alpha = tl.where(m_i > -float("inf"), tl.exp(m_i - m_new), 0.0)
            p_ij = tl.where(valid_mask, tl.exp(s_ij - m_new[:, None]), 0.0)

            l_i = l_i * alpha + tl.sum(p_ij, axis=1)
            acc = acc * alpha[:, None]

            v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
            v_tile = tl.load(v_ptrs, mask=n_mask[:, None] & d_mask[None, :], other=0.0)
            acc = tl.dot(p_ij.to(v_tile.dtype), v_tile, acc, allow_tf32=False)
            m_i = m_new

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        o_tile = acc * inv_l[:, None]
        o_ptrs = o_base + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
        tl.store(o_ptrs, o_tile.to(o_ptr.dtype.element_ty), mask=m_mask[:, None] & d_mask[None, :])

else:  # pragma: no cover - CPU-only environment
    _flash_attention_fwd_kernel = None


def _next_pow2(n: int) -> int:
    p = 16
    while p < n:
        p *= 2
    return p


@register_kernel(
    name="flash_attention",
    domain="common",
    backend="triton",
    dtypes=("float16", "bfloat16", "float32"),
    supports_backward=False,
    description="Triton FlashAttention-2 forward kernel supporting causal and non-causal modes.",
)
def flash_attention_triton(
    q: Any,
    k: Any,
    v: Any,
    *,
    causal: bool = False,
    scale: float | None = None,
) -> Any:
    """Launch Triton FlashAttention-2 forward kernel on 4D CUDA tensors ``(B, H, N, D)``."""
    if torch is None or triton is None or _flash_attention_fwd_kernel is None:
        raise RuntimeError("flash_attention_triton requires PyTorch and Triton with CUDA support.")
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("flash_attention_triton expects CUDA tensors.")
    if q.ndim != 4 or q.shape != k.shape or q.shape != v.shape:
        raise ValueError(f"Expected matching 4D (B, H, N, D) tensors, got {tuple(q.shape)}")

    batch, heads, seq_len, head_dim = q.shape
    sm_scale = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    block_d = _next_pow2(head_dim)
    block_m = 64 if head_dim <= 64 else 32
    block_n = 64 if head_dim <= 64 else 32

    o = torch.empty_like(q)
    grid = (triton.cdiv(seq_len, block_m), batch * heads)
    _flash_attention_fwd_kernel[grid](
        q,
        k,
        v,
        o,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        q.stride(3),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        o.stride(0),
        o.stride(1),
        o.stride(2),
        o.stride(3),
        heads,
        seq_len,
        head_dim,
        sm_scale,
        IS_CAUSAL=causal,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=block_d,
        num_warps=4,
        num_stages=2,
    )
    return o


__all__ = [
    "FlashAttentionTrafficReport",
    "attention_flops",
    "flash_attention_numpy_ref",
    "flash_attention_traffic_analysis",
    "flash_attention_triton",
    "standard_attention_numpy_ref",
]
