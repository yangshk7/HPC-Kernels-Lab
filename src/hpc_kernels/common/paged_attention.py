"""PagedAttention KV-Cache Block-Table Decode Attention: FP64 oracle, GQA support, Triton kernel, and Roofline."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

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
class PagedAttentionRooflineReport:
    """Analytical KV-cache memory utilization and H100 Roofline decode metrics for PagedAttention."""

    batch_size: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    avg_context_len: int
    max_seq_len: int
    block_size: int
    hardware: str
    flops: float
    static_kv_reserved_bytes: float
    paged_kv_allocated_bytes: float
    memory_capacity_gain: float
    decode_hbm_bytes: float
    arithmetic_intensity: float
    theoretical_min_ms: float
    regime: str


def paged_attention_flops(batch_size: int, num_heads: int, avg_context_len: int, head_dim: int) -> float:
    """Exact FLOPs for single-token decode attention: 2*D*(Q@K^T) + 2*D*(P@V) per (batch, head, kv_pos)."""
    if batch_size <= 0 or num_heads <= 0 or avg_context_len <= 0 or head_dim <= 0:
        raise ValueError("Expected positive PagedAttention dimensions")
    return float(4 * batch_size * num_heads * avg_context_len * head_dim)


def paged_attention_traffic_analysis(
    batch_size: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    avg_context_len: int,
    max_seq_len: int,
    *,
    block_size: int = 16,
    dtype_bytes: int = 2,
    hardware: str = "H100_PCIE",
) -> PagedAttentionRooflineReport:
    """Quantify PagedAttention KV-cache capacity gain and H100 decode Roofline regime."""
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
    hw = HARDWARE_PRESETS[hardware]
    fl = paged_attention_flops(batch_size, num_heads, avg_context_len, head_dim)

    # Static contiguous pre-allocation reserves max_seq_len for every request (severe fragmentation).
    static_kv = float(batch_size * 2 * num_kv_heads * max_seq_len * head_dim * dtype_bytes)
    blocks_per_seq = math.ceil(avg_context_len / block_size)
    paged_kv = float(batch_size * 2 * num_kv_heads * (blocks_per_seq * block_size) * head_dim * dtype_bytes)

    # Compulsory decode HBM traffic: read Q + read active KV pages + write O.
    q_o_bytes = float(2 * batch_size * num_heads * head_dim * dtype_bytes)
    kv_read_bytes = float(batch_size * 2 * num_kv_heads * avg_context_len * head_dim * dtype_bytes)
    decode_bytes = q_o_bytes + kv_read_bytes

    bw_ms = (decode_bytes / (hw.hbm_bandwidth_gbs * 1e9)) * 1e3
    cmp_ms = (fl / (hw.peak_fp16_tensor_tflops * 1e12)) * 1e3
    regime = "memory-bound" if bw_ms > cmp_ms else "compute-bound"

    return PagedAttentionRooflineReport(
        batch_size=batch_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        avg_context_len=avg_context_len,
        max_seq_len=max_seq_len,
        block_size=block_size,
        hardware=hw.name,
        flops=fl,
        static_kv_reserved_bytes=static_kv,
        paged_kv_allocated_bytes=paged_kv,
        memory_capacity_gain=static_kv / max(paged_kv, 1.0),
        decode_hbm_bytes=decode_bytes,
        arithmetic_intensity=fl / decode_bytes,
        theoretical_min_ms=max(bw_ms, cmp_ms),
        regime=regime,
    )


@register_kernel(
    name="paged_attention",
    domain="common",
    backend="numpy_ref",
    dtypes=("float32", "float64"),
    supports_backward=False,
    description="Online-softmax PagedAttention KV-cache decode oracle with GQA and non-contiguous block tables.",
)
def paged_attention_numpy_ref(
    q: np.ndarray,
    k_cache: np.ndarray,
    v_cache: np.ndarray,
    block_tables: np.ndarray,
    context_lens: np.ndarray,
    *,
    scale: float | None = None,
) -> np.ndarray:
    """Compute exact PagedAttention single-token decode via streaming online-softmax over KV blocks.

    Args:
        q: Query tensor ``(B, num_heads, head_dim)``.
        k_cache: Physical key cache ``(num_blocks, num_kv_heads, block_size, head_dim)``.
        v_cache: Physical value cache ``(num_blocks, num_kv_heads, block_size, head_dim)``.
        block_tables: Physical block IDs ``(B, max_blocks_per_seq)`` of integer dtype.
        context_lens: Active context lengths ``(B,)`` of integer dtype.
        scale: Softmax scale (defaults to ``1 / sqrt(head_dim)``).
    """
    q_arr = np.asarray(q)
    k_arr = np.asarray(k_cache)
    v_arr = np.asarray(v_cache)
    bt = np.asarray(block_tables, dtype=np.int64)
    clens = np.asarray(context_lens, dtype=np.int64)

    if q_arr.ndim != 3 or k_arr.ndim != 4 or v_arr.ndim != 4:
        raise ValueError("Expected q (B,H,D) and k_cache/v_cache (num_blocks,H_kv,block_size,D)")
    batch, num_heads, head_dim = q_arr.shape
    num_blocks, num_kv_heads, block_size, d_kv = k_arr.shape
    if d_kv != head_dim or v_arr.shape != k_arr.shape:
        raise ValueError("Key/Value cache shape mismatch with query head_dim")
    if num_heads % num_kv_heads != 0:
        raise ValueError("num_heads must be divisible by num_kv_heads for GQA")
    if bt.shape[0] != batch or clens.shape != (batch,):
        raise ValueError("block_tables or context_lens batch dimension mismatch")

    gqa_group = num_heads // num_kv_heads
    inv_sqrt_d = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    q64 = q_arr.astype(np.float64, copy=False)
    k64 = k_arr.astype(np.float64, copy=False)
    v64 = v_arr.astype(np.float64, copy=False)
    out = np.zeros((batch, num_heads, head_dim), dtype=np.float64)

    for b_idx in range(batch):
        ctx_len = int(clens[b_idx])
        if ctx_len <= 0:
            continue
        n_pages = (ctx_len + block_size - 1) // block_size
        for h_idx in range(num_heads):
            kv_h = h_idx // gqa_group
            q_vec = q64[b_idx, h_idx]  # (D,)
            m_i = -np.inf
            l_i = 0.0
            acc = np.zeros(head_dim, dtype=np.float64)

            for p_idx in range(n_pages):
                phys_blk = int(bt[b_idx, p_idx])
                if not (0 <= phys_blk < num_blocks):
                    raise IndexError(f"Physical block {phys_blk} out of bounds [0, {num_blocks})")
                valid_toks = min(block_size, ctx_len - p_idx * block_size)
                k_blk = k64[phys_blk, kv_h, :valid_toks]  # (T_blk, D)
                v_blk = v64[phys_blk, kv_h, :valid_toks]  # (T_blk, D)

                scores = (k_blk @ q_vec) * inv_sqrt_d  # (T_blk,)
                m_blk = float(np.max(scores))
                m_new = max(m_i, m_blk)
                alpha = math.exp(m_i - m_new) if np.isfinite(m_i) else 0.0
                p_exp = np.exp(scores - m_new)
                l_i = l_i * alpha + float(np.sum(p_exp))
                acc = acc * alpha + (p_exp @ v_blk)
                m_i = m_new

            out[b_idx, h_idx] = acc / max(l_i, 1e-12)

    return out.astype(q_arr.dtype, copy=False)


if triton is not None and tl is not None:  # pragma: no cover - GPU execution path

    @triton.jit
    def _paged_attention_v1_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        bt_ptr,
        clen_ptr,
        out_ptr,
        scale,
        stride_qb,
        stride_qh,
        stride_kb,
        stride_kh,
        stride_kt,
        stride_btb,
        stride_ob,
        stride_oh,
        num_kv_heads,
        gqa_group,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ) -> None:
        b_idx = tl.program_id(0)
        h_idx = tl.program_id(1)
        kv_h = h_idx // gqa_group
        ctx_len = tl.load(clen_ptr + b_idx)
        offs_d = tl.arange(0, HEAD_DIM)
        offs_t = tl.arange(0, BLOCK_SIZE)

        q_vec = tl.load(q_ptr + b_idx * stride_qb + h_idx * stride_qh + offs_d).to(tl.float32)
        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)

        n_pages = (ctx_len + BLOCK_SIZE - 1) // BLOCK_SIZE
        for p_idx in range(0, n_pages):
            phys_blk = tl.load(bt_ptr + b_idx * stride_btb + p_idx)
            tok_pos = p_idx * BLOCK_SIZE + offs_t
            t_mask = tok_pos < ctx_len
            k_base = k_ptr + phys_blk * stride_kb + kv_h * stride_kh
            v_base = v_ptr + phys_blk * stride_kb + kv_h * stride_kh
            k_blk = tl.load(k_base + offs_t[:, None] * stride_kt + offs_d[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)
            v_blk = tl.load(v_base + offs_t[:, None] * stride_kt + offs_d[None, :], mask=t_mask[:, None], other=0.0).to(tl.float32)

            scores = tl.sum(k_blk * q_vec[None, :], axis=1) * scale
            scores = tl.where(t_mask, scores, -float("inf"))
            m_blk = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_new))
            p_exp = tl.exp(scores - m_new)
            l_i = l_i * alpha + tl.sum(p_exp, axis=0)
            acc = acc * alpha + tl.sum(p_exp[:, None] * v_blk, axis=0)
            m_i = m_new

        tl.store(out_ptr + b_idx * stride_ob + h_idx * stride_oh + offs_d, acc / tl.maximum(l_i, 1e-12))


@register_kernel(
    name="paged_attention",
    domain="common",
    backend="triton",
    dtypes=("float16", "bfloat16", "float32"),
    supports_backward=False,
    description="Triton single-pass PagedAttention KV-cache decode kernel with GQA support.",
)
def paged_attention_triton(
    q: Any,
    k_cache: Any,
    v_cache: Any,
    block_tables: Any,
    context_lens: Any,
    *,
    scale: float | None = None,
) -> Any:
    """Launch fused Triton PagedAttention kernel on CUDA tensors."""
    if torch is None or triton is None:
        raise RuntimeError("paged_attention_triton requires PyTorch and Triton with a CUDA device.")
    if not (q.is_cuda and k_cache.is_cuda and v_cache.is_cuda):
        raise ValueError("paged_attention_triton expects CUDA tensors.")
    q_c = q.contiguous()
    k_c = k_cache.contiguous()
    v_c = v_cache.contiguous()
    bt_c = block_tables.contiguous()
    cl_c = context_lens.contiguous()

    batch, num_heads, head_dim = q_c.shape
    _, num_kv_heads, block_size, _ = k_c.shape
    gqa_group = num_heads // num_kv_heads
    inv_sqrt_d = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)
    out = torch.empty_like(q_c)
    _paged_attention_v1_kernel[(batch, num_heads)](
        q_c,
        k_c,
        v_c,
        bt_c,
        cl_c,
        out,
        inv_sqrt_d,
        q_c.stride(0),
        q_c.stride(1),
        k_c.stride(0),
        k_c.stride(1),
        k_c.stride(2),
        bt_c.stride(0),
        out.stride(0),
        out.stride(1),
        num_kv_heads,
        gqa_group,
        BLOCK_SIZE=block_size,
        HEAD_DIM=head_dim,
    )
    return out
