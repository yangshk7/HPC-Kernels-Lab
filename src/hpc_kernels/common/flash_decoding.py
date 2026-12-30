"""FlashDecoding Split-K Parallel Decode Attention: FP64 oracle, SM occupancy model, and Triton kernels."""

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


HARDWARE_SM_COUNTS: dict[str, int] = {
    "H100_PCIE": 114,
    "H100_SXM5": 132,
    "A100_80GB": 108,
    "RTX_4090": 128,
    "ASCEND_910B": 24,  # 24 Da Vinci AI Cores
}


@dataclass(frozen=True)
class FlashDecodingOccupancyReport:
    """Analytical SM occupancy and HBM bandwidth utilization report for FlashDecoding Split-K."""

    batch_size: int
    num_heads: int
    num_kv_heads: int
    kv_len: int
    head_dim: int
    num_splits: int
    hardware: str
    num_sms: int
    standard_ctas: int
    splitk_ctas: int
    standard_sm_utilization: float
    splitk_sm_utilization: float
    base_hbm_bytes: float
    stage2_overhead_bytes: float
    splitk_total_hbm_bytes: float
    standard_effective_bw_gbs: float
    effective_bw_gbs: float
    net_bandwidth_speedup: float
    stage2_overhead_pct: float


def flash_decoding_flops(batch_size: int, num_heads: int, kv_len: int, head_dim: int) -> float:
    """Exact FLOPs for single-token decode attention: 2*D*(Q@K^T) + 2*D*(P@V) per (batch, head, kv_pos)."""
    if batch_size <= 0 or num_heads <= 0 or kv_len <= 0 or head_dim <= 0:
        raise ValueError("Expected positive FlashDecoding dimensions")
    return float(4 * batch_size * num_heads * kv_len * head_dim)


def flash_decoding_occupancy_analysis(
    batch_size: int,
    num_heads: int,
    num_kv_heads: int,
    kv_len: int,
    head_dim: int,
    *,
    num_splits: int = 16,
    dtype_bytes: int = 2,
    hardware: str = "H100_PCIE",
) -> FlashDecodingOccupancyReport:
    """Quantify Split-K SM occupancy gain vs Stage 2 partial-reduction HBM overhead.

    Standard FlashAttention-2 decode launches ``B * H`` CTAs, severely underutilizing modern
    accelerators during small-batch decoding (e.g., ``B=1, H=8`` occupies only 7% of H100's 114 SMs).
    FlashDecoding partitions the KV sequence into ``num_splits`` parallel CTAs per ``(b, h)``
    (``B * H * num_splits`` total Stage 1 CTAs) at the cost of writing and re-reading FP32
    partial ``(O_s, m_s, l_s)`` buffers in Stage 2 (``2 * B * H * num_splits * (D + 2) * 4`` bytes).
    """
    if (
        batch_size <= 0
        or num_heads <= 0
        or num_kv_heads <= 0
        or kv_len <= 0
        or head_dim <= 0
        or num_splits <= 0
        or dtype_bytes <= 0
    ):
        raise ValueError("All FlashDecoding occupancy parameters must be strictly positive")
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
    if hardware not in HARDWARE_PRESETS or hardware not in HARDWARE_SM_COUNTS:
        raise KeyError(f"Unknown hardware preset {hardware!r}")

    hw = HARDWARE_PRESETS[hardware]
    num_sms = HARDWARE_SM_COUNTS[hardware]

    standard_ctas = batch_size * num_heads
    splitk_ctas = batch_size * num_heads * num_splits
    standard_sm_util = min(1.0, standard_ctas / float(num_sms))
    splitk_sm_util = min(1.0, splitk_ctas / float(num_sms))

    # Compulsory Stage 1 decode HBM traffic: read Q + read active KV cache + write O.
    q_o_bytes = float(2 * batch_size * num_heads * head_dim * dtype_bytes)
    kv_read_bytes = float(2 * batch_size * num_kv_heads * kv_len * head_dim * dtype_bytes)
    base_hbm_bytes = q_o_bytes + kv_read_bytes

    # Stage 2 reduction HBM overhead: Stage 1 writes and Stage 2 reads FP32 (O_s[D], m_s[1], l_s[1]).
    stage2_overhead_bytes = float(2 * batch_size * num_heads * num_splits * (head_dim + 2) * 4)
    splitk_total_hbm_bytes = base_hbm_bytes + stage2_overhead_bytes

    # Effective HBM bandwidth scaled by SM occupancy and adjusted for Stage 2 traffic amplification.
    standard_effective_bw_gbs = hw.hbm_bandwidth_gbs * standard_sm_util
    traffic_efficiency = base_hbm_bytes / splitk_total_hbm_bytes
    effective_bw_gbs = hw.hbm_bandwidth_gbs * splitk_sm_util * traffic_efficiency
    net_bandwidth_speedup = effective_bw_gbs / max(standard_effective_bw_gbs, 1e-12)
    stage2_overhead_pct = 100.0 * (stage2_overhead_bytes / base_hbm_bytes)

    return FlashDecodingOccupancyReport(
        batch_size=batch_size,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        kv_len=kv_len,
        head_dim=head_dim,
        num_splits=num_splits,
        hardware=hw.name,
        num_sms=num_sms,
        standard_ctas=standard_ctas,
        splitk_ctas=splitk_ctas,
        standard_sm_utilization=standard_sm_util,
        splitk_sm_utilization=splitk_sm_util,
        base_hbm_bytes=base_hbm_bytes,
        stage2_overhead_bytes=stage2_overhead_bytes,
        splitk_total_hbm_bytes=splitk_total_hbm_bytes,
        standard_effective_bw_gbs=standard_effective_bw_gbs,
        effective_bw_gbs=effective_bw_gbs,
        net_bandwidth_speedup=net_bandwidth_speedup,
        stage2_overhead_pct=stage2_overhead_pct,
    )


@register_kernel(
    name="flash_decoding",
    domain="common",
    backend="numpy_ref",
    dtypes=("float32", "float64"),
    supports_backward=False,
    description="Pure-NumPy FP64 2-stage Split-K FlashDecoding decode attention oracle with GQA support.",
)
def flash_decoding_splitk_numpy_ref(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    num_splits: int = 4,
    scale: float | None = None,
) -> np.ndarray:
    """Compute exact 2-stage Split-K FlashDecoding decode attention in float64.

    Args:
        q: Query tensor ``(B, H, D)``.
        k: Key cache ``(B, H_kv, S_kv, D)``.
        v: Value cache ``(B, H_kv, S_kv, D)``.
        num_splits: Number of KV sequence partitions (supports arbitrary ``>= 1``, including
            non-divisible ``S_kv`` and ``num_splits > S_kv``).
        scale: Softmax scale (defaults to ``1 / sqrt(D)``).
    """
    q_arr = np.asarray(q)
    k_arr = np.asarray(k)
    v_arr = np.asarray(v)

    if q_arr.ndim != 3 or k_arr.ndim != 4 or v_arr.ndim != 4:
        raise ValueError("Expected q (B, H, D) and k, v (B, H_kv, S_kv, D)")
    if num_splits < 1:
        raise ValueError(f"num_splits must be >= 1, got {num_splits}")

    batch, num_heads, head_dim = q_arr.shape
    b_k, num_kv_heads, kv_len, d_k = k_arr.shape
    if b_k != batch or d_k != head_dim or v_arr.shape != k_arr.shape:
        raise ValueError("Shape mismatch between q, k, and v")
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})")

    if kv_len == 0:
        return np.zeros((batch, num_heads, head_dim), dtype=q_arr.dtype)

    gqa_group = num_heads // num_kv_heads
    inv_sqrt_d = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)

    q64 = q_arr.astype(np.float64, copy=False)
    k64 = k_arr.astype(np.float64, copy=False)
    v64 = v_arr.astype(np.float64, copy=False)

    # Stage 1: Partition S_kv into num_splits contiguous chunks and compute exact partial (O_s, m_s, l_s).
    partial_out = np.zeros((batch, num_heads, num_splits, head_dim), dtype=np.float64)
    partial_m = np.full((batch, num_heads, num_splits), -np.inf, dtype=np.float64)
    partial_l = np.zeros((batch, num_heads, num_splits), dtype=np.float64)

    split_len = (kv_len + num_splits - 1) // num_splits

    for b_idx in range(batch):
        for h_idx in range(num_heads):
            kv_h = h_idx // gqa_group
            q_vec = q64[b_idx, h_idx]  # (D,)
            k_head = k64[b_idx, kv_h]  # (S_kv, D)
            v_head = v64[b_idx, kv_h]  # (S_kv, D)

            for s_idx in range(num_splits):
                start = s_idx * split_len
                end = min(kv_len, start + split_len)
                if start >= end:
                    # Empty split when num_splits > S_kv or trailing padded split.
                    continue

                # Streaming online-softmax within split [start, end).
                m_s = -np.inf
                l_s = 0.0
                acc_s = np.zeros(head_dim, dtype=np.float64)

                # Process in small blocks (16) to mirror GPU tiled online-softmax semantics.
                blk = 16
                for pos in range(start, end, blk):
                    pos_end = min(end, pos + blk)
                    scores = (k_head[pos:pos_end] @ q_vec) * inv_sqrt_d
                    m_blk = float(np.max(scores))
                    m_new = max(m_s, m_blk)
                    alpha = math.exp(m_s - m_new) if np.isfinite(m_s) else 0.0
                    p_exp = np.exp(scores - m_new)
                    l_s = l_s * alpha + float(np.sum(p_exp))
                    acc_s = acc_s * alpha + (p_exp @ v_head[pos:pos_end])
                    m_s = m_new

                partial_m[b_idx, h_idx, s_idx] = m_s
                partial_l[b_idx, h_idx, s_idx] = l_s
                partial_out[b_idx, h_idx, s_idx] = acc_s / l_s

    # Stage 2: Exact log-sum-exp combine across all non-empty splits:
    # m = max_s m_s, w_s = l_s * exp(m_s - m), O = sum_s (w_s * O_s) / sum_s w_s.
    valid = partial_l > 0.0
    m_global = np.max(np.where(valid, partial_m, -np.inf), axis=-1, keepdims=True)  # (B, H, 1)
    safe_diff = np.where(valid, partial_m - m_global, -np.inf)
    w_s = np.where(valid, partial_l * np.exp(safe_diff), 0.0)  # (B, H, num_splits)
    w_sum = np.sum(w_s, axis=-1, keepdims=True)  # (B, H, 1)
    out = np.sum(w_s[..., None] * partial_out, axis=-2) / np.maximum(w_sum, 1e-12)
    return out.astype(q_arr.dtype, copy=False)


if triton is not None and tl is not None:  # pragma: no cover - GPU execution path

    @triton.jit
    def _flash_decoding_stage1_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        po_ptr,
        pm_ptr,
        pl_ptr,
        scale,
        kv_len,
        num_splits,
        gqa_group,
        stride_qb,
        stride_qh,
        stride_kb,
        stride_kh,
        stride_ks,
        stride_pob,
        stride_poh,
        stride_pos,
        stride_pmb,
        stride_pmh,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ) -> None:
        b_idx = tl.program_id(0)
        h_idx = tl.program_id(1)
        s_idx = tl.program_id(2)
        kv_h = h_idx // gqa_group

        split_len = tl.cdiv(kv_len, num_splits)
        start = s_idx * split_len
        end = tl.minimum(kv_len, start + split_len)

        offs_d = tl.arange(0, HEAD_DIM)
        po_base = po_ptr + b_idx * stride_pob + h_idx * stride_poh + s_idx * stride_pos
        stat_off = b_idx * stride_pmb + h_idx * stride_pmh + s_idx

        if start >= end:
            tl.store(po_base + offs_d, tl.zeros((HEAD_DIM,), dtype=tl.float32))
            tl.store(pm_ptr + stat_off, -float("inf"))
            tl.store(pl_ptr + stat_off, 0.0)
            return

        q_vec = tl.load(q_ptr + b_idx * stride_qb + h_idx * stride_qh + offs_d).to(tl.float32)
        k_head_ptr = k_ptr + b_idx * stride_kb + kv_h * stride_kh
        v_head_ptr = v_ptr + b_idx * stride_kb + kv_h * stride_kh

        m_i = -float("inf")
        l_i = 0.0
        acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        offs_n = tl.arange(0, BLOCK_N)

        for pos in range(start, end, BLOCK_N):
            tok = pos + offs_n
            t_mask = tok < end
            k_blk = tl.load(
                k_head_ptr + tok[:, None] * stride_ks + offs_d[None, :],
                mask=t_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            v_blk = tl.load(
                v_head_ptr + tok[:, None] * stride_ks + offs_d[None, :],
                mask=t_mask[:, None],
                other=0.0,
            ).to(tl.float32)

            scores = tl.sum(k_blk * q_vec[None, :], axis=1) * scale
            scores = tl.where(t_mask, scores, -float("inf"))
            m_blk = tl.max(scores, axis=0)
            m_new = tl.maximum(m_i, m_blk)
            alpha = tl.where(m_i == -float("inf"), 0.0, tl.exp(m_i - m_new))
            p_exp = tl.exp(scores - m_new)
            l_i = l_i * alpha + tl.sum(p_exp, axis=0)
            acc = acc * alpha + tl.sum(p_exp[:, None] * v_blk, axis=0)
            m_i = m_new

        tl.store(po_base + offs_d, acc / tl.maximum(l_i, 1e-12))
        tl.store(pm_ptr + stat_off, m_i)
        tl.store(pl_ptr + stat_off, l_i)

    @triton.jit
    def _flash_decoding_reduce_kernel(
        po_ptr,
        pm_ptr,
        pl_ptr,
        out_ptr,
        num_splits,
        stride_pob,
        stride_poh,
        stride_pos,
        stride_pmb,
        stride_pmh,
        stride_ob,
        stride_oh,
        SPLITS_PAD: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ) -> None:
        b_idx = tl.program_id(0)
        h_idx = tl.program_id(1)

        offs_s = tl.arange(0, SPLITS_PAD)
        offs_d = tl.arange(0, HEAD_DIM)
        s_in_bounds = offs_s < num_splits

        stat_base = b_idx * stride_pmb + h_idx * stride_pmh
        m_s = tl.load(pm_ptr + stat_base + offs_s, mask=s_in_bounds, other=-float("inf"))
        l_s = tl.load(pl_ptr + stat_base + offs_s, mask=s_in_bounds, other=0.0)
        valid = s_in_bounds & (l_s > 0.0)

        m_max = tl.max(tl.where(valid, m_s, -float("inf")), axis=0)
        w_s = tl.where(valid, l_s * tl.exp(tl.where(valid, m_s - m_max, -float("inf"))), 0.0)
        w_sum = tl.sum(w_s, axis=0)

        po_base = po_ptr + b_idx * stride_pob + h_idx * stride_poh
        po_blk = tl.load(
            po_base + offs_s[:, None] * stride_pos + offs_d[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        out_vec = tl.sum(w_s[:, None] * po_blk, axis=0) / tl.maximum(w_sum, 1e-12)
        tl.store(out_ptr + b_idx * stride_ob + h_idx * stride_oh + offs_d, out_vec)


@register_kernel(
    name="flash_decoding",
    domain="common",
    backend="triton",
    dtypes=("float16", "bfloat16", "float32"),
    supports_backward=False,
    description="Triton 2-stage Split-K FlashDecoding parallel decode attention kernel with GQA support.",
)
def flash_decoding_triton(
    q: Any,
    k: Any,
    v: Any,
    *,
    num_splits: int = 16,
    scale: float | None = None,
) -> Any:
    """Launch 2-stage Triton Split-K FlashDecoding kernels on CUDA tensors."""
    if torch is None or triton is None:
        raise RuntimeError("flash_decoding_triton requires PyTorch and Triton with a CUDA device.")
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("flash_decoding_triton expects CUDA tensors.")
    if num_splits < 1:
        raise ValueError(f"num_splits must be >= 1, got {num_splits}")

    q_c = q.contiguous()
    k_c = k.contiguous()
    v_c = v.contiguous()

    batch, num_heads, head_dim = q_c.shape
    _, num_kv_heads, kv_len, _ = k_c.shape
    if num_heads % num_kv_heads != 0:
        raise ValueError("num_heads must be divisible by num_kv_heads for GQA")
    if head_dim & (head_dim - 1) != 0:
        raise ValueError(f"flash_decoding_triton requires power-of-2 head_dim, got {head_dim}")

    gqa_group = num_heads // num_kv_heads
    inv_sqrt_d = (1.0 / math.sqrt(head_dim)) if scale is None else float(scale)

    partial_out = torch.empty(
        (batch, num_heads, num_splits, head_dim), device=q_c.device, dtype=torch.float32
    )
    partial_m = torch.empty((batch, num_heads, num_splits), device=q_c.device, dtype=torch.float32)
    partial_l = torch.empty((batch, num_heads, num_splits), device=q_c.device, dtype=torch.float32)
    out = torch.empty_like(q_c)

    _flash_decoding_stage1_kernel[(batch, num_heads, num_splits)](
        q_c,
        k_c,
        v_c,
        partial_out,
        partial_m,
        partial_l,
        inv_sqrt_d,
        kv_len,
        num_splits,
        gqa_group,
        q_c.stride(0),
        q_c.stride(1),
        k_c.stride(0),
        k_c.stride(1),
        k_c.stride(2),
        partial_out.stride(0),
        partial_out.stride(1),
        partial_out.stride(2),
        partial_m.stride(0),
        partial_m.stride(1),
        BLOCK_N=64,
        HEAD_DIM=head_dim,
    )

    splits_pad = 1 << (num_splits - 1).bit_length()
    _flash_decoding_reduce_kernel[(batch, num_heads)](
        partial_out,
        partial_m,
        partial_l,
        out,
        num_splits,
        partial_out.stride(0),
        partial_out.stride(1),
        partial_out.stride(2),
        partial_m.stride(0),
        partial_m.stride(1),
        out.stride(0),
        out.stride(1),
        SPLITS_PAD=splits_pad,
        HEAD_DIM=head_dim,
    )
    return out
