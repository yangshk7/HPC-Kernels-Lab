"""Fused RoPE (Rotary Position Embedding) and SwiGLU Activation: FP64 oracles, analytical backwards, and Triton kernels."""

from __future__ import annotations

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
class FusionTrafficReport:
    """Analytical HBM traffic and Roofline comparison for fused vs unfused LLM elementwise ops."""

    operator: str
    shape_desc: str
    flops: float
    unfused_hbm_bytes: float
    fused_hbm_bytes: float
    hbm_traffic_reduction: float
    unfused_ai: float
    fused_ai: float
    hardware: str
    fused_theoretical_min_ms: float


# ---------------------------------------------------------------------------
# Roofline FLOPs & HBM Traffic Formulas
# ---------------------------------------------------------------------------


def rope_flops(num_tokens: int, num_heads: int, head_dim: int) -> float:
    """Exact FLOPs for half-split RoPE: 4 muls + 2 add/sub per (x1, x2) pair = 3 FLOPs/element."""
    if num_tokens <= 0 or num_heads <= 0 or head_dim <= 0 or (head_dim % 2) != 0:
        raise ValueError(f"Expected positive (tokens, heads, even head_dim), got {(num_tokens, num_heads, head_dim)}")
    return float(3 * num_tokens * num_heads * head_dim)


def rope_bytes(
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    *,
    dtype_bytes: int = 2,
    fused: bool = True,
) -> float:
    """HBM traffic for fused RoPE (1 read x + read cos/sin + 1 write y) vs unfused PyTorch eager."""
    if num_tokens <= 0 or num_heads <= 0 or head_dim <= 0 or (head_dim % 2) != 0 or dtype_bytes <= 0:
        raise ValueError("Invalid RoPE shape or dtype_bytes")
    elems = num_tokens * num_heads * head_dim
    trig_elems = num_tokens * head_dim  # cos (S, D/2) + sin (S, D/2)
    if fused:
        return float(dtype_bytes * (2 * elems + trig_elems))
    # Unfused eager: rotate_half copy (R+W) + x*cos (R+W) + rot*sin (R+W) + add (R+W)
    return float(dtype_bytes * (6 * elems + trig_elems))


def swiglu_flops(rows: int, hidden_dim: int) -> float:
    """FLOPs for SwiGLU(gate, up) = (gate * sigmoid(gate)) * up (~5 FLOPs/output element)."""
    if rows <= 0 or hidden_dim <= 0:
        raise ValueError(f"Expected positive (rows, hidden_dim), got {(rows, hidden_dim)}")
    return float(5 * rows * hidden_dim)


def swiglu_bytes(
    rows: int,
    hidden_dim: int,
    *,
    dtype_bytes: int = 2,
    fused: bool = True,
) -> float:
    """HBM traffic for fused SwiGLU (read gate, up; write out = 3N) vs unfused eager (7N)."""
    if rows <= 0 or hidden_dim <= 0 or dtype_bytes <= 0:
        raise ValueError("Invalid SwiGLU shape or dtype_bytes")
    elems = rows * hidden_dim
    multiplier = 3 if fused else 7  # Unfused: sigmoid(g) [R+W], g*sig [2R+W], silu*u [2R+W] -> 7N
    return float(multiplier * elems * dtype_bytes)


def _theoretical_min_ms(flops: float, bytes_moved: float, hardware: str, dtype_bytes: int) -> float:
    hw = HARDWARE_PRESETS[hardware]
    peak_tflops = hw.peak_fp16_tensor_tflops if dtype_bytes == 2 else hw.peak_fp32_tflops
    bw_ms = (bytes_moved / (hw.hbm_bandwidth_gbs * 1e9)) * 1e3
    cmp_ms = (flops / (peak_tflops * 1e12)) * 1e3
    return max(bw_ms, cmp_ms)


def swiglu_traffic_analysis(
    rows: int,
    hidden_dim: int,
    *,
    dtype_bytes: int = 2,
    hardware: str = "H100_PCIE",
) -> FusionTrafficReport:
    """Compute analytical Roofline and HBM reduction report for Fused vs Eager SwiGLU."""
    fl = swiglu_flops(rows, hidden_dim)
    b_unfused = swiglu_bytes(rows, hidden_dim, dtype_bytes=dtype_bytes, fused=False)
    b_fused = swiglu_bytes(rows, hidden_dim, dtype_bytes=dtype_bytes, fused=True)
    hw = HARDWARE_PRESETS[hardware]
    return FusionTrafficReport(
        operator="SwiGLU",
        shape_desc=f"{rows}x{hidden_dim}",
        flops=fl,
        unfused_hbm_bytes=b_unfused,
        fused_hbm_bytes=b_fused,
        hbm_traffic_reduction=b_unfused / b_fused,
        unfused_ai=fl / b_unfused,
        fused_ai=fl / b_fused,
        hardware=hw.name,
        fused_theoretical_min_ms=_theoretical_min_ms(fl, b_fused, hardware, dtype_bytes),
    )


def rope_traffic_analysis(
    num_tokens: int,
    num_heads: int,
    head_dim: int,
    *,
    dtype_bytes: int = 2,
    hardware: str = "H100_PCIE",
) -> FusionTrafficReport:
    """Compute analytical Roofline and HBM reduction report for Fused vs Eager RoPE."""
    fl = rope_flops(num_tokens, num_heads, head_dim)
    b_unfused = rope_bytes(num_tokens, num_heads, head_dim, dtype_bytes=dtype_bytes, fused=False)
    b_fused = rope_bytes(num_tokens, num_heads, head_dim, dtype_bytes=dtype_bytes, fused=True)
    hw = HARDWARE_PRESETS[hardware]
    return FusionTrafficReport(
        operator="RoPE",
        shape_desc=f"T={num_tokens},H={num_heads},D={head_dim}",
        flops=fl,
        unfused_hbm_bytes=b_unfused,
        fused_hbm_bytes=b_fused,
        hbm_traffic_reduction=b_unfused / b_fused,
        unfused_ai=fl / b_unfused,
        fused_ai=fl / b_fused,
        hardware=hw.name,
        fused_theoretical_min_ms=_theoretical_min_ms(fl, b_fused, hardware, dtype_bytes),
    )


# ---------------------------------------------------------------------------
# NumPy FP64/FP32 Reference Oracles & Exact Analytical Backwards
# ---------------------------------------------------------------------------


def build_rope_cos_sin(
    seq_len: int,
    head_dim: int,
    *,
    base: float = 10000.0,
    dtype: np.dtype[Any] | type = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate exact half-split RoPE frequency tables ``(cos, sin)`` of shape ``(seq_len, head_dim // 2)``."""
    if seq_len <= 0 or head_dim <= 0 or (head_dim % 2) != 0:
        raise ValueError(f"Expected positive seq_len and even head_dim, got {(seq_len, head_dim)}")
    half = head_dim // 2
    inv_freq = 1.0 / (float(base) ** (np.arange(0, half, dtype=np.float64) * (2.0 / head_dim)))
    positions = np.arange(seq_len, dtype=np.float64)
    angles = np.outer(positions, inv_freq)
    return np.cos(angles).astype(dtype), np.sin(angles).astype(dtype)


@register_kernel(
    name="rope",
    domain="common",
    backend="numpy_ref",
    dtypes=("float32", "float64"),
    supports_backward=True,
    description="Half-split Rotary Position Embedding (RoPE) FP64/FP32 reference oracle.",
)
def rope_numpy_ref(
    x: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
) -> np.ndarray:
    """Apply half-split RoPE to ``x`` of shape ``(..., seq_len, head_dim)`` with ``cos, sin`` ``(seq_len, head_dim//2)``."""
    x_arr = np.asarray(x)
    if x_arr.ndim < 2:
        raise ValueError(f"Expected x.ndim >= 2, got shape {x_arr.shape}")
    seq_len, head_dim = x_arr.shape[-2], x_arr.shape[-1]
    if (head_dim % 2) != 0:
        raise ValueError(f"RoPE requires even head_dim, got {head_dim}")
    half = head_dim // 2

    c = np.asarray(cos, dtype=np.float64)
    s = np.asarray(sin, dtype=np.float64)
    if c.shape != (seq_len, half) or s.shape != (seq_len, half):
        raise ValueError(f"Expected cos/sin shape {(seq_len, half)}, got {c.shape} and {s.shape}")

    x64 = x_arr.astype(np.float64, copy=False)
    x1 = x64[..., :half]
    x2 = x64[..., half:]
    # Broadcast cos/sin across leading batch/head dims.
    bshape = (1,) * (x_arr.ndim - 2) + (seq_len, half)
    c_b = c.reshape(bshape)
    s_b = s.reshape(bshape)
    y1 = x1 * c_b - x2 * s_b
    y2 = x1 * s_b + x2 * c_b
    out = np.concatenate([y1, y2], axis=-1)
    return out.astype(x_arr.dtype, copy=False)


def rope_backward_numpy_ref(
    grad_y: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
) -> np.ndarray:
    """Exact analytical backward pass of RoPE (orthogonal inverse rotation R^T = R(-theta))."""
    gy = np.asarray(grad_y)
    seq_len, head_dim = gy.shape[-2], gy.shape[-1]
    half = head_dim // 2
    bshape = (1,) * (gy.ndim - 2) + (seq_len, half)
    c_b = np.asarray(cos, dtype=np.float64).reshape(bshape)
    s_b = np.asarray(sin, dtype=np.float64).reshape(bshape)
    gy64 = gy.astype(np.float64, copy=False)
    gy1 = gy64[..., :half]
    gy2 = gy64[..., half:]
    gx1 = gy1 * c_b + gy2 * s_b
    gx2 = -gy1 * s_b + gy2 * c_b
    return np.concatenate([gx1, gx2], axis=-1).astype(gy.dtype, copy=False)


@register_kernel(
    name="swiglu",
    domain="common",
    backend="numpy_ref",
    dtypes=("float32", "float64"),
    supports_backward=True,
    description="Fused SwiGLU(gate, up) = SiLU(gate) * up FP64/FP32 reference oracle.",
)
def swiglu_numpy_ref(gate: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Compute exact SwiGLU(gate, up) = (gate / (1 + exp(-gate))) * up in FP64 internally."""
    g = np.asarray(gate)
    u = np.asarray(up)
    if g.shape != u.shape:
        raise ValueError(f"Expected matching gate and up shapes, got {g.shape} vs {u.shape}")
    g64 = g.astype(np.float64, copy=False)
    u64 = u.astype(np.float64, copy=False)
    # Numerically stable sigmoid avoiding exp overflow on large negative gate values.
    sig = np.where(g64 >= 0.0, 1.0 / (1.0 + np.exp(-g64)), np.exp(g64) / (1.0 + np.exp(g64)))
    out = (g64 * sig) * u64
    return out.astype(np.result_type(g.dtype, u.dtype), copy=False)


def swiglu_backward_numpy_ref(
    grad_out: np.ndarray,
    gate: np.ndarray,
    up: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form backward pass for SwiGLU returning ``(grad_gate, grad_up)``."""
    go = np.asarray(grad_out, dtype=np.float64)
    g64 = np.asarray(gate, dtype=np.float64)
    u64 = np.asarray(up, dtype=np.float64)
    sig = np.where(g64 >= 0.0, 1.0 / (1.0 + np.exp(-g64)), np.exp(g64) / (1.0 + np.exp(g64)))
    silu = g64 * sig
    dsilu = sig * (1.0 + g64 * (1.0 - sig))
    grad_gate = go * u64 * dsilu
    grad_up = go * silu
    out_dtype = np.result_type(np.asarray(gate).dtype, np.asarray(up).dtype)
    return grad_gate.astype(out_dtype, copy=False), grad_up.astype(out_dtype, copy=False)


# ---------------------------------------------------------------------------
# Triton GPU Kernels (Lazy-Defined Only When Triton Is Installed)
# ---------------------------------------------------------------------------


if triton is not None and tl is not None:  # pragma: no cover - GPU execution path

    @triton.jit
    def _rope_fwd_kernel(
        x_ptr,
        cos_ptr,
        sin_ptr,
        y_ptr,
        seq_len,
        half_dim,
        stride_row,
        stride_cos_s,
        BLOCK_D: tl.constexpr,
    ) -> None:
        row_id = tl.program_id(0)
        pos_id = row_id % seq_len
        offs = tl.arange(0, BLOCK_D)
        mask = offs < half_dim

        x1 = tl.load(x_ptr + row_id * stride_row + offs, mask=mask, other=0.0).to(tl.float32)
        x2 = tl.load(x_ptr + row_id * stride_row + half_dim + offs, mask=mask, other=0.0).to(tl.float32)
        c = tl.load(cos_ptr + pos_id * stride_cos_s + offs, mask=mask, other=1.0).to(tl.float32)
        s = tl.load(sin_ptr + pos_id * stride_cos_s + offs, mask=mask, other=0.0).to(tl.float32)

        y1 = x1 * c - x2 * s
        y2 = x1 * s + x2 * c
        tl.store(y_ptr + row_id * stride_row + offs, y1, mask=mask)
        tl.store(y_ptr + row_id * stride_row + half_dim + offs, y2, mask=mask)

    @triton.jit
    def _swiglu_fwd_kernel(
        gate_ptr,
        up_ptr,
        out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        silu = g * tl.sigmoid(g)
        tl.store(out_ptr + offs, silu * u, mask=mask)


@register_kernel(
    name="rope",
    domain="common",
    backend="triton",
    dtypes=("float16", "bfloat16", "float32"),
    supports_backward=False,
    description="Fused single-pass Triton half-split RoPE kernel.",
)
def rope_triton(x: Any, cos: Any, sin: Any) -> Any:
    """Launch fused single-pass Triton RoPE kernel on a CUDA tensor."""
    if torch is None or triton is None:
        raise RuntimeError("rope_triton requires PyTorch and Triton with a CUDA device.")
    if not x.is_cuda:
        raise ValueError("rope_triton expects CUDA tensors.")
    x_c = x.contiguous()
    c_c = cos.contiguous()
    s_c = sin.contiguous()
    seq_len, head_dim = x_c.shape[-2], x_c.shape[-1]
    half = head_dim // 2
    n_rows = x_c.numel() // head_dim
    out = torch.empty_like(x_c)
    block_d = int(triton.next_power_of_2(half))
    _rope_fwd_kernel[(n_rows,)](
        x_c,
        c_c,
        s_c,
        out,
        seq_len,
        half,
        head_dim,
        half,
        BLOCK_D=block_d,
    )
    return out


@register_kernel(
    name="swiglu",
    domain="common",
    backend="triton",
    dtypes=("float16", "bfloat16", "float32"),
    supports_backward=False,
    description="Fused single-pass Triton SwiGLU activation kernel (2.33x HBM reduction).",
)
def swiglu_triton(gate: Any, up: Any) -> Any:
    """Launch fused single-pass Triton SwiGLU kernel on CUDA tensors."""
    if torch is None or triton is None:
        raise RuntimeError("swiglu_triton requires PyTorch and Triton with a CUDA device.")
    if not gate.is_cuda or not up.is_cuda:
        raise ValueError("swiglu_triton expects CUDA tensors.")
    g_c = gate.contiguous()
    u_c = up.contiguous()
    n_elems = g_c.numel()
    out = torch.empty_like(g_c)
    block = 1024
    grid = (triton.cdiv(n_elems, block),)
    _swiglu_fwd_kernel[grid](g_c, u_c, out, n_elems, BLOCK_SIZE=block)
    return out
