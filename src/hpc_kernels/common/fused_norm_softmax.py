"""Fused Online Softmax and RMSNorm: NumPy FP64/FP32 oracles, analytical backwards, and Triton kernels."""

from __future__ import annotations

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


# ---------------------------------------------------------------------------
# Roofline FLOPs & HBM Traffic Formulas
# ---------------------------------------------------------------------------


def online_softmax_flops(rows: int, cols: int) -> float:
    """Approximate FLOPs for row-wise online softmax (~5 ops/element: max, sub, exp, sum, div)."""
    if rows <= 0 or cols <= 0:
        raise ValueError(f"Expected positive rows and cols, got {(rows, cols)}")
    return float(5 * rows * cols)


def online_softmax_bytes(
    rows: int,
    cols: int,
    *,
    dtype_bytes: int = 4,
    fused: bool = True,
) -> float:
    """HBM bytes moved by fused (1 read + 1 write) vs unfused 3-pass softmax (3 reads + 3 writes)."""
    if rows <= 0 or cols <= 0 or dtype_bytes <= 0:
        raise ValueError(f"Expected positive shape and dtype_bytes, got {(rows, cols, dtype_bytes)}")
    multiplier = 2 if fused else 6
    return float(multiplier * rows * cols * dtype_bytes)


def rmsnorm_flops(rows: int, cols: int) -> float:
    """FLOPs for RMSNorm: square, sum, scale/rsqrt per row, normalize, and multiply by gamma."""
    if rows <= 0 or cols <= 0:
        raise ValueError(f"Expected positive rows and cols, got {(rows, cols)}")
    return float(4 * rows * cols + 3 * rows)


def rmsnorm_bytes(
    rows: int,
    cols: int,
    *,
    dtype_bytes: int = 4,
    fused: bool = True,
) -> float:
    """HBM bytes moved by fused RMSNorm (read x, weight; write y) vs unfused eager ops."""
    if rows <= 0 or cols <= 0 or dtype_bytes <= 0:
        raise ValueError(f"Expected positive shape and dtype_bytes, got {(rows, cols, dtype_bytes)}")
    if fused:
        return float(dtype_bytes * (2 * rows * cols + cols))
    # Unfused eager: x^2 (R+W), mean+rsqrt, x*inv_rms (R+W), *weight (R+W)
    return float(dtype_bytes * (6 * rows * cols + cols))


# ---------------------------------------------------------------------------
# NumPy Reference Oracles & Exact Analytical Backwards
# ---------------------------------------------------------------------------


@register_kernel(
    name="online_softmax",
    domain="common",
    backend="numpy_ref",
    dtypes=("float32", "float64"),
    supports_backward=True,
    description="Block-tiled Online Softmax oracle (Milakov & Gimelshein 2018) along last axis.",
)
def online_softmax_numpy_ref(
    x: np.ndarray,
    *,
    block_size: int = 64,
) -> np.ndarray:
    """Compute numerically stable Online Softmax along the last dimension using running (m, d)."""
    arr = np.asarray(x)
    if arr.ndim < 1:
        raise ValueError("online_softmax_numpy_ref expects an array with ndim >= 1")
    if block_size <= 0:
        raise ValueError(f"block_size must be positive, got {block_size}")

    orig_shape = arr.shape
    orig_dtype = arr.dtype
    cols = orig_shape[-1]
    x2d = arr.reshape(-1, cols).astype(np.float64, copy=False)
    rows = x2d.shape[0]

    # Single-pass streaming statistics update over column tiles: (m, d)
    m = np.full((rows, 1), -np.inf, dtype=np.float64)
    d = np.zeros((rows, 1), dtype=np.float64)
    for start in range(0, cols, block_size):
        tile = x2d[:, start : min(start + block_size, cols)]
        tile_max = np.max(tile, axis=1, keepdims=True)
        m_new = np.maximum(m, tile_max)
        # Guard -inf - (-inf) on the very first tile
        scale_prev = np.where(np.isfinite(m), np.exp(m - m_new), 0.0)
        d = d * scale_prev + np.sum(np.exp(tile - m_new), axis=1, keepdims=True)
        m = m_new

    out = np.exp(x2d - m) / d
    out_dtype = orig_dtype if np.issubdtype(orig_dtype, np.floating) else np.float64
    return out.reshape(orig_shape).astype(out_dtype, copy=False)


def online_softmax_backward_numpy_ref(dy: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact analytical VJP for softmax: ``dx = y * (dy - sum(dy * y, axis=-1))``."""
    dy_arr = np.asarray(dy)
    y_arr = np.asarray(y)
    if dy_arr.shape != y_arr.shape:
        raise ValueError(f"Shape mismatch: dy {dy_arr.shape} != y {y_arr.shape}")

    out_dtype = np.result_type(dy_arr.dtype, y_arr.dtype)
    if not np.issubdtype(out_dtype, np.floating):
        out_dtype = np.float64
    dy64 = dy_arr.astype(np.float64, copy=False)
    y64 = y_arr.astype(np.float64, copy=False)
    dot = np.sum(dy64 * y64, axis=-1, keepdims=True)
    dx = y64 * (dy64 - dot)
    return dx.astype(out_dtype, copy=False)


@register_kernel(
    name="rmsnorm",
    domain="common",
    backend="numpy_ref",
    dtypes=("float32", "float64"),
    supports_backward=True,
    description="Root Mean Square Layer Normalization oracle along last axis.",
)
def rmsnorm_numpy_ref(
    x: np.ndarray,
    weight: np.ndarray,
    *,
    eps: float = 1e-6,
) -> np.ndarray:
    """Reference RMSNorm: ``y = (x / sqrt(mean(x^2, axis=-1) + eps)) * weight``."""
    x_arr = np.asarray(x)
    w_arr = np.asarray(weight)
    if x_arr.ndim < 1:
        raise ValueError("rmsnorm_numpy_ref expects x.ndim >= 1")
    if w_arr.ndim != 1 or w_arr.shape[0] != x_arr.shape[-1]:
        raise ValueError(f"Expected 1D weight of length {x_arr.shape[-1]}, got {w_arr.shape}")

    out_dtype = np.result_type(x_arr.dtype, w_arr.dtype)
    if not np.issubdtype(out_dtype, np.floating):
        out_dtype = np.float64
    x64 = x_arr.astype(np.float64, copy=False)
    w64 = w_arr.astype(np.float64, copy=False)
    inv_rms = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
    y = (x64 * inv_rms) * w64
    return y.astype(out_dtype, copy=False)


def rmsnorm_backward_numpy_ref(
    dy: np.ndarray,
    x: np.ndarray,
    weight: np.ndarray,
    *,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact analytical backward pass for RMSNorm returning ``(dx, dweight)``."""
    dy_arr = np.asarray(dy)
    x_arr = np.asarray(x)
    w_arr = np.asarray(weight)
    if dy_arr.shape != x_arr.shape:
        raise ValueError(f"Shape mismatch: dy {dy_arr.shape} != x {x_arr.shape}")
    if w_arr.ndim != 1 or w_arr.shape[0] != x_arr.shape[-1]:
        raise ValueError(f"Expected 1D weight of length {x_arr.shape[-1]}, got {w_arr.shape}")

    out_dtype = np.result_type(dy_arr.dtype, x_arr.dtype, w_arr.dtype)
    if not np.issubdtype(out_dtype, np.floating):
        out_dtype = np.float64

    n_cols = x_arr.shape[-1]
    dy64 = dy_arr.astype(np.float64, copy=False).reshape(-1, n_cols)
    x64 = x_arr.astype(np.float64, copy=False).reshape(-1, n_cols)
    w64 = w_arr.astype(np.float64, copy=False)

    inv_rms = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + float(eps))
    x_hat = x64 * inv_rms
    dweight = np.sum(dy64 * x_hat, axis=0)

    g = dy64 * w64[None, :]
    dot_gx = np.sum(g * x64, axis=-1, keepdims=True)
    dx = inv_rms * (g - (inv_rms * inv_rms / float(n_cols)) * x64 * dot_gx)
    return dx.reshape(x_arr.shape).astype(out_dtype, copy=False), dweight.astype(out_dtype, copy=False)


# ---------------------------------------------------------------------------
# Triton Fused Single-Pass Online Softmax & Fused RMSNorm + PyTorch Autograd
# ---------------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _online_softmax_fwd_kernel(
        x_ptr,
        y_ptr,
        stride_x_row,
        stride_y_row,
        n_cols,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """Tiled single-program-per-row Online Softmax handling arbitrary row widths."""
        row_idx = tl.program_id(0)
        x_row = x_ptr + row_idx * stride_x_row
        y_row = y_ptr + row_idx * stride_y_row

        m_i = -float("inf")
        d_i = 0.0
        for col_start in range(0, n_cols, BLOCK_N):
            offs = col_start + tl.arange(0, BLOCK_N)
            mask = offs < n_cols
            x_val = tl.load(x_row + offs, mask=mask, other=-float("inf")).to(tl.float32)
            tile_max = tl.max(x_val, axis=0)
            m_new = tl.maximum(m_i, tile_max)
            d_i = d_i * tl.exp(m_i - m_new) + tl.sum(
                tl.where(mask, tl.exp(x_val - m_new), 0.0), axis=0
            )
            m_i = m_new

        inv_d = 1.0 / d_i
        for col_start in range(0, n_cols, BLOCK_N):
            offs = col_start + tl.arange(0, BLOCK_N)
            mask = offs < n_cols
            x_val = tl.load(x_row + offs, mask=mask, other=-float("inf")).to(tl.float32)
            y_val = tl.exp(x_val - m_i) * inv_d
            tl.store(y_row + offs, y_val.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _online_softmax_bwd_kernel(
        dy_ptr,
        y_ptr,
        dx_ptr,
        stride_dy_row,
        stride_y_row,
        stride_dx_row,
        n_cols,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """Fused softmax backward: dx = y * (dy - sum(dy * y))."""
        row_idx = tl.program_id(0)
        dy_row = dy_ptr + row_idx * stride_dy_row
        y_row = y_ptr + row_idx * stride_y_row
        dx_row = dx_ptr + row_idx * stride_dx_row

        dot = 0.0
        for col_start in range(0, n_cols, BLOCK_N):
            offs = col_start + tl.arange(0, BLOCK_N)
            mask = offs < n_cols
            dy_val = tl.load(dy_row + offs, mask=mask, other=0.0).to(tl.float32)
            y_val = tl.load(y_row + offs, mask=mask, other=0.0).to(tl.float32)
            dot += tl.sum(dy_val * y_val, axis=0)

        for col_start in range(0, n_cols, BLOCK_N):
            offs = col_start + tl.arange(0, BLOCK_N)
            mask = offs < n_cols
            dy_val = tl.load(dy_row + offs, mask=mask, other=0.0).to(tl.float32)
            y_val = tl.load(y_row + offs, mask=mask, other=0.0).to(tl.float32)
            dx_val = y_val * (dy_val - dot)
            tl.store(dx_row + offs, dx_val.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_fwd_kernel(
        x_ptr,
        w_ptr,
        y_ptr,
        inv_rms_ptr,
        stride_x_row,
        stride_y_row,
        n_cols,
        eps,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """Fused RMSNorm forward storing per-row inv_rms for O(1) backward reuse."""
        row_idx = tl.program_id(0)
        x_row = x_ptr + row_idx * stride_x_row
        y_row = y_ptr + row_idx * stride_y_row

        sum_sq = 0.0
        for col_start in range(0, n_cols, BLOCK_N):
            offs = col_start + tl.arange(0, BLOCK_N)
            mask = offs < n_cols
            x_val = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            sum_sq += tl.sum(x_val * x_val, axis=0)

        inv_rms = 1.0 / tl.sqrt(sum_sq / n_cols + eps)
        tl.store(inv_rms_ptr + row_idx, inv_rms)

        for col_start in range(0, n_cols, BLOCK_N):
            offs = col_start + tl.arange(0, BLOCK_N)
            mask = offs < n_cols
            x_val = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            w_val = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            y_val = x_val * inv_rms * w_val
            tl.store(y_row + offs, y_val.to(y_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _rmsnorm_bwd_kernel(
        dy_ptr,
        x_ptr,
        w_ptr,
        inv_rms_ptr,
        dx_ptr,
        dw_ptr,
        stride_dy_row,
        stride_x_row,
        stride_dx_row,
        n_cols,
        BLOCK_N: tl.constexpr,
    ) -> None:
        """Fused RMSNorm backward computing dx and atomic-accumulated dweight."""
        row_idx = tl.program_id(0)
        dy_row = dy_ptr + row_idx * stride_dy_row
        x_row = x_ptr + row_idx * stride_x_row
        dx_row = dx_ptr + row_idx * stride_dx_row
        inv_rms = tl.load(inv_rms_ptr + row_idx).to(tl.float32)

        dot_gx = 0.0
        for col_start in range(0, n_cols, BLOCK_N):
            offs = col_start + tl.arange(0, BLOCK_N)
            mask = offs < n_cols
            dy_val = tl.load(dy_row + offs, mask=mask, other=0.0).to(tl.float32)
            x_val = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            w_val = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            dot_gx += tl.sum((dy_val * w_val) * x_val, axis=0)

        scale_corr = (inv_rms * inv_rms / n_cols) * dot_gx
        for col_start in range(0, n_cols, BLOCK_N):
            offs = col_start + tl.arange(0, BLOCK_N)
            mask = offs < n_cols
            dy_val = tl.load(dy_row + offs, mask=mask, other=0.0).to(tl.float32)
            x_val = tl.load(x_row + offs, mask=mask, other=0.0).to(tl.float32)
            w_val = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            dx_val = inv_rms * (dy_val * w_val - x_val * scale_corr)
            tl.store(dx_row + offs, dx_val.to(dx_ptr.dtype.element_ty), mask=mask)
            dw_contrib = dy_val * (x_val * inv_rms)
            tl.atomic_add(dw_ptr + offs, dw_contrib, mask=mask)

else:  # pragma: no cover - CPU-only environment
    _online_softmax_fwd_kernel = None
    _online_softmax_bwd_kernel = None
    _rmsnorm_fwd_kernel = None
    _rmsnorm_bwd_kernel = None


def _select_block_n(n_cols: int) -> int:
    block = 128
    while block < n_cols and block < 1024:
        block *= 2
    return block


if torch is not None:

    class _TritonOnlineSoftmaxFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any) -> Any:
            if triton is None or _online_softmax_fwd_kernel is None:
                raise RuntimeError("Triton is required for online_softmax_triton.")
            orig_shape = x.shape
            x2d = x.contiguous().view(-1, orig_shape[-1])
            rows, cols = x2d.shape
            y2d = torch.empty_like(x2d)
            block_n = _select_block_n(cols)
            _online_softmax_fwd_kernel[(rows,)](
                x2d,
                y2d,
                x2d.stride(0),
                y2d.stride(0),
                cols,
                BLOCK_N=block_n,
            )
            y = y2d.view(orig_shape)
            ctx.save_for_backward(y)
            return y

        @staticmethod
        def backward(ctx: Any, dy: Any) -> Any:
            (y,) = ctx.saved_tensors
            orig_shape = y.shape
            dy2d = dy.contiguous().view(-1, orig_shape[-1])
            y2d = y.contiguous().view(-1, orig_shape[-1])
            rows, cols = y2d.shape
            dx2d = torch.empty_like(y2d)
            block_n = _select_block_n(cols)
            _online_softmax_bwd_kernel[(rows,)](
                dy2d,
                y2d,
                dx2d,
                dy2d.stride(0),
                y2d.stride(0),
                dx2d.stride(0),
                cols,
                BLOCK_N=block_n,
            )
            return dx2d.view(orig_shape)

    class _TritonRMSNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: Any, weight: Any, eps: float) -> Any:
            if triton is None or _rmsnorm_fwd_kernel is None:
                raise RuntimeError("Triton is required for rmsnorm_triton.")
            orig_shape = x.shape
            x2d = x.contiguous().view(-1, orig_shape[-1])
            w = weight.contiguous()
            rows, cols = x2d.shape
            y2d = torch.empty_like(x2d)
            inv_rms = torch.empty((rows,), device=x.device, dtype=torch.float32)
            block_n = _select_block_n(cols)
            _rmsnorm_fwd_kernel[(rows,)](
                x2d,
                w,
                y2d,
                inv_rms,
                x2d.stride(0),
                y2d.stride(0),
                cols,
                float(eps),
                BLOCK_N=block_n,
            )
            ctx.save_for_backward(x2d, w, inv_rms)
            ctx.orig_shape = orig_shape
            return y2d.view(orig_shape)

        @staticmethod
        def backward(ctx: Any, dy: Any) -> tuple[Any, Any, None]:
            x2d, w, inv_rms = ctx.saved_tensors
            rows, cols = x2d.shape
            dy2d = dy.contiguous().view(-1, cols)
            dx2d = torch.empty_like(x2d)
            dw = torch.zeros((cols,), device=x2d.device, dtype=torch.float32)
            block_n = _select_block_n(cols)
            _rmsnorm_bwd_kernel[(rows,)](
                dy2d,
                x2d,
                w,
                inv_rms,
                dx2d,
                dw,
                dy2d.stride(0),
                x2d.stride(0),
                dx2d.stride(0),
                cols,
                BLOCK_N=block_n,
            )
            return dx2d.view(ctx.orig_shape), dw.to(w.dtype), None

else:  # pragma: no cover - CPU-only environment
    _TritonOnlineSoftmaxFn = None
    _TritonRMSNormFn = None


@register_kernel(
    name="online_softmax",
    domain="common",
    backend="triton",
    dtypes=("float16", "bfloat16", "float32"),
    supports_backward=True,
    description="Fused Triton Online Softmax with custom autograd backward.",
)
def online_softmax_triton(x: Any) -> Any:
    """Differentiable Triton fused Online Softmax on CUDA tensors."""
    if torch is None or triton is None or _TritonOnlineSoftmaxFn is None:
        raise RuntimeError("online_softmax_triton requires PyTorch and Triton with CUDA support.")
    if not x.is_cuda:
        raise ValueError("online_softmax_triton expects a CUDA tensor.")
    return _TritonOnlineSoftmaxFn.apply(x)


@register_kernel(
    name="rmsnorm",
    domain="common",
    backend="triton",
    dtypes=("float16", "bfloat16", "float32"),
    supports_backward=True,
    description="Fused Triton RMSNorm with custom autograd backward.",
)
def rmsnorm_triton(x: Any, weight: Any, *, eps: float = 1e-6) -> Any:
    """Differentiable Triton fused RMSNorm on CUDA tensors."""
    if torch is None or triton is None or _TritonRMSNormFn is None:
        raise RuntimeError("rmsnorm_triton requires PyTorch and Triton with CUDA support.")
    if not (x.is_cuda and weight.is_cuda):
        raise ValueError("rmsnorm_triton expects CUDA tensors.")
    return _TritonRMSNormFn.apply(x, weight, eps)


__all__ = [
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
]
