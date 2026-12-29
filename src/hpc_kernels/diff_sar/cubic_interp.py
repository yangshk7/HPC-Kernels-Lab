"""Fused C^1 Keys (Catmull-Rom, a=-0.5) 1D complex cubic interpolation: NumPy, analytical backward, Triton."""

from __future__ import annotations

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
class KeysCubicTrafficReport:
    """HBM traffic comparison between naive 8x gather PyTorch cubic interp and fused kernel."""

    na: int
    nr: int
    k: int
    dtype_bytes: int
    flops: float
    naive_hbm_bytes: float
    fused_hbm_bytes: float
    naive_intermediate_bytes: float
    hbm_traffic_reduction: float


def keys_cubic_flops(na: int, k: int) -> float:
    """FLOPs for Keys cubic 1D complex interpolation (~32 ops per valid (a, k) query)."""
    if na <= 0 or k <= 0:
        raise ValueError(f"Expected positive na and k, got {(na, k)}")
    # t = u - floor(u) [2], t2, t3 [2], w0..w3 [14], 2 * (4 mul + 3 add) [14] = 32 FLOPs
    return float(32 * na * k)


def keys_cubic_traffic_analysis(
    na: int,
    nr: int,
    k: int,
    *,
    dtype_bytes: int = 4,
) -> KeysCubicTrafficReport:
    """Compare HBM traffic of naive PyTorch gather-based Keys cubic vs a single fused kernel.

    Naive PyTorch gather-based interpolation materializes intermediate ``(Na, K)`` tensors in HBM:
      - ``i0`` (int64, 8B), ``t`` (4B), ``valid`` (1B), ``w0..w3`` (4 * dtype_bytes),
        and 8 gathered complex tap arrays ``4 taps * (re, im)`` (8 * dtype_bytes).
      Each intermediate is written once and read back once.

    Fused kernel computes ``i0, t, w0..w3`` in registers and gathers the 4 complex taps directly
    from L1/L2-cached ``(sig_re, sig_im)``, writing only ``(out_re, out_im)`` to HBM.
    """
    if min(na, nr, k, dtype_bytes) <= 0:
        raise ValueError(f"Expected positive dimensions and dtype_bytes, got {(na, nr, k, dtype_bytes)}")

    nk = float(na * k)
    base_io = float(dtype_bytes * (2 * na * nr + na * k + 2 * na * k))
    # Intermediate footprint per (a, k): i0(8) + t(dtype) + valid(1) + 4*w + 8*gather
    interm_per_elem = 8 + 1 + 13 * dtype_bytes
    naive_interm = interm_per_elem * nk
    naive_hbm = base_io + 2.0 * naive_interm
    fused_hbm = base_io

    return KeysCubicTrafficReport(
        na=na,
        nr=nr,
        k=k,
        dtype_bytes=dtype_bytes,
        flops=keys_cubic_flops(na, k),
        naive_hbm_bytes=naive_hbm,
        fused_hbm_bytes=fused_hbm,
        naive_intermediate_bytes=naive_interm,
        hbm_traffic_reduction=naive_hbm / fused_hbm,
    )


def keys_cubic_weights(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """C^1 Keys / Catmull-Rom cubic basis weights (a = -0.5) for fractional offset ``t in [0, 1)``."""
    t2 = t * t
    t3 = t2 * t
    w0 = -0.5 * t3 + 1.0 * t2 - 0.5 * t
    w1 = 1.5 * t3 - 2.5 * t2 + 1.0
    w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
    w3 = 0.5 * t3 - 0.5 * t2
    return w0, w1, w2, w3


def keys_cubic_weight_derivs(t: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact analytical derivatives ``dw0..dw3`` of Keys cubic basis weights w.r.t. ``t``."""
    t2 = t * t
    dw0 = -1.5 * t2 + 2.0 * t - 0.5
    dw1 = 4.5 * t2 - 5.0 * t
    dw2 = -4.5 * t2 + 4.0 * t + 0.5
    dw3 = 1.5 * t2 - 1.0 * t
    return dw0, dw1, dw2, dw3


def _validate_cubic_inputs(
    sig_re: np.ndarray,
    sig_im: np.ndarray,
    idx_f: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.dtype[Any]]:
    sr = np.asarray(sig_re)
    si = np.asarray(sig_im)
    ix = np.asarray(idx_f)
    if sr.ndim != 2 or si.ndim != 2 or ix.ndim != 2:
        raise ValueError(f"Expected 2D arrays (Na, Nr) and (Na, K), got {sr.shape}, {si.shape}, {ix.shape}")
    if sr.shape != si.shape:
        raise ValueError(f"sig_re {sr.shape} and sig_im {si.shape} must have identical shapes")
    if sr.shape[0] != ix.shape[0]:
        raise ValueError(f"Row count mismatch: sig Na={sr.shape[0]} != idx_f Na={ix.shape[0]}")
    out_dtype = np.result_type(sr.dtype, si.dtype, ix.dtype)
    if not np.issubdtype(out_dtype, np.floating):
        out_dtype = np.float64
    return sr, si, ix, out_dtype


@register_kernel(
    name="keys_cubic_interp",
    domain="diff_sar",
    backend="numpy_ref",
    dtypes=("float32", "float64"),
    supports_backward=True,
    description="C^1 Keys (Catmull-Rom, a=-0.5) 1D complex cubic interpolation along last axis.",
)
def keys_cubic_interp_numpy_ref(
    sig_re: np.ndarray,
    sig_im: np.ndarray,
    idx_f: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 1D C^1 Keys cubic complex interpolation of ``(sig_re, sig_im)`` at ``idx_f``.

    Args:
        sig_re: Real part of sampled 1D signals, shape ``(Na, Nr)``.
        sig_im: Imaginary part of sampled 1D signals, shape ``(Na, Nr)``.
        idx_f: Fractional sample coordinates along last axis, shape ``(Na, K)``.

    Returns:
        Tuple ``(out_re, out_im)`` each of shape ``(Na, K)``. Samples outside
        ``[1.0, Nr - 2.0)`` evaluate cleanly to ``0.0``.
    """
    sr, si, ix, out_dtype = _validate_cubic_inputs(sig_re, sig_im, idx_f)
    na, nr = sr.shape
    k = ix.shape[1]

    out_re = np.zeros((na, k), dtype=np.float64)
    out_im = np.zeros((na, k), dtype=np.float64)
    if nr < 4:
        return out_re.astype(out_dtype), out_im.astype(out_dtype)

    sr64 = sr.astype(np.float64, copy=False)
    si64 = si.astype(np.float64, copy=False)
    ix64 = ix.astype(np.float64, copy=False)

    valid = (ix64 >= 1.0) & (ix64 < float(nr - 2))
    va, vk = np.nonzero(valid)
    if va.size == 0:
        return out_re.astype(out_dtype), out_im.astype(out_dtype)

    u = ix64[va, vk]
    i0 = np.floor(u).astype(np.int64)
    t = u - i0
    w0, w1, w2, w3 = keys_cubic_weights(t)

    out_re[va, vk] = (
        w0 * sr64[va, i0 - 1]
        + w1 * sr64[va, i0]
        + w2 * sr64[va, i0 + 1]
        + w3 * sr64[va, i0 + 2]
    )
    out_im[va, vk] = (
        w0 * si64[va, i0 - 1]
        + w1 * si64[va, i0]
        + w2 * si64[va, i0 + 1]
        + w3 * si64[va, i0 + 2]
    )
    return out_re.astype(out_dtype, copy=False), out_im.astype(out_dtype, copy=False)


def keys_cubic_interp_backward_numpy_ref(
    grad_out_re: np.ndarray,
    grad_out_im: np.ndarray,
    sig_re: np.ndarray,
    sig_im: np.ndarray,
    idx_f: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact closed-form analytical backward w.r.t. ``(sig_re, sig_im, idx_f)``.

    Uses exact Keys cubic basis derivatives ``dw0..dw3`` for ``grad_idx_f`` and
    conflict-free scatter-add (``np.add.at``) for ``(grad_sig_re, grad_sig_im)``.
    """
    sr, si, ix, out_dtype = _validate_cubic_inputs(sig_re, sig_im, idx_f)
    go_re = np.asarray(grad_out_re)
    go_im = np.asarray(grad_out_im)
    if go_re.shape != ix.shape or go_im.shape != ix.shape:
        raise ValueError(
            f"Upstream gradient shapes {go_re.shape}, {go_im.shape} must match idx_f {ix.shape}"
        )

    na, nr = sr.shape
    grad_sig_re = np.zeros((na, nr), dtype=np.float64)
    grad_sig_im = np.zeros((na, nr), dtype=np.float64)
    grad_idx_f = np.zeros_like(ix, dtype=np.float64)
    if nr < 4:
        return (
            grad_sig_re.astype(out_dtype),
            grad_sig_im.astype(out_dtype),
            grad_idx_f.astype(out_dtype),
        )

    sr64 = sr.astype(np.float64, copy=False)
    si64 = si.astype(np.float64, copy=False)
    ix64 = ix.astype(np.float64, copy=False)
    gor64 = go_re.astype(np.float64, copy=False)
    goi64 = go_im.astype(np.float64, copy=False)

    valid = (ix64 >= 1.0) & (ix64 < float(nr - 2))
    va, vk = np.nonzero(valid)
    if va.size == 0:
        return (
            grad_sig_re.astype(out_dtype),
            grad_sig_im.astype(out_dtype),
            grad_idx_f.astype(out_dtype),
        )

    u = ix64[va, vk]
    i0 = np.floor(u).astype(np.int64)
    t = u - i0
    w0, w1, w2, w3 = keys_cubic_weights(t)
    dw0, dw1, dw2, dw3 = keys_cubic_weight_derivs(t)

    gor_v = gor64[va, vk]
    goi_v = goi64[va, vk]

    dy_re_du = (
        dw0 * sr64[va, i0 - 1]
        + dw1 * sr64[va, i0]
        + dw2 * sr64[va, i0 + 1]
        + dw3 * sr64[va, i0 + 2]
    )
    dy_im_du = (
        dw0 * si64[va, i0 - 1]
        + dw1 * si64[va, i0]
        + dw2 * si64[va, i0 + 1]
        + dw3 * si64[va, i0 + 2]
    )
    grad_idx_f[va, vk] = gor_v * dy_re_du + goi_v * dy_im_du

    for offset, w_tap in ((-1, w0), (0, w1), (1, w2), (2, w3)):
        np.add.at(grad_sig_re, (va, i0 + offset), gor_v * w_tap)
        np.add.at(grad_sig_im, (va, i0 + offset), goi_v * w_tap)

    return (
        grad_sig_re.astype(out_dtype, copy=False),
        grad_sig_im.astype(out_dtype, copy=False),
        grad_idx_f.astype(out_dtype, copy=False),
    )


# ---------------------------------------------------------------------------
# Triton Fused Forward + Backward Kernels & PyTorch Autograd Wrapper
# ---------------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _fused_keys_cubic_fwd_kernel(
        sig_re_ptr,
        sig_im_ptr,
        idx_ptr,
        out_re_ptr,
        out_im_ptr,
        stride_sig_a,
        stride_sig_r,
        stride_idx_a,
        stride_idx_k,
        stride_out_a,
        stride_out_k,
        nr,
        k_len,
        USE_FP64: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        """Fused C^1 Keys cubic complex interpolation (zero intermediate gather HBM buffers)."""
        pid_k = tl.program_id(0)
        pid_a = tl.program_id(1)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        in_k = offs_k < k_len

        acc_dtype = tl.float64 if USE_FP64 else tl.float32
        u = tl.load(idx_ptr + pid_a * stride_idx_a + offs_k * stride_idx_k, mask=in_k, other=-1.0).to(
            acc_dtype
        )
        valid = in_k & (u >= 1.0) & (u < (nr - 2))
        i0 = tl.where(valid, u.to(tl.int32), 1)
        t = tl.where(valid, u - i0.to(acc_dtype), 0.0)
        t2 = t * t
        t3 = t2 * t

        w0 = -0.5 * t3 + 1.0 * t2 - 0.5 * t
        w1 = 1.5 * t3 - 2.5 * t2 + 1.0
        w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
        w3 = 0.5 * t3 - 0.5 * t2

        re_row = sig_re_ptr + pid_a * stride_sig_a
        im_row = sig_im_ptr + pid_a * stride_sig_a

        r0 = tl.load(re_row + (i0 - 1) * stride_sig_r, mask=valid, other=0.0).to(acc_dtype)
        r1 = tl.load(re_row + i0 * stride_sig_r, mask=valid, other=0.0).to(acc_dtype)
        r2 = tl.load(re_row + (i0 + 1) * stride_sig_r, mask=valid, other=0.0).to(acc_dtype)
        r3 = tl.load(re_row + (i0 + 2) * stride_sig_r, mask=valid, other=0.0).to(acc_dtype)

        m0 = tl.load(im_row + (i0 - 1) * stride_sig_r, mask=valid, other=0.0).to(acc_dtype)
        m1 = tl.load(im_row + i0 * stride_sig_r, mask=valid, other=0.0).to(acc_dtype)
        m2 = tl.load(im_row + (i0 + 1) * stride_sig_r, mask=valid, other=0.0).to(acc_dtype)
        m3 = tl.load(im_row + (i0 + 2) * stride_sig_r, mask=valid, other=0.0).to(acc_dtype)

        out_re = tl.where(valid, w0 * r0 + w1 * r1 + w2 * r2 + w3 * r3, 0.0)
        out_im = tl.where(valid, w0 * m0 + w1 * m1 + w2 * m2 + w3 * m3, 0.0)

        out_offs = pid_a * stride_out_a + offs_k * stride_out_k
        tl.store(out_re_ptr + out_offs, out_re.to(out_re_ptr.dtype.element_ty), mask=in_k)
        tl.store(out_im_ptr + out_offs, out_im.to(out_im_ptr.dtype.element_ty), mask=in_k)

    @triton.jit
    def _fused_keys_cubic_bwd_kernel(
        go_re_ptr,
        go_im_ptr,
        sig_re_ptr,
        sig_im_ptr,
        idx_ptr,
        gs_re_ptr,
        gs_im_ptr,
        gidx_ptr,
        stride_sig_a,
        stride_sig_r,
        stride_idx_a,
        stride_idx_k,
        stride_go_a,
        stride_go_k,
        nr,
        k_len,
        USE_FP64: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ) -> None:
        """Fused analytical backward computing grad_idx_f directly and scatter-adding grad_sig."""
        pid_k = tl.program_id(0)
        pid_a = tl.program_id(1)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        in_k = offs_k < k_len

        acc_dtype = tl.float64 if USE_FP64 else tl.float32
        u = tl.load(idx_ptr + pid_a * stride_idx_a + offs_k * stride_idx_k, mask=in_k, other=-1.0).to(
            acc_dtype
        )
        valid = in_k & (u >= 1.0) & (u < (nr - 2))
        i0 = tl.where(valid, u.to(tl.int32), 1)
        t = tl.where(valid, u - i0.to(acc_dtype), 0.0)
        t2 = t * t
        t3 = t2 * t

        w0 = -0.5 * t3 + 1.0 * t2 - 0.5 * t
        w1 = 1.5 * t3 - 2.5 * t2 + 1.0
        w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
        w3 = 0.5 * t3 - 0.5 * t2

        dw0 = -1.5 * t2 + 2.0 * t - 0.5
        dw1 = 4.5 * t2 - 5.0 * t
        dw2 = -4.5 * t2 + 4.0 * t + 0.5
        dw3 = 1.5 * t2 - 1.0 * t

        go_offs = pid_a * stride_go_a + offs_k * stride_go_k
        gor = tl.load(go_re_ptr + go_offs, mask=valid, other=0.0).to(acc_dtype)
        goi = tl.load(go_im_ptr + go_offs, mask=valid, other=0.0).to(acc_dtype)

        re_row = sig_re_ptr + pid_a * stride_sig_a
        im_row = sig_im_ptr + pid_a * stride_sig_a

        r0 = tl.load(re_row + (i0 - 1) * stride_sig_r, mask=valid, other=0.0).to(acc_dtype)
        r1 = tl.load(re_row + i0 * stride_sig_r, mask=valid, other=0.0).to(acc_dtype)
        r2 = tl.load(re_row + (i0 + 1) * stride_sig_r, mask=valid, other=0.0).to(acc_dtype)
        r3 = tl.load(re_row + (i0 + 2) * stride_sig_r, mask=valid, other=0.0).to(acc_dtype)

        m0 = tl.load(im_row + (i0 - 1) * stride_sig_r, mask=valid, other=0.0).to(acc_dtype)
        m1 = tl.load(im_row + i0 * stride_sig_r, mask=valid, other=0.0).to(acc_dtype)
        m2 = tl.load(im_row + (i0 + 1) * stride_sig_r, mask=valid, other=0.0).to(acc_dtype)
        m3 = tl.load(im_row + (i0 + 2) * stride_sig_r, mask=valid, other=0.0).to(acc_dtype)

        dy_re_du = dw0 * r0 + dw1 * r1 + dw2 * r2 + dw3 * r3
        dy_im_du = dw0 * m0 + dw1 * m1 + dw2 * m2 + dw3 * m3
        gidx = tl.where(valid, gor * dy_re_du + goi * dy_im_du, 0.0)
        tl.store(
            gidx_ptr + pid_a * stride_idx_a + offs_k * stride_idx_k,
            gidx.to(gidx_ptr.dtype.element_ty),
            mask=in_k,
        )

        gs_re_row = gs_re_ptr + pid_a * stride_sig_a
        gs_im_row = gs_im_ptr + pid_a * stride_sig_a

        tl.atomic_add(gs_re_row + (i0 - 1) * stride_sig_r, gor * w0, mask=valid)
        tl.atomic_add(gs_re_row + i0 * stride_sig_r, gor * w1, mask=valid)
        tl.atomic_add(gs_re_row + (i0 + 1) * stride_sig_r, gor * w2, mask=valid)
        tl.atomic_add(gs_re_row + (i0 + 2) * stride_sig_r, gor * w3, mask=valid)

        tl.atomic_add(gs_im_row + (i0 - 1) * stride_sig_r, goi * w0, mask=valid)
        tl.atomic_add(gs_im_row + i0 * stride_sig_r, goi * w1, mask=valid)
        tl.atomic_add(gs_im_row + (i0 + 1) * stride_sig_r, goi * w2, mask=valid)
        tl.atomic_add(gs_im_row + (i0 + 2) * stride_sig_r, goi * w3, mask=valid)

else:  # pragma: no cover - CPU-only environment
    _fused_keys_cubic_fwd_kernel = None
    _fused_keys_cubic_bwd_kernel = None


if torch is not None:

    class FusedKeysCubicFunction(torch.autograd.Function):
        """PyTorch custom autograd operator backed by fused Triton Keys cubic kernels."""

        @staticmethod
        def forward(ctx: Any, sig_re: Any, sig_im: Any, idx_f: Any) -> tuple[Any, Any]:
            if triton is None or _fused_keys_cubic_fwd_kernel is None:
                raise RuntimeError("FusedKeysCubicFunction requires PyTorch and Triton with CUDA.")
            sr = sig_re.contiguous()
            si = sig_im.contiguous()
            ix = idx_f.contiguous()
            na, nr = sr.shape
            k_len = ix.shape[1]
            out_re = torch.empty((na, k_len), device=sr.device, dtype=sr.dtype)
            out_im = torch.empty((na, k_len), device=si.device, dtype=si.dtype)

            use_fp64 = sr.dtype == torch.float64
            block_k = 256
            grid = (triton.cdiv(k_len, block_k), na)
            _fused_keys_cubic_fwd_kernel[grid](
                sr,
                si,
                ix,
                out_re,
                out_im,
                sr.stride(0),
                sr.stride(1),
                ix.stride(0),
                ix.stride(1),
                out_re.stride(0),
                out_re.stride(1),
                nr,
                k_len,
                USE_FP64=use_fp64,
                BLOCK_K=block_k,
            )
            ctx.save_for_backward(sr, si, ix)
            return out_re, out_im

        @staticmethod
        def backward(ctx: Any, grad_out_re: Any, grad_out_im: Any) -> tuple[Any, Any, Any]:
            sr, si, ix = ctx.saved_tensors
            na, nr = sr.shape
            k_len = ix.shape[1]

            gor = (
                torch.zeros((na, k_len), device=sr.device, dtype=sr.dtype)
                if grad_out_re is None
                else grad_out_re.contiguous()
            )
            goi = (
                torch.zeros((na, k_len), device=si.device, dtype=si.dtype)
                if grad_out_im is None
                else grad_out_im.contiguous()
            )

            use_fp64 = sr.dtype == torch.float64
            acc_torch_dtype = torch.float64 if use_fp64 else torch.float32
            gs_re = torch.zeros((na, nr), device=sr.device, dtype=acc_torch_dtype)
            gs_im = torch.zeros((na, nr), device=si.device, dtype=acc_torch_dtype)
            gidx = torch.empty_like(ix)

            block_k = 256
            grid = (triton.cdiv(k_len, block_k), na)
            _fused_keys_cubic_bwd_kernel[grid](
                gor,
                goi,
                sr,
                si,
                ix,
                gs_re,
                gs_im,
                gidx,
                sr.stride(0),
                sr.stride(1),
                ix.stride(0),
                ix.stride(1),
                gor.stride(0),
                gor.stride(1),
                nr,
                k_len,
                USE_FP64=use_fp64,
                BLOCK_K=block_k,
            )
            return gs_re.to(sr.dtype), gs_im.to(si.dtype), gidx

else:  # pragma: no cover - CPU-only environment
    FusedKeysCubicFunction = None


@register_kernel(
    name="keys_cubic_interp",
    domain="diff_sar",
    backend="triton",
    dtypes=("float32", "float64"),
    supports_backward=True,
    description="Differentiable Triton fused C^1 Keys cubic complex interpolation kernel.",
)
def keys_cubic_interp_triton(sig_re: Any, sig_im: Any, idx_f: Any) -> tuple[Any, Any]:
    """Differentiable Triton fused Keys cubic complex interpolation on CUDA tensors."""
    if torch is None or triton is None or FusedKeysCubicFunction is None:
        raise RuntimeError("keys_cubic_interp_triton requires PyTorch and Triton with CUDA support.")
    if not (sig_re.is_cuda and sig_im.is_cuda and idx_f.is_cuda):
        raise ValueError("keys_cubic_interp_triton expects CUDA tensors.")
    if sig_re.ndim != 2 or sig_im.ndim != 2 or idx_f.ndim != 2:
        raise ValueError("Expected 2D tensors (Na, Nr) and (Na, K).")
    if sig_re.shape != sig_im.shape or sig_re.shape[0] != idx_f.shape[0]:
        raise ValueError(f"Incompatible shapes: {tuple(sig_re.shape)}, {tuple(idx_f.shape)}")
    return FusedKeysCubicFunction.apply(sig_re, sig_im, idx_f)


__all__ = [
    "FusedKeysCubicFunction",
    "KeysCubicTrafficReport",
    "keys_cubic_flops",
    "keys_cubic_interp_backward_numpy_ref",
    "keys_cubic_interp_numpy_ref",
    "keys_cubic_interp_triton",
    "keys_cubic_traffic_analysis",
    "keys_cubic_weight_derivs",
    "keys_cubic_weights",
]
