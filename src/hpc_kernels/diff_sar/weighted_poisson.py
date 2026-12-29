"""Desensitized Generic 2D Weighted Laplacian Stencil & Masked Neumann DCT-PCG Poisson Solver.

General-purpose scientific computing PDE primitive for 2D elliptic reconstruction, optical flow,
and weighted gradient integration across arbitrary masked cavities (100% standalone, zero
domain-private dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.fft import dctn, idctn
from scipy.sparse.linalg import LinearOperator, cg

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
class WeightedLaplacianRooflineReport:
    """Analytical HBM traffic & Roofline comparison for Halo-Tiled vs Naive 2D 5-Point Stencil."""

    nx: int
    ny: int
    n_iters: int
    hardware: str
    flops_per_iter: float
    naive_hbm_bytes_per_iter: float
    halo_tiled_hbm_bytes_per_iter: float
    hbm_traffic_reduction: float
    tiled_ai: float
    tiled_min_ms_per_iter: float
    regime: str


def weighted_laplacian_flops(nx: int, ny: int) -> float:
    """FLOPs per 2D 5-point weighted Laplacian matvec (~12 FLOPs/pixel: 4 diffs, 4 muls, 3 adds, 1 diag)."""
    if nx <= 1 or ny <= 1:
        raise ValueError(f"Expected nx, ny > 1, got {(nx, ny)}")
    return float(12 * nx * ny)


def weighted_laplacian_traffic_analysis(
    nx: int,
    ny: int,
    *,
    n_iters: int = 50,
    tile_xy: int = 16,
    dtype_bytes: int = 4,
    hardware: str = "H100_PCIE",
) -> WeightedLaplacianRooflineReport:
    """Compare naive uncached 5-point gather vs SMEM (tile+2)x(tile+2) halo-tiled weighted Laplacian."""
    hw = HARDWARE_PRESETS[hardware]
    fl = weighted_laplacian_flops(nx, ny)
    n_pix = nx * ny
    # Naive per-thread gather reads 5 values of u + 4 edge weights + 1 diag + writes 1 out = 11 loads/stores.
    naive_bytes = float(11 * n_pix * dtype_bytes)
    # Halo-tiled SMEM loads u once per tile (+ halo overhead ((T+2)/T)^2), wx once, wy once, diag once, writes out once.
    halo_factor = ((tile_xy + 2) / tile_xy) ** 2
    tiled_bytes = float((halo_factor + 4.0) * n_pix * dtype_bytes)

    bw_ms = (tiled_bytes / (hw.hbm_bandwidth_gbs * 1e9)) * 1e3
    cmp_ms = (fl / (hw.peak_fp32_tflops * 1e12)) * 1e3
    return WeightedLaplacianRooflineReport(
        nx=nx,
        ny=ny,
        n_iters=n_iters,
        hardware=hw.name,
        flops_per_iter=fl,
        naive_hbm_bytes_per_iter=naive_bytes,
        halo_tiled_hbm_bytes_per_iter=tiled_bytes,
        hbm_traffic_reduction=naive_bytes / tiled_bytes,
        tiled_ai=fl / tiled_bytes,
        tiled_min_ms_per_iter=max(bw_ms, cmp_ms),
        regime="memory-bound" if bw_ms > cmp_ms else "compute-bound",
    )


@register_kernel(
    name="weighted_laplacian_2d",
    domain="diff_sar",
    backend="numpy_ref",
    dtypes=("float32", "float64"),
    supports_backward=True,
    description="Self-adjoint 2D 5-point weighted discrete Neumann Laplacian stencil oracle.",
)
def weighted_laplacian_2d_numpy_ref(
    u: np.ndarray,
    wx: np.ndarray,
    wy: np.ndarray,
    *,
    diag_pin: np.ndarray | None = None,
) -> np.ndarray:
    """Apply symmetric positive semi-definite 2D weighted Laplacian ``(A u)[i,j] + diag_pin * u``.

    Args:
        u: Scalar field ``(Nx, Ny)``.
        wx: Vertical edge weights ``(Nx-1, Ny)`` (>= 0).
        wy: Horizontal edge weights ``(Nx, Ny-1)`` (>= 0).
        diag_pin: Optional nonnegative pixel diagonal pinning weights ``(Nx, Ny)``.
    """
    u64 = np.asarray(u, dtype=np.float64)
    wx64 = np.asarray(wx, dtype=np.float64)
    wy64 = np.asarray(wy, dtype=np.float64)
    nx, ny = u64.shape
    if wx64.shape != (nx - 1, ny) or wy64.shape != (nx, ny - 1):
        raise ValueError(f"Expected wx {(nx - 1, ny)}, wy {(nx, ny - 1)}, got {wx64.shape}, {wy64.shape}")

    dux = wx64 * (u64[1:, :] - u64[:-1, :])
    duy = wy64 * (u64[:, 1:] - u64[:, :-1])
    out = np.zeros((nx, ny), dtype=np.float64)
    out[:-1, :] -= dux
    out[1:, :] += dux
    out[:, :-1] -= duy
    out[:, 1:] += duy
    if diag_pin is not None:
        out = out + np.asarray(diag_pin, dtype=np.float64) * u64
    return out.astype(u.dtype, copy=False)


def dct_neumann_poisson_numpy_ref(rhs: np.ndarray) -> np.ndarray:
    """Exact O(N log N) Type-II DCT inverse of uniform 2D discrete Neumann Laplacian (zero-mean gauge)."""
    r = np.asarray(rhs, dtype=np.float64)
    nx, ny = r.shape
    ix = np.arange(nx, dtype=np.float64)[:, None]
    iy = np.arange(ny, dtype=np.float64)[None, :]
    eig = (2.0 - 2.0 * np.cos(np.pi * ix / nx)) + (2.0 - 2.0 * np.cos(np.pi * iy / ny))
    r_hat = dctn(r, type=2, norm="ortho")
    u_hat = np.zeros_like(r_hat)
    nz = eig > 1e-12
    u_hat[nz] = r_hat[nz] / eig[nz]
    u = idctn(u_hat, type=2, norm="ortho")
    return u - float(np.mean(u))


@register_kernel(
    name="masked_poisson_pcg",
    domain="diff_sar",
    backend="numpy_ref",
    dtypes=("float64",),
    supports_backward=False,
    description="SPD DCT-preconditioned Conjugate Gradient solver for masked 2D weighted Neumann Poisson PDEs.",
)
def solve_weighted_poisson_pcg_numpy_ref(
    gx: np.ndarray,
    gy: np.ndarray,
    wx: np.ndarray,
    wy: np.ndarray,
    *,
    pin_val: np.ndarray | None = None,
    pin_weight: np.ndarray | None = None,
    hole_stiffness: float = 1e-2,
    maxiter: int = 120,
    tol: float = 1e-6,
) -> tuple[np.ndarray, int]:
    """Solve ``min_u sum w_e (grad_e u - g_e)^2 + sum w_pin (u - u_pin)^2`` via SPD DCT-PCG."""
    nx, ny = gx.shape[0] + 1, gx.shape[1]
    if gy.shape != (nx, ny - 1):
        raise ValueError(f"Expected gx {(nx - 1, ny)} and gy {(nx, ny - 1)}, got {gx.shape} and {gy.shape}")

    wx_obs = np.maximum(np.asarray(wx, dtype=np.float64), 0.0)
    wy_obs = np.maximum(np.asarray(wy, dtype=np.float64), 0.0)
    wx_eff = np.where(wx_obs > 1e-8, wx_obs, float(hole_stiffness))
    wy_eff = np.where(wy_obs > 1e-8, wy_obs, float(hole_stiffness))

    rhs = np.zeros((nx, ny), dtype=np.float64)
    w_gx = wx_obs * np.asarray(gx, dtype=np.float64)
    w_gy = wy_obs * np.asarray(gy, dtype=np.float64)
    rhs[:-1, :] -= w_gx
    rhs[1:, :] += w_gx
    rhs[:, :-1] -= w_gy
    rhs[:, 1:] += w_gy

    if pin_val is not None and pin_weight is not None:
        diag_pin = np.maximum(np.asarray(pin_weight, dtype=np.float64), 0.0) + 1e-8
        rhs = rhs + diag_pin * np.asarray(pin_val, dtype=np.float64)
    else:
        diag_pin = np.full((nx, ny), 1e-8, dtype=np.float64)

    dc_diag = max(float(np.mean(diag_pin)), 1e-6)
    n_tot = nx * ny

    def matvec(v: np.ndarray) -> np.ndarray:
        return weighted_laplacian_2d_numpy_ref(v.reshape(nx, ny), wx_eff, wy_eff, diag_pin=diag_pin).ravel()

    def precond(v: np.ndarray) -> np.ndarray:
        arr = v.reshape(nx, ny)
        mv = float(np.mean(arr))
        return (dct_neumann_poisson_numpy_ref(arr - mv) + mv / dc_diag).ravel()

    op_a = LinearOperator((n_tot, n_tot), matvec=matvec, dtype=np.float64)
    op_m = LinearOperator((n_tot, n_tot), matvec=precond, dtype=np.float64)
    sol, info = cg(op_a, rhs.ravel(), M=op_m, rtol=tol, maxiter=maxiter)
    return sol.reshape(nx, ny), int(info)


if triton is not None and tl is not None:  # pragma: no cover - GPU execution path

    @triton.jit
    def _weighted_laplacian_2d_kernel(
        u_ptr,
        wx_ptr,
        wy_ptr,
        diag_ptr,
        out_ptr,
        nx,
        ny,
        has_diag: tl.constexpr,
        BLOCK_X: tl.constexpr,
        BLOCK_Y: tl.constexpr,
    ) -> None:
        pid_x = tl.program_id(0)
        pid_y = tl.program_id(1)
        ix = pid_x * BLOCK_X + tl.arange(0, BLOCK_X)[:, None]
        iy = pid_y * BLOCK_Y + tl.arange(0, BLOCK_Y)[None, :]
        in_b = (ix < nx) & (iy < ny)

        u_c = tl.load(u_ptr + ix * ny + iy, mask=in_b, other=0.0).to(tl.float32)
        acc = tl.zeros((BLOCK_X, BLOCK_Y), dtype=tl.float32)

        # North edge (ix - 1, iy)
        m_n = in_b & (ix > 0)
        u_n = tl.load(u_ptr + (ix - 1) * ny + iy, mask=m_n, other=0.0).to(tl.float32)
        w_n = tl.load(wx_ptr + (ix - 1) * ny + iy, mask=m_n, other=0.0).to(tl.float32)
        acc += tl.where(m_n, w_n * (u_c - u_n), 0.0)

        # South edge (ix + 1, iy)
        m_s = in_b & (ix < nx - 1)
        u_s = tl.load(u_ptr + (ix + 1) * ny + iy, mask=m_s, other=0.0).to(tl.float32)
        w_s = tl.load(wx_ptr + ix * ny + iy, mask=m_s, other=0.0).to(tl.float32)
        acc += tl.where(m_s, w_s * (u_c - u_s), 0.0)

        # West edge (ix, iy - 1)
        m_w = in_b & (iy > 0)
        u_w = tl.load(u_ptr + ix * ny + (iy - 1), mask=m_w, other=0.0).to(tl.float32)
        w_w = tl.load(wy_ptr + ix * (ny - 1) + (iy - 1), mask=m_w, other=0.0).to(tl.float32)
        acc += tl.where(m_w, w_w * (u_c - u_w), 0.0)

        # East edge (ix, iy + 1)
        m_e = in_b & (iy < ny - 1)
        u_e = tl.load(u_ptr + ix * ny + (iy + 1), mask=m_e, other=0.0).to(tl.float32)
        w_e = tl.load(wy_ptr + ix * (ny - 1) + iy, mask=m_e, other=0.0).to(tl.float32)
        acc += tl.where(m_e, w_e * (u_c - u_e), 0.0)

        if has_diag:
            d_c = tl.load(diag_ptr + ix * ny + iy, mask=in_b, other=0.0).to(tl.float32)
            acc += d_c * u_c

        tl.store(out_ptr + ix * ny + iy, acc, mask=in_b)


@register_kernel(
    name="weighted_laplacian_2d",
    domain="diff_sar",
    backend="triton",
    dtypes=("float32",),
    supports_backward=True,
    description="2D tiled Triton weighted discrete Neumann Laplacian stencil kernel.",
)
def weighted_laplacian_2d_triton(
    u: Any,
    wx: Any,
    wy: Any,
    *,
    diag_pin: Any | None = None,
) -> Any:
    """Launch 2D tiled Triton weighted Laplacian stencil kernel on CUDA tensors."""
    if torch is None or triton is None:
        raise RuntimeError("weighted_laplacian_2d_triton requires PyTorch and Triton with a CUDA device.")
    if not (u.is_cuda and wx.is_cuda and wy.is_cuda):
        raise ValueError("weighted_laplacian_2d_triton expects CUDA tensors.")
    u_c = u.contiguous()
    wx_c = wx.contiguous()
    wy_c = wy.contiguous()
    nx, ny = u_c.shape
    out = torch.empty_like(u_c)
    has_diag = diag_pin is not None
    diag_c = diag_pin.contiguous() if has_diag else u_c
    grid = (triton.cdiv(nx, 16), triton.cdiv(ny, 16))
    _weighted_laplacian_2d_kernel[grid](
        u_c, wx_c, wy_c, diag_c, out, nx, ny, has_diag=has_diag, BLOCK_X=16, BLOCK_Y=16
    )
    return out
