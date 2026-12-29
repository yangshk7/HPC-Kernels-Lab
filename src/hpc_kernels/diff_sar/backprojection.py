"""Differentiable time-domain complex Backprojection (BP): NumPy oracle, exact backward, Roofline & Triton."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from hpc_kernels.core.roofline import HARDWARE_PRESETS, HardwareSpec
from hpc_kernels.core.spec import register_kernel
from hpc_kernels.diff_sar.cubic_interp import keys_cubic_weight_derivs, keys_cubic_weights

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

SPEED_OF_LIGHT_MPS = 299_792_458.0


@dataclass(frozen=True)
class BackprojectionTrafficReport:
    """Analytical HBM traffic & Roofline shift: naive gather-based BP vs register-fused BP."""

    na: int
    nr: int
    k: int
    dtype_bytes: int
    block_k: int
    hardware: str
    flops: float
    naive_hbm_bytes: float
    naive_peak_intermediate_bytes: float
    fused_compulsory_hbm_bytes: float
    fused_streaming_hbm_bytes: float
    compulsory_hbm_reduction: float
    streaming_hbm_reduction: float
    echo_bytes: float
    echo_fits_h100_l2: bool
    naive_ai: float
    fused_compulsory_ai: float
    fused_streaming_ai: float
    naive_regime: str
    fused_compulsory_regime: str


def two_way_wavenumber(carrier_freq_hz: float, c_mps: float = SPEED_OF_LIGHT_MPS) -> float:
    """Return two-way carrier wavenumber ``k = 4 * pi * f_c / c`` (rad/m)."""
    if carrier_freq_hz <= 0.0 or c_mps <= 0.0:
        raise ValueError("carrier_freq_hz and c_mps must be positive.")
    return float(4.0 * math.pi * carrier_freq_hz / c_mps)


def backprojection_flops(na: int, k: int) -> float:
    """Operation count per ``(a, k)`` pulse-pixel pair (~61 FLOPs including range, cubic, trig, MAC)."""
    if na <= 0 or k <= 0:
        raise ValueError(f"Expected positive na and k, got {(na, k)}")
    # Range diff+norm+sqrt (9) + index/frac (3) + Keys weights (18) + 4-tap complex dot (14)
    # + phase mul + sin/cos + complex MAC (17) = 61 FLOPs per (a, k) pair
    return float(61 * na * k)


def backprojection_traffic_analysis(
    na: int,
    nr: int,
    k: int,
    *,
    dtype_bytes: int = 4,
    block_k: int = 128,
    hardware: HardwareSpec | str = "H100_PCIE",
) -> BackprojectionTrafficReport:
    """Compute exact HBM traffic & Roofline regime shift from naive gather-BP to fused BP.

    Naive PyTorch gather-based BP materializes ``(Na, K)`` intermediate arrays in HBM:
      - ``R``, ``u``, ``t`` (3 * dtype_bytes), ``i0`` (int64 = 8B), ``valid`` (1B),
        ``w0..w3`` (4 * dtype_bytes), 8 gathered complex echo taps (8 * dtype_bytes),
        interpolated ``(e_re, e_im)`` (2 * dtype_bytes), ``(cos, sin)`` (2 * dtype_bytes),
        and rotated ``(z_re, z_im)`` (2 * dtype_bytes).
      For FP32 this totals 93 bytes written + 93 bytes read = 186 bytes per ``(a, k)`` pair!

    Register-fused BP holds ``(gx, gy, gz, acc_re, acc_im)`` in registers across the entire
    aperture loop and writes ZERO ``(Na, K)`` tensors to HBM:
      - Compulsory HBM I/O (echo resident in H100 50 MB L2 cache):
        ``dtype_bytes * (2*Na*Nr + 3*Na + 5*K)``
      - Conservative L2-miss streaming upper bound (per ``block_k`` pixel tile re-reading
        ``apc_pos`` and ``echo``): ``dtype_bytes * (5*K + ceil(K/block_k) * (2*Na*Nr + 3*Na))``
    """
    if min(na, nr, k, dtype_bytes, block_k) <= 0:
        raise ValueError("All dimensions, dtype_bytes, and block_k must be positive.")

    hw = HARDWARE_PRESETS[hardware] if isinstance(hardware, str) else hardware
    flops = backprojection_flops(na, k)
    nk = float(na * k)

    echo_bytes = float(dtype_bytes * 2 * na * nr)
    apc_bytes = float(dtype_bytes * 3 * na)
    grid_slc_bytes = float(dtype_bytes * 5 * k)
    compulsory_io = echo_bytes + apc_bytes + grid_slc_bytes

    interm_bytes_per_pair = 8 + 1 + 21 * dtype_bytes  # 93 B for FP32
    naive_peak_interm = interm_bytes_per_pair * nk
    naive_hbm = compulsory_io + 2.0 * naive_peak_interm

    num_k_tiles = math.ceil(k / block_k)
    fused_streaming = grid_slc_bytes + num_k_tiles * (echo_bytes + apc_bytes)

    naive_ai = flops / naive_hbm
    fused_comp_ai = flops / compulsory_io
    fused_stream_ai = flops / fused_streaming
    ridge_fp32 = hw.ridge_point_fp32

    return BackprojectionTrafficReport(
        na=na,
        nr=nr,
        k=k,
        dtype_bytes=dtype_bytes,
        block_k=block_k,
        hardware=hw.name,
        flops=flops,
        naive_hbm_bytes=naive_hbm,
        naive_peak_intermediate_bytes=naive_peak_interm,
        fused_compulsory_hbm_bytes=compulsory_io,
        fused_streaming_hbm_bytes=fused_streaming,
        compulsory_hbm_reduction=naive_hbm / compulsory_io,
        streaming_hbm_reduction=naive_hbm / fused_streaming,
        echo_bytes=echo_bytes,
        echo_fits_h100_l2=(echo_bytes <= 50.0 * 1024.0 * 1024.0),
        naive_ai=naive_ai,
        fused_compulsory_ai=fused_comp_ai,
        fused_streaming_ai=fused_stream_ai,
        naive_regime="memory-bound" if naive_ai < ridge_fp32 else "compute-bound",
        fused_compulsory_regime="memory-bound" if fused_comp_ai < ridge_fp32 else "compute-bound",
    )


def synthesize_point_target_echo(
    apc_pos: np.ndarray,
    targets_xyz: np.ndarray,
    reflectivities: np.ndarray,
    *,
    r0: float,
    dr: float,
    nr: int,
    wavenumber: float,
    range_res: float | None = None,
    dtype: np.dtype[Any] | type[Any] = np.float64,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate clean synthetic range-compressed complex echo for artificial point targets."""
    apc = np.asarray(apc_pos, dtype=np.float64)
    tgt = np.asarray(targets_xyz, dtype=np.float64)
    refl = np.asarray(reflectivities, dtype=np.complex128)
    if apc.ndim != 2 or apc.shape[1] != 3:
        raise ValueError(f"apc_pos must have shape (Na, 3), got {apc.shape}")
    if tgt.ndim != 2 or tgt.shape[1] != 3:
        raise ValueError(f"targets_xyz must have shape (Nt, 3), got {tgt.shape}")
    if refl.ndim != 1 or refl.shape[0] != tgt.shape[0]:
        raise ValueError(f"reflectivities must have shape ({tgt.shape[0]},), got {refl.shape}")
    if dr <= 0.0 or nr < 4:
        raise ValueError(f"Expected dr > 0 and nr >= 4, got dr={dr}, nr={nr}")

    res = float(2.0 * dr) if range_res is None else float(range_res)
    na = apc.shape[0]
    r_axis = float(r0) + np.arange(nr, dtype=np.float64) * float(dr)
    echo = np.zeros((na, nr), dtype=np.complex128)

    for idx in range(tgt.shape[0]):
        diff = apc - tgt[idx : idx + 1, :]
        rng = np.sqrt(np.sum(diff * diff, axis=1, keepdims=True))  # (Na, 1)
        envelope = np.sinc((r_axis[None, :] - rng) / res)
        phase = np.exp(-1j * float(wavenumber) * rng)
        echo += refl[idx] * envelope * phase

    out_dtype = np.dtype(dtype)
    return echo.real.astype(out_dtype, copy=False), echo.imag.astype(out_dtype, copy=False)


def _validate_bp_inputs(
    echo_re: np.ndarray,
    echo_im: np.ndarray,
    apc_pos: np.ndarray,
    grid_xyz: np.ndarray,
    dr: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.dtype[Any]]:
    er = np.asarray(echo_re)
    ei = np.asarray(echo_im)
    apc = np.asarray(apc_pos)
    grid = np.asarray(grid_xyz)
    if er.ndim != 2 or ei.ndim != 2 or er.shape != ei.shape:
        raise ValueError(f"echo_re {er.shape} and echo_im {ei.shape} must be matching 2D (Na, Nr)")
    if apc.ndim != 2 or apc.shape != (er.shape[0], 3):
        raise ValueError(f"apc_pos must have shape ({er.shape[0]}, 3), got {apc.shape}")
    if grid.ndim != 2 or grid.shape[1] != 3:
        raise ValueError(f"grid_xyz must have shape (K, 3), got {grid.shape}")
    if dr <= 0.0:
        raise ValueError(f"dr must be positive, got {dr}")

    out_dtype = np.result_type(er.dtype, ei.dtype, apc.dtype, grid.dtype)
    if not np.issubdtype(out_dtype, np.floating):
        out_dtype = np.float64
    return er, ei, apc, grid, out_dtype


@register_kernel(
    name="backprojection",
    domain="diff_sar",
    backend="numpy_ref",
    dtypes=("float32", "float64"),
    supports_backward=True,
    description="Differentiable time-domain complex backprojection with C^1 Keys cubic interpolation.",
)
def backprojection_numpy_ref(
    echo_re: np.ndarray,
    echo_im: np.ndarray,
    apc_pos: np.ndarray,
    grid_xyz: np.ndarray,
    *,
    r0: float,
    dr: float,
    wavenumber: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Reference FP64 time-domain complex backprojection ``(slc_re, slc_im)`` of shape ``(K,)``.

    Computes for each target coordinate ``k``:
        ``SLC[k] = sum_{a=0}^{Na-1} KeysCubic(echo[a], (R_{a,k} - r0)/dr) * exp(+j * wavenumber * R_{a,k})``
    where ``R_{a,k} = ||apc_pos[a] - grid_xyz[k]||_2``.
    """
    er, ei, apc, grid, out_dtype = _validate_bp_inputs(echo_re, echo_im, apc_pos, grid_xyz, dr)
    na, nr = er.shape
    k_len = grid.shape[0]
    slc_re = np.zeros((k_len,), dtype=np.float64)
    slc_im = np.zeros((k_len,), dtype=np.float64)
    if nr < 4:
        return slc_re.astype(out_dtype), slc_im.astype(out_dtype)

    er64 = er.astype(np.float64, copy=False)
    ei64 = ei.astype(np.float64, copy=False)
    apc64 = apc.astype(np.float64, copy=False)
    grid64 = grid.astype(np.float64, copy=False)

    inv_dr = 1.0 / float(dr)
    wn = float(wavenumber)
    nr_limit = float(nr - 2)

    # Pulse-streaming loop avoids allocating full (Na, K) intermediates even on CPU
    for a in range(na):
        dx = apc64[a, 0] - grid64[:, 0]
        dy = apc64[a, 1] - grid64[:, 1]
        dz = apc64[a, 2] - grid64[:, 2]
        rng = np.sqrt(dx * dx + dy * dy + dz * dz)
        u = (rng - float(r0)) * inv_dr
        valid = (u >= 1.0) & (u < nr_limit)
        if not np.any(valid):
            continue

        vk = np.nonzero(valid)[0]
        uv = u[vk]
        rv = rng[vk]
        i0 = np.floor(uv).astype(np.int64)
        t = uv - i0
        w0, w1, w2, w3 = keys_cubic_weights(t)

        row_re = er64[a]
        row_im = ei64[a]
        e_re = w0 * row_re[i0 - 1] + w1 * row_re[i0] + w2 * row_re[i0 + 1] + w3 * row_re[i0 + 2]
        e_im = w0 * row_im[i0 - 1] + w1 * row_im[i0] + w2 * row_im[i0 + 1] + w3 * row_im[i0 + 2]

        phi = wn * rv
        cos_p = np.cos(phi)
        sin_p = np.sin(phi)
        slc_re[vk] += e_re * cos_p - e_im * sin_p
        slc_im[vk] += e_re * sin_p + e_im * cos_p

    return slc_re.astype(out_dtype, copy=False), slc_im.astype(out_dtype, copy=False)


def backprojection_backward_numpy_ref(
    grad_slc_re: np.ndarray,
    grad_slc_im: np.ndarray,
    echo_re: np.ndarray,
    echo_im: np.ndarray,
    apc_pos: np.ndarray,
    grid_xyz: np.ndarray,
    *,
    r0: float,
    dr: float,
    wavenumber: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact analytical backward of time-domain BP w.r.t. ``(echo_re, echo_im, apc_pos)``.

    Includes BOTH physical range-sensitivity paths for ``grad_apc_pos``:
      1. Range-envelope interpolation derivative via Keys cubic ``dw0..dw3 / dr``
      2. Coherent carrier-phase derivative via ``wavenumber * (g_im * z_re - g_re * z_im)``
    """
    er, ei, apc, grid, out_dtype = _validate_bp_inputs(echo_re, echo_im, apc_pos, grid_xyz, dr)
    gsr = np.asarray(grad_slc_re)
    gsi = np.asarray(grad_slc_im)
    k_len = grid.shape[0]
    if gsr.shape != (k_len,) or gsi.shape != (k_len,):
        raise ValueError(
            f"Upstream grad_slc shapes {gsr.shape}, {gsi.shape} must match ({k_len},)"
        )

    na, nr = er.shape
    grad_echo_re = np.zeros((na, nr), dtype=np.float64)
    grad_echo_im = np.zeros((na, nr), dtype=np.float64)
    grad_apc = np.zeros((na, 3), dtype=np.float64)
    if nr < 4:
        return (
            grad_echo_re.astype(out_dtype),
            grad_echo_im.astype(out_dtype),
            grad_apc.astype(out_dtype),
        )

    er64 = er.astype(np.float64, copy=False)
    ei64 = ei.astype(np.float64, copy=False)
    apc64 = apc.astype(np.float64, copy=False)
    grid64 = grid.astype(np.float64, copy=False)
    gsr64 = gsr.astype(np.float64, copy=False)
    gsi64 = gsi.astype(np.float64, copy=False)

    inv_dr = 1.0 / float(dr)
    wn = float(wavenumber)
    nr_limit = float(nr - 2)

    for a in range(na):
        dx = apc64[a, 0] - grid64[:, 0]
        dy = apc64[a, 1] - grid64[:, 1]
        dz = apc64[a, 2] - grid64[:, 2]
        rng = np.sqrt(dx * dx + dy * dy + dz * dz)
        u = (rng - float(r0)) * inv_dr
        valid = (u >= 1.0) & (u < nr_limit) & (rng > 0.0)
        if not np.any(valid):
            continue

        vk = np.nonzero(valid)[0]
        uv = u[vk]
        rv = rng[vk]
        i0 = np.floor(uv).astype(np.int64)
        t = uv - i0
        w0, w1, w2, w3 = keys_cubic_weights(t)
        dw0, dw1, dw2, dw3 = keys_cubic_weight_derivs(t)

        row_re = er64[a]
        row_im = ei64[a]
        r_m1, r_0, r_p1, r_p2 = row_re[i0 - 1], row_re[i0], row_re[i0 + 1], row_re[i0 + 2]
        i_m1, i_0, i_p1, i_p2 = row_im[i0 - 1], row_im[i0], row_im[i0 + 1], row_im[i0 + 2]

        e_re = w0 * r_m1 + w1 * r_0 + w2 * r_p1 + w3 * r_p2
        e_im = w0 * i_m1 + w1 * i_0 + w2 * i_p1 + w3 * i_p2
        de_re_du = dw0 * r_m1 + dw1 * r_0 + dw2 * r_p1 + dw3 * r_p2
        de_im_du = dw0 * i_m1 + dw1 * i_0 + dw2 * i_p1 + dw3 * i_p2

        phi = wn * rv
        cos_p = np.cos(phi)
        sin_p = np.sin(phi)
        z_re = e_re * cos_p - e_im * sin_p
        z_im = e_re * sin_p + e_im * cos_p

        gr = gsr64[vk]
        gi = gsi64[vk]

        # Cotangent w.r.t. interpolated echo e = e_re + j*e_im
        grad_e_re = gr * cos_p + gi * sin_p
        grad_e_im = -gr * sin_p + gi * cos_p

        for offset, w_tap in ((-1, w0), (0, w1), (1, w2), (2, w3)):
            np.add.at(grad_echo_re[a], i0 + offset, grad_e_re * w_tap)
            np.add.at(grad_echo_im[a], i0 + offset, grad_e_im * w_tap)

        # Total derivative w.r.t. slant range R (envelope shift + carrier phase)
        dl_dr_interp = (grad_e_re * de_re_du + grad_e_im * de_im_du) * inv_dr
        dl_dr_phase = wn * (gi * z_re - gr * z_im)
        coeff = (dl_dr_interp + dl_dr_phase) / rv

        grad_apc[a, 0] = np.sum(coeff * dx[vk])
        grad_apc[a, 1] = np.sum(coeff * dy[vk])
        grad_apc[a, 2] = np.sum(coeff * dz[vk])

    return (
        grad_echo_re.astype(out_dtype, copy=False),
        grad_echo_im.astype(out_dtype, copy=False),
        grad_apc.astype(out_dtype, copy=False),
    )


# ---------------------------------------------------------------------------
# Triton Fused BP Forward + Backward Kernels & PyTorch Autograd Wrapper
# ---------------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _fused_bp_fwd_kernel(
        echo_re_ptr,
        echo_im_ptr,
        apc_ptr,
        grid_ptr,
        slc_re_ptr,
        slc_im_ptr,
        stride_echo_a,
        stride_echo_r,
        stride_apc_a,
        stride_grid_k,
        na,
        nr,
        k_len,
        r0,
        inv_dr,
        wavenumber,
        BLOCK_K: tl.constexpr,
    ) -> None:
        """Register-fused BP forward: ZERO intermediate (Na, K) HBM writes."""
        pid_k = tl.program_id(0)
        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = offs_k < k_len

        gx = tl.load(grid_ptr + offs_k * stride_grid_k + 0, mask=k_mask, other=0.0).to(tl.float32)
        gy = tl.load(grid_ptr + offs_k * stride_grid_k + 1, mask=k_mask, other=0.0).to(tl.float32)
        gz = tl.load(grid_ptr + offs_k * stride_grid_k + 2, mask=k_mask, other=0.0).to(tl.float32)

        acc_re = tl.zeros((BLOCK_K,), dtype=tl.float32)
        acc_im = tl.zeros((BLOCK_K,), dtype=tl.float32)
        nr_limit = (nr - 2) * 1.0

        for a in range(0, na):
            px = tl.load(apc_ptr + a * stride_apc_a + 0).to(tl.float32)
            py = tl.load(apc_ptr + a * stride_apc_a + 1).to(tl.float32)
            pz = tl.load(apc_ptr + a * stride_apc_a + 2).to(tl.float32)

            dx = px - gx
            dy = py - gy
            dz = pz - gz
            rng = tl.sqrt(dx * dx + dy * dy + dz * dz)
            u = (rng - r0) * inv_dr

            valid = k_mask & (u >= 1.0) & (u < nr_limit)
            i0 = tl.where(valid, u.to(tl.int32), 1)
            t = tl.where(valid, u - i0.to(tl.float32), 0.0)
            t2 = t * t
            t3 = t2 * t

            w0 = -0.5 * t3 + 1.0 * t2 - 0.5 * t
            w1 = 1.5 * t3 - 2.5 * t2 + 1.0
            w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
            w3 = 0.5 * t3 - 0.5 * t2

            re_row = echo_re_ptr + a * stride_echo_a
            im_row = echo_im_ptr + a * stride_echo_a

            r0_v = tl.load(re_row + (i0 - 1) * stride_echo_r, mask=valid, other=0.0).to(tl.float32)
            r1_v = tl.load(re_row + i0 * stride_echo_r, mask=valid, other=0.0).to(tl.float32)
            r2_v = tl.load(re_row + (i0 + 1) * stride_echo_r, mask=valid, other=0.0).to(tl.float32)
            r3_v = tl.load(re_row + (i0 + 2) * stride_echo_r, mask=valid, other=0.0).to(tl.float32)

            i0_v = tl.load(im_row + (i0 - 1) * stride_echo_r, mask=valid, other=0.0).to(tl.float32)
            i1_v = tl.load(im_row + i0 * stride_echo_r, mask=valid, other=0.0).to(tl.float32)
            i2_v = tl.load(im_row + (i0 + 1) * stride_echo_r, mask=valid, other=0.0).to(tl.float32)
            i3_v = tl.load(im_row + (i0 + 2) * stride_echo_r, mask=valid, other=0.0).to(tl.float32)

            e_re = w0 * r0_v + w1 * r1_v + w2 * r2_v + w3 * r3_v
            e_im = w0 * i0_v + w1 * i1_v + w2 * i2_v + w3 * i3_v

            phi = wavenumber * rng
            cos_p = tl.cos(phi)
            sin_p = tl.sin(phi)
            acc_re += tl.where(valid, e_re * cos_p - e_im * sin_p, 0.0)
            acc_im += tl.where(valid, e_re * sin_p + e_im * cos_p, 0.0)

        tl.store(slc_re_ptr + offs_k, acc_re.to(slc_re_ptr.dtype.element_ty), mask=k_mask)
        tl.store(slc_im_ptr + offs_k, acc_im.to(slc_im_ptr.dtype.element_ty), mask=k_mask)

    @triton.jit
    def _fused_bp_bwd_kernel(
        grad_slc_re_ptr,
        grad_slc_im_ptr,
        echo_re_ptr,
        echo_im_ptr,
        apc_ptr,
        grid_ptr,
        grad_echo_re_ptr,
        grad_echo_im_ptr,
        grad_apc_ptr,
        stride_echo_a,
        stride_echo_r,
        stride_apc_a,
        stride_grid_k,
        nr,
        k_len,
        r0,
        inv_dr,
        wavenumber,
        BLOCK_K: tl.constexpr,
    ) -> None:
        """One program per pulse a: atomic-free grad_apc_pos reduction + row-local grad_echo scatter."""
        a = tl.program_id(0)
        px = tl.load(apc_ptr + a * stride_apc_a + 0).to(tl.float32)
        py = tl.load(apc_ptr + a * stride_apc_a + 1).to(tl.float32)
        pz = tl.load(apc_ptr + a * stride_apc_a + 2).to(tl.float32)

        re_row = echo_re_ptr + a * stride_echo_a
        im_row = echo_im_ptr + a * stride_echo_a
        gre_row = grad_echo_re_ptr + a * stride_echo_a
        gim_row = grad_echo_im_ptr + a * stride_echo_a

        g_px = 0.0
        g_py = 0.0
        g_pz = 0.0
        nr_limit = (nr - 2) * 1.0
        offs_base = tl.arange(0, BLOCK_K)

        for k_start in range(0, k_len, BLOCK_K):
            offs_k = k_start + offs_base
            k_mask = offs_k < k_len

            gx = tl.load(grid_ptr + offs_k * stride_grid_k + 0, mask=k_mask, other=0.0).to(tl.float32)
            gy = tl.load(grid_ptr + offs_k * stride_grid_k + 1, mask=k_mask, other=0.0).to(tl.float32)
            gz = tl.load(grid_ptr + offs_k * stride_grid_k + 2, mask=k_mask, other=0.0).to(tl.float32)

            dx = px - gx
            dy = py - gy
            dz = pz - gz
            rng = tl.sqrt(dx * dx + dy * dy + dz * dz)
            u = (rng - r0) * inv_dr

            valid = k_mask & (u >= 1.0) & (u < nr_limit) & (rng > 0.0)
            i0 = tl.where(valid, u.to(tl.int32), 1)
            t = tl.where(valid, u - i0.to(tl.float32), 0.0)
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

            r0_v = tl.load(re_row + (i0 - 1) * stride_echo_r, mask=valid, other=0.0).to(tl.float32)
            r1_v = tl.load(re_row + i0 * stride_echo_r, mask=valid, other=0.0).to(tl.float32)
            r2_v = tl.load(re_row + (i0 + 1) * stride_echo_r, mask=valid, other=0.0).to(tl.float32)
            r3_v = tl.load(re_row + (i0 + 2) * stride_echo_r, mask=valid, other=0.0).to(tl.float32)

            i0_v = tl.load(im_row + (i0 - 1) * stride_echo_r, mask=valid, other=0.0).to(tl.float32)
            i1_v = tl.load(im_row + i0 * stride_echo_r, mask=valid, other=0.0).to(tl.float32)
            i2_v = tl.load(im_row + (i0 + 1) * stride_echo_r, mask=valid, other=0.0).to(tl.float32)
            i3_v = tl.load(im_row + (i0 + 2) * stride_echo_r, mask=valid, other=0.0).to(tl.float32)

            e_re = w0 * r0_v + w1 * r1_v + w2 * r2_v + w3 * r3_v
            e_im = w0 * i0_v + w1 * i1_v + w2 * i2_v + w3 * i3_v
            de_re_du = dw0 * r0_v + dw1 * r1_v + dw2 * r2_v + dw3 * r3_v
            de_im_du = dw0 * i0_v + dw1 * i1_v + dw2 * i2_v + dw3 * i3_v

            phi = wavenumber * rng
            cos_p = tl.cos(phi)
            sin_p = tl.sin(phi)
            z_re = e_re * cos_p - e_im * sin_p
            z_im = e_re * sin_p + e_im * cos_p

            gr = tl.load(grad_slc_re_ptr + offs_k, mask=valid, other=0.0).to(tl.float32)
            gi = tl.load(grad_slc_im_ptr + offs_k, mask=valid, other=0.0).to(tl.float32)

            grad_e_re = gr * cos_p + gi * sin_p
            grad_e_im = -gr * sin_p + gi * cos_p

            tl.atomic_add(gre_row + (i0 - 1) * stride_echo_r, grad_e_re * w0, mask=valid)
            tl.atomic_add(gre_row + i0 * stride_echo_r, grad_e_re * w1, mask=valid)
            tl.atomic_add(gre_row + (i0 + 1) * stride_echo_r, grad_e_re * w2, mask=valid)
            tl.atomic_add(gre_row + (i0 + 2) * stride_echo_r, grad_e_re * w3, mask=valid)

            tl.atomic_add(gim_row + (i0 - 1) * stride_echo_r, grad_e_im * w0, mask=valid)
            tl.atomic_add(gim_row + i0 * stride_echo_r, grad_e_im * w1, mask=valid)
            tl.atomic_add(gim_row + (i0 + 1) * stride_echo_r, grad_e_im * w2, mask=valid)
            tl.atomic_add(gim_row + (i0 + 2) * stride_echo_r, grad_e_im * w3, mask=valid)

            dl_dr_interp = (grad_e_re * de_re_du + grad_e_im * de_im_du) * inv_dr
            dl_dr_phase = wavenumber * (gi * z_re - gr * z_im)
            safe_rng = tl.where(valid, rng, 1.0)
            coeff = tl.where(valid, (dl_dr_interp + dl_dr_phase) / safe_rng, 0.0)

            g_px += tl.sum(coeff * dx, axis=0)
            g_py += tl.sum(coeff * dy, axis=0)
            g_pz += tl.sum(coeff * dz, axis=0)

        tl.store(grad_apc_ptr + a * stride_apc_a + 0, g_px)
        tl.store(grad_apc_ptr + a * stride_apc_a + 1, g_py)
        tl.store(grad_apc_ptr + a * stride_apc_a + 2, g_pz)

else:  # pragma: no cover - CPU-only environment
    _fused_bp_fwd_kernel = None
    _fused_bp_bwd_kernel = None


if torch is not None:

    class FusedBackprojectionFunction(torch.autograd.Function):
        """PyTorch custom autograd operator for register-fused differentiable time-domain BP."""

        @staticmethod
        def forward(
            ctx: Any,
            echo_re: Any,
            echo_im: Any,
            apc_pos: Any,
            grid_xyz: Any,
            r0: float,
            dr: float,
            wavenumber: float,
        ) -> tuple[Any, Any]:
            if triton is None or _fused_bp_fwd_kernel is None:
                raise RuntimeError("FusedBackprojectionFunction requires PyTorch and Triton with CUDA.")
            er = echo_re.contiguous()
            ei = echo_im.contiguous()
            apc = apc_pos.contiguous()
            grid = grid_xyz.contiguous()

            na, nr = er.shape
            k_len = grid.shape[0]
            slc_re = torch.empty((k_len,), device=er.device, dtype=er.dtype)
            slc_im = torch.empty((k_len,), device=ei.device, dtype=ei.dtype)

            block_k = 128
            grid_launch = (triton.cdiv(k_len, block_k),)
            _fused_bp_fwd_kernel[grid_launch](
                er,
                ei,
                apc,
                grid,
                slc_re,
                slc_im,
                er.stride(0),
                er.stride(1),
                apc.stride(0),
                grid.stride(0),
                na,
                nr,
                k_len,
                float(r0),
                1.0 / float(dr),
                float(wavenumber),
                BLOCK_K=block_k,
            )
            ctx.save_for_backward(er, ei, apc, grid)
            ctx.r0 = float(r0)
            ctx.dr = float(dr)
            ctx.wavenumber = float(wavenumber)
            return slc_re, slc_im

        @staticmethod
        def backward(
            ctx: Any,
            grad_slc_re: Any,
            grad_slc_im: Any,
        ) -> tuple[Any, Any, Any, None, None, None, None]:
            er, ei, apc, grid = ctx.saved_tensors
            na, nr = er.shape
            k_len = grid.shape[0]

            gsr = (
                torch.zeros((k_len,), device=er.device, dtype=er.dtype)
                if grad_slc_re is None
                else grad_slc_re.contiguous()
            )
            gsi = (
                torch.zeros((k_len,), device=ei.device, dtype=ei.dtype)
                if grad_slc_im is None
                else grad_slc_im.contiguous()
            )

            grad_echo_re = torch.zeros((na, nr), device=er.device, dtype=torch.float32)
            grad_echo_im = torch.zeros((na, nr), device=ei.device, dtype=torch.float32)
            grad_apc = torch.empty((na, 3), device=apc.device, dtype=torch.float32)

            block_k = 128
            _fused_bp_bwd_kernel[(na,)](
                gsr,
                gsi,
                er,
                ei,
                apc,
                grid,
                grad_echo_re,
                grad_echo_im,
                grad_apc,
                er.stride(0),
                er.stride(1),
                apc.stride(0),
                grid.stride(0),
                nr,
                k_len,
                ctx.r0,
                1.0 / ctx.dr,
                ctx.wavenumber,
                BLOCK_K=block_k,
            )
            return (
                grad_echo_re.to(er.dtype),
                grad_echo_im.to(ei.dtype),
                grad_apc.to(apc.dtype),
                None,
                None,
                None,
                None,
            )

else:  # pragma: no cover - CPU-only environment
    FusedBackprojectionFunction = None


@register_kernel(
    name="backprojection",
    domain="diff_sar",
    backend="triton",
    dtypes=("float32",),
    supports_backward=True,
    description="Register-fused Triton differentiable time-domain BP (forward + backward).",
)
def backprojection_triton(
    echo_re: Any,
    echo_im: Any,
    apc_pos: Any,
    grid_xyz: Any,
    *,
    r0: float,
    dr: float,
    wavenumber: float,
) -> tuple[Any, Any]:
    """Differentiable Triton fused time-domain backprojection on CUDA tensors."""
    if torch is None or triton is None or FusedBackprojectionFunction is None:
        raise RuntimeError("backprojection_triton requires PyTorch and Triton with CUDA support.")
    if not (echo_re.is_cuda and echo_im.is_cuda and apc_pos.is_cuda and grid_xyz.is_cuda):
        raise ValueError("backprojection_triton expects CUDA tensors.")
    if echo_re.ndim != 2 or echo_re.shape != echo_im.shape:
        raise ValueError("echo_re and echo_im must be matching 2D (Na, Nr) tensors.")
    if apc_pos.ndim != 2 or apc_pos.shape != (echo_re.shape[0], 3):
        raise ValueError(f"apc_pos must have shape ({echo_re.shape[0]}, 3).")
    if grid_xyz.ndim != 2 or grid_xyz.shape[1] != 3:
        raise ValueError("grid_xyz must have shape (K, 3).")
    return FusedBackprojectionFunction.apply(echo_re, echo_im, apc_pos, grid_xyz, r0, dr, wavenumber)


__all__ = [
    "BackprojectionTrafficReport",
    "FusedBackprojectionFunction",
    "SPEED_OF_LIGHT_MPS",
    "backprojection_backward_numpy_ref",
    "backprojection_flops",
    "backprojection_numpy_ref",
    "backprojection_traffic_analysis",
    "backprojection_triton",
    "synthesize_point_target_echo",
    "two_way_wavenumber",
]
