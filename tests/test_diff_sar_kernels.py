"""Unit tests for Module B: C^1 Keys cubic complex interpolation and differentiable time-domain BP."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from hpc_kernels.core import assert_numerical_close, get_kernel, list_kernels
from hpc_kernels.diff_sar import (
    backprojection_backward_numpy_ref,
    backprojection_flops,
    backprojection_numpy_ref,
    backprojection_traffic_analysis,
    backprojection_triton,
    keys_cubic_flops,
    keys_cubic_interp_backward_numpy_ref,
    keys_cubic_interp_numpy_ref,
    keys_cubic_interp_triton,
    keys_cubic_traffic_analysis,
    keys_cubic_weight_derivs,
    keys_cubic_weights,
    synthesize_point_target_echo,
    two_way_wavenumber,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _central_finite_diff(
    loss_fn: Callable[[np.ndarray], float],
    x: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Compute central finite-difference gradient d(loss)/dx in float64."""
    grad = np.zeros_like(x, dtype=np.float64)
    x_work = x.astype(np.float64, copy=True)
    it = np.nditer(x_work, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        orig = float(x_work[idx])
        x_work[idx] = orig + eps
        l_plus = float(loss_fn(x_work))
        x_work[idx] = orig - eps
        l_minus = float(loss_fn(x_work))
        x_work[idx] = orig
        grad[idx] = (l_plus - l_minus) / (2.0 * eps)
        it.iternext()
    return grad


def test_diff_sar_kernel_registry_entries() -> None:
    keys = set(list_kernels("diff_sar"))
    expected = {
        "diff_sar/keys_cubic_interp/numpy_ref",
        "diff_sar/keys_cubic_interp/triton",
        "diff_sar/backprojection/numpy_ref",
        "diff_sar/backprojection/triton",
    }
    assert expected.issubset(keys)
    for key in expected:
        assert get_kernel(key).supports_backward is True


def test_keys_cubic_polynomial_reproduction_and_boundaries() -> None:
    # Keys (a = -0.5) satisfies partition of unity and reproduces polynomials up to degree 2 exactly!
    t = np.linspace(0.0, 0.999, 50)
    w0, w1, w2, w3 = keys_cubic_weights(t)
    dw0, dw1, dw2, dw3 = keys_cubic_weight_derivs(t)
    assert_numerical_close(w0 + w1 + w2 + w3, np.ones_like(t), atol=1e-14, rtol=1e-14)
    assert_numerical_close(dw0 + dw1 + dw2 + dw3, np.zeros_like(t), atol=1e-14, rtol=1e-14)

    na, nr = 3, 24
    r_idx = np.arange(nr, dtype=np.float64)[None, :]
    # Degree-2 complex polynomial: re = 1.5 - 0.7*r + 0.25*r^2, im = -0.3 + 1.1*r - 0.15*r^2
    sig_re = np.broadcast_to(1.5 - 0.7 * r_idx + 0.25 * r_idx**2, (na, nr)).copy()
    sig_im = np.broadcast_to(-0.3 + 1.1 * r_idx - 0.15 * r_idx**2, (na, nr)).copy()

    idx_f = np.array(
        [
            [1.0, 3.25, 7.5, 14.8, 21.999],
            [2.0, 5.0, 10.125, 18.75, 20.5],
            [0.999, -2.0, 22.0, 25.0, 11.333],  # includes out-of-bounds indices
        ],
        dtype=np.float64,
    )
    out_re, out_im = keys_cubic_interp_numpy_ref(sig_re, sig_im, idx_f)

    valid = (idx_f >= 1.0) & (idx_f < float(nr - 2))
    exp_re = np.where(valid, 1.5 - 0.7 * idx_f + 0.25 * idx_f**2, 0.0)
    exp_im = np.where(valid, -0.3 + 1.1 * idx_f - 0.15 * idx_f**2, 0.0)

    assert_numerical_close(out_re, exp_re, atol=1e-12, rtol=1e-12, label="keys_cubic_quad_re")
    assert_numerical_close(out_im, exp_im, atol=1e-12, rtol=1e-12, label="keys_cubic_quad_im")


def test_keys_cubic_analytical_backward_vs_finite_diff() -> None:
    rng = np.random.default_rng(201)
    na, nr, k = 4, 20, 18
    sig_re = rng.standard_normal((na, nr))
    sig_im = rng.standard_normal((na, nr))

    # Mix fractional interior points, repeated colliding bins (tests scatter-add),
    # and out-of-bounds points.
    idx_f = rng.uniform(1.15, nr - 2.15, size=(na, k))
    idx_f[0, 0] = 7.20
    idx_f[0, 1] = 7.25
    idx_f[0, 2] = 7.30  # collides with same stencil bins as 7.20 and 7.25
    idx_f[1, 0] = 0.25  # out of bounds (< 1.0)
    idx_f[1, 1] = float(nr - 1.5)  # out of bounds (>= nr - 2)

    go_re = rng.standard_normal((na, k))
    go_im = rng.standard_normal((na, k))

    gs_re, gs_im, gidx = keys_cubic_interp_backward_numpy_ref(go_re, go_im, sig_re, sig_im, idx_f)

    def _loss(sr: np.ndarray, si: np.ndarray, ix: np.ndarray) -> float:
        ore, oim = keys_cubic_interp_numpy_ref(sr, si, ix)
        return float(np.sum(ore * go_re + oim * go_im))

    fd_sr = _central_finite_diff(lambda sr: _loss(sr, sig_im, idx_f), sig_re, eps=1e-6)
    fd_si = _central_finite_diff(lambda si: _loss(sig_re, si, idx_f), sig_im, eps=1e-6)
    fd_ix = _central_finite_diff(lambda ix: _loss(sig_re, sig_im, ix), idx_f, eps=1e-6)

    rep_sr = assert_numerical_close(gs_re, fd_sr, atol=1e-8, rtol=1e-8, label="cubic_grad_sig_re")
    rep_si = assert_numerical_close(gs_im, fd_si, atol=1e-8, rtol=1e-8, label="cubic_grad_sig_im")
    rep_ix = assert_numerical_close(gidx, fd_ix, atol=1e-8, rtol=1e-8, label="cubic_grad_idx_f")
    assert rep_sr.max_abs_err < 1e-8
    assert rep_si.max_abs_err < 1e-8
    assert rep_ix.max_abs_err < 1e-8
    assert gidx[1, 0] == 0.0 and gidx[1, 1] == 0.0

    # Explicitly verify C^1 continuity of Keys (a = -0.5) right across an integer knot u = 7.0
    # (Keys cubic is C^1 with piecewise-constant f'', so eps=1e-8 tests left/right derivative match).
    knot_idx = np.full((na, 1), 7.0, dtype=np.float64)
    _, _, g_knot = keys_cubic_interp_backward_numpy_ref(
        go_re[:, :1], go_im[:, :1], sig_re, sig_im, knot_idx
    )
    _, _, g_left = keys_cubic_interp_backward_numpy_ref(
        go_re[:, :1], go_im[:, :1], sig_re, sig_im, knot_idx - 1e-9
    )
    _, _, g_right = keys_cubic_interp_backward_numpy_ref(
        go_re[:, :1], go_im[:, :1], sig_re, sig_im, knot_idx + 1e-9
    )
    assert_numerical_close(g_left, g_knot, atol=1e-8, rtol=1e-8, label="cubic_c1_knot_left")
    assert_numerical_close(g_right, g_knot, atol=1e-8, rtol=1e-8, label="cubic_c1_knot_right")


def test_keys_cubic_hbm_traffic_reduction() -> None:
    rep = keys_cubic_traffic_analysis(256, 1024, 16384, dtype_bytes=4)
    assert rep.flops == keys_cubic_flops(256, 16384)
    assert rep.hbm_traffic_reduction > 10.0
    assert rep.naive_intermediate_bytes > 0.0


def test_backprojection_synthetic_point_target_focusing() -> None:
    na, nr = 48, 192
    # Pure synthetic side-looking linear aperture above a flat artificial grid
    apc_pos = np.stack(
        [
            np.linspace(-30.0, 30.0, na),
            np.full(na, -200.0),
            np.full(na, 150.0),
        ],
        axis=1,
    )
    r0 = 210.0
    dr = 0.5
    wn = two_way_wavenumber(5.0e9)

    target_xyz = np.array([[0.0, 0.0, 0.0]])
    target_refl = np.array([1.5 - 0.75j])
    echo_re, echo_im = synthesize_point_target_echo(
        apc_pos,
        target_xyz,
        target_refl,
        r0=r0,
        dr=dr,
        nr=nr,
        wavenumber=wn,
        range_res=1.5,
    )

    n_side = 21
    coords = np.linspace(-10.0, 10.0, n_side)  # exact 0.0 at index 10
    gx, gy = np.meshgrid(coords, coords, indexing="xy")
    grid_xyz = np.stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)], axis=1)

    slc_re, slc_im = backprojection_numpy_ref(
        echo_re, echo_im, apc_pos, grid_xyz, r0=r0, dr=dr, wavenumber=wn
    )
    slc_2d = (slc_re + 1j * slc_im).reshape(n_side, n_side)
    mag = np.abs(slc_2d)

    peak_y, peak_x = np.unravel_index(int(np.argmax(mag)), mag.shape)
    assert (peak_y, peak_x) == (10, 10), f"Expected peak at (10, 10), got {(peak_y, peak_x)}"

    # Coherent peak amplitude should match Na * target_refl tightly
    expected_peak = na * target_refl[0]
    rel_peak_err = abs(slc_2d[10, 10] - expected_peak) / abs(expected_peak)
    assert rel_peak_err < 0.02

    # Strong focusing contrast vs outer region (unweighted rectangular aperture sinc sidelobe ~13.3 dB)
    mask_far = np.ones_like(mag, dtype=bool)
    mask_far[7:14, 7:14] = False
    pslr_db = 20.0 * np.log10(mag[10, 10] / max(float(np.max(mag[mask_far])), 1e-12))
    assert pslr_db > 13.0


def test_backprojection_analytical_backward_vs_finite_diff() -> None:
    rng = np.random.default_rng(202)
    na, nr, k = 6, 36, 15

    # Synthetic geometry with all target ranges well inside [r0 + 2*dr, r0 + (nr - 4)*dr]
    apc_pos = np.stack(
        [
            np.linspace(-6.0, 6.0, na) + rng.uniform(-0.2, 0.2, size=na),
            np.full(na, -40.0) + rng.uniform(-0.3, 0.3, size=na),
            np.full(na, 30.0) + rng.uniform(-0.3, 0.3, size=na),
        ],
        axis=1,
    )
    grid_xyz = np.stack(
        [
            rng.uniform(-3.0, 3.0, size=k),
            rng.uniform(-3.0, 3.0, size=k),
            rng.uniform(-0.5, 0.5, size=k),
        ],
        axis=1,
    )
    r0, dr = 42.0, 0.5
    wn = 15.0  # Strong carrier phase sensitivity AND envelope shift sensitivity

    echo_re = rng.standard_normal((na, nr))
    echo_im = rng.standard_normal((na, nr))
    g_slc_re = rng.standard_normal((k,))
    g_slc_im = rng.standard_normal((k,))

    g_er, g_ei, g_apc = backprojection_backward_numpy_ref(
        g_slc_re, g_slc_im, echo_re, echo_im, apc_pos, grid_xyz, r0=r0, dr=dr, wavenumber=wn
    )

    def _loss(er: np.ndarray, ei: np.ndarray, apc: np.ndarray) -> float:
        s_re, s_im = backprojection_numpy_ref(er, ei, apc, grid_xyz, r0=r0, dr=dr, wavenumber=wn)
        return float(np.sum(s_re * g_slc_re + s_im * g_slc_im))

    fd_er = _central_finite_diff(lambda er: _loss(er, echo_im, apc_pos), echo_re, eps=1e-6)
    fd_ei = _central_finite_diff(lambda ei: _loss(echo_re, ei, apc_pos), echo_im, eps=1e-6)
    fd_apc = _central_finite_diff(lambda apc: _loss(echo_re, echo_im, apc), apc_pos, eps=1e-7)

    rep_er = assert_numerical_close(g_er, fd_er, atol=1e-7, rtol=1e-8, label="bp_grad_echo_re")
    rep_ei = assert_numerical_close(g_ei, fd_ei, atol=1e-7, rtol=1e-8, label="bp_grad_echo_im")
    rep_apc = assert_numerical_close(g_apc, fd_apc, atol=1e-5, rtol=1e-7, label="bp_grad_apc_pos")
    assert rep_er.rel_l2_err < 1e-8
    assert rep_ei.rel_l2_err < 1e-8
    assert rep_apc.rel_l2_err < 1e-7

    # Independently verify pure envelope-shift gradient (wavenumber = 0) and pure carrier-phase
    # gradient (spatially constant echo) to ensure neither term cancels accidentally.
    _, _, g_apc_env = backprojection_backward_numpy_ref(
        g_slc_re, g_slc_im, echo_re, echo_im, apc_pos, grid_xyz, r0=r0, dr=dr, wavenumber=0.0
    )
    fd_apc_env = _central_finite_diff(
        lambda apc: float(
            np.sum(
                backprojection_numpy_ref(
                    echo_re, echo_im, apc, grid_xyz, r0=r0, dr=dr, wavenumber=0.0
                )[0]
                * g_slc_re
                + backprojection_numpy_ref(
                    echo_re, echo_im, apc, grid_xyz, r0=r0, dr=dr, wavenumber=0.0
                )[1]
                * g_slc_im
            )
        ),
        apc_pos,
        eps=1e-6,
    )
    assert_numerical_close(g_apc_env, fd_apc_env, atol=1e-5, rtol=1e-7, label="bp_grad_apc_env_only")

    const_re = np.ones_like(echo_re)
    const_im = np.full_like(echo_im, -0.5)
    _, _, g_apc_phase = backprojection_backward_numpy_ref(
        g_slc_re, g_slc_im, const_re, const_im, apc_pos, grid_xyz, r0=r0, dr=dr, wavenumber=wn
    )
    fd_apc_phase = _central_finite_diff(
        lambda apc: float(
            np.sum(
                backprojection_numpy_ref(
                    const_re, const_im, apc, grid_xyz, r0=r0, dr=dr, wavenumber=wn
                )[0]
                * g_slc_re
                + backprojection_numpy_ref(
                    const_re, const_im, apc, grid_xyz, r0=r0, dr=dr, wavenumber=wn
                )[1]
                * g_slc_im
            )
        ),
        apc_pos,
        eps=1e-7,
    )
    assert_numerical_close(g_apc_phase, fd_apc_phase, atol=1e-5, rtol=1e-7, label="bp_grad_apc_phase_only")


def test_backprojection_roofline_hbm_reduction() -> None:
    rep = backprojection_traffic_analysis(512, 1024, 256 * 256, dtype_bytes=4, hardware="H100_PCIE")
    assert rep.flops == backprojection_flops(512, 256 * 256)
    assert rep.echo_fits_h100_l2 is True
    assert rep.naive_regime == "memory-bound"
    assert rep.fused_compulsory_regime == "compute-bound"
    assert rep.naive_ai < 1.0
    assert rep.fused_compulsory_ai > 100.0
    assert rep.compulsory_hbm_reduction > 500.0
    assert rep.naive_peak_intermediate_bytes > 2.5e9


def test_diff_sar_cuda_sources_present() -> None:
    cubic_cu = (REPO_ROOT / "csrc" / "diff_sar" / "fused_keys_cubic.cu").read_text(encoding="utf-8")
    bp_cu = (REPO_ROOT / "csrc" / "diff_sar" / "fused_bp.cu").read_text(encoding="utf-8")
    assert "fused_keys_cubic_fwd_f32_kernel" in cubic_cu
    assert "fused_keys_cubic_bwd_f32_kernel" in cubic_cu
    assert "fused_bp_fwd_f32_kernel" in bp_cu
    assert "fused_bp_bwd_f32_kernel" in bp_cu
    assert "sincosf" in bp_cu


def test_diff_sar_triton_gpu_and_gradcheck() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available on this host")

    device = torch.device("cuda")
    torch.manual_seed(77)

    # 1. Keys Cubic FP64 forward + strict torch.autograd.gradcheck
    na, nr, k = 4, 20, 16
    sig_re = torch.randn((na, nr), device=device, dtype=torch.float64, requires_grad=True)
    sig_im = torch.randn((na, nr), device=device, dtype=torch.float64, requires_grad=True)
    idx_f = torch.empty((na, k), device=device, dtype=torch.float64).uniform_(1.2, nr - 2.2)
    idx_f.requires_grad_(True)

    ore_tri, oim_tri = keys_cubic_interp_triton(sig_re, sig_im, idx_f)
    ore_ref, oim_ref = keys_cubic_interp_numpy_ref(
        sig_re.detach().cpu().numpy(), sig_im.detach().cpu().numpy(), idx_f.detach().cpu().numpy()
    )
    assert_numerical_close(ore_tri, ore_ref, atol=1e-12, rtol=1e-12, label="cubic_triton_re")
    assert_numerical_close(oim_tri, oim_ref, atol=1e-12, rtol=1e-12, label="cubic_triton_im")
    assert torch.autograd.gradcheck(
        keys_cubic_interp_triton, (sig_re, sig_im, idx_f), eps=1e-6, atol=1e-5, rtol=1e-4
    )

    # 2. Fused BP FP32 forward + autograd gradcheck
    na_bp, nr_bp, k_bp = 6, 32, 12
    er = torch.randn((na_bp, nr_bp), device=device, dtype=torch.float32, requires_grad=True)
    ei = torch.randn((na_bp, nr_bp), device=device, dtype=torch.float32, requires_grad=True)
    apc = torch.stack(
        [
            torch.linspace(-5.0, 5.0, na_bp, device=device),
            torch.full((na_bp,), -40.0, device=device),
            torch.full((na_bp,), 30.0, device=device),
        ],
        dim=1,
    ).requires_grad_(True)
    grid = torch.randn((k_bp, 3), device=device, dtype=torch.float32) * 2.0

    s_re_tri, s_im_tri = backprojection_triton(er, ei, apc, grid, r0=42.0, dr=0.5, wavenumber=25.0)
    s_re_ref, s_im_ref = backprojection_numpy_ref(
        er.detach().cpu().numpy(),
        ei.detach().cpu().numpy(),
        apc.detach().cpu().numpy(),
        grid.detach().cpu().numpy(),
        r0=42.0,
        dr=0.5,
        wavenumber=25.0,
    )
    assert_numerical_close(s_re_tri, s_re_ref, atol=1e-4, rtol=1e-4, label="bp_triton_re")
    assert_numerical_close(s_im_tri, s_im_ref, atol=1e-4, rtol=1e-4, label="bp_triton_im")
    assert torch.autograd.gradcheck(
        lambda e_r, e_i, p: backprojection_triton(e_r, e_i, p, grid, r0=42.0, dr=0.5, wavenumber=25.0),
        (er, ei, apc),
        eps=1e-3,
        atol=2e-2,
        rtol=2e-2,
    )
