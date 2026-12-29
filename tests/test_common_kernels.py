"""Unit tests for Module A: GEMM, Online Softmax, RMSNorm, and FlashAttention-2."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest

from hpc_kernels.common import (
    attention_flops,
    flash_attention_numpy_ref,
    flash_attention_traffic_analysis,
    flash_attention_triton,
    gemm_bytes,
    gemm_flops,
    gemm_numpy_ref,
    gemm_roofline_spec,
    gemm_triton,
    online_softmax_backward_numpy_ref,
    online_softmax_bytes,
    online_softmax_flops,
    online_softmax_numpy_ref,
    online_softmax_triton,
    rmsnorm_backward_numpy_ref,
    rmsnorm_bytes,
    rmsnorm_flops,
    rmsnorm_numpy_ref,
    rmsnorm_triton,
    standard_attention_numpy_ref,
)
from hpc_kernels.core import assert_numerical_close, get_kernel, list_kernels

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


def test_common_kernel_registry_entries() -> None:
    common_keys = set(list_kernels("common"))
    expected = {
        "common/gemm/numpy_ref",
        "common/gemm/triton",
        "common/online_softmax/numpy_ref",
        "common/online_softmax/triton",
        "common/rmsnorm/numpy_ref",
        "common/rmsnorm/triton",
        "common/standard_attention/numpy_ref",
        "common/flash_attention/numpy_ref",
        "common/flash_attention/triton",
    }
    assert expected.issubset(common_keys)
    assert get_kernel("common/online_softmax/numpy_ref").supports_backward is True
    assert get_kernel("common/rmsnorm/numpy_ref").supports_backward is True


def test_gemm_oracle_and_roofline_formulas() -> None:
    rng = np.random.default_rng(101)
    m, n, k = 37, 29, 41
    a64 = rng.standard_normal((m, k))
    b64 = rng.standard_normal((k, n))
    c64 = gemm_numpy_ref(a64, b64)
    assert c64.dtype == np.float64
    assert_numerical_close(c64, a64 @ b64, atol=1e-12, rtol=1e-12, label="gemm_fp64")

    a32 = a64.astype(np.float32)
    b32 = b64.astype(np.float32)
    c32 = gemm_numpy_ref(a32, b32)
    assert c32.dtype == np.float32
    assert_numerical_close(c32, a32.astype(np.float64) @ b32.astype(np.float64), atol=1e-5, rtol=1e-5)

    assert gemm_flops(m, n, k) == float(2 * m * n * k)
    assert gemm_bytes(m, n, k, dtype_bytes=4) == float(4 * (m * k + k * n + m * n))

    small = gemm_roofline_spec(16, 16, 16, dtype_bytes=4, hardware="H100_PCIE", precision="fp32")
    large = gemm_roofline_spec(4096, 4096, 4096, dtype_bytes=4, hardware="H100_PCIE", precision="fp32")
    assert small.regime == "memory-bound"
    assert large.regime == "compute-bound"
    assert large.arithmetic_intensity > small.arithmetic_intensity * 100.0


def test_online_softmax_stability_and_block_invariance() -> None:
    rng = np.random.default_rng(102)
    x = rng.standard_normal((11, 97)) * 50.0 + 1000.0  # Extreme offset stresses overflow safety
    ref_shift = x - np.max(x, axis=-1, keepdims=True)
    ref = np.exp(ref_shift) / np.sum(np.exp(ref_shift), axis=-1, keepdims=True)

    for block_size in (1, 7, 16, 64, 256):
        y = online_softmax_numpy_ref(x, block_size=block_size)
        assert_numerical_close(y, ref, atol=1e-13, rtol=1e-13, label=f"online_softmax_b{block_size}")
        assert_numerical_close(np.sum(y, axis=-1), np.ones(11), atol=1e-13, rtol=1e-13)

    assert online_softmax_flops(512, 1024) == float(5 * 512 * 1024)
    assert online_softmax_bytes(512, 1024, fused=False) == 3.0 * online_softmax_bytes(512, 1024, fused=True)


def test_online_softmax_analytical_backward_vs_finite_diff() -> None:
    rng = np.random.default_rng(103)
    x = rng.standard_normal((5, 19))
    dy = rng.standard_normal((5, 19))

    y = online_softmax_numpy_ref(x, block_size=7)
    dx_analytic = online_softmax_backward_numpy_ref(dy, y)
    dx_fd = _central_finite_diff(
        lambda x_in: float(np.sum(online_softmax_numpy_ref(x_in, block_size=7) * dy)),
        x,
        eps=1e-6,
    )
    rep = assert_numerical_close(
        dx_analytic, dx_fd, atol=1e-9, rtol=1e-8, label="online_softmax_bwd_vs_fd"
    )
    assert rep.max_abs_err < 1e-8


def test_rmsnorm_forward_and_analytical_backward_vs_finite_diff() -> None:
    rng = np.random.default_rng(104)
    x = rng.standard_normal((2, 4, 13))
    weight = rng.uniform(0.5, 2.0, size=(13,))
    dy = rng.standard_normal((2, 4, 13))
    eps = 1e-5

    y = rmsnorm_numpy_ref(x, weight, eps=eps)
    expected = (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * weight
    assert_numerical_close(y, expected, atol=1e-13, rtol=1e-13, label="rmsnorm_fwd")

    dx_analytic, dw_analytic = rmsnorm_backward_numpy_ref(dy, x, weight, eps=eps)
    dx_fd = _central_finite_diff(
        lambda x_in: float(np.sum(rmsnorm_numpy_ref(x_in, weight, eps=eps) * dy)),
        x,
        eps=1e-6,
    )
    dw_fd = _central_finite_diff(
        lambda w_in: float(np.sum(rmsnorm_numpy_ref(x, w_in, eps=eps) * dy)),
        weight,
        eps=1e-6,
    )

    rep_x = assert_numerical_close(dx_analytic, dx_fd, atol=1e-9, rtol=1e-8, label="rmsnorm_dx_vs_fd")
    rep_w = assert_numerical_close(dw_analytic, dw_fd, atol=1e-9, rtol=1e-8, label="rmsnorm_dw_vs_fd")
    assert rep_x.max_abs_err < 1e-8
    assert rep_w.max_abs_err < 1e-8

    assert rmsnorm_flops(64, 128) > 0.0
    assert rmsnorm_bytes(64, 128, fused=False) > 2.5 * rmsnorm_bytes(64, 128, fused=True)


@pytest.mark.parametrize("causal", [False, True])
def test_flash_attention_tiled_equivalence_causal_and_noncausal(causal: bool) -> None:
    rng = np.random.default_rng(105 if causal else 106)
    # Non-power-of-two N and D with asymmetric tile sizes exercise all boundary masking paths
    q = rng.standard_normal((2, 3, 53, 19))
    k = rng.standard_normal((2, 3, 53, 19))
    v = rng.standard_normal((2, 3, 53, 19))

    out_std = standard_attention_numpy_ref(q, k, v, causal=causal)
    out_flash = flash_attention_numpy_ref(q, k, v, causal=causal, block_m=16, block_n=13)
    rep = assert_numerical_close(
        out_flash,
        out_std,
        atol=1e-12,
        rtol=1e-12,
        label=f"flash_vs_standard_causal={causal}",
    )
    assert rep.max_abs_err < 1e-12


def test_flash_attention_hbm_traffic_and_on2_to_on_proof() -> None:
    r_2k = flash_attention_traffic_analysis(1, 8, 2048, 64, causal=False, block_m=128, dtype_bytes=2)
    r_4k = flash_attention_traffic_analysis(1, 8, 4096, 64, causal=False, block_m=128, dtype_bytes=2)

    # Proof of O(N^2) -> O(N) intermediate HBM memory scaling:
    # Doubling N quadruples standard intermediate bytes (4x) but only doubles Flash bytes (2x)
    assert pytest.approx(r_4k.standard_intermediate_bytes / r_2k.standard_intermediate_bytes, rel=1e-9) == 4.0
    assert pytest.approx(r_4k.flash_intermediate_bytes / r_2k.flash_intermediate_bytes, rel=1e-9) == 2.0
    assert r_4k.intermediate_memory_reduction == pytest.approx(4096.0, rel=1e-9)

    # Total HBM traffic reduction for long sequence (N=4096, D=64, B_r=128)
    assert r_4k.hbm_traffic_reduction > 3.5
    assert attention_flops(1, 8, 4096, 64, causal=True) == 0.5 * attention_flops(1, 8, 4096, 64, causal=False)


def test_common_cuda_sources_present() -> None:
    gemm_cu = (REPO_ROOT / "csrc" / "common" / "tiled_gemm.cu").read_text(encoding="utf-8")
    sm_cu = (REPO_ROOT / "csrc" / "common" / "fused_softmax.cu").read_text(encoding="utf-8")
    assert "tiled_gemm_smem_f32_kernel" in gemm_cu
    assert "tiled_gemm_vec4_f32_kernel" in gemm_cu
    assert "float4" in gemm_cu
    assert "fused_online_softmax_f32_kernel" in sm_cu
    assert "__shfl_down_sync" in sm_cu


def test_common_triton_gpu_and_gradcheck() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device not available on this host")

    device = torch.device("cuda")
    torch.manual_seed(42)

    # GEMM
    a = torch.randn((128, 96), device=device, dtype=torch.float32)
    b = torch.randn((96, 112), device=device, dtype=torch.float32)
    c_tri = gemm_triton(a, b)
    c_ref = gemm_numpy_ref(a.cpu().numpy(), b.cpu().numpy())
    assert_numerical_close(c_tri, c_ref, atol=1e-4, rtol=1e-4, label="gemm_triton")

    # Online Softmax + autograd gradcheck
    x_sm = torch.randn((8, 64), device=device, dtype=torch.float32, requires_grad=True)
    y_sm = online_softmax_triton(x_sm)
    assert_numerical_close(
        y_sm, online_softmax_numpy_ref(x_sm.detach().cpu().numpy()), atol=1e-5, rtol=1e-4
    )
    assert torch.autograd.gradcheck(online_softmax_triton, (x_sm,), eps=1e-3, atol=1e-2, rtol=1e-2)

    # RMSNorm + autograd gradcheck
    x_rms = torch.randn((8, 64), device=device, dtype=torch.float32, requires_grad=True)
    w_rms = torch.randn((64,), device=device, dtype=torch.float32, requires_grad=True)
    y_rms = rmsnorm_triton(x_rms, w_rms, eps=1e-5)
    assert_numerical_close(
        y_rms,
        rmsnorm_numpy_ref(x_rms.detach().cpu().numpy(), w_rms.detach().cpu().numpy(), eps=1e-5),
        atol=1e-5,
        rtol=1e-4,
    )
    assert torch.autograd.gradcheck(
        lambda xi, wi: rmsnorm_triton(xi, wi, eps=1e-5),
        (x_rms, w_rms),
        eps=1e-3,
        atol=1e-2,
        rtol=1e-2,
    )

    # FlashAttention-2 causal & non-causal
    q = torch.randn((2, 4, 96, 64), device=device, dtype=torch.float32)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    for causal in (False, True):
        o_tri = flash_attention_triton(q, k, v, causal=causal)
        o_ref = standard_attention_numpy_ref(
            q.cpu().numpy(), k.cpu().numpy(), v.cpu().numpy(), causal=causal
        )
        assert_numerical_close(o_tri, o_ref, atol=1e-4, rtol=1e-4, label=f"flash_triton_{causal}")
