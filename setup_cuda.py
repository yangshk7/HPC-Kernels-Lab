"""Optional PyTorch CUDA C++20 extension builder for GPU hosts.

Usage on an NVIDIA GPU host (Ampere A100 / Ada RTX 4090 / Hopper H100):
    TORCH_CUDA_ARCH_LIST="9.0" python setup_cuda.py build_ext --inplace
"""

from __future__ import annotations

import os
from pathlib import Path

from setuptools import setup

ROOT = Path(__file__).resolve().parent

CUDA_SOURCES = [
    "csrc/bindings.cpp",
    "csrc/common/tiled_gemm.cu",
    "csrc/common/fused_softmax.cu",
    "csrc/common/fused_rope_swiglu.cu",
    "csrc/common/int8_gemm.cu",
    "csrc/common/paged_attention.cu",
    "csrc/common/fp8_gemm.cu",
    "csrc/common/flash_decoding.cu",
    "csrc/diff_sar/fused_keys_cubic.cu",
    "csrc/diff_sar/fused_bp.cu",
    "csrc/diff_sar/weighted_laplacian.cu",
]


def build_extension() -> None:
    try:
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension
    except ImportError as exc:
        raise RuntimeError(
            "Building the native CUDA extension requires PyTorch with CUDA toolkit installed."
        ) from exc

    # Honor explicit TORCH_CUDA_ARCH_LIST (e.g. "9.0" on H100); fallback to Ampere/Ada/Hopper.
    arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST", "").strip() or "8.0;8.9;9.0"
    os.environ["TORCH_CUDA_ARCH_LIST"] = arch_list

    # Note: intentionally omit --use_fast_math so sincosf(wavenumber * R) in SAR BP
    # retains full Payne-Hanek range reduction instead of hardware SFU __sincosf drift.
    ext = CUDAExtension(
        name="hpc_kernels._cuda_ext",
        sources=CUDA_SOURCES,
        extra_compile_args={
            "cxx": ["-O3", "-std=c++20"],
            "nvcc": [
                "-O3",
                "-std=c++17",
                "--expt-relaxed-constexpr",
                "-lineinfo",
            ],
        },
    )
    setup(
        name="hpc-kernels-cuda-ext",
        version="0.5.0",
        package_dir={"": "src"},
        packages=["hpc_kernels"],
        ext_modules=[ext],
        cmdclass={"build_ext": BuildExtension},
    )


if __name__ == "__main__":
    build_extension()
