# Native CUDA C++ Kernels (`csrc/`)

CUDA-first native C++20 / CUDA C++17 targets (**10 `.cu` modules, 18 CUDA launchers** exposed to Python via `csrc/bindings.cpp` as `hpc_kernels._cuda_ext` and buildable via `setup_cuda.py` or CMake `-DHPC_KERNELS_ENABLE_CUDA=ON`):

- `csrc/common/tiled_gemm.cu` (`hpc_kernels_common_cuda`):
  - `launch_tiled_gemm_f32` / `launch_tiled_gemm_vec4_f32`: `32x32` padded SMEM & `float4` 2D register-blocked FP32 GEMM.
- `csrc/common/fused_softmax.cu` (`hpc_kernels_common_cuda`):
  - `launch_fused_online_softmax_f32` & `launch_fused_rmsnorm_f32`: Warp-shuffle (`__shfl_down_sync`) Online Softmax and RMSNorm.
- `csrc/common/fused_rope_swiglu.cu` (`hpc_kernels_common_cuda`):
  - `launch_fused_rope_fwd_f32` / `launch_fused_rope_bwd_f32` and `launch_fused_swiglu_fwd_f32` / `launch_fused_swiglu_bwd_f32`.
- `csrc/common/int8_gemm.cu` (`hpc_kernels_common_cuda`):
  - `launch_int8_gemm_dp4a`: Tiled `__dp4a` W8A8 INT8 GEMM with per-channel dequantization.
- `csrc/common/paged_attention.cu` (`hpc_kernels_common_cuda`):
  - `launch_paged_attention_f32`: Warp-reduced block-table KV-cache PagedAttention decode with GQA.
- `csrc/common/fp8_gemm.cu` (`hpc_kernels_common_cuda`):
  - `launch_fp8_block_gemm_f32`: DeepSeek-V3 style block-scaled FP8 (E4M3FN) GEMM.
- `csrc/common/flash_decoding.cu` (`hpc_kernels_common_cuda`):
  - `launch_flash_decoding_splitk_f32` & `launch_flash_decoding_reduce_f32`: 2-stage Split-K parallel decode attention with warp-shuffle online-softmax and exact LSE reduction.
- `csrc/diff_sar/fused_keys_cubic.cu` (`hpc_kernels_diff_sar_cuda`):
  - `launch_fused_keys_cubic_fwd_f32` / `launch_fused_keys_cubic_bwd_f32`: Register-fused $C^1$ Keys cubic (`a = -0.5`) complex interpolation forward/backward.
- `csrc/diff_sar/fused_bp.cu` (`hpc_kernels_diff_sar_cuda`):
  - `launch_fused_bp_fwd_f32` / `launch_fused_bp_bwd_f32`: Shared-memory APC trajectory tiling + `sincosf` fused time-domain BP forward/backward.
- `csrc/diff_sar/weighted_laplacian.cu` (`hpc_kernels_diff_sar_cuda`):
  - `launch_weighted_laplacian_2d_f32`: Halo-tiled SMEM 2D weighted Neumann Laplacian stencil.

> *Note: Uncompiled Ascend C Da Vinci NPU design studies were demoted out of `csrc/` into [`docs/ascend_design_notes/`](../docs/ascend_design_notes/README.md) in v0.5 so `csrc/` strictly contains the compiled & GPU-verified CUDA backend.*

## Build on an NVIDIA CUDA Host (PyTorch Extension & CMake)

```bash
# 1. PyTorch C++/CUDA extension (recommended; honors TORCH_CUDA_ARCH_LIST)
TORCH_CUDA_ARCH_LIST="9.0" python setup_cuda.py build_ext --inplace
python scripts/gpu_selftest.py

# 2. Standalone CMake static libraries
cmake -S csrc -B build/csrc -DHPC_KERNELS_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="80;89;90"
cmake --build build/csrc -j
```
