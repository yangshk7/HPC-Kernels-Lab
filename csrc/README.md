# Native CUDA C++ & Ascend C Kernels (`csrc/`)

Implemented native CUDA C++20 targets (10 `.cu` modules, 18 CUDA launchers compiled when `-DHPC_KERNELS_ENABLE_CUDA=ON`) plus Ascend C Da Vinci NPU kernels (`csrc/ascendc/`):

- `csrc/common/tiled_gemm.cu` (`hpc_kernels_common_cuda`):
  - `tiled_gemm_smem_f32_kernel` / `tiled_gemm_vec4_f32_kernel`: `32x32` padded SMEM & `float4` 2D register-blocked FP32 GEMM.
- `csrc/common/fused_softmax.cu` (`hpc_kernels_common_cuda`):
  - `fused_online_softmax_f32_kernel` & `fused_rmsnorm_f32_kernel`: Warp-shuffle (`__shfl_down_sync`) Online Softmax and RMSNorm.
- `csrc/common/fused_rope_swiglu.cu` (`hpc_kernels_common_cuda`):
  - Half-split RoPE forward/backward and vectorized SwiGLU forward/backward.
- `csrc/common/int8_gemm.cu` (`hpc_kernels_common_cuda`):
  - Tiled `__dp4a` W8A8 INT8 GEMM with per-channel dequantization.
- `csrc/common/paged_attention.cu` (`hpc_kernels_common_cuda`):
  - Warp-reduced block-table KV-cache PagedAttention decode with GQA.
- `csrc/common/fp8_gemm.cu` (`hpc_kernels_common_cuda`):
  - DeepSeek-V3 style block-scaled FP8 (E4M3FN) GEMM.
- `csrc/common/flash_decoding.cu` (`hpc_kernels_common_cuda`):
  - 2-stage Split-K parallel decode attention (`launch_flash_decoding_splitk_f32` + `launch_flash_decoding_reduce_f32`) with warp-shuffle online-softmax and exact LSE reduction.
- `csrc/diff_sar/fused_keys_cubic.cu` (`hpc_kernels_diff_sar_cuda`):
  - Register-fused $C^1$ Keys cubic (`a = -0.5`) complex interpolation forward/backward.
- `csrc/diff_sar/fused_bp.cu` (`hpc_kernels_diff_sar_cuda`):
  - Shared-memory APC trajectory tiling + `sincosf` fused time-domain BP forward/backward.
- `csrc/diff_sar/weighted_laplacian.cu` (`hpc_kernels_diff_sar_cuda`):
  - Halo-tiled SMEM 2D weighted Neumann Laplacian stencil.
- `csrc/ascendc/` (`fused_rmsnorm_ascendc.cpp`, `fused_keys_cubic_ascendc.cpp`):
  - Cross-architecture Ascend C Da Vinci kernels with double-buffered (`BUFFER_NUM = 2`) `TPipe` / `TQue` / `TBuf` 256 KB Unified Buffer pipelines.

## Build on a CUDA Host

```bash
cmake -S csrc -B build/csrc -DHPC_KERNELS_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="80;89;90"
cmake --build build/csrc -j
```
