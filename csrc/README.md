# Native CUDA C++ Kernels (`csrc/`)

Implemented native CUDA C++ targets (compiled when `-DHPC_KERNELS_ENABLE_CUDA=ON`):

- `csrc/common/tiled_gemm.cu` (`hpc_kernels_common_cuda`):
  - `tiled_gemm_smem_f32_kernel`: `32x32` shared-memory tiled FP32 GEMM with `+1` padding to eliminate 32-way SMEM bank conflicts.
  - `tiled_gemm_vec4_f32_kernel`: `float4` (128-bit) vectorized global loads with `64x64x16` block tiling and `4x4` 2D register blocking.
- `csrc/common/fused_softmax.cu` (`hpc_kernels_common_cuda`):
  - `fused_online_softmax_f32_kernel`: Single-kernel Online Softmax using associative `(max, sum)` warp-shuffle (`__shfl_down_sync`) reductions.
  - `fused_rmsnorm_f32_kernel`: Warp-shuffle fused RMSNorm.
- `csrc/diff_sar/fused_keys_cubic.cu` (`hpc_kernels_diff_sar_cuda`):
  - `fused_keys_cubic_fwd_f32_kernel` / `fused_keys_cubic_bwd_f32_kernel`: Register-fused $C^1$ Keys cubic (`a = -0.5`) complex interpolation eliminating intermediate 8x gather HBM allocations.
- `csrc/diff_sar/fused_bp.cu` (`hpc_kernels_diff_sar_cuda`):
  - `fused_bp_fwd_f32_kernel`: Shared-memory APC trajectory tiling + `__ldg` echo taps + `sincosf` phase demodulation + register accumulation (zero intermediate `(Na, K)` HBM writes).
  - `fused_bp_bwd_f32_kernel`: Exact trajectory & echo backward with warp-shuffle atomic-free reduction for `grad_apc_pos`.

## Build on a CUDA Host

```bash
cmake -S csrc -B build/csrc -DHPC_KERNELS_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="80;89;90"
cmake --build build/csrc -j
```
