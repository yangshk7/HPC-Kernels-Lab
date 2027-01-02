# Ascend C (Da Vinci NPU) Design Notes (`docs/ascend_design_notes/`)

> **Design Notes Only — Uncompiled (no CANN hardware verification).**  
> **NVIDIA CUDA C++ / Triton is the primary compiled, self-tested, and benchmarked backend of HPC-Kernels-Lab.**  
> The `.cpp` files in this directory are uncompiled cross-architecture design studies illustrating how the first-principles optimization ladder in [`docs/CUDA_VS_ASCENDC_MAPPING.md`](../CUDA_VS_ASCENDC_MAPPING.md) maps onto Huawei Ascend 910B Da Vinci AI Core primitives (`TPipe` / `TQue` / `TBuf` / 256 KB Unified Buffer). They have **not** been compiled or executed on CANN NPU hardware.

## Contained Design Studies

- **`fused_rmsnorm_ascendc.cpp`** (Module A · AI Infra):
  - Vector-unit fused RMSNorm using `AscendC::TPipe`, double-buffered (`BUFFER_NUM = 2`) `TQue<QuePosition::VECIN>` / `TQue<QuePosition::VECOUT>` queues, `TBuf<TPosition::VECCALC>` scratchpads, and 3-stage `CopyIn -> Compute -> CopyOut` overlapping MTE2/MTE3 DMA with Vector `Mul`, `ReduceSum`, `Rsqrt`, and `Muls`.
- **`fused_keys_cubic_ascendc.cpp`** (Module B · Differentiable Radar/Scientific Physics):
  - Register/UB-fused $C^1$ Keys cubic (`a = -0.5`) 1D complex interpolation evaluating polynomial weights $w_0(t)\dots w_3(t)$ and 4-tap complex weighted accumulation entirely inside the 256 KB Unified Buffer (UB) via Vector `Mul`, `Muls`, `Add`, `Adds`, and `Sub` with zero intermediate HBM materialization.

## Companion Analytical Models (Intact in `src/hpc_kernels/core/`)

- `ASCEND_910B` Roofline preset: [`src/hpc_kernels/core/roofline.py`](../../src/hpc_kernels/core/roofline.py)
- 256 KB Unified Buffer (UB) 32-byte alignment & tiling analyzer (`analyze_ascend_ub_tiling`): [`src/hpc_kernels/core/ascend_tiling.py`](../../src/hpc_kernels/core/ascend_tiling.py)

## Reference CANN Compilation Command (Unverified Locally)

```bash
# Requires Huawei CANN Toolkit (>= 7.0 / 8.0) with Ascend C compiler (ccec / bisheng)
source /usr/local/Ascend/ascend-toolkit/set_env.sh
ccec -x cce --cce-aicore-arch=dav-c220-vec -O2 \
  -I${ASCEND_HOME_PATH}/include/ascendc \
  docs/ascend_design_notes/fused_rmsnorm_ascendc.cpp -c -o fused_rmsnorm_ascendc.o
ccec -x cce --cce-aicore-arch=dav-c220-vec -O2 \
  -I${ASCEND_HOME_PATH}/include/ascendc \
  docs/ascend_design_notes/fused_keys_cubic_ascendc.cpp -c -o fused_keys_cubic_ascendc.o
```
