# Ascend C (Da Vinci NPU) Kernels (`csrc/ascendc/`)

Cross-architecture Ascend C implementations for **Huawei Ascend 910B (Da Vinci AI Core)** demonstrating the exact first-principles mapping documented in [`docs/CUDA_VS_ASCENDC_MAPPING.md`](../../docs/CUDA_VS_ASCENDC_MAPPING.md):

- **`fused_rmsnorm_ascendc.cpp`** (Module A · AI Infra):
  - Vector-unit fused RMSNorm using `AscendC::TPipe`, double-buffered (`BUFFER_NUM = 2`) `TQue<QuePosition::VECIN>` / `TQue<QuePosition::VECOUT>` queues, `TBuf<TPosition::VECCALC>` scratchpads, and 3-stage `CopyIn -> Compute -> CopyOut` overlapping MTE2/MTE3 DMA with Vector `Mul`, `ReduceSum`, `Rsqrt`, and `Muls`.
- **`fused_keys_cubic_ascendc.cpp`** (Module B · Differentiable Radar/Scientific Physics):
  - Register/UB-fused $C^1$ Keys cubic (`a = -0.5`) 1D complex interpolation evaluating polynomial weights $w_0(t)\dots w_3(t)$ and 4-tap complex weighted accumulation entirely inside the 256 KB Unified Buffer (UB) via Vector `Mul`, `Muls`, `Add`, `Adds`, and `Sub` with zero intermediate HBM materialization.

## Unified Buffer (UB) Tiling & 32-Byte Alignment

Every Ascend C DMA transfer (`DataCopy`) and Vector SIMD instruction operates on 32-byte aligned blocks inside each AI Core's 256 KB Unified Buffer (UB). Use the companion Python analyzer [`src/hpc_kernels/core/ascend_tiling.py`](../../src/hpc_kernels/core/ascend_tiling.py) (`analyze_ascend_ub_tiling`) to verify double-buffered UB capacity before deploying tiling parameters.

## Compilation on an Ascend 910B CANN Host

```bash
# Requires Huawei CANN Toolkit (>= 7.0 / 8.0) with Ascend C compiler (ccec / bisheng)
source /usr/local/Ascend/ascend-toolkit/set_env.sh
ccec -x cce --cce-aicore-arch=dav-c220-vec -O2 \
  -I${ASCEND_HOME_PATH}/include/ascendc \
  csrc/ascendc/fused_rmsnorm_ascendc.cpp -c -o fused_rmsnorm_ascendc.o
ccec -x cce --cce-aicore-arch=dav-c220-vec -O2 \
  -I${ASCEND_HOME_PATH}/include/ascendc \
  csrc/ascendc/fused_keys_cubic_ascendc.cpp -c -o fused_keys_cubic_ascendc.o
```
