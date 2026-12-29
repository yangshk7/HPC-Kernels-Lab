# Engineering Architecture & Optimization Ladder

## 1. Kernel Optimization Ladder
Every operator added to `HPC-Kernels-Lab` progresses through auditable stages:

1. **Stage 0 — Reference Oracle (`numpy_ref` / `torch_ref`)**: Readable `float64` mathematical specification used as the ground-truth oracle.
2. **Stage 1 — Baseline GPU Kernel (`triton` / `cuda_cpp`)**: Functional GPU implementation passing `compare_arrays` and (where differentiable) `torch.autograd.gradcheck`.
3. **Stage 2 — Memory & Fusion Optimization**: Eliminate intermediate HBM allocations via operator fusion, coalesced global loads, shared-memory tiling, and warp-level reductions.
4. **Stage 3 — Compute & Pipeline Saturation**: Vectorized loads (`float4`), register blocking, double buffering, and Tensor Core utilization where applicable.
5. **Stage 4 — Roofline Verification**: Compare achieved TFLOP/s and HBM GB/s against analytical Roofline ceilings (`hpc_kernels.core.roofline`) and `ncu` hardware counters.

## 2. Optional Cross-Accelerator Mapping (Future Note)
Because explicit tiling, on-chip SRAM reuse, double-buffered DMA pipelines, and Roofline bottleneck analysis are architecture-agnostic principles, future docs may include a conceptual mapping between CUDA/Triton optimizations and Ascend C (Da Vinci UB tiling + 3-stage `CopyIn -> Compute -> CopyOut` pipelines) for representative kernels.
