# HPC-Kernels-Lab

> **High-Performance Triton & CUDA C++ Kernels for AI Infrastructure Primitives and Differentiable Scientific/Radar Operators**  
> Built with strict numerical verification (`float64` reference & `torch.autograd.gradcheck`), analytical Roofline modeling, and reproducible GPU benchmarking.

## Repository Scope (Dual-Module Portfolio)

This repository is **100% standalone** and contains no proprietary datasets or domain-private parameters. Every operator follows a disciplined optimization ladder:

`Reference (NumPy/PyTorch) -> Naive Kernel -> Shared-Memory Tiling / Fusion -> Vectorized & Double-Buffered -> Roofline Analysis`

1. **Module A · AI Infrastructure Primitives (`src/hpc_kernels/common/`, `csrc/common/`)**
   - Tiled GEMM (`FP32` / `FP16` Tensor Core)
   - Warp-level Reduction, Fused Softmax & RMSNorm
   - FlashAttention-style tiled online-softmax attention
   - Inference optimization & `torch.compile` / quantization benchmarks
2. **Module B · Differentiable Radar / Scientific Physics Operators (`src/hpc_kernels/diff_sar/`, `csrc/diff_sar/`)**
   - Fused $C^1$ Keys cubic complex interpolation (forward + custom backward `autograd.Function`)
   - Fused time-domain backprojection (BP) imaging operator with zero intermediate HBM materialization
   - Synthetic point-target verification & optional drop-in acceleration backend for differentiable imaging pipelines

## Directory Layout

```text
HPC-Kernels-Lab/
├── src/hpc_kernels/
│   ├── core/          # Kernel registry, Roofline analyzer, numerical/gradcheck harness, timer
│   ├── common/        # Universal AI Infra kernels (Triton / PyTorch / CUDA bindings)
│   └── diff_sar/      # Desensitized differentiable radar physics kernels
├── csrc/              # CUDA C++20 & PyBind11 native kernels + CMakeLists.txt
├── benchmarks/        # Reproducible latency & Roofline benchmark reports
├── docs/              # Engineering ladder, Roofline methodology, architecture notes
├── scripts/
│   ├── gate_check.py          # Lint + unit tests + decoupling audit
│   └── run_h100_benchmarks.sh # Reproducible H100 latency + Nsight Compute profiling template
└── tests/             # Core harness tests, decoupling guard, per-kernel numerical tests
```

## Quick Start

```bash
pip install -e ".[dev]"
python scripts/gate_check.py
```

On an NVIDIA GPU host (e.g., H100 PCIe/SXM5):

```bash
pip install -e ".[dev,gpu]"
bash scripts/run_h100_benchmarks.sh
```

## Roadmap Status

- [x] Core harness: `KernelRegistry`, Roofline model (`H100_PCIE`, `H100_SXM5`, `A100_80GB`, `RTX_4090`), numerical/gradcheck verifier, Markdown benchmark table generator, CI & strict decoupling gate
- [ ] Module A v0.1: Tiled GEMM, Fused Softmax/RMSNorm, FlashAttention-2 (Triton + CUDA C++)
- [ ] Module B v0.1: Fused Keys Cubic Complex Interpolation & Differentiable Time-Domain BP (Forward + Backward)
- [ ] Profiling & Architecture Notes: H100 `ncu` Roofline plots & CUDA-to-Ascend C tiling/pipeline mapping note
