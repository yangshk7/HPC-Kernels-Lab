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

## Verified v0.1 Analytical Roofline Highlights (NVIDIA H100 PCIe 80GB, FP32)

Run `python benchmarks/run_benchmarks.py` on any CPU host (or `bash scripts/run_h100_benchmarks.sh` on GPU for live Triton/CUDA timings):

| Operator Fusion | Problem Size | Naive HBM Traffic | Fused Compulsory HBM | HBM Reduction | Roofline Regime Shift |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **FlashAttention-2 vs. Standard** | `N=4096` (causal, `D=64`) | 1040.1 MB | 140.1 MB | **7.42×** | $O(N^2) \to O(N)$ scratch |
| **Fused Keys-Cubic BP vs. Gather BP** | `Na=256, Nr=1024, 128×128` | 746.3 MB | 2.32 MB | **322.3×** | `memory-bound → compute-bound` |
| **Fused Keys-Cubic BP vs. Gather BP** | `Na=512, Nr=1024, 256×256` | 5957.3 MB | 5.26 MB | **1133.5×** | `memory-bound → compute-bound` |
| **Fused Keys-Cubic BP vs. Gather BP** | `Na=1024, Nr=2048, 512×512` | 47637.0 MB | 21.01 MB | **2267.2×** | `memory-bound → compute-bound` |

> *Note: Live H100 CUDA/Triton latency measurements are pending execution on a Linux GPU host; all CPU `float64` oracles, closed-form analytical backward passes (verified against central finite differences to `rel_l2 < 1e-7`), and Roofline formulas are verified in CI.*

## Roadmap Status

- [x] Core harness: `KernelRegistry`, Roofline model (`H100_PCIE`, `H100_SXM5`, `A100_80GB`, `RTX_4090`), numerical/gradcheck verifier, Markdown benchmark table generator, CI & strict AST decoupling gate
- [x] Module A v0.1: Tiled GEMM (`gemm.py`, `tiled_gemm.cu`), Fused Online Softmax & RMSNorm (`fused_norm_softmax.py`, `fused_softmax.cu`), FlashAttention-2 (`flash_attention.py`)
- [x] Module B v0.1: Fused $C^1$ Keys Cubic Complex Interpolation (`cubic_interp.py`, `fused_keys_cubic.cu`) & Differentiable Time-Domain BP (`backprojection.py`, `fused_bp.cu`) with exact forward & analytical backward passes
- [x] Architecture Notes: [ARCHITECTURE.md](docs/ARCHITECTURE.md) & [CUDA_VS_ASCENDC_MAPPING.md](docs/CUDA_VS_ASCENDC_MAPPING.md) (Shared-Memory Tiling / Warp Shuffle ↔ Da Vinci UB Tiling / 3-stage Double Buffering)
- [ ] Live H100 `ncu` Roofline Measurements & PyBind11/Torch extension wheels
