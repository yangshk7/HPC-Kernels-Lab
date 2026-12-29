# HPC-Kernels-Lab

> **High-Performance Triton & CUDA C++ Kernels for AI Infrastructure Primitives and Differentiable Scientific/Radar Operators**  
> Built with strict numerical verification (`float64` reference & `torch.autograd.gradcheck`), analytical Roofline modeling, and reproducible GPU benchmarking.

## Repository Scope (Dual-Module Portfolio)

This repository is **100% standalone** and contains no proprietary datasets or domain-private parameters. Every operator follows a disciplined optimization ladder:

`Reference (NumPy/PyTorch) -> Naive Kernel -> Shared-Memory Tiling / Fusion -> Vectorized & Double-Buffered -> Roofline Analysis`

1. **Module A · AI Infrastructure Primitives (`src/hpc_kernels/common/`, `csrc/common/`)**
   - Tiled GEMM (`FP32` / `FP16` Tensor Core, SMEM + `float4` vectorization)
   - Warp-level Reduction, Fused Online Softmax & RMSNorm
   - FlashAttention-2 tiled online-softmax attention
   - **v0.2**: Fused Half-Split **RoPE** & Vectorized **SwiGLU** (forward + exact analytical backward)
   - **v0.2**: Per-Channel Symmetric **INT8 Quantization**, **W8A16** Weight-Only Decode & **`__dp4a` W8A8 INT8 GEMM**
   - **v0.3**: **PagedAttention** KV-Cache Block-Table GQA Decode & DeepSeek-V3 Style **FP8 (E4M3FN) Block-Scaled GEMM**
2. **Module B · Differentiable Radar / Scientific Physics Operators (`src/hpc_kernels/diff_sar/`, `csrc/diff_sar/`)**
   - Fused $C^1$ Keys cubic complex interpolation (forward + custom backward `autograd.Function`)
   - Fused time-domain backprojection (BP) imaging operator with zero intermediate HBM materialization
   - **v0.3**: Generic Halo-Tiled **2D Weighted Neumann Laplacian** & **Masked DCT-PCG Poisson Solver** (self-adjoint elliptic PDE primitive)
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

## Verified v0.3 Analytical Roofline Highlights (NVIDIA H100 PCIe 80GB)

Run `python benchmarks/run_benchmarks.py` on any CPU host (or `bash scripts/run_h100_benchmarks.sh` on GPU for live Triton/CUDA timings):

| Operator Fusion / Quantization / Serving | Problem Size | Baseline | Optimized | Gain / Reduction | Roofline Impact |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **PagedAttention KV-Cache vs. Static** | `B=32, H=32/8, avg=512/4096` | 512.0 MB | 64.0 MB | **8.00× capacity** | Zero external fragmentation |
| **FP8 E4M3FN Block GEMM vs. FP16** | `2048 × 4096 × 4096` (`128` blk) | 0.0909 ms | 0.0454 ms | **2.00× speedup** | Hopper FP8 Tensor Core |
| **Fused SwiGLU vs. Eager** | `4096 × 11008` (FP16) | 602.0 MB | 258.0 MB | **2.33× HBM cut** | `2.33×` memory-bound speedup |
| **Fused RoPE vs. Eager** | `T=4096, H=32, D=128` (FP16) | 193.0 MB | 65.0 MB | **2.97× HBM cut** | `2.97×` memory-bound speedup |
| **W8A16 INT8 vs. FP16 Decode** | `M=1, N=4096, K=4096` | 32.02 MB | 16.03 MB | **2.00× HBM cut** | `2.00×` memory-bound decode |
| **FlashAttention-2 vs. Standard** | `N=4096` (causal, `D=64`) | 1040.1 MB | 140.1 MB | **7.42× HBM cut** | $O(N^2) \to O(N)$ scratch |
| **2D Weighted Laplacian SMEM Halo** | `1024 × 1024` (FP32, `16×16`) | 44.0 MB/it | 21.1 MB/it | **2.09× HBM cut** | Self-adjoint PDE stencil |
| **Fused Keys-Cubic BP vs. Gather BP** | `Na=1024, Nr=2048, 512×512` | 47637.0 MB | 21.01 MB | **2267.2× HBM cut** | `memory-bound → compute-bound` |

> *Note: Live H100 CUDA/Triton latency measurements are pending execution on a Linux GPU host (`python setup_cuda.py build_ext --inplace && bash scripts/run_h100_benchmarks.sh`); all CPU `float64` oracles, closed-form analytical backward passes (`rel_l2 < 1e-7`), bit-exact FP8 E4M3FN codec, 16-launcher C++/CUDA binding audit, and Roofline formulas are verified in CI.*

## Roadmap Status

- [x] Core harness: `KernelRegistry`, Roofline model (`H100_PCIE`, `H100_SXM5`, `A100_80GB`, `RTX_4090`), numerical/gradcheck verifier, Markdown benchmark table generator, CI & strict AST decoupling gate
- [x] Module A v0.1: Tiled GEMM (`gemm.py`, `tiled_gemm.cu`), Fused Online Softmax & RMSNorm (`fused_norm_softmax.py`, `fused_softmax.cu`), FlashAttention-2 (`flash_attention.py`)
- [x] Module A v0.2: Fused Half-Split RoPE & Vectorized SwiGLU (`rope_swiglu.py`, `fused_rope_swiglu.cu`), Per-Channel Symmetric INT8 Quantization & `__dp4a` W8A8/W8A16 GEMM (`quant_gemm.py`, `int8_gemm.cu`)
- [x] Module A v0.3: **PagedAttention** KV-Cache Block-Table GQA Decode (`paged_attention.py`, `paged_attention.cu`) & DeepSeek-V3 Style **FP8 E4M3FN Block-Scaled GEMM** (`fp8_gemm.py`, `fp8_gemm.cu`)
- [x] Module B v0.1–v0.3: Fused $C^1$ Keys Cubic Interpolation (`cubic_interp.py`, `fused_keys_cubic.cu`), Differentiable Time-Domain BP (`backprojection.py`, `fused_bp.cu`), and Halo-Tiled **2D Weighted Neumann Laplacian + Masked DCT-PCG Poisson** (`weighted_poisson.py`, `weighted_laplacian.cu`)
- [x] Native PyBind11 / PyTorch CUDA Extension Builder (`csrc/bindings.cpp`, `setup_cuda.py`, `csrc/CMakeLists.txt` covering all **16 CUDA launchers across 9 `.cu` modules**)
- [x] Architecture Notes: [ARCHITECTURE.md](docs/ARCHITECTURE.md) & [CUDA_VS_ASCENDC_MAPPING.md](docs/CUDA_VS_ASCENDC_MAPPING.md)
- [ ] Live H100 `ncu` Roofline Measurements & Prebuilt Extension Wheels
