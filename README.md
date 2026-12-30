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
   - **v0.4**: **FlashDecoding** 2-Stage Split-K Parallel Decode Attention (GQA + SM Occupancy/Stage-2 Overhead Model + Triton & CUDA C++20 kernels)
2. **Module B · Differentiable Radar / Scientific Physics Operators (`src/hpc_kernels/diff_sar/`, `csrc/diff_sar/`)**
   - Fused $C^1$ Keys cubic complex interpolation (forward + custom backward `autograd.Function`)
   - Fused time-domain backprojection (BP) imaging operator with zero intermediate HBM materialization
   - **v0.3**: Generic Halo-Tiled **2D Weighted Neumann Laplacian** & **Masked DCT-PCG Poisson Solver** (self-adjoint elliptic PDE primitive)
   - Synthetic point-target verification & optional drop-in acceleration backend for differentiable imaging pipelines
3. **Cross-Architecture & Runtime Primitives (`src/hpc_kernels/core/`, `csrc/ascendc/`)**
   - **v0.4**: **Huawei Ascend 910B (Da Vinci NPU)** Roofline preset, 256 KB Unified Buffer (`UB`) 32-byte DMA tiling analyzer (`ascend_tiling.py`), and native **Ascend C** double-buffered (`BUFFER_NUM = 2`) kernels (`fused_rmsnorm_ascendc.cpp`, `fused_keys_cubic_ascendc.cpp`)
   - **v0.4**: **CUDA Graph** static-shape capture/replay wrapper (`CudaGraphRunner` with CPU eager fallback) & host launch-overhead amortization analyzer (`cuda_graph.py`)

## Directory Layout

```text
HPC-Kernels-Lab/
├── src/hpc_kernels/
│   ├── core/          # Kernel registry, Roofline (H100/A100/4090/Ascend 910B), UB tiling, CUDA Graph, verifier
│   ├── common/        # Universal AI Infra kernels (Triton / PyTorch / CUDA bindings)
│   └── diff_sar/      # Desensitized differentiable radar physics kernels
├── csrc/
│   ├── common/        # Native CUDA C++20 Module A kernels (7 .cu modules)
│   ├── diff_sar/      # Native CUDA C++20 Module B kernels (3 .cu modules)
│   ├── ascendc/       # Native Ascend C (Da Vinci NPU) double-buffered UB kernels (2 .cpp modules)
│   └── bindings.cpp   # PyBind11 / PyTorch extension exposing all 18 CUDA launchers
├── benchmarks/        # Reproducible CPU, analytical Roofline, and optional GPU benchmark runner
├── docs/              # Engineering ladder, Roofline methodology, CUDA vs. Ascend C mapping
├── scripts/
│   ├── gate_check.py          # Lint + unit tests + decoupling & pure-NumPy CI audit
│   └── run_h100_benchmarks.sh # Reproducible H100 latency + Nsight Compute profiling template
└── tests/             # Core harness tests, decoupling/zero-scipy guard, v0.1–v0.4 numerical tests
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

## Verified v0.4 Analytical Roofline, Occupancy & Amortization Highlights

Run `python benchmarks/run_benchmarks.py --iters 8 --warmup 2` on any CPU host (or `bash scripts/run_h100_benchmarks.sh` on GPU for live Triton/CUDA timings). All entries below are **exact analytical Roofline / HBM / occupancy / amortization projections** (not fabricated GPU measurements); local CPU oracle execution is verified separately (`common/flash_decoding/numpy_ref` `B=1, H=8/2, S=256, K=8`: `2.054 ms` median on Windows/AMD64 CPU):

| Operator Fusion / Quantization / Serving / Cross-Arch | Problem Size / Config | Baseline | Optimized | Gain / Utilization | Roofline / Arch Impact |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **FlashDecoding Split-K (H100 PCIe)** | `B=1, H=8/2, S=4096, D=128, K=16` | 143.1 GB/s (7.0% SM) | 1976.3 GB/s (100% SM) | **13.81× BW speedup** | Saturates 114 SMs (3.2% Stg-2) |
| **FlashDecoding Split-K (Ascend 910B)** | `B=1, H=8/2, S=4096, D=128, K=4` | 400.0 GB/s (33.3% Core) | 1190.6 GB/s (100% Core) | **2.98× BW speedup** | Saturates 24 Da Vinci AI Cores |
| **Ascend 910B FP16 Cube Roofline** | `4096 × 4096 × 4096` (FP16) | Ridge 266.7 FLOP/B | AI 1365.3 FLOP/B (0.4295 ms) | **320 TFLOP/s** | Compute-bound Cube pipeline |
| **Ascend 910B UB Tiling (RMSNorm / Cubic)** | `4096` / `1024` FP32 (`BUFFER_NUM=2`) | 256.0 KB UB cap | 128.0 KB / 104.0 KB | **50.0% / 40.6% UB** | 32-byte aligned ping-pong TQue |
| **CUDA Graph Launch Amortization** | `120 kernels × 2.0 μs` (`6→12 μs`) | 960.0 μs (75.0% launch) | 252.0 μs (4.8% launch) | **3.81× step speedup** | `60.0×` host launch reduction |
| **PagedAttention KV-Cache vs. Static** | `B=32, H=32/8, avg=512/4096` | 512.0 MB | 64.0 MB | **8.00× capacity** | Zero external fragmentation |
| **FP8 E4M3FN Block GEMM vs. FP16** | `2048 × 4096 × 4096` (`128` blk) | 0.0909 ms | 0.0454 ms | **2.00× speedup** | Hopper FP8 Tensor Core |
| **Fused SwiGLU vs. Eager** | `4096 × 11008` (FP16) | 602.0 MB | 258.0 MB | **2.33× HBM cut** | `2.33×` memory-bound speedup |
| **Fused RoPE vs. Eager** | `T=4096, H=32, D=128` (FP16) | 193.0 MB | 65.0 MB | **2.97× HBM cut** | `2.97×` memory-bound speedup |
| **W8A16 INT8 vs. FP16 Decode** | `M=1, N=4096, K=4096` | 32.02 MB | 16.03 MB | **2.00× HBM cut** | `2.00×` memory-bound decode |
| **FlashAttention-2 vs. Standard** | `N=4096` (causal, `D=64`) | 1040.1 MB | 140.1 MB | **7.42× HBM cut** | $O(N^2) \to O(N)$ scratch |
| **2D Weighted Laplacian SMEM Halo** | `1024 × 1024` (FP32, `16×16`) | 44.00 MB/it | 21.06 MB/it | **2.09× HBM cut** | Self-adjoint PDE stencil |
| **Fused Keys-Cubic BP vs. Gather BP** | `Na=1024, Nr=2048, 512×512` | 47637.0 MB | 21.01 MB | **2267.2× HBM cut** | `memory-bound → compute-bound` |

> *Note: Live NVIDIA H100 CUDA/Triton and Huawei Ascend 910B CANN execution timings are GPU/NPU-pending (`torch`/`triton` optional; run `python setup_cuda.py build_ext --inplace && bash scripts/run_h100_benchmarks.sh` on a Linux GPU host or compile `csrc/ascendc/*.cpp` with `ccec` on a CANN host). All CPU `float64` oracles, closed-form analytical backward passes (`rel_l2 < 1e-7`), bit-exact FP8 E4M3FN codec, 2-stage Split-K FlashDecoding (`< 1e-12`), 18-launcher CUDA binding audit, Ascend C static audit, zero-`scipy` pure-NumPy CI guard, and Roofline formulas are verified in CI.*

## Roadmap Status

- [x] Core harness: `KernelRegistry`, Roofline model (`H100_PCIE`, `H100_SXM5`, `A100_80GB`, `RTX_4090`, `ASCEND_910B`), Ascend UB tiling analyzer (`ascend_tiling.py`), CUDA Graph capture wrapper & amortization model (`cuda_graph.py`), numerical/gradcheck verifier, Markdown benchmark table generator, CI & strict AST decoupling + zero-`scipy` gate
- [x] Module A v0.1: Tiled GEMM (`gemm.py`, `tiled_gemm.cu`), Fused Online Softmax & RMSNorm (`fused_norm_softmax.py`, `fused_softmax.cu`), FlashAttention-2 (`flash_attention.py`)
- [x] Module A v0.2: Fused Half-Split RoPE & Vectorized SwiGLU (`rope_swiglu.py`, `fused_rope_swiglu.cu`), Per-Channel Symmetric INT8 Quantization & `__dp4a` W8A8/W8A16 GEMM (`quant_gemm.py`, `int8_gemm.cu`)
- [x] Module A v0.3: **PagedAttention** KV-Cache Block-Table GQA Decode (`paged_attention.py`, `paged_attention.cu`) & DeepSeek-V3 Style **FP8 E4M3FN Block-Scaled GEMM** (`fp8_gemm.py`, `fp8_gemm.cu`)
- [x] Module A v0.4: **FlashDecoding** 2-Stage Split-K Parallel Decode Attention (`flash_decoding.py`, `flash_decoding.cu`) with GQA, exact LSE reduce, and SM occupancy model
- [x] Module B v0.1–v0.3: Fused $C^1$ Keys Cubic Interpolation (`cubic_interp.py`, `fused_keys_cubic.cu`), Differentiable Time-Domain BP (`backprojection.py`, `fused_bp.cu`), and Halo-Tiled **2D Weighted Neumann Laplacian + Masked DCT-PCG Poisson** (`weighted_poisson.py`, `weighted_laplacian.cu`)
- [x] Cross-Architecture Ascend C (`csrc/ascendc/`): `fused_rmsnorm_ascendc.cpp` & `fused_keys_cubic_ascendc.cpp` with `TPipe`, double-buffered `TQue`, `TBuf`, and 3-stage `CopyIn -> Compute -> CopyOut`
- [x] Native PyBind11 / PyTorch CUDA Extension Builder (`csrc/bindings.cpp`, `setup_cuda.py`, `csrc/CMakeLists.txt` covering all **18 CUDA launchers across 10 `.cu` modules**)
- [x] Architecture Notes: [ARCHITECTURE.md](docs/ARCHITECTURE.md) & [CUDA_VS_ASCENDC_MAPPING.md](docs/CUDA_VS_ASCENDC_MAPPING.md)
- [ ] Live H100 `ncu` / Ascend 910B `msprof` Roofline Measurements & Prebuilt Extension Wheels
