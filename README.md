# HPC-Kernels-Lab

> **CUDA-First High-Performance Triton & CUDA C++ Kernels for AI Infrastructure Primitives and Differentiable Scientific/Radar Operators**  
> Built with strict numerical verification (`float64` reference oracles & `torch.autograd.gradcheck`), analytical Roofline modeling, and reproducible NVIDIA H100 compilation, self-test, and flagship GPU benchmarking.

## Repository Scope (Dual-Module Portfolio)

This repository is **100% standalone** and contains no proprietary datasets or domain-private parameters. **NVIDIA CUDA C++ / Triton** is the primary compiled, self-tested, and benchmarked backend. Every operator follows a disciplined optimization ladder:

`Reference (NumPy/PyTorch) -> Naive Kernel -> Shared-Memory Tiling / Fusion -> Vectorized & Double-Buffered -> Roofline Analysis`

1. **Module A · AI Infrastructure Primitives (`src/hpc_kernels/common/`, `csrc/common/`)**
   - Tiled GEMM (`FP32` / `FP16` Tensor Core, SMEM + `float4` vectorization)
   - Warp-level Reduction, Fused Online Softmax & RMSNorm
   - FlashAttention-2 tiled online-softmax attention
   - **v0.2**: Fused Half-Split **RoPE** & Vectorized **SwiGLU** (forward + exact analytical backward)
   - **v0.2**: Per-Channel Symmetric **INT8 Quantization**, **W8A16** Weight-Only Decode & **`__dp4a` W8A8 INT8 GEMM**
   - **v0.3**: **PagedAttention** KV-Cache Block-Table GQA Decode & DeepSeek-V3 Style **FP8 (E4M3FN) Block-Scaled GEMM**
   - **v0.4**: **FlashDecoding** 2-Stage Split-K Parallel Decode Attention (GQA + SM Occupancy/Stage-2 Overhead Model + Triton & CUDA C++ kernels)
2. **Module B · Differentiable Radar / Scientific Physics Operators (`src/hpc_kernels/diff_sar/`, `csrc/diff_sar/`)**
   - Fused $C^1$ Keys cubic complex interpolation (forward + custom backward `autograd.Function`)
   - Fused time-domain backprojection (BP) imaging operator with zero intermediate HBM materialization
   - **v0.3**: Generic Halo-Tiled **2D Weighted Neumann Laplacian** & **Masked DCT-PCG Poisson Solver** (self-adjoint elliptic PDE primitive)
   - Synthetic point-target verification & optional drop-in acceleration backend for differentiable imaging pipelines
3. **Runtime & Cross-Architecture Analysis (`src/hpc_kernels/core/`, `docs/ascend_design_notes/`)**
   - **v0.5**: End-to-end **H100 GPU Self-Test Harness** (`scripts/gpu_selftest.py` covering all **18 native CUDA launchers + 13 Triton kernels**), **3-Flagship Live GPU Benchmark Suite** (`benchmarks/run_gpu_flagship.py` for FlashDecoding Split-K, PagedAttention GQA Decode, and FP8 E4M3FN Block-Scaled GEMM), and reproducible H100 automation (`scripts/run_h100_v05.sh`)
   - **v0.4**: **CUDA Graph** static-shape capture/replay wrapper (`CudaGraphRunner` with CPU eager fallback) & host launch-overhead amortization analyzer (`cuda_graph.py`)
   - Analytical **Ascend 910B** Roofline preset (`roofline.py`) & 256 KB UB tiling analyzer (`ascend_tiling.py`), plus uncompiled Ascend C architectural design notes archived in [`docs/ascend_design_notes/`](docs/ascend_design_notes/README.md) (no CANN hardware verification)

## Directory Layout

```text
HPC-Kernels-Lab/
├── src/hpc_kernels/
│   ├── core/          # Kernel registry, Roofline (H100/A100/4090/Ascend 910B), UB tiling, CUDA Graph, verifier
│   ├── common/        # Universal AI Infra kernels (Triton / PyTorch / NumPy FP64 oracles)
│   └── diff_sar/      # Desensitized differentiable radar physics kernels
├── csrc/
│   ├── common/        # Native CUDA C++ Module A kernels (7 .cu modules)
│   ├── diff_sar/      # Native CUDA C++ Module B kernels (3 .cu modules)
│   └── bindings.cpp   # PyBind11 / PyTorch C++20 extension exposing all 18 CUDA launchers
├── benchmarks/
│   ├── run_benchmarks.py       # CPU oracle, analytical Roofline, and general Triton benchmark runner
│   └── run_gpu_flagship.py     # Live H100 3-flagship GPU benchmark (FlashDecoding, PagedAttention, FP8 GEMM)
├── docs/
│   ├── ARCHITECTURE.md
│   ├── CUDA_VS_ASCENDC_MAPPING.md
│   └── ascend_design_notes/    # Uncompiled Ascend C Da Vinci design notes (reference only)
├── scripts/
│   ├── gate_check.py           # Lint + unit tests + decoupling & pure-NumPy CI audit
│   ├── gpu_selftest.py         # Full GPU numerical self-test across all 18 CUDA launchers + 13 Triton kernels
│   ├── run_h100_v05.sh         # End-to-end H100 build + self-test + 3-flagship benchmark + optional ncu runner
│   └── run_h100_benchmarks.sh  # Legacy general Triton + Roofline runner
└── tests/             # Core harness tests, decoupling/zero-scipy guard, v0.1–v0.5 tests
```

## Quick Start

### CPU Host (Pure NumPy Verification & Analytical Roofline)

```bash
pip install -e ".[dev]"
python scripts/gate_check.py
python scripts/gpu_selftest.py --list-only
```

### NVIDIA H100 GPU Host (Compile + 18-Launcher Self-Test + 3-Flagship Live Benchmarks)

```bash
pip install -e ".[dev,gpu]"
bash scripts/run_h100_v05.sh
```

## Live NVIDIA H100 Hardware Measurements (Verified Execution)

All measurements below were executed directly on **NVIDIA H100 PCIe 80GB** (Driver `595.58.03`, PyTorch `2.6.0+cu124`, CUDA `12.4.131`, Triton `3.2.0`, `g++ 11.4.0`, `TORCH_CUDA_ARCH_LIST="9.0"`, commit `a60bc64`). Full raw JSON/Markdown logs are archived under [`benchmarks/results/h100/`](benchmarks/results/h100/flagship_benchmarks.md).

### 1. Full 31-Kernel GPU Numerical Self-Test (`scripts/gpu_selftest.py`)
- **Result: `31 / 31 PASSED` (`0 FAILED`)** — all **18 native CUDA C++20 launchers** across 10 `.cu` modules and all **13 registered Triton kernels** compiled cleanly for Hopper `sm_90` and verified against `float64` NumPy reference oracles (`rel_l2_err` from `2.07e-08` to `7.69e-05`; exact per-kernel table in [`benchmarks/results/h100/gpu_selftest.json`](benchmarks/results/h100/gpu_selftest.json)).

### 2. Three-Flagship Live H100 CUDA-Event Benchmarks (`warmup=15, iters=50`)

| Flagship Operator | Representative Shape | Implementation | Dtype | Median (ms) | TFLOP/s | Achieved BW (GB/s) | Speedup vs. Baseline | Engineering Diagnosis |
| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | :--- |
| **FP8 E4M3FN Block GEMM** | `4096×4096×4096` (`blk=128`) | **Triton FP8 Block-Scaled** | `fp8_e4m3fn` | **0.3604** | **381.40** | 280.8 | **1.02×** vs FP16 (`1.71×` vs `_scaled_mm`) | Beats cuBLAS FP16 (`0.3659 ms`, `375.7 TFLOP/s`) & `_scaled_mm` (`0.6155 ms`); `cos=0.99932` |
| **FP8 E4M3FN Block GEMM** | `1024×4096×4096` (`blk=128`) | Triton FP8 / cuBLAS FP16 / `_scaled_mm` | `fp8`/`fp16` | `0.1164` / `0.0994` / `0.0711` | `295.2` / `345.6` / `483.2` | 325.5 | `0.85×` vs FP16 | Native SIMT CUDA FP8 baseline hits `2.19 TFLOP/s` (`~175×` below Hopper `wgmma` TC) |
| **FlashDecoding Split-K** | `B=1, H=32/8, S=16384, D=128, K=16` | Triton Split-K / PyTorch SDPA | `fp16` | `0.1809` / `0.0682` | `1.48` / `3.94` | `371.0` / `984.6` | `0.38×` vs FA-2 SDPA | `max_diff=3.05e-05`; gap driven by `4×` redundant GQA KV loads without head-group packing |
| **FlashDecoding Split-K** | `B=1, H=32/8, S=2048, D=128, K=16` | Native CUDA Split-K / PyTorch SDPA | `fp32` | `0.2754` / `0.2011` | `0.12` / `0.17` | `61.0` / `83.6` | `0.73×` vs FP32 SDPA | Exact `max_diff=1.34e-07` against FP64 oracle |
| **PagedAttention GQA** | `B=32, H=32/8, ctx=512, blk=16` | Triton Paged / Contiguous SDPA | `fp16` | `0.2997` / `0.0804` | `0.90` / `3.34` | `225.7` / `841.5` | `0.27×` vs Contig. SDPA | Non-contiguous paged KV (`max_diff=2.44e-04`); Native CUDA FP32 hits `0.69×` vs FP32 SDPA |

> *Honest Performance Note: Rather than hiding gaps behind theoretical projections, we report live H100 timings directly against PyTorch's production cuBLAS/cuDNN/FlashAttention-2 backends. While our Triton FP8 block-scaled GEMM already exceeds cuBLAS FP16 at `4096³` (`381.40 TFLOP/s`), our readable teaching kernels for FlashDecoding and PagedAttention leave a clear `2.6×–3.7×` headroom to FlashAttention-2 SDPA (next optimization step: GQA head-group packing + TMA async copies). Hardware-counter profiling via legacy host `ncu 11.3` is blocked inside the vGPU container and omitted rather than extrapolated.*

## Analytical Roofline, Occupancy & Amortization Models (Theoretical Ceilings)

Run `python benchmarks/run_benchmarks.py --iters 8 --warmup 2` on any CPU host for local CPU oracle timings and exact analytical projections, or `bash scripts/run_h100_v05.sh` on an NVIDIA H100 host to generate live hardware-measured JSON/Markdown reports under `benchmarks/results/h100/`. All entries in the table below are **exact analytical Roofline / HBM / occupancy / amortization models** (zero fabricated GPU numbers):

| Operator Fusion / Quantization / Serving / Runtime | Problem Size / Config | Baseline (Model) | Optimized (Model) | Gain / Utilization | Roofline / Arch Impact |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **FlashDecoding Split-K (H100 PCIe)** | `B=1, H=8/2, S=4096, D=128, K=16` | 143.1 GB/s (7.0% SM) | 1976.3 GB/s (100% SM) | **13.81× BW speedup** | Saturates 114 SMs (3.2% Stg-2) |
| **CUDA Graph Launch Amortization** | `120 kernels × 2.0 μs` (`6→12 μs`) | 960.0 μs (75.0% launch) | 252.0 μs (4.8% launch) | **3.81× step speedup** | `60.0×` host launch reduction |
| **PagedAttention KV-Cache vs. Static** | `B=32, H=32/8, avg=512/4096` | 512.0 MB | 64.0 MB | **8.00× capacity** | Zero external fragmentation |
| **FP8 E4M3FN Block GEMM vs. FP16** | `2048 × 4096 × 4096` (`128` blk) | 0.0909 ms | 0.0454 ms | **2.00× speedup** | Hopper FP8 Tensor Core |
| **Fused SwiGLU vs. Eager** | `4096 × 11008` (FP16) | 602.0 MB | 258.0 MB | **2.33× HBM cut** | `2.33×` memory-bound speedup |
| **Fused RoPE vs. Eager** | `T=4096, H=32, D=128` (FP16) | 193.0 MB | 65.0 MB | **2.97× HBM cut** | `2.97×` memory-bound speedup |
| **W8A16 INT8 vs. FP16 Decode** | `M=1, N=4096, K=4096` | 32.02 MB | 16.03 MB | **2.00× HBM cut** | `2.00×` memory-bound decode |
| **FlashAttention-2 vs. Standard** | `N=4096` (causal, `D=64`) | 1040.1 MB | 140.1 MB | **7.42× HBM cut** | $O(N^2) \to O(N)$ scratch |
| **2D Weighted Laplacian SMEM Halo** | `1024 × 1024` (FP32, `16×16`) | 44.00 MB/it | 21.06 MB/it | **2.09× HBM cut** | Self-adjoint PDE stencil |
| **Fused Keys-Cubic BP vs. Gather BP** | `Na=1024, Nr=2048, 512×512` | 47637.0 MB | 21.01 MB | **2267.2× HBM cut** | `memory-bound → compute-bound` |

> *Measurement Provenance: Live NVIDIA H100 CUDA/Triton execution numbers are strictly populated only from real H100 runs via `bash scripts/run_h100_v05.sh` (into `benchmarks/results/h100/`). CPU `float64` oracles, analytical backward passes (`rel_l2 < 1e-7`), bit-exact FP8 E4M3FN codec, 2-stage Split-K FlashDecoding (`< 1e-12`), 18-launcher CUDA binding audit, zero-`scipy` pure-NumPy CI guard, and Roofline formulas are continuously verified in CI.*

## Roadmap Status

- [x] Core harness: `KernelRegistry`, Roofline model (`H100_PCIE`, `H100_SXM5`, `A100_80GB`, `RTX_4090`, `ASCEND_910B`), Ascend UB tiling analyzer (`ascend_tiling.py`), CUDA Graph capture wrapper & amortization model (`cuda_graph.py`), numerical/gradcheck verifier, Markdown benchmark table generator, CI & strict AST decoupling + zero-`scipy` gate
- [x] Module A v0.1–v0.4: Tiled GEMM, Fused Online Softmax & RMSNorm, FlashAttention-2, Fused RoPE & SwiGLU, Per-Channel INT8 & `__dp4a` W8A8/W8A16 GEMM, **PagedAttention** KV-Cache GQA Decode, DeepSeek-V3 Style **FP8 E4M3FN Block-Scaled GEMM**, and **FlashDecoding** 2-Stage Split-K Parallel Decode Attention
- [x] Module B v0.1–v0.3: Fused $C^1$ Keys Cubic Interpolation, Differentiable Time-Domain BP, and Halo-Tiled **2D Weighted Neumann Laplacian + Masked DCT-PCG Poisson**
- [x] Native PyBind11 / PyTorch CUDA Extension (`csrc/bindings.cpp`, `setup_cuda.py`, `csrc/CMakeLists.txt` covering all **18 CUDA launchers across 10 `.cu` modules**)
- [x] v0.5 CUDA-First GPU Harness: Full 18-launcher + 13-Triton GPU self-test (`scripts/gpu_selftest.py`), 3-flagship live H100 benchmark suite (`benchmarks/run_gpu_flagship.py`), reproducible H100 runner (`scripts/run_h100_v05.sh`), and Ascend C demoted to uncompiled design notes (`docs/ascend_design_notes/`)
- [x] Live H100 Hardware Measurements (`benchmarks/results/h100/`: **31/31 GPU self-test passed**, 3-flagship CUDA-event benchmark tables published above)
