# Cross-Accelerator Kernel Mapping: CUDA / Triton vs. Ascend C (Da Vinci)

> **Core Thesis**: High-performance kernel engineering is governed by **architecture-agnostic first principles** — Roofline arithmetic intensity, explicit on-chip SRAM tiling, memory-access coalescing, operator fusion to eliminate off-chip HBM round-trips, and latency hiding via double-buffered pipelines. Only the *hardware primitives and programming abstractions* differ between NVIDIA Hopper/Ampere (CUDA C++ / Triton) and Huawei Ascend Da Vinci (Ascend C / CANN).

---

## 1. Hardware Execution & Memory Hierarchy Mapping

| Architectural Concept | NVIDIA GPU (Ampere / Hopper · CUDA / Triton) | Huawei Ascend Da Vinci (Ascend C / CANN) |
| :--- | :--- | :--- |
| **Compute Tile / Core** | Streaming Multiprocessor (SM) | AI Core (Cube + Vector + Scalar decoupled units) |
| **Matrix Compute Engine** | Tensor Cores (`mma.sync` / `wgmma` / `tl.dot`) | **Cube Unit** (`Mmad` 16×16×16 FP16/BF16 matrix engine) |
| **Elementwise / Vector Engine** | CUDA FP32/INT32 Cores + SFU (`sincosf`, `rsqrtf`) | **Vector Unit** (`Add`, `Mul`, `Sqrt`, `Sin`, `Cos`, `ReduceMax/Sum`) |
| **Control & Address Gen** | Warp Schedulers + Uniform Datapath | **Scalar Unit** (loop control, tiling offsets, DMA dispatch) |
| **Off-Chip Memory** | HBM2e / HBM3 (Global Memory, e.g., 2.0–3.35 TB/s on H100) | Global Memory / HBM (`GM`) |
| **On-Chip Scratchpad (Matrix)** | Shared Memory (SMEM, up to 228 KB/SM on H100) + Register File | **L1 Buffer** → **L0A / L0B** (Cube inputs) → **L0C** (Cube accumulator) |
| **On-Chip Scratchpad (Vector)** | Registers + Shared Memory (SMEM) | **Unified Buffer (UB)** (vector scratchpad, typically 192–256 KB/Core) |
| **Async Data Movement** | `cp.async` (Ampere) / TMA (Hopper) | **MTE2** (`GM -> UB/L1`), **MTE1** (`L1 -> L0A/L0B`), **MTE3** (`UB -> GM`), **FixPipe** (`L0C -> GM/UB`) |
| **Fast Intra-Group Reduction** | Warp Shuffle (`__shfl_down_sync`) + SMEM cross-warp tree | Vector Block/Whole Reduce (`ReduceMax`, `ReduceSum`, `BlockReduceSum`) |
| **Latency Hiding Mechanism** | Massive warp oversubscription + multi-stage `num_stages` software pipelining | Explicit 3-stage **`CopyIn -> Compute -> CopyOut`** double-buffered (`BUFFER_NUM = 2`) `TQue` / `TPipe` queues |

---

## 2. Execution Pipeline Correspondence

```mermaid
flowchart LR
    subgraph CUDA_Triton["NVIDIA CUDA / Triton Pipeline"]
        HBM_G["HBM Global Memory"] -->|"float4 / cp.async / TMA"| SMEM["Shared Memory (Padded Tiles)"]
        SMEM -->|"LDG/LDS + Register Blocking"| REG["Registers + Tensor/CUDA/SFU Cores"]
        REG -->|"Coalesced Store"| HBM_OUT1["HBM Global Memory"]
    end

    subgraph AscendC["Huawei Ascend C (Da Vinci 3-Stage Double-Buffered Pipeline)"]
        GM_IN["Global Memory (GM)"] -->|"Stage 1: CopyIn (MTE2 DMA -> TQue In)"| ONCHIP["L1/L0A/L0B (Cube) or UB (Vector)"]
        ONCHIP -->|"Stage 2: Compute (Cube Mmad / Vector SIMD)"| OUTQ["L0C / UB (TQue Out, Ping-Pong)"]
        OUTQ -->|"Stage 3: CopyOut (MTE3 / FixPipe DMA)"| GM_OUT["Global Memory (GM)"]
    end
```

In both worlds, **double buffering** hides off-chip HBM latency behind arithmetic execution:
- **CUDA / Triton**: Software-pipelined async loads (`num_stages=3..4` in Triton or ping-pong SMEM buffers `smem[stage ^ 1]` in CUDA) overlap the next K-tile's HBM transfer with the current tile's FMA / Tensor Core math.
- **Ascend C**: `TPipe::InitBuffer(inQueue, BUFFER_NUM=2, tileBytes)` allocates two ping-pong slots in UB/L1 so **MTE2** prefetches tile `t + 1` concurrently while the **Cube/Vector** unit computes tile `t` and **MTE3** drains tile `t - 1`.

---

## 3. Worked Example 1: Tiled GEMM (`C[M, N] = A[M, K] @ B[K, N]`)

Reference implementations in this repo:
- Triton auto-tuned L2-swizzled GEMM: [`src/hpc_kernels/common/gemm.py`](../src/hpc_kernels/common/gemm.py)
- Native CUDA C++ padded SMEM + `float4` 2D register-blocked GEMM: [`csrc/common/tiled_gemm.cu`](../csrc/common/tiled_gemm.cu)

| Optimization Step | CUDA C++ / Triton Implementation | Ascend C Equivalent (Da Vinci Cube Pipeline) |
| :--- | :--- | :--- |
| **1. Output Spatial Partitioning** | 2D thread-block grid `(ceil(N/BN), ceil(M/BM))` with Triton `GROUP_SIZE_M` L2 swizzling to reuse `B` tiles across adjacent M-blocks. | Multi-core `blockIdx` partitioning across AI Cores via host-side `TilingData` (`singleCoreM`, `singleCoreN`, `baseM`, `baseN`, `baseK`) with swizzled core mapping for L2 cache hit rate. |
| **2. On-Chip Memory Tiling & Bank Conflicts** | `32x32` SMEM tiles with `+1` padding (`As[32][33]`) or transposed `As[BK][BM+4]` to avoid 32-way SMEM bank conflicts; `float4` 128-bit vectorized loads. | Fractal `zZ` / `nZ` 16×16 block layout aligned to 32-byte/512-byte burst boundaries; `GM -> L1` via MTE2, then `L1 -> L0A/L0B` via MTE1 `LoadData` (eliminating bank conflicts inside Cube fractals). |
| **3. Inner-Loop Register / Accumulator Blocking** | Each CUDA thread holds a `4x4` register sub-tile `acc[4][4]` updated by `fmaf` (amplifying arithmetic intensity 16x over SMEM reads); Triton emits `tl.dot(a, b, acc)` onto Tensor Cores. | Cube Unit executes `Mmad(cLocal, aLocal, bLocal, madParams)` directly accumulating into on-chip **L0C** in FP32 across the entire `K` reduction loop without spilling intermediate partial sums to GM. |
| **4. Epilogue & Writeback** | Coalesced `float4` stores from registers to `C[row, col]` with boundary masking. | Single `FixPipe` (`L0C -> GM`) or `L0C -> UB -> GM` writeback (with optional fused bias/activation in UB before MTE3 drain). |

---

## 4. Worked Example 2: Register-Fused Keys-Cubic Complex Backprojection

Reference implementations in this repo:
- NumPy oracle + analytical backward + Triton fused forward/backward: [`src/hpc_kernels/diff_sar/backprojection.py`](../src/hpc_kernels/diff_sar/backprojection.py)
- Native CUDA C++ fused BP (`sincosf` + SMEM APC tiling + warp-shuffle backward): [`csrc/diff_sar/fused_bp.cu`](../csrc/diff_sar/fused_bp.cu)

### Why Fusion Transforms the Roofline Regime
A naive unfused PyTorch implementation materializes intermediate `(Na, K)` tensors in HBM: slant range `R`, fractional index `u`, `i0` (`int64`), `t`, `w0..w3`, 8 gathered echo taps, interpolated `(e_re, e_im)`, `(cos, sin)`, and rotated `(z_re, z_im)` — **186 bytes/pair** of HBM traffic in FP32 (`AI ≈ 0.33 FLOP/Byte`, catastrophically memory-bound!).

Fusing the entire per-pulse math pipeline eliminates **100%** of `(Na, K)` HBM traffic:

| Stage in Fused BP | CUDA C++ / Triton Implementation | Ascend C Vector-Unit UB-Tiling Strategy |
| :--- | :--- | :--- |
| **Pixel Partitioning** | 1 thread per pixel `k` (CUDA `BLOCK=256`) or 1 Triton program per `BLOCK_K=128` pixels; `(gx, gy, gz, acc_re, acc_im)` live permanently in registers across all `Na` pulses. | Partition `K` across AI Cores, then tile each core's pixels into UB-resident slices `TILE_K` (sized so `gx, gy, gz, acc_re, acc_im` + scratch vectors fit inside 256 KB UB with `BUFFER_NUM=2`). |
| **Sensor Trajectory Access** | Cooperatively stage `TILE_A=64` sensor coordinates `apc_pos` into `__shared__ smem_apc[64][3]` (amortizing global reads 256x). | Prefetch `apc_pos` on the **Scalar Unit** (tiny `3 * Na * 4` bytes) and broadcast scalar `(px, py, pz)` into Vector `Subs` (`dx = px - gx`, etc.). |
| **Range & Fractional Index** | Register FMA norm + `sqrtf` + `(R - r0) * inv_dr` + `floorf`; no memory writes. | Pure Vector SIMD chain inside UB: `Mul`/`Add`/`Sqrt`/`Adds`/`Muls`/`Cast(FP32->INT32)` staying 100% resident in UB registers/scratchpad. |
| **Keys Cubic 4-Tap Gather** | Direct L1/L2-cached `__ldg` reads of 4 consecutive taps `[i0-1 .. i0+2]` per pulse; `w0..w3` evaluated via FMA Horner chain in registers. | Because `TILE_K` pixels form a contiguous spatial patch, their range indices span a compact contiguous window `[r_min, r_max]` per pulse `a`! Stage ONLY that small window `echo[a, r_min:r_max]` from GM → UB via **MTE2** (double-buffered across pulses `a` and `a+1`), then execute UB-local `Gather` + Vector `Mul`/`Add` for `w0..w3`. |
| **Carrier Demodulation & Accumulation** | Hardware SFU `sincosf(k * R, &s, &c)` + `fmaf` complex accumulate into `(acc_re, acc_im)`. | Vector `Muls(phi, R, k)` → Vector `Sin`/`Cos` → fused complex `Mul`/`Sub`/`Add` accumulating directly into persistent UB `acc_re, acc_im` buffers across the pulse loop; single **MTE3** `CopyOut` once per `TILE_K` slice! |
| **Backward Trajectory Reduction (`grad_apc_pos`)** | 1 block per pulse `a`; warp-shuffle (`__shfl_down_sync`) + 8-float SMEM tree reduces `grad_px, grad_py, grad_pz` across all `K` pixels with **zero** global atomics. | 1 task per pulse `a` tiling over `K` in UB; accumulate partial `(g_px, g_py, g_pz)` vectors in UB and execute a single final Vector `ReduceSum` per axis before scalar/MTE3 write of `grad_apc_pos[a, 0:3]`. |

---

## 5. Unified Roofline Principle Across Both Accelerators

Regardless of whether a kernel runs on NVIDIA H100 (`FP32 peak = 51.2–66.9 TFLOP/s`, `HBM = 2.04–3.35 TB/s`, ridge point `20–25 FLOP/Byte`) or an Ascend Da Vinci AI Core (high Cube/Vector compute-to-HBM ratio with finite UB capacity):

1. **Compute-bound kernels (GEMM)** are maximized by increasing on-chip tile reuse (`BM × BN / (BM + BN)`) to push operational intensity past the hardware ridge point, while aligning memory bursts and removing bank conflicts.
2. **Memory-bound & multi-stage physics kernels (Online Softmax, RMSNorm, FlashAttention-2, Keys-Cubic BP)** achieve orders-of-magnitude speedups primarily by **fusing producer-consumer stages inside on-chip SRAM (SMEM/Registers or UB)** so intermediate tensors never touch off-chip HBM.
3. **Analytical verification first**: Every optimization must preserve mathematical equivalence against a `float64` oracle and exact analytical gradients (`< 1e-8` vs finite differences on CPU, `torch.autograd.gradcheck` on accelerator) before claiming any speedup.
