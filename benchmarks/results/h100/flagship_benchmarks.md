# HPC-Kernels-Lab v0.5.0 Live GPU Flagship Benchmark Report

- **GPU**: `NVIDIA H100 PCIe` (Roofline preset: `H100_PCIE`)
- **Software**: PyTorch `2.6.0+cu124` | CUDA `12.4` | Triton `3.2.0` | Git `a60bc64`
- **Mode**: `full` (warmup=15, iters=50)
- **Timestamp (UTC)**: `2027-01-02T17:46:33.536302+00:00`

## 1. FlashDecoding Split-K GQA Decode vs. PyTorch SDPA

| Shape | Implementation | Dtype | Median (ms) | P90 (ms) | TFLOP/s | BW (GB/s) | Roofline % | Speedup | Notes |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `B=1,H=32/8,S=2048,D=128,K=16` | PyTorch SDPA | `fp16` | 0.0328 | 0.0367 | 1.02 | 256.2 | 12.6% | 1.00x | enable_gqa=True |
| `B=1,H=32/8,S=2048,D=128,K=16` | Triton FlashDecoding Split-K | `fp16` | 0.0852 | 0.0902 | 0.39 | 98.6 | 4.8% | 0.38x | max_diff=6.10e-05 |
| `B=1,H=32/8,S=2048,D=128,K=16` | PyTorch SDPA | `fp32` | 0.2011 | 0.2032 | 0.17 | 83.6 | 4.1% | 1.00x | enable_gqa=True |
| `B=1,H=32/8,S=2048,D=128,K=16` | Native CUDA FlashDecoding Split-K | `fp32` | 0.2754 | 0.2763 | 0.12 | 61.0 | 3.0% | 0.73x | vs_fp16=0.12x, max_diff=1.34e-07 |
| `B=1,H=32/8,S=8192,D=128,K=16` | PyTorch SDPA | `fp16` | 0.0412 | 0.0419 | 3.26 | 815.1 | 40.0% | 1.00x | enable_gqa=True |
| `B=1,H=32/8,S=8192,D=128,K=16` | Triton FlashDecoding Split-K | `fp16` | 0.1070 | 0.1112 | 1.25 | 313.8 | 15.4% | 0.38x | max_diff=3.05e-05 |
| `B=1,H=32/8,S=8192,D=128,K=16` | PyTorch SDPA | `fp32` | 0.5714 | 0.5747 | 0.23 | 117.5 | 5.8% | 1.00x | enable_gqa=True |
| `B=1,H=32/8,S=8192,D=128,K=16` | Native CUDA FlashDecoding Split-K | `fp32` | 1.8835 | 1.8881 | 0.07 | 35.6 | 1.7% | 0.30x | vs_fp16=0.02x, max_diff=5.22e-08 |
| `B=1,H=32/8,S=16384,D=128,K=16` | PyTorch SDPA | `fp16` | 0.0682 | 0.0691 | 3.94 | 984.6 | 48.3% | 1.00x | enable_gqa=True |
| `B=1,H=32/8,S=16384,D=128,K=16` | Triton FlashDecoding Split-K | `fp16` | 0.1809 | 0.1869 | 1.48 | 371.0 | 18.2% | 0.38x | max_diff=3.05e-05 |
| `B=1,H=32/8,S=16384,D=128,K=16` | PyTorch SDPA | `fp32` | 1.1022 | 1.1068 | 0.24 | 121.8 | 6.0% | 1.00x | enable_gqa=True |
| `B=1,H=32/8,S=16384,D=128,K=16` | Native CUDA FlashDecoding Split-K | `fp32` | 3.7392 | 3.7422 | 0.07 | 35.9 | 1.8% | 0.29x | vs_fp16=0.02x, max_diff=5.31e-08 |
| `B=4,H=32/8,S=4096,D=128,K=8` | PyTorch SDPA | `fp16` | 0.0643 | 0.0660 | 4.17 | 1044.6 | 51.2% | 1.00x | enable_gqa=True |
| `B=4,H=32/8,S=4096,D=128,K=8` | Triton FlashDecoding Split-K | `fp16` | 0.1810 | 0.1848 | 1.48 | 371.1 | 18.2% | 0.36x | max_diff=6.10e-05 |
| `B=4,H=32/8,S=4096,D=128,K=8` | PyTorch SDPA | `fp32` | 1.1061 | 1.1099 | 0.24 | 121.5 | 6.0% | 1.00x | enable_gqa=True |
| `B=4,H=32/8,S=4096,D=128,K=8` | Native CUDA FlashDecoding Split-K | `fp32` | 1.8774 | 1.8805 | 0.14 | 71.6 | 3.5% | 0.59x | vs_fp16=0.03x, max_diff=1.71e-07 |

## 2. PagedAttention Block-Table GQA Decode vs. Contiguous-KV SDPA

| Shape | Implementation | Dtype | Median (ms) | P90 (ms) | TFLOP/s | BW (GB/s) | Roofline % | Speedup | Notes |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `B=1,H=32/8,ctx=1024,blk=16,D=128` | PyTorch Contiguous-KV SDPA | `fp16` | 0.0316 | 0.0334 | 0.53 | 133.2 | 6.5% | 1.00x | enable_gqa=True |
| `B=1,H=32/8,ctx=1024,blk=16,D=128` | Triton PagedAttention GQA | `fp16` | 0.1257 | 0.1292 | 0.13 | 33.5 | 1.6% | 0.25x | max_diff=1.22e-04 |
| `B=1,H=32/8,ctx=1024,blk=16,D=128` | PyTorch Contiguous-KV SDPA | `fp32` | 0.1439 | 0.1481 | 0.12 | 58.5 | 2.9% | 1.00x | enable_gqa=True |
| `B=1,H=32/8,ctx=1024,blk=16,D=128` | Native CUDA PagedAttention GQA | `fp32` | 1.8536 | 1.8554 | 0.01 | 4.5 | 0.2% | 0.08x | vs_fp16=0.02x, max_diff=2.53e-07 |
| `B=8,H=32/8,ctx=1024,blk=16,D=128` | PyTorch Contiguous-KV SDPA | `fp16` | 0.0372 | 0.0381 | 3.61 | 906.7 | 44.5% | 1.00x | enable_gqa=True |
| `B=8,H=32/8,ctx=1024,blk=16,D=128` | Triton PagedAttention GQA | `fp16` | 0.2076 | 0.2106 | 0.65 | 162.3 | 8.0% | 0.18x | max_diff=1.22e-04 |
| `B=8,H=32/8,ctx=1024,blk=16,D=128` | PyTorch Contiguous-KV SDPA | `fp32` | 0.5985 | 0.6012 | 0.22 | 112.6 | 5.5% | 1.00x | enable_gqa=True |
| `B=8,H=32/8,ctx=1024,blk=16,D=128` | Native CUDA PagedAttention GQA | `fp32` | 3.6818 | 3.6849 | 0.04 | 18.3 | 0.9% | 0.16x | vs_fp16=0.01x, max_diff=4.17e-07 |
| `B=32,H=32/8,ctx=512,blk=16,D=128` | PyTorch Contiguous-KV SDPA | `fp16` | 0.0804 | 0.0816 | 3.34 | 841.5 | 41.3% | 1.00x | enable_gqa=True |
| `B=32,H=32/8,ctx=512,blk=16,D=128` | Triton PagedAttention GQA | `fp16` | 0.2997 | 0.3028 | 0.90 | 225.7 | 11.1% | 0.27x | max_diff=2.44e-04 |
| `B=32,H=32/8,ctx=512,blk=16,D=128` | PyTorch Contiguous-KV SDPA | `fp32` | 1.1413 | 1.1451 | 0.24 | 118.5 | 5.8% | 1.00x | enable_gqa=True |
| `B=32,H=32/8,ctx=512,blk=16,D=128` | Native CUDA PagedAttention GQA | `fp32` | 1.6557 | 1.6592 | 0.16 | 81.7 | 4.0% | 0.69x | vs_fp16=0.05x, max_diff=5.66e-07 |

## 3. FP8 E4M3FN Block-Scaled GEMM vs. FP16 matmul & torch._scaled_mm

| Shape | Implementation | Dtype | Median (ms) | P90 (ms) | TFLOP/s | BW (GB/s) | Roofline % | Speedup | Notes |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `1024x4096x4096(blk=128)` | PyTorch torch.matmul | `fp16` | 0.0994 | 0.1005 | 345.59 | 506.2 | 45.7% | 1.00x | cuBLAS FP16 Tensor Core |
| `1024x4096x4096(blk=128)` | PyTorch torch._scaled_mm | `fp8_e4m3fn` | 0.0711 | 0.0725 | 483.23 | 412.9 | 32.0% | 1.40x | cuBLASLt per-tensor FP8 TC |
| `1024x4096x4096(blk=128)` | Triton FP8 Block-Scaled GEMM | `fp8_e4m3fn` | 0.1164 | 0.1208 | 295.23 | 325.5 | 19.5% | 0.85x | block 1x128/128x128, cos=0.99932 |
| `1024x4096x4096(blk=128)` | Native CUDA FP8 Block-Scaled GEMM (SIMT FP32) | `fp8_e4m3fn->fp32` | 15.7144 | 31.7132 | 2.19 | 2.4 | 4.3% | 0.01x | SIMT decode/FMA (non-TC), cos=0.99932 |
| `2048x4096x4096(blk=128)` | PyTorch torch.matmul | `fp16` | 0.1643 | 0.5278 | 418.29 | 408.5 | 55.3% | 1.00x | cuBLAS FP16 Tensor Core |
| `2048x4096x4096(blk=128)` | PyTorch torch._scaled_mm | `fp8_e4m3fn` | 0.1642 | 0.3329 | 418.49 | 255.4 | 27.7% | 1.00x | cuBLASLt per-tensor FP8 TC |
| `2048x4096x4096(blk=128)` | Triton FP8 Block-Scaled GEMM | `fp8_e4m3fn` | 0.2632 | 0.2694 | 261.11 | 224.1 | 17.3% | 0.62x | block 1x128/128x128, cos=0.99932 |
| `2048x4096x4096(blk=128)` | Native CUDA FP8 Block-Scaled GEMM (SIMT FP32) | `fp8_e4m3fn->fp32` | 34.2341 | 52.7767 | 2.01 | 1.7 | 3.9% | 0.00x | SIMT decode/FMA (non-TC), cos=0.99932 |
| `4096x4096x4096(blk=128)` | PyTorch torch.matmul | `fp16` | 0.3659 | 0.4716 | 375.65 | 275.1 | 49.7% | 1.00x | cuBLAS FP16 Tensor Core |
| `4096x4096x4096(blk=128)` | PyTorch torch._scaled_mm | `fp8_e4m3fn` | 0.6155 | 0.6182 | 223.28 | 109.0 | 14.8% | 0.59x | cuBLASLt per-tensor FP8 TC |
| `4096x4096x4096(blk=128)` | Triton FP8 Block-Scaled GEMM | `fp8_e4m3fn` | 0.3604 | 0.3633 | 381.40 | 280.8 | 25.2% | 1.02x | block 1x128/128x128, cos=0.99932 |
| `4096x4096x4096(blk=128)` | Native CUDA FP8 Block-Scaled GEMM (SIMT FP32) | `fp8_e4m3fn->fp32` | 78.4748 | 83.0445 | 1.75 | 1.3 | 3.4% | 0.00x | SIMT decode/FMA (non-TC), cos=0.99932 |
