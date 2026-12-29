# Native CUDA C++20 / PyBind11 Kernels (`csrc/`)

Planned layout:

- `csrc/common/`: Native CUDA C++ implementations (Tiled GEMM, Warp Reduction, Fused Softmax/RMSNorm, FlashAttention).
- `csrc/diff_sar/`: Native CUDA C++ forward & backward kernels for $C^1$ Keys cubic complex interpolation and time-domain backprojection.
- Compiled on GPU hosts via `torch.utils.cpp_extension` or `CMakeLists.txt` (`-DHPC_KERNELS_ENABLE_CUDA=ON`).
