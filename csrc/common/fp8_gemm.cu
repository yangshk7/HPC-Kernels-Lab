// Native CUDA C++ Block-Scaled FP8 (E4M3FN) Tiled GEMM Kernel (FP32 Accumulation)
// Decodes OCP FP8 E4M3FN uint8 tiles in registers/SMEM and applies DeepSeek-V3 style
// per-K-block (1 x block_k) and (block_k x block_n) scaling factors directly during accumulation.

#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace hpc_kernels::common {

namespace {

constexpr int kTile = 16;

__device__ __forceinline__ float decode_e4m3fn(uint8_t code) {
    const float sign = (code & 0x80u) ? -1.0f : 1.0f;
    const int exp = (code >> 3) & 0x0Fu;
    const int mant = code & 0x07u;
    if (exp == 15 && mant == 7) {
        return NAN;  // OCP E4M3FN NaN (0x7F / 0xFF)
    }
    if (exp == 0) {
        return sign * ldexpf(static_cast<float>(mant), -9);  // 2^-6 * (mant / 8)
    }
    return sign * ldexpf(static_cast<float>(8 + mant), exp - 10);  // 2^(exp-7) * (1 + mant/8)
}

__global__ void fp8_block_gemm_f32_kernel(
    const uint8_t* __restrict__ A,       // [M, K] FP8 E4M3FN uint8
    const uint8_t* __restrict__ B,       // [K, N] FP8 E4M3FN uint8
    const float* __restrict__ scale_a,   // [M, num_kb]
    const float* __restrict__ scale_b,   // [num_kb, num_nb]
    float* __restrict__ C,               // [M, N] FP32
    int M,
    int N,
    int K,
    int block_k,
    int block_n) {
    __shared__ float smem_a[kTile][kTile + 1];
    __shared__ float smem_b[kTile][kTile + 1];

    const int row = blockIdx.y * kTile + threadIdx.y;
    const int col = blockIdx.x * kTile + threadIdx.x;
    const int num_kb = (K + block_k - 1) / block_k;
    const int num_nb = (N + block_n - 1) / block_n;

    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += kTile) {
        const int a_col = k0 + threadIdx.x;
        const int b_row = k0 + threadIdx.y;

        float a_val = 0.0f;
        if (row < M && a_col < K) {
            const int kb = a_col / block_k;
            a_val = decode_e4m3fn(__ldg(&A[static_cast<size_t>(row) * K + a_col])) *
                    __ldg(&scale_a[static_cast<size_t>(row) * num_kb + kb]);
        }
        float b_val = 0.0f;
        if (b_row < K && col < N) {
            const int kb = b_row / block_k;
            const int nb = col / block_n;
            b_val = decode_e4m3fn(__ldg(&B[static_cast<size_t>(b_row) * N + col])) *
                    __ldg(&scale_b[static_cast<size_t>(kb) * num_nb + nb]);
        }

        smem_a[threadIdx.y][threadIdx.x] = a_val;
        smem_b[threadIdx.y][threadIdx.x] = b_val;
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < kTile; ++kk) {
            acc = fmaf(smem_a[threadIdx.y][kk], smem_b[kk][threadIdx.x], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[static_cast<size_t>(row) * N + col] = acc;
    }
}

}  // namespace

cudaError_t launch_fp8_block_gemm_f32(
    const uint8_t* A,
    const uint8_t* B,
    const float* scale_a,
    const float* scale_b,
    float* C,
    int M,
    int N,
    int K,
    int block_k,
    int block_n,
    cudaStream_t stream = nullptr) {
    if (M <= 0 || N <= 0 || K <= 0 || block_k <= 0 || block_n <= 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 block(kTile, kTile);
    const dim3 grid((N + kTile - 1) / kTile, (M + kTile - 1) / kTile);
    fp8_block_gemm_f32_kernel<<<grid, block, 0, stream>>>(
        A, B, scale_a, scale_b, C, M, N, K, block_k, block_n);
    return cudaGetLastError();
}

}  // namespace hpc_kernels::common
