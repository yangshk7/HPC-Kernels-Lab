// Native CUDA C++ Tiled W8A8 INT8 GEMM Using __dp4a Packed 4-Way Dot-Product Instructions
// Computes C[m, n] = scale_a[m] * scale_b[n] * sum_k int32(A[m, k]) * int32(B[k, n])
// with shared-memory tiling and zero FP rounding drift during K-dimension accumulation.

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace hpc_kernels::common {

namespace {

constexpr int kTileM = 32;
constexpr int kTileN = 32;
constexpr int kTileK = 32;  // Multiple of 4 for packed __dp4a instructions

__device__ __forceinline__ int pack_4_i8(int8_t v0, int8_t v1, int8_t v2, int8_t v3) {
    return (static_cast<int>(static_cast<uint8_t>(v0))) |
           (static_cast<int>(static_cast<uint8_t>(v1)) << 8) |
           (static_cast<int>(static_cast<uint8_t>(v2)) << 16) |
           (static_cast<int>(static_cast<uint8_t>(v3)) << 24);
}

__global__ void int8_gemm_dp4a_kernel(
    const int8_t* __restrict__ A,        // [M, K]
    const int8_t* __restrict__ B,        // [K, N]
    const float* __restrict__ scale_a,   // [M]
    const float* __restrict__ scale_b,   // [N]
    float* __restrict__ C,               // [M, N]
    int M,
    int N,
    int K) {
    // Pad shared memory along inner dim to avoid bank conflicts on 32x32 byte tiles.
    __shared__ int8_t smem_a[kTileM][kTileK + 4];
    __shared__ int8_t smem_b[kTileK][kTileN + 4];

    const int row = blockIdx.y * kTileM + threadIdx.y;
    const int col = blockIdx.x * kTileN + threadIdx.x;

    int32_t acc = 0;

    for (int k0 = 0; k0 < K; k0 += kTileK) {
        const int a_col = k0 + threadIdx.x;
        const int b_row = k0 + threadIdx.y;

        smem_a[threadIdx.y][threadIdx.x] =
            (row < M && a_col < K) ? __ldg(&A[static_cast<size_t>(row) * K + a_col]) : 0;
        smem_b[threadIdx.y][threadIdx.x] =
            (b_row < K && col < N) ? __ldg(&B[static_cast<size_t>(b_row) * N + col]) : 0;

        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < kTileK; kk += 4) {
            const int a_pack = pack_4_i8(
                smem_a[threadIdx.y][kk + 0],
                smem_a[threadIdx.y][kk + 1],
                smem_a[threadIdx.y][kk + 2],
                smem_a[threadIdx.y][kk + 3]);
            const int b_pack = pack_4_i8(
                smem_b[kk + 0][threadIdx.x],
                smem_b[kk + 1][threadIdx.x],
                smem_b[kk + 2][threadIdx.x],
                smem_b[kk + 3][threadIdx.x]);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
            acc = __dp4a(a_pack, b_pack, acc);
#else
            acc += static_cast<int32_t>(smem_a[threadIdx.y][kk + 0]) * static_cast<int32_t>(smem_b[kk + 0][threadIdx.x]) +
                   static_cast<int32_t>(smem_a[threadIdx.y][kk + 1]) * static_cast<int32_t>(smem_b[kk + 1][threadIdx.x]) +
                   static_cast<int32_t>(smem_a[threadIdx.y][kk + 2]) * static_cast<int32_t>(smem_b[kk + 2][threadIdx.x]) +
                   static_cast<int32_t>(smem_a[threadIdx.y][kk + 3]) * static_cast<int32_t>(smem_b[kk + 3][threadIdx.x]);
#endif
        }

        __syncthreads();
    }

    if (row < M && col < N) {
        const float sa = __ldg(&scale_a[row]);
        const float sb = __ldg(&scale_b[col]);
        C[static_cast<size_t>(row) * N + col] = static_cast<float>(acc) * (sa * sb);
    }
}

}  // namespace

cudaError_t launch_int8_gemm_dp4a(
    const int8_t* A,
    const int8_t* B,
    const float* scale_a,
    const float* scale_b,
    float* C,
    int M,
    int N,
    int K,
    cudaStream_t stream = nullptr) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 block(kTileN, kTileM);
    const dim3 grid((N + kTileN - 1) / kTileN, (M + kTileM - 1) / kTileM);
    int8_gemm_dp4a_kernel<<<grid, block, 0, stream>>>(A, B, scale_a, scale_b, C, M, N, K);
    return cudaGetLastError();
}

}  // namespace hpc_kernels::common
