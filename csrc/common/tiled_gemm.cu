// Native CUDA C++ Shared-Memory Tiled GEMM (FP32)
// Variant 1: 32x32 bank-conflict-free padded shared memory tiles (arbitrary M, N, K)
// Variant 2: float4 vectorized 128-bit global loads with 2D register blocking (BM=64, BN=64, BK=16)

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace hpc_kernels::common {

namespace {

constexpr int kTile32 = 32;

// ---------------------------------------------------------------------------
// Variant 1: 32x32 Shared-Memory Tiled GEMM with +1 column padding
// Padding shifts stride from 32 -> 33 floats, eliminating 32-way SMEM bank
// conflicts during column-strided loads across a warp.
// ---------------------------------------------------------------------------
__global__ void tiled_gemm_smem_f32_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M,
    int N,
    int K) {
    __shared__ float As[kTile32][kTile32 + 1];
    __shared__ float Bs[kTile32][kTile32 + 1];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * kTile32 + ty;
    const int col = blockIdx.x * kTile32 + tx;

    float acc = 0.0f;
    const int num_tiles = (K + kTile32 - 1) / kTile32;

    for (int t = 0; t < num_tiles; ++t) {
        const int a_col = t * kTile32 + tx;
        const int b_row = t * kTile32 + ty;

        As[ty][tx] = (row < M && a_col < K) ? __ldg(&A[static_cast<size_t>(row) * K + a_col]) : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N) ? __ldg(&B[static_cast<size_t>(b_row) * N + col]) : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < kTile32; ++k) {
            acc = fmaf(As[ty][k], Bs[k][tx], acc);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[static_cast<size_t>(row) * N + col] = acc;
    }
}

// ---------------------------------------------------------------------------
// Variant 2: float4 Vectorized Global Load + 2D Register-Blocked Tiled GEMM
// Block tile: BM=64, BN=64, BK=16; Thread tile: TM=4, TN=4 (16x16 = 256 threads).
// Each thread loads one float4 (4 floats = 128 bits) from A and one float4 from B
// per K-tile into padded shared memory, then executes a 4x4 outer-product FMA
// sub-tile in registers (16x arithmetic intensity amplification over SMEM loads).
// Requires M, N, K divisible by 4 and 16-byte aligned pointers; launcher falls
// back to Variant 1 otherwise.
// ---------------------------------------------------------------------------
constexpr int kBM = 64;
constexpr int kBN = 64;
constexpr int kBK = 16;
constexpr int kTM = 4;
constexpr int kTN = 4;

__global__ void tiled_gemm_vec4_f32_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int M,
    int N,
    int K) {
    // Store A transposed in SMEM as [kBK][kBM + 4] so inner loop reads contiguous float4!
    __shared__ float As[kBK][kBM + 4];
    __shared__ float Bs[kBK][kBN + 4];

    const int tid = threadIdx.y * blockDim.x + threadIdx.x;  // 0..255
    const int block_row = blockIdx.y * kBM;
    const int block_col = blockIdx.x * kBN;

    // Thread's 4x4 output tile coordinates within the 64x64 block
    const int thread_row = threadIdx.y * kTM;
    const int thread_col = threadIdx.x * kTN;

    // Vectorized load coordinates (256 threads * 4 floats = 1024 floats = 64 * 16)
    const int a_load_row = tid / (kBK / 4);       // 0..63
    const int a_load_col = (tid % (kBK / 4)) * 4; // 0, 4, 8, 12
    const int b_load_row = tid / (kBN / 4);       // 0..15
    const int b_load_col = (tid % (kBN / 4)) * 4; // 0, 4, ..., 60

    float acc[kTM][kTN];
    #pragma unroll
    for (int i = 0; i < kTM; ++i) {
        #pragma unroll
        for (int j = 0; j < kTN; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    for (int k_base = 0; k_base < K; k_base += kBK) {
        // 128-bit vectorized load of A[block_row + a_load_row, k_base + a_load_col : +4]
        const int g_a_row = block_row + a_load_row;
        const int g_a_col = k_base + a_load_col;
        float4 a_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (g_a_row < M && g_a_col + 3 < K) {
            a_vec = *reinterpret_cast<const float4*>(&A[static_cast<size_t>(g_a_row) * K + g_a_col]);
        } else if (g_a_row < M) {
            const size_t a_off = static_cast<size_t>(g_a_row) * K + g_a_col;
            a_vec.x = (g_a_col + 0 < K) ? A[a_off + 0] : 0.0f;
            a_vec.y = (g_a_col + 1 < K) ? A[a_off + 1] : 0.0f;
            a_vec.z = (g_a_col + 2 < K) ? A[a_off + 2] : 0.0f;
            a_vec.w = (g_a_col + 3 < K) ? A[a_off + 3] : 0.0f;
        }
        As[a_load_col + 0][a_load_row] = a_vec.x;
        As[a_load_col + 1][a_load_row] = a_vec.y;
        As[a_load_col + 2][a_load_row] = a_vec.z;
        As[a_load_col + 3][a_load_row] = a_vec.w;

        // 128-bit vectorized load of B[k_base + b_load_row, block_col + b_load_col : +4]
        const int g_b_row = k_base + b_load_row;
        const int g_b_col = block_col + b_load_col;
        float4 b_vec = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (g_b_row < K && g_b_col + 3 < N) {
            b_vec = *reinterpret_cast<const float4*>(&B[static_cast<size_t>(g_b_row) * N + g_b_col]);
        } else if (g_b_row < K) {
            const size_t b_off = static_cast<size_t>(g_b_row) * N + g_b_col;
            b_vec.x = (g_b_col + 0 < N) ? B[b_off + 0] : 0.0f;
            b_vec.y = (g_b_col + 1 < N) ? B[b_off + 1] : 0.0f;
            b_vec.z = (g_b_col + 2 < N) ? B[b_off + 2] : 0.0f;
            b_vec.w = (g_b_col + 3 < N) ? B[b_off + 3] : 0.0f;
        }
        Bs[b_load_row][b_load_col + 0] = b_vec.x;
        Bs[b_load_row][b_load_col + 1] = b_vec.y;
        Bs[b_load_row][b_load_col + 2] = b_vec.z;
        Bs[b_load_row][b_load_col + 3] = b_vec.w;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < kBK; ++k) {
            float reg_a[kTM];
            float reg_b[kTN];
            #pragma unroll
            for (int i = 0; i < kTM; ++i) {
                reg_a[i] = As[k][thread_row + i];
            }
            #pragma unroll
            for (int j = 0; j < kTN; ++j) {
                reg_b[j] = Bs[k][thread_col + j];
            }
            #pragma unroll
            for (int i = 0; i < kTM; ++i) {
                #pragma unroll
                for (int j = 0; j < kTN; ++j) {
                    acc[i][j] = fmaf(reg_a[i], reg_b[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    // Store 4x4 thread sub-tile (using float4 vectorized stores when in-bounds)
    #pragma unroll
    for (int i = 0; i < kTM; ++i) {
        const int g_row = block_row + thread_row + i;
        const int g_col = block_col + thread_col;
        if (g_row < M && g_col + 3 < N) {
            float4 out_vec = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            *reinterpret_cast<float4*>(&C[static_cast<size_t>(g_row) * N + g_col]) = out_vec;
        } else if (g_row < M) {
            #pragma unroll
            for (int j = 0; j < kTN; ++j) {
                if (g_col + j < N) {
                    C[static_cast<size_t>(g_row) * N + g_col + j] = acc[i][j];
                }
            }
        }
    }
}

inline bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 0xFu) == 0u;
}

}  // namespace

cudaError_t launch_tiled_gemm_f32(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    cudaStream_t stream = nullptr) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 block(kTile32, kTile32);
    const dim3 grid((N + kTile32 - 1) / kTile32, (M + kTile32 - 1) / kTile32);
    tiled_gemm_smem_f32_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
    return cudaGetLastError();
}

cudaError_t launch_tiled_gemm_vec4_f32(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K,
    cudaStream_t stream = nullptr) {
    if (M <= 0 || N <= 0 || K <= 0) {
        return cudaErrorInvalidValue;
    }
    if ((K % 4) != 0 || (N % 4) != 0 || !is_aligned_16(A) || !is_aligned_16(B) || !is_aligned_16(C)) {
        return launch_tiled_gemm_f32(A, B, C, M, N, K, stream);
    }
    const dim3 block(16, 16);
    const dim3 grid((N + kBN - 1) / kBN, (M + kBM - 1) / kBM);
    tiled_gemm_vec4_f32_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
    return cudaGetLastError();
}

}  // namespace hpc_kernels::common
