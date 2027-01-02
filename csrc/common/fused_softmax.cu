// Native CUDA C++ Warp-Shuffle (__shfl_down_sync) Online Softmax & Fused RMSNorm (FP32)
// Eliminates intermediate HBM passes using associative online (max, sum) reduction across
// warp lanes and block warps.

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>

namespace hpc_kernels::common {

namespace {

constexpr int kWarpSize = 32;
constexpr int kMaxWarps = 32;  // Up to 1024 threads/block

struct OnlineSoftmaxState {
    float m;  // Running maximum
    float d;  // Running exp-sum normalizer
};

__device__ __forceinline__ OnlineSoftmaxState combine_online_state(
    OnlineSoftmaxState a,
    OnlineSoftmaxState b) {
    if (a.d == 0.0f && a.m == -FLT_MAX) {
        return b;
    }
    if (b.d == 0.0f && b.m == -FLT_MAX) {
        return a;
    }
    const float m_new = fmaxf(a.m, b.m);
    const float d_new = a.d * expf(a.m - m_new) + b.d * expf(b.m - m_new);
    return {m_new, d_new};
}

__device__ __forceinline__ OnlineSoftmaxState warp_reduce_online_softmax(OnlineSoftmaxState val) {
    constexpr unsigned int kFullMask = 0xffffffffu;
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        OnlineSoftmaxState other;
        other.m = __shfl_down_sync(kFullMask, val.m, offset);
        other.d = __shfl_down_sync(kFullMask, val.d, offset);
        val = combine_online_state(val, other);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    constexpr unsigned int kFullMask = 0xffffffffu;
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

// ---------------------------------------------------------------------------
// Fused Warp-Shuffle Online Softmax (1 block per row, arbitrary row width N)
// ---------------------------------------------------------------------------
__global__ void fused_online_softmax_f32_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int rows,
    int cols) {
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    const float* x_row = X + static_cast<size_t>(row) * cols;
    float* y_row = Y + static_cast<size_t>(row) * cols;

    // Pass 1: Thread-local online (m, d) accumulation across strided columns
    OnlineSoftmaxState local{-FLT_MAX, 0.0f};
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        const float v = __ldg(&x_row[col]);
        local = combine_online_state(local, {v, 1.0f});
    }

    // Intra-warp shuffle reduction
    local = warp_reduce_online_softmax(local);

    __shared__ float smem_m[kMaxWarps];
    __shared__ float smem_d[kMaxWarps];
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + kWarpSize - 1) >> 5;

    if (lane == 0) {
        smem_m[warp_id] = local.m;
        smem_d[warp_id] = local.d;
    }
    __syncthreads();

    // Cross-warp reduction in warp 0
    if (warp_id == 0) {
        OnlineSoftmaxState w_state =
            (lane < num_warps) ? OnlineSoftmaxState{smem_m[lane], smem_d[lane]}
                               : OnlineSoftmaxState{-FLT_MAX, 0.0f};
        w_state = warp_reduce_online_softmax(w_state);
        if (lane == 0) {
            smem_m[0] = w_state.m;
            smem_d[0] = w_state.d;
        }
    }
    __syncthreads();

    const float row_max = smem_m[0];
    const float inv_denom = 1.0f / smem_d[0];

    // Pass 2: Normalize and write output coalesced
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        const float v = __ldg(&x_row[col]);
        y_row[col] = expf(v - row_max) * inv_denom;
    }
}

// ---------------------------------------------------------------------------
// Fused Warp-Shuffle RMSNorm (1 block per row, arbitrary hidden dimension N)
// ---------------------------------------------------------------------------
__global__ void fused_rmsnorm_f32_kernel(
    const float* __restrict__ X,
    const float* __restrict__ W,
    float* __restrict__ Y,
    int rows,
    int cols,
    float eps) {
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    const float* x_row = X + static_cast<size_t>(row) * cols;
    float* y_row = Y + static_cast<size_t>(row) * cols;

    float sum_sq = 0.0f;
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        const float v = __ldg(&x_row[col]);
        sum_sq = fmaf(v, v, sum_sq);
    }

    sum_sq = warp_reduce_sum(sum_sq);

    __shared__ float smem_sum[kMaxWarps];
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp_id = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + kWarpSize - 1) >> 5;

    if (lane == 0) {
        smem_sum[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        float w_sum = (lane < num_warps) ? smem_sum[lane] : 0.0f;
        w_sum = warp_reduce_sum(w_sum);
        if (lane == 0) {
            smem_sum[0] = rsqrtf(w_sum / static_cast<float>(cols) + eps);
        }
    }
    __syncthreads();

    const float inv_rms = smem_sum[0];
    for (int col = threadIdx.x; col < cols; col += blockDim.x) {
        y_row[col] = __ldg(&x_row[col]) * inv_rms * __ldg(&W[col]);
    }
}

inline int choose_block_threads(int cols) {
    int threads = 128;
    while (threads < cols && threads < 512) {
        threads <<= 1;
    }
    return threads;
}

}  // namespace

cudaError_t launch_fused_online_softmax_f32(
    const float* X,
    float* Y,
    int rows,
    int cols,
    cudaStream_t stream = nullptr) {
    if (rows <= 0 || cols <= 0) {
        return cudaErrorInvalidValue;
    }
    const int threads = choose_block_threads(cols);
    fused_online_softmax_f32_kernel<<<rows, threads, 0, stream>>>(X, Y, rows, cols);
    return cudaGetLastError();
}

cudaError_t launch_fused_rmsnorm_f32(
    const float* X,
    const float* W,
    float* Y,
    int rows,
    int cols,
    float eps,
    cudaStream_t stream = nullptr) {
    if (rows <= 0 || cols <= 0) {
        return cudaErrorInvalidValue;
    }
    const int threads = choose_block_threads(cols);
    fused_rmsnorm_f32_kernel<<<rows, threads, 0, stream>>>(X, W, Y, rows, cols, eps);
    return cudaGetLastError();
}

}  // namespace hpc_kernels::common
