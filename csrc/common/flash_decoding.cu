// Native CUDA C++20 FlashDecoding 2-Stage Split-K Parallel Decode Attention (FP32, GQA)
// Stage 1: Launches (B, H, num_splits) warp CTAs to saturate SMs on small-batch long-context decode,
//          computing exact warp-shuffle online-softmax partials (O_s, m_s, l_s) per KV partition.
// Stage 2: Launches (B, H) warp CTAs to combine all non-empty splits via exact log-sum-exp weighting:
//          m = max_s m_s, w_s = l_s * exp(m_s - m), O = sum_s (w_s * O_s) / sum_s w_s.

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace hpc_kernels::common {

namespace {

constexpr int kWarpSize = 32;
constexpr int kMaxHeadDim = 256;

__device__ __forceinline__ float fd_warp_reduce_sum(float val) {
    constexpr unsigned int kFullMask = 0xffffffffu;
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

__device__ __forceinline__ float fd_warp_reduce_max(float val) {
    constexpr unsigned int kFullMask = 0xffffffffu;
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(kFullMask, val, offset));
    }
    return val;
}

// ---------------------------------------------------------------------------
// Stage 1: Grid = (B, H, num_splits), Block = 32 (1 warp per split)
// ---------------------------------------------------------------------------
__global__ void flash_decoding_splitk_f32_kernel(
    const float* __restrict__ q,           // [B, H, D]
    const float* __restrict__ k,           // [B, H_kv, S_kv, D]
    const float* __restrict__ v,           // [B, H_kv, S_kv, D]
    float* __restrict__ partial_out,       // [B, H, num_splits, D]
    float* __restrict__ partial_m,         // [B, H, num_splits]
    float* __restrict__ partial_l,         // [B, H, num_splits]
    int num_heads,
    int num_kv_heads,
    int kv_len,
    int head_dim,
    int num_splits,
    float scale) {
    const int b_idx = blockIdx.x;
    const int h_idx = blockIdx.y;
    const int s_idx = blockIdx.z;
    const int lane = threadIdx.x;  // [0, 31]

    const size_t stat_off =
        (static_cast<size_t>(b_idx) * num_heads + h_idx) * num_splits + s_idx;
    const size_t po_off = stat_off * head_dim;

    const int split_len = (kv_len + num_splits - 1) / num_splits;
    const int start = s_idx * split_len;
    const int end = min(kv_len, start + split_len);

    // Handle empty splits cleanly (e.g., when num_splits > kv_len).
    if (start >= end || kv_len <= 0) {
        for (int d = lane; d < head_dim; d += kWarpSize) {
            partial_out[po_off + d] = 0.0f;
        }
        if (lane == 0) {
            partial_m[stat_off] = -FLT_MAX;
            partial_l[stat_off] = 0.0f;
        }
        return;
    }

    const int gqa_group = num_heads / num_kv_heads;
    const int kv_h = h_idx / gqa_group;
    const size_t q_off = (static_cast<size_t>(b_idx) * num_heads + h_idx) * head_dim;
    const size_t kv_base =
        (static_cast<size_t>(b_idx) * num_kv_heads + kv_h) * static_cast<size_t>(kv_len) * head_dim;

    // Cache query vector and partial output accumulator in per-lane registers (D <= 256).
    float q_reg[kMaxHeadDim / kWarpSize];
    float acc_reg[kMaxHeadDim / kWarpSize];
    const int iters_d = min((head_dim + kWarpSize - 1) / kWarpSize, kMaxHeadDim / kWarpSize);

    #pragma unroll
    for (int i = 0; i < (kMaxHeadDim / kWarpSize); ++i) {
        const int d = i * kWarpSize + lane;
        q_reg[i] = (d < head_dim) ? __ldg(&q[q_off + d]) : 0.0f;
        acc_reg[i] = 0.0f;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    for (int t = start; t < end; ++t) {
        const size_t tok_off = kv_base + static_cast<size_t>(t) * head_dim;
        float dot = 0.0f;
        for (int i = 0; i < iters_d; ++i) {
            const int d = i * kWarpSize + lane;
            if (d < head_dim) {
                dot = fmaf(q_reg[i], __ldg(&k[tok_off + d]), dot);
            }
        }
        dot = fd_warp_reduce_sum(dot) * scale;
        const float score = __shfl_sync(0xffffffffu, dot, 0);

        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        const float p_w = expf(score - m_new);
        l_i = fmaf(l_i, alpha, p_w);
        for (int i = 0; i < iters_d; ++i) {
            const int d = i * kWarpSize + lane;
            if (d < head_dim) {
                acc_reg[i] = fmaf(acc_reg[i], alpha, p_w * __ldg(&v[tok_off + d]));
            }
        }
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (int i = 0; i < iters_d; ++i) {
        const int d = i * kWarpSize + lane;
        if (d < head_dim) {
            partial_out[po_off + d] = acc_reg[i] * inv_l;
        }
    }
    if (lane == 0) {
        partial_m[stat_off] = m_i;
        partial_l[stat_off] = l_i;
    }
}

// ---------------------------------------------------------------------------
// Stage 2: Exact Log-Sum-Exp Reduce — Grid = (B, H), Block = 32
// ---------------------------------------------------------------------------
__global__ void flash_decoding_reduce_f32_kernel(
    const float* __restrict__ partial_out,  // [B, H, num_splits, D]
    const float* __restrict__ partial_m,    // [B, H, num_splits]
    const float* __restrict__ partial_l,    // [B, H, num_splits]
    float* __restrict__ out,                // [B, H, D]
    int num_heads,
    int head_dim,
    int num_splits) {
    const int b_idx = blockIdx.x;
    const int h_idx = blockIdx.y;
    const int lane = threadIdx.x;  // [0, 31]

    const size_t bh_idx = static_cast<size_t>(b_idx) * num_heads + h_idx;
    const size_t stat_base = bh_idx * num_splits;
    const size_t out_base = bh_idx * head_dim;

    // Pass 1: Global max across all non-empty splits.
    float local_m = -FLT_MAX;
    for (int s = lane; s < num_splits; s += kWarpSize) {
        const float ls = __ldg(&partial_l[stat_base + s]);
        if (ls > 0.0f) {
            local_m = fmaxf(local_m, __ldg(&partial_m[stat_base + s]));
        }
    }
    local_m = fd_warp_reduce_max(local_m);
    const float m_max = __shfl_sync(0xffffffffu, local_m, 0);

    // Pass 2: Global rescaled denominator sum_s (l_s * exp(m_s - m_max)).
    float local_w_sum = 0.0f;
    for (int s = lane; s < num_splits; s += kWarpSize) {
        const float ls = __ldg(&partial_l[stat_base + s]);
        if (ls > 0.0f) {
            const float ms = __ldg(&partial_m[stat_base + s]);
            local_w_sum += ls * expf(ms - m_max);
        }
    }
    local_w_sum = fd_warp_reduce_sum(local_w_sum);
    const float w_sum = __shfl_sync(0xffffffffu, local_w_sum, 0);
    const float inv_w_sum = (w_sum > 0.0f) ? (1.0f / w_sum) : 0.0f;

    // Pass 3: Weighted combination across head_dim (coalesced along d).
    for (int d = lane; d < head_dim; d += kWarpSize) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const float ls = __ldg(&partial_l[stat_base + s]);
            if (ls > 0.0f) {
                const float ms = __ldg(&partial_m[stat_base + s]);
                const float ws = ls * expf(ms - m_max);
                const size_t po_idx = (stat_base + s) * head_dim + d;
                acc = fmaf(ws, __ldg(&partial_out[po_idx]), acc);
            }
        }
        out[out_base + d] = acc * inv_w_sum;
    }
}

}  // namespace

cudaError_t launch_flash_decoding_splitk_f32(
    const float* q,
    const float* k,
    const float* v,
    float* partial_out,
    float* partial_m,
    float* partial_l,
    int batch_size,
    int num_heads,
    int num_kv_heads,
    int kv_len,
    int head_dim,
    int num_splits,
    float scale,
    cudaStream_t stream = nullptr) {
    if (batch_size <= 0 || num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0 ||
        kv_len < 0 || num_splits <= 0 || head_dim <= 0 || head_dim > kMaxHeadDim) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(batch_size, num_heads, num_splits);
    const dim3 block(kWarpSize);
    flash_decoding_splitk_f32_kernel<<<grid, block, 0, stream>>>(
        q, k, v, partial_out, partial_m, partial_l,
        num_heads, num_kv_heads, kv_len, head_dim, num_splits, scale);
    return cudaGetLastError();
}

cudaError_t launch_flash_decoding_reduce_f32(
    const float* partial_out,
    const float* partial_m,
    const float* partial_l,
    float* out,
    int batch_size,
    int num_heads,
    int head_dim,
    int num_splits,
    cudaStream_t stream = nullptr) {
    if (batch_size <= 0 || num_heads <= 0 || head_dim <= 0 || num_splits <= 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(batch_size, num_heads);
    const dim3 block(kWarpSize);
    flash_decoding_reduce_f32_kernel<<<grid, block, 0, stream>>>(
        partial_out, partial_m, partial_l, out, num_heads, head_dim, num_splits);
    return cudaGetLastError();
}

}  // namespace hpc_kernels::common
