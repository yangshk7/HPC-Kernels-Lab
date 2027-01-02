// Native CUDA C++ PagedAttention V1 Decode Kernel (FP32, GQA + Block-Table KV Cache)
// 1 block per (batch, head), warp-shuffle dot products & streaming online-softmax across
// non-contiguous physical KV cache blocks with zero intermediate score materialization.

#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace hpc_kernels::common {

namespace {

constexpr int kWarpSize = 32;
constexpr int kMaxHeadDim = 256;

__device__ __forceinline__ float pa_warp_reduce_sum(float val) {
    constexpr unsigned int kFullMask = 0xffffffffu;
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

// 1 warp (32 threads) per (batch, head) -> ultra-low sync overhead for decode latency.
__global__ void paged_attention_v1_f32_kernel(
    const float* __restrict__ q,             // [B, num_heads, head_dim]
    const float* __restrict__ k_cache,       // [num_blocks, num_kv_heads, block_size, head_dim]
    const float* __restrict__ v_cache,       // [num_blocks, num_kv_heads, block_size, head_dim]
    const int32_t* __restrict__ block_tables,// [B, max_blocks_per_seq]
    const int32_t* __restrict__ context_lens,// [B]
    float* __restrict__ out,                 // [B, num_heads, head_dim]
    int num_heads,
    int num_kv_heads,
    int block_size,
    int head_dim,
    int max_blocks_per_seq,
    float scale) {
    const int b_idx = blockIdx.x;
    const int h_idx = blockIdx.y;
    const int lane = threadIdx.x;  // [0, 31]

    const int ctx_len = context_lens[b_idx];
    const size_t q_off = (static_cast<size_t>(b_idx) * num_heads + h_idx) * head_dim;
    if (ctx_len <= 0) {
        for (int d = lane; d < head_dim; d += kWarpSize) {
            out[q_off + d] = 0.0f;
        }
        return;
    }

    const int gqa_group = num_heads / num_kv_heads;
    const int kv_h = h_idx / gqa_group;

    // Cache query vector and running output accumulator in registers (up to 8 floats/lane for D<=256).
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

    const int n_pages = (ctx_len + block_size - 1) / block_size;
    const size_t kv_blk_stride = static_cast<size_t>(num_kv_heads) * block_size * head_dim;
    const size_t kv_head_stride = static_cast<size_t>(block_size) * head_dim;

    for (int p = 0; p < n_pages; ++p) {
        const int phys_blk = block_tables[static_cast<size_t>(b_idx) * max_blocks_per_seq + p];
        const size_t kv_base = static_cast<size_t>(phys_blk) * kv_blk_stride + static_cast<size_t>(kv_h) * kv_head_stride;
        const int valid_toks = min(block_size, ctx_len - p * block_size);

        for (int t = 0; t < valid_toks; ++t) {
            const size_t tok_off = kv_base + static_cast<size_t>(t) * head_dim;
            float dot = 0.0f;
            for (int i = 0; i < iters_d; ++i) {
                const int d = i * kWarpSize + lane;
                if (d < head_dim) {
                    dot = fmaf(q_reg[i], __ldg(&k_cache[tok_off + d]), dot);
                }
            }
            dot = pa_warp_reduce_sum(dot) * scale;
            const float score = __shfl_sync(0xffffffffu, dot, 0);

            const float m_new = fmaxf(m_i, score);
            const float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
            const float p_w = expf(score - m_new);
            l_i = fmaf(l_i, alpha, p_w);
            for (int i = 0; i < iters_d; ++i) {
                const int d = i * kWarpSize + lane;
                if (d < head_dim) {
                    acc_reg[i] = fmaf(acc_reg[i], alpha, p_w * __ldg(&v_cache[tok_off + d]));
                }
            }
            m_i = m_new;
        }
    }

    const float inv_l = 1.0f / fmaxf(l_i, 1e-12f);
    for (int i = 0; i < iters_d; ++i) {
        const int d = i * kWarpSize + lane;
        if (d < head_dim) {
            out[q_off + d] = acc_reg[i] * inv_l;
        }
    }
}

}  // namespace

cudaError_t launch_paged_attention_f32(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    const int32_t* block_tables,
    const int32_t* context_lens,
    float* out,
    int batch_size,
    int num_heads,
    int num_kv_heads,
    int block_size,
    int head_dim,
    int max_blocks_per_seq,
    float scale,
    cudaStream_t stream = nullptr) {
    if (batch_size <= 0 || num_heads <= 0 || num_kv_heads <= 0 || (num_heads % num_kv_heads) != 0 ||
        block_size <= 0 || head_dim <= 0 || head_dim > kMaxHeadDim || max_blocks_per_seq <= 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 grid(batch_size, num_heads);
    const dim3 block(kWarpSize);
    paged_attention_v1_f32_kernel<<<grid, block, 0, stream>>>(
        q, k_cache, v_cache, block_tables, context_lens, out,
        num_heads, num_kv_heads, block_size, head_dim, max_blocks_per_seq, scale);
    return cudaGetLastError();
}

}  // namespace hpc_kernels::common
