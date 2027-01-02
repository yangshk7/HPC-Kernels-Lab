// Native CUDA C++ Register-Fused Differentiable Time-Domain Complex Backprojection (FP32)
// Fuses 3D slant-range norm + C^1 Keys cubic interpolation + fast sincosf carrier demodulation
// + coherent complex accumulation in registers with ZERO intermediate (Na, K) HBM writes.
// Forward caches sensor trajectory tiles in shared memory; backward uses warp-shuffle reduction
// for atomic-free trajectory gradients grad_apc_pos.

#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

namespace hpc_kernels::diff_sar {

namespace {

constexpr int kBlockThreads = 256;
constexpr int kTileApc = 64;
constexpr int kWarpSize = 32;
constexpr int kMaxWarps = 8;  // 256 / 32

__device__ __forceinline__ void bp_keys_weights(
    float t,
    float& w0,
    float& w1,
    float& w2,
    float& w3) {
    const float t2 = t * t;
    const float t3 = t2 * t;
    w0 = fmaf(-0.5f, t3, fmaf(1.0f, t2, -0.5f * t));
    w1 = fmaf(1.5f, t3, fmaf(-2.5f, t2, 1.0f));
    w2 = fmaf(-1.5f, t3, fmaf(2.0f, t2, 0.5f * t));
    w3 = fmaf(0.5f, t3, -0.5f * t2);
}

__device__ __forceinline__ void bp_keys_weight_derivs(
    float t,
    float& dw0,
    float& dw1,
    float& dw2,
    float& dw3) {
    const float t2 = t * t;
    dw0 = fmaf(-1.5f, t2, fmaf(2.0f, t, -0.5f));
    dw1 = fmaf(4.5f, t2, -5.0f * t);
    dw2 = fmaf(-4.5f, t2, fmaf(4.0f, t, 0.5f));
    dw3 = fmaf(1.5f, t2, -1.0f * t);
}

__device__ __forceinline__ float bp_warp_reduce_sum(float val) {
    constexpr unsigned int kFullMask = 0xffffffffu;
    #pragma unroll
    for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(kFullMask, val, offset);
    }
    return val;
}

// ---------------------------------------------------------------------------
// Fused Forward Kernel: 1 thread per target pixel k, SMEM-tiled APC positions
// ---------------------------------------------------------------------------
__global__ void fused_bp_fwd_f32_kernel(
    const float* __restrict__ echo_re,
    const float* __restrict__ echo_im,
    const float* __restrict__ apc_pos,   // [Na, 3]
    const float* __restrict__ grid_xyz,  // [K, 3]
    float* __restrict__ slc_re,          // [K]
    float* __restrict__ slc_im,          // [K]
    int na,
    int nr,
    int k_len,
    float r0,
    float inv_dr,
    float wavenumber) {
    __shared__ float smem_apc[kTileApc][3];

    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const bool active = (k < k_len);

    float gx = 0.0f;
    float gy = 0.0f;
    float gz = 0.0f;
    if (active) {
        const size_t g_off = static_cast<size_t>(k) * 3;
        gx = __ldg(&grid_xyz[g_off + 0]);
        gy = __ldg(&grid_xyz[g_off + 1]);
        gz = __ldg(&grid_xyz[g_off + 2]);
    }

    float acc_re = 0.0f;
    float acc_im = 0.0f;
    const float nr_limit = static_cast<float>(nr - 2);

    for (int a_base = 0; a_base < na; a_base += kTileApc) {
        const int tile_len = (a_base + kTileApc <= na) ? kTileApc : (na - a_base);

        // Cooperatively stage APC positions [a_base : a_base + tile_len] into shared memory
        if (threadIdx.x < tile_len) {
            const size_t apc_off = static_cast<size_t>(a_base + threadIdx.x) * 3;
            smem_apc[threadIdx.x][0] = __ldg(&apc_pos[apc_off + 0]);
            smem_apc[threadIdx.x][1] = __ldg(&apc_pos[apc_off + 1]);
            smem_apc[threadIdx.x][2] = __ldg(&apc_pos[apc_off + 2]);
        }
        __syncthreads();

        if (active) {
            for (int t_idx = 0; t_idx < tile_len; ++t_idx) {
                const int a = a_base + t_idx;
                const float dx = smem_apc[t_idx][0] - gx;
                const float dy = smem_apc[t_idx][1] - gy;
                const float dz = smem_apc[t_idx][2] - gz;
                const float rng = sqrtf(fmaf(dx, dx, fmaf(dy, dy, dz * dz)));
                const float u = (rng - r0) * inv_dr;

                if (u >= 1.0f && u < nr_limit) {
                    const int i0 = static_cast<int>(floorf(u));
                    const float t = u - static_cast<float>(i0);
                    float w0, w1, w2, w3;
                    bp_keys_weights(t, w0, w1, w2, w3);

                    const size_t row_off = static_cast<size_t>(a) * nr;
                    const float* re_row = echo_re + row_off;
                    const float* im_row = echo_im + row_off;

                    const float e_re = fmaf(
                        w0, __ldg(&re_row[i0 - 1]),
                        fmaf(w1, __ldg(&re_row[i0]),
                             fmaf(w2, __ldg(&re_row[i0 + 1]), w3 * __ldg(&re_row[i0 + 2]))));
                    const float e_im = fmaf(
                        w0, __ldg(&im_row[i0 - 1]),
                        fmaf(w1, __ldg(&im_row[i0]),
                             fmaf(w2, __ldg(&im_row[i0 + 1]), w3 * __ldg(&im_row[i0 + 2]))));

                    float sin_p, cos_p;
                    sincosf(wavenumber * rng, &sin_p, &cos_p);

                    acc_re = fmaf(e_re, cos_p, fmaf(-e_im, sin_p, acc_re));
                    acc_im = fmaf(e_re, sin_p, fmaf(e_im, cos_p, acc_im));
                }
            }
        }
        __syncthreads();
    }

    if (active) {
        slc_re[k] = acc_re;
        slc_im[k] = acc_im;
    }
}

// ---------------------------------------------------------------------------
// Fused Backward Kernel: 1 block per pulse a
//   - Warp-shuffle block reduction for grad_apc_pos[a, 0:3] (ZERO global atomics!)
//   - Row-local atomicAdd into grad_echo_re[a, :] / grad_echo_im[a, :]
// Caller must zero grad_echo_re and grad_echo_im before launch.
// ---------------------------------------------------------------------------
__global__ void fused_bp_bwd_f32_kernel(
    const float* __restrict__ grad_slc_re,
    const float* __restrict__ grad_slc_im,
    const float* __restrict__ echo_re,
    const float* __restrict__ echo_im,
    const float* __restrict__ apc_pos,
    const float* __restrict__ grid_xyz,
    float* __restrict__ grad_echo_re,
    float* __restrict__ grad_echo_im,
    float* __restrict__ grad_apc_pos,
    int na,
    int nr,
    int k_len,
    float r0,
    float inv_dr,
    float wavenumber) {
    const int a = blockIdx.x;
    if (a >= na) {
        return;
    }

    const size_t apc_off = static_cast<size_t>(a) * 3;
    const float px = __ldg(&apc_pos[apc_off + 0]);
    const float py = __ldg(&apc_pos[apc_off + 1]);
    const float pz = __ldg(&apc_pos[apc_off + 2]);

    const size_t row_off = static_cast<size_t>(a) * nr;
    const float* re_row = echo_re + row_off;
    const float* im_row = echo_im + row_off;
    float* gre_row = grad_echo_re + row_off;
    float* gim_row = grad_echo_im + row_off;

    const float nr_limit = static_cast<float>(nr - 2);
    float g_px = 0.0f;
    float g_py = 0.0f;
    float g_pz = 0.0f;

    for (int k = threadIdx.x; k < k_len; k += blockDim.x) {
        const size_t g_off = static_cast<size_t>(k) * 3;
        const float dx = px - __ldg(&grid_xyz[g_off + 0]);
        const float dy = py - __ldg(&grid_xyz[g_off + 1]);
        const float dz = pz - __ldg(&grid_xyz[g_off + 2]);
        const float rng = sqrtf(fmaf(dx, dx, fmaf(dy, dy, dz * dz)));
        const float u = (rng - r0) * inv_dr;

        if (u >= 1.0f && u < nr_limit && rng > 0.0f) {
            const int i0 = static_cast<int>(floorf(u));
            const float t = u - static_cast<float>(i0);
            float w0, w1, w2, w3;
            float dw0, dw1, dw2, dw3;
            bp_keys_weights(t, w0, w1, w2, w3);
            bp_keys_weight_derivs(t, dw0, dw1, dw2, dw3);

            const float r_m1 = __ldg(&re_row[i0 - 1]);
            const float r_0 = __ldg(&re_row[i0]);
            const float r_p1 = __ldg(&re_row[i0 + 1]);
            const float r_p2 = __ldg(&re_row[i0 + 2]);

            const float i_m1 = __ldg(&im_row[i0 - 1]);
            const float i_0 = __ldg(&im_row[i0]);
            const float i_p1 = __ldg(&im_row[i0 + 1]);
            const float i_p2 = __ldg(&im_row[i0 + 2]);

            const float e_re = fmaf(w0, r_m1, fmaf(w1, r_0, fmaf(w2, r_p1, w3 * r_p2)));
            const float e_im = fmaf(w0, i_m1, fmaf(w1, i_0, fmaf(w2, i_p1, w3 * i_p2)));
            const float de_re_du = fmaf(dw0, r_m1, fmaf(dw1, r_0, fmaf(dw2, r_p1, dw3 * r_p2)));
            const float de_im_du = fmaf(dw0, i_m1, fmaf(dw1, i_0, fmaf(dw2, i_p1, dw3 * i_p2)));

            float sin_p, cos_p;
            sincosf(wavenumber * rng, &sin_p, &cos_p);
            const float z_re = fmaf(e_re, cos_p, -e_im * sin_p);
            const float z_im = fmaf(e_re, sin_p, e_im * cos_p);

            const float gr = __ldg(&grad_slc_re[k]);
            const float gi = __ldg(&grad_slc_im[k]);

            const float grad_e_re = fmaf(gr, cos_p, gi * sin_p);
            const float grad_e_im = fmaf(-gr, sin_p, gi * cos_p);

            atomicAdd(&gre_row[i0 - 1], grad_e_re * w0);
            atomicAdd(&gre_row[i0], grad_e_re * w1);
            atomicAdd(&gre_row[i0 + 1], grad_e_re * w2);
            atomicAdd(&gre_row[i0 + 2], grad_e_re * w3);

            atomicAdd(&gim_row[i0 - 1], grad_e_im * w0);
            atomicAdd(&gim_row[i0], grad_e_im * w1);
            atomicAdd(&gim_row[i0 + 1], grad_e_im * w2);
            atomicAdd(&gim_row[i0 + 2], grad_e_im * w3);

            const float dl_dr_interp = fmaf(grad_e_re, de_re_du, grad_e_im * de_im_du) * inv_dr;
            const float dl_dr_phase = wavenumber * fmaf(gi, z_re, -gr * z_im);
            const float coeff = (dl_dr_interp + dl_dr_phase) / rng;

            g_px = fmaf(coeff, dx, g_px);
            g_py = fmaf(coeff, dy, g_py);
            g_pz = fmaf(coeff, dz, g_pz);
        }
    }

    // Block-level reduction for grad_apc_pos[a, 0:3]
    g_px = bp_warp_reduce_sum(g_px);
    g_py = bp_warp_reduce_sum(g_py);
    g_pz = bp_warp_reduce_sum(g_pz);

    __shared__ float smem_g[3][kMaxWarps];
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp_id = threadIdx.x >> 5;
    if (lane == 0) {
        smem_g[0][warp_id] = g_px;
        smem_g[1][warp_id] = g_py;
        smem_g[2][warp_id] = g_pz;
    }
    __syncthreads();

    if (warp_id == 0) {
        float vx = (lane < kMaxWarps) ? smem_g[0][lane] : 0.0f;
        float vy = (lane < kMaxWarps) ? smem_g[1][lane] : 0.0f;
        float vz = (lane < kMaxWarps) ? smem_g[2][lane] : 0.0f;
        vx = bp_warp_reduce_sum(vx);
        vy = bp_warp_reduce_sum(vy);
        vz = bp_warp_reduce_sum(vz);
        if (lane == 0) {
            grad_apc_pos[apc_off + 0] = vx;
            grad_apc_pos[apc_off + 1] = vy;
            grad_apc_pos[apc_off + 2] = vz;
        }
    }
}

}  // namespace

cudaError_t launch_fused_bp_fwd_f32(
    const float* echo_re,
    const float* echo_im,
    const float* apc_pos,
    const float* grid_xyz,
    float* slc_re,
    float* slc_im,
    int na,
    int nr,
    int k_len,
    float r0,
    float dr,
    float wavenumber,
    cudaStream_t stream = nullptr) {
    if (na <= 0 || nr <= 0 || k_len <= 0 || dr <= 0.0f) {
        return cudaErrorInvalidValue;
    }
    const dim3 block(kBlockThreads);
    const dim3 grid((k_len + kBlockThreads - 1) / kBlockThreads);
    fused_bp_fwd_f32_kernel<<<grid, block, 0, stream>>>(
        echo_re, echo_im, apc_pos, grid_xyz, slc_re, slc_im,
        na, nr, k_len, r0, 1.0f / dr, wavenumber);
    return cudaGetLastError();
}

cudaError_t launch_fused_bp_bwd_f32(
    const float* grad_slc_re,
    const float* grad_slc_im,
    const float* echo_re,
    const float* echo_im,
    const float* apc_pos,
    const float* grid_xyz,
    float* grad_echo_re,
    float* grad_echo_im,
    float* grad_apc_pos,
    int na,
    int nr,
    int k_len,
    float r0,
    float dr,
    float wavenumber,
    cudaStream_t stream = nullptr) {
    if (na <= 0 || nr <= 0 || k_len <= 0 || dr <= 0.0f) {
        return cudaErrorInvalidValue;
    }
    const dim3 block(kBlockThreads);
    const dim3 grid(na);
    fused_bp_bwd_f32_kernel<<<grid, block, 0, stream>>>(
        grad_slc_re, grad_slc_im, echo_re, echo_im, apc_pos, grid_xyz,
        grad_echo_re, grad_echo_im, grad_apc_pos,
        na, nr, k_len, r0, 1.0f / dr, wavenumber);
    return cudaGetLastError();
}

}  // namespace hpc_kernels::diff_sar
