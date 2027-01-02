// Native CUDA C++ Fused C^1 Keys (Catmull-Rom, a=-0.5) 1D Complex Cubic Interpolation
// Eliminates all 8x intermediate gather buffers and 4x weight HBM allocations in forward & backward.

#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>

namespace hpc_kernels::diff_sar {

namespace {

constexpr int kBlockK = 256;

__device__ __forceinline__ void keys_cubic_weights(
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

__device__ __forceinline__ void keys_cubic_weight_derivs(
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

// ---------------------------------------------------------------------------
// Forward Kernel: Grid = (ceil(K / 256), Na), Block = 256
// ---------------------------------------------------------------------------
__global__ void fused_keys_cubic_fwd_f32_kernel(
    const float* __restrict__ sig_re,
    const float* __restrict__ sig_im,
    const float* __restrict__ idx_f,
    float* __restrict__ out_re,
    float* __restrict__ out_im,
    int na,
    int nr,
    int k_len) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int a = blockIdx.y;
    if (a >= na || k >= k_len) {
        return;
    }

    const size_t out_idx = static_cast<size_t>(a) * k_len + k;
    const float u = __ldg(&idx_f[out_idx]);
    if (u < 1.0f || u >= static_cast<float>(nr - 2)) {
        out_re[out_idx] = 0.0f;
        out_im[out_idx] = 0.0f;
        return;
    }

    const int i0 = static_cast<int>(floorf(u));
    const float t = u - static_cast<float>(i0);
    float w0, w1, w2, w3;
    keys_cubic_weights(t, w0, w1, w2, w3);

    const float* re_row = sig_re + static_cast<size_t>(a) * nr;
    const float* im_row = sig_im + static_cast<size_t>(a) * nr;

    const float vr = fmaf(
        w0, __ldg(&re_row[i0 - 1]),
        fmaf(w1, __ldg(&re_row[i0]),
             fmaf(w2, __ldg(&re_row[i0 + 1]), w3 * __ldg(&re_row[i0 + 2]))));
    const float vi = fmaf(
        w0, __ldg(&im_row[i0 - 1]),
        fmaf(w1, __ldg(&im_row[i0]),
             fmaf(w2, __ldg(&im_row[i0 + 1]), w3 * __ldg(&im_row[i0 + 2]))));

    out_re[out_idx] = vr;
    out_im[out_idx] = vi;
}

// ---------------------------------------------------------------------------
// Backward Kernel: Exact closed-form dw0..dw3 gradient for idx_f + atomicAdd
// scatter for (grad_sig_re, grad_sig_im). Caller must zero grad_sig buffers.
// ---------------------------------------------------------------------------
__global__ void fused_keys_cubic_bwd_f32_kernel(
    const float* __restrict__ grad_out_re,
    const float* __restrict__ grad_out_im,
    const float* __restrict__ sig_re,
    const float* __restrict__ sig_im,
    const float* __restrict__ idx_f,
    float* __restrict__ grad_sig_re,
    float* __restrict__ grad_sig_im,
    float* __restrict__ grad_idx_f,
    int na,
    int nr,
    int k_len) {
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    const int a = blockIdx.y;
    if (a >= na || k >= k_len) {
        return;
    }

    const size_t q_idx = static_cast<size_t>(a) * k_len + k;
    const float u = __ldg(&idx_f[q_idx]);
    if (u < 1.0f || u >= static_cast<float>(nr - 2)) {
        grad_idx_f[q_idx] = 0.0f;
        return;
    }

    const int i0 = static_cast<int>(floorf(u));
    const float t = u - static_cast<float>(i0);
    float w0, w1, w2, w3;
    float dw0, dw1, dw2, dw3;
    keys_cubic_weights(t, w0, w1, w2, w3);
    keys_cubic_weight_derivs(t, dw0, dw1, dw2, dw3);

    const float gor = __ldg(&grad_out_re[q_idx]);
    const float goi = __ldg(&grad_out_im[q_idx]);

    const size_t row_off = static_cast<size_t>(a) * nr;
    const float* re_row = sig_re + row_off;
    const float* im_row = sig_im + row_off;

    const float dy_re_du = fmaf(
        dw0, __ldg(&re_row[i0 - 1]),
        fmaf(dw1, __ldg(&re_row[i0]),
             fmaf(dw2, __ldg(&re_row[i0 + 1]), dw3 * __ldg(&re_row[i0 + 2]))));
    const float dy_im_du = fmaf(
        dw0, __ldg(&im_row[i0 - 1]),
        fmaf(dw1, __ldg(&im_row[i0]),
             fmaf(dw2, __ldg(&im_row[i0 + 1]), dw3 * __ldg(&im_row[i0 + 2]))));

    grad_idx_f[q_idx] = fmaf(gor, dy_re_du, goi * dy_im_du);

    float* gs_re_row = grad_sig_re + row_off;
    float* gs_im_row = grad_sig_im + row_off;
    atomicAdd(&gs_re_row[i0 - 1], gor * w0);
    atomicAdd(&gs_re_row[i0], gor * w1);
    atomicAdd(&gs_re_row[i0 + 1], gor * w2);
    atomicAdd(&gs_re_row[i0 + 2], gor * w3);

    atomicAdd(&gs_im_row[i0 - 1], goi * w0);
    atomicAdd(&gs_im_row[i0], goi * w1);
    atomicAdd(&gs_im_row[i0 + 1], goi * w2);
    atomicAdd(&gs_im_row[i0 + 2], goi * w3);
}

}  // namespace

cudaError_t launch_fused_keys_cubic_fwd_f32(
    const float* sig_re,
    const float* sig_im,
    const float* idx_f,
    float* out_re,
    float* out_im,
    int na,
    int nr,
    int k_len,
    cudaStream_t stream = nullptr) {
    if (na <= 0 || nr <= 0 || k_len <= 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 block(kBlockK);
    const dim3 grid((k_len + kBlockK - 1) / kBlockK, na);
    fused_keys_cubic_fwd_f32_kernel<<<grid, block, 0, stream>>>(
        sig_re, sig_im, idx_f, out_re, out_im, na, nr, k_len);
    return cudaGetLastError();
}

cudaError_t launch_fused_keys_cubic_bwd_f32(
    const float* grad_out_re,
    const float* grad_out_im,
    const float* sig_re,
    const float* sig_im,
    const float* idx_f,
    float* grad_sig_re,
    float* grad_sig_im,
    float* grad_idx_f,
    int na,
    int nr,
    int k_len,
    cudaStream_t stream = nullptr) {
    if (na <= 0 || nr <= 0 || k_len <= 0) {
        return cudaErrorInvalidValue;
    }
    const dim3 block(kBlockK);
    const dim3 grid((k_len + kBlockK - 1) / kBlockK, na);
    fused_keys_cubic_bwd_f32_kernel<<<grid, block, 0, stream>>>(
        grad_out_re, grad_out_im, sig_re, sig_im, idx_f,
        grad_sig_re, grad_sig_im, grad_idx_f, na, nr, k_len);
    return cudaGetLastError();
}

}  // namespace hpc_kernels::diff_sar
