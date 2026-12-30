// PyBind11 / PyTorch C++20 Extension Bindings for HPC-Kernels-Lab Native CUDA Kernels
// Exposes Module A (GEMM, Online Softmax, RMSNorm, RoPE, SwiGLU, __dp4a INT8 GEMM) and
// Module B (Fused Keys Cubic Interpolation, Differentiable Time-Domain Backprojection)
// with strict contiguous/device/dtype validation and current CUDA stream forwarding.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>
#include <tuple>

namespace hpc_kernels::common {

cudaError_t launch_tiled_gemm_f32(
    const float* A, const float* B, float* C, int M, int N, int K, cudaStream_t stream);
cudaError_t launch_tiled_gemm_vec4_f32(
    const float* A, const float* B, float* C, int M, int N, int K, cudaStream_t stream);
cudaError_t launch_fused_online_softmax_f32(
    const float* X, float* Y, int rows, int cols, cudaStream_t stream);
cudaError_t launch_fused_rmsnorm_f32(
    const float* X, const float* W, float* Y, int rows, int cols, float eps, cudaStream_t stream);
cudaError_t launch_fused_rope_fwd_f32(
    const float* X, const float* cos_tab, const float* sin_tab, float* Y,
    int total_rows, int seq_len, int half_dim, cudaStream_t stream);
cudaError_t launch_fused_rope_bwd_f32(
    const float* grad_Y, const float* cos_tab, const float* sin_tab, float* grad_X,
    int total_rows, int seq_len, int half_dim, cudaStream_t stream);
cudaError_t launch_fused_swiglu_fwd_f32(
    const float* gate, const float* up, float* out, size_t n_elems, cudaStream_t stream);
cudaError_t launch_fused_swiglu_bwd_f32(
    const float* grad_out, const float* gate, const float* up,
    float* grad_gate, float* grad_up, size_t n_elems, cudaStream_t stream);
cudaError_t launch_int8_gemm_dp4a(
    const int8_t* A, const int8_t* B, const float* scale_a, const float* scale_b,
    float* C, int M, int N, int K, cudaStream_t stream);
cudaError_t launch_paged_attention_f32(
    const float* q, const float* k_cache, const float* v_cache,
    const int32_t* block_tables, const int32_t* context_lens, float* out,
    int batch_size, int num_heads, int num_kv_heads, int block_size,
    int head_dim, int max_blocks_per_seq, float scale, cudaStream_t stream);
cudaError_t launch_fp8_block_gemm_f32(
    const uint8_t* A, const uint8_t* B, const float* scale_a, const float* scale_b,
    float* C, int M, int N, int K, int block_k, int block_n, cudaStream_t stream);
cudaError_t launch_flash_decoding_splitk_f32(
    const float* q, const float* k, const float* v,
    float* partial_out, float* partial_m, float* partial_l,
    int batch_size, int num_heads, int num_kv_heads, int kv_len,
    int head_dim, int num_splits, float scale, cudaStream_t stream);
cudaError_t launch_flash_decoding_reduce_f32(
    const float* partial_out, const float* partial_m, const float* partial_l,
    float* out, int batch_size, int num_heads, int head_dim,
    int num_splits, cudaStream_t stream);

}  // namespace hpc_kernels::common

namespace hpc_kernels::diff_sar {

cudaError_t launch_fused_keys_cubic_fwd_f32(
    const float* sig_re, const float* sig_im, const float* idx_f,
    float* out_re, float* out_im, int na, int nr, int k_len, cudaStream_t stream);
cudaError_t launch_fused_keys_cubic_bwd_f32(
    const float* grad_out_re, const float* grad_out_im,
    const float* sig_re, const float* sig_im, const float* idx_f,
    float* grad_sig_re, float* grad_sig_im, float* grad_idx_f,
    int na, int nr, int k_len, cudaStream_t stream);
cudaError_t launch_fused_bp_fwd_f32(
    const float* echo_re, const float* echo_im, const float* apc_pos, const float* grid_xyz,
    float* slc_re, float* slc_im, int na, int nr, int k_len,
    float r0, float dr, float wavenumber, cudaStream_t stream);
cudaError_t launch_fused_bp_bwd_f32(
    const float* grad_slc_re, const float* grad_slc_im,
    const float* echo_re, const float* echo_im, const float* apc_pos, const float* grid_xyz,
    float* grad_echo_re, float* grad_echo_im, float* grad_apc_pos,
    int na, int nr, int k_len, float r0, float dr, float wavenumber, cudaStream_t stream);
cudaError_t launch_weighted_laplacian_2d_f32(
    const float* u, const float* wx, const float* wy, const float* diag_pin,
    float* out, int nx, int ny, cudaStream_t stream);

}  // namespace hpc_kernels::diff_sar

namespace {

inline void check_cuda_err(cudaError_t err, const char* op_name) {
    TORCH_CHECK(err == cudaSuccess, op_name, " CUDA launch failed: ", cudaGetErrorString(err));
}

inline void check_cuda_f32(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == torch::kFloat32, name, " must be float32");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

torch::Tensor py_tiled_gemm_f32(torch::Tensor a, torch::Tensor b, bool vec4) {
    check_cuda_f32(a, "A");
    check_cuda_f32(b, "B");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0), "Invalid GEMM shapes");
    auto c = torch::empty({a.size(0), b.size(1)}, a.options());
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    cudaError_t err = vec4
        ? hpc_kernels::common::launch_tiled_gemm_vec4_f32(
              a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(),
              static_cast<int>(a.size(0)), static_cast<int>(b.size(1)), static_cast<int>(a.size(1)), stream)
        : hpc_kernels::common::launch_tiled_gemm_f32(
              a.data_ptr<float>(), b.data_ptr<float>(), c.data_ptr<float>(),
              static_cast<int>(a.size(0)), static_cast<int>(b.size(1)), static_cast<int>(a.size(1)), stream);
    check_cuda_err(err, "tiled_gemm_f32");
    return c;
}

torch::Tensor py_fused_online_softmax_f32(torch::Tensor x) {
    check_cuda_f32(x, "X");
    TORCH_CHECK(x.dim() == 2, "X must be 2D [rows, cols]");
    auto y = torch::empty_like(x);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    check_cuda_err(
        hpc_kernels::common::launch_fused_online_softmax_f32(
            x.data_ptr<float>(), y.data_ptr<float>(),
            static_cast<int>(x.size(0)), static_cast<int>(x.size(1)), stream),
        "fused_online_softmax_f32");
    return y;
}

torch::Tensor py_fused_rmsnorm_f32(torch::Tensor x, torch::Tensor w, double eps) {
    check_cuda_f32(x, "X");
    check_cuda_f32(w, "W");
    TORCH_CHECK(x.dim() == 2 && w.dim() == 1 && x.size(1) == w.size(0), "Invalid RMSNorm shapes");
    auto y = torch::empty_like(x);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    check_cuda_err(
        hpc_kernels::common::launch_fused_rmsnorm_f32(
            x.data_ptr<float>(), w.data_ptr<float>(), y.data_ptr<float>(),
            static_cast<int>(x.size(0)), static_cast<int>(x.size(1)), static_cast<float>(eps), stream),
        "fused_rmsnorm_f32");
    return y;
}

torch::Tensor py_fused_rope_fwd_f32(torch::Tensor x, torch::Tensor cos_tab, torch::Tensor sin_tab) {
    check_cuda_f32(x, "X");
    check_cuda_f32(cos_tab, "cos_tab");
    check_cuda_f32(sin_tab, "sin_tab");
    TORCH_CHECK(x.dim() >= 2 && (x.size(-1) % 2) == 0, "X must have ndim>=2 and even head_dim");
    const int seq_len = static_cast<int>(x.size(-2));
    const int head_dim = static_cast<int>(x.size(-1));
    const int half_dim = head_dim / 2;
    const int total_rows = static_cast<int>(x.numel() / head_dim);
    auto y = torch::empty_like(x);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    check_cuda_err(
        hpc_kernels::common::launch_fused_rope_fwd_f32(
            x.data_ptr<float>(), cos_tab.data_ptr<float>(), sin_tab.data_ptr<float>(),
            y.data_ptr<float>(), total_rows, seq_len, half_dim, stream),
        "fused_rope_fwd_f32");
    return y;
}

torch::Tensor py_fused_rope_bwd_f32(torch::Tensor grad_y, torch::Tensor cos_tab, torch::Tensor sin_tab) {
    check_cuda_f32(grad_y, "grad_Y");
    check_cuda_f32(cos_tab, "cos_tab");
    check_cuda_f32(sin_tab, "sin_tab");
    const int seq_len = static_cast<int>(grad_y.size(-2));
    const int head_dim = static_cast<int>(grad_y.size(-1));
    const int half_dim = head_dim / 2;
    const int total_rows = static_cast<int>(grad_y.numel() / head_dim);
    auto grad_x = torch::empty_like(grad_y);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    check_cuda_err(
        hpc_kernels::common::launch_fused_rope_bwd_f32(
            grad_y.data_ptr<float>(), cos_tab.data_ptr<float>(), sin_tab.data_ptr<float>(),
            grad_x.data_ptr<float>(), total_rows, seq_len, half_dim, stream),
        "fused_rope_bwd_f32");
    return grad_x;
}

torch::Tensor py_fused_swiglu_fwd_f32(torch::Tensor gate, torch::Tensor up) {
    check_cuda_f32(gate, "gate");
    check_cuda_f32(up, "up");
    TORCH_CHECK(gate.sizes() == up.sizes(), "gate and up must share shape");
    auto out = torch::empty_like(gate);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    check_cuda_err(
        hpc_kernels::common::launch_fused_swiglu_fwd_f32(
            gate.data_ptr<float>(), up.data_ptr<float>(), out.data_ptr<float>(),
            static_cast<size_t>(gate.numel()), stream),
        "fused_swiglu_fwd_f32");
    return out;
}

std::tuple<torch::Tensor, torch::Tensor> py_fused_swiglu_bwd_f32(
    torch::Tensor grad_out, torch::Tensor gate, torch::Tensor up) {
    check_cuda_f32(grad_out, "grad_out");
    check_cuda_f32(gate, "gate");
    check_cuda_f32(up, "up");
    auto grad_gate = torch::empty_like(gate);
    auto grad_up = torch::empty_like(up);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    check_cuda_err(
        hpc_kernels::common::launch_fused_swiglu_bwd_f32(
            grad_out.data_ptr<float>(), gate.data_ptr<float>(), up.data_ptr<float>(),
            grad_gate.data_ptr<float>(), grad_up.data_ptr<float>(),
            static_cast<size_t>(gate.numel()), stream),
        "fused_swiglu_bwd_f32");
    return {grad_gate, grad_up};
}

torch::Tensor py_int8_gemm_dp4a(
    torch::Tensor a, torch::Tensor b, torch::Tensor scale_a, torch::Tensor scale_b) {
    TORCH_CHECK(a.is_cuda() && a.scalar_type() == torch::kInt8 && a.is_contiguous(), "A must be contiguous CUDA int8");
    TORCH_CHECK(b.is_cuda() && b.scalar_type() == torch::kInt8 && b.is_contiguous(), "B must be contiguous CUDA int8");
    check_cuda_f32(scale_a, "scale_a");
    check_cuda_f32(scale_b, "scale_b");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2 && a.size(1) == b.size(0), "Invalid INT8 GEMM shapes");
    auto c = torch::empty({a.size(0), b.size(1)}, scale_a.options());
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    check_cuda_err(
        hpc_kernels::common::launch_int8_gemm_dp4a(
            a.data_ptr<int8_t>(), b.data_ptr<int8_t>(),
            scale_a.data_ptr<float>(), scale_b.data_ptr<float>(), c.data_ptr<float>(),
            static_cast<int>(a.size(0)), static_cast<int>(b.size(1)), static_cast<int>(a.size(1)), stream),
        "int8_gemm_dp4a");
    return c;
}

std::tuple<torch::Tensor, torch::Tensor> py_fused_keys_cubic_fwd_f32(
    torch::Tensor sig_re, torch::Tensor sig_im, torch::Tensor idx_f) {
    check_cuda_f32(sig_re, "sig_re");
    check_cuda_f32(sig_im, "sig_im");
    check_cuda_f32(idx_f, "idx_f");
    const int na = static_cast<int>(sig_re.size(0));
    const int nr = static_cast<int>(sig_re.size(1));
    const int k_len = static_cast<int>(idx_f.size(1));
    auto out_re = torch::empty({na, k_len}, sig_re.options());
    auto out_im = torch::empty({na, k_len}, sig_re.options());
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    check_cuda_err(
        hpc_kernels::diff_sar::launch_fused_keys_cubic_fwd_f32(
            sig_re.data_ptr<float>(), sig_im.data_ptr<float>(), idx_f.data_ptr<float>(),
            out_re.data_ptr<float>(), out_im.data_ptr<float>(), na, nr, k_len, stream),
        "fused_keys_cubic_fwd_f32");
    return {out_re, out_im};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> py_fused_keys_cubic_bwd_f32(
    torch::Tensor grad_out_re, torch::Tensor grad_out_im,
    torch::Tensor sig_re, torch::Tensor sig_im, torch::Tensor idx_f) {
    check_cuda_f32(grad_out_re, "grad_out_re");
    check_cuda_f32(grad_out_im, "grad_out_im");
    check_cuda_f32(sig_re, "sig_re");
    check_cuda_f32(sig_im, "sig_im");
    check_cuda_f32(idx_f, "idx_f");
    const int na = static_cast<int>(sig_re.size(0));
    const int nr = static_cast<int>(sig_re.size(1));
    const int k_len = static_cast<int>(idx_f.size(1));
    auto grad_sig_re = torch::zeros_like(sig_re);
    auto grad_sig_im = torch::zeros_like(sig_im);
    auto grad_idx_f = torch::empty_like(idx_f);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    check_cuda_err(
        hpc_kernels::diff_sar::launch_fused_keys_cubic_bwd_f32(
            grad_out_re.data_ptr<float>(), grad_out_im.data_ptr<float>(),
            sig_re.data_ptr<float>(), sig_im.data_ptr<float>(), idx_f.data_ptr<float>(),
            grad_sig_re.data_ptr<float>(), grad_sig_im.data_ptr<float>(), grad_idx_f.data_ptr<float>(),
            na, nr, k_len, stream),
        "fused_keys_cubic_bwd_f32");
    return {grad_sig_re, grad_sig_im, grad_idx_f};
}

std::tuple<torch::Tensor, torch::Tensor> py_fused_bp_fwd_f32(
    torch::Tensor echo_re, torch::Tensor echo_im, torch::Tensor apc_pos, torch::Tensor grid_xyz,
    double r0, double dr, double wavenumber) {
    check_cuda_f32(echo_re, "echo_re");
    check_cuda_f32(echo_im, "echo_im");
    check_cuda_f32(apc_pos, "apc_pos");
    check_cuda_f32(grid_xyz, "grid_xyz");
    const int na = static_cast<int>(echo_re.size(0));
    const int nr = static_cast<int>(echo_re.size(1));
    const int k_len = static_cast<int>(grid_xyz.size(0));
    auto slc_re = torch::empty({k_len}, echo_re.options());
    auto slc_im = torch::empty({k_len}, echo_re.options());
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    check_cuda_err(
        hpc_kernels::diff_sar::launch_fused_bp_fwd_f32(
            echo_re.data_ptr<float>(), echo_im.data_ptr<float>(),
            apc_pos.data_ptr<float>(), grid_xyz.data_ptr<float>(),
            slc_re.data_ptr<float>(), slc_im.data_ptr<float>(),
            na, nr, k_len, static_cast<float>(r0), static_cast<float>(dr), static_cast<float>(wavenumber), stream),
        "fused_bp_fwd_f32");
    return {slc_re, slc_im};
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> py_fused_bp_bwd_f32(
    torch::Tensor grad_slc_re, torch::Tensor grad_slc_im,
    torch::Tensor echo_re, torch::Tensor echo_im, torch::Tensor apc_pos, torch::Tensor grid_xyz,
    double r0, double dr, double wavenumber) {
    check_cuda_f32(grad_slc_re, "grad_slc_re");
    check_cuda_f32(grad_slc_im, "grad_slc_im");
    check_cuda_f32(echo_re, "echo_re");
    check_cuda_f32(echo_im, "echo_im");
    check_cuda_f32(apc_pos, "apc_pos");
    check_cuda_f32(grid_xyz, "grid_xyz");
    const int na = static_cast<int>(echo_re.size(0));
    const int nr = static_cast<int>(echo_re.size(1));
    const int k_len = static_cast<int>(grid_xyz.size(0));
    auto grad_echo_re = torch::zeros_like(echo_re);
    auto grad_echo_im = torch::zeros_like(echo_im);
    auto grad_apc_pos = torch::zeros_like(apc_pos);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    check_cuda_err(
        hpc_kernels::diff_sar::launch_fused_bp_bwd_f32(
            grad_slc_re.data_ptr<float>(), grad_slc_im.data_ptr<float>(),
            echo_re.data_ptr<float>(), echo_im.data_ptr<float>(),
            apc_pos.data_ptr<float>(), grid_xyz.data_ptr<float>(),
            grad_echo_re.data_ptr<float>(), grad_echo_im.data_ptr<float>(), grad_apc_pos.data_ptr<float>(),
            na, nr, k_len, static_cast<float>(r0), static_cast<float>(dr), static_cast<float>(wavenumber), stream),
        "fused_bp_bwd_f32");
    return {grad_echo_re, grad_echo_im, grad_apc_pos};
}

torch::Tensor py_paged_attention_f32(
    torch::Tensor q, torch::Tensor k_cache, torch::Tensor v_cache,
    torch::Tensor block_tables, torch::Tensor context_lens, double scale) {
    check_cuda_f32(q, "q");
    check_cuda_f32(k_cache, "k_cache");
    check_cuda_f32(v_cache, "v_cache");
    TORCH_CHECK(block_tables.is_cuda() && block_tables.scalar_type() == torch::kInt32 && block_tables.is_contiguous(), "block_tables must be CUDA int32");
    TORCH_CHECK(context_lens.is_cuda() && context_lens.scalar_type() == torch::kInt32 && context_lens.is_contiguous(), "context_lens must be CUDA int32");
    auto out = torch::empty_like(q);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    check_cuda_err(
        hpc_kernels::common::launch_paged_attention_f32(
            q.data_ptr<float>(), k_cache.data_ptr<float>(), v_cache.data_ptr<float>(),
            block_tables.data_ptr<int32_t>(), context_lens.data_ptr<int32_t>(), out.data_ptr<float>(),
            static_cast<int>(q.size(0)), static_cast<int>(q.size(1)), static_cast<int>(k_cache.size(1)),
            static_cast<int>(k_cache.size(2)), static_cast<int>(q.size(2)),
            static_cast<int>(block_tables.size(1)), static_cast<float>(scale), stream),
        "paged_attention_f32");
    return out;
}

torch::Tensor py_fp8_block_gemm_f32(
    torch::Tensor a_u8, torch::Tensor b_u8, torch::Tensor scale_a, torch::Tensor scale_b,
    int block_k, int block_n) {
    TORCH_CHECK(a_u8.is_cuda() && a_u8.scalar_type() == torch::kUInt8 && a_u8.is_contiguous(), "A must be CUDA uint8 FP8");
    TORCH_CHECK(b_u8.is_cuda() && b_u8.scalar_type() == torch::kUInt8 && b_u8.is_contiguous(), "B must be CUDA uint8 FP8");
    check_cuda_f32(scale_a, "scale_a");
    check_cuda_f32(scale_b, "scale_b");
    auto c = torch::empty({a_u8.size(0), b_u8.size(1)}, scale_a.options());
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    check_cuda_err(
        hpc_kernels::common::launch_fp8_block_gemm_f32(
            a_u8.data_ptr<uint8_t>(), b_u8.data_ptr<uint8_t>(),
            scale_a.data_ptr<float>(), scale_b.data_ptr<float>(), c.data_ptr<float>(),
            static_cast<int>(a_u8.size(0)), static_cast<int>(b_u8.size(1)), static_cast<int>(a_u8.size(1)),
            block_k, block_n, stream),
        "fp8_block_gemm_f32");
    return c;
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> py_flash_decoding_splitk_f32(
    torch::Tensor q, torch::Tensor k, torch::Tensor v, int num_splits, double scale) {
    check_cuda_f32(q, "q");
    check_cuda_f32(k, "k");
    check_cuda_f32(v, "v");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 4 && v.dim() == 4, "Expected q (B,H,D) and k,v (B,H_kv,S_kv,D)");
    TORCH_CHECK(num_splits >= 1, "num_splits must be >= 1");
    const int batch_size = static_cast<int>(q.size(0));
    const int num_heads = static_cast<int>(q.size(1));
    const int head_dim = static_cast<int>(q.size(2));
    const int num_kv_heads = static_cast<int>(k.size(1));
    const int kv_len = static_cast<int>(k.size(2));
    auto partial_out = torch::empty({batch_size, num_heads, num_splits, head_dim}, q.options());
    auto partial_m = torch::empty({batch_size, num_heads, num_splits}, q.options());
    auto partial_l = torch::empty({batch_size, num_heads, num_splits}, q.options());
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    check_cuda_err(
        hpc_kernels::common::launch_flash_decoding_splitk_f32(
            q.data_ptr<float>(), k.data_ptr<float>(), v.data_ptr<float>(),
            partial_out.data_ptr<float>(), partial_m.data_ptr<float>(), partial_l.data_ptr<float>(),
            batch_size, num_heads, num_kv_heads, kv_len, head_dim, num_splits,
            static_cast<float>(scale), stream),
        "flash_decoding_splitk_f32");
    return {partial_out, partial_m, partial_l};
}

torch::Tensor py_flash_decoding_reduce_f32(
    torch::Tensor partial_out, torch::Tensor partial_m, torch::Tensor partial_l) {
    check_cuda_f32(partial_out, "partial_out");
    check_cuda_f32(partial_m, "partial_m");
    check_cuda_f32(partial_l, "partial_l");
    TORCH_CHECK(partial_out.dim() == 4 && partial_m.dim() == 3 && partial_l.dim() == 3,
                "Expected partial_out (B,H,S,D) and partial_m/l (B,H,S)");
    const int batch_size = static_cast<int>(partial_out.size(0));
    const int num_heads = static_cast<int>(partial_out.size(1));
    const int num_splits = static_cast<int>(partial_out.size(2));
    const int head_dim = static_cast<int>(partial_out.size(3));
    auto out = torch::empty({batch_size, num_heads, head_dim}, partial_out.options());
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    check_cuda_err(
        hpc_kernels::common::launch_flash_decoding_reduce_f32(
            partial_out.data_ptr<float>(), partial_m.data_ptr<float>(), partial_l.data_ptr<float>(),
            out.data_ptr<float>(), batch_size, num_heads, head_dim, num_splits, stream),
        "flash_decoding_reduce_f32");
    return out;
}

torch::Tensor py_weighted_laplacian_2d_f32(
    torch::Tensor u, torch::Tensor wx, torch::Tensor wy, c10::optional<torch::Tensor> diag_pin) {
    check_cuda_f32(u, "u");
    check_cuda_f32(wx, "wx");
    check_cuda_f32(wy, "wy");
    const float* diag_ptr = nullptr;
    if (diag_pin.has_value()) {
        check_cuda_f32(diag_pin.value(), "diag_pin");
        diag_ptr = diag_pin.value().data_ptr<float>();
    }
    auto out = torch::empty_like(u);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    check_cuda_err(
        hpc_kernels::diff_sar::launch_weighted_laplacian_2d_f32(
            u.data_ptr<float>(), wx.data_ptr<float>(), wy.data_ptr<float>(), diag_ptr,
            out.data_ptr<float>(), static_cast<int>(u.size(0)), static_cast<int>(u.size(1)), stream),
        "weighted_laplacian_2d_f32");
    return out;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "HPC-Kernels-Lab native CUDA C++20 kernels (Module A AI Infra + Module B Differentiable Radar/PDE Physics)";
    m.def("tiled_gemm_f32", &py_tiled_gemm_f32, "Tiled SMEM/float4 FP32 GEMM", py::arg("a"), py::arg("b"), py::arg("vec4") = true);
    m.def("fused_online_softmax_f32", &py_fused_online_softmax_f32, "Warp-shuffle Online Softmax FP32");
    m.def("fused_rmsnorm_f32", &py_fused_rmsnorm_f32, "Fused Warp-Shuffle RMSNorm FP32", py::arg("x"), py::arg("w"), py::arg("eps") = 1e-6);
    m.def("fused_rope_fwd_f32", &py_fused_rope_fwd_f32, "Fused Half-Split RoPE Forward FP32");
    m.def("fused_rope_bwd_f32", &py_fused_rope_bwd_f32, "Fused Half-Split RoPE Backward FP32");
    m.def("fused_swiglu_fwd_f32", &py_fused_swiglu_fwd_f32, "Vectorized Fused SwiGLU Forward FP32");
    m.def("fused_swiglu_bwd_f32", &py_fused_swiglu_bwd_f32, "Fused SwiGLU Backward FP32");
    m.def("int8_gemm_dp4a", &py_int8_gemm_dp4a, "Tiled __dp4a W8A8 INT8 GEMM");
    m.def("paged_attention_f32", &py_paged_attention_f32, "Warp-Reduced PagedAttention KV-Cache Decode FP32");
    m.def("fp8_block_gemm_f32", &py_fp8_block_gemm_f32, "Block-Scaled FP8 E4M3FN GEMM FP32", py::arg("a_u8"), py::arg("b_u8"), py::arg("scale_a"), py::arg("scale_b"), py::arg("block_k") = 128, py::arg("block_n") = 128);
    m.def("flash_decoding_splitk_f32", &py_flash_decoding_splitk_f32, "FlashDecoding Split-K Stage 1 Partial Attention FP32", py::arg("q"), py::arg("k"), py::arg("v"), py::arg("num_splits") = 16, py::arg("scale") = 0.08838834764831845);
    m.def("flash_decoding_reduce_f32", &py_flash_decoding_reduce_f32, "FlashDecoding Split-K Stage 2 Exact LSE Reduce FP32");
    m.def("fused_keys_cubic_fwd_f32", &py_fused_keys_cubic_fwd_f32, "Fused Keys Cubic Complex Interpolation Forward FP32");
    m.def("fused_keys_cubic_bwd_f32", &py_fused_keys_cubic_bwd_f32, "Fused Keys Cubic Complex Interpolation Backward FP32");
    m.def("fused_bp_fwd_f32", &py_fused_bp_fwd_f32, "Register-Fused Time-Domain BP Forward FP32");
    m.def("fused_bp_bwd_f32", &py_fused_bp_bwd_f32, "Warp-Reduced Time-Domain BP Backward FP32");
    m.def("weighted_laplacian_2d_f32", &py_weighted_laplacian_2d_f32, "Halo-Tiled 2D Weighted Neumann Laplacian FP32", py::arg("u"), py::arg("wx"), py::arg("wy"), py::arg("diag_pin") = py::none());
}
