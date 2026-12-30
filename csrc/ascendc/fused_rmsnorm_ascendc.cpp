// Huawei Ascend C (Da Vinci NPU) Fused RMSNorm Kernel (FP32)
// Implements explicit 3-stage CopyIn -> Compute -> CopyOut double-buffered (BUFFER_NUM = 2)
// Unified Buffer (UB, 256 KB/AI Core) pipeline matching docs/CUDA_VS_ASCENDC_MAPPING.md.

#include "kernel_operator.h"

namespace hpc_kernels::ascendc {

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t kUbAlignBytes = 32;

__aicore__ inline uint32_t Align32Bytes(uint32_t bytes) {
    return ((bytes + kUbAlignBytes - 1U) / kUbAlignBytes) * kUbAlignBytes;
}

struct FusedRMSNormTilingData {
    uint32_t totalRows;
    uint32_t cols;
    uint32_t rowsPerCore;
    uint32_t alignedCols;  // cols rounded up to multiple of 8 FP32 elements (32 bytes)
    float eps;
};

class KernelFusedRMSNorm {
public:
    __aicore__ inline KernelFusedRMSNorm() = default;

    __aicore__ inline void Init(
        GM_ADDR x,
        GM_ADDR w,
        GM_ADDR y,
        const FusedRMSNormTilingData& tiling) {
        const uint32_t coreIdx = AscendC::GetBlockIdx();
        const uint32_t startRow = coreIdx * tiling.rowsPerCore;
        const uint32_t endRow =
            (startRow + tiling.rowsPerCore < tiling.totalRows) ? (startRow + tiling.rowsPerCore) : tiling.totalRows;

        this->localRows_ = (endRow > startRow) ? (endRow - startRow) : 0U;
        this->cols_ = tiling.cols;
        this->alignedCols_ = tiling.alignedCols;
        this->eps_ = tiling.eps;

        const uint32_t tileBytes = Align32Bytes(this->alignedCols_ * sizeof(float));
        const uint64_t rowOffset = static_cast<uint64_t>(startRow) * this->cols_;
        const uint64_t coreElems = static_cast<uint64_t>(this->localRows_) * this->cols_;

        xGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x) + rowOffset, coreElems);
        wGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(w), this->cols_);
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y) + rowOffset, coreElems);

        // Allocate ping-pong VECIN / VECOUT TQue slots (BUFFER_NUM = 2) and VECCALC scratchpads in UB.
        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileBytes);
        pipe_.InitBuffer(inQueueW_, BUFFER_NUM, tileBytes);
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, tileBytes);
        pipe_.InitBuffer(sqBuf_, tileBytes);
        pipe_.InitBuffer(workBuf_, tileBytes);
    }

    __aicore__ inline void Process() {
        for (uint32_t row = 0; row < this->localRows_; ++row) {
            CopyIn(row);
            Compute();
            CopyOut(row);
        }
    }

private:
    // Stage 1 (MTE2 DMA): GM -> UB ping-pong queues
    __aicore__ inline void CopyIn(uint32_t row) {
        AscendC::LocalTensor<float> xLocal = inQueueX_.AllocTensor<float>();
        AscendC::LocalTensor<float> wLocal = inQueueW_.AllocTensor<float>();

        const uint64_t offset = static_cast<uint64_t>(row) * this->cols_;
        AscendC::DataCopy(xLocal, xGm_[offset], this->alignedCols_);
        AscendC::DataCopy(wLocal, wGm_[0], this->alignedCols_);

        inQueueX_.EnQue(xLocal);
        inQueueW_.EnQue(wLocal);
    }

    // Stage 2 (Vector Unit): x^2 -> ReduceSum -> Rsqrt(mean_sq + eps) -> Muls -> Mul(w)
    __aicore__ inline void Compute() {
        AscendC::LocalTensor<float> xLocal = inQueueX_.DeQue<float>();
        AscendC::LocalTensor<float> wLocal = inQueueW_.DeQue<float>();
        AscendC::LocalTensor<float> yLocal = outQueueY_.AllocTensor<float>();
        AscendC::LocalTensor<float> sqLocal = sqBuf_.Get<float>();
        AscendC::LocalTensor<float> workLocal = workBuf_.Get<float>();

        // 1. Elementwise square in UB: sqLocal = x * x
        AscendC::Mul(sqLocal, xLocal, xLocal, this->alignedCols_);

        // 2. Vector whole-row reduction: workLocal[0] = sum(x^2)
        AscendC::ReduceSum<float>(workLocal, sqLocal, workLocal, this->cols_);

        // 3. Scalar mean + eps followed by Vector Rsqrt for inv_rms = 1 / sqrt(mean(x^2) + eps)
        const float meanSqPlusEps = workLocal.GetValue(0) / static_cast<float>(this->cols_) + this->eps_;
        AscendC::Duplicate<float>(workLocal, meanSqPlusEps, 8);
        AscendC::Rsqrt(workLocal, workLocal, 8);
        const float invRms = workLocal.GetValue(0);

        // 4. Fuse normalization & affine weight scale inside UB: y = (x * invRms) * w
        AscendC::Muls(sqLocal, xLocal, invRms, this->alignedCols_);
        AscendC::Mul(yLocal, sqLocal, wLocal, this->alignedCols_);

        outQueueY_.EnQue(yLocal);
        inQueueX_.FreeTensor(xLocal);
        inQueueW_.FreeTensor(wLocal);
    }

    // Stage 3 (MTE3 DMA): UB -> GM writeback
    __aicore__ inline void CopyOut(uint32_t row) {
        AscendC::LocalTensor<float> yLocal = outQueueY_.DeQue<float>();
        const uint64_t offset = static_cast<uint64_t>(row) * this->cols_;
        AscendC::DataCopy(yGm_[offset], yLocal, this->alignedCols_);
        outQueueY_.FreeTensor(yLocal);
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueW_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> sqBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> workBuf_;

    AscendC::GlobalTensor<float> xGm_;
    AscendC::GlobalTensor<float> wGm_;
    AscendC::GlobalTensor<float> yGm_;

    uint32_t localRows_{0};
    uint32_t cols_{0};
    uint32_t alignedCols_{0};
    float eps_{1e-6f};
};

}  // namespace hpc_kernels::ascendc

extern "C" __global__ __aicore__ void fused_rmsnorm_ascendc(
    GM_ADDR x,
    GM_ADDR w,
    GM_ADDR y,
    hpc_kernels::ascendc::FusedRMSNormTilingData tiling) {
    hpc_kernels::ascendc::KernelFusedRMSNorm op;
    op.Init(x, w, y, tiling);
    op.Process();
}
