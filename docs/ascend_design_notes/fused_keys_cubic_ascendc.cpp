// Huawei Ascend C (Da Vinci NPU) Fused C^1 Keys Cubic (a = -0.5) 1D Complex Interpolation Kernel
// Evaluates cubic basis weights w0..w3(t) and 4-tap complex weighted sum strictly inside the
// 256 KB Unified Buffer (UB) via double-buffered (BUFFER_NUM = 2) CopyIn -> Compute -> CopyOut,
// eliminating intermediate HBM weight and tap materializations.

#include "kernel_operator.h"

namespace hpc_kernels::ascendc {

constexpr int32_t BUFFER_NUM = 2;
constexpr uint32_t kUbAlignBytes = 32;

__aicore__ inline uint32_t Align32BytesCubic(uint32_t bytes) {
    return ((bytes + kUbAlignBytes - 1U) / kUbAlignBytes) * kUbAlignBytes;
}

struct FusedKeysCubicTilingData {
    uint32_t totalQueries;
    uint32_t queriesPerCore;
    uint32_t tileElems;  // 32-byte aligned vector tile length (multiple of 8 FP32 elements)
};

class KernelFusedKeysCubic {
public:
    __aicore__ inline KernelFusedKeysCubic() = default;

    // Inputs: pre-windowed 4-tap real/imag blocks (tap0..tap3 packed contiguously per tile) + frac t.
    __aicore__ inline void Init(
        GM_ADDR fracT,
        GM_ADDR tapRe0,
        GM_ADDR tapRe1,
        GM_ADDR tapRe2,
        GM_ADDR tapRe3,
        GM_ADDR tapIm0,
        GM_ADDR tapIm1,
        GM_ADDR tapIm2,
        GM_ADDR tapIm3,
        GM_ADDR outRe,
        GM_ADDR outIm,
        const FusedKeysCubicTilingData& tiling) {
        const uint32_t coreIdx = AscendC::GetBlockIdx();
        const uint32_t startIdx = coreIdx * tiling.queriesPerCore;
        const uint32_t endIdx = (startIdx + tiling.queriesPerCore < tiling.totalQueries)
                                    ? (startIdx + tiling.queriesPerCore)
                                    : tiling.totalQueries;

        this->localElems_ = (endIdx > startIdx) ? (endIdx - startIdx) : 0U;
        this->tileElems_ = tiling.tileElems;
        this->numTiles_ = (this->localElems_ + this->tileElems_ - 1U) / this->tileElems_;

        const uint32_t tileBytes = Align32BytesCubic(this->tileElems_ * sizeof(float));

        tGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(fracT) + startIdx, this->localElems_);
        re0Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tapRe0) + startIdx, this->localElems_);
        re1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tapRe1) + startIdx, this->localElems_);
        re2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tapRe2) + startIdx, this->localElems_);
        re3Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tapRe3) + startIdx, this->localElems_);
        im0Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tapIm0) + startIdx, this->localElems_);
        im1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tapIm1) + startIdx, this->localElems_);
        im2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tapIm2) + startIdx, this->localElems_);
        im3Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tapIm3) + startIdx, this->localElems_);
        outReGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outRe) + startIdx, this->localElems_);
        outImGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(outIm) + startIdx, this->localElems_);

        // Double-buffered VECIN / VECOUT queues (BUFFER_NUM = 2) + VECCALC polynomial scratchpads.
        pipe_.InitBuffer(inQueueT_, BUFFER_NUM, tileBytes);
        pipe_.InitBuffer(inQueueTapsRe_, BUFFER_NUM, 4U * tileBytes);
        pipe_.InitBuffer(inQueueTapsIm_, BUFFER_NUM, 4U * tileBytes);
        pipe_.InitBuffer(outQueueRe_, BUFFER_NUM, tileBytes);
        pipe_.InitBuffer(outQueueIm_, BUFFER_NUM, tileBytes);

        pipe_.InitBuffer(t2Buf_, tileBytes);
        pipe_.InitBuffer(t3Buf_, tileBytes);
        pipe_.InitBuffer(wBuf_, tileBytes);
        pipe_.InitBuffer(tmpBuf_, tileBytes);
    }

    __aicore__ inline void Process() {
        for (uint32_t tile = 0; tile < this->numTiles_; ++tile) {
            CopyIn(tile);
            Compute();
            CopyOut(tile);
        }
    }

private:
    // Stage 1 (MTE2 DMA): Prefetch fractional offset t and 4-tap complex windows into UB.
    __aicore__ inline void CopyIn(uint32_t tile) {
        const uint32_t offset = tile * this->tileElems_;
        const uint32_t n = this->tileElems_;

        AscendC::LocalTensor<float> tLocal = inQueueT_.AllocTensor<float>();
        AscendC::LocalTensor<float> tapsRe = inQueueTapsRe_.AllocTensor<float>();
        AscendC::LocalTensor<float> tapsIm = inQueueTapsIm_.AllocTensor<float>();

        AscendC::DataCopy(tLocal, tGm_[offset], n);
        AscendC::DataCopy(tapsRe[0], re0Gm_[offset], n);
        AscendC::DataCopy(tapsRe[n], re1Gm_[offset], n);
        AscendC::DataCopy(tapsRe[2U * n], re2Gm_[offset], n);
        AscendC::DataCopy(tapsRe[3U * n], re3Gm_[offset], n);

        AscendC::DataCopy(tapsIm[0], im0Gm_[offset], n);
        AscendC::DataCopy(tapsIm[n], im1Gm_[offset], n);
        AscendC::DataCopy(tapsIm[2U * n], im2Gm_[offset], n);
        AscendC::DataCopy(tapsIm[3U * n], im3Gm_[offset], n);

        inQueueT_.EnQue(tLocal);
        inQueueTapsRe_.EnQue(tapsRe);
        inQueueTapsIm_.EnQue(tapsIm);
    }

    // Stage 2 (Vector Unit): Compute Keys cubic weights w0..w3 in UB and fuse complex 4-tap sum.
    __aicore__ inline void Compute() {
        const uint32_t n = this->tileElems_;

        AscendC::LocalTensor<float> tLocal = inQueueT_.DeQue<float>();
        AscendC::LocalTensor<float> tapsRe = inQueueTapsRe_.DeQue<float>();
        AscendC::LocalTensor<float> tapsIm = inQueueTapsIm_.DeQue<float>();
        AscendC::LocalTensor<float> outRe = outQueueRe_.AllocTensor<float>();
        AscendC::LocalTensor<float> outIm = outQueueIm_.AllocTensor<float>();

        AscendC::LocalTensor<float> t2 = t2Buf_.Get<float>();
        AscendC::LocalTensor<float> t3 = t3Buf_.Get<float>();
        AscendC::LocalTensor<float> w = wBuf_.Get<float>();
        AscendC::LocalTensor<float> tmp = tmpBuf_.Get<float>();

        // Precompute powers t^2 and t^3 in UB.
        AscendC::Mul(t2, tLocal, tLocal, n);
        AscendC::Mul(t3, t2, tLocal, n);

        // w0 = -0.5 * t^3 + 1.0 * t^2 - 0.5 * t
        AscendC::Muls(w, t3, -0.5f, n);
        AscendC::Add(w, w, t2, n);
        AscendC::Muls(tmp, tLocal, 0.5f, n);
        AscendC::Sub(w, w, tmp, n);
        AscendC::Mul(outRe, w, tapsRe[0], n);
        AscendC::Mul(outIm, w, tapsIm[0], n);

        // w1 = 1.5 * t^3 - 2.5 * t^2 + 1.0
        AscendC::Muls(w, t3, 1.5f, n);
        AscendC::Muls(tmp, t2, 2.5f, n);
        AscendC::Sub(w, w, tmp, n);
        AscendC::Adds(w, w, 1.0f, n);
        AscendC::Mul(tmp, w, tapsRe[n], n);
        AscendC::Add(outRe, outRe, tmp, n);
        AscendC::Mul(tmp, w, tapsIm[n], n);
        AscendC::Add(outIm, outIm, tmp, n);

        // w2 = -1.5 * t^3 + 2.0 * t^2 + 0.5 * t
        AscendC::Muls(w, t3, -1.5f, n);
        AscendC::Muls(tmp, t2, 2.0f, n);
        AscendC::Add(w, w, tmp, n);
        AscendC::Muls(tmp, tLocal, 0.5f, n);
        AscendC::Add(w, w, tmp, n);
        AscendC::Mul(tmp, w, tapsRe[2U * n], n);
        AscendC::Add(outRe, outRe, tmp, n);
        AscendC::Mul(tmp, w, tapsIm[2U * n], n);
        AscendC::Add(outIm, outIm, tmp, n);

        // w3 = 0.5 * t^3 - 0.5 * t^2
        AscendC::Muls(w, t3, 0.5f, n);
        AscendC::Muls(tmp, t2, 0.5f, n);
        AscendC::Sub(w, w, tmp, n);
        AscendC::Mul(tmp, w, tapsRe[3U * n], n);
        AscendC::Add(outRe, outRe, tmp, n);
        AscendC::Mul(tmp, w, tapsIm[3U * n], n);
        AscendC::Add(outIm, outIm, tmp, n);

        outQueueRe_.EnQue(outRe);
        outQueueIm_.EnQue(outIm);
        inQueueT_.FreeTensor(tLocal);
        inQueueTapsRe_.FreeTensor(tapsRe);
        inQueueTapsIm_.FreeTensor(tapsIm);
    }

    // Stage 3 (MTE3 DMA): Drain fused complex output tile from UB back to GM.
    __aicore__ inline void CopyOut(uint32_t tile) {
        const uint32_t offset = tile * this->tileElems_;
        const uint32_t n = this->tileElems_;

        AscendC::LocalTensor<float> outRe = outQueueRe_.DeQue<float>();
        AscendC::LocalTensor<float> outIm = outQueueIm_.DeQue<float>();
        AscendC::DataCopy(outReGm_[offset], outRe, n);
        AscendC::DataCopy(outImGm_[offset], outIm, n);
        outQueueRe_.FreeTensor(outRe);
        outQueueIm_.FreeTensor(outIm);
    }

private:
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueT_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueTapsRe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM> inQueueTapsIm_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueRe_;
    AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM> outQueueIm_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> t2Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> t3Buf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> wBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tmpBuf_;

    AscendC::GlobalTensor<float> tGm_;
    AscendC::GlobalTensor<float> re0Gm_, re1Gm_, re2Gm_, re3Gm_;
    AscendC::GlobalTensor<float> im0Gm_, im1Gm_, im2Gm_, im3Gm_;
    AscendC::GlobalTensor<float> outReGm_, outImGm_;

    uint32_t localElems_{0};
    uint32_t tileElems_{0};
    uint32_t numTiles_{0};
};

}  // namespace hpc_kernels::ascendc

extern "C" __global__ __aicore__ void fused_keys_cubic_ascendc(
    GM_ADDR fracT,
    GM_ADDR tapRe0,
    GM_ADDR tapRe1,
    GM_ADDR tapRe2,
    GM_ADDR tapRe3,
    GM_ADDR tapIm0,
    GM_ADDR tapIm1,
    GM_ADDR tapIm2,
    GM_ADDR tapIm3,
    GM_ADDR outRe,
    GM_ADDR outIm,
    hpc_kernels::ascendc::FusedKeysCubicTilingData tiling) {
    hpc_kernels::ascendc::KernelFusedKeysCubic op;
    op.Init(
        fracT, tapRe0, tapRe1, tapRe2, tapRe3,
        tapIm0, tapIm1, tapIm2, tapIm3, outRe, outIm, tiling);
    op.Process();
}
