// Pure Ascend C differentiable silhouette antialiasing forward + backward kernels (0% Python).
// Race-free gather formulation using a 3-row UB sliding window (Prev, Cur, Next) per AI Vector Core.
// Supports W <= 1024 (aligned to 64 floats) and numTris <= 32.
//
// Forward:  imgSoA [3, H*W] + rastSoA [4, H*W] + triParams [numTris, 16] -> outImgSoA [3, H*W]
// Backward: dOutImgSoA [3, H*W] + imgSoA [3, H*W] + rastSoA [4, H*W] + triParams [numTris, 16]
//           -> dImgSoA [3, H*W] + partialTriGrad [blockDim, numTris, 16]
//              where slots 0..5 accumulate silhouette edge dL/d(ax, ay, bx, by, cx, cy).

#include "kernel_operator.h"

constexpr uint32_t AA_MAX_W = 1024;
constexpr uint32_t AA_TRI_STRIDE = 16;
constexpr uint32_t AA_MAX_TRIS = 32;

struct EdgeHit {
    bool valid;
    int triIdx;   // 0-based foreground triangle index
    int edgeIdx;  // 0:(B->C), 1:(C->A), 2:(A->B)
    bool selfIsIn;
    float alpha;  // crossing position in [0, 1] from P_in to P_out
    float beta;   // blend weight applied to the modified pixel (> 0)
    float eIn;
    float eOut;
    bool modifiesSelf;  // true if self pixel receives beta * (img[nbr] - img[self])
    bool modifiesNbr;   // true if nbr pixel receives beta * (img[self] - img[nbr])
};

__aicore__ inline float eval_edge_fn(float v1x, float v1y, float v2x, float v2y, float px, float py) {
    return (v2x - v1x) * (py - v1y) - (v2y - v1y) * (px - v1x);
}

// Evaluate silhouette crossing between pixel self (sx, sy) and neighbor nbr (nx, ny).
__aicore__ inline EdgeHit eval_silhouette_pair(
    const AscendC::LocalTensor<float>& triLocal,
    uint32_t numTris,
    int idSelf,
    float zSelf,
    float sx,
    float sy,
    int idNbr,
    float zNbr,
    float nx,
    float ny) {
    EdgeHit hit;
    hit.valid = false;
    hit.triIdx = -1;
    hit.edgeIdx = -1;
    hit.selfIsIn = false;
    hit.alpha = 0.0f;
    hit.beta = 0.0f;
    hit.eIn = 0.0f;
    hit.eOut = 0.0f;
    hit.modifiesSelf = false;
    hit.modifiesNbr = false;

    if (idSelf == idNbr) {
        return hit;
    }
    // Foreground triangle: non-zero ID, or smaller Z if both covered
    int fgId = 0;
    bool selfIn = false;
    if (idSelf > 0 && idNbr == 0) {
        fgId = idSelf;
        selfIn = true;
    } else if (idNbr > 0 && idSelf == 0) {
        fgId = idNbr;
        selfIn = false;
    } else if (idSelf > 0 && idNbr > 0) {
        if (zSelf <= zNbr) {
            fgId = idSelf;
            selfIn = true;
        } else {
            fgId = idNbr;
            selfIn = false;
        }
    }
    if (fgId <= 0 || static_cast<uint32_t>(fgId) > numTris) {
        return hit;
    }

    int tIdx = fgId - 1;
    uint32_t base = static_cast<uint32_t>(tIdx) * AA_TRI_STRIDE;
    float ax = triLocal.GetValue(base + 0);
    float ay = triLocal.GetValue(base + 1);
    float bx = triLocal.GetValue(base + 2);
    float by = triLocal.GetValue(base + 3);
    float cx = triLocal.GetValue(base + 4);
    float cy = triLocal.GetValue(base + 5);

    float inX = selfIn ? sx : nx;
    float inY = selfIn ? sy : ny;
    float outX = selfIn ? nx : sx;
    float outY = selfIn ? ny : sy;

    float v1x[3] = {bx, cx, ax};
    float v1y[3] = {by, cy, ay};
    float v2x[3] = {cx, ax, bx};
    float v2y[3] = {cy, ay, by};

    int bestEdge = -1;
    float bestAlpha = 2.0f;
    float bestEIn = 0.0f;
    float bestEOut = 0.0f;
    for (int k = 0; k < 3; ++k) {
        float eIn = eval_edge_fn(v1x[k], v1y[k], v2x[k], v2y[k], inX, inY);
        float eOut = eval_edge_fn(v1x[k], v1y[k], v2x[k], v2y[k], outX, outY);
        if (eIn >= 0.0f && eOut < 0.0f) {
            float denom = eIn - eOut;
            if (denom > 1e-12f) {
                float a = eIn / denom;
                if (a >= 0.0f && a <= 1.0f && a < bestAlpha) {
                    bestAlpha = a;
                    bestEdge = k;
                    bestEIn = eIn;
                    bestEOut = eOut;
                }
            }
        }
    }
    if (bestEdge < 0) {
        return hit;
    }

    hit.valid = true;
    hit.triIdx = tIdx;
    hit.edgeIdx = bestEdge;
    hit.selfIsIn = selfIn;
    hit.alpha = bestAlpha;
    hit.eIn = bestEIn;
    hit.eOut = bestEOut;
    if (bestAlpha < 0.5f) {
        hit.beta = 0.5f - bestAlpha;
        // Crossing is closer to P_in -> modifies P_in
        hit.modifiesSelf = selfIn;
        hit.modifiesNbr = !selfIn;
    } else if (bestAlpha > 0.5f) {
        hit.beta = bestAlpha - 0.5f;
        // Crossing is closer to P_out -> modifies P_out
        hit.modifiesSelf = !selfIn;
        hit.modifiesNbr = selfIn;
    }
    return hit;
}

class AntialiasFwdSimdKernel {
public:
    __aicore__ inline AntialiasFwdSimdKernel() {}

    __aicore__ inline void Init(
        GM_ADDR imgSoA, GM_ADDR rastSoA, GM_ADDR triParams, GM_ADDR outImgSoA, uint32_t H, uint32_t W, uint32_t numTris) {
        this->H = H;
        this->W = W;
        this->numTris = numTris;
        this->totalPixels = H * W;

        uint32_t blockIdx = AscendC::GetBlockIdx();
        uint32_t blockNum = AscendC::GetBlockNum();
        uint32_t rowsPerBlock = (H + blockNum - 1) / blockNum;
        this->rowStart = blockIdx * rowsPerBlock;
        if (this->rowStart >= H) {
            this->rowEnd = this->rowStart;
        } else {
            uint32_t end = this->rowStart + rowsPerBlock;
            this->rowEnd = (end < H) ? end : H;
        }

        __gm__ float* imgBase = reinterpret_cast<__gm__ float*>(imgSoA);
        imgRGm.SetGlobalBuffer(imgBase + 0 * this->totalPixels, this->totalPixels);
        imgGGm.SetGlobalBuffer(imgBase + 1 * this->totalPixels, this->totalPixels);
        imgBGm.SetGlobalBuffer(imgBase + 2 * this->totalPixels, this->totalPixels);

        __gm__ float* rastBase = reinterpret_cast<__gm__ float*>(rastSoA);
        zGm.SetGlobalBuffer(rastBase + 2 * this->totalPixels, this->totalPixels);
        idGm.SetGlobalBuffer(rastBase + 3 * this->totalPixels, this->totalPixels);

        triGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(triParams), numTris * AA_TRI_STRIDE);

        __gm__ float* outBase = reinterpret_cast<__gm__ float*>(outImgSoA);
        outRGm.SetGlobalBuffer(outBase + 0 * this->totalPixels, this->totalPixels);
        outGGm.SetGlobalBuffer(outBase + 1 * this->totalPixels, this->totalPixels);
        outBGm.SetGlobalBuffer(outBase + 2 * this->totalPixels, this->totalPixels);

        pipe.InitBuffer(outRQue, 1, AA_MAX_W * sizeof(float));
        pipe.InitBuffer(outGQue, 1, AA_MAX_W * sizeof(float));
        pipe.InitBuffer(outBQue, 1, AA_MAX_W * sizeof(float));

        pipe.InitBuffer(triBuf, AA_MAX_TRIS * AA_TRI_STRIDE * sizeof(float));
        for (int r = 0; r < 3; ++r) {
            pipe.InitBuffer(idRowBuf[r], AA_MAX_W * sizeof(float));
            pipe.InitBuffer(zRowBuf[r], AA_MAX_W * sizeof(float));
            pipe.InitBuffer(imgRRowBuf[r], AA_MAX_W * sizeof(float));
            pipe.InitBuffer(imgGRowBuf[r], AA_MAX_W * sizeof(float));
            pipe.InitBuffer(imgBRowBuf[r], AA_MAX_W * sizeof(float));
        }
    }

    __aicore__ inline void LoadRow(uint32_t y, int slot, uint32_t rowLen) {
        uint32_t offset = y * this->W;
        AscendC::DataCopy(idRowBuf[slot].Get<float>(), idGm[offset], rowLen);
        AscendC::DataCopy(zRowBuf[slot].Get<float>(), zGm[offset], rowLen);
        AscendC::DataCopy(imgRRowBuf[slot].Get<float>(), imgRGm[offset], rowLen);
        AscendC::DataCopy(imgGRowBuf[slot].Get<float>(), imgGGm[offset], rowLen);
        AscendC::DataCopy(imgBRowBuf[slot].Get<float>(), imgBGm[offset], rowLen);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void Process() {
        if (this->rowStart >= this->rowEnd || this->W == 0) {
            return;
        }
        uint32_t rowLen = ((this->W + 7) / 8) * 8;
        AscendC::LocalTensor<float> triLocal = triBuf.Get<float>();
        if (this->numTris > 0) {
            AscendC::DataCopy(triLocal, triGm, this->numTris * AA_TRI_STRIDE);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        for (uint32_t y = this->rowStart; y < this->rowEnd; ++y) {
            bool hasPrev = (y > 0);
            bool hasNext = (y + 1 < this->H);
            LoadRow(y, 1, rowLen);
            if (hasPrev) LoadRow(y - 1, 0, rowLen);
            if (hasNext) LoadRow(y + 1, 2, rowLen);

            AscendC::LocalTensor<float> idP = idRowBuf[0].Get<float>();
            AscendC::LocalTensor<float> idC = idRowBuf[1].Get<float>();
            AscendC::LocalTensor<float> idN = idRowBuf[2].Get<float>();
            AscendC::LocalTensor<float> zP = zRowBuf[0].Get<float>();
            AscendC::LocalTensor<float> zC = zRowBuf[1].Get<float>();
            AscendC::LocalTensor<float> zN = zRowBuf[2].Get<float>();
            AscendC::LocalTensor<float> rP = imgRRowBuf[0].Get<float>();
            AscendC::LocalTensor<float> rC = imgRRowBuf[1].Get<float>();
            AscendC::LocalTensor<float> rN = imgRRowBuf[2].Get<float>();
            AscendC::LocalTensor<float> gP = imgGRowBuf[0].Get<float>();
            AscendC::LocalTensor<float> gC = imgGRowBuf[1].Get<float>();
            AscendC::LocalTensor<float> gN = imgGRowBuf[2].Get<float>();
            AscendC::LocalTensor<float> bP = imgBRowBuf[0].Get<float>();
            AscendC::LocalTensor<float> bC = imgBRowBuf[1].Get<float>();
            AscendC::LocalTensor<float> bN = imgBRowBuf[2].Get<float>();

            AscendC::LocalTensor<float> outR = outRQue.AllocTensor<float>();
            AscendC::LocalTensor<float> outG = outGQue.AllocTensor<float>();
            AscendC::LocalTensor<float> outB = outBQue.AllocTensor<float>();

            // Fast SIMD copy of base color
            AscendC::DataCopy(outR, rC, rowLen);
            AscendC::DataCopy(outG, gC, rowLen);
            AscendC::DataCopy(outB, bC, rowLen);
            AscendC::PipeBarrier<PIPE_ALL>();

            float sy = static_cast<float>(static_cast<int32_t>(y)) + 0.5f;
            for (uint32_t x = 0; x < this->W; ++x) {
                int idSelf = static_cast<int>(idC.GetValue(x) + 0.5f);
                float zSelf = zC.GetValue(x);
                float sx = static_cast<float>(static_cast<int32_t>(x)) + 0.5f;

                int idL = (x > 0) ? static_cast<int>(idC.GetValue(x - 1) + 0.5f) : idSelf;
                int idR = (x + 1 < this->W) ? static_cast<int>(idC.GetValue(x + 1) + 0.5f) : idSelf;
                int idU = hasPrev ? static_cast<int>(idP.GetValue(x) + 0.5f) : idSelf;
                int idD = hasNext ? static_cast<int>(idN.GetValue(x) + 0.5f) : idSelf;

                if (idL == idSelf && idR == idSelf && idU == idSelf && idD == idSelf) {
                    continue;
                }

                float selfR = rC.GetValue(x);
                float selfG = gC.GetValue(x);
                float selfB = bC.GetValue(x);
                float accR = selfR;
                float accG = selfG;
                float accB = selfB;

                // Left neighbor
                if (idL != idSelf) {
                    EdgeHit h = eval_silhouette_pair(
                        triLocal, this->numTris, idSelf, zSelf, sx, sy, idL, zC.GetValue(x - 1), sx - 1.0f, sy);
                    if (h.valid && h.modifiesSelf) {
                        accR += h.beta * (rC.GetValue(x - 1) - selfR);
                        accG += h.beta * (gC.GetValue(x - 1) - selfG);
                        accB += h.beta * (bC.GetValue(x - 1) - selfB);
                    }
                }
                // Right neighbor
                if (idR != idSelf) {
                    EdgeHit h = eval_silhouette_pair(
                        triLocal, this->numTris, idSelf, zSelf, sx, sy, idR, zC.GetValue(x + 1), sx + 1.0f, sy);
                    if (h.valid && h.modifiesSelf) {
                        accR += h.beta * (rC.GetValue(x + 1) - selfR);
                        accG += h.beta * (gC.GetValue(x + 1) - selfG);
                        accB += h.beta * (bC.GetValue(x + 1) - selfB);
                    }
                }
                // Up neighbor
                if (idU != idSelf) {
                    EdgeHit h = eval_silhouette_pair(
                        triLocal, this->numTris, idSelf, zSelf, sx, sy, idU, zP.GetValue(x), sx, sy - 1.0f);
                    if (h.valid && h.modifiesSelf) {
                        accR += h.beta * (rP.GetValue(x) - selfR);
                        accG += h.beta * (gP.GetValue(x) - selfG);
                        accB += h.beta * (bP.GetValue(x) - selfB);
                    }
                }
                // Down neighbor
                if (idD != idSelf) {
                    EdgeHit h = eval_silhouette_pair(
                        triLocal, this->numTris, idSelf, zSelf, sx, sy, idD, zN.GetValue(x), sx, sy + 1.0f);
                    if (h.valid && h.modifiesSelf) {
                        accR += h.beta * (rN.GetValue(x) - selfR);
                        accG += h.beta * (gN.GetValue(x) - selfG);
                        accB += h.beta * (bN.GetValue(x) - selfB);
                    }
                }

                outR.SetValue(x, accR);
                outG.SetValue(x, accG);
                outB.SetValue(x, accB);
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            outRQue.EnQue(outR);
            outGQue.EnQue(outG);
            outBQue.EnQue(outB);

            AscendC::LocalTensor<float> rOut = outRQue.DeQue<float>();
            AscendC::LocalTensor<float> gOut = outGQue.DeQue<float>();
            AscendC::LocalTensor<float> bOut = outBQue.DeQue<float>();

            uint32_t offset = y * this->W;
            AscendC::DataCopy(outRGm[offset], rOut, rowLen);
            AscendC::DataCopy(outGGm[offset], gOut, rowLen);
            AscendC::DataCopy(outBGm[offset], bOut, rowLen);

            outRQue.FreeTensor(rOut);
            outGQue.FreeTensor(gOut);
            outBQue.FreeTensor(bOut);
        }
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outRQue, outGQue, outBQue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> triBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> idRowBuf[3], zRowBuf[3];
    AscendC::TBuf<AscendC::QuePosition::VECCALC> imgRRowBuf[3], imgGRowBuf[3], imgBRowBuf[3];
    AscendC::GlobalTensor<float> imgRGm, imgGGm, imgBGm, zGm, idGm, triGm, outRGm, outGGm, outBGm;
    uint32_t H = 0, W = 0, numTris = 0, totalPixels = 0, rowStart = 0, rowEnd = 0;
};

class AntialiasBwdSimdKernel {
public:
    __aicore__ inline AntialiasBwdSimdKernel() {}

    __aicore__ inline void Init(
        GM_ADDR dOutImgSoA,
        GM_ADDR imgSoA,
        GM_ADDR rastSoA,
        GM_ADDR triParams,
        GM_ADDR dImgSoA,
        GM_ADDR partialTriGrad,
        uint32_t H,
        uint32_t W,
        uint32_t numTris) {
        this->H = H;
        this->W = W;
        this->numTris = numTris;
        this->totalPixels = H * W;

        uint32_t blockIdx = AscendC::GetBlockIdx();
        uint32_t blockNum = AscendC::GetBlockNum();
        uint32_t rowsPerBlock = (H + blockNum - 1) / blockNum;
        this->rowStart = blockIdx * rowsPerBlock;
        if (this->rowStart >= H) {
            this->rowEnd = this->rowStart;
        } else {
            uint32_t end = this->rowStart + rowsPerBlock;
            this->rowEnd = (end < H) ? end : H;
        }

        __gm__ float* dOutBase = reinterpret_cast<__gm__ float*>(dOutImgSoA);
        dOutRGm.SetGlobalBuffer(dOutBase + 0 * this->totalPixels, this->totalPixels);
        dOutGGm.SetGlobalBuffer(dOutBase + 1 * this->totalPixels, this->totalPixels);
        dOutBGm.SetGlobalBuffer(dOutBase + 2 * this->totalPixels, this->totalPixels);

        __gm__ float* imgBase = reinterpret_cast<__gm__ float*>(imgSoA);
        imgRGm.SetGlobalBuffer(imgBase + 0 * this->totalPixels, this->totalPixels);
        imgGGm.SetGlobalBuffer(imgBase + 1 * this->totalPixels, this->totalPixels);
        imgBGm.SetGlobalBuffer(imgBase + 2 * this->totalPixels, this->totalPixels);

        __gm__ float* rastBase = reinterpret_cast<__gm__ float*>(rastSoA);
        zGm.SetGlobalBuffer(rastBase + 2 * this->totalPixels, this->totalPixels);
        idGm.SetGlobalBuffer(rastBase + 3 * this->totalPixels, this->totalPixels);

        triGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(triParams), numTris * AA_TRI_STRIDE);

        __gm__ float* dImgBase = reinterpret_cast<__gm__ float*>(dImgSoA);
        dImgRGm.SetGlobalBuffer(dImgBase + 0 * this->totalPixels, this->totalPixels);
        dImgGGm.SetGlobalBuffer(dImgBase + 1 * this->totalPixels, this->totalPixels);
        dImgBGm.SetGlobalBuffer(dImgBase + 2 * this->totalPixels, this->totalPixels);

        this->partialStride = numTris * AA_TRI_STRIDE;
        partialGm.SetGlobalBuffer(
            reinterpret_cast<__gm__ float*>(partialTriGrad) + blockIdx * this->partialStride, this->partialStride);

        pipe.InitBuffer(outDRQue, 1, AA_MAX_W * sizeof(float));
        pipe.InitBuffer(outDGQue, 1, AA_MAX_W * sizeof(float));
        pipe.InitBuffer(outDBQue, 1, AA_MAX_W * sizeof(float));
        pipe.InitBuffer(outPartialQue, 1, AA_MAX_TRIS * AA_TRI_STRIDE * sizeof(float));

        pipe.InitBuffer(triBuf, AA_MAX_TRIS * AA_TRI_STRIDE * sizeof(float));
        for (int r = 0; r < 3; ++r) {
            pipe.InitBuffer(idRowBuf[r], AA_MAX_W * sizeof(float));
            pipe.InitBuffer(zRowBuf[r], AA_MAX_W * sizeof(float));
            pipe.InitBuffer(imgRRowBuf[r], AA_MAX_W * sizeof(float));
            pipe.InitBuffer(imgGRowBuf[r], AA_MAX_W * sizeof(float));
            pipe.InitBuffer(imgBRowBuf[r], AA_MAX_W * sizeof(float));
            pipe.InitBuffer(dOutRRowBuf[r], AA_MAX_W * sizeof(float));
            pipe.InitBuffer(dOutGRowBuf[r], AA_MAX_W * sizeof(float));
            pipe.InitBuffer(dOutBRowBuf[r], AA_MAX_W * sizeof(float));
        }
    }

    __aicore__ inline void LoadRow(uint32_t y, int slot, uint32_t rowLen) {
        uint32_t offset = y * this->W;
        AscendC::DataCopy(idRowBuf[slot].Get<float>(), idGm[offset], rowLen);
        AscendC::DataCopy(zRowBuf[slot].Get<float>(), zGm[offset], rowLen);
        AscendC::DataCopy(imgRRowBuf[slot].Get<float>(), imgRGm[offset], rowLen);
        AscendC::DataCopy(imgGRowBuf[slot].Get<float>(), imgGGm[offset], rowLen);
        AscendC::DataCopy(imgBRowBuf[slot].Get<float>(), imgBGm[offset], rowLen);
        AscendC::DataCopy(dOutRRowBuf[slot].Get<float>(), dOutRGm[offset], rowLen);
        AscendC::DataCopy(dOutGRowBuf[slot].Get<float>(), dOutGGm[offset], rowLen);
        AscendC::DataCopy(dOutBRowBuf[slot].Get<float>(), dOutBGm[offset], rowLen);
        AscendC::PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void AccumulateEdgePosGrad(
        AscendC::LocalTensor<float>& partialLocal,
        const AscendC::LocalTensor<float>& triLocal,
        const EdgeHit& h,
        float dBeta,
        float sx,
        float sy,
        float nx,
        float ny) {
        // dBeta / dAlpha = -1 if alpha < 0.5 else +1
        float dAlpha = (h.alpha < 0.5f) ? (-dBeta) : dBeta;
        float denom = h.eIn - h.eOut;
        if (denom <= 1e-12f) return;
        float invDenom2 = 1.0f / (denom * denom);
        float dEIn = dAlpha * (-h.eOut) * invDenom2;
        float dEOut = dAlpha * (h.eIn) * invDenom2;

        float inX = h.selfIsIn ? sx : nx;
        float inY = h.selfIsIn ? sy : ny;
        float outX = h.selfIsIn ? nx : sx;
        float outY = h.selfIsIn ? ny : sy;

        uint32_t base = static_cast<uint32_t>(h.triIdx) * AA_TRI_STRIDE;
        float ax = triLocal.GetValue(base + 0);
        float ay = triLocal.GetValue(base + 1);
        float bx = triLocal.GetValue(base + 2);
        float by = triLocal.GetValue(base + 3);
        float cx = triLocal.GetValue(base + 4);
        float cy = triLocal.GetValue(base + 5);

        int idx1 = 0, idx2 = 0;
        float v1x = 0.0f, v1y = 0.0f, v2x = 0.0f, v2y = 0.0f;
        if (h.edgeIdx == 0) {
            idx1 = 2; idx2 = 4; v1x = bx; v1y = by; v2x = cx; v2y = cy;
        } else if (h.edgeIdx == 1) {
            idx1 = 4; idx2 = 0; v1x = cx; v1y = cy; v2x = ax; v2y = ay;
        } else {
            idx1 = 0; idx2 = 2; v1x = ax; v1y = ay; v2x = bx; v2y = by;
        }

        // e(X) = (v2x - v1x)*(Xy - v1y) - (v2y - v1y)*(Xx - v1x)
        float gV1x = dEIn * (v2y - inY) + dEOut * (v2y - outY);
        float gV1y = dEIn * (inX - v2x) + dEOut * (outX - v2x);
        float gV2x = dEIn * (inY - v1y) + dEOut * (outY - v1y);
        float gV2y = dEIn * (v1x - inX) + dEOut * (v1x - outX);

        partialLocal.SetValue(base + idx1 + 0, partialLocal.GetValue(base + idx1 + 0) + gV1x);
        partialLocal.SetValue(base + idx1 + 1, partialLocal.GetValue(base + idx1 + 1) + gV1y);
        partialLocal.SetValue(base + idx2 + 0, partialLocal.GetValue(base + idx2 + 0) + gV2x);
        partialLocal.SetValue(base + idx2 + 1, partialLocal.GetValue(base + idx2 + 1) + gV2y);
    }

    __aicore__ inline void Process() {
        AscendC::LocalTensor<float> partialLocal = outPartialQue.AllocTensor<float>();
        AscendC::Duplicate(partialLocal, 0.0f, this->partialStride);

        if (this->rowStart >= this->rowEnd || this->W == 0) {
            outPartialQue.EnQue(partialLocal);
            AscendC::LocalTensor<float> pOut = outPartialQue.DeQue<float>();
            AscendC::DataCopy(partialGm, pOut, this->partialStride);
            outPartialQue.FreeTensor(pOut);
            return;
        }

        uint32_t rowLen = ((this->W + 7) / 8) * 8;
        AscendC::LocalTensor<float> triLocal = triBuf.Get<float>();
        if (this->numTris > 0) {
            AscendC::DataCopy(triLocal, triGm, this->numTris * AA_TRI_STRIDE);
            AscendC::PipeBarrier<PIPE_ALL>();
        }

        for (uint32_t y = this->rowStart; y < this->rowEnd; ++y) {
            bool hasPrev = (y > 0);
            bool hasNext = (y + 1 < this->H);
            LoadRow(y, 1, rowLen);
            if (hasPrev) LoadRow(y - 1, 0, rowLen);
            if (hasNext) LoadRow(y + 1, 2, rowLen);

            AscendC::LocalTensor<float> idP = idRowBuf[0].Get<float>();
            AscendC::LocalTensor<float> idC = idRowBuf[1].Get<float>();
            AscendC::LocalTensor<float> idN = idRowBuf[2].Get<float>();
            AscendC::LocalTensor<float> zP = zRowBuf[0].Get<float>();
            AscendC::LocalTensor<float> zC = zRowBuf[1].Get<float>();
            AscendC::LocalTensor<float> zN = zRowBuf[2].Get<float>();
            AscendC::LocalTensor<float> rP = imgRRowBuf[0].Get<float>();
            AscendC::LocalTensor<float> rC = imgRRowBuf[1].Get<float>();
            AscendC::LocalTensor<float> rN = imgRRowBuf[2].Get<float>();
            AscendC::LocalTensor<float> gP = imgGRowBuf[0].Get<float>();
            AscendC::LocalTensor<float> gC = imgGRowBuf[1].Get<float>();
            AscendC::LocalTensor<float> gN = imgGRowBuf[2].Get<float>();
            AscendC::LocalTensor<float> bP = imgBRowBuf[0].Get<float>();
            AscendC::LocalTensor<float> bC = imgBRowBuf[1].Get<float>();
            AscendC::LocalTensor<float> bN = imgBRowBuf[2].Get<float>();
            AscendC::LocalTensor<float> doRP = dOutRRowBuf[0].Get<float>();
            AscendC::LocalTensor<float> doRC = dOutRRowBuf[1].Get<float>();
            AscendC::LocalTensor<float> doRN = dOutRRowBuf[2].Get<float>();
            AscendC::LocalTensor<float> doGP = dOutGRowBuf[0].Get<float>();
            AscendC::LocalTensor<float> doGC = dOutGRowBuf[1].Get<float>();
            AscendC::LocalTensor<float> doGN = dOutGRowBuf[2].Get<float>();
            AscendC::LocalTensor<float> doBP = dOutBRowBuf[0].Get<float>();
            AscendC::LocalTensor<float> doBC = dOutBRowBuf[1].Get<float>();
            AscendC::LocalTensor<float> doBN = dOutBRowBuf[2].Get<float>();

            AscendC::LocalTensor<float> dImgR = outDRQue.AllocTensor<float>();
            AscendC::LocalTensor<float> dImgG = outDGQue.AllocTensor<float>();
            AscendC::LocalTensor<float> dImgB = outDBQue.AllocTensor<float>();

            AscendC::DataCopy(dImgR, doRC, rowLen);
            AscendC::DataCopy(dImgG, doGC, rowLen);
            AscendC::DataCopy(dImgB, doBC, rowLen);
            AscendC::PipeBarrier<PIPE_ALL>();

            float sy = static_cast<float>(static_cast<int32_t>(y)) + 0.5f;
            for (uint32_t x = 0; x < this->W; ++x) {
                int idSelf = static_cast<int>(idC.GetValue(x) + 0.5f);
                float zSelf = zC.GetValue(x);
                float sx = static_cast<float>(static_cast<int32_t>(x)) + 0.5f;

                int idL = (x > 0) ? static_cast<int>(idC.GetValue(x - 1) + 0.5f) : idSelf;
                int idR = (x + 1 < this->W) ? static_cast<int>(idC.GetValue(x + 1) + 0.5f) : idSelf;
                int idU = hasPrev ? static_cast<int>(idP.GetValue(x) + 0.5f) : idSelf;
                int idD = hasNext ? static_cast<int>(idN.GetValue(x) + 0.5f) : idSelf;

                if (idL == idSelf && idR == idSelf && idU == idSelf && idD == idSelf) {
                    continue;
                }

                float selfR = rC.GetValue(x), selfG = gC.GetValue(x), selfB = bC.GetValue(x);
                float selfDoR = doRC.GetValue(x), selfDoG = doGC.GetValue(x), selfDoB = doBC.GetValue(x);
                float accDR = selfDoR, accDG = selfDoG, accDB = selfDoB;

                // Helper lambda-free inline handling for each of 4 neighbors:
                // If h.modifiesSelf:
                //   out[self] += beta * (img[nbr] - img[self])
                //   -> dImg[self] += -beta * dOut[self]
                //   -> dBeta = dot(dOut[self], img[nbr] - img[self]) -> accumulate into partialLocal
                // If h.modifiesNbr:
                //   out[nbr] += beta * (img[self] - img[nbr])
                //   -> dImg[self] += +beta * dOut[nbr]

                if (idL != idSelf) {
                    EdgeHit h = eval_silhouette_pair(
                        triLocal, this->numTris, idSelf, zSelf, sx, sy, idL, zC.GetValue(x - 1), sx - 1.0f, sy);
                    if (h.valid) {
                        if (h.modifiesSelf) {
                            accDR -= h.beta * selfDoR;
                            accDG -= h.beta * selfDoG;
                            accDB -= h.beta * selfDoB;
                            float dBeta = selfDoR * (rC.GetValue(x - 1) - selfR) +
                                          selfDoG * (gC.GetValue(x - 1) - selfG) +
                                          selfDoB * (bC.GetValue(x - 1) - selfB);
                            AccumulateEdgePosGrad(partialLocal, triLocal, h, dBeta, sx, sy, sx - 1.0f, sy);
                        } else if (h.modifiesNbr) {
                            accDR += h.beta * doRC.GetValue(x - 1);
                            accDG += h.beta * doGC.GetValue(x - 1);
                            accDB += h.beta * doBC.GetValue(x - 1);
                        }
                    }
                }
                if (idR != idSelf) {
                    EdgeHit h = eval_silhouette_pair(
                        triLocal, this->numTris, idSelf, zSelf, sx, sy, idR, zC.GetValue(x + 1), sx + 1.0f, sy);
                    if (h.valid) {
                        if (h.modifiesSelf) {
                            accDR -= h.beta * selfDoR;
                            accDG -= h.beta * selfDoG;
                            accDB -= h.beta * selfDoB;
                            float dBeta = selfDoR * (rC.GetValue(x + 1) - selfR) +
                                          selfDoG * (gC.GetValue(x + 1) - selfG) +
                                          selfDoB * (bC.GetValue(x + 1) - selfB);
                            AccumulateEdgePosGrad(partialLocal, triLocal, h, dBeta, sx, sy, sx + 1.0f, sy);
                        } else if (h.modifiesNbr) {
                            accDR += h.beta * doRC.GetValue(x + 1);
                            accDG += h.beta * doGC.GetValue(x + 1);
                            accDB += h.beta * doBC.GetValue(x + 1);
                        }
                    }
                }
                if (idU != idSelf) {
                    EdgeHit h = eval_silhouette_pair(
                        triLocal, this->numTris, idSelf, zSelf, sx, sy, idU, zP.GetValue(x), sx, sy - 1.0f);
                    if (h.valid) {
                        if (h.modifiesSelf) {
                            accDR -= h.beta * selfDoR;
                            accDG -= h.beta * selfDoG;
                            accDB -= h.beta * selfDoB;
                            float dBeta = selfDoR * (rP.GetValue(x) - selfR) +
                                          selfDoG * (gP.GetValue(x) - selfG) +
                                          selfDoB * (bP.GetValue(x) - selfB);
                            AccumulateEdgePosGrad(partialLocal, triLocal, h, dBeta, sx, sy, sx, sy - 1.0f);
                        } else if (h.modifiesNbr) {
                            accDR += h.beta * doRP.GetValue(x);
                            accDG += h.beta * doGP.GetValue(x);
                            accDB += h.beta * doBP.GetValue(x);
                        }
                    }
                }
                if (idD != idSelf) {
                    EdgeHit h = eval_silhouette_pair(
                        triLocal, this->numTris, idSelf, zSelf, sx, sy, idD, zN.GetValue(x), sx, sy + 1.0f);
                    if (h.valid) {
                        if (h.modifiesSelf) {
                            accDR -= h.beta * selfDoR;
                            accDG -= h.beta * selfDoG;
                            accDB -= h.beta * selfDoB;
                            float dBeta = selfDoR * (rN.GetValue(x) - selfR) +
                                          selfDoG * (gN.GetValue(x) - selfG) +
                                          selfDoB * (bN.GetValue(x) - selfB);
                            AccumulateEdgePosGrad(partialLocal, triLocal, h, dBeta, sx, sy, sx, sy + 1.0f);
                        } else if (h.modifiesNbr) {
                            accDR += h.beta * doRN.GetValue(x);
                            accDG += h.beta * doGN.GetValue(x);
                            accDB += h.beta * doBN.GetValue(x);
                        }
                    }
                }

                dImgR.SetValue(x, accDR);
                dImgG.SetValue(x, accDG);
                dImgB.SetValue(x, accDB);
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            outDRQue.EnQue(dImgR);
            outDGQue.EnQue(dImgG);
            outDBQue.EnQue(dImgB);

            AscendC::LocalTensor<float> rOut = outDRQue.DeQue<float>();
            AscendC::LocalTensor<float> gOut = outDGQue.DeQue<float>();
            AscendC::LocalTensor<float> bOut = outDBQue.DeQue<float>();

            uint32_t offset = y * this->W;
            AscendC::DataCopy(dImgRGm[offset], rOut, rowLen);
            AscendC::DataCopy(dImgGGm[offset], gOut, rowLen);
            AscendC::DataCopy(dImgBGm[offset], bOut, rowLen);

            outDRQue.FreeTensor(rOut);
            outDGQue.FreeTensor(gOut);
            outDBQue.FreeTensor(bOut);
        }

        outPartialQue.EnQue(partialLocal);
        AscendC::LocalTensor<float> pOut = outPartialQue.DeQue<float>();
        AscendC::DataCopy(partialGm, pOut, this->partialStride);
        outPartialQue.FreeTensor(pOut);
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outDRQue, outDGQue, outDBQue, outPartialQue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> triBuf;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> idRowBuf[3], zRowBuf[3];
    AscendC::TBuf<AscendC::QuePosition::VECCALC> imgRRowBuf[3], imgGRowBuf[3], imgBRowBuf[3];
    AscendC::TBuf<AscendC::QuePosition::VECCALC> dOutRRowBuf[3], dOutGRowBuf[3], dOutBRowBuf[3];
    AscendC::GlobalTensor<float> dOutRGm, dOutGGm, dOutBGm, imgRGm, imgGGm, imgBGm, zGm, idGm, triGm;
    AscendC::GlobalTensor<float> dImgRGm, dImgGGm, dImgBGm, partialGm;
    uint32_t H = 0, W = 0, numTris = 0, totalPixels = 0, rowStart = 0, rowEnd = 0, partialStride = 0;
};

extern "C" __global__ __aicore__ void antialias_fwd_simd_kernel(
    GM_ADDR imgSoA, GM_ADDR rastSoA, GM_ADDR triParams, GM_ADDR outImgSoA, uint32_t H, uint32_t W, uint32_t numTris) {
    AntialiasFwdSimdKernel op;
    op.Init(imgSoA, rastSoA, triParams, outImgSoA, H, W, numTris);
    op.Process();
}

extern "C" __global__ __aicore__ void antialias_bwd_simd_kernel(
    GM_ADDR dOutImgSoA,
    GM_ADDR imgSoA,
    GM_ADDR rastSoA,
    GM_ADDR triParams,
    GM_ADDR dImgSoA,
    GM_ADDR partialTriGrad,
    uint32_t H,
    uint32_t W,
    uint32_t numTris) {
    AntialiasBwdSimdKernel op;
    op.Init(dOutImgSoA, imgSoA, rastSoA, triParams, dImgSoA, partialTriGrad, H, W, numTris);
    op.Process();
}

void antialias_fwd_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* imgSoA,
    uint8_t* rastSoA,
    uint8_t* triParams,
    uint8_t* outImgSoA,
    uint32_t H,
    uint32_t W,
    uint32_t numTris) {
    antialias_fwd_simd_kernel<<<blockDim, nullptr, stream>>>(imgSoA, rastSoA, triParams, outImgSoA, H, W, numTris);
}

void antialias_bwd_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* dOutImgSoA,
    uint8_t* imgSoA,
    uint8_t* rastSoA,
    uint8_t* triParams,
    uint8_t* dImgSoA,
    uint8_t* partialTriGrad,
    uint32_t H,
    uint32_t W,
    uint32_t numTris) {
    antialias_bwd_simd_kernel<<<blockDim, nullptr, stream>>>(
        dOutImgSoA, imgSoA, rastSoA, triParams, dImgSoA, partialTriGrad, H, W, numTris);
}
