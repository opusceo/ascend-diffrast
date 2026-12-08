// Pure Ascend C AI Vector Core rasterization kernel (0% Python).
// Computes perspective-corrected barycentric (u, v), NDC depth z, and 1-based triangle ID
// for all pixels across blockDim AI Cores with zero host-device synchronization.

#include "kernel_operator.h"

constexpr uint32_t TILE_PIXELS = 256;
constexpr uint32_t OUT_STRIDE = 4;
constexpr uint32_t TRI_STRIDE = 16;

class RasterizeKernel {
public:
    __aicore__ inline RasterizeKernel() {}

    __aicore__ inline void Init(GM_ADDR triParams, GM_ADDR out, uint32_t H, uint32_t W, uint32_t numTris) {
        this->H = H;
        this->W = W;
        this->numTris = numTris;
        this->totalPixels = H * W;

        uint32_t blockIdx = AscendC::GetBlockIdx();
        uint32_t blockNum = AscendC::GetBlockNum();
        uint32_t pixelsPerBlock = (this->totalPixels + blockNum - 1) / blockNum;
        // Align start to 8 pixels (8 * 4 floats = 128 bytes = 4x 32B blocks) for clean DataCopy
        pixelsPerBlock = ((pixelsPerBlock + 7) / 8) * 8;

        this->startPixel = blockIdx * pixelsPerBlock;
        if (this->startPixel >= this->totalPixels) {
            this->corePixels = 0;
        } else {
            uint32_t rem = this->totalPixels - this->startPixel;
            this->corePixels = (rem < pixelsPerBlock) ? rem : pixelsPerBlock;
        }

        triGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(triParams), numTris * TRI_STRIDE);
        outGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out) + this->startPixel * OUT_STRIDE,
                              this->corePixels * OUT_STRIDE);

        pipe.InitBuffer(outQueue, 1, TILE_PIXELS * OUT_STRIDE * sizeof(float));
        pipe.InitBuffer(triBuf, 64 * TRI_STRIDE * sizeof(float));
    }

    __aicore__ inline void Process() {
        if (this->corePixels == 0) {
            return;
        }
        // Cache triangle params in UB once per AI Core
        AscendC::LocalTensor<float> triLocal = triBuf.Get<float>();
        uint32_t triFloats = this->numTris * TRI_STRIDE;
        if (triFloats > 0) {
            AscendC::DataCopy(triLocal, triGm, triFloats);
        }

        uint32_t processed = 0;
        while (processed < this->corePixels) {
            uint32_t chunk = this->corePixels - processed;
            if (chunk > TILE_PIXELS) {
                chunk = TILE_PIXELS;
            }
            // Pad copy length to multiple of 8 floats (32 bytes)
            uint32_t copyFloats = ((chunk * OUT_STRIDE + 7) / 8) * 8;

            AscendC::LocalTensor<float> outLocal = outQueue.AllocTensor<float>();

            for (uint32_t p = 0; p < chunk; ++p) {
                uint32_t globalIdx = this->startPixel + processed + p;
                uint32_t py = globalIdx / this->W;
                uint32_t px = globalIdx - py * this->W;
                float gx = static_cast<float>(static_cast<int32_t>(px)) + 0.5f;
                float gy = static_cast<float>(static_cast<int32_t>(py)) + 0.5f;

                float bestZ = 2.0f;
                float bestU = 0.0f;
                float bestV = 0.0f;
                float bestId = 0.0f;

                for (uint32_t t = 0; t < this->numTris; ++t) {
                    uint32_t base = t * TRI_STRIDE;
                    float ax = triLocal.GetValue(base + 0);
                    float ay = triLocal.GetValue(base + 1);
                    float bx = triLocal.GetValue(base + 2);
                    float by = triLocal.GetValue(base + 3);
                    float cx = triLocal.GetValue(base + 4);
                    float cy = triLocal.GetValue(base + 5);
                    float invArea = triLocal.GetValue(base + 6);
                    float qa = triLocal.GetValue(base + 7);
                    float qb = triLocal.GetValue(base + 8);
                    float qc = triLocal.GetValue(base + 9);
                    float za = triLocal.GetValue(base + 10);
                    float zb = triLocal.GetValue(base + 11);
                    float zc = triLocal.GetValue(base + 12);
                    float top0 = triLocal.GetValue(base + 13);
                    float top1 = triLocal.GetValue(base + 14);
                    float top2 = triLocal.GetValue(base + 15);

                    // Oriented edge functions (CCW triangle convention):
                    // e0 = cross(c - b, g - b), e1 = cross(a - c, g - c), e2 = cross(b - a, g - a)
                    float e0 = (cx - bx) * (gy - by) - (cy - by) * (gx - bx);
                    float e1 = (ax - cx) * (gy - cy) - (ay - cy) * (gx - cx);
                    float e2 = (bx - ax) * (gy - ay) - (by - ay) * (gx - ax);

                    bool in0 = (e0 > 0.0f) || ((e0 == 0.0f) && (top0 > 0.5f));
                    bool in1 = (e1 > 0.0f) || ((e1 == 0.0f) && (top1 > 0.5f));
                    bool in2 = (e2 > 0.0f) || ((e2 == 0.0f) && (top2 > 0.5f));

                    if (in0 && in1 && in2) {
                        float b0 = e0 * invArea;
                        float b1 = e1 * invArea;
                        float b2 = e2 * invArea;
                        float zz = b0 * za + b1 * zb + b2 * zc;
                        if (zz >= -1.0f - 1e-7f && zz <= 1.0f + 1e-7f) {
                            float tid = static_cast<float>(static_cast<int32_t>(t + 1));
                            if (zz < bestZ || (zz == bestZ && (bestId == 0.0f || tid < bestId))) {
                                float w0 = b0 * qa;
                                float w1 = b1 * qb;
                                float w2 = b2 * qc;
                                float wsum = w0 + w1 + w2;
                                float invW = (wsum > 1e-14f || wsum < -1e-14f) ? (1.0f / wsum) : 1.0f;
                                bestZ = zz;
                                bestU = w0 * invW;
                                bestV = w1 * invW;
                                bestId = tid;
                            }
                        }
                    }
                }

                if (bestId == 0.0f) {
                    bestZ = 0.0f;
                }
                uint32_t oBase = p * OUT_STRIDE;
                outLocal.SetValue(oBase + 0, bestU);
                outLocal.SetValue(oBase + 1, bestV);
                outLocal.SetValue(oBase + 2, bestZ);
                outLocal.SetValue(oBase + 3, bestId);
            }

            outQueue.EnQue(outLocal);
            AscendC::LocalTensor<float> outReady = outQueue.DeQue<float>();
            AscendC::DataCopy(outGm[processed * OUT_STRIDE], outReady, copyFloats);
            outQueue.FreeTensor(outReady);

            processed += chunk;
        }
    }

private:
    AscendC::TPipe pipe;
    AscendC::TQue<AscendC::QuePosition::VECOUT, 1> outQueue;
    AscendC::TBuf<AscendC::QuePosition::VECCALC> triBuf;
    AscendC::GlobalTensor<float> triGm;
    AscendC::GlobalTensor<float> outGm;
    uint32_t H = 0;
    uint32_t W = 0;
    uint32_t numTris = 0;
    uint32_t totalPixels = 0;
    uint32_t startPixel = 0;
    uint32_t corePixels = 0;
};

extern "C" __global__ __aicore__ void rasterize_kernel(
    GM_ADDR triParams, GM_ADDR out, uint32_t H, uint32_t W, uint32_t numTris) {
    RasterizeKernel op;
    op.Init(triParams, out, H, W, numTris);
    op.Process();
}

void rasterize_do(
    uint32_t blockDim, void* stream, uint8_t* triParams, uint8_t* out, uint32_t H, uint32_t W, uint32_t numTris) {
    rasterize_kernel<<<blockDim, nullptr, stream>>>(triParams, out, H, W, numTris);
}
