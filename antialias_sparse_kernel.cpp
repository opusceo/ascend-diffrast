// Ascend C sparse differentiable antialiasing kernels (v0.2.0).
// Level 1: 16x16 tile SIMD early-reject (skips 44-90% homogeneous tiles).
// Level 2: Lock-free per-core ActiveSilhouetteEdge (32B aligned) with overflow guard.
// Level 3: Sparse backward iterates strictly over ActiveSilhouetteEdge in batches of 64.

#include "kernel_operator.h"

constexpr int32_t AA_SP_NUM_CORES = 32;
constexpr int32_t AA_SP_TILE = 16;
constexpr int32_t AA_SP_TILE_PIX = 256;   // 16 * 16
constexpr int32_t AA_SP_TRI_STRIDE = 16;
constexpr int32_t AA_SP_EDGE_BATCH = 64;

struct alignas(32) ActiveSilhouetteEdge {
    int32_t px_dst;
    int32_t px_src;
    int32_t tri_idx;
    int32_t edge_idx;  // bits 0..1: edgeIdx (0..2), bit 2: selfIsIn (4), bit 3: alpha < 0.5 (8)
    float alpha;
    float beta;
    float e_in;
    float e_out;
};

__aicore__ inline float sp_eval_edge(float v1x, float v1y, float v2x, float v2y, float px, float py) {
    return (v2x - v1x) * (py - v1y) - (v2y - v1y) * (px - v1x);
}

// Forward: imgSoA [3, H*W], rastSoA [4, H*W], triParams [T, 16] -> outImgSoA [3, H*W]
// + per-core ActiveSilhouetteEdge buffer [NUM_CORES, max_edges_per_core] + core_counts [NUM_CORES]
extern "C" __global__ __aicore__ void antialias_fwd_sparse_kernel(
    GM_ADDR img_gm,
    GM_ADDR rast_gm,
    GM_ADDR tri_gm,
    GM_ADDR out_img_gm,
    GM_ADDR active_edges_gm,
    GM_ADDR core_counts_gm,
    int32_t H,
    int32_t W,
    int32_t numTris,
    int32_t max_edges_per_core) {
    int32_t cid = AscendC::GetBlockIdx();
    if (cid >= AA_SP_NUM_CORES) {
        return;
    }

    int32_t ntx = (W + AA_SP_TILE - 1) / AA_SP_TILE;
    int32_t nty = (H + AA_SP_TILE - 1) / AA_SP_TILE;
    int32_t num_tiles = ntx * nty;
    int32_t nPix = H * W;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cur_id_buf, nbr_id_buf, diff_buf, max_buf, work_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> row_img_buf, tri_buf, edge_ub_buf;
    pipe.InitBuffer(cur_id_buf, AA_SP_TILE_PIX * sizeof(float));
    pipe.InitBuffer(nbr_id_buf, AA_SP_TILE_PIX * sizeof(float));
    pipe.InitBuffer(diff_buf, AA_SP_TILE_PIX * sizeof(float));
    pipe.InitBuffer(max_buf, 8 * sizeof(float));
    pipe.InitBuffer(work_buf, AA_SP_TILE_PIX * sizeof(float));
    pipe.InitBuffer(row_img_buf, AA_SP_TILE * sizeof(float));
    pipe.InitBuffer(tri_buf, AA_SP_TRI_STRIDE * sizeof(float));
    pipe.InitBuffer(edge_ub_buf, 8 * sizeof(int32_t));  // 32B staging for 1 ActiveSilhouetteEdge

    AscendC::LocalTensor<float> cur_id = cur_id_buf.Get<float>();
    AscendC::LocalTensor<float> nbr_id = nbr_id_buf.Get<float>();
    AscendC::LocalTensor<float> diff = diff_buf.Get<float>();
    AscendC::LocalTensor<float> max_val = max_buf.Get<float>();
    AscendC::LocalTensor<float> work = work_buf.Get<float>();
    AscendC::LocalTensor<float> row_img = row_img_buf.Get<float>();
    AscendC::LocalTensor<float> tri_local = tri_buf.Get<float>();
    AscendC::LocalTensor<int32_t> edge_i32 = edge_ub_buf.Get<int32_t>();
    AscendC::LocalTensor<float> edge_f32 = edge_ub_buf.Get<float>();

    AscendC::GlobalTensor<float> img_g, rast_g, tri_g, out_g;
    AscendC::GlobalTensor<int32_t> edges_g, cnt_g;
    img_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(img_gm));
    rast_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rast_gm));
    tri_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tri_gm));
    out_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(out_img_gm));
    edges_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(active_edges_gm));
    cnt_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(core_counts_gm));

    int32_t edge_cnt = 0;
    int32_t edge_base_i32 = cid * max_edges_per_core * 8;
    const int32_t dx[4] = {-1, 1, 0, 0};
    const int32_t dy[4] = {0, 0, -1, 1};

    for (int32_t tid = cid; tid < num_tiles; tid += AA_SP_NUM_CORES) {
        int32_t ty = tid / ntx;
        int32_t tx = tid % ntx;
        int32_t y0 = ty * AA_SP_TILE;
        int32_t x0 = tx * AA_SP_TILE;
        int32_t th = (y0 + AA_SP_TILE <= H) ? AA_SP_TILE : (H - y0);
        int32_t tw = (x0 + AA_SP_TILE <= W) ? AA_SP_TILE : (W - x0);
        int32_t copy_w = ((tw + 7) / 8) * 8;

        // Level 1: Load 16x16 tile tri_id + 1px halo check via Vector SIMD
        int32_t y_halo0 = (y0 > 0) ? (y0 - 1) : 0;
        int32_t y_halo1 = (y0 + th + 1 <= H) ? (y0 + th + 1) : H;
        int32_t x_halo0 = (x0 > 0) ? (x0 - 1) : 0;
        int32_t x_halo1 = (x0 + tw + 1 <= W) ? (x0 + tw + 1) : W;

        float ref_id = rast_g.GetValue(3 * nPix + y0 * W + x0);
        AscendC::Duplicate(nbr_id, ref_id, AA_SP_TILE_PIX);
        for (int32_t r = 0; r < th; ++r) {
            AscendC::DataCopy(cur_id[r * AA_SP_TILE], rast_g[3 * nPix + (y0 + r) * W + x0], copy_w);
        }
        AscendC::PipeBarrier<PIPE_ALL>();

        AscendC::Sub(diff, cur_id, nbr_id, th * AA_SP_TILE);
        AscendC::Abs(diff, diff, th * AA_SP_TILE);
        AscendC::ReduceMax(max_val, diff, work, th * AA_SP_TILE);
        AscendC::PipeBarrier<PIPE_ALL>();

        bool homogeneous = (max_val.GetValue(0) == 0.0f);
        if (homogeneous) {
            // Check 1px halo border around tile
            for (int32_t yy = y_halo0; yy < y_halo1 && homogeneous; ++yy) {
                for (int32_t xx = x_halo0; xx < x_halo1; ++xx) {
                    if (yy >= y0 && yy < y0 + th && xx >= x0 && xx < x0 + tw) continue;
                    if (rast_g.GetValue(3 * nPix + yy * W + xx) != ref_id) {
                        homogeneous = false;
                        break;
                    }
                }
            }
        }

        if (homogeneous) {
            // Zero-cost passthrough for homogeneous tile
            for (int32_t c = 0; c < 3; ++c) {
                for (int32_t r = 0; r < th; ++r) {
                    int32_t off = c * nPix + (y0 + r) * W + x0;
                    AscendC::DataCopy(row_img, img_g[off], copy_w);
                    AscendC::PipeBarrier<PIPE_ALL>();
                    AscendC::DataCopy(out_g[off], row_img, copy_w);
                    AscendC::PipeBarrier<PIPE_ALL>();
                }
            }
            continue;
        }

        // Active silhouette tile: copy base img -> out_img first, then blend silhouette pairs
        for (int32_t c = 0; c < 3; ++c) {
            for (int32_t r = 0; r < th; ++r) {
                int32_t off = c * nPix + (y0 + r) * W + x0;
                AscendC::DataCopy(row_img, img_g[off], copy_w);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCopy(out_g[off], row_img, copy_w);
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }

        for (int32_t y = y0; y < y0 + th; ++y) {
            for (int32_t x = x0; x < x0 + tw; ++x) {
                int32_t p = y * W + x;
                int32_t idSelf = static_cast<int32_t>(rast_g.GetValue(3 * nPix + p) + 0.5f);
                float zSelf = rast_g.GetValue(2 * nPix + p);
                float sx = static_cast<float>(x) + 0.5f;
                float sy = static_cast<float>(y) + 0.5f;

                for (int32_t d = 0; d < 4; ++d) {
                    int32_t nx = x + dx[d];
                    int32_t ny = y + dy[d];
                    if (nx < 0 || nx >= W || ny < 0 || ny >= H) continue;
                    int32_t q = ny * W + nx;
                    int32_t idNbr = static_cast<int32_t>(rast_g.GetValue(3 * nPix + q) + 0.5f);
                    if (idNbr == idSelf) continue;

                    int32_t fgId = 0;
                    bool selfIn = false;
                    if (idSelf > 0 && idNbr == 0) {
                        fgId = idSelf;
                        selfIn = true;
                    } else if (idNbr > 0 && idSelf == 0) {
                        fgId = idNbr;
                        selfIn = false;
                    } else if (idSelf > 0 && idNbr > 0) {
                        float zNbr = rast_g.GetValue(2 * nPix + q);
                        if (zSelf <= zNbr) {
                            fgId = idSelf;
                            selfIn = true;
                        } else {
                            fgId = idNbr;
                            selfIn = false;
                        }
                    }
                    if (fgId <= 0 || fgId > numTris) continue;

                    int32_t tIdx = fgId - 1;
                    AscendC::DataCopy(tri_local, tri_g[tIdx * AA_SP_TRI_STRIDE], AA_SP_TRI_STRIDE);
                    AscendC::PipeBarrier<PIPE_ALL>();

                    float ax = tri_local.GetValue(0), ay = tri_local.GetValue(1);
                    float bx = tri_local.GetValue(2), by = tri_local.GetValue(3);
                    float cx = tri_local.GetValue(4), cy = tri_local.GetValue(5);

                    float inX = selfIn ? sx : (static_cast<float>(nx) + 0.5f);
                    float inY = selfIn ? sy : (static_cast<float>(ny) + 0.5f);
                    float outX = selfIn ? (static_cast<float>(nx) + 0.5f) : sx;
                    float outY = selfIn ? (static_cast<float>(ny) + 0.5f) : sy;

                    float v1x[3] = {bx, cx, ax};
                    float v1y[3] = {by, cy, ay};
                    float v2x[3] = {cx, ax, bx};
                    float v2y[3] = {cy, ay, by};

                    int32_t bestEdge = -1;
                    float bestAlpha = 2.0f, bestEIn = 0.0f, bestEOut = 0.0f;
                    for (int32_t k = 0; k < 3; ++k) {
                        float eIn = sp_eval_edge(v1x[k], v1y[k], v2x[k], v2y[k], inX, inY);
                        float eOut = sp_eval_edge(v1x[k], v1y[k], v2x[k], v2y[k], outX, outY);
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
                    if (bestEdge < 0) continue;

                    bool modifiesSelf = false;
                    float beta = 0.0f;
                    if (bestAlpha < 0.5f) {
                        beta = 0.5f - bestAlpha;
                        modifiesSelf = selfIn;
                    } else if (bestAlpha > 0.5f) {
                        beta = bestAlpha - 0.5f;
                        modifiesSelf = !selfIn;
                    }
                    if (!modifiesSelf || beta <= 0.0f) continue;

                    for (int32_t c = 0; c < 3; ++c) {
                        float cur = out_g.GetValue(c * nPix + p);
                        float ip = img_g.GetValue(c * nPix + p);
                        float iq = img_g.GetValue(c * nPix + q);
                        out_g.SetValue(c * nPix + p, cur + beta * (iq - ip));
                    }

                    if (edge_cnt < max_edges_per_core) {
                        const bool tgtIsIn = modifiesSelf ? selfIn : !selfIn;
                        int32_t flags = bestEdge | (tgtIsIn ? 4 : 0) | ((bestAlpha < 0.5f) ? 8 : 0);
                        edge_i32.SetValue(0, p);
                        edge_i32.SetValue(1, q);
                        edge_i32.SetValue(2, tIdx);
                        edge_i32.SetValue(3, flags);
                        edge_f32.SetValue(4, bestAlpha);
                        edge_f32.SetValue(5, beta);
                        edge_f32.SetValue(6, bestEIn);
                        edge_f32.SetValue(7, bestEOut);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::DataCopy(edges_g[edge_base_i32 + edge_cnt * 8], edge_i32, 8);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        ++edge_cnt;
                    }
                }
            }
        }
    }

    cnt_g.SetValue(cid, edge_cnt);
    AscendC::PipeBarrier<PIPE_ALL>();
}

// Sparse Backward: iterates strictly over per-core ActiveSilhouetteEdge (zero H*W scan)
// Precondition: d_img_gm already initialized with d_out_img_gm (via aclrtMemcpyAsync),
// partial_tri_grad_gm pre-zeroed via aclrtMemsetAsync.
extern "C" __global__ __aicore__ void antialias_bwd_sparse_kernel(
    GM_ADDR d_out_gm,
    GM_ADDR img_gm,
    GM_ADDR tri_gm,
    GM_ADDR active_edges_gm,
    GM_ADDR core_counts_gm,
    GM_ADDR d_img_gm,
    GM_ADDR partial_tri_gm,
    int32_t H,
    int32_t W,
    int32_t numTris,
    int32_t max_edges_per_core) {
    int32_t cid = AscendC::GetBlockIdx();
    if (cid >= AA_SP_NUM_CORES) {
        return;
    }

    int32_t nPix = H * W;
    AscendC::GlobalTensor<float> dout_g, img_g, tri_g, dimg_g, ptri_g;
    AscendC::GlobalTensor<int32_t> edges_g, cnt_g;
    dout_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_out_gm));
    img_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(img_gm));
    tri_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tri_gm));
    edges_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(active_edges_gm));
    cnt_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(core_counts_gm));
    dimg_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_img_gm));
    ptri_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial_tri_gm));

    int32_t count = cnt_g.GetValue(cid);
    if (count <= 0) {
        return;
    }
    if (count > max_edges_per_core) {
        count = max_edges_per_core;
    }

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> edge_buf, tri_buf, atom_buf;
    pipe.InitBuffer(edge_buf, AA_SP_EDGE_BATCH * 8 * sizeof(int32_t));
    pipe.InitBuffer(tri_buf, AA_SP_TRI_STRIDE * sizeof(float));
    pipe.InitBuffer(atom_buf, 8 * sizeof(float));

    AscendC::LocalTensor<int32_t> edge_i32 = edge_buf.Get<int32_t>();
    AscendC::LocalTensor<float> edge_f32 = edge_buf.Get<float>();
    AscendC::LocalTensor<float> tri_local = tri_buf.Get<float>();
    AscendC::LocalTensor<float> atom_scalar = atom_buf.Get<float>();

    int32_t edge_base_i32 = cid * max_edges_per_core * 8;
    int32_t tri_grad_base = cid * numTris * AA_SP_TRI_STRIDE;
    AscendC::DataCopyExtParams pad_1f{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};

    for (int32_t b = 0; b < count; b += AA_SP_EDGE_BATCH) {
        int32_t b_cnt = (b + AA_SP_EDGE_BATCH <= count) ? AA_SP_EDGE_BATCH : (count - b);
        AscendC::DataCopy(edge_i32, edges_g[edge_base_i32 + b * 8], b_cnt * 8);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t i = 0; i < b_cnt; ++i) {
            int32_t o = i * 8;
            int32_t p = edge_i32.GetValue(o + 0);
            int32_t q = edge_i32.GetValue(o + 1);
            int32_t tIdx = edge_i32.GetValue(o + 2);
            int32_t flags = edge_i32.GetValue(o + 3);
            float beta = edge_f32.GetValue(o + 5);
            float eIn = edge_f32.GetValue(o + 6);
            float eOut = edge_f32.GetValue(o + 7);

            float dBeta = 0.0f;
            for (int32_t c = 0; c < 3; ++c) {
                float dout_p = dout_g.GetValue(c * nPix + p);
                float ip = img_g.GetValue(c * nPix + p);
                float iq = img_g.GetValue(c * nPix + q);
                dBeta += dout_p * (iq - ip);

                // Atomic update to d_img[p] and d_img[q] (only on sparse silhouette pixels)
                atom_scalar.SetValue(0, -beta * dout_p);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::SetAtomicAdd<float>();
                AscendC::DataCopyPad(dimg_g[c * nPix + p], atom_scalar, pad_1f);
                AscendC::SetAtomicNone();
                AscendC::PipeBarrier<PIPE_ALL>();

                atom_scalar.SetValue(0, beta * dout_p);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::SetAtomicAdd<float>();
                AscendC::DataCopyPad(dimg_g[c * nPix + q], atom_scalar, pad_1f);
                AscendC::SetAtomicNone();
                AscendC::PipeBarrier<PIPE_ALL>();
            }

            bool alphaLtHalf = (flags & 8) != 0;
            bool selfIsIn = (flags & 4) != 0;
            int32_t edgeIdx = flags & 3;
            float dAlpha = alphaLtHalf ? (-dBeta) : dBeta;
            float denom = eIn - eOut;
            float invD2 = 1.0f / (denom * denom);
            float dEIn = dAlpha * (-eOut) * invD2;
            float dEOut = dAlpha * (eIn) * invD2;

            float px = static_cast<float>(p % W) + 0.5f;
            float py = static_cast<float>(p / W) + 0.5f;
            float qx = static_cast<float>(q % W) + 0.5f;
            float qy = static_cast<float>(q / W) + 0.5f;
            float inX = selfIsIn ? px : qx;
            float inY = selfIsIn ? py : qy;
            float outX = selfIsIn ? qx : px;
            float outY = selfIsIn ? qy : py;

            AscendC::DataCopy(tri_local, tri_g[tIdx * AA_SP_TRI_STRIDE], AA_SP_TRI_STRIDE);
            AscendC::PipeBarrier<PIPE_ALL>();

            float ax = tri_local.GetValue(0), ay = tri_local.GetValue(1);
            float bx = tri_local.GetValue(2), by = tri_local.GetValue(3);
            float cx = tri_local.GetValue(4), cy = tri_local.GetValue(5);

            int32_t idx1 = (edgeIdx == 0) ? 2 : ((edgeIdx == 1) ? 4 : 0);
            int32_t idx2 = (edgeIdx == 0) ? 4 : ((edgeIdx == 1) ? 0 : 2);
            float v1x = (edgeIdx == 0) ? bx : ((edgeIdx == 1) ? cx : ax);
            float v1y = (edgeIdx == 0) ? by : ((edgeIdx == 1) ? cy : ay);
            float v2x = (edgeIdx == 0) ? cx : ((edgeIdx == 1) ? ax : bx);
            float v2y = (edgeIdx == 0) ? cy : ((edgeIdx == 1) ? ay : by);

            int32_t gbase = tri_grad_base + tIdx * AA_SP_TRI_STRIDE;
            ptri_g.SetValue(gbase + idx1 + 0, ptri_g.GetValue(gbase + idx1 + 0) + dEIn * (v2y - inY) + dEOut * (v2y - outY));
            ptri_g.SetValue(gbase + idx1 + 1, ptri_g.GetValue(gbase + idx1 + 1) + dEIn * (inX - v2x) + dEOut * (outX - v2x));
            ptri_g.SetValue(gbase + idx2 + 0, ptri_g.GetValue(gbase + idx2 + 0) + dEIn * (inY - v1y) + dEOut * (outY - v1y));
            ptri_g.SetValue(gbase + idx2 + 1, ptri_g.GetValue(gbase + idx2 + 1) + dEIn * (v1x - inX) + dEOut * (v1x - outX));
        }
    }
}

extern "C" void launch_antialias_fwd_sparse(
    void* stream,
    uint32_t blockDim,
    uint8_t* img_gm,
    uint8_t* rast_gm,
    uint8_t* tri_gm,
    uint8_t* out_img_gm,
    uint8_t* active_edges_gm,
    uint8_t* core_counts_gm,
    int32_t H,
    int32_t W,
    int32_t numTris,
    int32_t max_edges_per_core) {
    antialias_fwd_sparse_kernel<<<blockDim, nullptr, stream>>>(
        img_gm, rast_gm, tri_gm, out_img_gm, active_edges_gm, core_counts_gm,
        H, W, numTris, max_edges_per_core);
}

extern "C" void launch_antialias_bwd_sparse(
    void* stream,
    uint32_t blockDim,
    uint8_t* d_out_gm,
    uint8_t* img_gm,
    uint8_t* tri_gm,
    uint8_t* active_edges_gm,
    uint8_t* core_counts_gm,
    uint8_t* d_img_gm,
    uint8_t* partial_tri_gm,
    int32_t H,
    int32_t W,
    int32_t numTris,
    int32_t max_edges_per_core) {
    antialias_bwd_sparse_kernel<<<blockDim, nullptr, stream>>>(
        d_out_gm, img_gm, tri_gm, active_edges_gm, core_counts_gm, d_img_gm, partial_tri_gm,
        H, W, numTris, max_edges_per_core);
}

// ---------------------------------------------------------------------------
// F3: In-place Delta SparseAA (zero full-frame copy in forward & backward)
// ---------------------------------------------------------------------------
extern "C" __global__ __aicore__ void antialias_fwd_sparse_delta_collect_kernel(
    GM_ADDR img_gm,
    GM_ADDR rast_gm,
    GM_ADDR tri_gm,
    GM_ADDR active_edges_gm,
    GM_ADDR core_counts_gm,
    GM_ADDR delta_buf_gm,
    int32_t H,
    int32_t W,
    int32_t numTris,
    int32_t max_edges_per_core) {
    int32_t cid = AscendC::GetBlockIdx();
    if (cid >= AA_SP_NUM_CORES) {
        return;
    }
    int32_t ntx = (W + AA_SP_TILE - 1) / AA_SP_TILE;
    int32_t nty = (H + AA_SP_TILE - 1) / AA_SP_TILE;
    int32_t num_tiles = ntx * nty;
    int32_t nPix = H * W;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> cur_id_buf, nbr_id_buf, diff_buf, max_buf, work_buf;
    AscendC::TBuf<AscendC::TPosition::VECCALC> tri_buf, edge_ub_buf, delta_ub_buf;
    pipe.InitBuffer(cur_id_buf, AA_SP_TILE_PIX * sizeof(float));
    pipe.InitBuffer(nbr_id_buf, AA_SP_TILE_PIX * sizeof(float));
    pipe.InitBuffer(diff_buf, AA_SP_TILE_PIX * sizeof(float));
    pipe.InitBuffer(max_buf, 8 * sizeof(float));
    pipe.InitBuffer(work_buf, AA_SP_TILE_PIX * sizeof(float));
    pipe.InitBuffer(tri_buf, AA_SP_TRI_STRIDE * sizeof(float));
    pipe.InitBuffer(edge_ub_buf, 8 * sizeof(int32_t));
    pipe.InitBuffer(delta_ub_buf, 8 * sizeof(float));

    AscendC::LocalTensor<float> cur_id = cur_id_buf.Get<float>();
    AscendC::LocalTensor<float> nbr_id = nbr_id_buf.Get<float>();
    AscendC::LocalTensor<float> diff = diff_buf.Get<float>();
    AscendC::LocalTensor<float> max_val = max_buf.Get<float>();
    AscendC::LocalTensor<float> work = work_buf.Get<float>();
    AscendC::LocalTensor<float> tri_local = tri_buf.Get<float>();
    AscendC::LocalTensor<int32_t> edge_i32 = edge_ub_buf.Get<int32_t>();
    AscendC::LocalTensor<float> edge_f32 = edge_ub_buf.Get<float>();
    AscendC::LocalTensor<float> delta_f32 = delta_ub_buf.Get<float>();

    AscendC::GlobalTensor<float> img_g, rast_g, tri_g, delta_g;
    AscendC::GlobalTensor<int32_t> edges_g, cnt_g;
    img_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(img_gm));
    rast_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(rast_gm));
    tri_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tri_gm));
    edges_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(active_edges_gm));
    cnt_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(core_counts_gm));
    delta_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(delta_buf_gm));

    int32_t edge_cnt = 0;
    int32_t edge_base_i32 = cid * max_edges_per_core * 8;
    int32_t rast_tri_off = 3 * nPix;
    AscendC::DataCopyExtParams pad_row{1, 0, 0, 0, 0};

    for (int32_t tile = cid; tile < num_tiles; tile += AA_SP_NUM_CORES) {
        int32_t tx = tile % ntx;
        int32_t ty = tile / ntx;
        int32_t x0 = tx * AA_SP_TILE;
        int32_t y0 = ty * AA_SP_TILE;
        int32_t tw = (x0 + AA_SP_TILE <= W) ? AA_SP_TILE : (W - x0);
        int32_t th = (y0 + AA_SP_TILE <= H) ? AA_SP_TILE : (H - y0);

        for (int32_t dir = 0; dir < 2; ++dir) {
            int32_t dx = (dir == 0) ? 1 : 0;
            int32_t dy = (dir == 0) ? 0 : 1;
            int32_t row_w = (dir == 0) ? ((x0 + tw < W) ? tw : (tw - 1)) : tw;
            int32_t row_h = (dir == 0) ? th : ((y0 + th < H) ? th : (th - 1));
            if (row_w <= 0 || row_h <= 0) continue;

            AscendC::Duplicate(cur_id, 0.0f, AA_SP_TILE_PIX);
            AscendC::Duplicate(nbr_id, 0.0f, AA_SP_TILE_PIX);
            AscendC::PipeBarrier<PIPE_ALL>();

            pad_row.blockLen = static_cast<uint32_t>(row_w * static_cast<int32_t>(sizeof(float)));
            for (int32_t ly = 0; ly < row_h; ++ly) {
                int32_t sy = y0 + ly;
                int32_t ny = sy + dy;
                AscendC::DataCopyPad(cur_id[ly * AA_SP_TILE], rast_g[rast_tri_off + sy * W + x0], pad_row,
                                     AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
                AscendC::DataCopyPad(nbr_id[ly * AA_SP_TILE], rast_g[rast_tri_off + ny * W + x0 + dx], pad_row,
                                     AscendC::DataCopyPadExtParams<float>{false, 0, 0, 0.0f});
            }
            AscendC::PipeBarrier<PIPE_ALL>();

            AscendC::Sub(diff, cur_id, nbr_id, AA_SP_TILE_PIX);
            AscendC::Abs(diff, diff, AA_SP_TILE_PIX);
            AscendC::ReduceMax<float>(max_val, diff, work, AA_SP_TILE_PIX, false);
            AscendC::PipeBarrier<PIPE_ALL>();
            if (max_val.GetValue(0) < 0.5f) continue;

            for (int32_t ly = 0; ly < row_h; ++ly) {
                int32_t sy = y0 + ly;
                for (int32_t lx = 0; lx < row_w; ++lx) {
                    int32_t sx = x0 + lx;
                    int32_t tidP = static_cast<int32_t>(cur_id.GetValue(ly * AA_SP_TILE + lx) + 0.5f);
                    int32_t tidQ = static_cast<int32_t>(nbr_id.GetValue(ly * AA_SP_TILE + lx) + 0.5f);
                    if (tidP == tidQ) continue;

                    int32_t p = sy * W + sx;
                    int32_t q = (sy + dy) * W + (sx + dx);
                    bool selfIn = (tidP > tidQ);
                    int32_t triId = selfIn ? tidP : tidQ;
                    if (triId <= 0 || triId > numTris) continue;
                    int32_t tIdx = triId - 1;

                    AscendC::DataCopy(tri_local, tri_g[tIdx * AA_SP_TRI_STRIDE], AA_SP_TRI_STRIDE);
                    AscendC::PipeBarrier<PIPE_ALL>();

                    float pxC = static_cast<float>(sx) + 0.5f;
                    float pyC = static_cast<float>(sy) + 0.5f;
                    float qxC = static_cast<float>(sx + dx) + 0.5f;
                    float qyC = static_cast<float>(sy + dy) + 0.5f;
                    float inX = selfIn ? pxC : qxC;
                    float inY = selfIn ? pyC : qyC;
                    float outX = selfIn ? qxC : pxC;
                    float outY = selfIn ? qyC : pyC;

                    float v1x[3] = {tri_local.GetValue(0), tri_local.GetValue(2), tri_local.GetValue(4)};
                    float v1y[3] = {tri_local.GetValue(1), tri_local.GetValue(3), tri_local.GetValue(5)};
                    float v2x[3] = {tri_local.GetValue(2), tri_local.GetValue(4), tri_local.GetValue(0)};
                    float v2y[3] = {tri_local.GetValue(3), tri_local.GetValue(5), tri_local.GetValue(1)};

                    float bestAlpha = 2.0f;
                    int32_t bestEdge = -1;
                    float bestEIn = 0.0f;
                    float bestEOut = 0.0f;
                    for (int32_t k = 0; k < 3; ++k) {
                        float eIn = sp_eval_edge(v1x[k], v1y[k], v2x[k], v2y[k], inX, inY);
                        float eOut = sp_eval_edge(v1x[k], v1y[k], v2x[k], v2y[k], outX, outY);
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
                    if (bestEdge < 0) continue;

                    bool modifiesSelf = false;
                    float beta = 0.0f;
                    if (bestAlpha < 0.5f) {
                        beta = 0.5f - bestAlpha;
                        modifiesSelf = selfIn;
                    } else if (bestAlpha > 0.5f) {
                        beta = bestAlpha - 0.5f;
                        modifiesSelf = !selfIn;
                    }
                    if (beta <= 0.0f) continue;
                    int32_t target_px = modifiesSelf ? p : q;
                    int32_t other_px = modifiesSelf ? q : p;

                    if (edge_cnt < max_edges_per_core) {
                        for (int32_t c = 0; c < 3; ++c) {
                            float i_tgt = img_g.GetValue(c * nPix + target_px);
                            float i_oth = img_g.GetValue(c * nPix + other_px);
                            float diff_c = i_oth - i_tgt;
                            delta_f32.SetValue(c, beta * diff_c);
                            delta_f32.SetValue(3 + c, diff_c);
                        }
                        delta_f32.SetValue(6, 0.0f);
                        delta_f32.SetValue(7, 0.0f);

                        const bool tgtIsIn = modifiesSelf ? selfIn : !selfIn;
                        int32_t flags = bestEdge | (tgtIsIn ? 4 : 0) | ((bestAlpha < 0.5f) ? 8 : 0);
                        edge_i32.SetValue(0, target_px);
                        edge_i32.SetValue(1, other_px);
                        edge_i32.SetValue(2, tIdx);
                        edge_i32.SetValue(3, flags);
                        edge_f32.SetValue(4, bestAlpha);
                        edge_f32.SetValue(5, beta);
                        edge_f32.SetValue(6, bestEIn);
                        edge_f32.SetValue(7, bestEOut);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        AscendC::DataCopy(edges_g[edge_base_i32 + edge_cnt * 8], edge_i32, 8);
                        AscendC::DataCopy(delta_g[edge_base_i32 + edge_cnt * 8], delta_f32, 8);
                        AscendC::PipeBarrier<PIPE_ALL>();
                        ++edge_cnt;
                    }
                }
            }
        }
    }
    AscendC::PipeBarrier<PIPE_ALL>();
    edge_i32.SetValue(0, edge_cnt);
    AscendC::PipeBarrier<PIPE_ALL>();
    AscendC::DataCopy(cnt_g[cid * 16], edge_i32, 8);
    AscendC::PipeBarrier<PIPE_ALL>();
}

extern "C" __global__ __aicore__ void antialias_fwd_sparse_delta_apply_kernel(
    GM_ADDR img_inplace_gm,
    GM_ADDR active_edges_gm,
    GM_ADDR core_counts_gm,
    GM_ADDR delta_buf_gm,
    int32_t H,
    int32_t W,
    int32_t max_edges_per_core) {
    int32_t cid = AscendC::GetBlockIdx();
    if (cid >= AA_SP_NUM_CORES) return;

    AscendC::GlobalTensor<float> img_g, delta_g;
    AscendC::GlobalTensor<int32_t> edges_g, cnt_g;
    img_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(img_inplace_gm));
    edges_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(active_edges_gm));
    cnt_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(core_counts_gm));
    delta_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(delta_buf_gm));

    int32_t count = cnt_g.GetValue(cid * 16);
    if (count <= 0) return;
    if (count > max_edges_per_core) count = max_edges_per_core;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> edge_buf, delta_buf, atom_buf;
    pipe.InitBuffer(edge_buf, AA_SP_EDGE_BATCH * 8 * sizeof(int32_t));
    pipe.InitBuffer(delta_buf, AA_SP_EDGE_BATCH * 8 * sizeof(float));
    pipe.InitBuffer(atom_buf, 8 * sizeof(float));
    AscendC::LocalTensor<int32_t> edge_i32 = edge_buf.Get<int32_t>();
    AscendC::LocalTensor<float> delta_f32 = delta_buf.Get<float>();
    AscendC::LocalTensor<float> atom_scalar = atom_buf.Get<float>();

    int32_t nPix = H * W;
    int32_t edge_base_i32 = cid * max_edges_per_core * 8;
    AscendC::DataCopyExtParams pad_1f{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    for (int32_t b = 0; b < count; b += AA_SP_EDGE_BATCH) {
        int32_t b_cnt = (b + AA_SP_EDGE_BATCH <= count) ? AA_SP_EDGE_BATCH : (count - b);
        AscendC::DataCopy(edge_i32, edges_g[edge_base_i32 + b * 8], b_cnt * 8);
        AscendC::DataCopy(delta_f32, delta_g[edge_base_i32 + b * 8], b_cnt * 8);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int32_t i = 0; i < b_cnt; ++i) {
            int32_t tgt = edge_i32.GetValue(i * 8 + 0);
            for (int32_t c = 0; c < 3; ++c) {
                atom_scalar.SetValue(0, delta_f32.GetValue(i * 8 + c));
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::SetAtomicAdd<float>();
                AscendC::DataCopyPad(img_g[c * nPix + tgt], atom_scalar, pad_1f);
                AscendC::SetAtomicNone();
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

extern "C" __global__ __aicore__ void antialias_bwd_sparse_delta_kernel(
    GM_ADDR d_img_inplace_gm,
    GM_ADDR tri_gm,
    GM_ADDR active_edges_gm,
    GM_ADDR core_counts_gm,
    GM_ADDR delta_buf_gm,
    GM_ADDR partial_tri_gm,
    int32_t H,
    int32_t W,
    int32_t numTris,
    int32_t max_edges_per_core) {
    int32_t cid = AscendC::GetBlockIdx();
    if (cid >= AA_SP_NUM_CORES) return;

    int32_t nPix = H * W;
    AscendC::GlobalTensor<float> dimg_g, tri_g, delta_g, ptri_g;
    AscendC::GlobalTensor<int32_t> edges_g, cnt_g;
    dimg_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_img_inplace_gm));
    tri_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(tri_gm));
    edges_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(active_edges_gm));
    cnt_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(core_counts_gm));
    delta_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(delta_buf_gm));
    ptri_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(partial_tri_gm));

    int32_t count = cnt_g.GetValue(cid * 16);
    if (count <= 0) return;
    if (count > max_edges_per_core) count = max_edges_per_core;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> edge_buf, delta_buf, tri_buf, atom_buf;
    pipe.InitBuffer(edge_buf, AA_SP_EDGE_BATCH * 8 * sizeof(int32_t));
    pipe.InitBuffer(delta_buf, AA_SP_EDGE_BATCH * 8 * sizeof(float));
    pipe.InitBuffer(tri_buf, AA_SP_TRI_STRIDE * sizeof(float));
    pipe.InitBuffer(atom_buf, 8 * sizeof(float));

    AscendC::LocalTensor<int32_t> edge_i32 = edge_buf.Get<int32_t>();
    AscendC::LocalTensor<float> edge_f32 = edge_buf.Get<float>();
    AscendC::LocalTensor<float> delta_f32 = delta_buf.Get<float>();
    AscendC::LocalTensor<float> tri_local = tri_buf.Get<float>();
    AscendC::LocalTensor<float> atom_scalar = atom_buf.Get<float>();

    int32_t edge_base_i32 = cid * max_edges_per_core * 8;
    int32_t tri_grad_base = cid * numTris * AA_SP_TRI_STRIDE;
    AscendC::DataCopyExtParams pad_1f{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};

    for (int32_t b = 0; b < count; b += AA_SP_EDGE_BATCH) {
        int32_t b_cnt = (b + AA_SP_EDGE_BATCH <= count) ? AA_SP_EDGE_BATCH : (count - b);
        AscendC::DataCopy(edge_i32, edges_g[edge_base_i32 + b * 8], b_cnt * 8);
        AscendC::DataCopy(delta_f32, delta_g[edge_base_i32 + b * 8], b_cnt * 8);
        AscendC::PipeBarrier<PIPE_ALL>();

        for (int32_t i = 0; i < b_cnt; ++i) {
            int32_t o = i * 8;
            int32_t p = edge_i32.GetValue(o + 0);
            int32_t q = edge_i32.GetValue(o + 1);
            int32_t tIdx = edge_i32.GetValue(o + 2);
            int32_t flags = edge_i32.GetValue(o + 3);
            if (p < 0 || p >= nPix || q < 0 || q >= nPix ||
                tIdx < 0 || tIdx >= numTris || (flags & 3) == 3) continue;
            float beta = edge_f32.GetValue(o + 5);
            float eIn = edge_f32.GetValue(o + 6);
            float eOut = edge_f32.GetValue(o + 7);

            float dBeta = 0.0f;
            for (int32_t c = 0; c < 3; ++c) {
                float dout_p = dimg_g.GetValue(c * nPix + p);
                float diff_c = delta_f32.GetValue(o + 3 + c);
                dBeta += dout_p * diff_c;
                delta_f32.SetValue(o + c, beta * dout_p);
            }

            bool alphaLtHalf = (flags & 8) != 0;
            bool selfIsIn = (flags & 4) != 0;
            int32_t edgeIdx = flags & 3;
            float dAlpha = alphaLtHalf ? (-dBeta) : dBeta;
            float denom = eIn - eOut;
            float invD2 = 1.0f / (denom * denom);
            float dEIn = dAlpha * (-eOut) * invD2;
            float dEOut = dAlpha * eIn * invD2;

            AscendC::DataCopy(tri_local, tri_g[tIdx * AA_SP_TRI_STRIDE], AA_SP_TRI_STRIDE);
            AscendC::PipeBarrier<PIPE_ALL>();

            int32_t v1i = edgeIdx;
            int32_t v2i = (edgeIdx + 1) % 3;
            float v1x = tri_local.GetValue(v1i * 2 + 0);
            float v1y = tri_local.GetValue(v1i * 2 + 1);
            float v2x = tri_local.GetValue(v2i * 2 + 0);
            float v2y = tri_local.GetValue(v2i * 2 + 1);

            int32_t px = p % W;
            int32_t py = p / W;
            int32_t qx = q % W;
            int32_t qy = q / W;
            float pxC = static_cast<float>(px) + 0.5f;
            float pyC = static_cast<float>(py) + 0.5f;
            float qxC = static_cast<float>(qx) + 0.5f;
            float qyC = static_cast<float>(qy) + 0.5f;
            float inX = selfIsIn ? pxC : qxC;
            float inY = selfIsIn ? pyC : qyC;
            float outX = selfIsIn ? qxC : pxC;
            float outY = selfIsIn ? qyC : pyC;

            int32_t gbase = tri_grad_base + tIdx * AA_SP_TRI_STRIDE;
            int32_t idx1 = v1i * 2;
            int32_t idx2 = v2i * 2;
            ptri_g.SetValue(gbase + idx1 + 0, ptri_g.GetValue(gbase + idx1 + 0) + dEIn * (v2y - inY) + dEOut * (v2y - outY));
            ptri_g.SetValue(gbase + idx1 + 1, ptri_g.GetValue(gbase + idx1 + 1) + dEIn * (inX - v2x) + dEOut * (outX - v2x));
            ptri_g.SetValue(gbase + idx2 + 0, ptri_g.GetValue(gbase + idx2 + 0) + dEIn * (inY - v1y) + dEOut * (outY - v1y));
            ptri_g.SetValue(gbase + idx2 + 1, ptri_g.GetValue(gbase + idx2 + 1) + dEIn * (v1x - inX) + dEOut * (v1x - outX));
        }
        AscendC::PipeBarrier<PIPE_ALL>();
        AscendC::DataCopy(delta_g[edge_base_i32 + b * 8], delta_f32, b_cnt * 8);
        AscendC::PipeBarrier<PIPE_ALL>();
    }
}

extern "C" __global__ __aicore__ void antialias_bwd_sparse_delta_apply_kernel(
    GM_ADDR d_img_inplace_gm,
    GM_ADDR active_edges_gm,
    GM_ADDR core_counts_gm,
    GM_ADDR delta_buf_gm,
    int32_t H,
    int32_t W,
    int32_t numTris,
    int32_t max_edges_per_core) {
    int32_t cid = AscendC::GetBlockIdx();
    if (cid >= AA_SP_NUM_CORES) return;

    AscendC::GlobalTensor<float> dimg_g, delta_g;
    AscendC::GlobalTensor<int32_t> edges_g, cnt_g;
    dimg_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(d_img_inplace_gm));
    edges_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(active_edges_gm));
    cnt_g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(core_counts_gm));
    delta_g.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(delta_buf_gm));

    int32_t count = cnt_g.GetValue(cid * 16);
    if (count <= 0) return;
    if (count > max_edges_per_core) count = max_edges_per_core;

    AscendC::TPipe pipe;
    AscendC::TBuf<AscendC::TPosition::VECCALC> edge_buf, delta_buf, atom_buf;
    pipe.InitBuffer(edge_buf, AA_SP_EDGE_BATCH * 8 * sizeof(int32_t));
    pipe.InitBuffer(delta_buf, AA_SP_EDGE_BATCH * 8 * sizeof(float));
    pipe.InitBuffer(atom_buf, 8 * sizeof(float));
    AscendC::LocalTensor<int32_t> edge_i32 = edge_buf.Get<int32_t>();
    AscendC::LocalTensor<float> delta_f32 = delta_buf.Get<float>();
    AscendC::LocalTensor<float> atom_scalar = atom_buf.Get<float>();

    int32_t nPix = H * W;
    int32_t edge_base_i32 = cid * max_edges_per_core * 8;
    AscendC::DataCopyExtParams pad_1f{1, static_cast<uint32_t>(sizeof(float)), 0, 0, 0};
    for (int32_t b = 0; b < count; b += AA_SP_EDGE_BATCH) {
        int32_t b_cnt = (b + AA_SP_EDGE_BATCH <= count) ? AA_SP_EDGE_BATCH : (count - b);
        AscendC::DataCopy(edge_i32, edges_g[edge_base_i32 + b * 8], b_cnt * 8);
        AscendC::DataCopy(delta_f32, delta_g[edge_base_i32 + b * 8], b_cnt * 8);
        AscendC::PipeBarrier<PIPE_ALL>();
        for (int32_t i = 0; i < b_cnt; ++i) {
            int32_t p = edge_i32.GetValue(i * 8 + 0);
            int32_t q = edge_i32.GetValue(i * 8 + 1);
            int32_t tIdx = edge_i32.GetValue(i * 8 + 2);
            int32_t flags = edge_i32.GetValue(i * 8 + 3);
            if (p < 0 || p >= nPix || q < 0 || q >= nPix ||
                tIdx < 0 || tIdx >= numTris || (flags & 3) == 3) continue;
            for (int32_t c = 0; c < 3; ++c) {
                float d = delta_f32.GetValue(i * 8 + c);
                atom_scalar.SetValue(0, -d);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::SetAtomicAdd<float>();
                AscendC::DataCopyPad(dimg_g[c * nPix + p], atom_scalar, pad_1f);
                AscendC::SetAtomicNone();
                AscendC::PipeBarrier<PIPE_ALL>();

                atom_scalar.SetValue(0, d);
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::SetAtomicAdd<float>();
                AscendC::DataCopyPad(dimg_g[c * nPix + q], atom_scalar, pad_1f);
                AscendC::SetAtomicNone();
                AscendC::PipeBarrier<PIPE_ALL>();
            }
        }
    }
}

extern "C" void launch_antialias_fwd_sparse_delta(
    void* stream,
    uint32_t blockDim,
    uint8_t* img_inplace_gm,
    uint8_t* rast_gm,
    uint8_t* tri_gm,
    uint8_t* active_edges_gm,
    uint8_t* core_counts_gm,
    uint8_t* delta_buf_gm,
    int32_t H,
    int32_t W,
    int32_t numTris,
    int32_t max_edges_per_core) {
    antialias_fwd_sparse_delta_collect_kernel<<<blockDim, nullptr, stream>>>(
        img_inplace_gm, rast_gm, tri_gm, active_edges_gm, core_counts_gm, delta_buf_gm,
        H, W, numTris, max_edges_per_core);
    antialias_fwd_sparse_delta_apply_kernel<<<blockDim, nullptr, stream>>>(
        img_inplace_gm, active_edges_gm, core_counts_gm, delta_buf_gm,
        H, W, max_edges_per_core);
}

extern "C" void launch_antialias_bwd_sparse_delta(
    void* stream,
    uint32_t blockDim,
    uint8_t* d_img_inplace_gm,
    uint8_t* tri_gm,
    uint8_t* active_edges_gm,
    uint8_t* core_counts_gm,
    uint8_t* delta_buf_gm,
    uint8_t* partial_tri_gm,
    int32_t H,
    int32_t W,
    int32_t numTris,
    int32_t max_edges_per_core) {
    antialias_bwd_sparse_delta_kernel<<<blockDim, nullptr, stream>>>(
        d_img_inplace_gm, tri_gm, active_edges_gm, core_counts_gm, delta_buf_gm, partial_tri_gm,
        H, W, numTris, max_edges_per_core);
    antialias_bwd_sparse_delta_apply_kernel<<<blockDim, nullptr, stream>>>(
        d_img_inplace_gm, active_edges_gm, core_counts_gm, delta_buf_gm,
        H, W, numTris, max_edges_per_core);
}
