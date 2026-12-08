// Offline CPU FP64 reference oracle & gradcheck for rasterize_backward, antialias_simd, and opt_pos.
// Compiles cleanly on any Linux host without CANN/NPU (g++ -O2 -std=c++17 cpu_oracle_test.cpp -o cpu_oracle_test).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

struct Vec4 {
    double x, y, z, w;
};
struct Tri3 {
    int a, b, c;
};
struct TriScreen {
    double ax, ay, bx, by, cx, cy, invArea, qa, qb, qc, za, zb, zc;
    bool top0, top1, top2;
};

static bool is_top_edge(double ax, double ay, double bx, double by) {
    double dx = bx - ax, dy = by - ay;
    return (dy > 0.0) || ((dy == 0.0) && (dx < 0.0));
}

static std::vector<TriScreen> build_screen_tris(
    const std::vector<Vec4>& verts, const std::vector<Tri3>& tris, uint32_t H, uint32_t W) {
    std::vector<TriScreen> out(tris.size());
    for (size_t i = 0; i < tris.size(); ++i) {
        const Vec4 &va = verts[tris[i].a], &vb = verts[tris[i].b], &vc = verts[tris[i].c];
        double ax = (va.x / va.w + 1.0) * (W * 0.5);
        double ay = (va.y / va.w + 1.0) * (H * 0.5);
        double bx = (vb.x / vb.w + 1.0) * (W * 0.5);
        double by = (vb.y / vb.w + 1.0) * (H * 0.5);
        double cx = (vc.x / vc.w + 1.0) * (W * 0.5);
        double cy = (vc.y / vc.w + 1.0) * (H * 0.5);
        double area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
        out[i] = {
            ax, ay, bx, by, cx, cy, 1.0 / area, 1.0 / va.w, 1.0 / vb.w, 1.0 / vc.w,
            va.z / va.w, vb.z / vb.w, vc.z / vc.w,
            is_top_edge(bx, by, cx, cy), is_top_edge(cx, cy, ax, ay), is_top_edge(ax, ay, bx, by)
        };
    }
    return out;
}

static void rasterize_fp64(
    const std::vector<TriScreen>& tris, uint32_t H, uint32_t W, std::vector<double>& rastSoA) {
    size_t n = static_cast<size_t>(H) * W;
    rastSoA.assign(4 * n, 0.0);
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            double gx = x + 0.5, gy = y + 0.5;
            double bestZ = 2.0, bestU = 0.0, bestV = 0.0, bestId = 0.0;
            for (size_t t = 0; t < tris.size(); ++t) {
                const auto& tr = tris[t];
                double e0 = (tr.cx - tr.bx) * (gy - tr.by) - (tr.cy - tr.by) * (gx - tr.bx);
                double e1 = (tr.ax - tr.cx) * (gy - tr.cy) - (tr.ay - tr.cy) * (gx - tr.cx);
                double e2 = (tr.bx - tr.ax) * (gy - tr.ay) - (tr.by - tr.ay) * (gx - tr.ax);
                bool in0 = (e0 > 0.0) || ((e0 == 0.0) && tr.top0);
                bool in1 = (e1 > 0.0) || ((e1 == 0.0) && tr.top1);
                bool in2 = (e2 > 0.0) || ((e2 == 0.0) && tr.top2);
                if (in0 && in1 && in2) {
                    double b0 = e0 * tr.invArea, b1 = e1 * tr.invArea, b2 = e2 * tr.invArea;
                    double zz = b0 * tr.za + b1 * tr.zb + b2 * tr.zc;
                    if (zz >= -1.0 - 1e-7 && zz <= 1.0 + 1e-7 && zz < bestZ) {
                        double w0 = b0 * tr.qa, w1 = b1 * tr.qb, w2 = b2 * tr.qc;
                        double wsum = w0 + w1 + w2;
                        bestZ = zz;
                        bestU = w0 / wsum;
                        bestV = w1 / wsum;
                        bestId = static_cast<double>(t + 1);
                    }
                }
            }
            if (bestId == 0.0) bestZ = 0.0;
            size_t p = static_cast<size_t>(y) * W + x;
            rastSoA[0 * n + p] = bestU;
            rastSoA[1 * n + p] = bestV;
            rastSoA[2 * n + p] = bestZ;
            rastSoA[3 * n + p] = bestId;
        }
    }
}

static void interpolate_fwd_fp64(
    const std::vector<double>& rastSoA,
    const std::vector<double>& triAttr,
    uint32_t H,
    uint32_t W,
    uint32_t numTris,
    std::vector<double>& imgSoA) {
    size_t n = static_cast<size_t>(H) * W;
    imgSoA.assign(3 * n, 0.0);
    for (size_t p = 0; p < n; ++p) {
        int tid = static_cast<int>(std::lround(rastSoA[3 * n + p]));
        if (tid >= 1 && tid <= static_cast<int>(numTris)) {
            double u = rastSoA[0 * n + p], v = rastSoA[1 * n + p], w2 = 1.0 - u - v;
            size_t base = static_cast<size_t>(tid - 1) * 9;
            for (int c = 0; c < 3; ++c) {
                imgSoA[c * n + p] = u * triAttr[base + c] + v * triAttr[base + 3 + c] + w2 * triAttr[base + 6 + c];
            }
        }
    }
}

struct EdgeHit64 {
    bool valid = false;
    int triIdx = -1;
    int edgeIdx = -1;
    bool selfIsIn = false;
    double alpha = 0.0, beta = 0.0, eIn = 0.0, eOut = 0.0;
    bool modifiesSelf = false, modifiesNbr = false;
};

static double eval_edge_64(double v1x, double v1y, double v2x, double v2y, double px, double py) {
    return (v2x - v1x) * (py - v1y) - (v2y - v1y) * (px - v1x);
}

static EdgeHit64 eval_pair_64(
    const std::vector<TriScreen>& tris,
    int idSelf, double zSelf, double sx, double sy,
    int idNbr, double zNbr, double nx, double ny) {
    EdgeHit64 h;
    if (idSelf == idNbr) return h;
    int fgId = 0;
    bool selfIn = false;
    if (idSelf > 0 && idNbr == 0) { fgId = idSelf; selfIn = true; }
    else if (idNbr > 0 && idSelf == 0) { fgId = idNbr; selfIn = false; }
    else if (idSelf > 0 && idNbr > 0) {
        if (zSelf <= zNbr) { fgId = idSelf; selfIn = true; }
        else { fgId = idNbr; selfIn = false; }
    }
    if (fgId <= 0 || static_cast<size_t>(fgId) > tris.size()) return h;
    int tIdx = fgId - 1;
    const auto& tr = tris[tIdx];
    double inX = selfIn ? sx : nx, inY = selfIn ? sy : ny;
    double outX = selfIn ? nx : sx, outY = selfIn ? ny : sy;
    double v1x[3] = {tr.bx, tr.cx, tr.ax}, v1y[3] = {tr.by, tr.cy, tr.ay};
    double v2x[3] = {tr.cx, tr.ax, tr.bx}, v2y[3] = {tr.cy, tr.ay, tr.by};
    int bestEdge = -1;
    double bestAlpha = 2.0, bestEIn = 0.0, bestEOut = 0.0;
    for (int k = 0; k < 3; ++k) {
        double eIn = eval_edge_64(v1x[k], v1y[k], v2x[k], v2y[k], inX, inY);
        double eOut = eval_edge_64(v1x[k], v1y[k], v2x[k], v2y[k], outX, outY);
        if (eIn >= 0.0 && eOut < 0.0) {
            double denom = eIn - eOut;
            if (denom > 1e-12) {
                double a = eIn / denom;
                if (a >= 0.0 && a <= 1.0 && a < bestAlpha) {
                    bestAlpha = a; bestEdge = k; bestEIn = eIn; bestEOut = eOut;
                }
            }
        }
    }
    if (bestEdge < 0) return h;
    h.valid = true; h.triIdx = tIdx; h.edgeIdx = bestEdge; h.selfIsIn = selfIn;
    h.alpha = bestAlpha; h.eIn = bestEIn; h.eOut = bestEOut;
    if (bestAlpha < 0.5) {
        h.beta = 0.5 - bestAlpha; h.modifiesSelf = selfIn; h.modifiesNbr = !selfIn;
    } else if (bestAlpha > 0.5) {
        h.beta = bestAlpha - 0.5; h.modifiesSelf = !selfIn; h.modifiesNbr = selfIn;
    }
    return h;
}

static void antialias_fwd_fp64(
    const std::vector<double>& imgSoA,
    const std::vector<double>& rastSoA,
    const std::vector<TriScreen>& tris,
    uint32_t H, uint32_t W,
    std::vector<double>& outImg) {
    size_t n = static_cast<size_t>(H) * W;
    outImg = imgSoA;
    const int dx[4] = {-1, 1, 0, 0};
    const int dy[4] = {0, 0, -1, 1};
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            size_t p = static_cast<size_t>(y) * W + x;
            int idSelf = static_cast<int>(std::lround(rastSoA[3 * n + p]));
            double zSelf = rastSoA[2 * n + p];
            double sx = x + 0.5, sy = y + 0.5;
            for (int d = 0; d < 4; ++d) {
                int nx = static_cast<int>(x) + dx[d];
                int ny = static_cast<int>(y) + dy[d];
                if (nx < 0 || nx >= static_cast<int>(W) || ny < 0 || ny >= static_cast<int>(H)) continue;
                size_t q = static_cast<size_t>(ny) * W + nx;
                int idNbr = static_cast<int>(std::lround(rastSoA[3 * n + q]));
                if (idNbr == idSelf) continue;
                EdgeHit64 h = eval_pair_64(tris, idSelf, zSelf, sx, sy, idNbr, rastSoA[2 * n + q], nx + 0.5, ny + 0.5);
                if (h.valid && h.modifiesSelf) {
                    for (int c = 0; c < 3; ++c) {
                        outImg[c * n + p] += h.beta * (imgSoA[c * n + q] - imgSoA[c * n + p]);
                    }
                }
            }
        }
    }
}

static void antialias_bwd_fp64(
    const std::vector<double>& dOutImg,
    const std::vector<double>& imgSoA,
    const std::vector<double>& rastSoA,
    const std::vector<TriScreen>& tris,
    uint32_t H, uint32_t W,
    std::vector<double>& dImg,
    std::vector<std::array<double, 9>>& dTriScreen) {
    size_t n = static_cast<size_t>(H) * W;
    dImg = dOutImg;
    dTriScreen.assign(tris.size(), {0, 0, 0, 0, 0, 0, 0, 0, 0});
    const int dx[4] = {-1, 1, 0, 0};
    const int dy[4] = {0, 0, -1, 1};
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            size_t p = static_cast<size_t>(y) * W + x;
            int idSelf = static_cast<int>(std::lround(rastSoA[3 * n + p]));
            double zSelf = rastSoA[2 * n + p];
            double sx = x + 0.5, sy = y + 0.5;
            for (int d = 0; d < 4; ++d) {
                int nx = static_cast<int>(x) + dx[d];
                int ny = static_cast<int>(y) + dy[d];
                if (nx < 0 || nx >= static_cast<int>(W) || ny < 0 || ny >= static_cast<int>(H)) continue;
                size_t q = static_cast<size_t>(ny) * W + nx;
                int idNbr = static_cast<int>(std::lround(rastSoA[3 * n + q]));
                if (idNbr == idSelf) continue;
                EdgeHit64 h = eval_pair_64(tris, idSelf, zSelf, sx, sy, idNbr, rastSoA[2 * n + q], nx + 0.5, ny + 0.5);
                if (!h.valid) continue;
                if (h.modifiesSelf) {
                    double dBeta = 0.0;
                    for (int c = 0; c < 3; ++c) {
                        dImg[c * n + p] -= h.beta * dOutImg[c * n + p];
                        dBeta += dOutImg[c * n + p] * (imgSoA[c * n + q] - imgSoA[c * n + p]);
                    }
                    double dAlpha = (h.alpha < 0.5) ? (-dBeta) : dBeta;
                    double denom = h.eIn - h.eOut;
                    double invD2 = 1.0 / (denom * denom);
                    double dEIn = dAlpha * (-h.eOut) * invD2;
                    double dEOut = dAlpha * (h.eIn) * invD2;
                    double inX = h.selfIsIn ? sx : (nx + 0.5), inY = h.selfIsIn ? sy : (ny + 0.5);
                    double outX = h.selfIsIn ? (nx + 0.5) : sx, outY = h.selfIsIn ? (ny + 0.5) : sy;
                    const auto& tr = tris[h.triIdx];
                    int idx1 = (h.edgeIdx == 0) ? 2 : ((h.edgeIdx == 1) ? 4 : 0);
                    int idx2 = (h.edgeIdx == 0) ? 4 : ((h.edgeIdx == 1) ? 0 : 2);
                    double v1x = (h.edgeIdx == 0) ? tr.bx : ((h.edgeIdx == 1) ? tr.cx : tr.ax);
                    double v1y = (h.edgeIdx == 0) ? tr.by : ((h.edgeIdx == 1) ? tr.cy : tr.ay);
                    double v2x = (h.edgeIdx == 0) ? tr.cx : ((h.edgeIdx == 1) ? tr.ax : tr.bx);
                    double v2y = (h.edgeIdx == 0) ? tr.cy : ((h.edgeIdx == 1) ? tr.ay : tr.by);
                    dTriScreen[h.triIdx][idx1 + 0] += dEIn * (v2y - inY) + dEOut * (v2y - outY);
                    dTriScreen[h.triIdx][idx1 + 1] += dEIn * (inX - v2x) + dEOut * (outX - v2x);
                    dTriScreen[h.triIdx][idx2 + 0] += dEIn * (inY - v1y) + dEOut * (outY - v1y);
                    dTriScreen[h.triIdx][idx2 + 1] += dEIn * (v1x - inX) + dEOut * (v1x - outX);
                } else if (h.modifiesNbr) {
                    for (int c = 0; c < 3; ++c) {
                        dImg[c * n + p] += h.beta * dOutImg[c * n + q];
                    }
                }
            }
        }
    }
}

static void rasterize_bwd_fp64(
    const std::vector<TriScreen>& tris,
    const std::vector<double>& rastSoA,
    const std::vector<double>& dRastSoA,
    uint32_t H, uint32_t W,
    std::vector<std::array<double, 9>>& dTriScreen) {
    size_t n = static_cast<size_t>(H) * W;
    dTriScreen.assign(tris.size(), {0, 0, 0, 0, 0, 0, 0, 0, 0});
    for (uint32_t y = 0; y < H; ++y) {
        for (uint32_t x = 0; x < W; ++x) {
            size_t p = static_cast<size_t>(y) * W + x;
            int tid = static_cast<int>(std::lround(rastSoA[3 * n + p]));
            if (tid < 1 || static_cast<size_t>(tid) > tris.size()) continue;
            const auto& tr = tris[tid - 1];
            double gx = x + 0.5, gy = y + 0.5;
            double b0 = ((tr.cx - tr.bx) * (gy - tr.by) - (tr.cy - tr.by) * (gx - tr.bx)) * tr.invArea;
            double b1 = ((tr.ax - tr.cx) * (gy - tr.cy) - (tr.ay - tr.cy) * (gx - tr.cx)) * tr.invArea;
            double b2 = ((tr.bx - tr.ax) * (gy - tr.ay) - (tr.by - tr.ay) * (gx - tr.ax)) * tr.invArea;
            double wsum = b0 * tr.qa + b1 * tr.qb + b2 * tr.qc;
            double u = rastSoA[0 * n + p], v = rastSoA[1 * n + p];
            double mDU = dRastSoA[0 * n + p], mDV = dRastSoA[1 * n + p];
            double dw2 = -(u * mDU + v * mDV) / wsum;
            double dw0 = mDU / wsum + dw2;
            double dw1 = mDV / wsum + dw2;
            auto& g = dTriScreen[tid - 1];
            g[6] += dw0 * b0;
            g[7] += dw1 * b1;
            g[8] += dw2 * b2;
            double db0 = dw0 * tr.qa, db1 = dw1 * tr.qb, db2 = dw2 * tr.qc;
            double dotBE = b0 * db0 + b1 * db1 + b2 * db2;
            double de0 = (db0 - dotBE) * tr.invArea;
            double de1 = (db1 - dotBE) * tr.invArea;
            double de2 = (db2 - dotBE) * tr.invArea;
            g[0] += de1 * (gy - tr.cy) + de2 * (tr.by - gy);
            g[1] += de1 * (tr.cx - gx) + de2 * (gx - tr.bx);
            g[2] += de2 * (gy - tr.ay) + de0 * (tr.cy - gy);
            g[3] += de2 * (tr.ax - gx) + de0 * (gx - tr.cx);
            g[4] += de0 * (gy - tr.by) + de1 * (tr.ay - gy);
            g[5] += de0 * (tr.bx - gx) + de1 * (gx - tr.ax);
        }
    }
}

static std::vector<Vec4> screen_grad_to_clip_grad(
    const std::vector<Vec4>& verts,
    const std::vector<Tri3>& tris,
    const std::vector<std::array<double, 9>>& dTriScreen,
    uint32_t H, uint32_t W) {
    std::vector<Vec4> gVerts(verts.size(), {0, 0, 0, 0});
    for (size_t t = 0; t < tris.size(); ++t) {
        int idxs[3] = {tris[t].a, tris[t].b, tris[t].c};
        for (int k = 0; k < 3; ++k) {
            int vi = idxs[k];
            const Vec4& v = verts[vi];
            double gsx = dTriScreen[t][2 * k + 0];
            double gsy = dTriScreen[t][2 * k + 1];
            double gq = dTriScreen[t][6 + k];
            double invW = 1.0 / v.w;
            double invW2 = invW * invW;
            gVerts[vi].x += gsx * (W * 0.5) * invW;
            gVerts[vi].y += gsy * (H * 0.5) * invW;
            gVerts[vi].w += -gsx * (W * 0.5 * v.x) * invW2 - gsy * (H * 0.5 * v.y) * invW2 - gq * invW2;
        }
    }
    return gVerts;
}

static double eval_full_loss(
    const std::vector<Vec4>& verts,
    const std::vector<Tri3>& tris,
    const std::vector<double>& triAttr,
    const std::vector<double>& targetImg,
    uint32_t H, uint32_t W,
    bool useAA) {
    auto sTris = build_screen_tris(verts, tris, H, W);
    std::vector<double> rast, img, outImg;
    rasterize_fp64(sTris, H, W, rast);
    interpolate_fwd_fp64(rast, triAttr, H, W, static_cast<uint32_t>(tris.size()), img);
    if (useAA) antialias_fwd_fp64(img, rast, sTris, H, W, outImg);
    else outImg = img;
    double sumSq = 0.0;
    for (size_t i = 0; i < outImg.size(); ++i) {
        double d = outImg[i] - targetImg[i];
        sumSq += d * d;
    }
    return sumSq / static_cast<double>(outImg.size());
}

static double run_full_fwd_bwd(
    const std::vector<Vec4>& verts,
    const std::vector<Tri3>& tris,
    const std::vector<double>& triAttr,
    const std::vector<double>& targetImg,
    uint32_t H, uint32_t W,
    bool useAA,
    std::vector<Vec4>& gVerts) {
    size_t n = static_cast<size_t>(H) * W;
    auto sTris = build_screen_tris(verts, tris, H, W);
    std::vector<double> rast, img, outImg;
    rasterize_fp64(sTris, H, W, rast);
    interpolate_fwd_fp64(rast, triAttr, H, W, static_cast<uint32_t>(tris.size()), img);
    if (useAA) antialias_fwd_fp64(img, rast, sTris, H, W, outImg);
    else outImg = img;

    double sumSq = 0.0;
    std::vector<double> dOut(3 * n, 0.0);
    double gScale = 2.0 / static_cast<double>(3 * n);
    for (size_t i = 0; i < 3 * n; ++i) {
        double d = outImg[i] - targetImg[i];
        sumSq += d * d;
        dOut[i] = gScale * d;
    }

    std::vector<double> dImg;
    std::vector<std::array<double, 9>> dTriAA(tris.size(), {0, 0, 0, 0, 0, 0, 0, 0, 0});
    if (useAA) antialias_bwd_fp64(dOut, img, rast, sTris, H, W, dImg, dTriAA);
    else dImg = dOut;

    // dRast (dL/du, dL/dv) from dImg
    std::vector<double> dRast(2 * n, 0.0);
    for (size_t p = 0; p < n; ++p) {
        int tid = static_cast<int>(std::lround(rast[3 * n + p]));
        if (tid >= 1 && tid <= static_cast<int>(tris.size())) {
            size_t base = static_cast<size_t>(tid - 1) * 9;
            double du = 0.0, dv = 0.0;
            for (int c = 0; c < 3; ++c) {
                du += dImg[c * n + p] * (triAttr[base + c] - triAttr[base + 6 + c]);
                dv += dImg[c * n + p] * (triAttr[base + 3 + c] - triAttr[base + 6 + c]);
            }
            dRast[0 * n + p] = du;
            dRast[1 * n + p] = dv;
        }
    }

    std::vector<std::array<double, 9>> dTriRast;
    rasterize_bwd_fp64(sTris, rast, dRast, H, W, dTriRast);

    std::vector<std::array<double, 9>> dTriTotal(tris.size());
    for (size_t t = 0; t < tris.size(); ++t) {
        for (int k = 0; k < 9; ++k) dTriTotal[t][k] = dTriRast[t][k] + dTriAA[t][k];
    }
    gVerts = screen_grad_to_clip_grad(verts, tris, dTriTotal, H, W);
    return sumSq / static_cast<double>(3 * n);
}

int main() {
    uint32_t H = 64, W = 64;
    std::vector<Vec4> tgtVerts = {
        {-0.58, -0.52, 0.1, 1.0},
        {0.62, -0.44, 0.2, 1.15},
        {0.05, 0.64, -0.1, 0.92},
    };
    std::vector<Vec4> curVerts = {
        {-0.43, -0.37, 0.1, 1.05},
        {0.47, -0.56, 0.2, 1.08},
        {-0.08, 0.49, -0.1, 0.96},
    };
    std::vector<Tri3> tris = {{0, 1, 2}};
    std::vector<double> triAttr = {
        0.95, 0.15, 0.10,
        0.10, 0.90, 0.20,
        0.15, 0.20, 0.95,
    };

    // Build target AA image
    auto tgtScreen = build_screen_tris(tgtVerts, tris, H, W);
    std::vector<double> tgtRast, tgtImgRaw, tgtImgAA;
    rasterize_fp64(tgtScreen, H, W, tgtRast);
    interpolate_fwd_fp64(tgtRast, triAttr, H, W, 1, tgtImgRaw);
    antialias_fwd_fp64(tgtImgRaw, tgtRast, tgtScreen, H, W, tgtImgAA);

    // 1) Gradcheck combined dL/dpos (rasterize_bwd + antialias_bwd) vs central FD (eps = 1e-6)
    std::vector<Vec4> gAna;
    run_full_fwd_bwd(curVerts, tris, triAttr, tgtImgAA, H, W, true, gAna);

    const double eps = 1e-6;
    double maxPosErr = 0.0;
    for (size_t vi = 0; vi < curVerts.size(); ++vi) {
        double* ptrs[3] = {&curVerts[vi].x, &curVerts[vi].y, &curVerts[vi].w};
        double ana[3] = {gAna[vi].x, gAna[vi].y, gAna[vi].w};
        for (int c = 0; c < 3; ++c) {
            double orig = *ptrs[c];
            *ptrs[c] = orig + eps;
            double lp = eval_full_loss(curVerts, tris, triAttr, tgtImgAA, H, W, true);
            *ptrs[c] = orig - eps;
            double lm = eval_full_loss(curVerts, tris, triAttr, tgtImgAA, H, W, true);
            *ptrs[c] = orig;
            double fd = (lp - lm) / (2.0 * eps);
            double err = std::abs(ana[c] - fd);
            if (err > maxPosErr) maxPosErr = err;
        }
    }

    // 2) 100-step Adam opt_pos (vertex position convergence in x, y, w with linear LR decay)
    std::vector<Vec4> optVerts = curVerts;
    std::vector<std::array<double, 3>> m(3, {0, 0, 0}), v(3, {0, 0, 0});
    const double lr0 = 0.02, b1 = 0.9, b2 = 0.999, aEps = 1e-8;
    double initLoss = 0.0, finalLoss = 0.0;
    for (int step = 1; step <= 100; ++step) {
        std::vector<Vec4> g;
        double loss = run_full_fwd_bwd(optVerts, tris, triAttr, tgtImgAA, H, W, true, g);
        if (step == 1) initLoss = loss;
        finalLoss = loss;
        double lr = lr0 * (1.0 - 0.85 * static_cast<double>(step - 1) / 99.0);
        double b1c = 1.0 - std::pow(b1, step);
        double b2c = 1.0 - std::pow(b2, step);
        for (size_t vi = 0; vi < 3; ++vi) {
            double gv[3] = {g[vi].x, g[vi].y, g[vi].w};
            double* pv[3] = {&optVerts[vi].x, &optVerts[vi].y, &optVerts[vi].w};
            for (int c = 0; c < 3; ++c) {
                m[vi][c] = b1 * m[vi][c] + (1.0 - b1) * gv[c];
                v[vi][c] = b2 * v[vi][c] + (1.0 - b2) * gv[c] * gv[c];
                *pv[c] -= lr * (m[vi][c] / b1c) / (std::sqrt(v[vi][c] / b2c) + aEps);
            }
        }
    }

    double maxVertDist = 0.0;
    for (size_t vi = 0; vi < 3; ++vi) {
        // Compare NDC x/w, y/w since w was fixed
        double dx = (optVerts[vi].x / optVerts[vi].w) - (tgtVerts[vi].x / tgtVerts[vi].w);
        double dy = (optVerts[vi].y / optVerts[vi].w) - (tgtVerts[vi].y / tgtVerts[vi].w);
        maxVertDist = std::max(maxVertDist, std::hypot(dx, dy));
    }

    bool ok = (maxPosErr < 1e-5) && (finalLoss < initLoss * 0.02) && (maxVertDist < 0.02);

    // 3) Multi-triangle 3D pyramid/octahedron cap (4 front-facing + 4 back-facing = 8 tris with Z-buffer, 64x64)
    auto make_octahedron = [](double tx, double ty, double scale) {
        // 6 vertices in perspective clip-space (z in [-0.4, 0.4], w = 1.0 + 0.25*z)
        double pts[6][3] = {
            {0.0, 0.0, -0.45},   // 0: front apex (closest)
            {0.55, 0.0, 0.0},    // 1: right
            {0.0, 0.55, 0.0},    // 2: top
            {-0.55, 0.0, 0.0},   // 3: left
            {0.0, -0.55, 0.0},   // 4: bottom
            {0.0, 0.0, 0.45},    // 5: back apex (occluded by front faces)
        };
        std::vector<Vec4> v(6);
        for (int i = 0; i < 6; ++i) {
            double x = pts[i][0] * scale + tx;
            double y = pts[i][1] * scale + ty;
            double z = pts[i][2];
            double w = 1.0 + 0.25 * z;
            v[i] = {x * w, y * w, z * w, w};
        }
        return v;
    };
    std::vector<Tri3> octTris = {
        {0, 1, 2}, {0, 2, 3}, {0, 3, 4}, {0, 4, 1},  // 4 front faces (CCW)
        {5, 2, 1}, {5, 3, 2}, {5, 4, 3}, {5, 1, 4},  // 4 back faces (occluded in Z-buffer)
    };
    std::vector<double> octAttr = {
        0.95, 0.20, 0.20,  0.20, 0.90, 0.25,  0.25, 0.30, 0.95,
        0.95, 0.20, 0.20,  0.25, 0.30, 0.95,  0.90, 0.85, 0.15,
        0.95, 0.20, 0.20,  0.90, 0.85, 0.15,  0.15, 0.85, 0.90,
        0.95, 0.20, 0.20,  0.15, 0.85, 0.90,  0.20, 0.90, 0.25,
        0.40, 0.40, 0.40,  0.40, 0.40, 0.40,  0.40, 0.40, 0.40,
        0.40, 0.40, 0.40,  0.40, 0.40, 0.40,  0.40, 0.40, 0.40,
        0.40, 0.40, 0.40,  0.40, 0.40, 0.40,  0.40, 0.40, 0.40,
        0.40, 0.40, 0.40,  0.40, 0.40, 0.40,  0.40, 0.40, 0.40,
    };
    auto octTgtVerts = make_octahedron(0.08, -0.06, 1.05);
    auto octCurVerts = make_octahedron(-0.07, 0.08, 0.88);
    auto octTgtScr = build_screen_tris(octTgtVerts, octTris, H, W);
    std::vector<double> octTgtRast, octTgtRaw, octTgtAA;
    rasterize_fp64(octTgtScr, H, W, octTgtRast);
    interpolate_fwd_fp64(octTgtRast, octAttr, H, W, 8, octTgtRaw);
    antialias_fwd_fp64(octTgtRaw, octTgtRast, octTgtScr, H, W, octTgtAA);

    std::vector<std::array<double, 2>> mOct(6, {0, 0}), vOct(6, {0, 0});
    double octInitLoss = 0.0, octFinalLoss = 0.0;
    for (int step = 1; step <= 80; ++step) {
        std::vector<Vec4> g;
        double loss = run_full_fwd_bwd(octCurVerts, octTris, octAttr, octTgtAA, H, W, true, g);
        if (step == 1) octInitLoss = loss;
        octFinalLoss = loss;
        double lr = 0.02 * (1.0 - 0.80 * static_cast<double>(step - 1) / 79.0);
        double b1c = 1.0 - std::pow(b1, step);
        double b2c = 1.0 - std::pow(b2, step);
        for (size_t vi = 0; vi < 5; ++vi) {  // optimize 5 visible vertices (front apex + 4 rim vertices)
            double gv[2] = {g[vi].x, g[vi].y};
            double* pv[2] = {&octCurVerts[vi].x, &octCurVerts[vi].y};
            for (int c = 0; c < 2; ++c) {
                mOct[vi][c] = b1 * mOct[vi][c] + (1.0 - b1) * gv[c];
                vOct[vi][c] = b2 * vOct[vi][c] + (1.0 - b2) * gv[c] * gv[c];
                *pv[c] -= lr * (mOct[vi][c] / b1c) / (std::sqrt(vOct[vi][c] / b2c) + aEps);
            }
        }
    }
    bool octOk = (octFinalLoss < octInitLoss * 0.03);
    if (!octOk) ok = false;

    std::cout << std::fixed << std::setprecision(8)
              << "CPU FP64 Oracle Test:\n"
              << "  dL/dpos (x,y,w) max_abs_err vs central FD: " << maxPosErr << "\n"
              << "  opt_pos 100-step Adam loss: " << initLoss << " -> " << finalLoss << "\n"
              << "  opt_pos max NDC vertex error: " << maxVertDist << "\n"
              << "  opt_mesh (8-tri 3D octahedron) 80-step loss: " << octInitLoss << " -> " << octFinalLoss << "\n"
              << "  status: " << (ok ? "PASS" : "FAIL") << "\n";
    return ok ? 0 : 1;
}
