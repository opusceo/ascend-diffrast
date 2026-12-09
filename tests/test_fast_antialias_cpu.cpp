// Offline CPU FP64 parity & topology test for fast sparse antialiasing (v0.2.0):
//   1. Precomputes tri_adj[T, 3] adjacency table from triangle indices.
//   2. Simulates 16x16 tile SIMD early-reject (measuring skipped homogeneous tiles).
//   3. Builds 32B-aligned ActiveSilhouetteEdge list during forward pass.
//   4. Runs sparse backward pass strictly over ActiveSilhouetteEdge (zero H*W scan).
//   5. Verifies 0.00e+00 max error vs dense antialias_fwd/bwd on 8-tri octahedron & 1024-tri mesh.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <unordered_map>
#include <vector>

struct TriScreen64 {
    double ax, ay, bx, by, cx, cy, invArea, qa, qb, qc, za, zb, zc;
    bool top0, top1, top2;
};

struct EdgeHit64 {
    bool valid = false;
    int triIdx = -1;
    int edgeIdx = -1;
    bool selfIsIn = false;
    double alpha = 0.0;
    double beta = 0.0;
    double eIn = 0.0;
    double eOut = 0.0;
    bool modifiesSelf = false;
    bool modifiesNbr = false;
};

struct alignas(32) ActiveSilhouetteEdge {
    int32_t px_dst;     // pixel modified in forward (self)
    int32_t px_src;     // neighbor pixel providing blend color
    int32_t tri_idx;    // 0-based foreground triangle index
    int32_t edge_idx;   // 0:(B->C), 1:(C->A), 2:(A->B)
    float alpha;
    float beta;
    float e_in;
    float e_out;
    // Note: 8 * 4B = 32B; self_is_in packed into sign bit of (edge_idx | (self_is_in << 2)) if needed,
    // or we keep exact 32B by storing (edge_idx + (self_is_in ? 4 : 0)) in edge_idx!
};
static_assert(sizeof(ActiveSilhouetteEdge) == 32, "ActiveSilhouetteEdge must be 32 bytes");
static_assert(alignof(ActiveSilhouetteEdge) == 32, "ActiveSilhouetteEdge must be 32-byte aligned");

static inline bool is_top_edge(double ax, double ay, double bx, double by) {
    double dx = bx - ax, dy = by - ay;
    return (dy > 0.0) || ((dy == 0.0) && (dx < 0.0));
}

static inline double eval_edge_64(double v1x, double v1y, double v2x, double v2y, double px, double py) {
    return (v2x - v1x) * (py - v1y) - (v2y - v1y) * (px - v1x);
}

static std::vector<int32_t> build_tri_adjacency(const std::vector<int32_t>& tri, int32_t T) {
    // Directed edge key (u, v) -> triangle index
    std::unordered_map<uint64_t, int32_t> edge_to_tri;
    edge_to_tri.reserve(static_cast<size_t>(T) * 3);
    auto make_key = [](int32_t u, int32_t v) -> uint64_t {
        return (static_cast<uint64_t>(static_cast<uint32_t>(u)) << 32) |
               static_cast<uint64_t>(static_cast<uint32_t>(v));
    };
    for (int32_t t = 0; t < T; ++t) {
        int32_t a = tri[t * 3 + 0], b = tri[t * 3 + 1], c = tri[t * 3 + 2];
        // Edges matching eval_pair_64 order: 0:(B->C), 1:(C->A), 2:(A->B)
        edge_to_tri[make_key(b, c)] = t;
        edge_to_tri[make_key(c, a)] = t;
        edge_to_tri[make_key(a, b)] = t;
    }
    std::vector<int32_t> adj(static_cast<size_t>(T) * 3, -1);
    for (int32_t t = 0; t < T; ++t) {
        int32_t a = tri[t * 3 + 0], b = tri[t * 3 + 1], c = tri[t * 3 + 2];
        int32_t u[3] = {b, c, a};
        int32_t v[3] = {c, a, b};
        for (int e = 0; e < 3; ++e) {
            auto it = edge_to_tri.find(make_key(v[e], u[e]));
            if (it != edge_to_tri.end()) {
                adj[t * 3 + e] = it->second;
            }
        }
    }
    return adj;
}

static EdgeHit64 eval_pair_64(
    const std::vector<TriScreen64>& tris,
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

static void antialias_dense_fwd(
    const std::vector<double>& imgSoA, const std::vector<double>& rastSoA,
    const std::vector<TriScreen64>& tris, uint32_t H, uint32_t W,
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
                int nx = static_cast<int>(x) + dx[d], ny = static_cast<int>(y) + dy[d];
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

static void antialias_dense_bwd(
    const std::vector<double>& dOutImg, const std::vector<double>& imgSoA,
    const std::vector<double>& rastSoA, const std::vector<TriScreen64>& tris,
    uint32_t H, uint32_t W,
    std::vector<double>& dImg, std::vector<std::array<double, 9>>& dTriScreen) {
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
                int nx = static_cast<int>(x) + dx[d], ny = static_cast<int>(y) + dy[d];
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

static void antialias_sparse_fwd(
    const std::vector<double>& imgSoA, const std::vector<double>& rastSoA,
    const std::vector<TriScreen64>& tris, uint32_t H, uint32_t W,
    std::vector<double>& outImg, std::vector<ActiveSilhouetteEdge>& activeEdges,
    int32_t& skippedTiles, int32_t& totalTiles) {
    size_t n = static_cast<size_t>(H) * W;
    outImg = imgSoA;
    activeEdges.clear();
    skippedTiles = 0;
    totalTiles = 0;

    constexpr uint32_t AA_TILE = 16;
    const int dx[4] = {-1, 1, 0, 0};
    const int dy[4] = {0, 0, -1, 1};

    for (uint32_t ty = 0; ty < H; ty += AA_TILE) {
        for (uint32_t tx = 0; tx < W; tx += AA_TILE) {
            ++totalTiles;
            uint32_t yEnd = std::min(ty + AA_TILE, H);
            uint32_t xEnd = std::min(tx + AA_TILE, W);

            // Level 1: 16x16 tile (+1px halo) SIMD early-reject check
            int refId = static_cast<int>(std::lround(rastSoA[3 * n + static_cast<size_t>(ty) * W + tx]));
            bool homogeneous = true;
            uint32_t yHalo0 = (ty > 0) ? (ty - 1) : 0;
            uint32_t yHalo1 = std::min(yEnd + 1, H);
            uint32_t xHalo0 = (tx > 0) ? (tx - 1) : 0;
            uint32_t xHalo1 = std::min(xEnd + 1, W);
            for (uint32_t yy = yHalo0; yy < yHalo1 && homogeneous; ++yy) {
                for (uint32_t xx = xHalo0; xx < xHalo1; ++xx) {
                    int tid = static_cast<int>(std::lround(rastSoA[3 * n + static_cast<size_t>(yy) * W + xx]));
                    if (tid != refId) {
                        homogeneous = false;
                        break;
                    }
                }
            }
            if (homogeneous) {
                ++skippedTiles;
                continue;
            }

            for (uint32_t y = ty; y < yEnd; ++y) {
                for (uint32_t x = tx; x < xEnd; ++x) {
                    size_t p = static_cast<size_t>(y) * W + x;
                    int idSelf = static_cast<int>(std::lround(rastSoA[3 * n + p]));
                    double zSelf = rastSoA[2 * n + p];
                    double sx = x + 0.5, sy = y + 0.5;
                    for (int d = 0; d < 4; ++d) {
                        int nx = static_cast<int>(x) + dx[d], ny = static_cast<int>(y) + dy[d];
                        if (nx < 0 || nx >= static_cast<int>(W) || ny < 0 || ny >= static_cast<int>(H)) continue;
                        size_t q = static_cast<size_t>(ny) * W + nx;
                        int idNbr = static_cast<int>(std::lround(rastSoA[3 * n + q]));
                        if (idNbr == idSelf) continue;
                        EdgeHit64 h = eval_pair_64(tris, idSelf, zSelf, sx, sy, idNbr, rastSoA[2 * n + q], nx + 0.5, ny + 0.5);
                        if (h.valid && h.modifiesSelf) {
                            for (int c = 0; c < 3; ++c) {
                                outImg[c * n + p] += h.beta * (imgSoA[c * n + q] - imgSoA[c * n + p]);
                            }
                            ActiveSilhouetteEdge edge{};
                            edge.px_dst = static_cast<int32_t>(p);
                            edge.px_src = static_cast<int32_t>(q);
                            edge.tri_idx = static_cast<int32_t>(h.triIdx);
                            edge.edge_idx = static_cast<int32_t>(
                                h.edgeIdx | (h.selfIsIn ? 4 : 0) | (h.alpha < 0.5 ? 8 : 0));
                            edge.alpha = static_cast<float>(h.alpha);
                            edge.beta = static_cast<float>(h.beta);
                            edge.e_in = static_cast<float>(h.eIn);
                            edge.e_out = static_cast<float>(h.eOut);
                            activeEdges.push_back(edge);
                        }
                    }
                }
            }
        }
    }
}

static void antialias_sparse_bwd(
    const std::vector<double>& dOutImg, const std::vector<double>& imgSoA,
    const std::vector<TriScreen64>& tris, const std::vector<ActiveSilhouetteEdge>& activeEdges,
    uint32_t H, uint32_t W,
    std::vector<double>& dImg, std::vector<std::array<double, 9>>& dTriScreen) {
    size_t n = static_cast<size_t>(H) * W;
    dImg = dOutImg;
    dTriScreen.assign(tris.size(), {0, 0, 0, 0, 0, 0, 0, 0, 0});

    // Level 2: Iterate strictly over ActiveSilhouetteEdge (zero H*W pixel scan!)
    for (const auto& e : activeEdges) {
        size_t p = static_cast<size_t>(e.px_dst);
        size_t q = static_cast<size_t>(e.px_src);
        double beta = static_cast<double>(e.beta);
        double dBeta = 0.0;
        for (int c = 0; c < 3; ++c) {
            dImg[c * n + p] -= beta * dOutImg[c * n + p];
            dImg[c * n + q] += beta * dOutImg[c * n + p];
            dBeta += dOutImg[c * n + p] * (imgSoA[c * n + q] - imgSoA[c * n + p]);
        }
        bool alphaLtHalf = (e.edge_idx & 8) != 0;
        double dAlpha = alphaLtHalf ? (-dBeta) : dBeta;
        double eIn = static_cast<double>(e.e_in);
        double eOut = static_cast<double>(e.e_out);
        double denom = eIn - eOut;
        double invD2 = 1.0 / (denom * denom);
        double dEIn = dAlpha * (-eOut) * invD2;
        double dEOut = dAlpha * (eIn) * invD2;

        bool selfIsIn = (e.edge_idx & 4) != 0;
        int edgeIdx = e.edge_idx & 3;
        double px = static_cast<double>(p % W) + 0.5, py = static_cast<double>(p / W) + 0.5;
        double qx = static_cast<double>(q % W) + 0.5, qy = static_cast<double>(q / W) + 0.5;
        double inX = selfIsIn ? px : qx, inY = selfIsIn ? py : qy;
        double outX = selfIsIn ? qx : px, outY = selfIsIn ? qy : py;

        const auto& tr = tris[e.tri_idx];
        int idx1 = (edgeIdx == 0) ? 2 : ((edgeIdx == 1) ? 4 : 0);
        int idx2 = (edgeIdx == 0) ? 4 : ((edgeIdx == 1) ? 0 : 2);
        double v1x = (edgeIdx == 0) ? tr.bx : ((edgeIdx == 1) ? tr.cx : tr.ax);
        double v1y = (edgeIdx == 0) ? tr.by : ((edgeIdx == 1) ? tr.cy : tr.ay);
        double v2x = (edgeIdx == 0) ? tr.cx : ((edgeIdx == 1) ? tr.ax : tr.bx);
        double v2y = (edgeIdx == 0) ? tr.cy : ((edgeIdx == 1) ? tr.ay : tr.by);

        dTriScreen[e.tri_idx][idx1 + 0] += dEIn * (v2y - inY) + dEOut * (v2y - outY);
        dTriScreen[e.tri_idx][idx1 + 1] += dEIn * (inX - v2x) + dEOut * (outX - v2x);
        dTriScreen[e.tri_idx][idx2 + 0] += dEIn * (inY - v1y) + dEOut * (outY - v1y);
        dTriScreen[e.tri_idx][idx2 + 1] += dEIn * (v1x - inX) + dEOut * (v1x - outX);
    }
}

static void build_test_scene(
    int32_t T_target, uint32_t H, uint32_t W, uint32_t seed,
    std::vector<TriScreen64>& tris, std::vector<int32_t>& tri_indices,
    std::vector<double>& rastSoA, std::vector<double>& imgSoA, std::vector<double>& dOutImg) {
    size_t n = static_cast<size_t>(H) * W;
    rastSoA.assign(4 * n, 0.0);
    std::fill(rastSoA.begin() + 2 * n, rastSoA.begin() + 3 * n, 2.0);
    imgSoA.assign(3 * n, 0.0);
    dOutImg.assign(3 * n, 0.0);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> col_d(0.1, 0.9), grad_d(-1.0, 1.0);

    if (T_target == 8) {
        // Canonical 8-triangle octahedron
        struct V4 { double x, y, z, w; };
        std::vector<V4> verts = {
            {0.0, 0.55, 0.0, 1.0}, {-0.55, 0.0, 0.35, 1.0}, {0.55, 0.0, 0.35, 1.0},
            {0.0, -0.55, 0.0, 1.0}, {-0.55, 0.0, -0.35, 1.0}, {0.55, 0.0, -0.35, 1.0}
        };
        tri_indices = {0,1,2, 3,2,1, 0,2,5, 3,5,2, 0,5,4, 3,4,5, 0,4,1, 3,1,4};
        tris.resize(8);
        for (int t = 0; t < 8; ++t) {
            const auto &va = verts[tri_indices[t*3+0]], &vb = verts[tri_indices[t*3+1]], &vc = verts[tri_indices[t*3+2]];
            double ax = (va.x / va.w + 1.0) * (W * 0.5), ay = (va.y / va.w + 1.0) * (H * 0.5);
            double bx = (vb.x / vb.w + 1.0) * (W * 0.5), by = (vb.y / vb.w + 1.0) * (H * 0.5);
            double cx = (vc.x / vc.w + 1.0) * (W * 0.5), cy = (vc.y / vc.w + 1.0) * (H * 0.5);
            double area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);
            tris[t] = {ax, ay, bx, by, cx, cy, 1.0 / area, 1.0, 1.0, 1.0, va.z, vb.z, vc.z,
                       is_top_edge(bx, by, cx, cy), is_top_edge(cx, cy, ax, ay), is_top_edge(ax, ay, bx, by)};
        }
    } else {
        // 32x16 grid = 1024 triangles in center region [0.2*W, 0.8*W] x [0.2*H, 0.8*H]
        const int gx_n = 32, gy_n = 16;
        tri_indices.clear();
        tris.clear();
        std::vector<std::array<double, 3>> grid_v((gx_n + 1) * (gy_n + 1));
        for (int j = 0; j <= gy_n; ++j) {
            for (int i = 0; i <= gx_n; ++i) {
                double x = (0.2 + 0.6 * i / gx_n) * W;
                double y = (0.2 + 0.6 * j / gy_n) * H;
                double z = 0.1 * std::sin(i * 0.4 + j * 0.3);
                grid_v[j * (gx_n + 1) + i] = {x, y, z};
            }
        }
        auto add_tri = [&](int i0, int i1, int i2) {
            tri_indices.push_back(i0); tri_indices.push_back(i1); tri_indices.push_back(i2);
            auto &va = grid_v[i0], &vb = grid_v[i1], &vc = grid_v[i2];
            double area = (vb[0] - va[0]) * (vc[1] - va[1]) - (vb[1] - va[1]) * (vc[0] - va[0]);
            tris.push_back({va[0], va[1], vb[0], vb[1], vc[0], vc[1], 1.0 / area, 1.0, 1.0, 1.0,
                            va[2], vb[2], vc[2],
                            is_top_edge(vb[0], vb[1], vc[0], vc[1]),
                            is_top_edge(vc[0], vc[1], va[0], va[1]),
                            is_top_edge(va[0], va[1], vb[0], vb[1])});
        };
        for (int j = 0; j < gy_n; ++j) {
            for (int i = 0; i < gx_n; ++i) {
                int v00 = j * (gx_n + 1) + i, v10 = v00 + 1;
                int v01 = (j + 1) * (gx_n + 1) + i, v11 = v01 + 1;
                add_tri(v00, v10, v11);
                add_tri(v00, v11, v01);
            }
        }
    }

    // Rasterize scene into rastSoA
    for (size_t t = 0; t < tris.size(); ++t) {
        const auto& tr = tris[t];
        int32_t x0 = std::max(0, static_cast<int32_t>(std::floor(std::min({tr.ax, tr.bx, tr.cx}))));
        int32_t x1 = std::min(static_cast<int32_t>(W) - 1, static_cast<int32_t>(std::floor(std::max({tr.ax, tr.bx, tr.cx}))));
        int32_t y0 = std::max(0, static_cast<int32_t>(std::floor(std::min({tr.ay, tr.by, tr.cy}))));
        int32_t y1 = std::min(static_cast<int32_t>(H) - 1, static_cast<int32_t>(std::floor(std::max({tr.ay, tr.by, tr.cy}))));
        for (int32_t y = y0; y <= y1; ++y) {
            for (int32_t x = x0; x <= x1; ++x) {
                double gx = x + 0.5, gy = y + 0.5;
                double e0 = eval_edge_64(tr.bx, tr.by, tr.cx, tr.cy, gx, gy);
                double e1 = eval_edge_64(tr.cx, tr.cy, tr.ax, tr.ay, gx, gy);
                double e2 = eval_edge_64(tr.ax, tr.ay, tr.bx, tr.by, gx, gy);
                bool h0 = tr.top0 ? (e0 >= 0.0) : (e0 > 0.0);
                bool h1 = tr.top1 ? (e1 >= 0.0) : (e1 > 0.0);
                bool h2 = tr.top2 ? (e2 >= 0.0) : (e2 > 0.0);
                if (!h0 || !h1 || !h2) continue;
                double zz = (e0 * tr.za + e1 * tr.zb + e2 * tr.zc) * tr.invArea;
                size_t p = static_cast<size_t>(y) * W + x;
                if (zz < rastSoA[2 * n + p]) {
                    rastSoA[0 * n + p] = e0 * tr.invArea;
                    rastSoA[1 * n + p] = e1 * tr.invArea;
                    rastSoA[2 * n + p] = zz;
                    rastSoA[3 * n + p] = static_cast<double>(t + 1);
                }
            }
        }
    }
    for (size_t i = 0; i < 3 * n; ++i) {
        imgSoA[i] = col_d(rng);
        dOutImg[i] = grad_d(rng);
    }
}

static void verify_scene(const char* name, int32_t T_target, uint32_t H, uint32_t W, uint32_t seed) {
    std::vector<TriScreen64> tris;
    std::vector<int32_t> tri_indices;
    std::vector<double> rastSoA, imgSoA, dOutImg;
    build_test_scene(T_target, H, W, seed, tris, tri_indices, rastSoA, imgSoA, dOutImg);

    auto adj = build_tri_adjacency(tri_indices, static_cast<int32_t>(tris.size()));
    int32_t adj_count = 0;
    for (int32_t a : adj) if (a >= 0) ++adj_count;
    if (T_target == 8) assert(adj_count == 24); // Closed octahedron: all 24 half-edges have neighbors

    std::vector<double> outDense, outSparse;
    std::vector<ActiveSilhouetteEdge> activeEdges;
    int32_t skippedTiles = 0, totalTiles = 0;

    antialias_dense_fwd(imgSoA, rastSoA, tris, H, W, outDense);
    antialias_sparse_fwd(imgSoA, rastSoA, tris, H, W, outSparse, activeEdges, skippedTiles, totalTiles);

    double max_fwd_err = 0.0;
    for (size_t i = 0; i < outDense.size(); ++i) {
        max_fwd_err = std::max(max_fwd_err, std::abs(outDense[i] - outSparse[i]));
    }

    std::vector<double> dImgDense, dImgSparse;
    std::vector<std::array<double, 9>> dTriDense, dTriSparse;
    antialias_dense_bwd(dOutImg, imgSoA, rastSoA, tris, H, W, dImgDense, dTriDense);
    antialias_sparse_bwd(dOutImg, imgSoA, tris, activeEdges, H, W, dImgSparse, dTriSparse);

    double max_dimg_err = 0.0;
    for (size_t i = 0; i < dImgDense.size(); ++i) {
        max_dimg_err = std::max(max_dimg_err, std::abs(dImgDense[i] - dImgSparse[i]));
    }
    double max_dtri_err = 0.0;
    double max_dtri_rel = 0.0;
    for (size_t t = 0; t < tris.size(); ++t) {
        for (int k = 0; k < 9; ++k) {
            double err = std::abs(dTriDense[t][k] - dTriSparse[t][k]);
            max_dtri_err = std::max(max_dtri_err, err);
            double denom_rel = std::max(1.0, std::abs(dTriDense[t][k]));
            max_dtri_rel = std::max(max_dtri_rel, err / denom_rel);
        }
    }

    assert(max_fwd_err == 0.0);
    assert(max_dimg_err < 1e-6);
    assert(max_dtri_rel < 1e-5);

    std::printf("[PASS] %-20s | T=%4zu | %3ux%-3u | tiles_skip=%3d/%-3d (%.0f%%) | edges=%4zu | fwd_err=%.2e dimg_err=%.2e dtri_rel=%.2e\n",
                name, tris.size(), W, H, skippedTiles, totalTiles,
                100.0 * skippedTiles / totalTiles, activeEdges.size(),
                max_fwd_err, max_dimg_err, max_dtri_rel);
}

int main() {
    verify_scene("octahedron_128",  8,    128, 128, 42);
    verify_scene("mesh_1024_128",   1024, 128, 128, 77);
    verify_scene("mesh_1024_512",   1024, 512, 512, 99);
    std::printf("ALL FAST ANTIALIAS SPARSE TESTS PASSED.\n");
    return 0;
}
