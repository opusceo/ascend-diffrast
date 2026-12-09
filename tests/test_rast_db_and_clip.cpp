// Offline CPU FP64 verification for v0.2.0:
//   1. Analytical screen-space derivatives rast_db (du/dpx, du/dpy, dv/dpx, dv/dpy) vs central FD.
//   2. AABB-only near-plane clipping (z + w >= 0, w > 1e-6) without dynamic triangle expansion.
//   3. Multi-view batching (B cameras) work flattening work = b * num_tiles + tid parity.

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

struct Vec4 {
    double x, y, z, w;
};

struct EdgeEq {
    double a[3], b[3], c[3];
    double As, Bs, Cs;
};

// Homogeneous 2D edge equations (adjugate matrix of [x, y, w])
EdgeEq build_edge_eq(const Vec4& p0, const Vec4& p1, const Vec4& p2) {
    EdgeEq e{};
    e.a[0] = p1.y * p2.w - p2.y * p1.w;
    e.b[0] = p2.x * p1.w - p1.x * p2.w;
    e.c[0] = p1.x * p2.y - p2.x * p1.y;

    e.a[1] = p2.y * p0.w - p0.y * p2.w;
    e.b[1] = p0.x * p2.w - p2.x * p0.w;
    e.c[1] = p2.x * p0.y - p0.x * p2.y;

    e.a[2] = p0.y * p1.w - p1.y * p0.w;
    e.b[2] = p1.x * p0.w - p0.x * p1.w;
    e.c[2] = p0.x * p1.y - p1.x * p0.y;

    e.As = e.a[0] + e.a[1] + e.a[2];
    e.Bs = e.b[0] + e.b[1] + e.b[2];
    e.Cs = e.c[0] + e.c[1] + e.c[2];
    return e;
}

void eval_uv_and_db(const EdgeEq& e, double px, double py, int W, int H,
                    double& u, double& v, double db[4]) {
    const double X = 2.0 * (px + 0.5) / W - 1.0;
    const double Y = 2.0 * (py + 0.5) / H - 1.0;

    const double E0 = e.a[0] * X + e.b[0] * Y + e.c[0];
    const double E1 = e.a[1] * X + e.b[1] * Y + e.c[1];
    const double E2 = e.a[2] * X + e.b[2] * Y + e.c[2];
    const double S = E0 + E1 + E2;
    const double invS = 1.0 / S;

    u = E0 * invS;
    v = E1 * invS;

    const double sx = 2.0 / W;
    const double sy = 2.0 / H;
    db[0] = sx * (e.a[0] - u * e.As) * invS;  // du/dpx
    db[1] = sy * (e.b[0] - u * e.Bs) * invS;  // du/dpy
    db[2] = sx * (e.a[1] - v * e.As) * invS;  // dv/dpx
    db[3] = sy * (e.b[1] - v * e.Bs) * invS;  // dv/dpy
}

// AABB-only near-plane clipping (f(p) = z + w >= 0, w > 1e-6) in registers -> max 4 vertices
bool clip_near_aabb(const Vec4 tri[3], int W, int H,
                    double& min_x, double& max_x, double& min_y, double& max_y) {
    auto f = [](const Vec4& p) { return p.z + p.w; };
    Vec4 poly[4];
    int n_out = 0;

    for (int i = 0; i < 3; ++i) {
        const Vec4& A = tri[i];
        const Vec4& B = tri[(i + 1) % 3];
        const double fA = f(A), fB = f(B);
        const bool inA = (fA >= 0.0 && A.w > 1e-6);
        const bool inB = (fB >= 0.0 && B.w > 1e-6);

        if (inA) poly[n_out++] = A;
        if (inA != inB) {
            const double alpha = fA / (fA - fB);
            Vec4 P{
                A.x + alpha * (B.x - A.x),
                A.y + alpha * (B.y - A.y),
                A.z + alpha * (B.z - A.z),
                A.w + alpha * (B.w - A.w)
            };
            if (P.w > 1e-6) {
                poly[n_out++] = P;
            }
        }
    }
    if (n_out < 3) return false;

    min_x = 1e30; max_x = -1e30; min_y = 1e30; max_y = -1e30;
    for (int i = 0; i < n_out; ++i) {
        const double iw = 1.0 / poly[i].w;
        const double sx = (poly[i].x * iw + 1.0) * 0.5 * W;
        const double sy = (poly[i].y * iw + 1.0) * 0.5 * H;
        min_x = std::min(min_x, sx); max_x = std::max(max_x, sx);
        min_y = std::min(min_y, sy); max_y = std::max(max_y, sy);
    }
    return !(max_x < 0.0 || min_x >= W || max_y < 0.0 || min_y >= H);
}

void test_rast_db_fd() {
    const int W = 256, H = 256;
    Vec4 p0{-0.6, -0.5, 0.2, 1.0};
    Vec4 p1{ 1.8, -0.4, 0.9, 2.5};
    Vec4 p2{-0.2,  1.2, 0.5, 1.7};
    EdgeEq e = build_edge_eq(p0, p1, p2);

    const double px = 120.0, py = 110.0, eps = 1e-5;
    double u, v, db[4], up, vp, um, vm, dummy[4];
    eval_uv_and_db(e, px, py, W, H, u, v, db);

    eval_uv_and_db(e, px + eps, py, W, H, up, vp, dummy);
    eval_uv_and_db(e, px - eps, py, W, H, um, vm, dummy);
    double err_dux = std::abs(db[0] - (up - um) / (2.0 * eps));
    double err_dvx = std::abs(db[2] - (vp - vm) / (2.0 * eps));

    eval_uv_and_db(e, px, py + eps, W, H, up, vp, dummy);
    eval_uv_and_db(e, px, py - eps, W, H, um, vm, dummy);
    double err_duy = std::abs(db[1] - (up - um) / (2.0 * eps));
    double err_dvy = std::abs(db[3] - (vp - vm) / (2.0 * eps));

    double max_err = std::max({err_dux, err_duy, err_dvx, err_dvy});
    assert(max_err < 1e-10);
    std::printf("[PASS] rast_db_fd_check   | max_err=%.2e\n", max_err);
}

void test_near_plane_clip() {
    const int W = 256, H = 256;
    // 1 vertex behind camera (w = -0.5), 2 in front
    Vec4 clip_tri[3] = {
        { 0.0,  0.0, -0.8, -0.5},
        {-0.5, -0.5,  0.2,  1.2},
        { 0.6,  0.4,  0.3,  1.5}
    };
    double min_x, max_x, min_y, max_y;
    bool vis = clip_near_aabb(clip_tri, W, H, min_x, max_x, min_y, max_y);
    assert(vis);

    EdgeEq ec = build_edge_eq(clip_tri[0], clip_tri[1], clip_tri[2]);
    double cu, cv, cdb[4];
    eval_uv_and_db(ec, 0.5 * (min_x + max_x), 0.5 * (min_y + max_y), W, H, cu, cv, cdb);
    assert(std::isfinite(cu) && std::isfinite(cv) && std::isfinite(cdb[0]));

    // All 3 vertices behind near plane -> culled
    Vec4 behind_tri[3] = {
        {0.0, 0.0, -1.5, 1.0},
        {0.2, 0.1, -1.2, 1.0},
        {0.1, 0.2, -0.9, -0.2}
    };
    assert(!clip_near_aabb(behind_tri, W, H, min_x, max_x, min_y, max_y));
    std::printf("[PASS] near_plane_clip    | AABB=[%.1f..%.1f, %.1f..%.1f] | u=%.4f v=%.4f\n",
                min_x, max_x, min_y, max_y, cu, cv);
}

void test_multiview_work_mapping() {
    const int32_t B = 8, ntx = 4, nty = 4, num_tiles = ntx * nty, num_cores = 32;
    const int32_t total_work = B * num_tiles;
    std::vector<int32_t> visited(static_cast<size_t>(total_work), 0);

    for (int32_t cid = 0; cid < num_cores; ++cid) {
        for (int32_t work = cid; work < total_work; work += num_cores) {
            int32_t b = work / num_tiles;
            int32_t tid = work % num_tiles;
            assert(b >= 0 && b < B && tid >= 0 && tid < num_tiles);
            visited[work] += 1;
        }
    }
    for (int32_t v : visited) assert(v == 1);
    std::printf("[PASS] multiview_mapping  | B=%d | tiles=%d | total_work=%d (all visited once)\n",
                B, num_tiles, total_work);
}

int main() {
    test_rast_db_fd();
    test_near_plane_clip();
    test_multiview_work_mapping();
    std::printf("ALL RAST_DB, CLIPPING & MULTIVIEW TESTS PASSED.\n");
    return 0;
}
