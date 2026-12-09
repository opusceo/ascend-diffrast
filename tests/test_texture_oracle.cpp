// Offline CPU FP64 oracle and central finite-difference gradcheck for bilinear
// texture_fwd and texture_bwd (dL/dtex, dL/duv) in both WRAP and CLAMP modes.

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

enum class BoundaryMode : int { WRAP = 0, CLAMP = 1 };

inline int32_t wrap_idx(int32_t i, int32_t n) {
    int32_t r = i % n;
    return (r < 0) ? (r + n) : r;
}

inline int32_t clamp_idx(int32_t i, int32_t n) {
    return (i < 0) ? 0 : (i >= n ? (n - 1) : i);
}

inline int32_t map_idx(int32_t i, int32_t n, BoundaryMode mode) {
    return (mode == BoundaryMode::WRAP) ? wrap_idx(i, n) : clamp_idx(i, n);
}

// Forward: tex [Th, Tw, C], uv [N, 2], tri_id [N] -> out [N, C]
void texture_fwd_fp64(
    const std::vector<double>& tex, int32_t Th, int32_t Tw, int32_t C,
    const std::vector<double>& uv, const std::vector<int32_t>& tri_id,
    int32_t N, BoundaryMode mode,
    std::vector<double>& out
) {
    out.assign(static_cast<size_t>(N) * C, 0.0);
    for (int32_t p = 0; p < N; ++p) {
        if (tri_id[p] <= 0) continue;

        const double cx = uv[p * 2 + 0] * static_cast<double>(Tw) - 0.5;
        const double cy = uv[p * 2 + 1] * static_cast<double>(Th) - 0.5;

        const int32_t ix0 = static_cast<int32_t>(std::floor(cx));
        const int32_t iy0 = static_cast<int32_t>(std::floor(cy));
        const double fx = cx - static_cast<double>(ix0);
        const double fy = cy - static_cast<double>(iy0);

        const int32_t x0 = map_idx(ix0,     Tw, mode);
        const int32_t x1 = map_idx(ix0 + 1, Tw, mode);
        const int32_t y0 = map_idx(iy0,     Th, mode);
        const int32_t y1 = map_idx(iy0 + 1, Th, mode);

        const double w00 = (1.0 - fx) * (1.0 - fy);
        const double w10 = fx         * (1.0 - fy);
        const double w01 = (1.0 - fx) * fy;
        const double w11 = fx         * fy;

        const size_t o00 = (static_cast<size_t>(y0) * Tw + x0) * C;
        const size_t o10 = (static_cast<size_t>(y0) * Tw + x1) * C;
        const size_t o01 = (static_cast<size_t>(y1) * Tw + x0) * C;
        const size_t o11 = (static_cast<size_t>(y1) * Tw + x1) * C;

        for (int32_t c = 0; c < C; ++c) {
            out[static_cast<size_t>(p) * C + c] =
                w00 * tex[o00 + c] + w10 * tex[o10 + c] +
                w01 * tex[o01 + c] + w11 * tex[o11 + c];
        }
    }
}

// Backward: d_out [N, C] -> d_tex [Th, Tw, C], d_uv [N, 2]
void texture_bwd_fp64(
    const std::vector<double>& tex, int32_t Th, int32_t Tw, int32_t C,
    const std::vector<double>& uv, const std::vector<int32_t>& tri_id,
    const std::vector<double>& d_out, int32_t N, BoundaryMode mode,
    std::vector<double>& d_tex, std::vector<double>& d_uv
) {
    d_tex.assign(static_cast<size_t>(Th) * Tw * C, 0.0);
    d_uv.assign(static_cast<size_t>(N) * 2, 0.0);

    for (int32_t p = 0; p < N; ++p) {
        if (tri_id[p] <= 0) continue;

        const double cx = uv[p * 2 + 0] * static_cast<double>(Tw) - 0.5;
        const double cy = uv[p * 2 + 1] * static_cast<double>(Th) - 0.5;

        const int32_t ix0 = static_cast<int32_t>(std::floor(cx));
        const int32_t iy0 = static_cast<int32_t>(std::floor(cy));
        const double fx = cx - static_cast<double>(ix0);
        const double fy = cy - static_cast<double>(iy0);

        const int32_t x0 = map_idx(ix0,     Tw, mode);
        const int32_t x1 = map_idx(ix0 + 1, Tw, mode);
        const int32_t y0 = map_idx(iy0,     Th, mode);
        const int32_t y1 = map_idx(iy0 + 1, Th, mode);

        const double w00 = (1.0 - fx) * (1.0 - fy);
        const double w10 = fx         * (1.0 - fy);
        const double w01 = (1.0 - fx) * fy;
        const double w11 = fx         * fy;

        const size_t o00 = (static_cast<size_t>(y0) * Tw + x0) * C;
        const size_t o10 = (static_cast<size_t>(y0) * Tw + x1) * C;
        const size_t o01 = (static_cast<size_t>(y1) * Tw + x0) * C;
        const size_t o11 = (static_cast<size_t>(y1) * Tw + x1) * C;

        double du = 0.0;
        double dv = 0.0;

        for (int32_t c = 0; c < C; ++c) {
            const double g = d_out[static_cast<size_t>(p) * C + c];
            d_tex[o00 + c] += g * w00;
            d_tex[o10 + c] += g * w10;
            d_tex[o01 + c] += g * w01;
            d_tex[o11 + c] += g * w11;

            const double t00 = tex[o00 + c];
            const double t10 = tex[o10 + c];
            const double t01 = tex[o01 + c];
            const double t11 = tex[o11 + c];

            const double d_fx = (1.0 - fy) * (t10 - t00) + fy * (t11 - t01);
            const double d_fy = (1.0 - fx) * (t01 - t00) + fx * (t11 - t10);
            du += g * d_fx * static_cast<double>(Tw);
            dv += g * d_fy * static_cast<double>(Th);
        }

        d_uv[p * 2 + 0] = du;
        d_uv[p * 2 + 1] = dv;
    }
}

double mse_loss(const std::vector<double>& pred, const std::vector<double>& target,
                std::vector<double>& d_out) {
    const size_t M = pred.size();
    d_out.resize(M);
    double sum = 0.0;
    const double scale = 2.0 / static_cast<double>(M);
    for (size_t i = 0; i < M; ++i) {
        const double diff = pred[i] - target[i];
        sum += diff * diff;
        d_out[i] = scale * diff;
    }
    return sum / static_cast<double>(M);
}

void run_gradcheck(const char* label, BoundaryMode mode, uint32_t seed) {
    const int32_t Th = 8, Tw = 8, C = 3, N = 64;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> val_d(0.05, 0.95);
    std::uniform_real_distribution<double> uv_d(-0.25, 1.25);

    std::vector<double> tex(static_cast<size_t>(Th) * Tw * C);
    std::vector<double> target(static_cast<size_t>(N) * C);
    std::vector<double> uv(static_cast<size_t>(N) * 2);
    std::vector<int32_t> tri_id(N);

    for (auto& x : tex) x = val_d(rng);
    for (auto& x : target) x = val_d(rng);
    for (int32_t p = 0; p < N; ++p) {
        tri_id[p] = (p % 7 == 0) ? 0 : 1;
        double u = uv_d(rng), v = uv_d(rng);
        auto avoid_kink = [](double coord, int32_t sz) {
            double c = coord * sz - 0.5;
            if (std::abs(c - std::round(c)) < 1e-3) coord += 0.013 / sz;
            return coord;
        };
        uv[p * 2 + 0] = avoid_kink(u, Tw);
        uv[p * 2 + 1] = avoid_kink(v, Th);
    }

    std::vector<double> pred, d_out, d_tex, d_uv;
    texture_fwd_fp64(tex, Th, Tw, C, uv, tri_id, N, mode, pred);
    mse_loss(pred, target, d_out);
    texture_bwd_fp64(tex, Th, Tw, C, uv, tri_id, d_out, N, mode, d_tex, d_uv);

    const double eps = 1e-6;
    double max_err_tex = 0.0;
    std::vector<double> tmp_pred, dummy_d;

    for (size_t i = 0; i < tex.size(); ++i) {
        const double orig = tex[i];
        tex[i] = orig + eps;
        texture_fwd_fp64(tex, Th, Tw, C, uv, tri_id, N, mode, tmp_pred);
        const double lp = mse_loss(tmp_pred, target, dummy_d);

        tex[i] = orig - eps;
        texture_fwd_fp64(tex, Th, Tw, C, uv, tri_id, N, mode, tmp_pred);
        const double lm = mse_loss(tmp_pred, target, dummy_d);
        tex[i] = orig;

        const double num = (lp - lm) / (2.0 * eps);
        max_err_tex = std::max(max_err_tex, std::abs(d_tex[i] - num));
    }

    double max_err_uv = 0.0;
    for (size_t i = 0; i < uv.size(); ++i) {
        const double orig = uv[i];
        uv[i] = orig + eps;
        texture_fwd_fp64(tex, Th, Tw, C, uv, tri_id, N, mode, tmp_pred);
        const double lp = mse_loss(tmp_pred, target, dummy_d);

        uv[i] = orig - eps;
        texture_fwd_fp64(tex, Th, Tw, C, uv, tri_id, N, mode, tmp_pred);
        const double lm = mse_loss(tmp_pred, target, dummy_d);
        uv[i] = orig;

        const double num = (lp - lm) / (2.0 * eps);
        max_err_uv = std::max(max_err_uv, std::abs(d_uv[i] - num));
    }

    for (int32_t p = 0; p < N; ++p) {
        if (tri_id[p] == 0) {
            for (int32_t c = 0; c < C; ++c) assert(pred[static_cast<size_t>(p) * C + c] == 0.0);
            assert(d_uv[p * 2 + 0] == 0.0 && d_uv[p * 2 + 1] == 0.0);
        }
    }

    assert(max_err_tex < 1e-9);
    assert(max_err_uv  < 1e-9);
    std::printf("[PASS] %-18s | grad_tex_max_err=%.2e | grad_uv_max_err=%.2e\n",
                label, max_err_tex, max_err_uv);
}

void run_adam_texture_fit() {
    const int32_t Th = 16, Tw = 16, C = 3, H = 32, W = 32, N = H * W;
    std::vector<double> gt_tex(static_cast<size_t>(Th) * Tw * C);
    for (int32_t y = 0; y < Th; ++y) {
        for (int32_t x = 0; x < Tw; ++x) {
            size_t o = (static_cast<size_t>(y) * Tw + x) * C;
            gt_tex[o + 0] = static_cast<double>(x) / (Tw - 1);
            gt_tex[o + 1] = static_cast<double>(y) / (Th - 1);
            gt_tex[o + 2] = ((x / 4 + y / 4) % 2 == 0) ? 0.9 : 0.1;
        }
    }

    std::vector<double> uv(static_cast<size_t>(N) * 2);
    std::vector<int32_t> tri_id(N, 1);
    for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
            int32_t p = y * W + x;
            uv[p * 2 + 0] = (static_cast<double>(x) + 0.5) / W;
            uv[p * 2 + 1] = (static_cast<double>(y) + 0.5) / H;
        }
    }

    std::vector<double> target_img;
    texture_fwd_fp64(gt_tex, Th, Tw, C, uv, tri_id, N, BoundaryMode::CLAMP, target_img);

    std::vector<double> opt_tex(gt_tex.size(), 0.5);
    std::vector<double> m(gt_tex.size(), 0.0), v(gt_tex.size(), 0.0);
    std::vector<double> pred, d_out, d_tex, d_uv;

    const double lr = 0.05, b1 = 0.9, b2 = 0.999, eps = 1e-8;
    double loss0 = 0.0, loss_end = 0.0;

    for (int step = 1; step <= 150; ++step) {
        texture_fwd_fp64(opt_tex, Th, Tw, C, uv, tri_id, N, BoundaryMode::CLAMP, pred);
        double loss = mse_loss(pred, target_img, d_out);
        if (step == 1) loss0 = loss;
        loss_end = loss;

        texture_bwd_fp64(opt_tex, Th, Tw, C, uv, tri_id, d_out, N, BoundaryMode::CLAMP, d_tex, d_uv);

        const double bc1 = 1.0 - std::pow(b1, step);
        const double bc2 = 1.0 - std::pow(b2, step);
        for (size_t i = 0; i < opt_tex.size(); ++i) {
            m[i] = b1 * m[i] + (1.0 - b1) * d_tex[i];
            v[i] = b2 * v[i] + (1.0 - b2) * d_tex[i] * d_tex[i];
            opt_tex[i] -= lr * (m[i] / bc1) / (std::sqrt(v[i] / bc2) + eps);
        }
    }

    assert(loss_end < loss0 / 1000.0);
    std::printf("[PASS] adam_texture_fit   | loss: %.6f -> %.6f (%.0fx drop)\n",
                loss0, loss_end, loss0 / loss_end);
}

int main() {
    run_gradcheck("gradcheck_WRAP",  BoundaryMode::WRAP,  42);
    run_gradcheck("gradcheck_CLAMP", BoundaryMode::CLAMP, 99);
    run_adam_texture_fit();
    std::printf("ALL TEXTURE ORACLE TESTS PASSED.\n");
    return 0;
}
