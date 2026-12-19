// Host-only offline unit tests for ascend-diffrast v0.5.0 Step 1 planners:
//   1. General C-channel trilinear_v05::build_plan (C in {1,3,4,8,16} + UB overflow)
//   2. Multi-pass chunked binning above kMaxBinnedTiles = 8192 (4096x4608 + POT/NPOT)
//   3. interpolate_v05::build_plan & FP64 oracle parity for numTris > 32
//      (including zero coverage and degenerate triangles, 0 NaN/Inf)

#include "../trilinear_v05_plan.h"
#include "../interpolate_v05_plan.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace v04 = ascend_diffrast::trilinear_v04;
namespace v05 = ascend_diffrast::trilinear_v05;
namespace iv05 = ascend_diffrast::interpolate_v05;

static int failures = 0;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
        ++failures;
    }
}

static void test_general_channels_and_ub_budgets() {
    const int32_t channel_cases[] = {1, 3, 4, 8, 16};
    for (int32_t C : channel_cases) {
        auto r = v05::build_plan(512, 512, C, 512ull * 512ull * 4ull, v04::kWrap);
        check(r.ok(), "build_plan 512x512 C=" + std::to_string(C) + " ok (" + r.message + ")");
        check(r.plan.channels == C, "channels matches");
        check((static_cast<uint64_t>(r.plan.tile_elems) * 4ull) % 512ull == 0ull,
              "512B DMA tile alignment for C=" + std::to_string(C));
        check((static_cast<uint64_t>(r.plan.halo_strip_elems) * 4ull) % 32ull == 0ull,
              "32B halo strip alignment for C=" + std::to_string(C));
        check(r.plan.ub_report.fits, "UB report fits for C=" + std::to_string(C));
        check(r.plan.ub_report.fwd_fine_ub_bytes <= v05::kSafeUbBytes, "fwd UB <= 224 KiB");
        check(r.plan.ub_report.bwd_fine_ub_bytes <= v05::kSafeUbBytes, "bwd fine UB <= 224 KiB");
        check(r.plan.ub_report.bwd_coarse_ub_bytes <= v05::kSafeUbBytes, "bwd coarse UB <= 224 KiB");

        if (C == 3) {
            check(r.plan.tile_elems == v04::kTileTotalElems, "C=3 matches v0.4 tile_elems (3328)");
            check(r.plan.halo_strip_elems == v04::kHaloStripTotalElems, "C=3 matches v0.4 halo_strip (216)");
            check(r.plan.coarse_start_level == 3, "C=3 512x512 coarse_start_level == 3 (64x64)");
        }
    }

    // Fail-closed UB overflow when C is too large for 33x33 double-buffered bwd_fine (C=32 -> ~276 KB > 224 KB)
    auto r_c32 = v05::build_plan(512, 512, 32, 65536, v04::kWrap);
    check(!r_c32.ok() && r_c32.status == 2, "C=32 fails closed on UB overflow");
    check(std::string(r_c32.message) == "TRILINEAR_V05_UB_BUDGET_EXCEEDED", "C=32 UB message");

    // Fail-closed UB overflow when coarse_budget_bytes is too large for double-buffered bwd_coarse
    v05::Limits tight_coarse;
    tight_coarse.coarse_budget_bytes = 114688; // 2 * 112 KiB + scratch > 224 KiB
    auto r_cb = v05::build_plan(512, 512, 4, 65536, v04::kWrap, tight_coarse);
    check(!r_cb.ok() && r_cb.status == 2, "excessive coarse_budget_bytes fails closed");
    check(std::string(r_cb.message) == "TRILINEAR_V05_UB_BUDGET_EXCEEDED", "coarse UB message");

    // Verify invalid inputs fail closed
    check(!v05::build_plan(0, 64, 3, 64).ok(), "h=0 rejected");
    check(!v05::build_plan(64, 64, 0, 64).ok(), "C=0 rejected");
    check(!v05::build_plan(64, 64, 3, 64, 99).ok(), "bad boundary rejected");
}

static void test_large_atlases_multipass_binning() {
    // Golden Robot atlas that failed in v0.4.0 (4096x4608 -> L0 has 128*144 = 18432 tiles > 8192)
    const uint64_t robot_samples = 6ull * 512ull * 512ull; // 1,572,864 px
    auto r_robot = v05::build_plan(4096, 4608, 3, robot_samples, v04::kClamp);
    check(r_robot.ok(), std::string("4096x4608 C=3 multi-pass plan ok: ") + r_robot.message);
    check(r_robot.plan.meta[0].ntx == 144 && r_robot.plan.meta[0].nty == 128, "4096x4608 L0 is 144x128 tiles");
    check(r_robot.plan.total_fine_tiles > 18432, "4096x4608 exceeds v0.4 8192 tile limit");
    check(r_robot.plan.num_binning_passes ==
              (r_robot.plan.total_fine_tiles + v05::kMaxTilesPerBinningPass - 1) / v05::kMaxTilesPerBinningPass,
          "4096x4608 num_binning_passes matches ceil(total_fine_tiles / 8192)");
    check(r_robot.plan.num_binning_passes >= 3, "4096x4608 requires >= 3 binning passes");

    int32_t covered_tiles = 0;
    for (const auto& bp : r_robot.plan.binning_passes) {
        check(bp.tile_start == covered_tiles, "contiguous binning pass tile_start");
        check(bp.tile_count >= 1 && bp.tile_count <= v05::kMaxTilesPerBinningPass, "pass tile_count <= 8192");
        check(bp.pass_histogram_bytes <= 8192ull * sizeof(uint32_t), "pass histogram <= 32 KiB");
        covered_tiles += bp.tile_count;
    }
    check(covered_tiles == r_robot.plan.total_fine_tiles, "all fine tiles covered by passes");

    // Additional large POT and NPOT atlases above 8192 tiles
    const std::pair<int32_t, int32_t> large_shapes[] = {
        {4096, 4096},
        {3073, 3557},
        {6144, 4096},
    };
    for (auto hw : large_shapes) {
        auto r = v05::build_plan(hw.first, hw.second, 4, 1048576ull, v04::kWrap);
        check(r.ok(), "large POT/NPOT atlas ok: " + std::to_string(hw.first) + "x" + std::to_string(hw.second));
        check(r.plan.num_binning_passes >= 2, "multi-pass active for large atlas");
    }

    // Guarded 31-bit sample count check (bit 31 reserved for l0/l1 flag)
    auto r_31bit = v05::build_plan(512, 512, 3, (1ull << 31), v04::kWrap);
    check(!r_31bit.ok() && r_31bit.status == 2, "sample_count >= 2^31 fails closed");
}

static void test_interpolate_bwd_gt_32_tris() {
    // Fast path <= 32
    auto r32 = iv05::build_plan(256, 256, 32, 3);
    check(r32.ok() && r32.plan.use_fast_path, "numTris=32 uses fast path");

    // Large-mesh path > 32, including Golden Robot (70,596 tris) and >262k tris (multi-pass)
    auto r33 = iv05::build_plan(256, 256, 33, 3);
    check(r33.ok() && !r33.plan.use_fast_path && r33.plan.num_groups == 2, "numTris=33 uses 2 groups");

    auto r_robot = iv05::build_plan(512, 512, 70596, 3);
    check(r_robot.ok() && !r_robot.plan.use_fast_path, "ROBOT-AB-01 70,596 tris plan ok");
    check(r_robot.plan.num_groups == (70596 + 31) / 32, "70,596 tris -> 2207 groups");
    check(r_robot.plan.num_binning_passes == 1, "70,596 tris fits in 1 group-binning pass");
    check(r_robot.plan.ub_per_core_bytes <= iv05::kSafeUbBytes, "70,596 tris UB <= 224 KiB");

    auto r_huge = iv05::build_plan(512, 512, 300000, 3);
    check(r_huge.ok() && r_huge.plan.num_binning_passes == 2, "300k tris -> 2 group-binning passes");

    // UB overflow fail-closed check when attr_channels is huge (e.g. 64 channels -> stride 192 -> >224 KiB?)
    // 2 * 32 * 192 * 4 = 49,152 B; test with tight ub_limit_bytes to verify fail-closed guard
    iv05::Limits tight_ub;
    tight_ub.ub_limit_bytes = 20000;
    auto r_ub = iv05::build_plan(128, 128, 128, 8, tight_ub);
    check(!r_ub.ok() && std::string(r_ub.message) == "INTERPOLATE_V05_UB_BUDGET_EXCEEDED",
          "interpolate_v05 fails closed on tight UB");

    // Numerical FP32 simulation vs independent FP64 oracle for numTris = 1025, C_attr = 4
    // Includes uncovered pixels (tri_id == 0, tri_id == -1, tri_id > num_tris) and degenerate triangles.
    const int32_t H = 64, W = 64, N = H * W, num_tris = 1025, C = 4;
    auto r_sim = iv05::build_plan(H, W, num_tris, C);
    check(r_sim.ok() && !r_sim.plan.use_fast_path, "sim plan ok");
    const int32_t stride = r_sim.plan.attr_stride_elems;

    std::vector<float> rast_u(N), rast_v(N), d_img(C * N), tri_attr(num_tris * stride, 0.0f);
    std::vector<int32_t> rast_id(N);

    uint32_t rng = 0x12345678u;
    auto next_f = [&rng]() -> float {
        rng = rng * 1664525u + 1013904223u;
        return static_cast<float>(rng & 0xFFFFu) / 65535.0f;
    };

    for (int32_t t = 0; t < num_tris; ++t) {
        const bool degenerate = (t % 17 == 0);
        for (int32_t c = 0; c < C; ++c) {
            const float base_v = (next_f() - 0.5f) * 2.0f;
            if (degenerate) {
                tri_attr[t * stride + c * 3 + 0] = base_v;
                tri_attr[t * stride + c * 3 + 1] = base_v;
                tri_attr[t * stride + c * 3 + 2] = base_v;
            } else {
                tri_attr[t * stride + c * 3 + 0] = base_v;
                tri_attr[t * stride + c * 3 + 1] = (next_f() - 0.5f) * 2.0f;
                tri_attr[t * stride + c * 3 + 2] = (next_f() - 0.5f) * 2.0f;
            }
        }
    }

    for (int32_t p = 0; p < N; ++p) {
        if (p % 5 == 0) {
            rast_id[p] = 0; // uncovered background
        } else if (p % 29 == 0) {
            rast_id[p] = -1; // invalid negative id
        } else if (p % 47 == 0) {
            rast_id[p] = num_tris + 3; // out of range
        } else {
            rast_id[p] = 1 + (p * 13 + 7) % num_tris;
        }
        rast_u[p] = next_f() * 0.5f;
        rast_v[p] = next_f() * 0.5f;
        for (int32_t c = 0; c < C; ++c) {
            d_img[c * N + p] = (next_f() - 0.5f) * 2.0f;
        }
    }

    std::vector<float> du_s, dv_s, dattr_s;
    std::vector<double> du_ref, dv_ref, dattr_ref;
    iv05::simulate_bwd_v05_fp32(r_sim.plan, rast_u, rast_v, rast_id, d_img, tri_attr, &du_s, &dv_s, &dattr_s);
    iv05::oracle_bwd_fp64(N, num_tris, C, stride, rast_u, rast_v, rast_id, d_img, tri_attr, &du_ref, &dv_ref, &dattr_ref);

    double worst_abs = 0.0;
    for (int32_t p = 0; p < N; ++p) {
        check(std::isfinite(du_s[p]) && std::isfinite(dv_s[p]), "d_u/d_v finite");
        if (rast_id[p] < 1 || rast_id[p] > num_tris) {
            check(du_s[p] == 0.0f && dv_s[p] == 0.0f, "uncovered pixel gradient is zero");
        }
        const double eu = std::abs(static_cast<double>(du_s[p]) - du_ref[p]);
        const double ev = std::abs(static_cast<double>(dv_s[p]) - dv_ref[p]);
        worst_abs = std::max(worst_abs, std::max(eu, ev));
        check(eu <= 1e-6 + 1e-4 * std::abs(du_ref[p]), "d_u matches FP64 oracle");
        check(ev <= 1e-6 + 1e-4 * std::abs(dv_ref[p]), "d_v matches FP64 oracle");
    }
    for (size_t i = 0; i < dattr_s.size(); ++i) {
        check(std::isfinite(dattr_s[i]), "d_attr finite");
        const double ea = std::abs(static_cast<double>(dattr_s[i]) - dattr_ref[i]);
        worst_abs = std::max(worst_abs, ea);
        check(ea <= 1e-5 + 1e-4 * std::abs(dattr_ref[i]), "d_attr matches FP64 oracle");
    }
    std::printf("interpolate_v05 FP32 vs FP64 oracle (numTris=%d, C=%d): worst_abs=%.3e\n",
                num_tris, C, worst_abs);
}

static void test_v06_step2_ub_and_storage_dtypes() {
    const int32_t dtypes[] = {v05::kStorageFp32, v05::kStorageBf16, v05::kStorageFp16};
    const int32_t channels[] = {1, 3, 4, 8, 16};
    for (int32_t sd : dtypes) {
        for (int32_t c : channels) {
            for (bool need_uv : {true, false}) {
                v05::Limits lim;
                lim.storage_dtype = sd;
                lim.need_grad_uv = need_uv;
                auto r = v05::build_plan(2048, 2304, c, 8 * 512 * 512, v04::kWrap, lim);
                check(r.ok(), "v06 plan ok for C in {1,3,4,8,16} and storage_dtype");
                check(r.plan.ub_report.fits, "v06 UB budget <= 224 KiB");
                check(r.plan.ub_report.bwd_fine_no_uv_ub_bytes < r.plan.ub_report.bwd_fine_ub_bytes || !need_uv,
                      "need_grad_uv=false saves UB");
                if (c == 16) {
                    check(r.plan.fwd_vec_len == 64, "C=16 uses Adaptive VecLen=64");
                } else {
                    check(r.plan.fwd_vec_len == 256 || r.plan.fwd_vec_len == 64, "Adaptive VecLen valid");
                }
                if (sd != v05::kStorageFp32) {
                    check((r.plan.tile_elems % 256) == 0, "16-bit tile_elems 512B aligned (256 elems)");
                }
            }
        }
    }
    // Fail-closed C=32
    v05::Limits lim32;
    lim32.storage_dtype = v05::kStorageBf16;
    auto r32 = v05::build_plan(512, 512, 32, 65536, v04::kWrap, lim32);
    check(!r32.ok() && std::string(r32.message) == "TRILINEAR_V05_UB_BUDGET_EXCEEDED",
          "C=32 fails closed on UB budget");
}

static void test_wrap_single_tile_halo_neighbors() {
    v05::Limits limits;
    limits.coarse_budget_bytes = 0;
    for (auto shape : {std::pair<int32_t, int32_t>{1, 1}, {1, 33}, {33, 1}, {33, 33}}) {
        auto r = v05::build_plan(shape.first, shape.second, 1, 8, v04::kWrap, limits);
        check(r.ok(), "wrap plan built");
        if (!r.ok()) continue;
        for (const auto& tile : r.plan.fine_tiles) {
            check(tile.left_tile >= 0 && tile.top_tile >= 0 && tile.topleft_tile >= 0,
                  "wrap halo neighbors exist including self");
            const auto& meta = r.plan.meta[tile.level];
            if (meta.ntx == 1) check(r.plan.fine_tiles[tile.left_tile].tx == tile.tx, "single x tile wraps to self");
            if (meta.nty == 1) check(r.plan.fine_tiles[tile.top_tile].ty == tile.ty, "single y tile wraps to self");
        }
    }
}

int main() {
    test_wrap_single_tile_halo_neighbors();
    test_general_channels_and_ub_budgets();
    test_large_atlases_multipass_binning();
    test_interpolate_bwd_gt_32_tris();
    test_v06_step2_ub_and_storage_dtypes();
    if (failures == 0) {
        std::printf("V05_STEP1_PLAN_TESTS_OK\n");
        return 0;
    }
    std::fprintf(stderr, "V05_STEP1_PLAN_TESTS_FAILED: %d\n", failures);
    return 1;
}
