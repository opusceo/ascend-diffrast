// Host-only deterministic tests for the V03 mipmap planner.
//
// These tests do not execute an Ascend C kernel and do not touch an NPU. They
// verify the exact integer area weights, level dimensions, tap bounds, buffer
// accounting and the mathematical invariants that the kernels must preserve.

#include "../mipmap_plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace mip = ascend_diffrast::mipmap;

static int failures = 0;

static uint32_t lcg(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

static void check(bool condition, const std::string& what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

static void check_near(float got, double want, double tol, const std::string& what) {
    if (!(std::fabs(static_cast<double>(got) - want) <= tol)) {
        std::fprintf(stderr, "FAIL: %s got %.9g want %.9g tol %.3g\n", what.c_str(),
                     static_cast<double>(got), want, tol);
        ++failures;
    }
}

static void check_axis(const mip::AxisPlan& axis, int32_t n, int32_t m) {
    check(axis.in_size == n, "axis input size");
    check(axis.out_size == m, "axis output size");
    check(axis.den == static_cast<uint32_t>(n), "axis denominator");
    check(axis.first.size() == static_cast<size_t>(m), "axis first length");
    check(axis.num.size() == static_cast<size_t>(m) * mip::kMaxTaps, "axis num length");
    check(axis.count.size() == static_cast<size_t>(m), "axis count length");
    for (int32_t j = 0; j < m; ++j) {
        const uint32_t count = axis.count[static_cast<size_t>(j)];
        check(count >= 1 && count <= static_cast<uint32_t>(mip::kMaxTaps), "axis tap count in [1,3]");
        const int32_t first = axis.first[static_cast<size_t>(j)];
        check(first >= 0, "axis first non-negative");
        check(first + static_cast<int32_t>(count) <= n, "axis taps stay inside the input");
        uint64_t sum = 0;
        for (uint32_t k = 0; k < count; ++k) {
            const uint32_t value = axis.num[static_cast<size_t>(j) * mip::kMaxTaps + k];
            check(value > 0, "axis used weight is positive");
            sum += value;
        }
        check(sum == axis.den, "axis weights sum exactly to the denominator");
    }

    check(axis.inv_out.size() == static_cast<size_t>(n) * mip::kMaxInverseTaps, "inverse out length");
    check(axis.inv_num.size() == static_cast<size_t>(n) * mip::kMaxInverseTaps, "inverse num length");
    check(axis.inv_count.size() == static_cast<size_t>(n), "inverse count length");

    std::vector<int> seen(static_cast<size_t>(m) * static_cast<size_t>(n), 0);
    for (int32_t j = 0; j < m; ++j) {
        const uint32_t taps = axis.count[static_cast<size_t>(j)];
        const int32_t first = axis.first[static_cast<size_t>(j)];
        for (uint32_t k = 0; k < taps; ++k) {
            const int32_t i = first + static_cast<int32_t>(k);
            seen[static_cast<size_t>(j) * n + i] += 1;
        }
    }
    for (int32_t i = 0; i < n; ++i) {
        const uint32_t inv_count = axis.inv_count[static_cast<size_t>(i)];
        check(inv_count >= 1 && inv_count <= static_cast<uint32_t>(mip::kMaxInverseTaps),
              "inverse tap count is 1 or 2");
        for (uint32_t k = 0; k < inv_count; ++k) {
            const int32_t j = axis.inv_out[static_cast<size_t>(i) * mip::kMaxInverseTaps + k];
            check(j >= 0 && j < m, "inverse output index in range");
            check(seen[static_cast<size_t>(j) * n + i] == 1, "forward non-zero has exactly one inverse entry");
        }
    }
    // Every forward non-zero is covered by exactly one inverse entry.
    for (int32_t j = 0; j < m; ++j) {
        const uint32_t taps = axis.count[static_cast<size_t>(j)];
        const int32_t first = axis.first[static_cast<size_t>(j)];
        for (uint32_t k = 0; k < taps; ++k) {
            const int32_t i = first + static_cast<int32_t>(k);
            bool found = false;
            for (uint32_t q = 0; q < axis.inv_count[static_cast<size_t>(i)]; ++q) {
                if (axis.inv_out[static_cast<size_t>(i) * mip::kMaxInverseTaps + q] == j) {
                    found = true;
                    check(axis.inv_num[static_cast<size_t>(i) * mip::kMaxInverseTaps + q] ==
                              axis.num[static_cast<size_t>(j) * mip::kMaxTaps + k],
                          "inverse weight equals the forward weight");
                }
            }
            check(found, "inverse entry exists for every forward tap");
        }
    }
}

static std::vector<float> apply_axis(const std::vector<float>& input, int32_t lines, int32_t n,
                                     const mip::AxisPlan& axis, int32_t m) {
    std::vector<float> out(static_cast<size_t>(lines) * m, 0.0f);
    for (int32_t line = 0; line < lines; ++line) {
        for (int32_t j = 0; j < m; ++j) {
            const uint32_t count = axis.count[static_cast<size_t>(j)];
            const int32_t first = axis.first[static_cast<size_t>(j)];
            float acc = 0.0f;
            for (uint32_t k = 0; k < count; ++k) {
                const uint32_t num = axis.num[static_cast<size_t>(j) * mip::kMaxTaps + k];
                const float weight = static_cast<float>(num) / static_cast<float>(axis.den);
                acc += input[static_cast<size_t>(line) * n + first + k] * weight;
            }
            out[static_cast<size_t>(line) * m + j] = acc;
        }
    }
    return out;
}

static std::vector<float> apply_level(const std::vector<float>& tex, const mip::LevelPlan& plan) {
    // tex [3, H, W] -> horizontal [3, H, OW] -> vertical [3, OH, OW]
    const int32_t H = plan.in_h;
    const int32_t W = plan.in_w;
    const int32_t OW = plan.out_w;
    std::vector<float> horizontal(static_cast<size_t>(3) * H * OW, 0.0f);
    for (int32_t c = 0; c < 3; ++c) {
        std::vector<float> channel(static_cast<size_t>(H) * W);
        for (int32_t y = 0; y < H; ++y) {
            for (int32_t x = 0; x < W; ++x) {
                channel[static_cast<size_t>(y) * W + x] = tex[(static_cast<size_t>(c) * H + y) * W + x];
            }
        }
        const auto reduced = apply_axis(channel, H, W, plan.width, OW);
        for (int32_t y = 0; y < H; ++y) {
            for (int32_t x = 0; x < OW; ++x) {
                horizontal[(static_cast<size_t>(c) * H + y) * OW + x] = reduced[static_cast<size_t>(y) * OW + x];
            }
        }
    }

    // Treat each channel as lines over the height axis.
    std::vector<float> out(static_cast<size_t>(3) * plan.out_h * OW, 0.0f);
    for (int32_t c = 0; c < 3; ++c) {
        const std::vector<float> channel(horizontal.begin() + static_cast<std::ptrdiff_t>(c) * H * OW,
                                         horizontal.begin() + static_cast<std::ptrdiff_t>((c + 1) * H * OW));
        // The height reduction is per output column: each output row is a
        // weighted sum of at most three input rows, never a 1-D line filter.
        for (int32_t x = 0; x < OW; ++x) {
            for (int32_t j = 0; j < plan.out_h; ++j) {
                const uint32_t count = plan.height.count[static_cast<size_t>(j)];
                const int32_t first = plan.height.first[static_cast<size_t>(j)];
                float acc = 0.0f;
                for (uint32_t k = 0; k < count; ++k) {
                    const uint32_t num = plan.height.num[static_cast<size_t>(j) * mip::kMaxTaps + k];
                    const float weight = static_cast<float>(num) / static_cast<float>(plan.height.den);
                    acc += channel[static_cast<size_t>(first + static_cast<int32_t>(k)) * OW + x] * weight;
                }
                out[(static_cast<size_t>(c) * plan.out_h + j) * OW + x] = acc;
            }
        }
    }
    return out;
}

static std::vector<float> apply_level_backward(const std::vector<float>& grad_out, const mip::LevelPlan& plan) {
    const int32_t H = plan.in_h;
    const int32_t W = plan.in_w;
    const int32_t OW = plan.out_w;
    const int32_t OH = plan.out_h;

    // Vertical adjoint: [3, OH, OW] -> [3, H, OW], gather per target element.
    std::vector<float> d_workspace(static_cast<size_t>(3) * H * OW, 0.0f);
    for (int32_t c = 0; c < 3; ++c) {
        for (int32_t i = 0; i < H; ++i) {
            const uint32_t count = plan.height.inv_count[static_cast<size_t>(i)];
            for (int32_t x = 0; x < OW; ++x) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < count; ++k) {
                    const int32_t j = plan.height.inv_out[static_cast<size_t>(i) * mip::kMaxInverseTaps + k];
                    const uint32_t num = plan.height.inv_num[static_cast<size_t>(i) * mip::kMaxInverseTaps + k];
                    const float weight = static_cast<float>(num) / static_cast<float>(plan.height.den);
                    acc += grad_out[(static_cast<size_t>(c) * OH + j) * OW + x] * weight;
                }
                d_workspace[(static_cast<size_t>(c) * H + i) * OW + x] = acc;
            }
        }
    }

    // Horizontal adjoint: [3, H, OW] -> [3, H, W].
    std::vector<float> d_input(static_cast<size_t>(3) * H * W, 0.0f);
    for (int32_t c = 0; c < 3; ++c) {
        for (int32_t y = 0; y < H; ++y) {
            for (int32_t i = 0; i < W; ++i) {
                const uint32_t count = plan.width.inv_count[static_cast<size_t>(i)];
                float acc = 0.0f;
                for (uint32_t k = 0; k < count; ++k) {
                    const int32_t j = plan.width.inv_out[static_cast<size_t>(i) * mip::kMaxInverseTaps + k];
                    const uint32_t num = plan.width.inv_num[static_cast<size_t>(i) * mip::kMaxInverseTaps + k];
                    const float weight = static_cast<float>(num) / static_cast<float>(plan.width.den);
                    acc += d_workspace[(static_cast<size_t>(c) * H + y) * OW + j] * weight;
                }
                d_input[(static_cast<size_t>(c) * H + y) * W + i] = acc;
            }
        }
    }
    return d_input;
}

static void test_known_weights() {
    mip::AxisPlan axis;
    const char* why = nullptr;

    check(mip::plan_axis_area(1, 1, &axis, &why) == mip::PlanStatus::Ok, "1 -> 1 plan");
    check_axis(axis, 1, 1);
    check(axis.count[0] == 1 && axis.first[0] == 0 && axis.num[0] == 1, "1 -> 1 weight");

    check(mip::plan_axis_area(2, 1, &axis, &why) == mip::PlanStatus::Ok, "2 -> 1 plan");
    check_axis(axis, 2, 1);
    check(axis.count[0] == 2, "2 -> 1 count");
    check(axis.num[0] == 1 && axis.num[1] == 1, "2 -> 1 exact weights");

    check(mip::plan_axis_area(3, 2, &axis, &why) == mip::PlanStatus::Ok, "3 -> 2 plan");
    check_axis(axis, 3, 2);
    check(axis.first[0] == 0 && axis.count[0] == 2 && axis.num[0] == 2 && axis.num[1] == 1,
          "3 -> 2 j=0 weights 2/3, 1/3");
    check(axis.first[1] == 1 && axis.count[1] == 2 && axis.num[3] == 1 && axis.num[4] == 2,
          "3 -> 2 j=1 weights 1/3, 2/3");

    check(mip::plan_axis_area(5, 3, &axis, &why) == mip::PlanStatus::Ok, "5 -> 3 plan");
    check_axis(axis, 5, 3);
    check(axis.count[0] == 2 && axis.num[0] == 3 && axis.num[1] == 2, "5 -> 3 j=0 weights 3/5, 2/5");
    check(axis.count[1] == 3 && axis.num[3] == 1 && axis.num[4] == 3 && axis.num[5] == 1,
          "5 -> 3 j=1 weights 1/5, 3/5, 1/5");
    check(axis.count[2] == 2 && axis.num[6] == 2 && axis.num[7] == 3, "5 -> 3 j=2 weights 2/5, 3/5");

    check(mip::plan_axis_area(17, 9, &axis, &why) == mip::PlanStatus::Ok, "17 -> 9 plan");
    check_axis(axis, 17, 9);

    // The planner is for the halving transition only; a wider output is not a
    // mipmap level and must be rejected rather than silently mis-weighted.
    check(mip::plan_axis_area(5, 2, &axis, &why) != mip::PlanStatus::Ok, "non-halving output rejected");
}

static void test_inverse_max_contributions() {
    // Mathematical bound: the forward output interval is n/m in [1, 2), so an
    // input texel of length 1 intersects at most two output intervals. Check
    // every transition through 2049 input texels, not just the test matrix.
    for (int32_t n = 1; n <= 2049; ++n) {
        const int32_t m = (n + 1) / 2;
        mip::AxisPlan axis;
        const char* why = nullptr;
        const auto status = mip::plan_axis_area(n, m, &axis, &why);
        check(status == mip::PlanStatus::Ok, std::string("inverse axis plan ") + std::to_string(n) + ": " +
                                                   (why != nullptr ? why : ""));
        if (status != mip::PlanStatus::Ok) {
            continue;
        }
        uint64_t forward_nonzeros = 0;
        uint64_t inverse_nonzeros = 0;
        for (int32_t j = 0; j < m; ++j) {
            forward_nonzeros += axis.count[static_cast<size_t>(j)];
        }
        for (int32_t i = 0; i < n; ++i) {
            const uint32_t count = axis.inv_count[static_cast<size_t>(i)];
            check(count >= 1 && count <= static_cast<uint32_t>(mip::kMaxInverseTaps),
                  "inverse count is 1..2 for every input texel");
            inverse_nonzeros += count;
        }
        check(forward_nonzeros == inverse_nonzeros, "transpose preserves the number of non-zeros");
    }
}

static void test_dimensions_and_limits() {
    const int32_t sizes[][2] = {
        {1, 1}, {1, 17}, {17, 1}, {2, 2}, {3, 5}, {7, 9}, {8, 8},
        {63, 65}, {255, 257}, {511, 513}, {1023, 1025},
    };
    for (const auto& size : sizes) {
        const auto result = mip::plan_level(size[0], size[1]);
        check(result.ok(), std::string("plan ok for ") + std::to_string(size[0]) + "x" + std::to_string(size[1]) +
                                ": " + result.message);
        if (!result.ok()) {
            continue;
        }
        const auto& plan = result.plan;
        check(plan.out_h == (size[0] + 1) / 2, "ceil(H/2)");
        check(plan.out_w == (size[1] + 1) / 2, "ceil(W/2)");
        check(plan.height.den == static_cast<uint32_t>(plan.in_h), "height denominator");
        check(plan.width.den == static_cast<uint32_t>(plan.in_w), "width denominator");
        check(plan.horizontal_elems == static_cast<uint64_t>(3) * plan.in_h * plan.out_w, "workspace element count");
        check(plan.output_elems == static_cast<uint64_t>(3) * plan.out_h * plan.out_w, "output element count");
        check(plan.workspace_bytes >= plan.horizontal_elems * sizeof(float), "workspace bytes cover the intermediate");
        check(plan.workspace_bytes % 64 == 0, "workspace is 64-byte aligned");
        check(plan.table_bytes == plan.height.table_bytes() + plan.width.table_bytes() +
                                     plan.height.inverse_table_bytes() + plan.width.inverse_table_bytes(),
              "table byte accounting includes the inverse maps");
        check_axis(plan.height, plan.in_h, plan.out_h);
        check_axis(plan.width, plan.in_w, plan.out_w);
    }

    check(!mip::plan_level(0, 4).ok(), "zero height rejected");
    check(!mip::plan_level(4, 0).ok(), "zero width rejected");
    check(!mip::plan_level(-1, 4).ok(), "negative height rejected");
    check(!mip::plan_level(2, 2, mip::PlanLimits{1, mip::kDefaultMaxElements, mip::kDefaultMaxWorkspaceBytes}).ok(),
          "max_dim limit enforced");
    check(!mip::plan_level(40000, 40000, mip::PlanLimits{100000, 100, mip::kDefaultMaxWorkspaceBytes}).ok(),
          "max_elements limit enforced");
    check(!mip::plan_level(1024, 1024, mip::PlanLimits{mip::kDefaultMaxDim, mip::kDefaultMaxElements, 1024}).ok(),
          "max_workspace limit enforced");
}

static void test_math_invariants() {
    for (const auto& size : std::vector<std::pair<int32_t, int32_t>>{{1, 1}, {3, 5}, {7, 9}, {63, 65}, {255, 257}}) {
        const auto result = mip::plan_level(size.first, size.second);
        check(result.ok(), "invariant plan ok");
        if (!result.ok()) {
            continue;
        }
        const auto& plan = result.plan;
        const size_t n = static_cast<size_t>(3) * plan.in_h * plan.in_w;
        std::vector<float> constant(n, 2.5f);
        const auto constant_out = apply_level(constant, plan);
        for (float value : constant_out) {
            check_near(value, 2.5, 2e-6, "constant texture is preserved");
        }

        std::vector<float> linear(n);
        for (int32_t c = 0; c < 3; ++c) {
            for (int32_t y = 0; y < plan.in_h; ++y) {
                for (int32_t x = 0; x < plan.in_w; ++x) {
                    linear[(static_cast<size_t>(c) * plan.in_h + y) * plan.in_w + x] =
                        0.25f * static_cast<float>(c) + 0.5f * (static_cast<float>(y) + 0.5f) +
                        0.125f * (static_cast<float>(x) + 0.5f);
                }
            }
        }
        const auto linear_out = apply_level(linear, plan);
        double sum_in = 0.0;
        double sum_out = 0.0;
        for (float v : linear) sum_in += v;
        for (float v : linear_out) sum_out += v;
        const double mean_in = sum_in / static_cast<double>(linear.size());
        const double mean_out = sum_out / static_cast<double>(linear_out.size());
        check_near(static_cast<float>(mean_out), mean_in, 2e-6, "global mean is preserved");
        for (int32_t c = 0; c < 3; ++c) {
            for (int32_t y = 0; y < plan.out_h; ++y) {
                for (int32_t x = 0; x < plan.out_w; ++x) {
                    // Exact area-weighted average of the same linear samples,
                    // evaluated in double. The area filter is exact for a
                    // piecewise-constant texture; a cropped texel at the edge
                    // makes this differ from f(interval centre), so compare
                    // against the filter itself rather than an idealised value.
                    double want = 0.0;
                    for (uint32_t ky = 0; ky < plan.height.count[static_cast<size_t>(y)]; ++ky) {
                        const int32_t iy = plan.height.first[static_cast<size_t>(y)] + static_cast<int32_t>(ky);
                        const double wy = static_cast<double>(plan.height.num[static_cast<size_t>(y) * mip::kMaxTaps + ky]) /
                                          static_cast<double>(plan.height.den);
                        for (uint32_t kx = 0; kx < plan.width.count[static_cast<size_t>(x)]; ++kx) {
                            const int32_t ix = plan.width.first[static_cast<size_t>(x)] + static_cast<int32_t>(kx);
                            const double wx = static_cast<double>(plan.width.num[static_cast<size_t>(x) * mip::kMaxTaps + kx]) /
                                              static_cast<double>(plan.width.den);
                            want += wy * wx * (0.25 * c + 0.5 * (static_cast<double>(iy) + 0.5) +
                                               0.125 * (static_cast<double>(ix) + 0.5));
                        }
                    }
                    const float got = linear_out[(static_cast<size_t>(c) * plan.out_h + y) * plan.out_w + x];
                    check_near(got, want, 2e-6 + 2e-6 * std::fabs(want),
                               "linear gradient matches the exact area filter");
                }
            }
        }
    }
}

static void test_inverse_map_and_adjoint() {
    const std::vector<std::pair<int32_t, int32_t>> sizes = {
        {1, 1}, {1, 17}, {17, 1}, {2, 2}, {3, 5}, {7, 9}, {8, 8}, {63, 65}, {255, 257},
    };
    for (const auto& size : sizes) {
        const auto result = mip::plan_level(size.first, size.second);
        check(result.ok(), "backward plan ok");
        if (!result.ok()) {
            continue;
        }
        const auto& plan = result.plan;
        // The inverse map is the exact transpose of the forward sparse table:
        // every input has 1..2 outputs and every forward non-zero is present.
        check_axis(plan.height, plan.in_h, plan.out_h);
        check_axis(plan.width, plan.in_w, plan.out_w);

        const size_t in_n = static_cast<size_t>(3) * plan.in_h * plan.in_w;
        const size_t out_n = static_cast<size_t>(3) * plan.out_h * plan.out_w;
        std::vector<float> input(in_n);
        std::vector<float> grad_out(out_n);
        uint32_t state = 0x56300002u + static_cast<uint32_t>(size.first * 131 + size.second);
        for (float& v : input) {
            v = static_cast<float>(static_cast<int32_t>(lcg(state) % 20001) - 10000) / 10000.0f;
        }
        for (float& v : grad_out) {
            v = static_cast<float>(static_cast<int32_t>(lcg(state) % 20001) - 10000) / 10000.0f;
        }

        const auto output = apply_level(input, plan);
        const auto d_input = apply_level_backward(grad_out, plan);

        // Adjoint identity <g, A x> = <A^T g, x> in FP64.
        double lhs = 0.0;
        double rhs = 0.0;
        for (size_t i = 0; i < output.size(); ++i) {
            lhs += static_cast<double>(grad_out[i]) * static_cast<double>(output[i]);
        }
        for (size_t i = 0; i < input.size(); ++i) {
            rhs += static_cast<double>(d_input[i]) * static_cast<double>(input[i]);
        }
        const double scale = std::max(1.0, std::max(std::fabs(lhs), std::fabs(rhs)));
        check(std::fabs(lhs - rhs) <= 3e-5 * scale, "adjoint identity holds within FP32 accumulation");

        // The backward values must be the exact transpose of the forward
        // filter, not merely dot-product compatible.
        double max_err = 0.0;
        for (int32_t c = 0; c < 3; ++c) {
            for (int32_t y = 0; y < plan.in_h; ++y) {
                for (int32_t i = 0; i < plan.in_w; ++i) {
                    double want = 0.0;
                    for (uint32_t k = 0; k < plan.width.inv_count[static_cast<size_t>(i)]; ++k) {
                        const int32_t j = plan.width.inv_out[static_cast<size_t>(i) * mip::kMaxInverseTaps + k];
                        const double wx = static_cast<double>(
                                              plan.width.inv_num[static_cast<size_t>(i) * mip::kMaxInverseTaps + k]) /
                                          static_cast<double>(plan.width.den);
                        for (uint32_t q = 0; q < plan.height.inv_count[static_cast<size_t>(y)]; ++q) {
                            const int32_t jy = plan.height.inv_out[static_cast<size_t>(y) * mip::kMaxInverseTaps + q];
                            const double wy = static_cast<double>(
                                                  plan.height.inv_num[static_cast<size_t>(y) * mip::kMaxInverseTaps + q]) /
                                              static_cast<double>(plan.height.den);
                            want += wx * wy * grad_out[(static_cast<size_t>(c) * plan.out_h + jy) * plan.out_w + j];
                        }
                    }
                    const float got = d_input[(static_cast<size_t>(c) * plan.in_h + y) * plan.in_w + i];
                    max_err = std::max(max_err, std::fabs(static_cast<double>(got) - want));
                }
            }
        }
        check(max_err <= 2e-6 * std::max(1.0, static_cast<double>(grad_out.size())), "backward matches the sparse transpose");

        // Constant output loss: d_input is the column sum of the forward area
        // matrix, which is not a constant for NPOT levels.
        std::vector<float> ones(out_n, 1.0f);
        const auto d_const = apply_level_backward(ones, plan);
        for (int32_t c = 0; c < 3; ++c) {
            for (int32_t y = 0; y < plan.in_h; ++y) {
                for (int32_t i = 0; i < plan.in_w; ++i) {
                    double want = 0.0;
                    for (uint32_t k = 0; k < plan.width.inv_count[static_cast<size_t>(i)]; ++k) {
                        const double wx = static_cast<double>(
                                              plan.width.inv_num[static_cast<size_t>(i) * mip::kMaxInverseTaps + k]) /
                                          static_cast<double>(plan.width.den);
                        for (uint32_t q = 0; q < plan.height.inv_count[static_cast<size_t>(y)]; ++q) {
                            const double wy = static_cast<double>(
                                                  plan.height.inv_num[static_cast<size_t>(y) * mip::kMaxInverseTaps + q]) /
                                              static_cast<double>(plan.height.den);
                            want += wx * wy;
                        }
                    }
                    const float got = d_const[(static_cast<size_t>(c) * plan.in_h + y) * plan.in_w + i];
                    check_near(got, want, 2e-6, "constant output loss gives the exact column sum");
                }
            }
        }

        // One non-zero output impulse spreads only to its own forward taps.
        std::vector<float> impulse(out_n, 0.0f);
        impulse[(static_cast<size_t>(1) * plan.out_h + plan.out_h / 2) * plan.out_w + plan.out_w / 2] = 1.0f;
        const auto d_impulse = apply_level_backward(impulse, plan);
        double impulse_sum = 0.0;
        for (float v : d_impulse) impulse_sum += v;
        check_near(static_cast<float>(impulse_sum), 1.0, 2e-6, "unit output impulse has unit total gradient");
    }
}

static void test_level_sequence() {
    const auto sizes = mip::level_sizes(255, 257);
    check(sizes.front() == std::make_pair(255, 257), "level sequence starts at the base");
    check(sizes.back() == std::make_pair(1, 1), "level sequence ends at 1x1");
    for (size_t i = 1; i < sizes.size(); ++i) {
        check(sizes[i].first == (sizes[i - 1].first + 1) / 2, "height sequence halves with ceil");
        check(sizes[i].second == (sizes[i - 1].second + 1) / 2, "width sequence halves with ceil");
    }
    const auto limited = mip::level_sizes(255, 257, 4);
    check(limited.size() == 4, "max_levels is honored");
}

int main() {
    test_known_weights();
    test_inverse_max_contributions();
    test_dimensions_and_limits();
    test_math_invariants();
    test_inverse_map_and_adjoint();
    test_level_sequence();
    if (failures != 0) {
        std::fprintf(stderr, "MIPMAP_PLAN_TESTS_FAILED: %d\n", failures);
        return 1;
    }
    std::printf("MIPMAP_PLAN_TESTS_OK\n");
    return 0;
}
