// V03-NATIVE-01 NPU benchmark for the area-weighted NPOT mipmap forward.
//
// Prepared, not executed in the implementation stage. Running it allocates an
// NPU and therefore requires an explicit owner approval. It measures the
// horizontal pass, the vertical pass, one complete level, a complete pyramid,
// launch overhead, workspace/table bytes and the FP32 error against a host FP64
// exact-area oracle with explicit stream synchronisation, warmup and repeats.

#include "acl/acl.h"
#include "mipmap_plan.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace mip = ascend_diffrast::mipmap;

extern "C" void launch_mipmap_horizontal_area(
    void* stream, uint32_t blockDim, uint8_t* in_gm, uint8_t* workspace_gm,
    uint8_t* first_gm, uint8_t* num_gm, uint8_t* count_gm,
    int32_t H, int32_t W, int32_t OW, uint32_t den);
extern "C" void launch_mipmap_vertical_area(
    void* stream, uint32_t blockDim, uint8_t* workspace_gm, uint8_t* out_gm,
    uint8_t* first_gm, uint8_t* num_gm, uint8_t* count_gm,
    int32_t H, int32_t OW, int32_t OH, uint32_t den);
extern "C" void mipmap_level_do(
    void* stream, uint32_t blockDim, uint8_t* in_gm, uint8_t* workspace_gm, uint8_t* out_gm,
    uint8_t* width_first_gm, uint8_t* width_num_gm, uint8_t* width_count_gm,
    uint8_t* height_first_gm, uint8_t* height_num_gm, uint8_t* height_count_gm,
    int32_t H, int32_t W, int32_t OH, int32_t OW, uint32_t width_den, uint32_t height_den);

template <typename Fn>
static double median_ms(aclrtStream stream, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) {
        fn();
        aclrtSynchronizeStream(stream);
    }
    std::vector<double> samples(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        aclrtSynchronizeStream(stream);
        const auto t1 = std::chrono::steady_clock::now();
        samples[static_cast<size_t>(i)] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    std::sort(samples.begin(), samples.end());
    return samples[static_cast<size_t>(iters / 2)];
}

static uint32_t lcg(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

static std::vector<float> make_texture(int32_t h, int32_t w, int pattern) {
    std::vector<float> tex(static_cast<size_t>(3) * h * w);
    uint32_t state = 0x56300001u + static_cast<uint32_t>(h * 131 + w);
    for (int32_t c = 0; c < 3; ++c) {
        for (int32_t y = 0; y < h; ++y) {
            for (int32_t x = 0; x < w; ++x) {
                float value = 0.0f;
                if (pattern == 0) {
                    value = 1.0f;
                } else if (pattern == 1) {
                    value = static_cast<float>(0.5 * (y + 0.5) + 0.125 * (x + 0.5) + 0.25 * c);
                } else if (pattern == 2) {
                    value = ((x + y + c) & 1) ? 1.0f : -1.0f;
                } else {
                    value = static_cast<float>(static_cast<int32_t>(lcg(state) % 20001) - 10000) / 10000.0f;
                }
                tex[(static_cast<size_t>(c) * h + y) * w + x] = value;
            }
        }
    }
    return tex;
}

static std::vector<double> oracle_level(const std::vector<float>& tex, const mip::LevelPlan& plan) {
    const int32_t H = plan.in_h;
    const int32_t W = plan.in_w;
    const int32_t OW = plan.out_w;
    std::vector<double> horizontal(static_cast<size_t>(3) * H * OW, 0.0);
    for (int32_t c = 0; c < 3; ++c) {
        for (int32_t y = 0; y < H; ++y) {
            for (int32_t j = 0; j < OW; ++j) {
                const uint32_t count = plan.width.count[static_cast<size_t>(j)];
                const int32_t first = plan.width.first[static_cast<size_t>(j)];
                double acc = 0.0;
                for (uint32_t k = 0; k < count; ++k) {
                    const double weight = static_cast<double>(plan.width.num[static_cast<size_t>(j) * mip::kMaxTaps + k]) /
                                          static_cast<double>(plan.width.den);
                    acc += weight * tex[(static_cast<size_t>(c) * H + y) * W + first + static_cast<int32_t>(k)];
                }
                horizontal[(static_cast<size_t>(c) * H + y) * OW + j] = acc;
            }
        }
    }
    std::vector<double> out(static_cast<size_t>(3) * plan.out_h * OW, 0.0);
    for (int32_t c = 0; c < 3; ++c) {
        for (int32_t j = 0; j < plan.out_h; ++j) {
            const uint32_t count = plan.height.count[static_cast<size_t>(j)];
            const int32_t first = plan.height.first[static_cast<size_t>(j)];
            for (int32_t x = 0; x < OW; ++x) {
                double acc = 0.0;
                for (uint32_t k = 0; k < count; ++k) {
                    const double weight = static_cast<double>(plan.height.num[static_cast<size_t>(j) * mip::kMaxTaps + k]) /
                                          static_cast<double>(plan.height.den);
                    acc += weight * horizontal[(static_cast<size_t>(c) * H + first + static_cast<int32_t>(k)) * OW + x];
                }
                out[(static_cast<size_t>(c) * plan.out_h + j) * OW + x] = acc;
            }
        }
    }
    return out;
}

struct DeviceLevel {
    uint8_t* in = nullptr;
    uint8_t* workspace = nullptr;
    uint8_t* out = nullptr;
    uint8_t* width_first = nullptr;
    uint8_t* width_num = nullptr;
    uint8_t* width_count = nullptr;
    uint8_t* height_first = nullptr;
    uint8_t* height_num = nullptr;
    uint8_t* height_count = nullptr;
    uint64_t in_bytes = 0;
    uint64_t workspace_bytes = 0;
    uint64_t out_bytes = 0;
    uint64_t table_bytes = 0;
};

static bool upload_u32(uint8_t** dst, const std::vector<uint32_t>& values) {
    const size_t bytes = values.size() * sizeof(uint32_t);
    if (aclrtMalloc(reinterpret_cast<void**>(dst), bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    return aclrtMemcpy(*dst, bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
}

static bool upload_i32(uint8_t** dst, const std::vector<int32_t>& values) {
    const size_t bytes = values.size() * sizeof(int32_t);
    if (aclrtMalloc(reinterpret_cast<void**>(dst), bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    return aclrtMemcpy(*dst, bytes, values.data(), bytes, ACL_MEMCPY_HOST_TO_DEVICE) == ACL_SUCCESS;
}

static bool alloc_level(const mip::LevelPlan& plan, const std::vector<float>& tex, DeviceLevel* d) {
    d->in_bytes = static_cast<uint64_t>(tex.size()) * sizeof(float);
    d->workspace_bytes = plan.workspace_bytes;
    d->out_bytes = plan.output_elems * sizeof(float);
    d->table_bytes = plan.table_bytes;
    if (aclrtMalloc(reinterpret_cast<void**>(&d->in), d->in_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(reinterpret_cast<void**>(&d->workspace), d->workspace_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS ||
        aclrtMalloc(reinterpret_cast<void**>(&d->out), d->out_bytes, ACL_MEM_MALLOC_HUGE_FIRST) != ACL_SUCCESS) {
        return false;
    }
    if (aclrtMemcpy(d->in, d->in_bytes, tex.data(), d->in_bytes, ACL_MEMCPY_HOST_TO_DEVICE) != ACL_SUCCESS) {
        return false;
    }
    return upload_i32(&d->width_first, plan.width.first) && upload_u32(&d->width_num, plan.width.num) &&
           upload_u32(&d->width_count, plan.width.count) && upload_i32(&d->height_first, plan.height.first) &&
           upload_u32(&d->height_num, plan.height.num) && upload_u32(&d->height_count, plan.height.count);
}

static void free_level(DeviceLevel* d) {
    if (d->in != nullptr) aclrtFree(d->in);
    if (d->workspace != nullptr) aclrtFree(d->workspace);
    if (d->out != nullptr) aclrtFree(d->out);
    if (d->width_first != nullptr) aclrtFree(d->width_first);
    if (d->width_num != nullptr) aclrtFree(d->width_num);
    if (d->width_count != nullptr) aclrtFree(d->width_count);
    if (d->height_first != nullptr) aclrtFree(d->height_first);
    if (d->height_num != nullptr) aclrtFree(d->height_num);
    if (d->height_count != nullptr) aclrtFree(d->height_count);
    *d = DeviceLevel{};
}

static void bench_one(aclrtStream stream, int32_t h, int32_t w, int pattern, int warmup, int iters,
                      const char* json_path) {
    const auto result = mip::plan_level(h, w);
    if (!result.ok()) {
        std::fprintf(stderr, "plan failed for %dx%d: %s\n", h, w, result.message);
        return;
    }
    const auto& plan = result.plan;
    const auto tex = make_texture(h, w, pattern);
    DeviceLevel d;
    if (!alloc_level(plan, tex, &d)) {
        std::fprintf(stderr, "device allocation failed for %dx%d\n", h, w);
        free_level(&d);
        return;
    }

    const double horizontal_ms = median_ms(stream, warmup, iters, [&]() {
        launch_mipmap_horizontal_area(stream, plan.block_dim, d.in, d.workspace, d.width_first, d.width_num,
                                      d.width_count, h, w, plan.out_w, plan.width.den);
    });
    const double vertical_ms = median_ms(stream, warmup, iters, [&]() {
        launch_mipmap_vertical_area(stream, plan.block_dim, d.workspace, d.out, d.height_first, d.height_num,
                                    d.height_count, h, plan.out_w, plan.out_h, plan.height.den);
    });
    const double level_ms = median_ms(stream, warmup, iters, [&]() {
        mipmap_level_do(stream, plan.block_dim, d.in, d.workspace, d.out, d.width_first, d.width_num,
                        d.width_count, d.height_first, d.height_num, d.height_count, h, w, plan.out_h, plan.out_w,
                        plan.width.den, plan.height.den);
    });

    std::vector<float> got(plan.output_elems);
    aclrtMemcpy(got.data(), d.out_bytes, d.out, d.out_bytes, ACL_MEMCPY_DEVICE_TO_HOST);
    const auto want = oracle_level(tex, plan);
    double max_abs = 0.0;
    double max_abs_input = 0.0;
    double sum_got = 0.0;
    double sum_want = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        max_abs = std::max(max_abs, std::fabs(static_cast<double>(got[i]) - want[i]));
        sum_got += got[i];
        sum_want += want[i];
    }
    for (float v : tex) {
        max_abs_input = std::max(max_abs_input, std::fabs(static_cast<double>(v)));
    }
    const double tolerance = 2.0 * (9.0 * std::pow(2.0, -24) / (1.0 - 9.0 * std::pow(2.0, -24))) *
                             std::max(1.0, max_abs_input) + 1e-6;
    const double mean_got = sum_got / static_cast<double>(got.size());
    const double mean_want = sum_want / static_cast<double>(want.size());

    std::printf("{\"kind\":\"level\",\"in\":[%d,%d],\"out\":[%d,%d],\"pattern\":%d,"
                "\"horizontal_ms\":%.6f,\"vertical_ms\":%.6f,\"level_ms\":%.6f,"
                "\"workspace_bytes\":%llu,\"table_bytes\":%llu,\"max_abs_error\":%.9e,"
                "\"mean_got\":%.9f,\"mean_want\":%.9f,\"tolerance\":%.9e}\n",
                h, w, plan.out_h, plan.out_w, pattern, horizontal_ms, vertical_ms, level_ms,
                static_cast<unsigned long long>(plan.workspace_bytes),
                static_cast<unsigned long long>(plan.table_bytes), max_abs, mean_got, mean_want, tolerance);
    if (json_path != nullptr) {
        FILE* f = std::fopen(json_path, "a");
        if (f != nullptr) {
            std::fprintf(f, "{\"kind\":\"level\",\"in\":[%d,%d],\"out\":[%d,%d],\"pattern\":%d,"
                            "\"horizontal_ms\":%.6f,\"vertical_ms\":%.6f,\"level_ms\":%.6f,"
                            "\"workspace_bytes\":%llu,\"table_bytes\":%llu,\"max_abs_error\":%.9e,"
                            "\"mean_got\":%.9f,\"mean_want\":%.9f,\"tolerance\":%.9e}\n",
                         h, w, plan.out_h, plan.out_w, pattern, horizontal_ms, vertical_ms, level_ms,
                         static_cast<unsigned long long>(plan.workspace_bytes),
                         static_cast<unsigned long long>(plan.table_bytes), max_abs, mean_got, mean_want,
                         tolerance);
            std::fclose(f);
        }
    }
    free_level(&d);
}

static void bench_pyramid(aclrtStream stream, int32_t h, int32_t w, int pattern, int warmup, int iters,
                          const char* json_path) {
    const auto sizes = mip::level_sizes(h, w);
    std::vector<mip::LevelPlan> plans;
    std::vector<DeviceLevel> levels;
    plans.reserve(sizes.size());
    levels.reserve(sizes.size());
    std::vector<float> tex = make_texture(h, w, pattern);
    double table_bytes = 0.0;
    double workspace_bytes = 0.0;
    for (size_t i = 0; i + 1 < sizes.size(); ++i) {
        const auto result = mip::plan_level(sizes[i].first, sizes[i].second);
        if (!result.ok()) {
            std::fprintf(stderr, "pyramid plan failed at level %zu: %s\n", i, result.message);
            for (auto& d : levels) free_level(&d);
            return;
        }
        plans.push_back(result.plan);
        table_bytes += static_cast<double>(result.plan.table_bytes);
        workspace_bytes += static_cast<double>(result.plan.workspace_bytes);
        DeviceLevel d;
        // For the first level use the real texture; lower levels use the
        // previous output copied on the host once (outside the timed region).
        if (alloc_level(result.plan, tex, &d)) {
            levels.push_back(d);
        } else {
            free_level(&d);
            for (auto& x : levels) free_level(&x);
            return;
        }
        // Execute this level once so the next level's input is the real output
        // of the previous level, not uninitialised device memory.
        mipmap_level_do(stream, result.plan.block_dim, d.in, d.workspace, d.out,
                        d.width_first, d.width_num, d.width_count,
                        d.height_first, d.height_num, d.height_count,
                        result.plan.in_h, result.plan.in_w, result.plan.out_h, result.plan.out_w,
                        result.plan.width.den, result.plan.height.den);
        aclrtSynchronizeStream(stream);
        std::vector<float> next(result.plan.output_elems);
        aclrtMemcpy(next.data(), result.plan.output_elems * sizeof(float), d.out,
                    result.plan.output_elems * sizeof(float), ACL_MEMCPY_DEVICE_TO_HOST);
        tex = next;
    }

    // Preload each level's input from the previous level's host result.
    // The preparation above already did this; measure the kernel sequence.
    const double pyramid_ms = median_ms(stream, warmup, iters, [&]() {
        for (size_t i = 0; i < plans.size(); ++i) {
            const auto& p = plans[i];
            mipmap_level_do(stream, p.block_dim, levels[i].in, levels[i].workspace, levels[i].out,
                            levels[i].width_first, levels[i].width_num, levels[i].width_count,
                            levels[i].height_first, levels[i].height_num, levels[i].height_count,
                            p.in_h, p.in_w, p.out_h, p.out_w, p.width.den, p.height.den);
        }
    });
    std::printf("{\"kind\":\"pyramid\",\"in\":[%d,%d],\"levels\":%zu,\"pyramid_ms\":%.6f,"
                "\"workspace_bytes\":%llu,\"table_bytes\":%llu}\n",
                h, w, plans.size() + 1, pyramid_ms,
                static_cast<unsigned long long>(workspace_bytes),
                static_cast<unsigned long long>(table_bytes));
    if (json_path != nullptr) {
        FILE* f = std::fopen(json_path, "a");
        if (f != nullptr) {
            std::fprintf(f, "{\"kind\":\"pyramid\",\"in\":[%d,%d],\"levels\":%zu,\"pyramid_ms\":%.6f,"
                            "\"workspace_bytes\":%llu,\"table_bytes\":%llu}\n",
                         h, w, plans.size() + 1, pyramid_ms,
                         static_cast<unsigned long long>(workspace_bytes),
                         static_cast<unsigned long long>(table_bytes));
            std::fclose(f);
        }
    }
    for (auto& d : levels) free_level(&d);
}

int main(int argc, char** argv) {
    const char* json_path = nullptr;
    int warmup = 5;
    int iters = 20;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--json") == 0) {
            json_path = argv[++i];
        } else if (std::strcmp(argv[i], "--warmup") == 0) {
            warmup = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--iters") == 0) {
            iters = std::atoi(argv[++i]);
        }
    }
    if (warmup < 1) warmup = 1;
    if (iters < 1) iters = 1;

    if (aclInit(nullptr) != ACL_SUCCESS) {
        std::fprintf(stderr, "MIPMAP_NPU_UNAVAILABLE: aclInit failed\n");
        return 2;
    }
    if (aclrtSetDevice(0) != ACL_SUCCESS) {
        std::fprintf(stderr, "MIPMAP_NPU_UNAVAILABLE: aclrtSetDevice failed\n");
        aclFinalize();
        return 2;
    }
    aclrtStream stream = nullptr;
    if (aclrtCreateStream(&stream) != ACL_SUCCESS) {
        std::fprintf(stderr, "MIPMAP_NPU_UNAVAILABLE: aclrtCreateStream failed\n");
        aclrtResetDevice(0);
        aclFinalize();
        return 2;
    }

    const int32_t sizes[][2] = {
        {1, 1}, {1, 17}, {17, 1}, {2, 2}, {3, 5}, {7, 9}, {8, 8},
        {63, 65}, {255, 257}, {511, 513}, {1023, 1025},
    };
    for (const auto& size : sizes) {
        bench_one(stream, size[0], size[1], 1, warmup, iters, json_path);
    }
    // One representative pyramid; the benchmark deliberately does not allocate
    // or launch any NPU work unless the owner runs it.
    bench_pyramid(stream, 255, 257, 1, warmup, iters, json_path);

    aclrtDestroyStream(stream);
    aclrtResetDevice(0);
    aclFinalize();
    return 0;
}
