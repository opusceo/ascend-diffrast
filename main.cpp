// Pure C++17 + AscendCL host runner, FP64 reference oracle, and latency benchmark (0% Python).

#include "acl/acl.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

extern void rasterize_do(
    uint32_t blockDim, void* stream, uint8_t* triParams, uint8_t* out, uint32_t H, uint32_t W, uint32_t numTris);
extern void rasterize_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* triParams,
    uint8_t* gxIn,
    uint8_t* gyIn,
    uint8_t* outSoA,
    uint32_t H,
    uint32_t W,
    uint32_t numTris,
    uint32_t enableCull);
extern void interpolate_fwd_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* rastSoA,
    uint8_t* triAttr,
    uint8_t* imgSoA,
    uint32_t H,
    uint32_t W,
    uint32_t numTris);
extern void interpolate_bwd_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* rastSoA,
    uint8_t* imgSoA,
    uint8_t* targetSoA,
    uint8_t* triAttr,
    uint8_t* dRastSoA,
    uint8_t* partialOut,
    uint32_t H,
    uint32_t W,
    uint32_t numTris);
extern void interpolate_bwd_from_dimg_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* rastSoA,
    uint8_t* dImgSoA,
    uint8_t* triAttr,
    uint8_t* dRastSoA,
    uint8_t* partialAttrOut,
    uint32_t H,
    uint32_t W,
    uint32_t numTris);
extern void rasterize_bwd_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* triParams,
    uint8_t* gxIn,
    uint8_t* gyIn,
    uint8_t* rastSoA,
    uint8_t* dRastSoA,
    uint8_t* partialTriGrad,
    uint32_t H,
    uint32_t W,
    uint32_t numTris);
extern void antialias_fwd_simd_do(
    uint32_t blockDim,
    void* stream,
    uint8_t* imgSoA,
    uint8_t* rastSoA,
    uint8_t* triParams,
    uint8_t* outImgSoA,
    uint32_t H,
    uint32_t W,
    uint32_t numTris);
extern void antialias_bwd_simd_do(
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
    uint32_t numTris);

#define CHECK_ACL(expr)                                                                         \
    do {                                                                                        \
        aclError _err = (expr);                                                                 \
        if (_err != ACL_SUCCESS) {                                                              \
            std::cerr << "ACL error " << _err << " at " << __FILE__ << ":" << __LINE__ << "\n"; \
            return 1;                                                                           \
        }                                                                                       \
    } while (0)

struct Vec4 {
    double x, y, z, w;
};

struct Tri3 {
    int a, b, c;
};

static bool is_top_edge(double ax, double ay, double bx, double by) {
    double dx = bx - ax;
    double dy = by - ay;
    return (dy > 0.0) || ((dy == 0.0) && (dx < 0.0));
}

static std::vector<float> pack_triangles(
    const std::vector<Vec4>& verts, const std::vector<Tri3>& tris, uint32_t H, uint32_t W) {
    std::vector<float> buf(tris.size() * 16, 0.0f);
    for (size_t i = 0; i < tris.size(); ++i) {
        const Vec4& va = verts[tris[i].a];
        const Vec4& vb = verts[tris[i].b];
        const Vec4& vc = verts[tris[i].c];

        double ax = (va.x / va.w + 1.0) * (W * 0.5);
        double ay = (va.y / va.w + 1.0) * (H * 0.5);
        double bx = (vb.x / vb.w + 1.0) * (W * 0.5);
        double by = (vb.y / vb.w + 1.0) * (H * 0.5);
        double cx = (vc.x / vc.w + 1.0) * (W * 0.5);
        double cy = (vc.y / vc.w + 1.0) * (H * 0.5);
        double area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);

        size_t base = i * 16;
        buf[base + 0] = static_cast<float>(ax);
        buf[base + 1] = static_cast<float>(ay);
        buf[base + 2] = static_cast<float>(bx);
        buf[base + 3] = static_cast<float>(by);
        buf[base + 4] = static_cast<float>(cx);
        buf[base + 5] = static_cast<float>(cy);
        buf[base + 6] = static_cast<float>(1.0 / area);
        buf[base + 7] = static_cast<float>(1.0 / va.w);
        buf[base + 8] = static_cast<float>(1.0 / vb.w);
        buf[base + 9] = static_cast<float>(1.0 / vc.w);
        buf[base + 10] = static_cast<float>(va.z / va.w);
        buf[base + 11] = static_cast<float>(vb.z / vb.w);
        buf[base + 12] = static_cast<float>(vc.z / vc.w);
        buf[base + 13] = is_top_edge(bx, by, cx, cy) ? 1.0f : 0.0f;
        buf[base + 14] = is_top_edge(cx, cy, ax, ay) ? 1.0f : 0.0f;
        buf[base + 15] = is_top_edge(ax, ay, bx, by) ? 1.0f : 0.0f;
    }
    return buf;
}

static std::vector<double> cpu_oracle_fp64(
    const std::vector<Vec4>& verts, const std::vector<Tri3>& tris, uint32_t H, uint32_t W) {
    std::vector<double> out(H * W * 4, 0.0);
    for (uint32_t py = 0; py < H; ++py) {
        for (uint32_t px = 0; px < W; ++px) {
            double gx = static_cast<double>(px) + 0.5;
            double gy = static_cast<double>(py) + 0.5;
            double bestZ = 2.0, bestU = 0.0, bestV = 0.0, bestId = 0.0;

            for (size_t t = 0; t < tris.size(); ++t) {
                const Vec4& va = verts[tris[t].a];
                const Vec4& vb = verts[tris[t].b];
                const Vec4& vc = verts[tris[t].c];

                double ax = (va.x / va.w + 1.0) * (W * 0.5);
                double ay = (va.y / va.w + 1.0) * (H * 0.5);
                double bx = (vb.x / vb.w + 1.0) * (W * 0.5);
                double by = (vb.y / vb.w + 1.0) * (H * 0.5);
                double cx = (vc.x / vc.w + 1.0) * (W * 0.5);
                double cy = (vc.y / vc.w + 1.0) * (H * 0.5);
                double area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax);

                double e0 = (cx - bx) * (gy - by) - (cy - by) * (gx - bx);
                double e1 = (ax - cx) * (gy - cy) - (ay - cy) * (gx - cx);
                double e2 = (bx - ax) * (gy - ay) - (by - ay) * (gx - ax);

                bool in0 = (e0 > 0.0) || ((e0 == 0.0) && is_top_edge(bx, by, cx, cy));
                bool in1 = (e1 > 0.0) || ((e1 == 0.0) && is_top_edge(cx, cy, ax, ay));
                bool in2 = (e2 > 0.0) || ((e2 == 0.0) && is_top_edge(ax, ay, bx, by));

                if (in0 && in1 && in2) {
                    double b0 = e0 / area;
                    double b1 = e1 / area;
                    double b2 = e2 / area;
                    double zz = b0 * (va.z / va.w) + b1 * (vb.z / vb.w) + b2 * (vc.z / vc.w);
                    if (zz >= -1.0 - 1e-7 && zz <= 1.0 + 1e-7) {
                        double tid = static_cast<double>(t + 1);
                        if (zz < bestZ || (zz == bestZ && (bestId == 0.0 || tid < bestId))) {
                            double w0 = b0 / va.w;
                            double w1 = b1 / vb.w;
                            double w2 = b2 / vc.w;
                            double wsum = w0 + w1 + w2;
                            bestZ = zz;
                            bestU = w0 / wsum;
                            bestV = w1 / wsum;
                            bestId = tid;
                        }
                    }
                }
            }
            if (bestId == 0.0) bestZ = 0.0;
            size_t idx = (py * W + px) * 4;
            out[idx + 0] = bestU;
            out[idx + 1] = bestV;
            out[idx + 2] = bestZ;
            out[idx + 3] = bestId;
        }
    }
    return out;
}

static void build_pixel_coords(uint32_t H, uint32_t W, std::vector<float>& gx, std::vector<float>& gy) {
    size_t n = static_cast<size_t>(H) * W;
    size_t padded = ((n + 63) / 64) * 64;
    gx.assign(padded, 0.0f);
    gy.assign(padded, 0.0f);
    for (uint32_t py = 0; py < H; ++py) {
        for (uint32_t px = 0; px < W; ++px) {
            size_t idx = static_cast<size_t>(py) * W + px;
            gx[idx] = static_cast<float>(px) + 0.5f;
            gy[idx] = static_cast<float>(py) + 0.5f;
        }
    }
}

static void build_grid_mesh(uint32_t numTris, std::vector<Vec4>& verts, std::vector<Tri3>& tris) {
    verts.clear();
    tris.clear();
    // Create a grid of quads (2 CCW triangles per cell) covering [-0.95, 0.95]^2
    uint32_t cells = (numTris + 1) / 2;
    uint32_t side = static_cast<uint32_t>(std::ceil(std::sqrt(static_cast<double>(cells))));
    if (side < 1) side = 1;
    double step = 1.90 / static_cast<double>(side);
    for (uint32_t r = 0; r <= side; ++r) {
        for (uint32_t c = 0; c <= side; ++c) {
            double x = -0.95 + c * step;
            double y = -0.95 + r * step;
            double z = -0.2 + 0.4 * (static_cast<double>(r + c) / static_cast<double>(2 * side));
            verts.push_back({x, y, z, 1.0});
        }
    }
    for (uint32_t r = 0; r < side && tris.size() < numTris; ++r) {
        for (uint32_t c = 0; c < side && tris.size() < numTris; ++c) {
            int i00 = static_cast<int>(r * (side + 1) + c);
            int i10 = static_cast<int>(r * (side + 1) + (c + 1));
            int i01 = static_cast<int>((r + 1) * (side + 1) + c);
            int i11 = static_cast<int>((r + 1) * (side + 1) + (c + 1));
            tris.push_back({i00, i10, i11});
            if (tris.size() < numTris) {
                tris.push_back({i00, i11, i01});
            }
        }
    }
}

static double cpu_interp_loss_fp64(
    const std::vector<float>& rastSoA,
    const std::vector<float>& targetSoA,
    const std::vector<double>& triAttr,
    uint32_t nPix,
    uint32_t numTris) {
    double sumSq = 0.0;
    for (uint32_t p = 0; p < nPix; ++p) {
        double u = static_cast<double>(rastSoA[0 * nPix + p]);
        double v = static_cast<double>(rastSoA[1 * nPix + p]);
        double w2 = 1.0 - u - v;
        int tid = static_cast<int>(std::lround(rastSoA[3 * nPix + p]));
        double rgb[3] = {0.0, 0.0, 0.0};
        if (tid >= 1 && tid <= static_cast<int>(numTris)) {
            size_t base = static_cast<size_t>(tid - 1) * 16;
            for (int c = 0; c < 3; ++c) {
                rgb[c] = u * triAttr[base + c] + v * triAttr[base + 3 + c] + w2 * triAttr[base + 6 + c];
            }
        }
        for (int c = 0; c < 3; ++c) {
            double d = rgb[c] - static_cast<double>(targetSoA[c * nPix + p]);
            sumSq += d * d;
        }
    }
    return sumSq / static_cast<double>(nPix * 3);
}

int main(int argc, char** argv) {
    std::string outPath;
    uint32_t blockDim = 32;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--output" && i + 1 < argc) {
            outPath = argv[++i];
        } else if (arg == "--blocks" && i + 1 < argc) {
            blockDim = static_cast<uint32_t>(std::stoul(argv[++i]));
        }
    }

    CHECK_ACL(aclInit(nullptr));
    int32_t deviceId = 0;
    CHECK_ACL(aclrtSetDevice(deviceId));
    aclrtStream stream = nullptr;
    CHECK_ACL(aclrtCreateStream(&stream));

    const char* socName = aclrtGetSocName();
    std::vector<Vec4> baseVerts = {
        {-0.63, -0.61, 0.1, 1.0},
        {0.66, -0.53, 0.2, 1.1},
        {0.03, 0.69, -0.1, 0.95},
    };
    std::vector<Vec4> overlapVerts = baseVerts;
    for (const auto& v : baseVerts) {
        overlapVerts.push_back({v.x, v.y, v.z - 0.3, v.w});
    }

    struct SceneDef {
        std::string name;
        std::vector<Vec4> verts;
        std::vector<Tri3> tris;
        uint32_t H, W;
    };
    std::vector<SceneDef> parityScenes = {
        {"perspective_16", baseVerts, {{0, 1, 2}}, 16, 16},
        {"overlap_32", overlapVerts, {{0, 1, 2}, {3, 4, 5}}, 32, 32},
    };

    std::ostringstream json;
    json << std::fixed << std::setprecision(8);
    json << "{\n";
    json << "  \"implementation\": \"pure_cpp_ascendc\",\n";
    json << "  \"python_in_hot_path\": false,\n";
    json << "  \"soc_name\": \"" << (socName ? socName : "unknown") << "\",\n";
    json << "  \"block_dim\": " << blockDim << ",\n";
    json << "  \"parity_checks\": [\n";

    bool allPass = true;
    for (size_t s = 0; s < parityScenes.size(); ++s) {
        const auto& sc = parityScenes[s];
        auto packed = pack_triangles(sc.verts, sc.tris, sc.H, sc.W);
        std::vector<float> gxHost, gyHost;
        build_pixel_coords(sc.H, sc.W, gxHost, gyHost);

        size_t nPix = static_cast<size_t>(sc.H) * sc.W;
        size_t paddedPix = gxHost.size();
        size_t triBytes = packed.size() * sizeof(float);
        size_t outBytes = nPix * 4 * sizeof(float);
        size_t coordBytes = paddedPix * sizeof(float);
        size_t simdOutBytes = paddedPix * 4 * sizeof(float);

        uint8_t* dTri = nullptr;
        uint8_t* dOut = nullptr;
        uint8_t* dGx = nullptr;
        uint8_t* dGy = nullptr;
        uint8_t* dSimdOut = nullptr;
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dTri), triBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dOut), outBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dGx), coordBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dGy), coordBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dSimdOut), simdOutBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy(dTri, triBytes, packed.data(), triBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dGx, coordBytes, gxHost.data(), coordBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dGy, coordBytes, gyHost.data(), coordBytes, ACL_MEMCPY_HOST_TO_DEVICE));

        // 1) Scalar Ascend C kernel
        rasterize_do(blockDim, stream, dTri, dOut, sc.H, sc.W, static_cast<uint32_t>(sc.tris.size()));
        CHECK_ACL(aclrtSynchronizeStream(stream));
        std::vector<float> gotScalar(nPix * 4, 0.0f);
        CHECK_ACL(aclrtMemcpy(gotScalar.data(), outBytes, dOut, outBytes, ACL_MEMCPY_DEVICE_TO_HOST));

        // 2) SIMD Ascend C kernel (SoA [4, H*W])
        rasterize_simd_do(blockDim, stream, dTri, dGx, dGy, dSimdOut, sc.H, sc.W, static_cast<uint32_t>(sc.tris.size()), 1);
        CHECK_ACL(aclrtSynchronizeStream(stream));
        std::vector<float> gotSimd(paddedPix * 4, 0.0f);
        CHECK_ACL(aclrtMemcpy(gotSimd.data(), simdOutBytes, dSimdOut, simdOutBytes, ACL_MEMCPY_DEVICE_TO_HOST));

        CHECK_ACL(aclrtFree(dTri));
        CHECK_ACL(aclrtFree(dOut));
        CHECK_ACL(aclrtFree(dGx));
        CHECK_ACL(aclrtFree(dGy));
        CHECK_ACL(aclrtFree(dSimdOut));

        auto ref = cpu_oracle_fp64(sc.verts, sc.tris, sc.H, sc.W);

        int scalarIdMis = 0, scalarCov = 0;
        double scalarMaxErr = 0.0;
        int simdIdMis = 0, simdCov = 0;
        double simdMaxErr = 0.0;
        for (size_t p = 0; p < nPix; ++p) {
            // Scalar (AoS [H*W, 4])
            if (gotScalar[p * 4 + 3] > 0.5f) scalarCov++;
            if (std::abs(static_cast<double>(gotScalar[p * 4 + 3]) - ref[p * 4 + 3]) > 0.0) {
                scalarIdMis++;
            }
            for (int c = 0; c < 3; ++c) {
                double err = std::abs(static_cast<double>(gotScalar[p * 4 + c]) - ref[p * 4 + c]);
                if (err > scalarMaxErr) scalarMaxErr = err;
            }
            // SIMD (SoA [4, H*W])
            float su = gotSimd[0 * nPix + p];
            float sv = gotSimd[1 * nPix + p];
            float sz = gotSimd[2 * nPix + p];
            float sid = gotSimd[3 * nPix + p];
            if (sid > 0.5f) simdCov++;
            if (std::abs(static_cast<double>(sid) - ref[p * 4 + 3]) > 0.0) {
                simdIdMis++;
            }
            double errs[3] = {
                std::abs(static_cast<double>(su) - ref[p * 4 + 0]),
                std::abs(static_cast<double>(sv) - ref[p * 4 + 1]),
                std::abs(static_cast<double>(sz) - ref[p * 4 + 2]),
            };
            for (double e : errs) {
                if (e > simdMaxErr) simdMaxErr = e;
            }
        }
        bool scalarOk = (scalarIdMis == 0) && (scalarMaxErr <= 1e-5) && (scalarCov > 0);
        bool simdOk = (simdIdMis == 0) && (simdMaxErr <= 1e-5) && (simdCov > 0);
        if (!scalarOk || !simdOk) allPass = false;

        json << "    {\"name\": \"" << sc.name << "\", \"scalar_status\": \"" << (scalarOk ? "PASS" : "FAIL")
             << "\", \"scalar_id_mismatches\": " << scalarIdMis << ", \"scalar_max_abs_error\": " << scalarMaxErr
             << ", \"simd_status\": \"" << (simdOk ? "PASS" : "FAIL")
             << "\", \"simd_covered_pixels\": " << simdCov << ", \"simd_id_mismatches\": " << simdIdMis
             << ", \"simd_max_abs_error\": " << simdMaxErr << "}" << (s + 1 < parityScenes.size() ? "," : "") << "\n";
    }
    json << "  ],\n";

    std::vector<uint32_t> resolutions = {16, 32, 64, 128, 256, 512, 1024};
    json << "  \"benchmarks\": [\n";
    for (size_t r = 0; r < resolutions.size(); ++r) {
        uint32_t res = resolutions[r];
        auto packed = pack_triangles(baseVerts, {{0, 1, 2}}, res, res);
        std::vector<float> gxHost, gyHost;
        build_pixel_coords(res, res, gxHost, gyHost);

        size_t triBytes = packed.size() * sizeof(float);
        size_t outBytes = static_cast<size_t>(res) * res * 4 * sizeof(float);
        size_t coordBytes = gxHost.size() * sizeof(float);
        size_t simdOutBytes = gxHost.size() * 4 * sizeof(float);

        uint8_t* dTri = nullptr;
        uint8_t* dOut = nullptr;
        uint8_t* dGx = nullptr;
        uint8_t* dGy = nullptr;
        uint8_t* dSimdOut = nullptr;
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dTri), triBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dOut), outBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dGx), coordBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dGy), coordBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dSimdOut), simdOutBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy(dTri, triBytes, packed.data(), triBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dGx, coordBytes, gxHost.data(), coordBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dGy, coordBytes, gyHost.data(), coordBytes, ACL_MEMCPY_HOST_TO_DEVICE));

        // Scalar: 2 warmup + 15 timed
        for (int w = 0; w < 2; ++w) {
            rasterize_do(blockDim, stream, dTri, dOut, res, res, 1);
            CHECK_ACL(aclrtSynchronizeStream(stream));
        }
        std::vector<double> scalarTimesMs;
        scalarTimesMs.reserve(15);
        for (int it = 0; it < 15; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            rasterize_do(blockDim, stream, dTri, dOut, res, res, 1);
            CHECK_ACL(aclrtSynchronizeStream(stream));
            auto t1 = std::chrono::steady_clock::now();
            scalarTimesMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(scalarTimesMs.begin(), scalarTimesMs.end());
        double scalarMedianMs = scalarTimesMs[scalarTimesMs.size() / 2];
        double scalarMinMs = scalarTimesMs.front();

        // SIMD: 2 warmup + 15 timed
        for (int w = 0; w < 2; ++w) {
            rasterize_simd_do(blockDim, stream, dTri, dGx, dGy, dSimdOut, res, res, 1, 1);
            CHECK_ACL(aclrtSynchronizeStream(stream));
        }
        std::vector<double> simdTimesMs;
        simdTimesMs.reserve(15);
        for (int it = 0; it < 15; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            rasterize_simd_do(blockDim, stream, dTri, dGx, dGy, dSimdOut, res, res, 1, 1);
            CHECK_ACL(aclrtSynchronizeStream(stream));
            auto t1 = std::chrono::steady_clock::now();
            simdTimesMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(simdTimesMs.begin(), simdTimesMs.end());
        double simdMedianMs = simdTimesMs[simdTimesMs.size() / 2];
        double simdMinMs = simdTimesMs.front();
        double speedup = (simdMedianMs > 0.0) ? (scalarMedianMs / simdMedianMs) : 0.0;

        CHECK_ACL(aclrtFree(dTri));
        CHECK_ACL(aclrtFree(dOut));
        CHECK_ACL(aclrtFree(dGx));
        CHECK_ACL(aclrtFree(dGy));
        CHECK_ACL(aclrtFree(dSimdOut));

        json << "    {\"resolution\": " << res
             << ", \"scalar_median_ms\": " << scalarMedianMs
             << ", \"scalar_min_ms\": " << scalarMinMs
             << ", \"simd_median_ms\": " << simdMedianMs
             << ", \"simd_min_ms\": " << simdMinMs
             << ", \"simd_speedup\": " << speedup << "}" << (r + 1 < resolutions.size() ? "," : "") << "\n";
    }
    json << "  ],\n";

    // =========================================================================
    // Part 2: Multi-triangle scaling (16, 64, 256, 1024 tris @ 512x512)
    //         Brute-force SIMD vs. AABB Tile-Culled SIMD + exact parity check
    // =========================================================================
    {
        uint32_t mRes = 512;
        std::vector<float> gxHost, gyHost;
        build_pixel_coords(mRes, mRes, gxHost, gyHost);
        size_t coordBytes = gxHost.size() * sizeof(float);
        size_t simdOutBytes = gxHost.size() * 4 * sizeof(float);

        uint8_t* dGx = nullptr;
        uint8_t* dGy = nullptr;
        uint8_t* dOutBF = nullptr;
        uint8_t* dOutCull = nullptr;
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dGx), coordBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dGy), coordBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dOutBF), simdOutBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dOutCull), simdOutBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMemcpy(dGx, coordBytes, gxHost.data(), coordBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dGy, coordBytes, gyHost.data(), coordBytes, ACL_MEMCPY_HOST_TO_DEVICE));

        std::vector<uint32_t> triCounts = {16, 64, 256, 1024};
        json << "  \"multi_triangle_scaling_512\": [\n";
        for (size_t ti = 0; ti < triCounts.size(); ++ti) {
            uint32_t nTris = triCounts[ti];
            std::vector<Vec4> mVerts;
            std::vector<Tri3> mTris;
            build_grid_mesh(nTris, mVerts, mTris);
            auto packed = pack_triangles(mVerts, mTris, mRes, mRes);
            size_t triBytes = packed.size() * sizeof(float);

            uint8_t* dTri = nullptr;
            CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dTri), triBytes, ACL_MEM_MALLOC_HUGE_FIRST));
            CHECK_ACL(aclrtMemcpy(dTri, triBytes, packed.data(), triBytes, ACL_MEMCPY_HOST_TO_DEVICE));

            // Brute-force SIMD (enableCull = 0)
            for (int w = 0; w < 2; ++w) {
                rasterize_simd_do(blockDim, stream, dTri, dGx, dGy, dOutBF, mRes, mRes, nTris, 0);
                CHECK_ACL(aclrtSynchronizeStream(stream));
            }
            std::vector<double> bfTimes;
            for (int it = 0; it < 11; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                rasterize_simd_do(blockDim, stream, dTri, dGx, dGy, dOutBF, mRes, mRes, nTris, 0);
                CHECK_ACL(aclrtSynchronizeStream(stream));
                auto t1 = std::chrono::steady_clock::now();
                bfTimes.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(bfTimes.begin(), bfTimes.end());
            double bfMed = bfTimes[bfTimes.size() / 2];

            // AABB Tile-Culled SIMD (enableCull = 1)
            for (int w = 0; w < 2; ++w) {
                rasterize_simd_do(blockDim, stream, dTri, dGx, dGy, dOutCull, mRes, mRes, nTris, 1);
                CHECK_ACL(aclrtSynchronizeStream(stream));
            }
            std::vector<double> cullTimes;
            for (int it = 0; it < 11; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                rasterize_simd_do(blockDim, stream, dTri, dGx, dGy, dOutCull, mRes, mRes, nTris, 1);
                CHECK_ACL(aclrtSynchronizeStream(stream));
                auto t1 = std::chrono::steady_clock::now();
                cullTimes.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            }
            std::sort(cullTimes.begin(), cullTimes.end());
            double cullMed = cullTimes[cullTimes.size() / 2];

            // Exact parity check: culled vs brute-force
            std::vector<float> hBF(gxHost.size() * 4), hCull(gxHost.size() * 4);
            CHECK_ACL(aclrtMemcpy(hBF.data(), simdOutBytes, dOutBF, simdOutBytes, ACL_MEMCPY_DEVICE_TO_HOST));
            CHECK_ACL(aclrtMemcpy(hCull.data(), simdOutBytes, dOutCull, simdOutBytes, ACL_MEMCPY_DEVICE_TO_HOST));
            int mismatches = 0;
            size_t nPix = static_cast<size_t>(mRes) * mRes;
            for (size_t p = 0; p < nPix * 4; ++p) {
                if (hBF[p] != hCull[p]) mismatches++;
            }
            if (mismatches != 0) allPass = false;

            CHECK_ACL(aclrtFree(dTri));
            json << "    {\"num_tris\": " << nTris
                 << ", \"bruteforce_median_ms\": " << bfMed
                 << ", \"culled_median_ms\": " << cullMed
                 << ", \"cull_speedup\": " << (bfMed / cullMed)
                 << ", \"parity_mismatches\": " << mismatches << "}"
                 << (ti + 1 < triCounts.size() ? "," : "") << "\n";
        }
        json << "  ],\n";
        CHECK_ACL(aclrtFree(dGx));
        CHECK_ACL(aclrtFree(dGy));
        CHECK_ACL(aclrtFree(dOutBF));
        CHECK_ACL(aclrtFree(dOutCull));
    }

    // =========================================================================
    // Part 3: Differentiable SIMD interpolate + backward + FP64 gradcheck + 60-step Adam
    // =========================================================================
    {
        uint32_t dRes = 128;
        uint32_t nPix = dRes * dRes;
        uint32_t nTris = 2;
        std::vector<Tri3> ovTris = {{0, 1, 2}, {3, 4, 5}};
        auto packed = pack_triangles(overlapVerts, ovTris, dRes, dRes);
        std::vector<float> gxHost, gyHost;
        build_pixel_coords(dRes, dRes, gxHost, gyHost);

        size_t triBytes = packed.size() * sizeof(float);
        size_t coordBytes = gxHost.size() * sizeof(float);
        size_t rastBytes = gxHost.size() * 4 * sizeof(float);
        size_t imgBytes = gxHost.size() * 3 * sizeof(float);
        size_t dRastBytes = gxHost.size() * 2 * sizeof(float);
        size_t attrBytes = nTris * 16 * sizeof(float);
        size_t partialStride = (1 + nTris) * 16;
        size_t partialBytes = blockDim * partialStride * sizeof(float);

        uint8_t *dTri = nullptr, *dGx = nullptr, *dGy = nullptr, *dRast = nullptr;
        uint8_t *dAttr = nullptr, *dImg = nullptr, *dTgt = nullptr, *dDRast = nullptr, *dPartial = nullptr;
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dTri), triBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dGx), coordBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dGy), coordBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dRast), rastBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dAttr), attrBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dImg), imgBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dTgt), imgBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dDRast), dRastBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dPartial), partialBytes, ACL_MEM_MALLOC_HUGE_FIRST));

        CHECK_ACL(aclrtMemcpy(dTri, triBytes, packed.data(), triBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dGx, coordBytes, gxHost.data(), coordBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dGy, coordBytes, gyHost.data(), coordBytes, ACL_MEMCPY_HOST_TO_DEVICE));

        // Rasterize scene once for target + gradcheck
        rasterize_simd_do(blockDim, stream, dTri, dGx, dGy, dRast, dRes, dRes, nTris, 1);
        CHECK_ACL(aclrtSynchronizeStream(stream));
        std::vector<float> rastHost(gxHost.size() * 4);
        CHECK_ACL(aclrtMemcpy(rastHost.data(), rastBytes, dRast, rastBytes, ACL_MEMCPY_DEVICE_TO_HOST));

        // Target vertex colors (2 triangles x 3 vertices x RGB)
        std::vector<float> tgtAttr(nTris * 16, 0.0f);
        float tgtVals[18] = {
            0.90f, 0.20f, 0.15f,  0.15f, 0.85f, 0.25f,  0.20f, 0.30f, 0.95f,
            0.95f, 0.75f, 0.10f,  0.10f, 0.80f, 0.90f,  0.85f, 0.15f, 0.80f,
        };
        for (int t = 0; t < 2; ++t) {
            for (int k = 0; k < 9; ++k) tgtAttr[t * 16 + k] = tgtVals[t * 9 + k];
        }
        CHECK_ACL(aclrtMemcpy(dAttr, attrBytes, tgtAttr.data(), attrBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        interpolate_fwd_simd_do(blockDim, stream, dRast, dAttr, dTgt, dRes, dRes, nTris);
        CHECK_ACL(aclrtSynchronizeStream(stream));
        std::vector<float> tgtImgHost(gxHost.size() * 3);
        CHECK_ACL(aclrtMemcpy(tgtImgHost.data(), imgBytes, dTgt, imgBytes, ACL_MEMCPY_DEVICE_TO_HOST));

        // Initial perturbed vertex colors
        std::vector<float> curAttr(nTris * 16, 0.0f);
        float initVals[18] = {
            0.25f, 0.70f, 0.60f,  0.75f, 0.25f, 0.80f,  0.80f, 0.75f, 0.20f,
            0.20f, 0.20f, 0.85f,  0.80f, 0.25f, 0.20f,  0.15f, 0.85f, 0.25f,
        };
        for (int t = 0; t < 2; ++t) {
            for (int k = 0; k < 9; ++k) curAttr[t * 16 + k] = initVals[t * 9 + k];
        }

        // 1) Gradcheck NPU backward vs. CPU FP64 central finite differences
        CHECK_ACL(aclrtMemcpy(dAttr, attrBytes, curAttr.data(), attrBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        interpolate_fwd_simd_do(blockDim, stream, dRast, dAttr, dImg, dRes, dRes, nTris);
        interpolate_bwd_simd_do(blockDim, stream, dRast, dImg, dTgt, dAttr, dDRast, dPartial, dRes, dRes, nTris);
        CHECK_ACL(aclrtSynchronizeStream(stream));

        std::vector<float> partialHost(blockDim * partialStride);
        std::vector<float> dRastHost(gxHost.size() * 2);
        CHECK_ACL(aclrtMemcpy(partialHost.data(), partialBytes, dPartial, partialBytes, ACL_MEMCPY_DEVICE_TO_HOST));
        CHECK_ACL(aclrtMemcpy(dRastHost.data(), dRastBytes, dDRast, dRastBytes, ACL_MEMCPY_DEVICE_TO_HOST));

        double npuLoss = 0.0;
        std::vector<double> npuGrad(nTris * 16, 0.0);
        for (uint32_t b = 0; b < blockDim; ++b) {
            npuLoss += static_cast<double>(partialHost[b * partialStride + 0]);
            for (uint32_t t = 0; t < nTris; ++t) {
                for (int k = 0; k < 9; ++k) {
                    npuGrad[t * 16 + k] += static_cast<double>(partialHost[b * partialStride + (1 + t) * 16 + k]);
                }
            }
        }
        std::vector<double> attrFp64(curAttr.begin(), curAttr.end());
        double refLoss = cpu_interp_loss_fp64(rastHost, tgtImgHost, attrFp64, nPix, nTris);
        double lossErr = std::abs(npuLoss - refLoss);
        double gradAttrMaxErr = 0.0;
        const double eps = 1e-4;
        for (uint32_t t = 0; t < nTris; ++t) {
            for (int k = 0; k < 9; ++k) {
                size_t idx = t * 16 + k;
                double orig = attrFp64[idx];
                attrFp64[idx] = orig + eps;
                double lp = cpu_interp_loss_fp64(rastHost, tgtImgHost, attrFp64, nPix, nTris);
                attrFp64[idx] = orig - eps;
                double lm = cpu_interp_loss_fp64(rastHost, tgtImgHost, attrFp64, nPix, nTris);
                attrFp64[idx] = orig;
                double fd = (lp - lm) / (2.0 * eps);
                double err = std::abs(npuGrad[idx] - fd);
                if (err > gradAttrMaxErr) gradAttrMaxErr = err;
            }
        }
        // Check dL/du and dL/dv on 50 sampled covered pixels
        double gradUvMaxErr = 0.0;
        int uvChecked = 0;
        std::vector<float> imgHost(gxHost.size() * 3);
        CHECK_ACL(aclrtMemcpy(imgHost.data(), imgBytes, dImg, imgBytes, ACL_MEMCPY_DEVICE_TO_HOST));
        double gScale = 2.0 / static_cast<double>(nPix * 3);
        for (uint32_t p = 0; p < nPix && uvChecked < 50; p += 13) {
            int tid = static_cast<int>(std::lround(rastHost[3 * nPix + p]));
            if (tid >= 1 && tid <= static_cast<int>(nTris)) {
                size_t base = static_cast<size_t>(tid - 1) * 16;
                double refDu = 0.0, refDv = 0.0;
                for (int c = 0; c < 3; ++c) {
                    double dOut = gScale * (static_cast<double>(imgHost[c * nPix + p]) - static_cast<double>(tgtImgHost[c * nPix + p]));
                    refDu += dOut * (attrFp64[base + c] - attrFp64[base + 6 + c]);
                    refDv += dOut * (attrFp64[base + 3 + c] - attrFp64[base + 6 + c]);
                }
                gradUvMaxErr = std::max(gradUvMaxErr, std::abs(static_cast<double>(dRastHost[0 * nPix + p]) - refDu));
                gradUvMaxErr = std::max(gradUvMaxErr, std::abs(static_cast<double>(dRastHost[1 * nPix + p]) - refDv));
                uvChecked++;
            }
        }
        bool gradOk = (lossErr <= 1e-5) && (gradAttrMaxErr <= 1e-4) && (gradUvMaxErr <= 1e-5);
        if (!gradOk) allPass = false;

        // 2) Micro-benchmark interpolate fwd + bwd at 128x128
        for (int w = 0; w < 2; ++w) {
            interpolate_fwd_simd_do(blockDim, stream, dRast, dAttr, dImg, dRes, dRes, nTris);
            interpolate_bwd_simd_do(blockDim, stream, dRast, dImg, dTgt, dAttr, dDRast, dPartial, dRes, dRes, nTris);
            CHECK_ACL(aclrtSynchronizeStream(stream));
        }
        std::vector<double> fwdMs, bwdMs;
        for (int it = 0; it < 15; ++it) {
            auto t0 = std::chrono::steady_clock::now();
            interpolate_fwd_simd_do(blockDim, stream, dRast, dAttr, dImg, dRes, dRes, nTris);
            CHECK_ACL(aclrtSynchronizeStream(stream));
            auto t1 = std::chrono::steady_clock::now();
            interpolate_bwd_simd_do(blockDim, stream, dRast, dImg, dTgt, dAttr, dDRast, dPartial, dRes, dRes, nTris);
            CHECK_ACL(aclrtSynchronizeStream(stream));
            auto t2 = std::chrono::steady_clock::now();
            fwdMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
            bwdMs.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
        }
        std::sort(fwdMs.begin(), fwdMs.end());
        std::sort(bwdMs.begin(), bwdMs.end());

        // 3) 60-step pure C++17 + Ascend C Adam optimization loop (0% Python)
        std::vector<double> mAdam(nTris * 16, 0.0), vAdam(nTris * 16, 0.0);
        const double lr = 0.08, beta1 = 0.9, beta2 = 0.999, adamEps = 1e-8;
        double initialLoss = 0.0, finalLoss = 0.0;
        auto adamT0 = std::chrono::steady_clock::now();
        for (int step = 1; step <= 60; ++step) {
            CHECK_ACL(aclrtMemcpy(dAttr, attrBytes, curAttr.data(), attrBytes, ACL_MEMCPY_HOST_TO_DEVICE));
            rasterize_simd_do(blockDim, stream, dTri, dGx, dGy, dRast, dRes, dRes, nTris, 1);
            interpolate_fwd_simd_do(blockDim, stream, dRast, dAttr, dImg, dRes, dRes, nTris);
            interpolate_bwd_simd_do(blockDim, stream, dRast, dImg, dTgt, dAttr, dDRast, dPartial, dRes, dRes, nTris);
            CHECK_ACL(aclrtSynchronizeStream(stream));
            CHECK_ACL(aclrtMemcpy(partialHost.data(), partialBytes, dPartial, partialBytes, ACL_MEMCPY_DEVICE_TO_HOST));

            double stepLoss = 0.0;
            std::vector<double> g(nTris * 16, 0.0);
            for (uint32_t b = 0; b < blockDim; ++b) {
                stepLoss += static_cast<double>(partialHost[b * partialStride + 0]);
                for (uint32_t t = 0; t < nTris; ++t) {
                    for (int k = 0; k < 9; ++k) {
                        g[t * 16 + k] += static_cast<double>(partialHost[b * partialStride + (1 + t) * 16 + k]);
                    }
                }
            }
            if (step == 1) initialLoss = stepLoss;
            finalLoss = stepLoss;

            double b1Corr = 1.0 - std::pow(beta1, step);
            double b2Corr = 1.0 - std::pow(beta2, step);
            for (uint32_t t = 0; t < nTris; ++t) {
                for (int k = 0; k < 9; ++k) {
                    size_t idx = t * 16 + k;
                    mAdam[idx] = beta1 * mAdam[idx] + (1.0 - beta1) * g[idx];
                    vAdam[idx] = beta2 * vAdam[idx] + (1.0 - beta2) * g[idx] * g[idx];
                    double mHat = mAdam[idx] / b1Corr;
                    double vHat = vAdam[idx] / b2Corr;
                    curAttr[idx] = static_cast<float>(static_cast<double>(curAttr[idx]) - lr * mHat / (std::sqrt(vHat) + adamEps));
                }
            }
        }
        auto adamT1 = std::chrono::steady_clock::now();
        double adamTotalMs = std::chrono::duration<double, std::milli>(adamT1 - adamT0).count();
        bool adamOk = (finalLoss < initialLoss * 0.01);
        if (!adamOk) allPass = false;

        json << "  \"diff_pipeline_128\": {\n"
             << "    \"gradcheck_status\": \"" << (gradOk ? "PASS" : "FAIL") << "\",\n"
             << "    \"loss_abs_err\": " << lossErr << ",\n"
             << "    \"grad_attr_max_err\": " << gradAttrMaxErr << ",\n"
             << "    \"grad_uv_max_err\": " << gradUvMaxErr << ",\n"
             << "    \"interpolate_fwd_median_ms\": " << fwdMs[fwdMs.size() / 2] << ",\n"
             << "    \"interpolate_bwd_median_ms\": " << bwdMs[bwdMs.size() / 2] << ",\n"
             << "    \"adam_60_status\": \"" << (adamOk ? "PASS" : "FAIL") << "\",\n"
             << "    \"adam_initial_loss\": " << initialLoss << ",\n"
             << "    \"adam_final_loss\": " << finalLoss << ",\n"
             << "    \"adam_total_60_steps_ms\": " << adamTotalMs << ",\n"
             << "    \"adam_avg_step_ms\": " << (adamTotalMs / 60.0) << "\n"
             << "  },\n";

        CHECK_ACL(aclrtFree(dTri));
        CHECK_ACL(aclrtFree(dGx));
        CHECK_ACL(aclrtFree(dGy));
        CHECK_ACL(aclrtFree(dRast));
        CHECK_ACL(aclrtFree(dAttr));
        CHECK_ACL(aclrtFree(dImg));
        CHECK_ACL(aclrtFree(dTgt));
        CHECK_ACL(aclrtFree(dDRast));
        CHECK_ACL(aclrtFree(dPartial));
    }

    // =========================================================================
    // Part 4: Full 3D geometry optimization (dL/dpos = rasterize_bwd + antialias_bwd)
    //         NPU finite-diff gradcheck + 100-step Adam opt_pos at 64x64
    // =========================================================================
    {
        uint32_t pRes = 64;
        uint32_t nPix = pRes * pRes;
        uint32_t nTris = 1;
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
        std::vector<Tri3> pTris = {{0, 1, 2}};
        std::vector<float> attrHost(16, 0.0f);
        float aVals[9] = {0.95f, 0.15f, 0.10f, 0.10f, 0.90f, 0.20f, 0.15f, 0.20f, 0.95f};
        for (int k = 0; k < 9; ++k) attrHost[k] = aVals[k];

        std::vector<float> gxHost, gyHost;
        build_pixel_coords(pRes, pRes, gxHost, gyHost);
        size_t triBytes = nTris * 16 * sizeof(float);
        size_t coordBytes = gxHost.size() * sizeof(float);
        size_t rastBytes = gxHost.size() * 4 * sizeof(float);
        size_t imgBytes = gxHost.size() * 3 * sizeof(float);
        size_t dRastBytes = gxHost.size() * 2 * sizeof(float);
        size_t partialTriBytes = blockDim * nTris * 16 * sizeof(float);

        uint8_t *dTri = nullptr, *dGx = nullptr, *dGy = nullptr, *dRast = nullptr;
        uint8_t *dAttr = nullptr, *dImg = nullptr, *dAAImg = nullptr, *dDOut = nullptr;
        uint8_t *dDImg = nullptr, *dDRast = nullptr, *dPartAttr = nullptr, *dPartRast = nullptr, *dPartAA = nullptr;
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dTri), triBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dGx), coordBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dGy), coordBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dRast), rastBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dAttr), triBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dImg), imgBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dAAImg), imgBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dDOut), imgBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dDImg), imgBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dDRast), dRastBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dPartAttr), partialTriBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dPartRast), partialTriBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dPartAA), partialTriBytes, ACL_MEM_MALLOC_HUGE_FIRST));

        CHECK_ACL(aclrtMemcpy(dGx, coordBytes, gxHost.data(), coordBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dGy, coordBytes, gyHost.data(), coordBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dAttr, triBytes, attrHost.data(), triBytes, ACL_MEMCPY_HOST_TO_DEVICE));

        // Render target AA image on NPU
        auto tgtPacked = pack_triangles(tgtVerts, pTris, pRes, pRes);
        CHECK_ACL(aclrtMemcpy(dTri, triBytes, tgtPacked.data(), triBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        rasterize_simd_do(blockDim, stream, dTri, dGx, dGy, dRast, pRes, pRes, nTris, 1);
        interpolate_fwd_simd_do(blockDim, stream, dRast, dAttr, dImg, pRes, pRes, nTris);
        antialias_fwd_simd_do(blockDim, stream, dImg, dRast, dTri, dAAImg, pRes, pRes, nTris);
        CHECK_ACL(aclrtSynchronizeStream(stream));
        std::vector<float> tgtAAHost(gxHost.size() * 3);
        CHECK_ACL(aclrtMemcpy(tgtAAHost.data(), imgBytes, dAAImg, imgBytes, ACL_MEMCPY_DEVICE_TO_HOST));

        auto npu_eval_loss = [&](const std::vector<Vec4>& verts, std::vector<float>& outAAHost) -> double {
            auto pk = pack_triangles(verts, pTris, pRes, pRes);
            aclrtMemcpy(dTri, triBytes, pk.data(), triBytes, ACL_MEMCPY_HOST_TO_DEVICE);
            rasterize_simd_do(blockDim, stream, dTri, dGx, dGy, dRast, pRes, pRes, nTris, 1);
            interpolate_fwd_simd_do(blockDim, stream, dRast, dAttr, dImg, pRes, pRes, nTris);
            antialias_fwd_simd_do(blockDim, stream, dImg, dRast, dTri, dAAImg, pRes, pRes, nTris);
            aclrtSynchronizeStream(stream);
            outAAHost.resize(gxHost.size() * 3);
            aclrtMemcpy(outAAHost.data(), imgBytes, dAAImg, imgBytes, ACL_MEMCPY_DEVICE_TO_HOST);
            double s = 0.0;
            for (size_t i = 0; i < nPix * 3; ++i) {
                double d = static_cast<double>(outAAHost[i]) - static_cast<double>(tgtAAHost[i]);
                s += d * d;
            }
            return s / static_cast<double>(nPix * 3);
        };

        auto npu_fwd_bwd = [&](const std::vector<Vec4>& verts, std::vector<Vec4>& gVerts) -> double {
            std::vector<float> aaHost;
            double loss = npu_eval_loss(verts, aaHost);
            std::vector<float> dOutHost(gxHost.size() * 3, 0.0f);
            float scale = 2.0f / static_cast<float>(nPix * 3);
            for (size_t i = 0; i < nPix * 3; ++i) {
                dOutHost[i] = scale * (aaHost[i] - tgtAAHost[i]);
            }
            aclrtMemcpy(dDOut, imgBytes, dOutHost.data(), imgBytes, ACL_MEMCPY_HOST_TO_DEVICE);
            antialias_bwd_simd_do(blockDim, stream, dDOut, dImg, dRast, dTri, dDImg, dPartAA, pRes, pRes, nTris);
            interpolate_bwd_from_dimg_simd_do(blockDim, stream, dRast, dDImg, dAttr, dDRast, dPartAttr, pRes, pRes, nTris);
            rasterize_bwd_simd_do(blockDim, stream, dTri, dGx, dGy, dRast, dDRast, dPartRast, pRes, pRes, nTris);
            aclrtSynchronizeStream(stream);

            std::vector<float> pRast(blockDim * 16), pAA(blockDim * 16);
            aclrtMemcpy(pRast.data(), partialTriBytes, dPartRast, partialTriBytes, ACL_MEMCPY_DEVICE_TO_HOST);
            aclrtMemcpy(pAA.data(), partialTriBytes, dPartAA, partialTriBytes, ACL_MEMCPY_DEVICE_TO_HOST);

            double gScr[9] = {0};
            for (uint32_t b = 0; b < blockDim; ++b) {
                for (int k = 0; k < 9; ++k) gScr[k] += static_cast<double>(pRast[b * 16 + k]);
                for (int k = 0; k < 6; ++k) gScr[k] += static_cast<double>(pAA[b * 16 + k]);
            }
            gVerts.assign(3, {0, 0, 0, 0});
            for (int k = 0; k < 3; ++k) {
                double invW = 1.0 / verts[k].w;
                double invW2 = invW * invW;
                double gsx = gScr[2 * k + 0], gsy = gScr[2 * k + 1], gq = gScr[6 + k];
                gVerts[k].x = gsx * (pRes * 0.5) * invW;
                gVerts[k].y = gsy * (pRes * 0.5) * invW;
                gVerts[k].w = -gsx * (pRes * 0.5 * verts[k].x) * invW2 - gsy * (pRes * 0.5 * verts[k].y) * invW2 - gq * invW2;
            }
            return loss;
        };

        // 1) NPU dL/dpos gradcheck vs NPU FP32 central FD (eps = 2e-4; FP32 FD roundoff floor ~2e-3)
        std::vector<Vec4> gNpu;
        npu_fwd_bwd(curVerts, gNpu);
        double maxPosGradErr = 0.0;
        const double fdEps = 2e-4;
        std::vector<float> dummyAA;
        for (size_t vi = 0; vi < 3; ++vi) {
            double* ptrs[3] = {&curVerts[vi].x, &curVerts[vi].y, &curVerts[vi].w};
            double ana[3] = {gNpu[vi].x, gNpu[vi].y, gNpu[vi].w};
            for (int c = 0; c < 3; ++c) {
                double orig = *ptrs[c];
                *ptrs[c] = orig + fdEps;
                double lp = npu_eval_loss(curVerts, dummyAA);
                *ptrs[c] = orig - fdEps;
                double lm = npu_eval_loss(curVerts, dummyAA);
                *ptrs[c] = orig;
                double fd = (lp - lm) / (2.0 * fdEps);
                maxPosGradErr = std::max(maxPosGradErr, std::abs(ana[c] - fd));
            }
        }

        // 2) 100-step Adam opt_pos on NPU
        std::vector<Vec4> optVerts = curVerts;
        std::vector<std::array<double, 3>> mPos(3, {0, 0, 0}), vPos(3, {0, 0, 0});
        const double lr0 = 0.02, b1 = 0.9, b2 = 0.999, aEps = 1e-8;
        double initPosLoss = 0.0, finalPosLoss = 0.0;
        auto posT0 = std::chrono::steady_clock::now();
        for (int step = 1; step <= 100; ++step) {
            std::vector<Vec4> g;
            double loss = npu_fwd_bwd(optVerts, g);
            if (step == 1) initPosLoss = loss;
            finalPosLoss = loss;
            double lr = lr0 * (1.0 - 0.85 * static_cast<double>(step - 1) / 99.0);
            double b1c = 1.0 - std::pow(b1, step);
            double b2c = 1.0 - std::pow(b2, step);
            for (size_t vi = 0; vi < 3; ++vi) {
                double gv[3] = {g[vi].x, g[vi].y, g[vi].w};
                double* pv[3] = {&optVerts[vi].x, &optVerts[vi].y, &optVerts[vi].w};
                for (int c = 0; c < 3; ++c) {
                    mPos[vi][c] = b1 * mPos[vi][c] + (1.0 - b1) * gv[c];
                    vPos[vi][c] = b2 * vPos[vi][c] + (1.0 - b2) * gv[c] * gv[c];
                    *pv[c] -= lr * (mPos[vi][c] / b1c) / (std::sqrt(vPos[vi][c] / b2c) + aEps);
                }
            }
        }
        auto posT1 = std::chrono::steady_clock::now();
        double optPosTotalMs = std::chrono::duration<double, std::milli>(posT1 - posT0).count();
        double maxNdcErr = 0.0;
        for (size_t vi = 0; vi < 3; ++vi) {
            double dx = (optVerts[vi].x / optVerts[vi].w) - (tgtVerts[vi].x / tgtVerts[vi].w);
            double dy = (optVerts[vi].y / optVerts[vi].w) - (tgtVerts[vi].y / tgtVerts[vi].w);
            maxNdcErr = std::max(maxNdcErr, std::hypot(dx, dy));
        }
        bool optPosOk = (maxPosGradErr < 5e-3) && (finalPosLoss < initPosLoss * 0.03) && (maxNdcErr < 0.02);
        if (!optPosOk) allPass = false;

        json << "  \"opt_pos_64\": {\n"
             << "    \"status\": \"" << (optPosOk ? "PASS" : "FAIL") << "\",\n"
             << "    \"dpos_gradcheck_max_err\": " << maxPosGradErr << ",\n"
             << "    \"adam_initial_loss\": " << initPosLoss << ",\n"
             << "    \"adam_final_loss\": " << finalPosLoss << ",\n"
             << "    \"max_ndc_vertex_err\": " << maxNdcErr << ",\n"
             << "    \"total_100_steps_ms\": " << optPosTotalMs << ",\n"
             << "    \"avg_step_ms\": " << (optPosTotalMs / 100.0) << "\n"
             << "  },\n";

        CHECK_ACL(aclrtFree(dTri));
        CHECK_ACL(aclrtFree(dGx));
        CHECK_ACL(aclrtFree(dGy));
        CHECK_ACL(aclrtFree(dRast));
        CHECK_ACL(aclrtFree(dAttr));
        CHECK_ACL(aclrtFree(dImg));
        CHECK_ACL(aclrtFree(dAAImg));
        CHECK_ACL(aclrtFree(dDOut));
        CHECK_ACL(aclrtFree(dDImg));
        CHECK_ACL(aclrtFree(dDRast));
        CHECK_ACL(aclrtFree(dPartAttr));
        CHECK_ACL(aclrtFree(dPartRast));
        CHECK_ACL(aclrtFree(dPartAA));
    }

    // =========================================================================
    // Part 5: 3D Octahedron mesh optimization (8 tris with Z-buffer, 128x128)
    // =========================================================================
    {
        uint32_t mRes = 128;
        uint32_t nPix = mRes * mRes;
        uint32_t nTris = 8;
        auto make_octahedron = [](double tx, double ty, double scale) {
            double pts[6][3] = {
                {0.0, 0.0, -0.45},
                {0.55, 0.0, 0.0},
                {0.0, 0.55, 0.0},
                {-0.55, 0.0, 0.0},
                {0.0, -0.55, 0.0},
                {0.0, 0.0, 0.45},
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
            {0, 1, 2}, {0, 2, 3}, {0, 3, 4}, {0, 4, 1},
            {5, 2, 1}, {5, 3, 2}, {5, 4, 3}, {5, 1, 4},
        };
        std::vector<float> octAttr(nTris * 16, 0.0f);
        float rawOctAttr[8][9] = {
            {0.95f, 0.20f, 0.20f,  0.20f, 0.90f, 0.25f,  0.25f, 0.30f, 0.95f},
            {0.95f, 0.20f, 0.20f,  0.25f, 0.30f, 0.95f,  0.90f, 0.85f, 0.15f},
            {0.95f, 0.20f, 0.20f,  0.90f, 0.85f, 0.15f,  0.15f, 0.85f, 0.90f},
            {0.95f, 0.20f, 0.20f,  0.15f, 0.85f, 0.90f,  0.20f, 0.90f, 0.25f},
            {0.40f, 0.40f, 0.40f,  0.40f, 0.40f, 0.40f,  0.40f, 0.40f, 0.40f},
            {0.40f, 0.40f, 0.40f,  0.40f, 0.40f, 0.40f,  0.40f, 0.40f, 0.40f},
            {0.40f, 0.40f, 0.40f,  0.40f, 0.40f, 0.40f,  0.40f, 0.40f, 0.40f},
            {0.40f, 0.40f, 0.40f,  0.40f, 0.40f, 0.40f,  0.40f, 0.40f, 0.40f},
        };
        for (uint32_t t = 0; t < nTris; ++t) {
            for (int k = 0; k < 9; ++k) octAttr[t * 16 + k] = rawOctAttr[t][k];
        }

        auto octTgtVerts = make_octahedron(0.08, -0.06, 1.05);
        auto octCurVerts = make_octahedron(-0.07, 0.08, 0.88);
        std::vector<float> gxHost, gyHost;
        build_pixel_coords(mRes, mRes, gxHost, gyHost);

        size_t triBytes = nTris * 16 * sizeof(float);
        size_t coordBytes = gxHost.size() * sizeof(float);
        size_t rastBytes = gxHost.size() * 4 * sizeof(float);
        size_t imgBytes = gxHost.size() * 3 * sizeof(float);
        size_t dRastBytes = gxHost.size() * 2 * sizeof(float);
        size_t partialTriBytes = blockDim * nTris * 16 * sizeof(float);

        uint8_t *dTri = nullptr, *dGx = nullptr, *dGy = nullptr, *dRast = nullptr;
        uint8_t *dAttr = nullptr, *dImg = nullptr, *dAAImg = nullptr, *dDOut = nullptr;
        uint8_t *dDImg = nullptr, *dDRast = nullptr, *dPartAttr = nullptr, *dPartRast = nullptr, *dPartAA = nullptr;
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dTri), triBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dGx), coordBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dGy), coordBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dRast), rastBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dAttr), triBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dImg), imgBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dAAImg), imgBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dDOut), imgBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dDImg), imgBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dDRast), dRastBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dPartAttr), partialTriBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dPartRast), partialTriBytes, ACL_MEM_MALLOC_HUGE_FIRST));
        CHECK_ACL(aclrtMalloc(reinterpret_cast<void**>(&dPartAA), partialTriBytes, ACL_MEM_MALLOC_HUGE_FIRST));

        CHECK_ACL(aclrtMemcpy(dGx, coordBytes, gxHost.data(), coordBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dGy, coordBytes, gyHost.data(), coordBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        CHECK_ACL(aclrtMemcpy(dAttr, triBytes, octAttr.data(), triBytes, ACL_MEMCPY_HOST_TO_DEVICE));

        auto tgtPk = pack_triangles(octTgtVerts, octTris, mRes, mRes);
        CHECK_ACL(aclrtMemcpy(dTri, triBytes, tgtPk.data(), triBytes, ACL_MEMCPY_HOST_TO_DEVICE));
        rasterize_simd_do(blockDim, stream, dTri, dGx, dGy, dRast, mRes, mRes, nTris, 1);
        interpolate_fwd_simd_do(blockDim, stream, dRast, dAttr, dImg, mRes, mRes, nTris);
        antialias_fwd_simd_do(blockDim, stream, dImg, dRast, dTri, dAAImg, mRes, mRes, nTris);
        CHECK_ACL(aclrtSynchronizeStream(stream));
        std::vector<float> tgtAAHost(gxHost.size() * 3);
        CHECK_ACL(aclrtMemcpy(tgtAAHost.data(), imgBytes, dAAImg, imgBytes, ACL_MEMCPY_DEVICE_TO_HOST));

        std::vector<std::array<double, 2>> mOct(6, {0, 0}), vOct(6, {0, 0});
        const double b1 = 0.9, b2 = 0.999, aEps = 1e-8;
        double octInitLoss = 0.0, octFinalLoss = 0.0;
        std::vector<float> aaHost(gxHost.size() * 3), dOutHost(gxHost.size() * 3, 0.0f);
        std::vector<float> pRast(blockDim * nTris * 16), pAA(blockDim * nTris * 16);
        float scale = 2.0f / static_cast<float>(nPix * 3);

        auto octT0 = std::chrono::steady_clock::now();
        for (int step = 1; step <= 80; ++step) {
            auto pk = pack_triangles(octCurVerts, octTris, mRes, mRes);
            CHECK_ACL(aclrtMemcpy(dTri, triBytes, pk.data(), triBytes, ACL_MEMCPY_HOST_TO_DEVICE));
            rasterize_simd_do(blockDim, stream, dTri, dGx, dGy, dRast, mRes, mRes, nTris, 1);
            interpolate_fwd_simd_do(blockDim, stream, dRast, dAttr, dImg, mRes, mRes, nTris);
            antialias_fwd_simd_do(blockDim, stream, dImg, dRast, dTri, dAAImg, mRes, mRes, nTris);
            CHECK_ACL(aclrtSynchronizeStream(stream));
            CHECK_ACL(aclrtMemcpy(aaHost.data(), imgBytes, dAAImg, imgBytes, ACL_MEMCPY_DEVICE_TO_HOST));

            double s = 0.0;
            for (size_t i = 0; i < nPix * 3; ++i) {
                double d = static_cast<double>(aaHost[i]) - static_cast<double>(tgtAAHost[i]);
                s += d * d;
                dOutHost[i] = scale * static_cast<float>(d);
            }
            double loss = s / static_cast<double>(nPix * 3);
            if (step == 1) octInitLoss = loss;
            octFinalLoss = loss;

            CHECK_ACL(aclrtMemcpy(dDOut, imgBytes, dOutHost.data(), imgBytes, ACL_MEMCPY_HOST_TO_DEVICE));
            antialias_bwd_simd_do(blockDim, stream, dDOut, dImg, dRast, dTri, dDImg, dPartAA, mRes, mRes, nTris);
            interpolate_bwd_from_dimg_simd_do(blockDim, stream, dRast, dDImg, dAttr, dDRast, dPartAttr, mRes, mRes, nTris);
            rasterize_bwd_simd_do(blockDim, stream, dTri, dGx, dGy, dRast, dDRast, dPartRast, mRes, mRes, nTris);
            CHECK_ACL(aclrtSynchronizeStream(stream));
            CHECK_ACL(aclrtMemcpy(pRast.data(), partialTriBytes, dPartRast, partialTriBytes, ACL_MEMCPY_DEVICE_TO_HOST));
            CHECK_ACL(aclrtMemcpy(pAA.data(), partialTriBytes, dPartAA, partialTriBytes, ACL_MEMCPY_DEVICE_TO_HOST));

            std::vector<Vec4> gVerts(6, {0, 0, 0, 0});
            for (uint32_t t = 0; t < nTris; ++t) {
                double gScr[9] = {0};
                for (uint32_t b = 0; b < blockDim; ++b) {
                    size_t off = (b * nTris + t) * 16;
                    for (int k = 0; k < 9; ++k) gScr[k] += static_cast<double>(pRast[off + k]);
                    for (int k = 0; k < 6; ++k) gScr[k] += static_cast<double>(pAA[off + k]);
                }
                int idxs[3] = {octTris[t].a, octTris[t].b, octTris[t].c};
                for (int k = 0; k < 3; ++k) {
                    int vi = idxs[k];
                    double invW = 1.0 / octCurVerts[vi].w;
                    gVerts[vi].x += gScr[2 * k + 0] * (mRes * 0.5) * invW;
                    gVerts[vi].y += gScr[2 * k + 1] * (mRes * 0.5) * invW;
                }
            }
            double lr = 0.02 * (1.0 - 0.80 * static_cast<double>(step - 1) / 79.0);
            double b1c = 1.0 - std::pow(b1, step);
            double b2c = 1.0 - std::pow(b2, step);
            for (size_t vi = 0; vi < 5; ++vi) {
                double gv[2] = {gVerts[vi].x, gVerts[vi].y};
                double* pv[2] = {&octCurVerts[vi].x, &octCurVerts[vi].y};
                for (int c = 0; c < 2; ++c) {
                    mOct[vi][c] = b1 * mOct[vi][c] + (1.0 - b1) * gv[c];
                    vOct[vi][c] = b2 * vOct[vi][c] + (1.0 - b2) * gv[c] * gv[c];
                    *pv[c] -= lr * (mOct[vi][c] / b1c) / (std::sqrt(vOct[vi][c] / b2c) + aEps);
                }
            }
        }
        auto octT1 = std::chrono::steady_clock::now();
        double octTotalMs = std::chrono::duration<double, std::milli>(octT1 - octT0).count();
        bool octOk = (octFinalLoss < octInitLoss * 0.03);
        if (!octOk) allPass = false;

        json << "  \"opt_mesh_128\": {\n"
             << "    \"num_tris\": " << nTris << ",\n"
             << "    \"status\": \"" << (octOk ? "PASS" : "FAIL") << "\",\n"
             << "    \"adam_initial_loss\": " << octInitLoss << ",\n"
             << "    \"adam_final_loss\": " << octFinalLoss << ",\n"
             << "    \"total_80_steps_ms\": " << octTotalMs << ",\n"
             << "    \"avg_step_ms\": " << (octTotalMs / 80.0) << "\n"
             << "  },\n";

        CHECK_ACL(aclrtFree(dTri));
        CHECK_ACL(aclrtFree(dGx));
        CHECK_ACL(aclrtFree(dGy));
        CHECK_ACL(aclrtFree(dRast));
        CHECK_ACL(aclrtFree(dAttr));
        CHECK_ACL(aclrtFree(dImg));
        CHECK_ACL(aclrtFree(dAAImg));
        CHECK_ACL(aclrtFree(dDOut));
        CHECK_ACL(aclrtFree(dDImg));
        CHECK_ACL(aclrtFree(dDRast));
        CHECK_ACL(aclrtFree(dPartAttr));
        CHECK_ACL(aclrtFree(dPartRast));
        CHECK_ACL(aclrtFree(dPartAA));
    }

    json << "  \"status\": \"" << (allPass ? "PASS" : "FAIL") << "\"\n";
    json << "}\n";

    CHECK_ACL(aclrtDestroyStream(stream));
    CHECK_ACL(aclrtResetDevice(deviceId));
    CHECK_ACL(aclFinalize());

    std::string resultStr = json.str();
    std::cout << resultStr;
    if (!outPath.empty()) {
        std::ofstream ofs(outPath);
        ofs << resultStr;
    }
    return allPass ? 0 : 1;
}
