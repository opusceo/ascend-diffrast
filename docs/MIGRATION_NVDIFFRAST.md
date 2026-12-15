# Migrating from `nvdiffrast` to `ascend-diffrast`

`ascend-diffrast` is a clean-room, native **Ascend C** (AI Vector SIMD) differentiable 3D rasterizer and trilinear mipmap engine built for **Huawei Ascend NPU** (`Ascend 910C` / `CANN 9.0.0`, `torch_npu`). It contains no code derived from NVIDIA `nvdiffrast`.

This guide provides a 1:1 operator mapping, layout conventions, `HybridAutopilot` (`NPUGraph`) usage, `v0.4.0` `frozen_geometry` / `plan_cache` acceleration, and practical tips verified on Ascend 910C.

---

## 1. Quick 1:1 Operator Mapping

| `nvdiffrast.torch` (CUDA / GL) | `ascend_diffrast` (`torch_npu`) | Notes |
|---|---|---|
| `glctx = dr.RasterizeCudaContext()` | *(Not required)* | Stateless ops; for `v0.4.0` static reuse use `dr.create_trilinear_plan_cache(...)` |
| `rast, rast_db = dr.rasterize(glctx, pos, tri, res)` | `rast = dr.rasterize(pos, tri, (H, W))` | Returns SoA `[4, H*W]` FP32; `rast[3]` is 1-based `tri_id` (`0` = background) |
| `out, out_da = dr.interpolate(attr, rast, tri, rast_db=...)` | `out = dr.interpolate(attr, rast, tri, (H, W))` | Returns SoA `[C, H*W]`; slice `uv_soa = out[:2].contiguous()` |
| `dr.texture(tex, uv, filter_mode='linear', boundary_mode=...)` | `dr.texture(tex_soa, uv_soa, rast, boundary_mode="wrap"\|"clamp")` | Bilinear SoA `[3, H, W]` |
| `dr.texture(tex, uv, uv_da=..., filter_mode='linear-mipmap-linear')` | `dr.trilinear_texture(tex_soa, uv_soa, rast, lod=..., uv_da=..., boundary_mode=..., backend="v04", plan_cache=..., frozen_geometry=...)` | Native area-weighted NPOT mipmap + trilinear filtering (`v0.3.0` / `v0.4.0`) |
| *(Manual barycentric + texture)* | `dr.interpolate_trilinear(tex_soa, vertex_uv, rast, tri, lod=..., boundary_mode=..., backend="v03"\|"v04", plan_cache=..., frozen_geometry=...)` | Fused barycentric interpolation + explicit-LOD trilinear sampling; the default remains `v03` |
| `dr.antialias(color, rast, pos, tri)` | `dr.antialias(img_soa, rast, pos, tri, (H, W))` | Sparse silhouette antialiasing (`SparseAA`), zero GM atomics |
| Manual `torch.cuda.CUDAGraph` | `step = dr.hybrid_autopilot(loss_fn, optimizer, warmup=3, plan_cache=cache)` | Captures `forward + loss + backward` in `NPUGraph`; v0.4 passes the cache lease and releases with `step.release()` |

---

## 2. Key Convention Differences

### Planar SoA Layout vs. NHWC
- **`nvdiffrast`** uses NHWC (`[B, H, W, C]`, textures `[B, H_tex, W_tex, C]`, vertices `[B, V, 4]`).
- **`ascend_diffrast`** uses **Planar SoA** without a separate batch axis in low-level kernels:
  - Textures: `[3, H_tex, W_tex]` (`FP32`, contiguous on `npu:0`)
  - Raster buffer: `[4, N]` where `N = H * W` (`u_bary, v_bary, z/w, tri_id`)
  - UV coordinates: `[2, N]` (`u` row, then `v` row)
  - Rendered image / `grad_out`: `[3, N]`
  - Multi-view (`V` views of `H × W`): flatten/concatenate along `N = H * W * V` (`uv_soa` `[2, N]`, `rast` `[4, N]`).
- **Why SoA?** Ascend 910C AI Vector Cores achieve peak DMA/SIMD throughput on contiguous 256-byte vectors along `N` without strided AoS gather/transpose penalties.

### Boundary Modes & Fail-Closed NPU Policy
- `boundary_mode` accepts `"wrap"` (`dr.WRAP = 0`) or `"clamp"` (`dr.CLAMP = 1`).
- **Fail-closed (`MIPMAP_NPU_UNAVAILABLE`):** Passing CPU tensors or running without `torch_npu` / NPU raises `dr.MipmapUnavailableError` immediately—there is **no silent CPU fallback**.

### Explicit LOD vs. `uv_da`
- `dr.trilinear_texture` requires **exactly one** of `lod` (`[N]`) or `uv_da` (`[4, N]`).
- `lod` values are clamped to `[0, L - 1]`; gradients `d_lod` (and `d_uv_da`) are computed analytically when `lod` or `uv_da` requires grad.

---

## 3. Enabling `v0.4.0` Acceleration & `frozen_geometry`

By default, `dr.get_trilinear_backend()` returns `"v03"` for strict backward compatibility. Switch to `v0.4.0` (Shared Postman + `33×33` Tile-Swizzled + `80 KB` UB Mode B) either per call or globally:

```python
import torch, torch_npu
import ascend_diffrast as dr

dr.set_trilinear_backend("v04")  # or pass backend="v04" per call
```

### Static Geometry / Inverse Texturing (`plan_cache` + `frozen_geometry`)
When `uv_soa`, `tri_id`, and `lod`/`uv_da` remain fixed across training steps (fixed camera(s) + mesh, optimizing texture), allocate a static `plan_cache` once:

```python
dev = torch.device("npu:0")
N = H * W * num_views
cache = dr.create_trilinear_plan_cache(
    (tex_h, tex_w),
    N,
    dev,
    boundary_mode="wrap",
    frozen_geometry=True,
)

def loss_fn():
    tex = torch.sigmoid(logits)  # [3, tex_h, tex_w]
    pred = dr.trilinear_texture(
        tex, uv_soa, rast, lod=lod,
        backend="v04", plan_cache=cache, frozen_geometry=True,
    )
    return ((pred - target) ** 2).mean()
```

- **First forward** populates the Shared Postman CSR and `(u, v, lod)` payload inside `cache`.
- **Subsequent forwards & backwards** skip Postman sorting completely (`0.000 ms` sorting overhead, up to **`7.08×`** vs `v0.3.0` on `512²×8` on Ascend 910C).
- **Versioned invalidation:** `cache` binds the identity and PyTorch version of `uv`, one-based `tri_id`, and `lod`/`uv_da`. Replacing or in-place updating any of them rebuilds the CSR instead of reusing stale geometry, even when `frozen_geometry=True`. Unversioned inference tensors fail closed and rebuild. A raw device write that bypasses PyTorch version counters still requires an explicit `cache.invalidate()`.
- **Dynamic geometry:** Use `frozen_geometry=False` when changing geometry every step; forward and backward still share the CSR within that step. Backward always repacks the current mipmap pyramid, so texture-only updates can reuse CSR safely.
- **Concurrent streams and threads:** Host cache state and derived Python geometry are locked. Calls on one stream remain asynchronous and ordered by that stream. A non-capture call from another stream explicitly synchronizes the previous stream before reusing the single mutable workspace, so concurrent callers cannot observe a partially overwritten CSR or packed texture buffer. This serializes cross-stream cache use; same-stream use keeps normal stream ordering.
- **Exclusive NPUGraph ownership:** Use `step = dr.hybrid_autopilot(loss_fn, optimizer, warmup=3, plan_cache=cache)` for v0.4 loss functions, or for a manual graph use `lease = cache.claim_for_graph(graph)`, enter `with lease.capture():` *before* `torch.npu.graph(graph)`/`graph.capture_begin()`, and replay only through `lease.replay()`. One cache belongs to one live graph. Eager calls, `cache.invalidate()`, and a second graph lease—even on the same capture stream—fail closed until `step.release()`/`lease.reset()` synchronizes, calls `graph.reset()`, and releases native ownership. Capturing without a graph lease or pre-populated explicit cache fails closed (`TRILINEAR_V04_PLAN_CACHE_REQUIRED_FOR_CAPTURE` / `TRILINEAR_V04_PLAN_CACHE_CAPTURE_LEASE_REQUIRED`).
- **Replay geometry contract:** `lease.replay()` validates the frozen identity/version snapshot of every geometry tensor before calling `graph.replay()` (host checks do not run on replay). Texture parameter updates remain valid. Changing UV, vertex UV, barycentric raster values, `tri_id`, LOD, or `uv_da` raises `TRILINEAR_V04_GRAPH_GEOMETRY_CHANGED`; unload the graph, release the cache, and recapture with a fresh lease.

---

## 4. `HybridAutopilot` Instead of Manual Graph Capture

Replace manual `CUDAGraph` warmup/capture boilerplate with `dr.hybrid_autopilot`. Pass `plan_cache=cache` when the captured closure uses that v0.4 cache; omit it for operators without a cache. A v0.4 step exposes `release()` to unload the graph and return ownership.

```python
optimizer = torch.optim.Adam([logits], lr=0.1)
step = dr.hybrid_autopilot(loss_fn, optimizer, warmup=3, plan_cache=cache)

try:
    for _ in range(200):
        loss = step()
finally:
    step.release()  # unload graph and return cache ownership
```

All `v0.4.0` kernels use **100% static buffer shapes**, **zero GM atomics**, and **zero `.item()` host synchronizations**, so `NPUGraph` captures the entire `forward + loss + backward` cleanly while `Adam`/`SGD` updates run in eager mode (`7.00×` speedup at `0.0` numerical discrepancy on Ascend 910C).

---

## 5. Practical Tips from Ascend 910C Runs

1. **Environment:** Always `source "${ASCEND_HOME_PATH}/set_env.sh"` (CANN 9.0.0) before importing `torch_npu` and `ascend_diffrast`.
2. **Contiguity:** Keep `tex_soa`, `uv_soa`, `rast`, and `lod` `.contiguous()` on the same `npu:0` device; non-contiguous slices trigger extra copies.
3. **Avoid `.item()` inside `loss_fn`:** Calling `.item()` or `.cpu()` inside `loss_fn` breaks `NPUGraph` capture in `hybrid_autopilot`. Read `loss.item()` only outside `step()`.
4. **Texture memory layout:** `v0.4.0` uses ~`1.7×` workspace HBM compared to `v0.3.0` (`~414 MB` vs `~243 MB` allocated on `512²×8`) for its static CSR and `33×33` swizzled buffers in exchange for **`6.12×`–`7.08×`** faster execution.
5. **Deforming geometry:** Pair `dr.rasterize` + `dr.interpolate` + `dr.antialias` (`SparseAA`) with `frozen_geometry=False`; eager forward/backward still share CSR within each step. A captured v0.4 graph is tied to one frozen geometry binding and must be unloaded/recaptured when geometry changes.
