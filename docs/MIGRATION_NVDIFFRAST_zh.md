# 从 `nvdiffrast` 迁移到 `ascend-diffrast` 指南

`ascend-diffrast` 是面向 **华为昇腾 NPU**（`Ascend 910C` / `CANN 9.0.0`、`torch_npu`）从零净室实现（clean-room）的原生 **Ascend C（AI Vector SIMD）** 可微 3D 光栅化与三线性 Mipmap 纹理引擎，不包含任何 NVIDIA `nvdiffrast` 衍生代码。

本文提供 `nvdiffrast` 到 `ascend-diffrast` 的 1:1 算子对照、SoA 内存布局规范、`HybridAutopilot`（`NPUGraph`）用法、`v0.4.0` `frozen_geometry` / `plan_cache` 加速方法以及 Ascend 910C 实测工程建议。

---

## 1. 算子 1:1 对照表

| `nvdiffrast.torch`（CUDA / GL） | `ascend_diffrast`（`torch_npu`） | 说明 |
|---|---|---|
| `glctx = dr.RasterizeCudaContext()` | *(无需上下文)* | 无状态 NPU 算子；`v0.4.0` 静态复用可通过 `dr.create_trilinear_plan_cache(...)` 创建缓存句柄 |
| `rast, rast_db = dr.rasterize(glctx, pos, tri, res)` | `rast = dr.rasterize(pos, tri, (H, W))` | 返回 SoA `[4, H*W]` FP32；`rast[3]` 为从 1 开始的 `tri_id`（`0` 表示背景） |
| `out, out_da = dr.interpolate(attr, rast, tri, rast_db=...)` | `out = dr.interpolate(attr, rast, tri, (H, W))` | 返回 SoA `[C, H*W]`；取前两通道 `uv_soa = out[:2].contiguous()` |
| `dr.texture(tex, uv, filter_mode='linear', boundary_mode=...)` | `dr.texture(tex_soa, uv_soa, rast, boundary_mode="wrap"\|"clamp")` | 双线性采样，纹理为 SoA `[3, H, W]` |
| `dr.texture(tex, uv, uv_da=..., filter_mode='linear-mipmap-linear')` | `dr.trilinear_texture(tex_soa, uv_soa, rast, lod=..., uv_da=..., boundary_mode=..., backend="v04", plan_cache=..., frozen_geometry=...)` | 原生面积加权 NPOT Mipmap 与三线性过滤（`v0.3.0` / `v0.4.0`） |
| *(手动重心插值 + 纹理采样)* | `dr.interpolate_trilinear(tex_soa, vertex_uv, rast, tri, lod=..., boundary_mode=..., backend="v03"\|"v04", plan_cache=..., frozen_geometry=...)` | 融合重心插值与显式 LOD 三线性采样；默认后端仍为 `v03` |
| `dr.antialias(color, rast, pos, tri)` | `dr.antialias(img_soa, rast, pos, tri, (H, W))` | 稀疏轮廓抗锯齿（`SparseAA`），零 GM 原子操作 |
| 手动 `torch.cuda.CUDAGraph` | `step = dr.hybrid_autopilot(loss_fn, optimizer, warmup=3, plan_cache=cache)` | 自动将 `forward + loss + backward` 捕获为 `NPUGraph`；v0.4 需要传入 cache lease，并在结束后调用 `step.release()` |

---

## 2. 核心约定差异

### 平面 SoA 布局 vs. NHWC
- **`nvdiffrast`** 默认使用 NHWC（`[B, H, W, C]`，纹理 `[B, H_tex, W_tex, C]`，顶点 `[B, V, 4]`）。
- **`ascend_diffrast`** 在底层核函数中采用 **平面 SoA（Structure-of-Arrays）** 布局：
  - 纹理：`[3, H_tex, W_tex]`（`FP32`，位于 `npu:0` 且连续）
  - 光栅化输出：`[4, N]`，其中 `N = H * W`（依次为 `u_bary, v_bary, z/w, tri_id`）
  - UV 坐标：`[2, N]`（先全部 `u`，再全部 `v`）
  - 渲染图像 / `grad_out`：`[3, N]`
  - 多视角（`V` 个 `H × W` 视角）：直接沿采样维拼接为 `N = H * W * V`（`uv_soa` `[2, N]`，`rast` `[4, N]`）。
- **为什么采用 SoA？** 昇腾 910C AI Vector 核在连续 256 字节对齐的向量访存上吞吐最高，SoA 可彻底消除 AoS 步长收集与转置开销。

### 边界模式与 Fail-Closed 策略
- `boundary_mode` 支持 `"wrap"`（`dr.WRAP = 0`）和 `"clamp"`（`dr.CLAMP = 1`）。
- **严格 Fail-Closed（`MIPMAP_NPU_UNAVAILABLE`）：** 传入 CPU 张量或缺少 `torch_npu` 环境时直接抛出 `dr.MipmapUnavailableError`，**不存在静默 CPU 回退**。

### 显式 `lod` 与 `uv_da`
- `dr.trilinear_texture` 要求 **`lod`（`[N]`）与 `uv_da`（`[4, N]`）二选一**。
- `lod` 自动裁剪至 `[0, L - 1]`，并在开启梯度时解析回传 `d_lod`（或 `d_uv_da`）。

---

## 3. 开启 `v0.4.0` 加速与 `frozen_geometry`

为保持向后兼容，默认 `dr.get_trilinear_backend()` 为 `"v03"`。可通过全局或单次调用参数启用 `v0.4.0`（Shared Postman + `33×33` Swizzle + `80 KB` Mode B）：

```python
import torch, torch_npu
import ascend_diffrast as dr

dr.set_trilinear_backend("v04")  # 或每次调用传 backend="v04"
```

### 静态几何 / 逆向纹理优化（`plan_cache` + `frozen_geometry`）
当相机与网格在训练迭代中保持静止（仅更新纹理）时，预先分配静态 `plan_cache` 并启用 `frozen_geometry=True`：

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

- **首次前向**在 `cache` 中构建 Shared Postman CSR 及 `(u, v, lod)` 负载。
- **后续前向与反向**完全跳过 Postman 排序（排序开销 **`0.000 ms`**，在 Ascend 910C `512²×8` 负载下相比 `v0.3.0` 最高提速 **`7.08×`**）。
- **版本化失效：** `cache` 绑定 `uv`、从 1 开始的 `tri_id` 以及 `lod`/`uv_da` 的张量身份与 PyTorch 版本号。替换张量或原地更新其中任一项时，即使 `frozen_geometry=True` 也会重建 CSR；无版本号的推理张量会 fail-closed 并重建。绕过 PyTorch 版本计数器的原始设备写入仍需显式调用 `cache.invalidate()`。
- **动态几何：** 每步改变几何时使用 `frozen_geometry=False`；同一步的前向与反向仍共享 CSR。反向始终重新打包当前 Mipmap 金字塔，因此仅纹理变化时可安全复用 CSR。
- **并发 stream 与线程：** 主机侧缓存状态及派生的 Python 几何数据均有锁保护。同一 stream 上的调用保持异步并由该 stream 保证顺序；另一 stream 的非捕获调用会先显式同步前一 stream，再复用唯一的工作区，因此并发调用不会观察到被部分覆盖的 CSR 或打包纹理缓冲区。跨 stream 复用会因此串行化；同一 stream 保持正常流顺序。
- **NPUGraph 独占所有权：** v0.4 的 loss 闭包通过 `step = dr.hybrid_autopilot(loss_fn, optimizer, warmup=3, plan_cache=cache)` 传入 cache；手动图则先 `lease = cache.claim_for_graph(graph)`，在进入 `torch.npu.graph(graph)`/`graph.capture_begin()` **之前**进入 `with lease.capture():`，并且只通过 `lease.replay()` 重放。一个 cache 只能属于一个存活图。eager 调用、`cache.invalidate()` 以及第二个图 lease（即使在同一 capture stream）都会 fail-closed，直到 `step.release()`/`lease.reset()` 同步设备、调用 `graph.reset()` 并释放原生所有权。没有图 lease 或未预热显式 cache 的捕获会以 `TRILINEAR_V04_PLAN_CACHE_REQUIRED_FOR_CAPTURE` / `TRILINEAR_V04_PLAN_CACHE_CAPTURE_LEASE_REQUIRED` 失败。
- **重放期几何契约：** `lease.replay()` 在调用 `graph.replay()` 之前校验所有几何张量的冻结身份/版本快照（重放不会重新执行主机检查）。纹理参数可以更新；修改 UV、顶点 UV、重心栅格、`tri_id`、LOD 或 `uv_da` 会抛出 `TRILINEAR_V04_GRAPH_GEOMETRY_CHANGED`，必须卸载图、释放 cache 并用新的 lease 重新捕获。

---

## 4. 使用 `HybridAutopilot` 替代手动 Graph Capture

用 `dr.hybrid_autopilot` 替代繁琐的 `CUDAGraph` 预热与捕获代码。捕获闭包使用 v0.4 cache 时传入 `plan_cache=cache`；没有 cache 的算子省略该参数。v0.4 step 提供 `release()`，用于卸载图并归还所有权。

```python
optimizer = torch.optim.Adam([logits], lr=0.1)
step = dr.hybrid_autopilot(loss_fn, optimizer, warmup=3, plan_cache=cache)

try:
    for _ in range(200):
        loss = step()
finally:
    step.release()  # 卸载图并归还 cache 所有权
```

`v0.4.0` 全部核函数均满足 **100% 静态张量形状**、**零 GM 原子操作** 与 **零 `.item()` 主机同步**，`NPUGraph` 可稳定捕获完整 `forward + loss + backward` 流程，优化器更新则在 eager 模式下执行（910C 实测 **`7.00×`** 加速且数值误差 **`0.0`**）。

---

## 5. Ascend 910C 实战注意事项

1. **环境变量：** 运行或编译前务必执行 `source "${ASCEND_HOME_PATH}/set_env.sh"`（CANN 9.0.0）。
2. **连续性：** 确保 `tex_soa`、`uv_soa`、`rast`、`lod` 均为 `npu:0` 上的 `.contiguous()` 张量，避免隐式拷贝。
3. **禁止在 `loss_fn` 内调用 `.item()`：** 在 `hybrid_autopilot` 捕获的函数体内调用 `.item()` 或 `.cpu()` 会打断图捕获；请在 `step()` 返回后再读取标量损失。
4. **显存权衡：** `v0.4.0` 为存放静态 CSR 与 `33×33` Swizzled 缓冲区，在 `512²×8` 下峰值已分配显存约为 `v0.3.0` 的 `1.7×`（`~414 MB` vs `~243 MB`），换取 **`6.12×`–`7.08×`** 的端到端加速。
5. **几何形变场景：** 配合 `dr.rasterize` + `dr.interpolate` + `dr.antialias`（`SparseAA`）时使用 `frozen_geometry=False`；eager 前向与反向仍在同一步共享 CSR。捕获后的 v0.4 图绑定一份冻结几何，几何变化后必须卸载并重新捕获。
