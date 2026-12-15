"""Offline public-API regressions for the v0.4 planar cache contract.

This test deliberately uses small fake tensor and extension objects. It checks
dispatch, geometry reuse/invalidation, forward-to-backward cache handoff and
stream isolation without importing torch_npu or allocating an NPU.
"""
from __future__ import annotations

import contextlib
import importlib.util
import pathlib
import sys
import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor


ROOT = pathlib.Path(__file__).resolve().parents[1]
MIPMAP_PATH = ROOT / "python" / "ascend_diffrast" / "mipmap.py"


class _Dtype:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return self.name


F32 = _Dtype("float32")
I32 = _Dtype("int32")
I64 = _Dtype("int64")
BOOL = _Dtype("bool")


class _Device:
    def __init__(self, value):
        if isinstance(value, _Device):
            self.type, self.index = value.type, value.index
            return
        text = str(value)
        if ":" in text:
            kind, index = text.split(":", 1)
            self.type, self.index = kind, int(index)
        else:
            self.type, self.index = text, None

    def __eq__(self, other):
        return isinstance(other, _Device) and (self.type, self.index) == (other.type, other.index)

    def __hash__(self):
        return hash((self.type, self.index))

    def __str__(self):
        return self.type if self.index is None else f"{self.type}:{self.index}"


NPU = _Device("npu:0")


def _broadcast_shape(left, right):
    if left == ():
        return right
    if right == ():
        return left
    width = max(len(left), len(right))
    a = (1,) * (width - len(left)) + left
    b = (1,) * (width - len(right)) + right
    out = []
    for x, y in zip(a, b):
        if x != 1 and y != 1 and x != y:
            raise AssertionError(f"cannot broadcast {left} and {right}")
        out.append(max(x, y))
    return tuple(out)


class _Tensor:
    _next_serial = 1

    def __init__(self, shape, *, device=NPU, dtype=F32, requires_grad=False, version=0):
        self.shape = (shape,) if isinstance(shape, int) else tuple(shape)
        self.device = device if isinstance(device, _Device) else _Device(device)
        self.dtype = dtype
        self.requires_grad = requires_grad
        self._version = version
        self._serial = _Tensor._next_serial
        _Tensor._next_serial += 1
        self._backward = None

    @property
    def ndim(self):
        return len(self.shape)

    def dim(self):
        return self.ndim

    def contiguous(self):
        return self

    def bump(self):
        self._version += 1
        return self

    def to(self, dtype):
        return _Tensor(self.shape, device=self.device, dtype=dtype, requires_grad=self.requires_grad)

    def int(self):
        return self.to(I32)

    def long(self):
        return self.to(I64)

    def new_empty(self, shape):
        return _Tensor(shape, device=self.device, dtype=self.dtype)

    def unsqueeze(self, dim):
        axis = dim if dim >= 0 else self.ndim + dim + 1
        shape = list(self.shape)
        shape.insert(axis, 1)
        return _Tensor(shape, device=self.device, dtype=self.dtype)

    def sum(self, dim):
        shape = list(self.shape)
        del shape[dim]
        return _Tensor(shape, device=self.device, dtype=self.dtype, requires_grad=self.requires_grad)

    @property
    def T(self):
        return _Tensor(tuple(reversed(self.shape)), device=self.device, dtype=self.dtype,
                       requires_grad=self.requires_grad)

    def clamp(self, low, high):
        return _Tensor(self.shape, device=self.device, dtype=self.dtype, requires_grad=self.requires_grad)

    def clamp_min(self, low):
        return self.clamp(low, None)

    def clamp_max(self, high):
        return self.clamp(None, high)

    def index_add_(self, dim, index, source):
        self._version += 1
        return self

    def _binary(self, other, dtype=None):
        if isinstance(other, _Tensor):
            shape = _broadcast_shape(self.shape, other.shape)
        else:
            shape = self.shape
        return _Tensor(shape, device=self.device, dtype=dtype or self.dtype,
                       requires_grad=self.requires_grad or getattr(other, "requires_grad", False))

    def __add__(self, other):
        return self._binary(other)

    def __radd__(self, other):
        return self._binary(other)

    def __sub__(self, other):
        return self._binary(other)

    def __rsub__(self, other):
        return self._binary(other)

    def __mul__(self, other):
        return self._binary(other)

    def __rmul__(self, other):
        return self._binary(other)

    def __gt__(self, other):
        return self._binary(other, dtype=BOOL)

    def __le__(self, other):
        return self._binary(other, dtype=BOOL)

    def __and__(self, other):
        return self._binary(other, dtype=BOOL)

    def __getitem__(self, key):
        if isinstance(key, _Tensor):
            return _Tensor(tuple(key.shape) + self.shape[1:], device=self.device, dtype=self.dtype)
        if isinstance(key, int):
            return _Tensor(self.shape[1:], device=self.device, dtype=self.dtype,
                           requires_grad=self.requires_grad)
        if isinstance(key, slice):
            count = len(range(*key.indices(self.shape[0])))
            return _Tensor((count,) + self.shape[1:], device=self.device, dtype=self.dtype,
                           requires_grad=self.requires_grad)
        if isinstance(key, tuple):
            out = []
            axis = 0
            for item in key:
                dim = self.shape[axis]
                if isinstance(item, slice):
                    out.append(len(range(*item.indices(dim))))
                    axis += 1
                elif isinstance(item, int):
                    axis += 1
                else:
                    raise AssertionError(f"unsupported tuple index {key!r}")
            return _Tensor(out, device=self.device, dtype=self.dtype, requires_grad=self.requires_grad)
        raise AssertionError(f"unsupported index {key!r}")

    def __iter__(self):
        for index in range(self.shape[0]):
            yield self[index]

    def backward(self, grad):
        if self._backward is None:
            raise AssertionError("no backward function attached")
        return self._backward(grad)


class _Context:
    def save_for_backward(self, *tensors):
        self._saved = tensors

    @property
    def saved_tensors(self):
        return self._saved


class _AutogradFunction:
    @classmethod
    def apply(cls, *args):
        ctx = _Context()
        out = cls.forward(ctx, *args)
        if isinstance(out, _Tensor):
            out._backward = lambda grad, c=ctx, fn=cls: fn.backward(c, grad)
        return out


class _StreamContext:
    def __init__(self, ext, name):
        self.ext = ext
        self.name = name

    def __enter__(self):
        self.ext.local.stream = self.name
        return self.name

    def __exit__(self, exc_type, exc, tb):
        self.ext.local.stream = "default"
        return False


class _FakeStream:
    def __init__(self, ext, name):
        self.ext = ext
        self.name = name

    def synchronize(self):
        self.ext.python_stream_syncs.append(self.name)

    def __eq__(self, other):
        return isinstance(other, _FakeStream) and other.name == self.name

    def __hash__(self):
        return hash(self.name)

    def __repr__(self):
        return f"_FakeStream({self.name!r})"


class _NPU:
    def __init__(self, ext):
        self.ext = ext

    def is_available(self):
        return True

    def current_stream(self):
        return _FakeStream(self.ext, getattr(self.ext.local, "stream", "default"))

    def is_current_stream_capturing(self):
        return bool(getattr(self.ext.local, "capturing", False))

    def stream(self, name):
        return _StreamContext(self.ext, name)

    def synchronize(self):
        self.ext.device_syncs += 1


class _Torch:
    Tensor = _Tensor
    device = _Device
    bool = BOOL
    int32 = I32
    int64 = I64
    float32 = F32

    class autograd:
        Function = _AutogradFunction

    @staticmethod
    def no_grad():
        return contextlib.nullcontext()

    @staticmethod
    def zeros(shape, *, device=NPU, dtype=F32):
        return _Tensor(shape, device=device, dtype=dtype)

    @staticmethod
    def zeros_like(tensor):
        return _Tensor(tensor.shape, device=tensor.device, dtype=tensor.dtype)

    @staticmethod
    def stack(tensors, dim=0):
        if dim == 1:
            shape = (tensors[0].shape[0], len(tensors)) + tensors[0].shape[1:]
        else:
            shape = (len(tensors),) + tensors[0].shape
        return _Tensor(shape, device=tensors[0].device, dtype=tensors[0].dtype,
                       requires_grad=any(t.requires_grad for t in tensors))

    @staticmethod
    def where(condition, left, right):
        return _Tensor(left.shape, device=left.device, dtype=left.dtype)


class _NativeCache:
    def __init__(self, ext, frozen_geometry):
        self.ext = ext
        self.frozen_geometry = frozen_geometry
        self.invalidations = 0
        self.graph_lease = 0

    @property
    def valid(self):
        return self.ext.any_valid(self)

    @property
    def graph_owned(self):
        return self.graph_lease != 0

    def invalidate(self):
        with self.ext.lock:
            if self.graph_lease:
                raise RuntimeError("TRILINEAR_V04_PLAN_CACHE_GRAPH_OWNED")
            self.invalidations += 1
            for key, workspace in self.ext.workspaces.items():
                if key[0] == id(self):
                    workspace["valid"] = False

    def prepare_graph_capture(self, token):
        with self.ext.lock:
            if self.graph_lease:
                raise RuntimeError("TRILINEAR_V04_PLAN_CACHE_GRAPH_OWNED")
            self.graph_lease = token
            self.ext.events.append(("native_prepare", token))

    def release_graph_lease(self, token):
        with self.ext.lock:
            if self.graph_lease != token:
                raise RuntimeError("TRILINEAR_V04_GRAPH_LEASE_MISMATCH")
            self.graph_lease = 0
            self.ext.events.append(("native_release", token))
            for key, workspace in self.ext.workspaces.items():
                if key[0] == id(self):
                    workspace["valid"] = False


class _FakeGraph:
    def __init__(self, ext, name):
        self.ext = ext
        self.name = name
        self.replay_count = 0
        self.reset_count = 0
        self.fail_reset = False

    def replay(self):
        self.replay_count += 1
        self.ext.events.append(("graph_replay", self.name))

    def reset(self):
        if self.fail_reset:
            raise RuntimeError("graph reset failed")
        self.reset_count += 1
        self.ext.events.append(("graph_reset", self.name))


class _Extension:
    def __init__(self):
        self.lock = threading.RLock()
        self.local = threading.local()
        self.calls = []
        self.workspaces = {}
        self.last_stream = {}
        self.stream_syncs = []
        self.python_stream_syncs = []
        self.device_syncs = 0
        self.events = []

    def current_stream(self):
        return getattr(self.local, "stream", "default")

    @staticmethod
    def _fingerprint(tensor):
        return (id(tensor), getattr(tensor, "_version", None), getattr(tensor, "_version", None) is not None)

    def _geometry(self, uv, tri_id, lod, uv_da):
        return (
            self._fingerprint(uv),
            self._fingerprint(tri_id),
            self._fingerprint(lod) if lod is not None else None,
            self._fingerprint(uv_da) if uv_da is not None else None,
        )

    def _workspace(self, cache, capture_lease=0):
        stream = self.current_stream()
        cid = id(cache)
        workspace = self.workspaces[(cid, "single")]
        if capture_lease:
            if cache.graph_lease != capture_lease:
                raise RuntimeError("TRILINEAR_V04_GRAPH_LEASE_MISMATCH")
            self.last_stream[cid] = stream
            return workspace
        if cache.graph_lease:
            raise RuntimeError("TRILINEAR_V04_PLAN_CACHE_GRAPH_OWNED")
        previous = self.last_stream.get(cid)
        if previous is not None and previous != stream:
            self.stream_syncs.append((cid, previous, stream))
        self.last_stream[cid] = stream
        return workspace

    def any_valid(self, cache):
        with self.lock:
            return any(ws["valid"] for (cid, _), ws in self.workspaces.items() if cid == id(cache))

    def create_trilinear_v04_plan_cache(self, h, w, n, dev, mode, budget, frozen):
        with self.lock:
            cache = _NativeCache(self, bool(frozen))
            cid = id(cache)
            self.workspaces[(cid, "single")] = {"valid": False, "geometry": None}
            self.last_stream[cid] = self.current_stream()
            self.calls.append(("create_cache", h, w, n, mode, budget, bool(frozen)))
            return cache

    def build_mipmap_pyramid(self, tex, block_dim=32):
        return _Tensor((10,), device=tex.device, dtype=F32)

    def pullback_mipmap_pyramid(self, d_levels, h, w, block_dim=32):
        return _Tensor((3, h, w), device=NPU, dtype=F32)

    def trilinear_v04_forward(self, pyramid, h, w, uv, tri_id, lod, uv_da, mode,
                              block_dim, plan_cache, frozen, budget, capture_lease=0):
        with self.lock:
            cache = plan_cache or self.create_trilinear_v04_plan_cache(h, w, int(uv.shape[1]), pyramid.device,
                                                                      mode, budget, frozen)
            geometry = self._geometry(uv, tri_id, lod, uv_da)
            workspace = self._workspace(cache, capture_lease=int(capture_lease))
            use_frozen = bool(frozen or cache.frozen_geometry)
            run_postman = not (use_frozen and workspace["valid"] and workspace["geometry"] == geometry)
            self.calls.append({
                "op": "v04_fwd", "stream": self.current_stream(), "cache": cache,
                "run_postman": run_postman, "uv": uv, "tri_id": tri_id, "lod": lod,
                "uv_da": uv_da, "frozen": bool(frozen), "budget": budget,
                "capture_lease": int(capture_lease),
            })
            workspace["valid"] = True
            workspace["geometry"] = geometry
            return _Tensor((3, uv.shape[1]), device=pyramid.device, dtype=F32), cache

    def trilinear_v04_backward(self, pyramid, h, w, uv, tri_id, grad_out, lod, uv_da, mode,
                               with_lod, block_dim, plan_cache, budget, use_pregather_go,
                               capture_lease=0):
        with self.lock:
            geometry = self._geometry(uv, tri_id, lod, uv_da)
            workspace = self._workspace(plan_cache, capture_lease=int(capture_lease))
            run_postman = not (workspace["valid"] and workspace["geometry"] == geometry)
            self.calls.append({
                "op": "v04_bwd", "stream": self.current_stream(), "cache": plan_cache,
                "run_postman": run_postman, "run_pack": True, "uv": uv, "tri_id": tri_id,
                "lod": lod, "budget": budget, "with_lod": bool(with_lod),
                "capture_lease": int(capture_lease),
            })
            workspace["valid"] = True
            workspace["geometry"] = geometry
            n = int(uv.shape[1])
            lod_grad = _Tensor((n,), device=pyramid.device, dtype=F32) if with_lod else None
            return (_Tensor((16,), device=pyramid.device, dtype=F32),
                    _Tensor((2, n), device=pyramid.device, dtype=F32), lod_grad, None)

    def trilinear_forward(self, pyramid, h, w, uv, tri_id, lod=None, uv_da=None,
                          boundary_mode=0, block_dim=32, triangles=None):
        self.calls.append({"op": "v03_fwd"})
        return _Tensor((3, uv.shape[1]), device=pyramid.device, dtype=F32)

    def trilinear_backward(self, pyramid, h, w, uv, tri_id, grad_out, lod=None, uv_da=None,
                           boundary_mode=0, with_lod=True, block_dim=32):
        self.calls.append({"op": "v03_bwd"})
        n = int(uv.shape[1])
        return (_Tensor((16,), device=pyramid.device, dtype=F32),
                _Tensor((2, n), device=pyramid.device, dtype=F32), None, None)


class TrilinearV04OfflineTests(unittest.TestCase):
    def setUp(self):
        self._saved_modules = {name: sys.modules.get(name) for name in (
            "torch", "torch_npu", "ascend_diffrast", "ascend_diffrast._ascend_diffrast_c",
            "ascend_diffrast.mipmap")}
        self.ext = _Extension()
        self.torch = _Torch()
        self.torch.npu = _NPU(self.ext)
        package = types.ModuleType("ascend_diffrast")
        package.__path__ = [str(MIPMAP_PATH.parent)]
        package._ascend_diffrast_c = self.ext
        sys.modules["torch"] = self.torch
        sys.modules["torch_npu"] = types.ModuleType("torch_npu")
        sys.modules["ascend_diffrast"] = package
        sys.modules["ascend_diffrast._ascend_diffrast_c"] = self.ext
        spec = importlib.util.spec_from_file_location("ascend_diffrast.mipmap", MIPMAP_PATH)
        self.mipmap = importlib.util.module_from_spec(spec)
        sys.modules["ascend_diffrast.mipmap"] = self.mipmap
        spec.loader.exec_module(self.mipmap)

        self.tex = _Tensor((3, 8, 8), dtype=F32)
        self.vertex_uv = _Tensor((4, 2), dtype=F32)
        self.rast = _Tensor((4, 16), dtype=F32)
        self.tri = _Tensor((2, 3), dtype=I32)
        self.lod = _Tensor((16,), dtype=F32, requires_grad=True)
        self.grad = _Tensor((3, 16), dtype=F32)

    def tearDown(self):
        for name, value in self._saved_modules.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value

    def _cache(self, frozen=True):
        return self.mipmap.create_trilinear_plan_cache(
            (8, 8), 16, "npu:0", boundary_mode="wrap", frozen_geometry=frozen
        )

    def _interp(self, *, tex=None, backend="v04", cache=None, frozen=True):
        return self.mipmap.interpolate_trilinear(
            self.tex if tex is None else tex,
            self.vertex_uv,
            self.rast,
            self.tri,
            lod=self.lod,
            backend=backend,
            plan_cache=cache,
            frozen_geometry=frozen,
        )

    def _ops(self, name):
        return [call for call in self.ext.calls if isinstance(call, dict) and call.get("op") == name]

    def test_default_v03_and_explicit_reference_backend(self):
        self.assertEqual(self.mipmap.get_trilinear_backend(), "v03")
        self._interp(backend=None)
        self.assertEqual(len(self._ops("v03_fwd")), 1)
        self.assertEqual(len(self._ops("v04_fwd")), 0)
        self._interp(backend="v03")
        self.assertEqual(len(self._ops("v03_fwd")), 2)
        self.assertEqual(self.mipmap.get_trilinear_backend(), "v03")

    def test_interpolate_trilinear_v04_reuses_and_invalidates_geometry(self):
        cache = self._cache(frozen=True)
        first = self._interp(tex=_Tensor((3, 8, 8), dtype=F32), cache=cache)
        self.assertTrue(self._ops("v04_fwd")[0]["run_postman"])
        first_uv = self._ops("v04_fwd")[0]["uv"]
        first_ids = self._ops("v04_fwd")[0]["tri_id"]

        self._interp(tex=_Tensor((3, 8, 8), dtype=F32), cache=cache)
        second = self._ops("v04_fwd")[1]
        self.assertFalse(second["run_postman"])
        self.assertIs(second["uv"], first_uv)
        self.assertIs(second["tri_id"], first_ids)

        first.backward(self.grad)
        backward = self._ops("v04_bwd")[-1]
        self.assertFalse(backward["run_postman"])
        self.assertTrue(backward["run_pack"])
        self.assertIs(backward["cache"], cache._native)
        self.assertIs(backward["uv"], first_uv)
        self.assertIs(backward["tri_id"], first_ids)

        self.lod.bump()
        self._interp(cache=cache)
        self.assertTrue(self._ops("v04_fwd")[-1]["run_postman"])
        self.vertex_uv.bump()
        self._interp(cache=cache)
        self.assertTrue(self._ops("v04_fwd")[-1]["run_postman"])
        self.assertIsNot(self._ops("v04_fwd")[-1]["uv"], first_uv)
        self.rast.bump()
        self._interp(cache=cache)
        self.assertTrue(self._ops("v04_fwd")[-1]["run_postman"])
        self.assertIsNot(self._ops("v04_fwd")[-1]["tri_id"], first_ids)
        self.tri.bump()
        self._interp(cache=cache)
        self.assertTrue(self._ops("v04_fwd")[-1]["run_postman"])

        cache.invalidate()
        self._interp(cache=cache)
        self.assertTrue(self._ops("v04_fwd")[-1]["run_postman"])

    def test_trilinear_texture_v04_autograd_and_raster_versions(self):
        cache = self._cache(frozen=True)
        uv = _Tensor((2, 16), dtype=F32)
        first = self.mipmap.trilinear_texture(
            self.tex, uv, self.rast, lod=self.lod, backend="v04",
            plan_cache=cache, frozen_geometry=True,
        )
        self.assertTrue(self._ops("v04_fwd")[-1]["run_postman"])
        tri_id = self._ops("v04_fwd")[-1]["tri_id"]
        self.mipmap.trilinear_texture(
            _Tensor((3, 8, 8), dtype=F32), uv, self.rast, lod=self.lod, backend="v04",
            plan_cache=cache, frozen_geometry=True,
        )
        self.assertFalse(self._ops("v04_fwd")[-1]["run_postman"])
        self.assertIs(self._ops("v04_fwd")[-1]["tri_id"], tri_id)

        first.backward(self.grad)
        backward = self._ops("v04_bwd")[-1]
        self.assertFalse(backward["run_postman"])
        self.assertTrue(backward["run_pack"])
        self.assertIs(backward["tri_id"], tri_id)

        self.rast.bump()
        self.mipmap.trilinear_texture(
            self.tex, uv, self.rast, lod=self.lod, backend="v04",
            plan_cache=cache, frozen_geometry=True,
        )
        self.assertTrue(self._ops("v04_fwd")[-1]["run_postman"])
        self.assertIsNot(self._ops("v04_fwd")[-1]["tri_id"], tri_id)

    def test_v04_missing_binding_is_fail_closed(self):
        cache = self._cache(frozen=True)
        original = _Extension.trilinear_v04_forward
        delattr(_Extension, "trilinear_v04_forward")
        try:
            with self.assertRaises(self.mipmap.MipmapUnavailableError):
                self._interp(cache=cache)
            self.assertEqual(self._ops("v03_fwd"), [])
        finally:
            setattr(_Extension, "trilinear_v04_forward", original)
        with self.assertRaises(ValueError):
            self._interp(backend="v06")

    def test_cross_stream_calls_are_serialized(self):
        cache = self._cache(frozen=True)

        def run(stream_name):
            self.ext.local.stream = stream_name
            return self._interp(cache=cache)

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(run, ("stream-a", "stream-b")))

        calls = self._ops("v04_fwd")
        self.assertEqual(len(calls), 2)
        self.assertEqual({call["stream"] for call in calls}, {"stream-a", "stream-b"})
        self.assertEqual(sum(bool(call["run_postman"]) for call in calls), 1)
        self.assertGreaterEqual(len(self.ext.stream_syncs), 1)

    def test_capture_lease_owns_workspace_and_blocks_eager_or_second_graph(self):
        cache = self._cache(frozen=True)
        self._interp(cache=cache)
        self.assertTrue(self._ops("v04_fwd")[-1]["run_postman"])
        graph1 = _FakeGraph(self.ext, "g1")
        lease = cache.claim_for_graph(graph1)
        with self.assertRaisesRegex(RuntimeError, "GRAPH_OWNED"):
            self._interp(cache=cache)
        try:
            with lease.capture():
                self.ext.local.capturing = True
                self.ext.local.stream = "capture-a"
                self._interp(cache=cache)
                call = self._ops("v04_fwd")[-1]
                self.assertEqual(call["capture_lease"], lease._token)
                self.assertFalse(call["run_postman"])
                self.assertTrue(cache.graph_owned)
                with self.assertRaisesRegex(RuntimeError, "GRAPH_OWNED"):
                    cache.claim_for_graph(_FakeGraph(self.ext, "g2-same-stream"))
                self.ext.local.capturing = False
                self.ext.local.stream = "default"
        finally:
            self.ext.local.capturing = False
            self.ext.local.stream = "default"
        with self.assertRaisesRegex(RuntimeError, "GRAPH_OWNED"):
            self._interp(cache=cache)
        lease.reset()
        self.assertGreaterEqual(self.ext.device_syncs, 1)
        self.assertEqual(graph1.reset_count, 1)
        reset_index = self.ext.events.index(("graph_reset", "g1"))
        release_index = self.ext.events.index(("native_release", lease._token))
        self.assertLess(reset_index, release_index)
        self.assertFalse(cache.graph_owned)
        self._interp(cache=cache)
        self.assertTrue(self._ops("v04_fwd")[-1]["run_postman"])

    def test_graph_replay_checks_frozen_geometry_and_reset_failure_stays_owned(self):
        cache = self._cache(frozen=True)
        self._interp(cache=cache)
        graph = _FakeGraph(self.ext, "g")
        lease = cache.claim_for_graph(graph)
        with lease.capture():
            self.ext.local.capturing = True
            self.ext.local.stream = "capture"
            self._interp(cache=cache)
            self.ext.local.capturing = False
            self.ext.local.stream = "default"

        self.tex.bump()  # texture updates are allowed
        lease.replay()
        self.assertEqual(graph.replay_count, 1)
        self.vertex_uv.bump()  # captured geometry must remain immutable
        with self.assertRaisesRegex(RuntimeError, "GRAPH_GEOMETRY_CHANGED"):
            lease.replay()
        self.assertEqual(graph.replay_count, 1)

        graph.fail_reset = True
        with self.assertRaisesRegex(RuntimeError, "graph reset failed"):
            lease.reset()
        self.assertTrue(cache.graph_owned)
        with self.assertRaisesRegex(RuntimeError, "GRAPH_OWNED"):
            self._interp(cache=cache)
        graph.fail_reset = False
        lease.reset()
        self.assertFalse(cache.graph_owned)

    def test_derived_geometry_syncs_between_streams_not_inside_capture(self):
        cache = self._cache(frozen=True)
        self.ext.local.stream = "stream-a"
        self._interp(cache=cache)
        self.assertEqual(self.ext.python_stream_syncs, [])
        self.ext.local.stream = "stream-b"
        self._interp(cache=cache)
        self.assertGreaterEqual(len(self.ext.python_stream_syncs), 1)

        graph = _FakeGraph(self.ext, "capture-graph")
        lease = cache.claim_for_graph(graph)
        with lease.capture():
            before = len(self.ext.python_stream_syncs)
            self.ext.local.capturing = True
            self.ext.local.stream = "capture-stream"
            self._interp(cache=cache)
            self.assertEqual(len(self.ext.python_stream_syncs), before)
            self.ext.local.capturing = False
            self.ext.local.stream = "default"
        lease.reset()

    def test_capture_rejects_multiple_geometry_bindings_in_one_graph(self):
        cache = self._cache(frozen=True)
        self._interp(cache=cache)
        graph = _FakeGraph(self.ext, "g")
        lease = cache.claim_for_graph(graph)
        with self.assertRaisesRegex(RuntimeError, "MULTIPLE_GEOMETRIES"):
            with lease.capture():
                self.ext.local.capturing = True
                self.ext.local.stream = "capture"
                self._interp(cache=cache)
                self.vertex_uv = _Tensor((4, 2), dtype=F32)
                self._interp(cache=cache)
        self.ext.local.capturing = False
        self.ext.local.stream = "default"
        self.assertFalse(cache.graph_owned)

    def test_legacy_fused_backward_explicitly_stays_v03_after_global_change(self):
        out = self._interp(backend="v03")
        self.mipmap.set_trilinear_backend("v04")
        try:
            out.backward(self.grad)
        finally:
            self.mipmap.set_trilinear_backend("v03")
        self.assertEqual(len(self._ops("v03_bwd")), 1)
        self.assertEqual(len(self._ops("v04_bwd")), 0)


if __name__ == "__main__":
    unittest.main()
