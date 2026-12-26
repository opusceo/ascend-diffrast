"""Ascend C area-weighted NPOT mipmap and trilinear sampling operators.

The only execution path is the compiled Ascend C extension on an NPU. There is
no CPU fallback and no silent substitution: if the extension or the NPU is not
available, the call raises :class:`MipmapUnavailableError` with the stable
``MIPMAP_NPU_UNAVAILABLE`` marker.

Backend policy (0.8.1+): ``v03`` is the default (3-channel fp32 only).
Explicit ``v03``, ``v04``, and ``v05`` never redirect to another backend;
unsupported combinations raise ``ValueError`` before any native kernel call.
Pass ``backend="auto"`` for deterministic, sync-free selection between
``v04`` and ``v05``; inspect the resolved backend via
:func:`resolve_trilinear_backend`.
"""
from __future__ import annotations

from contextlib import nullcontext
import itertools
import threading
from typing import Optional, Tuple, Union

import torch

WRAP = 0
CLAMP = 1
_VALID_DEFAULT_TRILINEAR_BACKENDS = ("v03", "v04", "v05")
_VALID_TRILINEAR_BACKENDS = ("v03", "v04", "v05", "auto")
_DEFAULT_TRILINEAR_BACKEND = "v03"
_GRAPH_LEASE_IDS = itertools.count(1)


class MipmapUnavailableError(RuntimeError):
    """The explicit state returned when the NPU mipmap operator cannot run."""


def _validate_trilinear_backend(backend: Optional[str]) -> str:
    if backend is None:
        return _DEFAULT_TRILINEAR_BACKEND
    if not isinstance(backend, str):
        raise ValueError("backend must be 'v03', 'v04', 'v05', or 'auto'")
    key = backend.lower()
    if key not in _VALID_TRILINEAR_BACKENDS:
        raise ValueError("backend must be 'v03', 'v04', 'v05', or 'auto'")
    return key


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _validate_storage_dtype_id(storage_dtype_id: int) -> int:
    if isinstance(storage_dtype_id, bool) or not isinstance(storage_dtype_id, int):
        raise ValueError("storage_dtype_id must be 0 ('fp32'), 1 ('bf16'), or 2 ('fp16')")
    if storage_dtype_id not in (0, 1, 2):
        raise ValueError("storage_dtype_id must be 0 ('fp32'), 1 ('bf16'), or 2 ('fp16')")
    return storage_dtype_id


def _estimate_fine_tiles(h: int, w: int, channels: int, coarse_budget_bytes: int) -> int:
    h = _validate_positive_int(h, "h")
    w = _validate_positive_int(w, "w")
    channels = _validate_positive_int(channels, "channels")
    coarse_budget_bytes = _validate_coarse_budget(coarse_budget_bytes)
    sizes = [(h, w)]
    while sizes[-1][0] != 1 or sizes[-1][1] != 1:
        sizes.append(((sizes[-1][0] + 1) // 2, (sizes[-1][1] + 1) // 2))
    used = 0
    coarse_start = len(sizes)
    if coarse_budget_bytes > 0:
        for lv in range(len(sizes) - 1, -1, -1):
            lh, lw = sizes[lv]
            elems = ((channels * lh * lw + 7) // 8) * 8
            nxt = used + elems * 4
            if nxt > coarse_budget_bytes:
                break
            used = nxt
            coarse_start = lv
    total = 0
    for lv in range(coarse_start):
        lh, lw = sizes[lv]
        total += ((lw + 31) // 32) * ((lh + 31) // 32)
    return total


def _v04_incompatibility_reasons(
    h: int,
    w: int,
    channels: int,
    coarse_budget_bytes: int,
    storage_dtype_id: int,
) -> Tuple[str, ...]:
    """Return every deterministic reason why v04 cannot execute this shape."""
    reasons = []
    if channels != 3:
        reasons.append(f"channels={channels} != 3")
    if storage_dtype_id != 0:
        reasons.append(f"storage_dtype_id={storage_dtype_id} != 0 (non-fp32)")
    if _estimate_fine_tiles(h, w, channels, coarse_budget_bytes) > 8192:
        reasons.append("fine_tiles > 8192")
    return tuple(reasons)


def resolve_trilinear_backend(
    h: int,
    w: int,
    channels: int,
    coarse_budget_bytes: int,
    backend: Optional[str] = None,
    storage_dtype_id: int = 0,
) -> str:
    """Resolve and validate the exact trilinear backend without host-device sync.

    - ``"v03"`` (default): 3-channel fp32 only; raises ``ValueError`` otherwise.
    - ``"v04"``: 3-channel fp32 and ``fine_tiles <= 8192`` only; never redirects
      to ``v05``, raises ``ValueError`` with concrete reasons otherwise.
    - ``"v05"``: always selects ``v05``.
    - ``"auto"``: deterministically picks ``v04`` when supported, else ``v05``.
    """
    h = _validate_positive_int(h, "h")
    w = _validate_positive_int(w, "w")
    channels = _validate_positive_int(channels, "channels")
    coarse_budget_bytes = _validate_coarse_budget(coarse_budget_bytes)
    storage_dtype_id = _validate_storage_dtype_id(storage_dtype_id)
    selected = _validate_trilinear_backend(backend)
    if selected == "v03":
        reasons = []
        if channels != 3:
            reasons.append(f"channels={channels} != 3")
        if storage_dtype_id != 0:
            reasons.append(f"storage_dtype_id={storage_dtype_id} != 0 (non-fp32)")
        if reasons:
            raise ValueError(
                f"v03 backend does not support this configuration ({', '.join(reasons)}); "
                "use backend='v05' or backend='auto'"
            )
        return "v03"
    if selected == "v04":
        reasons = _v04_incompatibility_reasons(h, w, channels, coarse_budget_bytes, storage_dtype_id)
        if reasons:
            raise ValueError(
                f"v04 backend does not support this configuration ({', '.join(reasons)}); "
                "use backend='v05' or backend='auto'"
            )
        return "v04"
    if selected == "v05":
        return "v05"
    reasons = _v04_incompatibility_reasons(h, w, channels, coarse_budget_bytes, storage_dtype_id)
    return "v05" if reasons else "v04"


def get_trilinear_backend() -> str:
    """Return the active default trilinear backend ('v03', 'v04' or 'v05')."""
    return _DEFAULT_TRILINEAR_BACKEND


def set_trilinear_backend(backend: str) -> str:
    """Set the concrete default trilinear backend ('v03', 'v04' or 'v05')."""
    global _DEFAULT_TRILINEAR_BACKEND
    if not isinstance(backend, str) or backend.lower() not in _VALID_DEFAULT_TRILINEAR_BACKENDS:
        raise ValueError("default backend must be 'v03', 'v04', or 'v05' (not 'auto')")
    _DEFAULT_TRILINEAR_BACKEND = backend.lower()
    return _DEFAULT_TRILINEAR_BACKEND


def _validate_storage_dtype(storage_dtype: str) -> int:
    if not isinstance(storage_dtype, str):
        raise ValueError("storage_dtype must be 'fp32', 'bf16', or 'fp16'")
    key = storage_dtype.lower()
    if key == "fp32":
        return 0
    if key == "bf16":
        return 1
    if key == "fp16":
        return 2
    raise ValueError("storage_dtype must be 'fp32', 'bf16', or 'fp16'")


def _validate_coarse_budget(coarse_budget_bytes: int) -> int:
    if type(coarse_budget_bytes) is not int or coarse_budget_bytes < 0:
        raise ValueError("coarse_budget_bytes must be a non-negative integer")
    return coarse_budget_bytes


def _tensor_version(tensor) -> Optional[int]:
    try:
        return int(tensor._version)
    except (AttributeError, RuntimeError):
        return None


def _is_current_stream_capturing() -> bool:
    query = getattr(getattr(torch, "npu", None), "is_current_stream_capturing", None)
    return bool(query()) if callable(query) else False


def _current_npu_stream():
    getter = getattr(getattr(torch, "npu", None), "current_stream", None)
    if not callable(getter):
        raise RuntimeError(
            "TRILINEAR_V04_PLAN_CACHE_STREAM_UNAVAILABLE: torch.npu.current_stream is required"
        )
    return getter()


def _same_stream(left, right) -> bool:
    if left is right:
        return True
    try:
        return bool(left == right)
    except Exception:
        return False


def _synchronize_stream(stream, reason: str) -> None:
    if stream is None:
        return
    synchronize = getattr(stream, "synchronize", None)
    if callable(synchronize):
        synchronize()
        return
    fallback = getattr(getattr(torch, "npu", None), "synchronize", None)
    if callable(fallback):
        fallback()
        return
    raise RuntimeError(
        f"TRILINEAR_V04_PLAN_CACHE_STREAM_SYNC_UNAVAILABLE: {reason}; refusing unsynchronized reuse"
    )


class PlanCacheGraphLease:
    """Exclusive graph ownership for one mutable ``TrilinearV04PlanCache`` workspace.

    A lease validates frozen geometry tensor versions before every replay, because
    replay executes only device graph nodes and does not rerun Python/C++ host
    checks.  The workspace stays unavailable to eager calls and additional graphs
    until ``reset()``/``release()`` unloads the graph and returns ownership.
    """

    def __init__(self, cache, graph, token: int):
        self._cache = cache
        self._graph = graph
        self._token = token
        self._lifecycle_lock = threading.RLock()
        self._capturing = False
        self._released = False

    @property
    def graph(self):
        if self._released:
            raise RuntimeError("TRILINEAR_V04_GRAPH_RELEASED: graph lease has been released")
        return self._graph

    def capture(self):
        return _GraphCaptureContext(self)

    def _begin_capture(self) -> None:
        if self._released or self._capturing:
            raise RuntimeError("TRILINEAR_V04_GRAPH_INVALID_STATE: cannot begin capture")
        if _is_current_stream_capturing():
            raise RuntimeError(
                "TRILINEAR_V04_GRAPH_CAPTURE_ORDER: enter lease.capture() before torch.npu.graph/"
                "NPUGraph.capture_begin so streams can be synchronized and ownership acquired"
            )
        self._cache._begin_graph_capture(self._token)
        self._capturing = True

    def _finish_capture(self) -> None:
        self._cache._finish_graph_capture(self._token)
        self._capturing = False

    def _abort_capture(self) -> None:
        self._capturing = False
        self.reset()

    def verify_replay(self) -> None:
        with self._lifecycle_lock:
            if self._released:
                raise RuntimeError("TRILINEAR_V04_GRAPH_RELEASED: graph lease has been released")
            self._cache._verify_graph_replay(self._token)

    def replay(self):
        with self._lifecycle_lock:
            if self._released or self._graph is None:
                raise RuntimeError("TRILINEAR_V04_GRAPH_RELEASED: graph lease has been released")
            self._cache._verify_graph_replay(self._token)
            return self._graph.replay()

    def reset(self) -> None:
        with self._lifecycle_lock:
            if self._released:
                return
            graph = self._graph
            if graph is None:
                self._released = True
                return
            synchronize = getattr(getattr(torch, "npu", None), "synchronize", None)
            if not callable(synchronize):
                raise RuntimeError(
                    "TRILINEAR_V04_GRAPH_RELEASE_SYNC_UNAVAILABLE: cache remains graph-owned"
                )
            synchronize()
            reset = getattr(graph, "reset", None)
            if not callable(reset):
                raise RuntimeError(
                    "TRILINEAR_V04_GRAPH_RESET_UNAVAILABLE: NPUGraph.reset is required before workspace reuse"
                )
            try:
                reset()
                self._cache._native.release_graph_lease(self._token)
                self._cache._release_graph(self._token)
            except Exception:
                # Ownership stays with the graph if unload/release was not confirmed.
                raise
            self._graph = None
            self._released = True

    release = reset

    def __del__(self):
        if getattr(self, "_released", True):
            return
        try:
            self.reset()
        except BaseException:
            # Fail closed: if graph unload cannot be confirmed, the cache remains owned.
            pass


class _GraphCaptureContext:
    def __init__(self, lease: PlanCacheGraphLease):
        self.lease = lease

    def __enter__(self):
        self.lease._begin_capture()
        return self.lease

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.lease._finish_capture()
            return False
        try:
            self.lease._abort_capture()
        except Exception as reset_exc:
            raise RuntimeError(
                f"TRILINEAR_V04_GRAPH_ABORT_FAILED: capture failed ({exc_type.__name__}); "
                f"graph reset/release failed: {reset_exc}; cache remains graph-owned"
            ) from reset_exc
        return False


def _tri_ids_from_raster(rast, *, rounded: bool):
    with torch.no_grad() if hasattr(torch, "no_grad") else nullcontext():
        if rounded:
            return _normalize_raster_tri_ids(rast[3])
        return rast[3].to(torch.int32).contiguous()


class TrilinearV04PlanCache:
    """Python owner of a native v04 plan cache and versioned derived geometry.

    The native cache validates UV/LOD/tri_id identities and versions.  This
    wrapper additionally keeps raster-derived tri_ids and barycentric UVs
    stable across calls so ``frozen_geometry`` can reuse CSR while only the
    texture changes.  Any in-place PyTorch update increments the input version
    and forces a fresh derivation and native Postman rebuild.
    """

    def __init__(self, native):
        object.__setattr__(self, "_native", native)
        object.__setattr__(self, "_lock", threading.RLock())
        object.__setattr__(self, "_raster_source", None)
        object.__setattr__(self, "_raster_version", None)
        object.__setattr__(self, "_raster_stream", None)
        object.__setattr__(self, "_exact_tri_ids", None)
        object.__setattr__(self, "_rounded_tri_ids", None)
        object.__setattr__(self, "_interp_sources", None)
        object.__setattr__(self, "_interp_versions", None)
        object.__setattr__(self, "_interp_validate", None)
        object.__setattr__(self, "_interp_geometry", None)
        object.__setattr__(self, "_interp_stream", None)
        object.__setattr__(self, "_state", "eager")
        object.__setattr__(self, "_graph_token", None)
        object.__setattr__(self, "_capture_open", False)
        object.__setattr__(self, "_capture_geometry", [])
        object.__setattr__(self, "_capture_versions", {})
        object.__setattr__(self, "_capture_kernel_key", None)
        object.__setattr__(self, "_capture_snapshot", ())

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_native"), name)

    def __setattr__(self, name, value):
        if name == "frozen_geometry":
            with object.__getattribute__(self, "_lock"):
                self._assert_operation_allowed_locked(False)
                setattr(object.__getattribute__(self, "_native"), name, value)
            return
        if name.startswith("_"):
            object.__setattr__(self, name, value)
            return
        raise AttributeError(f"{name} is read-only")

    def invalidate(self):
        with self._lock:
            self._assert_operation_allowed_locked(False)
            for stream in self._derived_streams():
                _synchronize_stream(stream, "plan cache invalidation")
            object.__getattribute__(self, "_native").invalidate()
            self._clear_geometry_cache(sync_streams=False)

    def _clear_geometry_cache(self, *, sync_streams: bool):
        if sync_streams:
            for stream in self._derived_streams():
                _synchronize_stream(stream, "derived geometry cache clear")
        object.__setattr__(self, "_raster_source", None)
        object.__setattr__(self, "_raster_version", None)
        object.__setattr__(self, "_raster_stream", None)
        object.__setattr__(self, "_exact_tri_ids", None)
        object.__setattr__(self, "_rounded_tri_ids", None)
        object.__setattr__(self, "_interp_sources", None)
        object.__setattr__(self, "_interp_versions", None)
        object.__setattr__(self, "_interp_validate", None)
        object.__setattr__(self, "_interp_geometry", None)
        object.__setattr__(self, "_interp_stream", None)

    def _derived_streams(self):
        streams = []
        for stream in (self._raster_stream, self._interp_stream):
            if stream is not None and not any(_same_stream(stream, seen) for seen in streams):
                streams.append(stream)
        return streams

    def _assert_operation_allowed_locked(self, capturing: bool):
        if capturing:
            if self._state != "capturing" or not self._capture_open:
                raise RuntimeError(
                    "TRILINEAR_V04_PLAN_CACHE_CAPTURE_LEASE_REQUIRED: enter claim_for_graph(graph)"
                    " and lease.capture() before capturing v0.4 operations"
                )
        elif self._state != "eager":
            raise RuntimeError(
                "TRILINEAR_V04_PLAN_CACHE_GRAPH_OWNED: a live NPUGraph owns this workspace; "
                "eager use is forbidden until lease.reset()/release()"
            )

    def _transition_derived_stream_locked(self, attribute: str, current, capturing: bool):
        previous = getattr(self, attribute)
        if previous is not None and not _same_stream(previous, current) and not capturing:
            _synchronize_stream(previous, "derived geometry cross-stream reuse")
        object.__setattr__(self, attribute, current)

    def _record_capture_tensors_locked(self, tensors):
        for tensor in tensors:
            if tensor is None:
                continue
            version = _tensor_version(tensor)
            if version is None:
                raise RuntimeError(
                    "TRILINEAR_V04_GRAPH_GEOMETRY_UNVERSIONED: captured geometry tensors "
                    "must have PyTorch version counters"
                )
            key = id(tensor)
            prior = self._capture_versions.get(key)
            if prior is not None and prior != version:
                raise RuntimeError(
                    "TRILINEAR_V04_GRAPH_GEOMETRY_CHANGED_DURING_CAPTURE"
                )
            if prior is None:
                self._capture_versions[key] = version
                self._capture_geometry.append((tensor, version))

    def _enter_operation(self, capturing: bool, sources=(), kernel_tensors=None):
        with self._lock:
            self._assert_operation_allowed_locked(capturing)
            if not capturing:
                return
            self._record_capture_tensors_locked(sources)
            if kernel_tensors is not None:
                self._record_capture_tensors_locked(kernel_tensors)
                key = tuple((id(t), _tensor_version(t)) for t in kernel_tensors if t is not None)
                if self._capture_kernel_key is None:
                    object.__setattr__(self, "_capture_kernel_key", key)
                elif self._capture_kernel_key != key:
                    raise RuntimeError(
                        "TRILINEAR_V04_PLAN_CACHE_MULTIPLE_GEOMETRIES: one cache/workspace "
                        "can capture only one geometry binding per graph"
                    )

    def _active_capture_token(self) -> int:
        with self._lock:
            self._assert_operation_allowed_locked(True)
            return int(self._graph_token)

    def claim_for_graph(self, graph):
        if not callable(getattr(graph, "replay", None)) or not callable(getattr(graph, "reset", None)):
            raise ValueError("graph must provide callable replay() and reset()")
        with self._lock:
            if self._state != "eager":
                raise RuntimeError(
                    "TRILINEAR_V04_PLAN_CACHE_GRAPH_OWNED: cache already belongs to a graph lease"
                )
            token = next(_GRAPH_LEASE_IDS)
            object.__setattr__(self, "_state", "claimed")
            object.__setattr__(self, "_graph_token", token)
            object.__setattr__(self, "_capture_open", False)
            object.__setattr__(self, "_capture_geometry", [])
            object.__setattr__(self, "_capture_versions", {})
            object.__setattr__(self, "_capture_kernel_key", None)
            object.__setattr__(self, "_capture_snapshot", ())
            return PlanCacheGraphLease(self, graph, token)

    def _begin_graph_capture(self, token: int):
        with self._lock:
            if self._state != "claimed" or self._graph_token != token or self._capture_open:
                raise RuntimeError("TRILINEAR_V04_GRAPH_INVALID_STATE: cannot begin capture")
            try:
                for stream in self._derived_streams():
                    _synchronize_stream(stream, "graph capture precondition")
                self._native.prepare_graph_capture(token)
            except Exception:
                object.__setattr__(self, "_state", "eager")
                object.__setattr__(self, "_graph_token", None)
                raise
            object.__setattr__(self, "_capture_geometry", [])
            object.__setattr__(self, "_capture_versions", {})
            object.__setattr__(self, "_capture_kernel_key", None)
            object.__setattr__(self, "_capture_snapshot", ())
            object.__setattr__(self, "_capture_open", True)
            object.__setattr__(self, "_state", "capturing")

    def _finish_graph_capture(self, token: int):
        with self._lock:
            if self._state != "capturing" or self._graph_token != token or not self._capture_open:
                raise RuntimeError("TRILINEAR_V04_GRAPH_INVALID_STATE: cannot finish capture")
            object.__setattr__(self, "_capture_snapshot", tuple(self._capture_geometry))
            object.__setattr__(self, "_capture_open", False)
            object.__setattr__(self, "_state", "captured")

    def _verify_graph_replay(self, token: int):
        with self._lock:
            if (self._state != "captured" or self._graph_token != token or self._capture_open
                    or not bool(getattr(self._native, "graph_owned", False))):
                raise RuntimeError(
                    "TRILINEAR_V04_GRAPH_INVALID_STATE: captured graph lease is not active"
                )
            for tensor, version in self._capture_snapshot:
                if _tensor_version(tensor) != version:
                    raise RuntimeError(
                        "TRILINEAR_V04_GRAPH_GEOMETRY_CHANGED: geometry tensor changed after capture; "
                        "host checks do not run on replay, so recapture with a new cache is required"
                    )

    def _release_graph(self, token: int):
        with self._lock:
            if self._graph_token != token or self._state not in ("claimed", "capturing", "captured"):
                raise RuntimeError("TRILINEAR_V04_GRAPH_INVALID_STATE: cannot release graph lease")
            object.__setattr__(self, "_state", "eager")
            object.__setattr__(self, "_graph_token", None)
            object.__setattr__(self, "_capture_open", False)
            object.__setattr__(self, "_capture_geometry", [])
            object.__setattr__(self, "_capture_versions", {})
            object.__setattr__(self, "_capture_kernel_key", None)
            object.__setattr__(self, "_capture_snapshot", ())
            self._clear_geometry_cache(sync_streams=False)

    def _tri_ids_for_raster(self, rast, *, rounded: bool, capturing: bool = False):
        with self._lock:
            self._assert_operation_allowed_locked(capturing)
            version = _tensor_version(rast)
            if version is None:
                if capturing:
                    raise RuntimeError(
                        "TRILINEAR_V04_GRAPH_GEOMETRY_UNVERSIONED: raster has no version counter"
                    )
                return _tri_ids_from_raster(rast, rounded=rounded)
            current = _current_npu_stream()
            if self._raster_source is rast and self._raster_version == version:
                key = "_rounded_tri_ids" if rounded else "_exact_tri_ids"
                cached = object.__getattribute__(self, key)
                if cached is not None:
                    self._transition_derived_stream_locked("_raster_stream", current, capturing)
                    if capturing:
                        self._record_capture_tensors_locked((rast, cached))
                    return cached
            else:
                self._transition_derived_stream_locked("_raster_stream", current, capturing)
                object.__setattr__(self, "_raster_source", rast)
                object.__setattr__(self, "_raster_version", version)
                object.__setattr__(self, "_exact_tri_ids", None)
                object.__setattr__(self, "_rounded_tri_ids", None)
            self._transition_derived_stream_locked("_raster_stream", current, capturing)
            ids = _tri_ids_from_raster(rast, rounded=rounded)
            object.__setattr__(self, "_rounded_tri_ids" if rounded else "_exact_tri_ids", ids)
            if capturing:
                self._record_capture_tensors_locked((rast, ids))
            return ids

    def _interpolated_geometry(
        self, vertex_uv, rast, tri, *, validate_indices: bool, capturing: bool = False
    ):
        with self._lock:
            self._assert_operation_allowed_locked(capturing)
            current = _current_npu_stream()
            versions = (_tensor_version(vertex_uv), _tensor_version(rast), _tensor_version(tri))
            sources = (vertex_uv, rast, tri)
            if (None not in versions and self._interp_sources is not None and
                    all(old is new for old, new in zip(self._interp_sources, sources)) and
                    self._interp_versions == versions and self._interp_validate == bool(validate_indices)):
                self._transition_derived_stream_locked("_interp_stream", current, capturing)
                if capturing:
                    self._record_capture_tensors_locked((*sources, *self._interp_geometry))
                return self._interp_geometry
            self._transition_derived_stream_locked("_interp_stream", current, capturing)
            object.__setattr__(self, "_interp_sources", None)
            object.__setattr__(self, "_interp_versions", None)
            object.__setattr__(self, "_interp_validate", None)
            object.__setattr__(self, "_interp_geometry", None)
            with torch.no_grad() if hasattr(torch, "no_grad") else nullcontext():
                tri_idx = tri.long().contiguous()
                if not validate_indices:
                    tri_idx = tri_idx.clamp(0, vertex_uv.shape[0] - 1)
                ids = _normalize_raster_tri_ids(rast[3], num_tris=int(tri_idx.shape[0]))
                packed = vertex_uv[tri_idx].contiguous()
                index = (ids.long() - 1).clamp_min(0).clamp_max(int(tri_idx.shape[0]) - 1)
                corners = packed[index]
                weights = torch.stack((rast[0], rast[1], 1 - (rast[0] + rast[1])), dim=1)
                uv = (weights.unsqueeze(2) * corners).sum(dim=1).T.contiguous()
            imported = (tri_idx, ids, uv)
            if None not in versions:
                object.__setattr__(self, "_interp_sources", sources)
                object.__setattr__(self, "_interp_versions", versions)
                object.__setattr__(self, "_interp_validate", bool(validate_indices))
                object.__setattr__(self, "_interp_geometry", imported)
            if capturing:
                self._record_capture_tensors_locked((*sources, *imported))
            return imported


def _native_plan_cache(plan_cache):
    if isinstance(plan_cache, TrilinearV04PlanCache):
        return object.__getattribute__(plan_cache, "_native")
    return plan_cache


def _prepare_plan_cache(plan_cache, capturing: bool):
    if plan_cache is None:
        if capturing:
            raise RuntimeError(
                "TRILINEAR_V04_PLAN_CACHE_REQUIRED_FOR_CAPTURE: pass an explicit "
                "TrilinearV04PlanCache and use claim_for_graph(graph) before capture"
            )
        return
    if isinstance(plan_cache, TrilinearV04PlanCache):
        plan_cache._enter_operation(capturing)
        return
    if capturing:
        raise RuntimeError(
            "TRILINEAR_V04_PLAN_CACHE_CAPTURE_LEASE_REQUIRED: capture requires the public "
            "TrilinearV04PlanCache wrapper owned by a graph lease"
        )


def _load_extension(required: str):
    try:
        import torch_npu  # noqa: F401
    except ImportError as exc:  # pragma: no cover - depends on the host
        raise MipmapUnavailableError(
            "MIPMAP_NPU_UNAVAILABLE: torch_npu is not importable; the operator has no CPU fallback"
        ) from exc

    try:
        if not torch.npu.is_available():
            raise MipmapUnavailableError(
                "MIPMAP_NPU_UNAVAILABLE: no NPU device is available; the operator has no CPU fallback"
            )
    except AttributeError as exc:
        raise MipmapUnavailableError(
            "MIPMAP_NPU_UNAVAILABLE: the torch.npu device interface is missing"
        ) from exc

    try:
        from . import _ascend_diffrast_c as _C
    except ImportError as exc:  # pragma: no cover - depends on the build
        raise MipmapUnavailableError(
            "MIPMAP_NPU_UNAVAILABLE: the Ascend C extension is not compiled or not importable"
        ) from exc

    if not hasattr(_C, required):
        raise MipmapUnavailableError(
            f"MIPMAP_NPU_UNAVAILABLE: this extension build does not contain {required}"
        )
    return _C


def _validate_block_dim(block_dim: int) -> int:
    if type(block_dim) is not int:
        raise ValueError("block_dim must be an integer")
    value = block_dim
    if not (1 <= value <= 32):
        raise ValueError("block_dim must be in [1, 32]")
    return value


def _validate_boundary(boundary_mode: Union[str, int]) -> int:
    if isinstance(boundary_mode, int) and not isinstance(boundary_mode, bool):
        if boundary_mode in (WRAP, CLAMP):
            return boundary_mode
        raise ValueError("boundary_mode must be 0 ('wrap') or 1 ('clamp')")
    if isinstance(boundary_mode, str):
        key = boundary_mode.lower()
        if key == "wrap":
            return WRAP
        if key == "clamp":
            return CLAMP
    raise ValueError("boundary_mode must be 'wrap' (0) or 'clamp' (1)")


def _check_npu_fp32_tensor(tensor: torch.Tensor, name: str) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor")
    if tensor.dtype != torch.float32:
        raise ValueError(f"{name} must be float32")
    if tensor.device.type != "npu":
        raise MipmapUnavailableError(
            f"MIPMAP_NPU_UNAVAILABLE: {name} must be on NPU; the operator has no CPU fallback"
        )


def _normalize_raster_tri_ids(
    rast_id_row: torch.Tensor,
    num_tris: Optional[int] = None,
) -> torch.Tensor:
    """Round float raster triangle IDs to int32 and optionally zero out-of-range IDs."""
    tri_ids = (rast_id_row + 0.5).to(torch.int32).contiguous()
    if num_tris is not None:
        in_range = (tri_ids > 0) & (tri_ids <= int(num_tris))
        tri_ids = torch.where(in_range, tri_ids, torch.zeros_like(tri_ids)).contiguous()
    return tri_ids


def _validate_base_shape(base_shape: Tuple[int, int]) -> Tuple[int, int]:
    if not isinstance(base_shape, (tuple, list)) or len(base_shape) != 2:
        raise ValueError("base_shape must be (H, W)")
    h, w = int(base_shape[0]), int(base_shape[1])
    if h < 1 or w < 1:
        raise ValueError("base_shape dimensions must be positive")
    return h, w


def mipmap_level(tex: torch.Tensor, block_dim: int = 32) -> torch.Tensor:
    """Compute one area-weighted NPOT mipmap level on the NPU."""
    _check_npu_fp32_tensor(tex, "tex")
    if tex.dim() != 3 or tex.shape[0] < 1:
        raise ValueError("tex must have shape [C, H, W] with C >= 1")
    block_dim = _validate_block_dim(block_dim)
    _C = _load_extension("mipmap_level")
    return _C.mipmap_level(tex.contiguous(), block_dim)


def mipmap_level_backward(
    grad_out: torch.Tensor,
    input_shape: Tuple[int, int],
    block_dim: int = 32,
) -> torch.Tensor:
    """Adjoint of one area-weighted NPOT mipmap level."""
    _check_npu_fp32_tensor(grad_out, "grad_out")
    if grad_out.dim() != 3 or grad_out.shape[0] < 1:
        raise ValueError("grad_out must have shape [C, OH, OW] with C >= 1")
    h, w = _validate_base_shape(input_shape)
    if tuple(grad_out.shape[1:]) != ((h + 1) // 2, (w + 1) // 2):
        raise ValueError("grad_out shape does not match input_shape")
    block_dim = _validate_block_dim(block_dim)
    _C = _load_extension("mipmap_level_backward")
    return _C.mipmap_level_backward(grad_out.contiguous(), h, w, block_dim)


def build_mipmap_pyramid(tex: torch.Tensor, block_dim: int = 32) -> torch.Tensor:
    """Build a 512B-aligned packed area-weighted NPOT mipmap pyramid on the NPU."""
    _check_npu_fp32_tensor(tex, "tex")
    if tex.dim() != 3 or tex.shape[0] < 1:
        raise ValueError("tex must have shape [C, H, W] with C >= 1")
    block_dim = _validate_block_dim(block_dim)
    _C = _load_extension("build_mipmap_pyramid")
    return _C.build_mipmap_pyramid(tex.contiguous(), block_dim)


def pullback_mipmap_pyramid(
    d_levels: torch.Tensor,
    base_shape: Tuple[int, int],
    block_dim: int = 32,
    channels: int = 3,
) -> torch.Tensor:
    """Pull back packed pyramid gradients to the base texture [C, H, W] on the NPU."""
    _check_npu_fp32_tensor(d_levels, "d_levels")
    if d_levels.dim() != 1:
        raise ValueError("d_levels must be a 1-D packed pyramid gradient tensor")
    if type(channels) is not int or channels < 1:
        raise ValueError("channels must be a positive integer")
    h, w = _validate_base_shape(base_shape)
    block_dim = _validate_block_dim(block_dim)
    _C = _load_extension("pullback_mipmap_pyramid")
    if channels == 3:
        return _C.pullback_mipmap_pyramid(d_levels.contiguous(), h, w, block_dim)
    return _C.pullback_mipmap_pyramid(d_levels.contiguous(), h, w, block_dim, channels)


def _validate_lod_or_uv_da(
    lod: Optional[torch.Tensor],
    uv_da: Optional[torch.Tensor],
    n: int,
    device: torch.device,
) -> None:
    if (lod is None) == (uv_da is None):
        raise ValueError("exactly one of lod or uv_da must be provided")
    if lod is not None:
        _check_npu_fp32_tensor(lod, "lod")
        if lod.dim() != 1 or int(lod.shape[0]) != n:
            raise ValueError("lod must have shape [N]")
        if lod.device != device:
            raise ValueError("Expected inputs on the same NPU")
    if uv_da is not None:
        _check_npu_fp32_tensor(uv_da, "uv_da")
        if uv_da.dim() != 2 or tuple(uv_da.shape) != (4, n):
            raise ValueError("uv_da must have shape [4, N]")
        if uv_da.device != device:
            raise ValueError("Expected inputs on the same NPU")


def _validate_sampling_inputs(
    pyramid: torch.Tensor,
    base_shape: Tuple[int, int],
    uv: torch.Tensor,
    tri_id: torch.Tensor,
    lod: Optional[torch.Tensor],
    uv_da: Optional[torch.Tensor],
    boundary_mode: Union[str, int],
    block_dim: int,
):
    _check_npu_fp32_tensor(pyramid, "pyramid")
    if pyramid.dim() != 1:
        raise ValueError("pyramid must be a 1-D packed FP32 tensor")
    h, w = _validate_base_shape(base_shape)
    _check_npu_fp32_tensor(uv, "uv")
    if uv.dim() != 2 or uv.shape[0] != 2:
        raise ValueError("uv must have shape [2, N]")
    n = int(uv.shape[1])
    if not isinstance(tri_id, torch.Tensor) or tri_id.dtype != torch.int32:
        raise ValueError("tri_id must be an int32 torch.Tensor")
    if tri_id.device.type != "npu":
        raise MipmapUnavailableError(
            "MIPMAP_NPU_UNAVAILABLE: tri_id is on CPU; the operator has no CPU fallback"
        )
    if tri_id.dim() != 1 or int(tri_id.shape[0]) != n:
        raise ValueError("tri_id must have shape [N]")
    _validate_lod_or_uv_da(lod, uv_da, n, pyramid.device)
    mode = _validate_boundary(boundary_mode)
    bdim = _validate_block_dim(block_dim)
    if any(t.device != pyramid.device for t in (uv, tri_id) if t is not None):
        raise ValueError("Expected sampling inputs on one NPU")
    return h, w, n, mode, bdim


def create_trilinear_plan_cache(
    base_shape: Tuple[int, int],
    sample_count: int,
    device: Union[torch.device, str] = "npu:0",
    *,
    boundary_mode: Union[str, int] = "wrap",
    coarse_budget_bytes: int = 81920,
    frozen_geometry: bool = False,
):
    """Allocate a static NPU TrilinearV04PlanCache handle for Temporal Plan Reuse."""
    h, w = _validate_base_shape(base_shape)
    if type(sample_count) is not int or sample_count < 0:
        raise ValueError("sample_count must be a non-negative integer")
    mode = _validate_boundary(boundary_mode)
    budget = _validate_coarse_budget(coarse_budget_bytes)
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.type != "npu":
        raise MipmapUnavailableError(
            "MIPMAP_NPU_UNAVAILABLE: plan_cache requires an NPU device; no CPU fallback"
        )
    _C = _load_extension("create_trilinear_v04_plan_cache")
    native = _C.create_trilinear_v04_plan_cache(
        h, w, sample_count, dev, mode, budget, bool(frozen_geometry)
    )
    return TrilinearV04PlanCache(native)


def trilinear_forward(
    pyramid: torch.Tensor,
    base_shape: Tuple[int, int],
    uv: torch.Tensor,
    tri_id: torch.Tensor,
    *,
    lod: Optional[torch.Tensor] = None,
    uv_da: Optional[torch.Tensor] = None,
    boundary_mode: Union[str, int] = "wrap",
    block_dim: int = 32,
    backend: Optional[str] = None,
    plan_cache=None,
    frozen_geometry: bool = False,
    coarse_budget_bytes: int = 81920,
) -> torch.Tensor:
    """Trilinear forward sampling over a packed mipmap pyramid on the NPU."""
    h, w, _, mode, bdim = _validate_sampling_inputs(
        pyramid, base_shape, uv, tri_id, lod, uv_da, boundary_mode, block_dim
    )
    selected = _validate_trilinear_backend(backend)
    if selected in ("v05", "auto"):
        raise ValueError("Use trilinear_texture for v05/auto sampling")
    if selected == "v04":
        budget = _validate_coarse_budget(coarse_budget_bytes)
        try:
            resolve_trilinear_backend(h, w, 3, budget, selected, 0)
        except ValueError as exc:
            raise ValueError(
                f"{exc}; low-level trilinear_forward does not support v05/auto — "
                "use trilinear_texture(..., backend='v05' or 'auto')"
            ) from exc
        capturing = _is_current_stream_capturing()
        _prepare_plan_cache(plan_cache, capturing)
        _C = _load_extension("trilinear_v04_forward")
        uv_c = uv.contiguous()
        tri_c = tri_id.contiguous()
        lod_c = None if lod is None else lod.contiguous()
        uv_da_c = None if uv_da is None else uv_da.contiguous()
        capture_lease = 0
        if isinstance(plan_cache, TrilinearV04PlanCache):
            plan_cache._enter_operation(
                capturing,
                sources=(uv, tri_id, lod, uv_da, uv_c, tri_c, lod_c, uv_da_c),
                kernel_tensors=(uv_c, tri_c, lod_c, uv_da_c),
            )
            if capturing:
                capture_lease = plan_cache._active_capture_token()
        out, _ = _C.trilinear_v04_forward(
            pyramid.contiguous(),
            h,
            w,
            uv_c,
            tri_c,
            lod_c,
            uv_da_c,
            mode,
            bdim,
            _native_plan_cache(plan_cache),
            bool(frozen_geometry),
            budget,
            capture_lease,
        )
        return out
    _C = _load_extension("trilinear_forward")
    return _C.trilinear_forward(
        pyramid.contiguous(),
        h,
        w,
        uv.contiguous(),
        tri_id.contiguous(),
        None if lod is None else lod.contiguous(),
        None if uv_da is None else uv_da.contiguous(),
        mode,
        bdim,
    )


def trilinear_backward(
    pyramid: torch.Tensor,
    base_shape: Tuple[int, int],
    uv: torch.Tensor,
    tri_id: torch.Tensor,
    grad_out: torch.Tensor,
    *,
    lod: Optional[torch.Tensor] = None,
    uv_da: Optional[torch.Tensor] = None,
    boundary_mode: Union[str, int] = "wrap",
    with_lod: bool = True,
    block_dim: int = 32,
    backend: Optional[str] = None,
    plan_cache=None,
    coarse_budget_bytes: int = 81920,
    use_pregather_go: bool = False,
):
    """Deterministic atomic-free trilinear backward over a packed mipmap pyramid on the NPU.

    Returns ``(d_levels, d_uv, d_lod, d_uv_da)``.
    """
    h, w, n, mode, bdim = _validate_sampling_inputs(
        pyramid, base_shape, uv, tri_id, lod, uv_da, boundary_mode, block_dim
    )
    _check_npu_fp32_tensor(grad_out, "grad_out")
    if grad_out.device != pyramid.device:
        raise ValueError("Gradient and pyramid must share one NPU")
    if grad_out.dim() != 2 or tuple(grad_out.shape) != (3, n):
        raise ValueError("grad_out must have shape [3, N]")
    selected = _validate_trilinear_backend(backend)
    if selected in ("v05", "auto"):
        raise ValueError("Use trilinear_texture for v05/auto sampling")
    if selected == "v04":
        budget = _validate_coarse_budget(coarse_budget_bytes)
        try:
            resolve_trilinear_backend(h, w, 3, budget, selected, 0)
        except ValueError as exc:
            raise ValueError(
                f"{exc}; low-level trilinear_backward does not support v05/auto — "
                "use trilinear_texture(..., backend='v05' or 'auto')"
            ) from exc
        capturing = _is_current_stream_capturing()
        _prepare_plan_cache(plan_cache, capturing)
        _C = _load_extension("trilinear_v04_backward")
        uv_c = uv.contiguous()
        tri_c = tri_id.contiguous()
        lod_c = None if lod is None else lod.contiguous()
        uv_da_c = None if uv_da is None else uv_da.contiguous()
        capture_lease = 0
        if isinstance(plan_cache, TrilinearV04PlanCache):
            plan_cache._enter_operation(
                capturing,
                sources=(uv, tri_id, lod, uv_da, uv_c, tri_c, lod_c, uv_da_c),
                kernel_tensors=(uv_c, tri_c, lod_c, uv_da_c),
            )
            if capturing:
                capture_lease = plan_cache._active_capture_token()
        return _C.trilinear_v04_backward(
            pyramid.contiguous(),
            h,
            w,
            uv_c,
            tri_c,
            grad_out.contiguous(),
            lod_c,
            uv_da_c,
            mode,
            bool(with_lod),
            bdim,
            _native_plan_cache(plan_cache),
            budget,
            bool(use_pregather_go),
            capture_lease,
        )
    _C = _load_extension("trilinear_backward")
    return _C.trilinear_backward(
        pyramid.contiguous(),
        h,
        w,
        uv.contiguous(),
        tri_id.contiguous(),
        grad_out.contiguous(),
        None if lod is None else lod.contiguous(),
        None if uv_da is None else uv_da.contiguous(),
        mode,
        bool(with_lod),
        bdim,
    )


class _TrilinearTextureFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        tex_soa: torch.Tensor,
        uv_soa: torch.Tensor,
        tri_id: torch.Tensor,
        lod: Optional[torch.Tensor],
        uv_da: Optional[torch.Tensor],
        boundary_mode: int,
        block_dim: int,
        backend: str,
        plan_cache,
        frozen_geometry: bool,
        coarse_budget_bytes: int,
        storage_dtype_id: int = 0,
    ) -> torch.Tensor:
        channels = int(tex_soa.shape[0])
        h, w = int(tex_soa.shape[1]), int(tex_soa.shape[2])
        actual_backend = resolve_trilinear_backend(
            h, w, channels, coarse_budget_bytes, backend, storage_dtype_id
        )
        use_v05 = actual_backend == "v05"
        capturing = _is_current_stream_capturing() if actual_backend in ("v04", "v05") else False
        if use_v05 and capturing:
            raise RuntimeError("v05 requires eager execution with a per-forward workspace")
        if actual_backend in ("v04", "v05"):
            _prepare_plan_cache(plan_cache, capturing)
        pyramid = build_mipmap_pyramid(tex_soa, block_dim=block_dim)
        uv_c = uv_soa.contiguous()
        tri_c = tri_id.contiguous()
        lod_c = lod.contiguous() if lod is not None else None
        uv_da_c = uv_da.contiguous() if uv_da is not None else None
        if use_v05:
            _C = _load_extension("trilinear_v05_forward")
            # Swizzled samples belong to this autograd node, even for static UVs.
            native_cache = _C.create_trilinear_v05_plan_cache(
                h, w, channels, int(uv_c.shape[1]), tex_soa.device,
                boundary_mode, coarse_budget_bytes, bool(frozen_geometry), storage_dtype_id
            )
            out = _C.trilinear_v05_forward(
                pyramid.contiguous(),
                h,
                w,
                channels,
                uv_c,
                tri_c,
                lod_c,
                uv_da_c,
                boundary_mode,
                block_dim,
                native_cache,
                bool(frozen_geometry),
                coarse_budget_bytes,
                0,
                storage_dtype_id,
            )
            ctx.v05_native_cache = native_cache
            ctx.plan_cache = plan_cache
            ctx.use_v05 = True
        elif backend == "v04":
            _C = _load_extension("trilinear_v04_forward")
            capture_lease = 0
            if isinstance(plan_cache, TrilinearV04PlanCache):
                plan_cache._enter_operation(
                    capturing,
                    sources=(uv_soa, tri_id, lod, uv_da, uv_c, tri_c, lod_c, uv_da_c),
                    kernel_tensors=(uv_c, tri_c, lod_c, uv_da_c),
                )
                if capturing:
                    capture_lease = plan_cache._active_capture_token()
            out, active_cache = _C.trilinear_v04_forward(
                pyramid.contiguous(),
                h,
                w,
                uv_c,
                tri_c,
                lod_c,
                uv_da_c,
                boundary_mode,
                block_dim,
                _native_plan_cache(plan_cache),
                bool(frozen_geometry),
                coarse_budget_bytes,
                capture_lease,
            )
            ctx.plan_cache = (
                plan_cache if isinstance(plan_cache, TrilinearV04PlanCache)
                else TrilinearV04PlanCache(active_cache)
            )
            ctx.use_v05 = False
        else:
            out = trilinear_forward(
                pyramid,
                (h, w),
                uv_c,
                tri_c,
                lod=lod_c,
                uv_da=uv_da_c,
                boundary_mode=boundary_mode,
                block_dim=block_dim,
                backend="v03",
            )
            ctx.plan_cache = None
            ctx.use_v05 = False
        ctx.save_for_backward(
            pyramid,
            uv_c,
            tri_c,
            lod_c if lod_c is not None else pyramid.new_empty(0),
            uv_da_c if uv_da_c is not None else pyramid.new_empty(0),
        )
        ctx.has_lod = lod is not None
        ctx.has_uv_da = uv_da is not None
        ctx.base_shape = (h, w)
        ctx.channels = channels
        ctx.boundary_mode = boundary_mode
        ctx.block_dim = block_dim
        ctx.backend = backend
        ctx.coarse_budget_bytes = coarse_budget_bytes
        return out

    @staticmethod
    def backward(ctx, grad_out_soa: torch.Tensor):
        pyramid, uv_soa, tri_id, lod_saved, uv_da_saved = ctx.saved_tensors
        lod = lod_saved if ctx.has_lod else None
        uv_da = uv_da_saved if ctx.has_uv_da else None
        if getattr(ctx, "use_v05", False):
            _C = _load_extension("trilinear_v05_backward")
            need_grad_uv = bool(ctx.needs_input_grad[1] or ctx.needs_input_grad[3] or ctx.needs_input_grad[4])
            d_levels, d_uv, d_lod, d_uv_da = _C.trilinear_v05_backward(
                pyramid.contiguous(),
                ctx.base_shape[0],
                ctx.base_shape[1],
                ctx.channels,
                uv_soa,
                tri_id,
                grad_out_soa.contiguous(),
                lod,
                uv_da,
                ctx.boundary_mode,
                ctx.has_lod,
                ctx.block_dim,
                ctx.v05_native_cache,
                ctx.coarse_budget_bytes,
                0,
                need_grad_uv,
            )
            d_tex = pullback_mipmap_pyramid(
                d_levels, ctx.base_shape, block_dim=ctx.block_dim, channels=ctx.channels
            )
            if not need_grad_uv:
                return d_tex, None, None, None, None, None, None, None, None, None, None, None
            return d_tex, d_uv, None, d_lod, d_uv_da, None, None, None, None, None, None, None
        d_levels, d_uv, d_lod, d_uv_da = trilinear_backward(
            pyramid,
            ctx.base_shape,
            uv_soa,
            tri_id,
            grad_out_soa.contiguous(),
            lod=lod,
            uv_da=uv_da,
            boundary_mode=ctx.boundary_mode,
            with_lod=ctx.has_lod,
            block_dim=ctx.block_dim,
            backend=ctx.backend,
            plan_cache=ctx.plan_cache,
            coarse_budget_bytes=ctx.coarse_budget_bytes,
        )
        d_tex = pullback_mipmap_pyramid(d_levels, ctx.base_shape, block_dim=ctx.block_dim)
        return d_tex, d_uv, None, d_lod, d_uv_da, None, None, None, None, None, None, None


def trilinear_texture(
    tex_soa: torch.Tensor,
    uv_soa: torch.Tensor,
    rast_soa: torch.Tensor,
    *,
    lod: Optional[torch.Tensor] = None,
    uv_da: Optional[torch.Tensor] = None,
    boundary_mode: Union[str, int] = "wrap",
    block_dim: int = 32,
    backend: Optional[str] = None,
    plan_cache=None,
    frozen_geometry: bool = False,
    coarse_budget_bytes: int = 81920,
    storage_dtype: str = "fp32",
) -> torch.Tensor:
    """End-to-end differentiable trilinear mipmap sampling over planar SoA [C, H, W] on NPU."""
    _check_npu_fp32_tensor(tex_soa, "tex_soa")
    if tex_soa.dim() != 3 or tex_soa.shape[0] < 1:
        raise ValueError("tex_soa must have shape [C, H, W] with C >= 1")
    _check_npu_fp32_tensor(rast_soa, "rast_soa")
    if rast_soa.dim() != 2 or rast_soa.shape[0] != 4:
        raise ValueError("rast_soa must have shape [4, N]")
    mode = _validate_boundary(boundary_mode)
    bdim = _validate_block_dim(block_dim)
    selected = _validate_trilinear_backend(backend)
    storage_dtype_id = _validate_storage_dtype(storage_dtype)
    budget = _validate_coarse_budget(coarse_budget_bytes)
    resolved = resolve_trilinear_backend(
        int(tex_soa.shape[1]),
        int(tex_soa.shape[2]),
        int(tex_soa.shape[0]),
        budget,
        selected,
        storage_dtype_id,
    )
    _check_npu_fp32_tensor(uv_soa, "uv_soa")
    if uv_soa.shape != (2, rast_soa.shape[1]):
        raise ValueError("uv_soa must match raster length [2, N]")
    if any(t.device != tex_soa.device for t in (rast_soa, uv_soa)):
        raise ValueError("Expected inputs on the same NPU")
    _validate_lod_or_uv_da(lod, uv_da, int(rast_soa.shape[1]), tex_soa.device)
    capturing = _is_current_stream_capturing() if resolved in ("v04", "v05") else False
    if resolved == "v05" and capturing:
        raise RuntimeError("v05 requires eager execution with a per-forward workspace")
    if resolved == "v04":
        _prepare_plan_cache(plan_cache, capturing)
    if isinstance(plan_cache, TrilinearV04PlanCache):
        tri_id = plan_cache._tri_ids_for_raster(rast_soa, rounded=True, capturing=capturing)
    else:
        tri_id = _normalize_raster_tri_ids(rast_soa[3])
    return _TrilinearTextureFn.apply(
        tex_soa.contiguous(),
        uv_soa.contiguous(),
        tri_id,
        lod,
        uv_da,
        mode,
        bdim,
        resolved,
        plan_cache,
        bool(frozen_geometry),
        budget,
        storage_dtype_id,
    )


class _FusedTexture(torch.autograd.Function):
    @staticmethod
    def forward(ctx, tex, packed, bary, ids, lod, mode, blocks):
        h, w = tex.shape[1:]
        pyramid = build_mipmap_pyramid(tex, blocks)
        ctx.save_for_backward(pyramid, packed, bary, ids, lod)
        ctx.shape, ctx.mode, ctx.blocks = (h, w), mode, blocks
        return _load_extension("trilinear_forward").trilinear_forward(
            pyramid, h, w, bary, ids, lod, None, mode, blocks, packed)

    @staticmethod
    def backward(ctx, grad):
        pyramid, packed, bary, ids, lod = ctx.saved_tensors
        index = (ids.long() - 1).clamp_min(0)
        corners = packed[index]
        a, b = bary
        weights = torch.stack((a, b, 1 - (a + b)), dim=1)
        uv = (weights.unsqueeze(2) * corners).sum(dim=1).T.contiguous()
        levels, duv, dlod, _ = trilinear_backward(
            pyramid, ctx.shape, uv, ids, grad.contiguous(), lod=lod,
            boundary_mode=ctx.mode, block_dim=ctx.blocks, with_lod=lod.requires_grad,
            backend="v03")
        dtex = pullback_mipmap_pyramid(levels, ctx.shape, ctx.blocks)
        dpacked = torch.zeros_like(packed)
        dpacked.index_add_(0, index, weights.unsqueeze(2) * duv.T.unsqueeze(1))
        dbary = ((corners[:, :2] - corners[:, 2:]) * duv.T.unsqueeze(1)).sum(dim=2).T
        return dtex, dpacked, dbary, None, dlod, None, None


class _FusedTextureV04(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        tex,
        vertex_uv,
        tri_idx,
        bary,
        ids,
        lod,
        uv,
        mode,
        blocks,
        plan_cache,
        frozen_geometry,
        coarse_budget_bytes,
    ):
        h, w = int(tex.shape[1]), int(tex.shape[2])
        capturing = _is_current_stream_capturing()
        _prepare_plan_cache(plan_cache, capturing)
        pyramid = build_mipmap_pyramid(tex, blocks)
        _C = _load_extension("trilinear_v04_forward")
        capture_lease = 0
        if isinstance(plan_cache, TrilinearV04PlanCache):
            plan_cache._enter_operation(
                capturing,
                sources=(vertex_uv, tri_idx, bary, ids, uv, lod),
                kernel_tensors=(uv, ids, lod),
            )
            if capturing:
                capture_lease = plan_cache._active_capture_token()
        out, active_cache = _C.trilinear_v04_forward(
            pyramid.contiguous(),
            h,
            w,
            uv.contiguous(),
            ids.contiguous(),
            lod.contiguous(),
            None,
            mode,
            blocks,
            _native_plan_cache(plan_cache),
            bool(frozen_geometry),
            coarse_budget_bytes,
            capture_lease,
        )
        ctx.plan_cache = (
            plan_cache if isinstance(plan_cache, TrilinearV04PlanCache)
            else TrilinearV04PlanCache(active_cache)
        )
        ctx.save_for_backward(pyramid, vertex_uv, tri_idx, bary, ids, lod, uv)
        ctx.shape = (h, w)
        ctx.mode = mode
        ctx.blocks = blocks
        ctx.with_lod = bool(lod.requires_grad)
        ctx.coarse_budget_bytes = coarse_budget_bytes
        return out

    @staticmethod
    def backward(ctx, grad):
        pyramid, vertex_uv, tri_idx, bary, ids, lod, uv = ctx.saved_tensors
        capturing = _is_current_stream_capturing()
        _prepare_plan_cache(ctx.plan_cache, capturing)
        if isinstance(ctx.plan_cache, TrilinearV04PlanCache):
            ctx.plan_cache._enter_operation(
                capturing,
                sources=(vertex_uv, tri_idx, bary, ids, uv, lod),
                kernel_tensors=(uv, ids, lod),
            )
        levels, duv, dlod, _ = trilinear_backward(
            pyramid,
            ctx.shape,
            uv,
            ids,
            grad.contiguous(),
            lod=lod,
            boundary_mode=ctx.mode,
            with_lod=ctx.with_lod,
            block_dim=ctx.blocks,
            backend="v04",
            plan_cache=ctx.plan_cache,
            coarse_budget_bytes=ctx.coarse_budget_bytes,
        )
        dtex = pullback_mipmap_pyramid(levels, ctx.shape, ctx.blocks)

        index = (ids.long() - 1).clamp_min(0)
        packed = vertex_uv[tri_idx].contiguous()
        corners = packed[index]
        a, b = bary
        weights = torch.stack((a, b, 1 - (a + b)), dim=1)
        dpacked = torch.zeros_like(packed)
        dpacked.index_add_(0, index, weights.unsqueeze(2) * duv.T.unsqueeze(1))
        dbary = ((corners[:, :2] - corners[:, 2:]) * duv.T.unsqueeze(1)).sum(dim=2).T
        g_vertex_uv = torch.zeros_like(vertex_uv)
        for k in range(3):
            g_vertex_uv.index_add_(0, tri_idx[:, k], dpacked[:, k, :])
        return (
            dtex,
            g_vertex_uv,
            None,
            dbary,
            None,
            dlod,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def interpolate_trilinear(
    tex,
    vertex_uv,
    rast,
    tri,
    *,
    lod,
    boundary_mode="wrap",
    block_dim=32,
    validate_indices=False,
    backend=None,
    plan_cache=None,
    frozen_geometry=False,
    coarse_budget_bytes=81920,
):
    """Fuse barycentric interpolation and explicit-LOD sampling. Raster IDs are one-based.

    ``backend="v03"`` selects the original fused kernel. ``backend="v04"``
    evaluates the same barycentric UV mapping and passes it to the v04
    trilinear engine, including its optional versioned plan cache. The global
    default remains ``v03``.
    """
    for name, t in (("tex", tex), ("vertex_uv", vertex_uv), ("rast", rast), ("lod", lod)):
        _check_npu_fp32_tensor(t, name)
        if t.device != tex.device:
            raise ValueError("All inputs must share one NPU")
    if tex.ndim != 3 or tex.shape[0] != 3 or vertex_uv.ndim != 2 or vertex_uv.shape[1] != 2:
        raise ValueError("Expected tex [3,H,W] and vertex_uv [V,2]")
    if rast.ndim != 2 or rast.shape[0] != 4 or lod.shape != (rast.shape[1],):
        raise ValueError("Expected raster [4,N] and lod [N]")
    if (not isinstance(tri, torch.Tensor) or tri.device != tex.device or tri.dtype not in
            (torch.int32, torch.int64) or tri.ndim != 2 or tri.shape[1] != 3 or not tri.shape[0]):
        raise ValueError("Expected nonempty NPU integer triangles [T,3]")
    selected = _validate_trilinear_backend(backend)
    if selected in ("v05", "auto"):
        raise ValueError("Use trilinear_texture for v05/auto sampling")
    ids = rast[3]
    if validate_indices:
        if ((tri < 0) | (tri >= vertex_uv.shape[0])).any().item():
            raise ValueError("Triangle vertex index out of bounds")
        if ((ids < 0) | (ids > tri.shape[0]) | (ids != ids.round())).any().item():
            raise ValueError("Raster IDs must be integers in [0,T]")
    mode = _validate_boundary(boundary_mode)
    blocks = _validate_block_dim(block_dim)
    if selected == "v04":
        budget = _validate_coarse_budget(coarse_budget_bytes)
        try:
            resolve_trilinear_backend(int(tex.shape[1]), int(tex.shape[2]), 3, budget, selected, 0)
        except ValueError as exc:
            raise ValueError(
                f"{exc}; interpolate_trilinear does not support v05/auto — "
                "use trilinear_texture(..., backend='v05' or 'auto')"
            ) from exc
        capturing = _is_current_stream_capturing()
        _prepare_plan_cache(plan_cache, capturing)
        if isinstance(plan_cache, TrilinearV04PlanCache):
            tri_idx, tri_ids, uv = plan_cache._interpolated_geometry(
                vertex_uv, rast, tri, validate_indices=bool(validate_indices), capturing=capturing
            )
        else:
            with torch.no_grad() if hasattr(torch, "no_grad") else nullcontext():
                tri_idx = tri.long().contiguous()
                if not validate_indices:
                    tri_idx = tri_idx.clamp(0, vertex_uv.shape[0] - 1)
                tri_ids = _normalize_raster_tri_ids(rast[3], num_tris=int(tri_idx.shape[0]))
                packed = vertex_uv[tri_idx].contiguous()
                index = (tri_ids.long() - 1).clamp_min(0).clamp_max(int(tri_idx.shape[0]) - 1)
                corners = packed[index]
                weights = torch.stack((rast[0], rast[1], 1 - (rast[0] + rast[1])), dim=1)
                uv = (weights.unsqueeze(2) * corners).sum(dim=1).T.contiguous()
        return _FusedTextureV04.apply(
            tex.contiguous(),
            vertex_uv.contiguous(),
            tri_idx,
            rast[:2].contiguous(),
            tri_ids,
            lod.contiguous(),
            uv,
            mode,
            blocks,
            plan_cache,
            bool(frozen_geometry),
            budget,
        )

    tri_idx = tri.long()
    if not validate_indices:
        tri_idx = tri_idx.clamp(0, vertex_uv.shape[0] - 1)
    tri_ids = _normalize_raster_tri_ids(ids, num_tris=int(tri_idx.shape[0]))
    return _FusedTexture.apply(
        tex.contiguous(),
        vertex_uv[tri_idx].contiguous(),
        rast[:2].contiguous(),
        tri_ids,
        lod.contiguous(),
        mode,
        blocks,
    )
