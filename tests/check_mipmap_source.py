#!/usr/bin/env python3
"""Static source-boundary checks for the V03 mipmap operator.

This is not a compiler and not a proof of correctness. It checks the explicit
source contract: the device kernels contain no host planner, no dense weight
matrix, no dynamic allocation and no CPU/torch fallback; the host planner keeps
the exact integer weights.
"""
from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
KERNEL = ROOT / "mipmap_area_kernel.cpp"
PLAN = ROOT / "mipmap_plan.h"
BINDING = ROOT / "python" / "ascend_diffrast_ext.cpp"
WRAPPER = ROOT / "python" / "ascend_diffrast" / "mipmap.py"


def require(text: str, needle: str, where: str) -> None:
    if needle not in text:
        raise SystemExit(f"MIPMAP_SOURCE_CHECK_FAILED: {where} is missing {needle!r}")


def forbid(text: str, needle: str, where: str) -> None:
    if needle in text:
        raise SystemExit(f"MIPMAP_SOURCE_CHECK_FAILED: {where} contains forbidden {needle!r}")


def main() -> int:
    kernel = KERNEL.read_text(encoding="utf-8")
    plan = PLAN.read_text(encoding="utf-8")
    binding = BINDING.read_text(encoding="utf-8")
    wrapper = WRAPPER.read_text(encoding="utf-8")
    autopilot = (ROOT / "python" / "ascend_diffrast" / "autopilot.py").read_text(encoding="utf-8")

    backward = (ROOT / "mipmap_area_backward_kernel.cpp").read_text(encoding="utf-8")
    tri_plan = (ROOT / "trilinear_plan.h").read_text(encoding="utf-8")
    tri_fwd = (ROOT / "trilinear_forward_kernel.cpp").read_text(encoding="utf-8")
    tri_bwd = (ROOT / "trilinear_backward_kernel.cpp").read_text(encoding="utf-8")
    v04_cache_state = (ROOT / "trilinear_v04_cache_state.h").read_text(encoding="utf-8")
    v04_fwd = (ROOT / "trilinear_v04_forward_kernel.cpp").read_text(encoding="utf-8")
    v04_bwd = (ROOT / "trilinear_v04_backward_kernel.cpp").read_text(encoding="utf-8")

    require(kernel, "mipmap_horizontal_area_kernel", "kernel")
    require(kernel, "mipmap_vertical_area_kernel", "kernel")
    require(kernel, "mipmap_level_do", "kernel")
    require(kernel, "AscendC::DataCopyPad", "kernel")
    require(kernel, "AscendC::GetBlockIdx", "kernel")
    require(kernel, "MIP_MAX_TAPS = 3", "kernel")
    forbid(kernel, "std::vector", "kernel")
    forbid(kernel, "malloc(", "kernel")
    forbid(kernel, "#include \"mipmap_plan.h\"", "kernel")
    forbid(kernel, "torch", "kernel")

    require(backward, "mipmap_horizontal_backward_kernel", "backward kernel")
    require(backward, "mipmap_vertical_backward_kernel", "backward kernel")
    require(backward, "mipmap_level_backward_do", "backward kernel")
    require(backward, "AscendC::DataCopyPad", "backward kernel")
    require(backward, "MIP_BWD_MAX_INV = 2", "backward kernel")
    forbid(backward, "std::vector", "backward kernel")
    forbid(backward, "malloc(", "backward kernel")
    forbid(backward, "SetAtomic", "backward kernel")
    forbid(backward, "#include \"mipmap_plan.h\"", "backward kernel")
    forbid(backward, "torch", "backward kernel")

    require(plan, "plan_axis_area", "planner")
    require(plan, "num[static_cast<size_t>(j) * kMaxTaps", "planner")
    require(plan, "inv_out", "planner")
    require(plan, "kMaxInverseTaps = 2", "planner")
    require(plan, "sum != out->den", "planner")
    require(plan, "workspace_bytes", "planner")
    forbid(plan, "std::vector<std::vector", "planner")
    forbid(plan, "#include <torch", "planner")

    require(binding, "mipmap_level_do", "binding")
    require(binding, "mipmap_level_backward_do", "binding")
    require(binding, "launch_trilinear_forward", "binding")
    require(binding, "trilinear_backward_do", "binding")
    require(binding, "MIPMAP_PLAN_INVALID", "binding")
    require(binding, "TRILINEAR_PLAN_INVALID", "binding")
    require(wrapper, "mipmap_level_backward", "python wrapper")
    require(wrapper, "trilinear_forward", "python wrapper")
    require(wrapper, "trilinear_backward", "python wrapper")
    require(wrapper, "trilinear_texture", "python wrapper")
    require(wrapper, "MIPMAP_NPU_UNAVAILABLE", "python wrapper")
    require(wrapper, "no CPU fallback", "python wrapper")
    require(wrapper, "_DEFAULT_TRILINEAR_BACKEND = \"v03\"", "python wrapper")
    require(wrapper, "class TrilinearV04PlanCache", "python wrapper")
    require(wrapper, "_FusedTextureV04", "python wrapper")
    require(wrapper, "def interpolate_trilinear", "python wrapper")
    require(wrapper, "trilinear_v04_forward", "python wrapper")
    require(wrapper, "trilinear_v04_backward", "python wrapper")
    require(wrapper, "is_current_stream_capturing", "python wrapper")
    require(wrapper, "class PlanCacheGraphLease", "python wrapper")
    require(wrapper, "claim_for_graph", "python wrapper")
    require(wrapper, "GRAPH_OWNED", "python wrapper")
    require(wrapper, "GRAPH_GEOMETRY_CHANGED", "python wrapper")
    require(wrapper, "_synchronize_stream", "python wrapper")
    require(wrapper, "backend=\"v03\"", "python wrapper")
    forbid(wrapper, "torch.device(\"cpu\")", "python wrapper")

    require(binding, "trilinear_v04_cache_state.h", "binding")
    require(binding, "version_counter()", "binding")
    require(binding, "aclrtSynchronizeStream", "binding")
    require(binding, "capture_stream", "binding")
    require(binding, "graph_lease", "binding")
    require(binding, "prepare_graph_capture", "binding")
    require(binding, "release_graph_lease", "binding")
    require(binding, "TRILINEAR_V04_PLAN_CACHE_GRAPH_OWNED", "binding")
    require(binding, "TRILINEAR_V04_PLAN_CACHE_REQUIRED_FOR_CAPTURE", "binding")
    require(binding, "run_postman ? 1 : 0", "binding")
    forbid(binding, "cache->valid", "binding")
    forbid(binding, "run_postman_and_pack", "binding")

    require(v04_cache_state, "forward_needs_postman", "v04 cache state")
    require(v04_cache_state, "backward_needs_postman", "v04 cache state")
    require(v04_cache_state, "versioned", "v04 cache state")
    require(v04_fwd, "run_postman", "v04 forward")
    require(v04_bwd, "run_postman", "v04 backward")
    require(v04_bwd, "run_pack", "v04 backward")
    require(v04_bwd, "launch_pack_swizzled_fine_levels", "v04 backward")
    forbid(v04_bwd, "run_postman_and_pack", "v04 backward")

    require(autopilot, "plan_cache=None", "autopilot")
    require(autopilot, "claim_for_graph", "autopilot")
    require(autopilot, "lease.replay()", "autopilot")
    require(autopilot, "step.release", "autopilot")

    require(tri_plan, "#include <utility>", "trilinear planner")
    require(tri_plan, "kAlignmentBytes = 512", "trilinear planner")
    require(tri_plan, "lod_from_uv_da", "trilinear planner")
    require(tri_plan, "kMaxBinnedTiles", "trilinear planner")
    forbid(tri_plan, "#include <torch", "trilinear planner")

    require(tri_fwd, "trilinear_forward_kernel", "trilinear forward kernel")
    require(tri_fwd, "launch_trilinear_forward", "trilinear forward kernel")
    require(tri_fwd, "AscendC::DataCopyPad", "trilinear forward kernel")
    require(tri_fwd, "AscendC::PipeBarrier", "trilinear forward kernel")
    forbid(tri_fwd, "SetAtomic", "trilinear forward kernel")
    forbid(tri_fwd, "std::vector", "trilinear forward kernel")
    forbid(tri_fwd, "malloc(", "trilinear forward kernel")
    forbid(tri_fwd, "torch", "trilinear forward kernel")

    require(tri_bwd, "trilinear_backward_uv_lod_kernel", "trilinear backward kernel")
    require(tri_bwd, "trilinear_bin_count_kernel", "trilinear backward kernel")
    require(tri_bwd, "trilinear_bin_scatter_kernel", "trilinear backward kernel")
    require(tri_bwd, "trilinear_bwd_texel_tiled_kernel", "trilinear backward kernel")
    require(tri_bwd, "trilinear_backward_do", "trilinear backward kernel")
    require(tri_bwd, "AscendC::DataCopyPad", "trilinear backward kernel")
    require(tri_bwd, "AscendC::PipeBarrier", "trilinear backward kernel")
    forbid(tri_bwd, "SetAtomic", "trilinear backward kernel")
    forbid(tri_bwd, "dlev_g.SetValue", "trilinear backward kernel")
    forbid(tri_bwd, "std::vector", "trilinear backward kernel")
    forbid(tri_bwd, "malloc(", "trilinear backward kernel")
    forbid(tri_bwd, "torch", "trilinear backward kernel")

    print("MIPMAP_SOURCE_CHECK_OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
