// Offline regression tests for TrilinearV04PlanCache reuse and invalidation.
// No Ascend C headers, torch_npu, or device allocation is used.
#include <cassert>
#include <cstdint>
#include <iostream>

#include "trilinear_v04_cache_state.h"

namespace v04 = ascend_diffrast::trilinear_v04;

static v04::TensorFingerprint fp(std::uintptr_t id, std::uint32_t version, bool versioned = true) {
    v04::TensorFingerprint out;
    out.identity = id;
    out.version = version;
    out.versioned = versioned;
    return out;
}

static v04::GeometryKey base_key() {
    v04::GeometryKey key;
    key.uv = fp(0x100, 3);
    key.tri_id = fp(0x200, 5);
    key.lod = fp(0x300, 7);
    key.has_lod = true;
    return key;
}

int main() {
    const auto key = base_key();
    v04::WorkspaceReuseState state;

    // Empty cache must build Postman and pack in both directions.
    assert(state.forward_needs_postman(true, key));
    assert(state.forward_needs_postman(false, key));
    assert(state.backward_needs_postman(key));

    state.bind(key);
    assert(state.can_reuse(key));
    assert(!state.forward_needs_postman(true, key));
    assert(state.forward_needs_postman(false, key));
    assert(!state.backward_needs_postman(key));

    // A texture-only update keeps the same geometry key and may reuse CSR.
    assert(state.can_reuse(base_key()));

    // UV identity or version change invalidates.
    auto changed = base_key();
    changed.uv = fp(0x101, 3);
    assert(!state.can_reuse(changed));
    assert(state.forward_needs_postman(true, changed));
    assert(state.backward_needs_postman(changed));
    changed = base_key();
    changed.uv = fp(0x100, 4);
    assert(!state.can_reuse(changed));

    // LOD identity or version change invalidates.
    changed = base_key();
    changed.lod = fp(0x301, 7);
    assert(!state.can_reuse(changed));
    changed = base_key();
    changed.lod = fp(0x300, 8);
    assert(!state.can_reuse(changed));

    // tri_id identity or version change invalidates.
    changed = base_key();
    changed.tri_id = fp(0x201, 5);
    assert(!state.can_reuse(changed));
    changed = base_key();
    changed.tri_id = fp(0x200, 6);
    assert(!state.can_reuse(changed));

    // Switching between explicit LOD and uv_da is a new geometry contract.
    changed = base_key();
    changed.has_lod = false;
    changed.has_uv_da = true;
    changed.uv_da = fp(0x400, 1);
    assert(!state.can_reuse(changed));
    state.bind(changed);
    assert(state.can_reuse(changed));
    assert(!state.can_reuse(key));

    // Explicit invalidation forces both forward and backward to rebuild.
    state.invalidate();
    assert(!state.valid);
    assert(state.forward_needs_postman(true, changed));
    assert(state.backward_needs_postman(changed));

    // Unversioned/inference tensors fail closed even with the same address.
    auto unversioned = base_key();
    unversioned.uv = fp(0x900, 0, false);
    v04::WorkspaceReuseState infer_state;
    infer_state.bind(unversioned);
    assert(!infer_state.can_reuse(unversioned));
    assert(infer_state.forward_needs_postman(true, unversioned));
    assert(infer_state.backward_needs_postman(unversioned));

    // Independent cache workspaces do not share mutable state.
    v04::WorkspaceReuseState stream_a;
    v04::WorkspaceReuseState stream_b;
    stream_a.bind(key);
    assert(stream_a.can_reuse(key));
    assert(!stream_b.valid);
    assert(stream_b.forward_needs_postman(true, key));
    assert(stream_b.backward_needs_postman(key));

    std::cout << "TRILINEAR_V04_CACHE_STATE_TESTS_OK\n";
    return 0;
}
