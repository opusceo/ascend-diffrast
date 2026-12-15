// Host-only state transitions for the v0.4.0 temporal plan cache.
//
// The device kernels cannot read host-side tensor metadata.  This header keeps
// the reuse decision explicit and testable without Ascend headers or a device:
// cached Postman CSR may be reused only while every geometry input is the same
// versioned tensor.  Texture contents are deliberately absent from the key
// because they are repacked for every forward and backward call.
#pragma once

#include <cstdint>

namespace ascend_diffrast {
namespace trilinear_v04 {

// Identity is the TensorImpl address; holding the corresponding tensor in the
// binding prevents address reuse while the cached plan is live.  Unversioned
// tensors (for example tensors created in inference mode) never match: the
// cache fails closed and rebuilds the plan rather than guessing that data did
// not change.
struct TensorFingerprint {
    std::uintptr_t identity = 0;
    std::uint32_t version = 0;
    bool versioned = false;

    bool operator==(const TensorFingerprint& other) const {
        return identity != 0 && other.identity != 0 && versioned && other.versioned &&
               identity == other.identity && version == other.version;
    }
};

struct GeometryKey {
    TensorFingerprint uv;
    TensorFingerprint tri_id;
    TensorFingerprint lod;
    TensorFingerprint uv_da;
    bool has_lod = false;
    bool has_uv_da = false;

    bool operator==(const GeometryKey& other) const {
        if (has_lod != other.has_lod || has_uv_da != other.has_uv_da) return false;
        if (!(uv == other.uv) || !(tri_id == other.tri_id)) return false;
        return (!has_lod || lod == other.lod) && (!has_uv_da || uv_da == other.uv_da);
    }

    bool operator!=(const GeometryKey& other) const { return !(*this == other); }
};

// Mutable state owned by one cache workspace.  The binding serializes access
// from different host threads/streams before this state can be reused, while
// calls on one stream retain normal asynchronous stream ordering.
struct WorkspaceReuseState {
    bool valid = false;
    GeometryKey geometry;

    void invalidate() { valid = false; }

    bool can_reuse(const GeometryKey& current) const {
        return valid && geometry == current;
    }

    bool forward_needs_postman(bool frozen_geometry, const GeometryKey& current) const {
        // A non-frozen forward always refreshes the plan and binds it for a
        // possible backward call in the same training step.
        return !(frozen_geometry && can_reuse(current));
    }

    bool backward_needs_postman(const GeometryKey& current) const {
        // Backward may reuse CSR produced by the matching forward even when
        // frozen_geometry is false, but it must rebuild after any mismatch.
        return !can_reuse(current);
    }

    void bind(const GeometryKey& current) {
        geometry = current;
        valid = true;
    }
};

}  // namespace trilinear_v04
}  // namespace ascend_diffrast
