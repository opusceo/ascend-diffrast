"""Offline verification of the 13 frozen vectors and npot1517_mixed kinks.

Verifies without NPU hardware that:
1. All 13 frozen JSON vectors match the exact area-weighted NPOT oracle in
   float64 to machine precision (proving the frozen oracle itself is valid).
2. All 12 vectors without active float32 texel-center kinks also pass
   verbatim under float32-input quantization with unchanged strict tolerances.
3. The three npot1517_mixed discrepancies (pixel 0 v=0.9f h=15, pixel 1 v=0.7f
   h=15, pixel 3 u=0.7f w=5) are exact left-vs-right texel-center kinks caused
   by float32 input quantization, including the d_base relative difference
   1.231e-3 at (1, 12, 1).
4. Moving each of the three coordinates by +1 ULP crosses strictly to the
   right-hand side of the texel center.
"""
import json
import math
import unittest
import numpy as np

from test_trilinear_v04_npu import VECTORS_DIR, _check_backward, _check_forward
from test_v07062_vectors_npu import reference_from_inputs


class V070KinkOfflineTests(unittest.TestCase):
    def test_frozen_vectors_exact_in_float64(self):
        manifest = json.loads((VECTORS_DIR / "vectors_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["vectors"]), 13)
        for item in manifest["vectors"]:
            vec = json.loads((VECTORS_DIR / item["file"]).read_text(encoding="utf-8"))
            name = vec["name"]
            _, h, w = vec["texture"]["shape"]
            tex = np.array(vec["texture"]["data"], dtype=np.float64).reshape(3, h, w)
            uv = np.array(vec["uv"], dtype=np.float64)
            lod = np.array(vec["lod"], dtype=np.float64)
            cov = np.array(vec["coverage"], dtype=np.int32)
            with_lod = vec["mode"] == "backward_lod"
            gout = None if vec["mode"] == "inference" else np.array(vec["grad_out"], dtype=np.float64)
            ref = reference_from_inputs(tex, uv, lod, cov, gout, vec["boundary"], with_lod)
            np.testing.assert_allclose(ref["out"], np.array(vec["expected"]["out"]), atol=1e-14, rtol=0, err_msg=name)
            if gout is not None:
                for l, want_dl in enumerate(vec["expected"]["d_levels"]):
                    np.testing.assert_allclose(ref["d_levels"][l], np.array(want_dl), atol=1e-14, rtol=0, err_msg=f"{name}.lv{l}")
                np.testing.assert_allclose(ref["d_base"], np.array(vec["expected"]["d_base"]), atol=1e-14, rtol=0, err_msg=f"{name}.d_base")
                np.testing.assert_allclose(ref["d_uv"], np.array(vec["expected"]["d_uv"]), atol=1e-14, rtol=0, err_msg=f"{name}.d_uv")
                if with_lod:
                    np.testing.assert_allclose(ref["d_lod"], np.array(vec["expected"]["d_lod"]), atol=1e-14, rtol=0, err_msg=f"{name}.d_lod")

    def test_non_kink_vectors_match_oracle_from_float32_inputs(self):
        manifest = json.loads((VECTORS_DIR / "vectors_manifest.json").read_text(encoding="utf-8"))
        kink_vectors = []
        for item in manifest["vectors"]:
            vec = json.loads((VECTORS_DIR / item["file"]).read_text(encoding="utf-8"))
            name = vec["name"]
            _, h, w = vec["texture"]["shape"]
            tex = np.array(vec["texture"]["data"], dtype=np.float32).reshape(3, h, w)
            uv = np.array(vec["uv"], dtype=np.float32)
            lod = np.array(vec["lod"], dtype=np.float32)
            cov = np.array(vec["coverage"], dtype=np.int32)
            with_lod = vec["mode"] == "backward_lod"
            gout = None if vec["mode"] == "inference" else np.array(vec["grad_out"], dtype=np.float32)
            ref = reference_from_inputs(tex, uv, lod, cov, gout, vec["boundary"], with_lod)
            _check_forward(self, ref["out"], np.array(vec["expected"]["out"]), f"{name}.out")
            if ref["active_kinks"]:
                kink_vectors.append((name, sorted(ref["active_kinks"])))
                continue
            if gout is not None:
                for l, want_dl in enumerate(vec["expected"]["d_levels"]):
                    _check_backward(self, ref["d_levels"][l], np.array(want_dl), f"{name}.d_levels[{l}]")
                _check_backward(self, ref["d_base"], np.array(vec["expected"]["d_base"]), f"{name}.d_base")
                _check_backward(self, ref["d_uv"], np.array(vec["expected"]["d_uv"]), f"{name}.d_uv")
                if with_lod:
                    _check_backward(self, ref["d_lod"], np.array(vec["expected"]["d_lod"]), f"{name}.d_lod")
        self.assertEqual(
            kink_vectors,
            [("npot1517_mixed", [(0, 0, "v", 15), (1, 0, "v", 15), (3, 2, "u", 5)])],
        )

    def test_npot1517_mixed_three_kinks_and_dbase_quantization(self):
        cases = [
            (np.float32(0.9), 15, 13),
            (np.float32(0.7), 15, 10),
            (np.float32(0.7), 5, 3),
        ]
        for val, n, center in cases:
            rounded = float(np.float32(val * np.float32(n) - np.float32(0.5)))
            exact = float(val) * n - 0.5
            exact_prev = float(np.nextafter(val, np.float32(-2.0))) * n - 0.5
            exact_next = float(np.nextafter(val, np.float32(2.0))) * n - 0.5
            self.assertEqual(rounded, float(center))
            self.assertEqual(math.floor(exact), center - 1)
            self.assertEqual(math.floor(exact_prev), center - 1)
            self.assertEqual(math.floor(exact_next), center)

        vec = json.loads((VECTORS_DIR / "npot1517_mixed.json").read_text(encoding="utf-8"))
        _, h, w = vec["texture"]["shape"]
        tex = np.array(vec["texture"]["data"], dtype=np.float32).reshape(3, h, w)
        uv = np.array(vec["uv"], dtype=np.float32)
        lod = np.array(vec["lod"], dtype=np.float32)
        cov = np.array(vec["coverage"], dtype=np.int32)
        gout = np.array(vec["grad_out"], dtype=np.float32)
        ref = reference_from_inputs(tex, uv, lod, cov, gout, vec["boundary"], True)
        want_base = np.array(vec["expected"]["d_base"], dtype=np.float64)
        diff_base = np.abs(ref["d_base"] - want_base)
        self.assertLess(float(np.max(diff_base)), 5e-7)
        self.assertAlmostEqual(float(ref["d_base"][1, 12, 1]), 0.000226898889, places=9)
        self.assertAlmostEqual(float(want_base[1, 12, 1]), 0.000226619880, places=9)
        rel = abs(float(ref["d_base"][1, 12, 1] - want_base[1, 12, 1])) / float(want_base[1, 12, 1])
        self.assertGreater(rel, 1e-3)


if __name__ == "__main__":
    unittest.main()
