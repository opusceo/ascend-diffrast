"""Offline Python unit tests for ascend-diffrast v0.5.0 Step 2 API and dispatch."""
from __future__ import annotations

import importlib.util
import os
import unittest

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "ascend_diffrast_mipmap_offline",
    os.path.join(ROOT, "python", "ascend_diffrast", "mipmap.py"),
)
mm = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mm)


class V05OfflineTests(unittest.TestCase):
    def test_backend_validation_supports_v05_and_auto(self):
        self.assertEqual(mm._validate_trilinear_backend("v05"), "v05")
        self.assertEqual(mm._validate_trilinear_backend("V05"), "v05")
        self.assertEqual(mm._validate_trilinear_backend("auto"), "auto")
        self.assertEqual(mm._validate_trilinear_backend("AUTO"), "auto")
        with self.assertRaises(ValueError):
            mm._validate_trilinear_backend("v06")
        with self.assertRaises(ValueError):
            mm.set_trilinear_backend("auto")

    def test_resolve_trilinear_backend_strict_contract(self):
        # Explicit backends never redirect silently (V081-10 decision).
        self.assertEqual(mm.resolve_trilinear_backend(512, 512, 3, 81920, "v05"), "v05")
        self.assertEqual(mm.resolve_trilinear_backend(512, 512, 3, 81920, "v04"), "v04")
        self.assertEqual(mm.resolve_trilinear_backend(512, 512, 3, 81920, "v03"), "v03")
        for args in (
            (512, 512, 1, 81920, "v04"),
            (512, 512, 8, 81920, "v04"),
            (4096, 4608, 3, 81920, "v04"),
            (512, 512, 3, 81920, "v04", 1),
        ):
            with self.assertRaisesRegex(ValueError, "use backend='v05' or backend='auto'"):
                mm.resolve_trilinear_backend(*args)
        # Explicit backend="auto" preserves the deterministic v04/v05 selection.
        self.assertEqual(mm.resolve_trilinear_backend(512, 512, 1, 81920, "auto"), "v05")
        self.assertEqual(mm.resolve_trilinear_backend(512, 512, 8, 81920, "auto"), "v05")
        self.assertEqual(mm.resolve_trilinear_backend(4096, 4608, 3, 81920, "auto"), "v05")
        self.assertEqual(mm.resolve_trilinear_backend(512, 512, 3, 81920, "auto", 1), "v05")
        self.assertEqual(mm.resolve_trilinear_backend(512, 512, 3, 81920, "auto"), "v04")

    def test_cpu_tensors_fail_closed_for_general_channels(self):
        for c in (1, 3, 4, 8, 16):
            tex = torch.zeros(c, 64, 64, dtype=torch.float32)
            with self.assertRaises(mm.MipmapUnavailableError) as ctx:
                mm.build_mipmap_pyramid(tex)
            self.assertIn("MIPMAP_NPU_UNAVAILABLE", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
