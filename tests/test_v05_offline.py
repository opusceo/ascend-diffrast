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
    def test_backend_validation_supports_v05(self):
        self.assertEqual(mm._validate_trilinear_backend("v05"), "v05")
        self.assertEqual(mm._validate_trilinear_backend("V05"), "v05")
        with self.assertRaises(ValueError):
            mm._validate_trilinear_backend("v06")

    def test_should_use_v05_dispatch(self):
        self.assertTrue(mm._should_use_v05(512, 512, 3, 81920, "v05"))
        self.assertTrue(mm._should_use_v05(512, 512, 1, 81920, "v04"))
        self.assertTrue(mm._should_use_v05(512, 512, 8, 81920, "v04"))
        self.assertTrue(mm._should_use_v05(4096, 4608, 3, 81920, "v04"))
        self.assertFalse(mm._should_use_v05(512, 512, 3, 81920, "v04"))
        self.assertFalse(mm._should_use_v05(512, 512, 3, 81920, "v03"))

    def test_cpu_tensors_fail_closed_for_general_channels(self):
        for c in (1, 3, 4, 8, 16):
            tex = torch.zeros(c, 64, 64, dtype=torch.float32)
            with self.assertRaises(mm.MipmapUnavailableError) as ctx:
                mm.build_mipmap_pyramid(tex)
            self.assertIn("MIPMAP_NPU_UNAVAILABLE", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
