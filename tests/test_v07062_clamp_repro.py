"""CPU FP64 clamp oracle versus a simulation of v05 fine-tile indexing.

This does not execute or compile the native kernel. Coordinates are deliberately
inside [0, 1], away from derivative discontinuities, on one 4x4 fine tile.
"""
import math
import unittest

import torch
import torch.nn.functional as F

# Values vary independently in x and y; values and derivatives are hand-derived.
CASES = {
    # name: (u, v, expected value, du, dv, simulated value, du, dv)
    "left":         (0.0625, 0.375, 4, 0, 16, 4.75, 4, 16),
    "right":        (0.9375, 0.375, 7, 0, 16, 7, 0, 16),
    "top":          (0.375, 0.0625, 1, 4, 0, 4, 4, 16),
    "bottom":       (0.375, 0.9375, 13, 4, 0, 13, 4, 0),
    "top_left":     (0.0625, 0.0625, 0, 0, 0, 3.75, 4, 16),
    "top_right":    (0.9375, 0.0625, 3, 0, 0, 6, 0, 16),
    "bottom_left":  (0.0625, 0.9375, 12, 0, 0, 12.75, 4, 0),
    "bottom_right": (0.9375, 0.9375, 15, 0, 0, 15, 0, 0),
}


def texture():
    return torch.arange(16, dtype=torch.float64).reshape(1, 1, 4, 4).requires_grad_()


def oracle(tex, uv):
    # grid_sample implements border extension independently of the v05 tiling.
    grid = (uv * 2 - 1).reshape(1, 1, 1, 2)
    return F.grid_sample(tex, grid, mode="bilinear", padding_mode="border", align_corners=False).sum()


def simulated_fine_tile(tex, uv):
    # Mirrors v05's floor, fractional weights, clamped local base, and
    # right/bottom halo for a single 4x4 tile, using FP64 arithmetic.
    sx, sy = uv[0] * 4 - 0.5, uv[1] * 4 - 0.5
    ix, iy = math.floor(sx.item()), math.floor(sy.item())
    fx, fy = sx - ix, sy - iy
    lx, ly = min(max(ix, 0), 31), min(max(iy, 0), 31)
    x0, x1 = min(lx, 3), min(lx + 1, 3)
    y0, y1 = min(ly, 3), min(ly + 1, 3)
    return ((1-fx)*(1-fy)*tex[0, 0, y0, x0] + fx*(1-fy)*tex[0, 0, y0, x1]
            + (1-fx)*fy*tex[0, 0, y1, x0] + fx*fy*tex[0, 0, y1, x1])


def expected_tex_grad(u, v, simulated=False):
    # Independent separable interpolation weights, including clamped halo.
    weights = []
    for coord in (u, v):
        s = 4 * coord - 0.5
        base = math.floor(s)
        frac = s - base
        if simulated:
            base = max(base, 0)
        axis = [0.0] * 4
        axis[min(max(base, 0), 3)] += 1 - frac
        axis[min(max(base + 1, 0), 3)] += frac
        weights.append(axis)
    return torch.tensor([[a * b for a in weights[0]] for b in weights[1]], dtype=torch.float64)


def simulated_fixed_tile(tex, uv):
    """Simulate clamp binning, tile+halo addressing, and collapsed neighbors."""
    h, w = tex.shape[-2:]
    coords = []
    for component, size in zip(uv, (w, h)):
        scaled = component * size - 0.5
        base = math.floor(scaled.item())
        frac = scaled - base
        first = min(max(base, 0), size - 1)
        second = min(max(base + 1, 0), size - 1)
        tile_base = (first // 32) * 32
        local = first - tile_base
        step = 0 if first == second else 1
        # Halo after the actual tile width points at the next global texel.
        tile_len = min(32, size - tile_base)
        assert 0 <= local < tile_len and local + step <= tile_len
        def resolve(offset):
            return min(tile_base + offset, size - 1)
        coords.append((resolve(local), resolve(local + step), frac))
    (x0, x1, fx), (y0, y1, fy) = coords
    return ((1-fx)*(1-fy)*tex[0, 0, y0, x0] + fx*(1-fy)*tex[0, 0, y0, x1]
            + (1-fx)*fy*tex[0, 0, y1, x0] + fx*fy*tex[0, 0, y1, x1])


def sample_levels(textures, uv, lod, sample):
    level = math.floor(lod.item())
    next_level = min(level + 1, len(textures) - 1)
    t = lod - level
    return sample(textures[level], uv) * (1 - t) + sample(textures[next_level], uv) * t


class ClampReproduction(unittest.TestCase):
    def test_reference_and_simulated_value_and_gradients(self):
        mismatches = []
        for name, (u, v, value, du, dv, sv, sdu, sdv) in CASES.items():
            with self.subTest(case=name):
                results = []
                for fn, expected, sim in ((oracle, (value, du, dv), False),
                                           (simulated_fine_tile, (sv, sdu, sdv), True)):
                    tex = texture()
                    uv = torch.tensor([u, v], dtype=torch.float64, requires_grad=True)
                    out = fn(tex, uv)
                    dt, d_uv = torch.autograd.grad(out, (tex, uv))
                    torch.testing.assert_close(torch.cat((out.reshape(1), d_uv)),
                                               torch.tensor(expected, dtype=torch.float64), rtol=0, atol=1e-12)
                    torch.testing.assert_close(dt[0, 0], expected_tex_grad(u, v, sim), rtol=0, atol=1e-12)
                    results.append((out.item(), d_uv.tolist(), dt))
                different = (results[0][0] != results[1][0] or results[0][1] != results[1][1]
                             or not torch.equal(results[0][2], results[1][2]))
                if different:
                    mismatches.append(name)
                print(f"{name}: oracle={results[0][0]:.2f}, duv={results[0][1]}; "
                      f"simulation={results[1][0]:.2f}, duv={results[1][1]}; mismatch={different}")
        self.assertEqual(mismatches, ["left", "top", "top_left", "top_right", "bottom_left"])

    def test_oracle_uv_gradient_by_central_difference(self):
        h = 1e-6
        for name, (u, v, *_rest) in CASES.items():
            with self.subTest(case=name):
                tex = texture()
                uv = torch.tensor([u, v], dtype=torch.float64, requires_grad=True)
                grad, = torch.autograd.grad(oracle(tex, uv), uv)
                for axis in range(2):
                    delta = torch.zeros(2, dtype=torch.float64)
                    delta[axis] = h
                    numeric = (oracle(tex, uv.detach() + delta) - oracle(tex, uv.detach() - delta)) / (2 * h)
                    self.assertAlmostEqual(grad[axis].item(), numeric.item(), places=8)


class FixedClampSimulation(unittest.TestCase):
    def test_existing_cases(self):
        for name, (u, v, *_rest) in CASES.items():
            with self.subTest(case=name):
                self.assert_parity([(4, 4)], (u, v), 0.0)

    def assert_parity(self, shapes, coords, lod_value):
        outputs = []
        for sample in (oracle, simulated_fixed_tile):
            levels = [(torch.arange(h*w, dtype=torch.float64).reshape(1, 1, h, w) ** 1.17 / 17
                       + level * 0.3).requires_grad_()
                      for level, (h, w) in enumerate(shapes)]
            uv = torch.tensor(coords, dtype=torch.float64, requires_grad=True)
            lod = torch.tensor(lod_value, dtype=torch.float64, requires_grad=True)
            output = sample_levels(levels, uv, lod, sample)
            grads = torch.autograd.grad(output, (*levels, uv, lod), allow_unused=True)
            outputs.append((output, grads))
        torch.testing.assert_close(outputs[0][0], outputs[1][0], rtol=0, atol=1e-12)
        for index, (a, b) in enumerate(zip(outputs[0][1], outputs[1][1])):
            if a is None or b is None:
                self.assertIsNone(a)
                self.assertIsNone(b)
            else:
                # Only UV gradients use the approved combined FP64 criterion.
                rtol = 1e-12 if index == len(shapes) else 0
                torch.testing.assert_close(b, a, rtol=rtol, atol=1e-12)

    def test_dimensions_and_tile_boundaries(self):
        shapes = [(1, 1), (1, 7), (9, 1), (3, 5), (32, 32), (33, 65), (65, 33)]
        for h, w in shapes:
            xs = [-0.2, 0.0, 0.25/w, 0.75/w, 0.53, 1-0.25/w, 1.0, 1.2]
            ys = [-0.2, 0.0, 0.25/h, 0.75/h, 0.47, 1-0.25/h, 1.0, 1.2]
            if w > 32:
                xs.extend([(31.25 + 0.5)/w, (31.75 + 0.5)/w, (32.25 + 0.5)/w])
            if h > 32:
                ys.extend([(31.25 + 0.5)/h, (31.75 + 0.5)/h, (32.25 + 0.5)/h])
            for u, v in zip(xs, ys):
                with self.subTest(shape=(h, w), uv=(u, v)):
                    self.assert_parity([(h, w)], (u, v), 0.0)

    def test_uv_scales_and_near_zero(self):
        # Independent affine textures: d/du=4*slope_x, d/dv=4*slope_y.
        for offset, sx, sy in [(0.0, 1e-8, -2e-8), (0.0, 1.0, -2.0),
                               (0.0, 1e6, -2e6), (0.0, 1e-14, -2e-14),
                               (7.0, 0.0, 0.0)]:
            with self.subTest(offset=offset, sx=sx, sy=sy):
                values = [[offset + sx*x + sy*y for x in range(4)] for y in range(4)]
                tex = torch.tensor(values, dtype=torch.float64).reshape(1, 1, 4, 4)
                expected = torch.tensor([4*sx, 4*sy], dtype=torch.float64)
                gradients = []
                for fn in (oracle, simulated_fixed_tile):
                    uv = torch.tensor([0.31, 0.42], dtype=torch.float64, requires_grad=True)
                    gradient, = torch.autograd.grad(fn(tex, uv), uv)
                    torch.testing.assert_close(gradient, expected, rtol=1e-12, atol=1e-12)
                    gradients.append(gradient)
                torch.testing.assert_close(gradients[1], gradients[0], rtol=1e-12, atol=1e-12)
        # The absolute allowance must not silently accept a 2e-12 error at zero.
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(torch.tensor([2e-12], dtype=torch.float64),
                                       torch.zeros(1, dtype=torch.float64), rtol=1e-12, atol=1e-12)

    def test_old_indexing_rejected_by_uv_criterion(self):
        for name in ("left", "top", "top_left", "top_right", "bottom_left"):
            u, v, *_ = CASES[name]
            with self.subTest(case=name):
                gradients = []
                for fn in (oracle, simulated_fine_tile):
                    uv = torch.tensor([u, v], dtype=torch.float64, requires_grad=True)
                    grad, = torch.autograd.grad(fn(texture(), uv), uv)
                    gradients.append(grad)
                with self.assertRaises(AssertionError):
                    torch.testing.assert_close(gradients[1], gradients[0], rtol=1e-12, atol=1e-12)

    def test_mip_blend_and_gradients(self):
        for uv in [(0.01, 0.03), (0.99, 0.97), (0.37, 0.62), (0.51, 0.49)]:
            for lod in (0.25, 1.4):
                with self.subTest(uv=uv, lod=lod):
                    self.assert_parity([(65, 67), (32, 33), (16, 16)], uv, lod)


if __name__ == "__main__":
    unittest.main(verbosity=2)
