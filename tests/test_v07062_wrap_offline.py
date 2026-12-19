"""Reproduce wrap fine-tile index mismatch without executing Ascend C."""
import math
import unittest
import torch


def oracle(texture, u):
    n = texture.numel()
    s = u*n - .5
    i = math.floor(s.item())
    f = s-i
    return (1-f)*texture[i % n] + f*texture[(i+1) % n]


def old_tile(texture, u):
    n = texture.numel()
    s = u*n - .5
    i = math.floor(s.item())
    f = s-i
    mapped = i % n
    tile_base = mapped//32*32
    local = max(0, min(31, i-tile_base))
    # First 32 entries are tile interior, entry 32 is its wrap halo.
    a = (tile_base+local) % n
    b = (tile_base+local+1) % n
    return (1-f)*texture[a]+f*texture[b]


def fixed_tile(texture, u):
    n = texture.numel()
    s = u*n - .5
    i = math.floor(s.item())
    f = s-i
    mapped = i % n
    tile_base = mapped//32*32
    local = mapped-tile_base
    # The halo element is folded into its mapped global texel in backward.
    a = (tile_base+local) % n
    b = (tile_base+local+1) % n
    return (1-f)*texture[a]+f*texture[b]


class WrapReproduction(unittest.TestCase):
    def test_wrapped_left_edge_exposes_wrong_tile_offset(self):
        results = []
        for fn in (oracle, old_tile):
            tex = torch.arange(64, dtype=torch.float64, requires_grad=True)
            u = torch.tensor(0., dtype=torch.float64, requires_grad=True)
            value = fn(tex, u)
            gt, gu = torch.autograd.grad(value, (tex, u))
            results.append((value.item(), gu.item(), gt))
        self.assertEqual(results[0][:2], (31.5, -4032.0))
        self.assertEqual(results[1][:2], (32.5, 64.0))
        self.assertEqual(torch.nonzero(results[0][2]).flatten().tolist(), [0,63])
        self.assertEqual(torch.nonzero(results[1][2]).flatten().tolist(), [32,33])

    def test_fixed_mapping_values_and_gradients(self):
        for n in (1, 7, 32, 33, 64, 65):
            points = [-1.1, -.01, 0., .2, .99, 1., 1.1]
            if n > 32:
                points += [(31.25+.5)/n, (31.75+.5)/n, (32.25+.5)/n]
            for point in points:
                with self.subTest(n=n, u=point):
                    outputs = []
                    for fn in (oracle, fixed_tile):
                        tex = (torch.arange(n, dtype=torch.float64)**1.1).requires_grad_()
                        u = torch.tensor(point, dtype=torch.float64, requires_grad=True)
                        value = fn(tex, u)
                        gradients = torch.autograd.grad(value, (tex, u))
                        outputs.append((value, *gradients))
                    for actual, expected in zip(outputs[1], outputs[0]):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-12)

    def test_halo_scatter_fold_against_global_weights(self):
        # One sample: simulate fine-tile scatter followed by periodic halo fold.
        for h, w in ((1,1), (1,33), (33,1), (33,33), (64,65)):
            for u, v in ((0.,0.), (1.,1.), (.01,.99), (-.1,1.1),
                         (32.25/w, 31.75/h)):
                with self.subTest(shape=(h,w), uv=(u,v)):
                    sx, sy = u*w-.5, v*h-.5
                    ix, iy = math.floor(sx), math.floor(sy)
                    fx, fy = sx-ix, sy-iy
                    mx, my = ix % w, iy % h
                    bx, by = mx//32*32, my//32*32
                    lx, ly = mx-bx, my-by
                    tile = torch.zeros((33,33), dtype=torch.float64)
                    for dx, dy, weight in ((0,0,(1-fx)*(1-fy)), (1,0,fx*(1-fy)),
                                           (0,1,(1-fx)*fy), (1,1,fx*fy)):
                        tile[ly+dy,lx+dx] += weight
                    folded = torch.zeros((h,w), dtype=torch.float64)
                    for y, x in torch.nonzero(tile).tolist():
                        folded[(by+y) % h,(bx+x) % w] += tile[y,x]
                    expected = torch.zeros((h,w), dtype=torch.float64)
                    for dx, dy, weight in ((0,0,(1-fx)*(1-fy)), (1,0,fx*(1-fy)),
                                           (0,1,(1-fx)*fy), (1,1,fx*fy)):
                        expected[(iy+dy) % h,(ix+dx) % w] += weight
                    torch.testing.assert_close(folded, expected, rtol=0, atol=1e-12)


if __name__ == '__main__':
    unittest.main(verbosity=2)
