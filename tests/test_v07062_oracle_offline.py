"""CPU checks of the independent reference prepared for NPU boundary tests."""
import unittest
import torch
import torch.nn.functional as F
from test_v07062_boundaries_npu import reference


class OracleTests(unittest.TestCase):
    def test_clamp_grid_sample_value_and_gradients(self):
        torch.manual_seed(7062)
        a = torch.rand((3,4,5), dtype=torch.float64, requires_grad=True)
        uv = torch.tensor([[-.1,.2,.9,1.1],[.03,.22,.85,1.1]], dtype=torch.float64, requires_grad=True)
        out = reference(a, uv, 'clamp')
        grid = (uv.T.reshape(1,1,-1,2)*2-1)
        expected = F.grid_sample(a.unsqueeze(0), grid, align_corners=False,
                                 padding_mode='border').reshape(3,-1)
        for x, y in zip((out, *torch.autograd.grad(out.sum(), (a,uv), retain_graph=True)),
                        (expected, *torch.autograd.grad(expected.sum(), (a,uv)))):
            torch.testing.assert_close(x, y, atol=1e-12, rtol=0)

    def test_wrap_known_edge(self):
        a = torch.arange(64, dtype=torch.float64).reshape(1,1,64).requires_grad_()
        uv = torch.tensor([[0.],[.5]], dtype=torch.float64, requires_grad=True)
        result = reference(a, uv, 'wrap')
        gt, gu = torch.autograd.grad(result.sum(), (a, uv))
        self.assertEqual(result.item(), 31.5)
        self.assertEqual(gu[0].item(), -4032.)
        self.assertEqual(torch.nonzero(gt).shape[0], 2)


if __name__ == '__main__':
    unittest.main()
