"""Parity of runtime environment sampling on Ascend with frozen CPU preprocessing."""
import sys
import time

import torch
import torch_npu
from test_v07_ibl import image, ibl, grad_inputs, render


def evaluate(env, x):
    x = x.requires_grad_()
    y = render(env, x)
    jac = torch.stack([torch.autograd.grad(z.sum(), x, retain_graph=True)[0] for z in y])
    assert y.device == jac.device == x.device
    assert torch.isfinite(y).all().item() and torch.isfinite(jac).all().item()
    return y.detach().cpu().double(), jac.detach().cpu().double()


if __name__ == "__main__":
    print(torch.__version__, torch_npu.__version__, torch.npu.get_device_name(0))
    lut = ibl.brdf_lut()
    for case in ("constant", "wide", "small", "axes"):
        t0 = time.perf_counter()
        env = ibl.prepare(image(case), lut=lut)
        print(case, "CPU prep seconds excluding LUT", time.perf_counter()-t0)
        x = grad_inputs()
        if "--batch" in sys.argv:
            x = x.repeat(1, 257)
            t = torch.arange(257, dtype=x.dtype)
            x[3] = .11 + .85 * ((t * .61803398875) % 1)
            x[5] = .27 * (t * .31).sin()
            x[6] = .25 * (t * .47).cos()
            x[8] = .69 * (t * .53).cos()
            x[9] = .73 * (t * .51).sin()
        ref, grad = evaluate(env, x)
        device = ibl.Environment(*(t.float().to("npu") for t in env))
        value, g = evaluate(device, x.detach().float().to("npu"))
        print(case, "RGB max", (value-ref).abs().max().item(), "Jacobian max", (g-grad).abs().max().item())
        torch.testing.assert_close(value, ref, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(g, grad, atol=1e-3, rtol=1e-3)
    print("PASS")
