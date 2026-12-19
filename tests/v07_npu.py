"""Ascend operator probe, parity and synchronized direct-shader timing."""
import platform
import statistics
import time

import torch
import torch_npu
from test_v07_shader import direct, rows, tensor, sh


def evaluate(x):
    y = direct(x)
    jac = torch.stack([torch.autograd.grad(z.sum(), x, retain_graph=True)[0] for z in y])
    assert y.device == jac.device == x.device
    return y.detach().cpu().double(), jac.detach().cpu().double()


def main():
    print(platform.platform(), platform.python_version(), torch.__version__, torch_npu.__version__)
    assert torch.npu.is_available()
    print(torch.npu.get_device_name(0))
    x = tensor(rows())
    device = x.float().to("npu").requires_grad_()
    probe = sh.tangent_to_world(device[:3], device[5:8], device[8:11])
    total = probe.sum() + sh.srgb_to_linear(device[:3]).sum() + direct(device).sum()
    assert total.device.type == "npu" and torch.isfinite(total).item()
    assert torch.isfinite(torch.autograd.grad(total, device)[0]).all().item()
    print("operator probe PASS")
    edge = tensor([[.2, .5, .8, .05, .5, 0., 0., 1., *v, 0., 0., 1.]
                   for v in ([0., 0., 1.], [1., 0., 1e-6], [0., 0., -1.])])
    ref, grad = evaluate(x.requires_grad_())
    for i in range(3):
        value, g = evaluate(device)
        print(i, "forward", (value-ref).abs().max().item(), "gradient_by_input",
              (g-grad).abs().amax((0, 2)).tolist())
        assert torch.isfinite(value).all() and torch.isfinite(g).all()
        torch.testing.assert_close(value, ref, atol=2e-6, rtol=5e-5)
        torch.testing.assert_close(g, grad, atol=2e-5, rtol=5e-4)
        boundary, bg = evaluate(edge.float().to("npu").requires_grad_())
        print("edge absolute", (boundary-direct(edge)).abs().amax(0).tolist())
        torch.testing.assert_close(boundary, direct(edge), atol=2e-6, rtol=5e-5)
        assert torch.isfinite(bg).all()
    print("parity PASS")
    batch = device.detach().repeat(1, 5462)[:, :65536].contiguous().requires_grad_()
    samples = []
    for i in range(13):
        torch.npu.synchronize()
        torch.npu.reset_peak_memory_stats()
        start = time.perf_counter()
        y = direct(batch)
        torch.npu.synchronize()
        mid = time.perf_counter()
        gradient, = torch.autograd.grad(y.sum(), batch)
        torch.npu.synchronize()
        stop = time.perf_counter()
        sample = ((mid-start)*1000, (stop-mid)*1000, torch.npu.max_memory_allocated())
        assert torch.isfinite(y).all().item() and torch.isfinite(gradient).all().item()
        del y, gradient
        print("iteration", i, *sample)
        if i >= 3:
            samples.append(sample)
    for name, values in zip(("forward_ms", "backward_ms", "peak_bytes"), zip(*samples)):
        print(name, min(values), statistics.median(values), max(values))
    print("PASS")


if __name__ == "__main__":
    main()
