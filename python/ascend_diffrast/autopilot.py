"""Static NPU training step with an eager optimizer."""
import torch


def hybrid_autopilot(loss_fn, optimizer, *, warmup=3):
    """Capture a pure, deterministic scalar loss closure. Call the result once per step.

    Use a fresh Adam or SGD optimizer, fixed input storage and no stateful layers.
    The returned detached loss aliases replay storage. Clone it to retain its value.
    """
    if not callable(loss_fn) or type(warmup) is not int or warmup < 1:
        raise ValueError("Expected a callable loss and a positive integer warmup")
    if type(optimizer) not in (torch.optim.Adam, torch.optim.SGD) or optimizer.state:
        raise ValueError("Use a fresh Adam or SGD optimizer")
    params = tuple(p for group in optimizer.param_groups for p in group["params"])
    if not params or any(p.device.type != "npu" or p.device != params[0].device
                         or not p.requires_grad or not p.is_leaf or p.dtype != torch.float32
                         for p in params):
        raise ValueError("Expected trainable FP32 leaves on one NPU")
    npu = torch.npu
    if not callable(getattr(npu, "NPUGraph", None)) or npu.current_device() != params[0].device.index:
        raise RuntimeError("NPUGraph on the active NPU is required")
    if any(p.grad is not None and torch.count_nonzero(p.grad).item() for p in params):
        raise ValueError("Clear pending gradients before capture")
    originals = [p.detach().clone() for p in params]
    for p in params:
        p.grad = torch.zeros_like(p)

    def signature():
        return [(id(p), p.data_ptr(), p.shape, p.stride(), p.dtype, p.device,
                 id(p.grad), p.grad.data_ptr() if p.grad is not None else None)
                for group in optimizer.param_groups for p in group["params"]]

    expected = signature()

    def body():
        optimizer.zero_grad(set_to_none=False)
        loss = loss_fn()
        if not isinstance(loss, torch.Tensor) or loss.ndim or loss.device != params[0].device:
            raise ValueError("loss_fn must return a scalar on the same NPU")
        loss.backward()
        return loss.detach()

    def reset():
        with torch.no_grad():
            for p, original in zip(params, originals):
                p.copy_(original)
                p.grad.zero_()
            for state in optimizer.state.values():
                for value in state.values():
                    value.zero_()
        npu.synchronize()

    stream = npu.Stream()
    stream.wait_stream(npu.current_stream())
    try:
        with npu.stream(stream):
            for _ in range(warmup):
                body()
                optimizer.step()
        npu.current_stream().wait_stream(stream)
        reset()
        graph = npu.NPUGraph()
        with npu.graph(graph):
            value = body()
        npu.synchronize()
    except Exception:
        npu.synchronize()
        reset()
        optimizer.state.clear()
        raise
    reset()

    def step():
        if signature() != expected or npu.current_device() != params[0].device.index:
            raise RuntimeError("Static NPU parameters or gradients changed; recapture required")
        graph.replay()
        optimizer.step()
        return value

    return step
