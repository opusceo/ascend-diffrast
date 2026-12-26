"""Static NPU training step with an eager optimizer."""
import torch


def hybrid_autopilot(loss_fn, optimizer, *, warmup=3, plan_cache=None):
    """Capture a pure, deterministic scalar loss closure. Call the result once per step.

    Use a fresh Adam or SGD optimizer, fixed input storage and no stateful layers.
    The returned detached loss aliases replay storage. Clone it to retain its value.
    When the captured closure uses a v0.4 ``plan_cache``, pass that cache here: the
    returned step owns its graph lease and exposes ``step.release()`` to unload the
    graph before the cache may be reused by eager code.
    """
    if not callable(loss_fn) or type(warmup) is not int or warmup < 1:
        raise ValueError("Expected a callable loss and a positive integer warmup")
    if type(optimizer) not in (torch.optim.Adam, torch.optim.SGD) or optimizer.state:
        raise ValueError("Use a fresh Adam or SGD optimizer")
    if plan_cache is not None and not callable(getattr(plan_cache, "claim_for_graph", None)):
        raise ValueError("plan_cache must be a TrilinearV04PlanCache returned by create_trilinear_plan_cache")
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
        if (not isinstance(loss, torch.Tensor) or loss.ndim
                or loss.dtype != torch.float32 or loss.device != params[0].device):
            raise ValueError("loss_fn must return a float32 scalar on the same NPU")
        loss.backward()
        return loss.detach()

    def reset(*, restore_params: bool = True):
        with torch.no_grad():
            for p, original in zip(params, originals):
                if restore_params:
                    p.copy_(original)
                p.grad.zero_()
            for state in optimizer.state.values():
                for value in state.values():
                    value.zero_()
        npu.synchronize()

    stream = npu.Stream()
    stream.wait_stream(npu.current_stream())
    lease = None
    try:
        with npu.stream(stream):
            for _ in range(warmup):
                body()
                optimizer.step()
        npu.current_stream().wait_stream(stream)
        reset(restore_params=True)
        graph = npu.NPUGraph()
        if plan_cache is not None:
            lease = plan_cache.claim_for_graph(graph)
            with lease.capture():
                with npu.graph(graph):
                    value = body()
        else:
            with npu.graph(graph):
                value = body()
        npu.synchronize()
    except Exception:
        if lease is not None:
            try:
                lease.reset()
            except Exception:
                pass
        npu.synchronize()
        reset(restore_params=True)
        optimizer.state.clear()
        raise
    reset(restore_params=False)

    def step():
        if signature() != expected or npu.current_device() != params[0].device.index:
            raise RuntimeError("Static NPU parameters or gradients changed; recapture required")
        if lease is not None:
            lease.replay()
        else:
            graph.replay()
        optimizer.step()
        return value

    if lease is not None:
        step.graph_lease = lease
        step.release = lease.reset
    return step
