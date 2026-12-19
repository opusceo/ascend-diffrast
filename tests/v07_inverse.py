"""Small noiseless inverse problem. One RGB sample per patch per orthographic view."""
import math
import time

import torch

from test_v07_shader import direct, scalar, tensor

TRAIN = [(-.93,.11), (-.66,-.13), (-.49,.04), (-.27,-.11),
         (-.09,.06), (.08,-.14), (.36,.18), (.74,-.08)]
HOLD = [(-.4,.15), (.45,-.21)]
KEY = [.28, .09, 1.]
SECOND = [-.52, .33, .85]
PATCHES = [
    ([-.13,.02,1.], [.7,.21,.13,.43,.18]),
    ([0.,-.03,1.], [.14,.58,.34,.58,.53]),
    ([.14,.04,1.], [.21,.32,.78,.67,.77]),
]
STARTS = [[.38,.38,.38,.52,.38], [.62,.62,.62,.71,.64]]


def geometry(n, cameras, light):
    return [n+[u,v,1.]+light for u,v in cameras]


def target(material, geom):
    return tensor([scalar(material + g) for g in geom])


def fit(initial, fixed, geom, observed, name):
    def residual(p):
        material = torch.cat((p, fixed))[:, None].expand(-1, geom.shape[1])
        return (direct(torch.cat((material, geom))) - observed).flatten()

    p = initial.clone()
    damping = 1e-4
    for step in range(31):
        err = residual(p)
        jac = torch.autograd.functional.jacobian(residual, p, vectorize=True)
        grad = jac.T @ err
        if not torch.isfinite(grad).all():
            raise ArithmeticError("Nonfinite gradient")
        sigma = torch.linalg.svdvals(jac)
        cond = float(sigma[0]/sigma[-1])
        print(name, step, "rmse", err.square().mean().sqrt().item(), "gradient_norm", grad.norm().item(),
              "min_sigma", sigma[-1].item(), "condition", cond, "damping", damping, "params", p.tolist())
        if step == 0 or step == 30 or grad.norm() < 1e-11:
            if not (sigma[-1] >= 1e-4 and cond <= 1e4):
                raise RuntimeError("INCONCLUSIVE: insufficient local identifiability")
        if grad.norm() < 1e-11 or step == 30:
            return p
        delta = torch.linalg.solve(jac.T @ jac + damping*torch.eye(len(p), dtype=p.dtype), grad)
        # Trust region in normalized material coordinates before box projection.
        delta = delta / (delta.abs().max() / .10).clamp_min(1)
        candidate = (p-delta).clamp(0, 1)
        if len(p) > 3:
            candidate[3].clamp_(min=.05)
        if residual(candidate).norm() < err.norm():
            p = candidate
            damping = max(1e-12, damping/3)
        else:
            damping *= 10


def run():
    start = time.perf_counter()
    for k in (3, 4, 5):
        for trial, initial in enumerate(STARTS):
            residuals = [[], [], []]
            differences = []
            for index, (n, truth) in enumerate(PATCHES):
                train = geometry(n, TRAIN, KEY)
                fixed = torch.tensor(truth[k:], dtype=torch.float64)
                p = fit(torch.tensor(initial[:k], dtype=torch.float64), fixed, tensor(train),
                        target(truth, train), f"stage{k}-start{trial}-patch{index}")
                differences.append((p - torch.tensor(truth[:k], dtype=p.dtype)).abs())
                for out, g in zip(residuals, [train, geometry(n, HOLD, KEY), geometry(n, HOLD, SECOND)]):
                    material = torch.cat((p, fixed))[:, None].expand(-1, len(g))
                    out.append(direct(torch.cat((material, tensor(g)))) - target(truth, g))
            rmse = [torch.cat(group, dim=1).square().mean().sqrt().item() for group in residuals]
            db = [-20*math.log10(max(s, 1e-15)) for s in rmse[1:]]
            maximum = torch.stack(differences).amax(0)
            print("RESULT", k, trial, "rmse train/hold/relight", *rmse, "PSNR", *db,
                  "max_error_by_parameter", maximum.tolist())
            if not (maximum.max() <= 1e-3 and rmse[0] <= 1e-5 and min(db) >= 60):
                raise ArithmeticError("Reconstruction failed")
    print("PASS CPU seconds", time.perf_counter()-start)


if __name__ == "__main__":
    run()
