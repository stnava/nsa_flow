"""Projected subspace step in L-BFGS-B (Morales & Nocedal 2011): non-negative retractions with many bound-active coordinates.

With a lower bound, the truncated subspace step stopped at the first bound met, so the active set grew by about 17
coordinates per iteration when about 10,000 had to be added. The projected step adds them in a few iterations.
Measured on the problem below (16000 x 5, subspace fidelity, w=0.9, seed 7, noise 0.3, about half of the target negative):
projected step 458 iterations (Python) or 453 (native), stop_reason 'grad_map'; truncated step (v3.9.0, Python) hit
max_iter at 1994 iterations without reaching the stationarity certificate.
"""
import numpy as np
import torch

import nsa_flow

MEASURED_ITERS = 458
ITER_BOUND = 3 * MEASURED_ITERS          # the truncated step ran out of the default 2000 iterations on this problem


def _problem():
    g = np.random.default_rng(7)
    p, k = 16000, 5
    return g.standard_normal((p, 2)) @ g.standard_normal((2, k)) + 0.3 * g.standard_normal((p, k))


def test_many_bound_coordinates_converge_on_stationarity_certificate():
    target = _problem()
    assert 0.45 < (target < 0).mean() < 0.55
    y, info = nsa_flow.retract_anchored(target, 0.9, nonneg=True, fidelity="subspace", return_info=True)
    y = torch.as_tensor(y)
    assert info["stop_reason"] == "grad_map"
    assert info["iters"] < ITER_BOUND, info["iters"]
    assert bool(torch.isfinite(y).all()) and float(y.min()) >= 0.0
    assert float((y == 0).double().mean()) > 0.3                     # a large active set was reached
