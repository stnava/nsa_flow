"""retract_to_target: choose the retraction weight from a target RMS correlation."""
import warnings

import numpy as np
import pytest
import torch

import nsa_flow
from nsa_flow import offdiag_rms, retract_anchored, retract_to_target

F64 = torch.float64


def _loading(p=300, k=8, seed=0, signed=False):
    """Correlated, heavy-tailed loading: a shared factor plus per-column parts."""
    g = np.random.default_rng(seed)
    shared = g.gamma(0.7, 1.0, size=(p, 1))
    own = g.gamma(0.5, 1.0, size=(p, k)) * (g.random((p, k)) < 0.4)
    c = 0.6 * shared + own
    if signed:
        c = c * np.where(g.random((p, k)) < 0.5, -1.0, 1.0) + 0.4 * shared
    return torch.as_tensor(c, dtype=F64)


@pytest.mark.parametrize("nonneg", [True, False])
@pytest.mark.parametrize("target", [0.05, 0.10])
def test_target_reached_within_tol(nonneg, target):
    c = _loading(signed=not nonneg)
    Y, info = retract_to_target(c, target, nonneg=nonneg, return_info=True)
    assert info["status"] == "converged"
    assert abs(offdiag_rms(Y) - target) <= 0.01
    assert info["achieved_rms"] == pytest.approx(offdiag_rms(Y))
    if nonneg:
        assert float(Y.min()) >= 0.0


def test_tighter_tol_is_met():
    c = _loading()
    Y, info = retract_to_target(c, 0.07, tol=0.002, return_info=True)
    assert abs(info["achieved_rms"] - 0.07) <= 0.002


def test_offdiag_rms_matches_definition_and_monotone_helper():
    c = _loading()
    u = c / c.norm(dim=0, keepdim=True)
    g = u.T @ u
    off = g - torch.diag(torch.diag(g))
    k = c.shape[1]
    assert offdiag_rms(c) == pytest.approx(float((off ** 2).sum() / (k * (k - 1))) ** 0.5)
    assert offdiag_rms(torch.eye(5, dtype=F64)) == pytest.approx(0.0, abs=1e-12)
    assert offdiag_rms(torch.ones(6, 3, dtype=F64)) == pytest.approx(1.0)
    # sanity: the RMS falls as w rises, so a secant on w is well posed
    r = [offdiag_rms(retract_anchored(c, w, nonneg=True)) for w in (0.3, 0.6, 0.9, 0.99)]
    assert all(a > b for a, b in zip(r, r[1:]))


def test_input_meets_target():
    c = _loading()
    rms_in = offdiag_rms(c.clamp_min(0.0))
    Y, info = retract_to_target(c, min(0.99, rms_in + 0.05), return_info=True)
    assert info["status"] == "input_meets_target"
    assert info["w"] == 0.0 and info["n_solves"] == 0 and info["trace"] == []
    assert torch.equal(Y, c.clamp_min(0.0))
    # signed input that is already orthogonal
    q, _ = torch.linalg.qr(torch.randn(50, 5, dtype=F64))
    Y, info = retract_to_target(q, 0.05, nonneg=False, return_info=True)
    assert info["status"] == "input_meets_target" and torch.equal(Y, q)


def test_unreachable_warns_and_reports():
    c = _loading()
    with pytest.warns(RuntimeWarning, match="unreachable"):
        Y, info = retract_to_target(c, 0.001, tol=1e-5, return_info=True)
    assert info["status"] == "unreachable"
    assert info["w"] <= 0.99 and info["achieved_rms"] > 0.001 + 1e-5
    assert info["achieved_rms"] == pytest.approx(offdiag_rms(Y))
    assert info["trace"][-1][0] == pytest.approx(0.99)


def test_w_never_exceeds_cap_and_budget_respected():
    c = _loading()
    for target in (0.001, 0.02, 0.2, 0.4):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            _, info = retract_to_target(c, target, tol=1e-4, return_info=True, max_solves=6)
        assert all(w <= 0.99 for w, _ in info["trace"])
        assert info["n_solves"] == len(info["trace"]) <= 6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        _, info = retract_to_target(c, 0.05, w_max=0.9, return_info=True)
    assert all(w <= 0.9 for w, _ in info["trace"])


def test_max_solves_status_warns():
    c = _loading()
    with pytest.warns(RuntimeWarning, match="did not reach"):
        _, info = retract_to_target(c, 0.07, tol=1e-9, max_solves=3, return_info=True)
    assert info["status"] == "max_solves" and info["n_solves"] == 3


def test_matches_cold_retract_anchored_at_returned_w():
    for nonneg in (True, False):
        c = _loading(signed=not nonneg, seed=3)
        _, info = retract_to_target(c, 0.08, nonneg=nonneg, return_info=True)
        cold = retract_anchored(c, info["w"], nonneg=nonneg, scale_equivariant=True)
        assert abs(offdiag_rms(cold) - info["achieved_rms"]) < 1e-3


def test_return_without_info_is_tensor():
    Y = retract_to_target(_loading(), 0.1)
    assert isinstance(Y, torch.Tensor) and Y.shape == (300, 8)


def test_numpy_input_and_forwarded_kwargs():
    Y, info = retract_to_target(_loading().numpy(), 0.1, return_info=True, max_iter=500)
    assert info["status"] == "converged"


@pytest.mark.parametrize("bad", [
    dict(target=torch.ones(3, 4, 5, dtype=F64), rms=0.1),
    dict(target=torch.ones(10, dtype=F64), rms=0.1),
    dict(target=torch.ones(10, 1, dtype=F64), rms=0.1),
    dict(target=torch.rand(10, 3, dtype=F64), rms=0.0),
    dict(target=torch.rand(10, 3, dtype=F64), rms=1.0),
    dict(target=torch.rand(10, 3, dtype=F64), rms=-0.1),
    dict(target=torch.rand(10, 3, dtype=F64), rms=0.1, w_max=1.0),
    dict(target=torch.rand(10, 3, dtype=F64), rms=0.1, w_max=0.995),
    dict(target=torch.rand(10, 3, dtype=F64), rms=0.1, w_init=0.995),
    dict(target=torch.rand(10, 3, dtype=F64), rms=0.1, tol=0.0),
    dict(target=torch.rand(10, 3, dtype=F64), rms=0.1, max_solves=0),
])
def test_validation_errors(bad):
    with pytest.raises(ValueError):
        retract_to_target(**bad)


def test_w_kwarg_rejected():
    with pytest.raises(TypeError):
        retract_to_target(_loading(), 0.1, w=0.5)


def test_exports():
    assert "retract_to_target" in nsa_flow.__all__ and "offdiag_rms" in nsa_flow.__all__
