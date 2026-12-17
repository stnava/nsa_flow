"""Opt-in helper: choose the retraction weight from a target orthogonality.

:func:`retract_to_target` wraps :func:`nsa_flow.retract_anchored`.  It does not
change that function or any default; it only searches over ``w``.
"""
import math
import warnings

import torch

from .angle import offdiag_rms
from .diagnostics import coerce_tensor
from .solve import retract_anchored

__all__ = ["retract_to_target"]

# Slope of log(RMS) against logit(w) used for the first Newton step.  Source:
# the guided-secant pilot (experiments/orth_knob_search.py, results in
# experiments/out_orth_knob_search/RESULTS.md, 2026-12-17): median over
# leave-one-task-out curves of the D retraction on 24 fitted/PCA loadings
# (CCLE, GTEx, LINCS; k = 6, 24; two folds): -0.48 non-negative, -0.71 signed.
# Only a starting guide: the search is a bracketed secant and does not rely on
# it being accurate.
_SLOPE_NONNEG = -0.5
_SLOPE_SIGNED = -0.7
_W_FLOOR = 1e-3     # lowest weight the search will solve at
_W_CAP = 0.99       # w = 1 is known unstable; 0.99 is the hard cap


def _logit(w):
    return math.log(w / (1.0 - w))


def _sigmoid(x):
    return 1.0 / (1.0 + math.exp(-x))


def retract_to_target(target, rms, *, nonneg=True, tol=0.01, w_max=0.99,
                      w_init=None, max_solves=12, orth="D", fidelity="anchor",
                      sparseness=None, return_info=False, **retract_kwargs):
    r"""Retract ``target`` with the smallest weight ``w`` that reaches a given orthogonality.

    Finds the smallest ``w`` in ``[0, w_max]`` such that the RMS off-diagonal
    correlation of the unit-norm columns of
    ``retract_anchored(target, w, ...)`` (:func:`nsa_flow.offdiag_rms`) is within
    ``tol`` of ``rms``.  ``w`` is an odds-scale knob for non-negative loadings,
    so the achieved correlation is a poor function of ``w`` to guess; this
    helper states the requirement as a correlation instead.

    Search
    ------
    Secant iteration on ``logit(w)`` against ``log RMS`` (smooth and nearly
    linear), with regula-falsi/Illinois damping once a bracket exists.  The
    first probe is at ``w_init`` (default 0.5); the next step uses a documented
    default slope of ``log RMS`` against ``logit w`` (-0.5 non-negative, -0.7
    signed: medians over 24 real loadings in the pilot
    ``experiments/out_orth_knob_search``); later steps use measured slopes.  Each
    solve is warm-started (``init=``) from the previous solution.  Pilot cost:
    median 3 solves, max error 0.002 at tolerance 0.002.  No file under
    ``experiments/`` is read.

    Parameters
    ----------
    target : array-like or tensor, 2-D ``[p, k]``, ``k >= 2``.
    rms : float in ``(0, 1)``, requested RMS off-diagonal correlation.
    nonneg, orth, fidelity, sparseness : passed to :func:`retract_anchored`.
    tol : acceptance half-width on the achieved RMS.
    w_max : upper bound on ``w``, at most 0.99.  ``w`` is never solved above it.
    w_init : first probe, in ``(0, w_max]``; default ``min(0.5, w_max)``.
    max_solves : budget of ``retract_anchored`` calls.
    return_info : also return the info dict.
    **retract_kwargs : forwarded to :func:`retract_anchored` (``tol``-style solver
        options such as ``max_iter``; an ``init`` is used for the first solve).
        ``scale_equivariant`` defaults to ``True`` here so the solver tolerance
        does not depend on the scale of ``target``.

    Returns
    -------
    ``Y`` (``[p, k]`` tensor), or ``(Y, info)`` with ``info`` keys ``w``,
    ``achieved_rms``, ``n_solves``, ``status`` and ``trace`` (list of
    ``(w, rms)`` per solve, in order), plus ``target_rms``, ``tol``.
    ``status`` is one of

    * ``"converged"``: ``|achieved_rms - rms| <= tol`` (if
      ``w = 1e-3`` already gives an RMS below ``rms - tol``, that solution is
      returned as converged and ``info["at_lower_bound"]`` is True);
    * ``"input_meets_target"``: the ``w = 0`` result already has RMS ``<= rms``
      (for the default ``fidelity="anchor"``, ``sparseness=None`` it is
      ``max(target, 0)`` or ``target`` itself, with no solve; otherwise one
      solve at ``w = 0``); returned with ``w = 0``;
    * ``"unreachable"``: RMS at ``w_max`` still exceeds ``rms + tol``; the
      ``w_max`` solution is returned and a ``RuntimeWarning`` is emitted;
    * ``"max_solves"``: budget exhausted; the closest solution is returned and a
      ``RuntimeWarning`` is emitted.

    Limitation
    ----------
    The target is met by one retraction of ``target``.  Inside an alternating
    fit (a retraction after each data step) the per-call target does not give
    the fitted loading that RMS: the data step undoes part of each retraction
    (measured in ``experiments/out_orth_knob_inloop``).
    """
    if "w" in retract_kwargs or "return_info" in retract_kwargs:
        raise TypeError("retract_to_target chooses w itself; do not pass 'w' or 'return_info' in retract_kwargs")
    if not (isinstance(w_max, (int, float)) and 0.0 < w_max <= _W_CAP):
        raise ValueError(f"w_max must lie in (0, {_W_CAP}] (w = 1 is unstable); got {w_max!r}")
    if not (isinstance(rms, (int, float)) and 0.0 < rms < 1.0):
        raise ValueError(f"rms must lie in (0, 1); got {rms!r}")
    if not (tol > 0.0):
        raise ValueError(f"tol must be positive; got {tol!r}")
    if int(max_solves) < 1:
        raise ValueError(f"max_solves must be >= 1; got {max_solves!r}")
    X0 = target if isinstance(target, torch.Tensor) and torch.is_floating_point(target) else coerce_tensor(target, stacklevel=3)
    if X0.ndim != 2:
        raise ValueError(f"target must be 2-D [p, k]; got shape {tuple(X0.shape)}")
    if X0.shape[1] < 2:
        raise ValueError(f"target needs k >= 2 columns; got k = {X0.shape[1]}")
    w0 = min(0.5, w_max) if w_init is None else w_init
    if not (0.0 < w0 <= w_max):
        raise ValueError(f"w_init must lie in (0, w_max={w_max}]; got {w_init!r}")
    max_solves = int(max_solves)
    rms = float(rms)

    kw = dict(retract_kwargs)
    kw.setdefault("scale_equivariant", True)
    first_init = kw.pop("init", None)
    common = dict(nonneg=nonneg, orth=orth, fidelity=fidelity, sparseness=sparseness)
    trace = []
    state = {"n": 0}

    def info_of(w, a, status, **extra):
        d = {"w": float(w), "achieved_rms": float(a), "n_solves": state["n"], "status": status,
             "trace": list(trace), "target_rms": rms, "tol": float(tol)}
        d.update(extra)
        return d

    def done(Y, w, a, status, **extra):
        if status == "unreachable":
            warnings.warn(f"retract_to_target: rms={rms} is unreachable at w_max={w_max}; "
                          f"achieved {a:.4f}; returning the w={w_max} solution", RuntimeWarning, stacklevel=3)
        elif status == "max_solves":
            warnings.warn(f"retract_to_target: {state['n']} solves did not reach rms={rms} within tol={tol}; "
                          f"returning the closest (w={w:.4f}, achieved {a:.4f})", RuntimeWarning, stacklevel=3)
        info = info_of(w, a, status, **extra)
        return (Y, info) if return_info else Y

    def solve(w, init):
        Y, inf = retract_anchored(X0, float(w), init=init, return_info=True, **common, **kw)
        state["n"] += 1
        a = offdiag_rms(Y)
        trace.append((float(w), float(a)))
        return Y, a

    # w = 0 limit: is the input already orthogonal enough?
    if fidelity == "anchor" and sparseness is None:
        Y_in = X0.clamp_min(0.0) if nonneg else X0.clone()
        a_in = offdiag_rms(Y_in)
        if a_in <= rms:
            return done(Y_in, 0.0, a_in, "input_meets_target")
    else:
        Y_in, a_in = solve(0.0, first_init)
        if a_in <= rms:
            return done(Y_in, 0.0, a_in, "input_meets_target")
        first_init = None

    x_lo, x_hi = _logit(_W_FLOOR), _logit(w_max)
    clamp = lambda x: min(max(x, x_lo), x_hi)  # noqa: E731
    lt = math.log(rms)
    f = lambda a: math.log(max(a, 1e-6)) - lt  # noqa: E731
    slope0 = _SLOPE_NONNEG if nonneg else _SLOPE_SIGNED
    x = clamp(_logit(w0))
    last = first_init
    pts = []                 # (x, f) in solve order
    lo_pt = hi_pt = None     # lo_pt: f > 0 (too correlated, smaller x); hi_pt: f <= 0
    last_end = None          # which bracket end the previous step replaced (Illinois)
    best = None              # (|err|, Y, w, a)
    while state["n"] < max_solves:
        if x > x_hi + 1e-12:
            raise AssertionError("internal error: attempted w above w_max")
        w = _sigmoid(x)
        if w > w_max:        # float round-trip of logit/sigmoid at the cap
            w = w_max
        Y, a = solve(w, last)
        last = Y
        fx = f(a)
        pts.append((x, fx))
        if best is None or abs(a - rms) < best[0]:
            best = (abs(a - rms), Y, w, a)
        if abs(a - rms) <= tol:
            return done(Y, w, a, "converged")
        if fx > 0:
            if x >= x_hi - 1e-9:
                return done(Y, w, a, "unreachable")
            if hi_pt is not None and last_end == "lo":      # Illinois damping
                hi_pt = (hi_pt[0], 0.5 * hi_pt[1])
            lo_pt, last_end = (x, fx), "lo"
        else:
            if x <= x_lo + 1e-9:
                return done(Y, w, a, "converged", at_lower_bound=True)
            if lo_pt is not None and last_end == "hi":
                lo_pt = (lo_pt[0], 0.5 * lo_pt[1])
            hi_pt, last_end = (x, fx), "hi"
        # next point
        if lo_pt is not None and hi_pt is not None:
            (xa, fa), (xb, fb) = lo_pt, hi_pt
            if abs(xb - xa) < 1e-4:
                break
            xn = xa - fa * (xb - xa) / (fb - fa)
            if not (min(xa, xb) < xn < max(xa, xb)):
                xn = 0.5 * (xa + xb)
        elif len(pts) >= 2 and abs(pts[-1][0] - pts[-2][0]) > 1e-9 and \
                (pts[-1][1] - pts[-2][1]) / (pts[-1][0] - pts[-2][0]) < -1e-3:
            s = (pts[-1][1] - pts[-2][1]) / (pts[-1][0] - pts[-2][0])
            xn = x - fx / s
        else:
            xn = x - fx / slope0
        xn = clamp(xn)
        if abs(xn - x) < 1e-6:
            xn = clamp(x + (0.5 if fx > 0 else -0.5))
        x = xn
    _, Yb, wb, ab = best
    return done(Yb, wb, ab, "max_solves")
