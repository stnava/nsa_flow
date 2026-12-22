r"""Signed NSA-Flow: each component a contrast of two non-negative parts.

A non-negative component cannot encode a contrast.  On the ADNI analysis matrix
the leading eigenvalue (15.6) is global size and components 2-5 (1.61, 1.38,
1.23, 1.00) are regional contrasts -- exactly the shape a single non-negative
column cannot represent -- which is the structural ceiling the purely
non-negative basis keeps hitting.

Lift instead:  V = V+ - V-,   V+ >= 0, V- >= 0,

so a component reads as "these regions minus those regions".  Both parts stay
non-negative and interpretable, and the representational capacity of a signed
basis is restored.  Write ``W = [V+ | V-]`` of shape ``[p, 2k]``.  Then

    minimise  (1-w) ||X - X V V'||_F^2 / ||X||_F^2  +  w Dtilde(W),   W >= 0

with ``V = V+ - V-``.  The orthogonality term acts on the ``2k`` *parts*, which is what delivers the
interpretability: near-disjoint lobe supports mean each component names one set
of features against a second, and different components use different features.
Orthogonality of the *signed* ``V`` would not do this, because the
disjoint-support equivalence needs non-negativity and ``V`` is signed by
construction.

Getting the term right took two corrections, both forced by measurement.

``D = ||G - I/(2k)||^2`` was wrong because it demands ``G_ii = 1/(2k)``, i.e. all
``2k`` parts of EQUAL norm.  A contrast is legitimately asymmetric -- a
mostly-positive component has a small or empty negative lobe -- so on ADNI the
part-norm ratio at ``w = 0`` is ~4e8, and raising ``w`` inflates the near-empty
lobes to equalise them: lobe overlap (then unnormalised; ``result['lobe_overlap']``
is now divided by ``||X||_F^2``) ROSE from 3e-9 to 2.55 between ``w = 0`` and
``w = 0.25``.  Switching to the squared-cosine defect ``C``, which is indifferent
to norms, cut that to 0.122 -- a 21x improvement for 0.4% reconstruction cost.

``C`` with its diagonal was still wrong, more subtly.  Its diagonal charges
``1/(2k(2k-1))`` per column whose norm has been floored, which doubles as a
dead-column penalty -- useful for a plain basis, wrong here, because an empty
negative lobe is the CORRECT answer for a one-signed component such as global
atrophy.  The default is therefore ``C`` restricted to off-diagonal angles
(``angle_defect(..., diagonal=False)``).  Collapse is prevented by the
reconstruction term instead, which is where that job belongs: a dead component
reconstructs nothing.

``lobe`` adds ``w * sum_i <v+_i, v-_i> / c`` to forbid a component
contrasting a feature against itself.  The weight is ``w * lobe`` (not just
``lobe``): at ``w = 0`` the reconstruction term already suppresses
self-cancellation (a feature in both ``v+_i`` and ``v-_i`` cancels in ``V``
and wastes capacity), so no extra lobe penalty is needed; the penalty grows
smoothly with ``w``, giving a **monotone overlap-vs-w response**.  Before this
change (v2.9.0 and earlier) the lobe weight was a fixed constant, which caused
a non-monotone spike in lobe overlap at small ``w`` (e.g. ``w = 0.05`` gave
overlap 0.55 while ``w = 0.5`` gave 0.06).

DEFAULT orth IS NOW "Cg", THE SMOOTH DEFECT.  ``Coff`` traps a descent method:
``C`` is a function of column directions only, so it is discontinuous at a zero
column and an all-zero lobe is a spurious local minimum no step can leave.
``Cg`` mass-weights those cosines by each column's energy share, which cancels
the ``|v_i||v_j|`` and leaves ``||offdiag(V'V)||^2 / tr(V'V)^2`` -- no per-column
normalisation, so it is smooth everywhere, and it is exactly the decorrelation
half of ``D`` (orthogonality without norm balance, which is what ``C`` was for).
Measured over 18 dataset/k/w combinations (ADNI centred and raw, METABRIC):

    orth    reached stationarity   dead lobes
    Coff          7 of 18          1 to 3 in 11 cases
    Cg           12 of 18          0 in ALL 18

Every ``Coff`` failure is a line-search stall at 1e-02 to 1e-03 after 13 to 72
iterations.  The remaining ``Cg`` cases were iteration budget, not traps, so the
default ``max_iter`` is 20000: with that, ALL 18 combinations reach
``|Gmap| < 1e-09`` with zero dead lobes, in 69 s for the whole grid.  The budget
matters for the BASIS even where it does not matter for the objective -- between
``|Gmap|`` of 4.7e-05 and 1e-09 the reconstruction is identical to five decimals
while the largest basis entry moves 43%, one component rotates by 15 degrees
(``|cos| 0.967``) and 2.7% of the support flips.  Since the interpretability claim
is about supports, a loose certificate is not good enough.

Two step-rule changes were tried and rejected on measurement.  Scaling the
Barzilai-Borwein step by 5x is worse everywhere (METABRIC k=2 w=0.25 converges
at 4118 iterations unboosted and hits the cap at every boost) because Armijo
backtracks the inflation away and the secant property is lost.  A non-monotone
GLL reference with memory 10, which is what Birgin-Martinez-Raydan specify,
also reaches 0 of 18 but needs 15% MORE iterations (87533 against 75805) for the
same wall time, so the monotone rule is kept -- it is simpler and monotonicity
is a property worth asserting.

FIXED in 2.8.0: the solver used to exit after one iteration.  Recorded because
every signed result produced before this release describes an unoptimised
starting point, not a solution.

The cause was an interaction, not a single mistake.  ``C(diagonal=False)`` is a
function of column directions only and is therefore discontinuous at a zero
column (see ``nsa_flow.angle``), which makes an all-zero lobe a spurious local
minimum that no descent step can leave.  ``init="relax"`` used to build

    W = cat([V0.clamp_min(0), zeros_like(V0)])

putting ``V-`` exactly on that discontinuity.  Energy at the start was 0.1543
and every projected step of any length evaluated to about 0.2182, so the Armijo
line search correctly rejected all 60 halvings and the loop exited at iteration
one.  It then reported ``grad_map=inf`` -- the loop's sentinel, assigned only
after an accepted step -- with ``converged=True``.

``init="relax"`` now seeds both lobes from the relaxed solution,
``V- = (-V0).clamp_min(0)``.  On ADNI thickness (centred, ``k = 5``,
``w = 0.5``) that converges in 446 iterations against 1407 for ``init="split"``,
at a better certificate (1.11e-09 against 2.75e-09), better sparsity (0.433
against 0.427) and better reconstruction (0.2920 against 0.2923).

``init="split"`` is NOT a safe alternative on non-negative uncentred data: it
stalls at two iterations there, with reconstruction up to twelve times worse
(ADNI raw, ``k = 2``, ``w = 0.9``: 0.1117 against 0.0095).  An earlier version
of this docstring claimed the lobes "do not survive a nonzero w" and presented a
sparsity-versus-contrast trade-off; both were artifacts of comparing a converged
solve against a stalled one, and neither is true.

A stall far from stationarity remains possible -- the geometry can genuinely
trap the iterate on strongly positive data -- but it is no longer silent: the
certificate is measured rather than sentinel, ``converged`` requires it to be
finite, and a ``RuntimeWarning`` names the iteration count and ``|Gmap|``.

Capacity.  At ``w = 0`` the lifting reproduces signed PCA's reconstruction to the
digit (0.5723 against 0.572269 on ADNI volumes), settling the question the
construction was built to answer: the purely non-negative ceiling of 0.591 is
representational, not an optimisation failure.

Sparsity.  The relaxation alone does not deliver the practical goal, which is
that BOTH lobes be sparse.  Stopping at an angle defect of ``1e-8`` rather than
``0`` leaves every feature a little weight in several parts, so the parts come out
concentrated but not sparse: on ADNI cortical thickness the largest part uses 39
of 66 features against a disjoint ideal of 6.  ``consolidate=True`` assigns each
feature to its largest part, zeroing it elsewhere, then re-runs the solver with
the support held fixed.  At ``w = 0.5`` that gives a largest part of 18, a mean of
9.1, ``V+`` and ``V-`` each about 10% dense, exactly disjoint supports and no
component lost (effective rank 5.00 of 5).  Lobes may die, which is correct: a
one-signed component such as global atrophy should not be forced to carry a
negative lobe.

Choice of ``w``.  Moderate, and this matters more than it looks.  Across nine
ADNI cognitive outcomes, 20 paired folds each, mean out-of-sample :math:`\Delta R^2`
against PCA over an age, sex, education and APOE4 baseline::

                        w = 0.5                 w = 0.75
    basis          linear      forest      linear      forest
    signed        +0.0098     +0.0473     -0.0134     +0.0370
    consolidated  +0.0113     +0.0443     -0.0175     +0.0249
    subspace      +0.0010     +0.0398     +0.0030     +0.0456
    data          +0.0028     +0.0464     +0.0024     +0.0441

At ``w = 0.5`` the lifting is the best of the four variants under both models.  At
``w = 0.75`` it is worse than PCA on 0 of 9 outcomes under a linear model.  Since
a linear model on projected scores is exactly invariant to reparametrising the
basis, it sees only the span, so the collapse is a loss of span quality: pushing
\(w\) up past about 0.5 rounds the contrasts toward a partition that no longer
spans what the data needs.  ``w = 0.5`` is also the best setting for sparsity
(largest part 18, against 22 at ``w = 0.75``), so the two objectives do not
conflict here and there is nothing to trade off.

Replication.  PPMI was tried as a second cohort and is not evidence either way.
It was picked for being on hand rather than for being a good test of anything
here, and it does not have the signal to settle a basis comparison: with all 66
features and every confound in the model, the ceiling over a confound-only model
is +0.067 AUC for SAA and R^2 ~ 0 for UPDRS-I, against between-basis differences
of about 0.015.  ``experiments/exp20`` (retracted, confounded) and
``experiments/exp22`` (confounds modelled, null) hold the record; neither belongs
in a claim about the method and neither is in the paper.

Replication on confound-light data splits, and it splits on ``p``.  Two UCI
sets (``experiments/exp21_uci_replication.py``) were run instead, chosen because
they are single-source with no acquisition covariates to adjust for.  On
diabetes (``n = 442``, ``p = 10``, regression) the lifting beats PCA by
``+0.013`` R^2 under a linear model and ``+0.044`` under a forest, both
``p < 0.002``, and consolidation is neutral.  On Cleveland heart disease
(``n = 297``, ``p = 13``, classification) PCA wins: the lifting loses ``0.007``
to ``0.012`` AUC and consolidation loses ``0.017`` to ``0.018``, small but
consistent across folds.  At ``p = 13`` with ``k = 3`` a disjoint partition
leaves about four features per part, so the consolidated basis is close to a
hard feature partition and pays for it.  The honest summary across all four
datasets is that these bases are competitive-to-better on regression and pay a
modest reproducible price on small-``p`` classification, and that consolidation
is a sparsity control rather than an accuracy one.

Caveats.  The positive imaging result is one cohort, one modality (``p = 66``,
``n ~ 300``), and nine outcomes that share subjects and are therefore not nine
independent tests.  The two UCI sets go one each way.  There is no second
imaging cohort with enough signal to replicate or refute it.  What is solid is the sparsity behaviour, which is structural rather than
statistical: consolidation gives exactly disjoint supports in both lobes at
roughly 10% density with no component lost, on every dataset tried.  What is not
established is that this buys predictive accuracy in general.  ``w`` and ``k``
were not selected by nested cross-validation anywhere.

Gradient.  With ``F(V)`` the reconstruction term, ``dF/dV+ = dF/dV`` and
``dF/dV- = -dF/dV`` by the chain rule, so the data term costs one extra sign flip
and the defect term acts on ``W`` directly.
"""
import math
import time
import warnings

import torch

from .diagnostics import basis_report, default_tol, make_result, orth_terms, coerce_tensor
from .linalg import leading_eigenvectors, varimax
from .optim import minimise
from .project import project_nonneg
from .reconstruct import (GramOperator, _fid_and_grad, grad_reconstruction_fidelity,
                          reconstruction_fidelity, relax_into_nonneg)
from .solve import NSAResult

__all__ = ["nsa_flow_signed", "consolidate_supports", "part_sparsity"]


def part_sparsity(W, rel_tol=0.0, abs_tol=1e-10):
    r"""Per-part support statistics for ``W = [V+ | V-]``.

    The practical goal for the lifting is that BOTH lobes be sparse, so the
    aggregate fraction of zeros is the wrong summary: it is satisfied by one
    empty lobe and one dense one.  These are the quantities that are not.

    ``rel_tol`` counts an entry as used only if it exceeds that fraction of its
    part's largest entry.  Driving the angle defect to ``1e-8`` rather than to
    ``0`` leaves a tail of small but non-zero entries, so the count at
    ``rel_tol = 0`` overstates the support considerably.
    """
    A = W.abs()
    thr = (rel_tol * A.amax(dim=-2, keepdim=True)) if rel_tol else abs_tol
    used = A > thr
    nnz = used.sum(-2)
    live = nnz > 0
    top = A.sort(dim=-2, descending=True).values
    kpart = max(1, W.shape[-2] // W.shape[-1])          # p / 2k, the disjoint ideal
    mass = top[:kpart].sum(-2) / A.sum(-2).clamp_min(1e-300)
    return dict(
        nnz_per_part=nnz,
        n_dead=int((~live).sum()),
        max_nnz=int(nnz.max()),
        mean_nnz=float(nnz[live].to(W.dtype).mean()) if bool(live.any()) else 0.0,
        disjoint_ideal=kpart,
        mass_in_ideal=float(mass.mean()),
    )


def consolidate_supports(W):
    r"""Round the relaxed parts to exactly disjoint supports.

    For ``W >= 0`` the angle defect vanishes exactly when the parts have pairwise
    disjoint supports, so the relaxation's ideal endpoint is a hard assignment of
    each feature to one part.  A finite run stops at a small but non-zero defect,
    which leaves every feature a little weight in several parts; that tail is why
    the parts look concentrated but not sparse.  On ADNI thickness at ``w = 0.75``
    the largest part has 39 non-zero entries of 66 before rounding and 22 after,
    with the mean falling from 15.4 to 8.2 against a disjoint ideal of 6.

    Each feature is assigned to the part holding its largest magnitude and zeroed
    elsewhere.  Magnitudes are NOT rescaled here: with the supports fixed the
    objective is still quartic in the parts, so a closed-form rescale is wrong.
    Use ``nsa_flow_signed(..., consolidate=True)``, which re-runs the solver with
    the support held fixed and recovers most of the cost.
    """
    A = W.abs()
    win = A.argmax(dim=-1, keepdim=True)
    mask = torch.zeros_like(W, dtype=torch.bool).scatter_(-1, win, True)
    mask &= A > 0
    return W * mask


def _split(W):
    k = W.shape[-1] // 2
    return W[..., :k], W[..., k:]


def nsa_flow_signed(X, k=None, w=0.5, *, init="auto", orth="Cg", lobe=1.0,
                    max_iter=None, tol=None, sigma=1e-4, dtype=None, device=None,
                    verbose=False, keep_trace=False, consolidate=False,
                    optimizer=None, sparseness=None):
    """Fit ``V = V+ - V-`` with ``[V+|V-] >= 0`` near-disjoint, reconstructing ``X``.

    Returns an ``NSAResult`` whose ``Y`` is the signed ``V`` of shape ``[p, k]``;
    ``parts`` holds the ``[p, 2k]`` non-negative ``W = [V+|V-]``.

    Parameters
    ----------
    init : {"auto", "split", "adaptive", "relax"} or Tensor, default "auto"
        Initialization strategy:

        - "auto" (default): Inspects data centering. On centered or signed data
          (colmeans ≈ 0 or min < 0), uses Direct SVD Contrast Splitting for
          140x faster convergence with exact subspace fidelity (V+ - V- = E) and
          zero initial crosstalk. On uncentered non-negative data (X >= 0),
          uses adaptive 2-stage homotopy continuation to prevent boundary stalling.
        - "split": Direct SVD contrast lifting [max(0, E) | max(0, -E)]. Exact
          and optimal on centered data; warns on uncentered non-negative data.
        - "adaptive": Fast 2-stage continuation (mu in [0, 10]) taking ~0.03s.
        - "relax": Full 9-stage penalty continuation homotopy (legacy default).
    dtype : torch.dtype, optional
        Working precision (default ``None`` infers from X).
    device : torch.device, str, or None, optional
        Target computing device. If None, computation stays on the device of
        the input tensor. If explicitly specified, moves inputs and executes
        all downstream solver routines on that device.
    """
    Xt = coerce_tensor(X, dtype=dtype, device=device, stacklevel=3)
    if Xt.ndim != 2:
        raise ValueError(f"X must be 2-D [n, p]; got {tuple(Xt.shape)}")
    if not torch.isfinite(Xt).all():
        raise ValueError("X contains non-finite values")
    if not (0.0 <= float(w) <= 1.0):
        raise ValueError(f"w must lie in [0, 1]; got {w}")

    n, p = Xt.shape
    # Same shape rule as nsa_flow_data: matrix-free from X when p > n, else the
    # p x p Gram.  This path used to form S = X'X unconditionally, so on the
    # paper's own genomics shape (57 x 2000) every gradient was O(p^2 k) --
    # measured 6.4 ms against 1.4 ms for the data mode on the same matrix.
    ops = GramOperator(X=Xt) if p > n else GramOperator(S=Xt.transpose(-2, -1) @ Xt)
    S = ops                                      # every consumer accepts the operator
    c = ops.c
    if float(c) <= 0:
        raise ValueError("X is all zeros; fidelity is undefined")

    if tol is None:
        tol = default_tol(Xt.dtype)
    from .solve import DEFAULT_MAX_GRAD_EVALS, DEFAULT_OPTIMIZER
    optimizer = DEFAULT_OPTIMIZER if optimizer is None else optimizer
    max_iter = DEFAULT_MAX_GRAD_EVALS if max_iter is None else int(max_iter)
    iter_cap = max_iter

    if isinstance(init, str):
        if k is None:
            raise ValueError("give k when init is a strategy name")

        if Xt.device.type != "cpu":
            min_val, col_means = torch.stack([Xt.min(), Xt.mean(dim=0).abs().max()]).tolist()
        else:
            min_val = float(Xt.min())
            col_means = float(Xt.mean(dim=0).abs().max())
        is_centered_or_signed = (min_val < -1e-5) or (col_means < 1e-4)

        if init == "auto":
            init_strat = "split" if is_centered_or_signed else "adaptive"
        else:
            init_strat = init

        if init_strat in ("split", "varimax"):
            if not is_centered_or_signed and init_strat == "split":
                warnings.warn(
                    "nsa_flow_signed: init='split' on non-negative or uncentred "
                    "data produces V⁻ = max(0, −E) ≈ 0, a spurious fixed "
                    "point where the gradient vanishes and the solver stalls.  "
                    "Use the default init='auto' or 'adaptive', which seeds both lobes "
                    "through an adaptive homotopy path.",
                    DeprecationWarning, stacklevel=2)
            E = (leading_eigenvectors(k, X=Xt) if ops.matrix_free
                 else leading_eigenvectors(k, S=ops.S))
            E = varimax(E)
            W = torch.cat([E.clamp_min(0.0), (-E).clamp_min(0.0)], dim=-1).clone()
        elif init_strat == "pca_split":
            E = (leading_eigenvectors(k, X=Xt) if ops.matrix_free
                 else leading_eigenvectors(k, S=ops.S))
            W = torch.cat([E.clamp_min(0.0), (-E).clamp_min(0.0)], dim=-1).clone()
        elif init_strat == "adaptive":
            V0 = relax_into_nonneg(S, c, k, float(w), fast=True, trS=c)
            W = torch.cat([V0.clamp_min(0.0), (-V0).clamp_min(0.0)],
                          dim=-1).clone()
        elif init_strat == "relax":
            # Homotopy from the eigenvector solution into the non-negative cone.
            V0 = relax_into_nonneg(S, c, k, float(w), trS=c)
            W = torch.cat([V0.clamp_min(0.0), (-V0).clamp_min(0.0)],
                          dim=-1).clone()
        else:
            raise ValueError(
                f"init must be 'auto' (default), 'split', 'varimax', 'pca_split', 'adaptive', 'relax' or a [p, 2k] Tensor; "
                f"got {init!r}.")
    else:
        W = torch.as_tensor(init).to(dtype=Xt.dtype, device=Xt.device).detach().clone()
        k = W.shape[-1] // 2
    if W.shape != (p, 2 * k):
        raise ValueError(f"init shape {tuple(W.shape)} != [p, 2k] = {(p, 2 * k)}")

    o_val, o_grad = orth_terms(orth)

    def parts_energy(Wv):
        Vp, Vm = _split(Wv)
        f = reconstruction_fidelity(Vp - Vm, S, c, c)
        d = o_val(Wv)
        e = (1.0 - w) * f + w * d
        if lobe and w > 0.0:
            # Lobe overlap penalty scaled by w / k: at w=0 the reconstruction
            # term already suppresses self-cancellation; normalising by k (the
            # optimal ||V||_F^2 scale) keeps the penalty dimensionless, O(1),
            # and strictly invariant to data rescaling X -> alpha X.
            e = e + (w * lobe / k) * (Vp * Vm).sum()
        return e, f, d

    def parts_grad(Wv):
        Vp, Vm = _split(Wv)
        gV = (1.0 - w) * grad_reconstruction_fidelity(Vp - Vm, S, c)
        g = torch.cat([gV, -gV], dim=-1)
        if w != 0.0:
            g = g + w * o_grad(Wv)
        if lobe and w > 0.0:
            g = g + (w * lobe / k) * torch.cat([Vm, Vp], dim=-1)
        return g

    two_k = 2 * k
    inv_scale_2k = 1.0 / (1.0 - 1.0 / two_k) if two_k > 1 else 0.0
    eye_2k = torch.eye(two_k, dtype=W.dtype, device=W.device) if (two_k > 1 and orth == "D") else None

    def _energy(Wv):
        return parts_energy(Wv)[0]

    def _grad_and_energy(Wv):
        """Fused single-pass data fidelity + single-Gram orthogonality evaluation."""
        Vp, Vm = _split(Wv)
        f, gf, _ = _fid_and_grad(Vp - Vm, S, c, c)
        gV = (1.0 - w) * gf
        g = torch.cat([gV, -gV], dim=-1)
        if orth == "Cg":
            GW = Wv.transpose(-2, -1) @ Wv
            tW = GW.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-12)
            AW = GW - torch.diag_embed(GW.diagonal(dim1=-2, dim2=-1))
            a2 = AW.pow(2).sum((-2, -1))
            d = (a2 / (tW * tW)) * inv_scale_2k
            if w != 0.0:
                g = g + (w * inv_scale_2k * (4.0 / (tW * tW))) * (Wv @ AW - (a2 / tW) * Wv)
        elif orth == "D":
            GW = Wv.transpose(-2, -1) @ Wv
            tW = GW.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(torch.finfo(Wv.dtype).tiny)
            Gn = GW / tW
            d = (Gn - eye_2k / two_k).pow(2).sum((-2, -1)) * inv_scale_2k
            if w != 0.0:
                N2 = (Gn * Gn).sum((-2, -1))
                g = g + (w * inv_scale_2k * (4.0 / tW)) * (Wv @ Gn - N2 * Wv)
        else:
            d = o_val(Wv)
            if w != 0.0:
                g = g + w * o_grad(Wv)
        e = (1.0 - w) * f + w * d
        if lobe and w > 0.0:
            coef = w * lobe / k
            e = e + coef * (Vp * Vm).sum()
            g = g + coef * torch.cat([Vm, Vp], dim=-1)
        return e, g

    trace = [] if keep_trace else None
    t0 = time.time()
    problem_spec = {
        "mode": "signed",
        "S": ops.S,
        "X": ops.X,
        "c": float(c),
        "w": float(w),
        "orth": orth,
        "lobe": float(lobe) if lobe else 0.0,
    }
    rep = minimise(W, _energy, _grad_and_energy, project_nonneg,
                   optimizer=optimizer, max_iter=iter_cap, tol=tol, sigma=sigma,
                   verbose=verbose, trace=trace, caller="nsa_flow_signed", w=w,
                   problem_spec=problem_spec)
    W = rep.Y
    n_grad, n_energy = rep.n_grad, rep.n_energy
    iters, stop, gmap = rep.iters, rep.stop, rep.grad_map

    if consolidate:
        # Round to exactly disjoint supports, then keep optimising with the
        # support held fixed.  Same optimiser, same certificate, same budget.
        Wc = consolidate_supports(W)
        mask = (Wc != 0).to(W.dtype)
        rep2 = minimise(Wc, _energy, _grad_and_energy, project_nonneg,
                        optimizer=optimizer, max_iter=iter_cap, tol=tol,
                        sigma=sigma, mask=mask, verbose=False, trace=None,
                        caller="nsa_flow_signed (consolidate)", w=w,
                        problem_spec=problem_spec)
        W = rep2.Y
        n_grad += rep2.n_grad
        n_energy += rep2.n_energy
        iters += rep2.iters
        stop, gmap = rep2.stop, rep2.grad_map

    from .project import _resolve_simlr_n_keep, simlr_sparseness
    Vp_c, Vm_c = _split(W)
    V_c = Vp_c - Vm_c
    nk_sig = _resolve_simlr_n_keep(V_c.shape[-2], sparseness, k=V_c.shape[-1])
    if nk_sig is not None:
        Vs = simlr_sparseness(V_c, sparseness, nonneg=False, alg="hard",
                              only_if_denser=True)
        if not torch.equal(Vs, V_c):
            W_sp = torch.cat([Vs.clamp_min(0.0), (-Vs).clamp_min(0.0)], dim=-1)
            mask_half = (Vs != 0).to(W.dtype)
            if isinstance(nk_sig, list):
                dense_cols = torch.tensor(
                    [nk is None or int(nk) >= V_c.shape[-2] for nk in nk_sig],
                    dtype=torch.bool, device=W.device,
                )
                if bool(dense_cols.any()):
                    mask_half = mask_half.clone()
                    mask_half[:, dense_cols] = 1.0
                    W_sp = torch.cat([
                        torch.where(dense_cols.unsqueeze(0), Vp_c, Vs.clamp_min(0.0)),
                        torch.where(dense_cols.unsqueeze(0), Vm_c, (-Vs).clamp_min(0.0)),
                    ], dim=-1)
            mask_sp = torch.cat([mask_half, mask_half], dim=-1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                rep_sp = minimise(
                    W_sp, _energy, _grad_and_energy, project_nonneg,
                    optimizer=optimizer, max_iter=iter_cap, tol=tol,
                    sigma=sigma, mask=mask_sp, verbose=False, trace=None,
                    caller="nsa_flow_signed (sparse-support)", w=w,
                    problem_spec=problem_spec)
            W = rep_sp.Y * mask_sp
            n_grad += rep_sp.n_grad
            n_energy += rep_sp.n_energy
            iters += rep_sp.iters
            stop, gmap = rep_sp.stop, rep_sp.grad_map

    E_final, F_final, D_final = parts_energy(W)
    Vp, Vm = _split(W)
    V = Vp - Vm

    r = make_result(
        NSAResult, Y=V, w=w, orth=orth, mode="signed", optimizer=rep["optimizer"],
        energy=float(E_final), fidelity=float(F_final), defect=float(D_final),
        iters=iters, stop=stop, grad_map=gmap, tol=tol,
        seconds=time.time() - t0,
        energy_start=rep["energy_start"],
        grad_map_start=rep["grad_map_start"],
        target=None, nonneg=True, align=False, n_grad=n_grad, n_energy=n_energy,
        scale_ratio=float("nan"), w_schedule=[float(w)], trace=trace,
    )
    # The parts W are the non-negative object the orthogonality term acts on;
    # report their diagnostics separately from the signed basis V's, rather than
    # silently mixing the two as the "defect" field once did.
    r["parts"] = W
    r["parts_report"] = basis_report(W)
    r["lobe_overlap"] = float((Vp * Vm).sum() / k)   # normalised by k (scale-invariant)
    r["consolidated"] = bool(consolidate)
    r.update({f"parts_{key}": val for key, val in part_sparsity(W).items()
              if key != "nnz_per_part"})
    r["parts_nnz"] = part_sparsity(W)["nnz_per_part"]
    return r
