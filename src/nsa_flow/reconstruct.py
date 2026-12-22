r"""Data-anchored NSA-Flow: put the data matrix in the fidelity, keep V as a basis.

The anchored solver in ``solve`` refines a *supplied* loading matrix ``X0``; the
data reaches it only through whatever estimator produced ``X0``.  This module
solves the variant in which the data appears directly,

    minimise   E_w(V) = (1 - w) ||X - X V V'||_F^2 / ||X||_F^2  +  w Dtilde(V)
    subject to V >= 0,

over ``V`` of shape ``[p, k]``.  Scores are *determined* by projection, ``U = XV``,
rather than being a second free block, so ``V`` remains the only variable: one
smooth objective on a convex set, the same spectral projected gradient, the same
gradient-mapping certificate, and an out-of-sample extension ``X_new V`` that a
transductive transform of ``X`` itself cannot provide.

The two terms are more aligned here than in the anchored form.  ``X V V'`` is an
orthogonal projection exactly when ``V'V = I``, so the reconstruction term already
prefers orthonormal columns, which is what ``D`` measures; at ``w = 0`` the
problem is non-negative-constrained PCA-subspace fitting.

Cost.  Two routes to the same numbers, chosen by shape:

* ``S = X'X`` formed once, then ``O(p^2 k)`` per iteration, independent of ``n``.
* matrix-free, from ``X V`` (``n x k``) and ``X'(X V)`` (``p x k``), then ``O(n p k)``
  per iteration and ``S`` never formed.

Per-iteration work is ``n p k`` against ``p^2 k``, so matrix-free wins exactly when
``n < p``, which is also where forming ``S`` is unaffordable: it is 0.4 GB at
``p = 7129`` and 3.2 GB at ``p = 20000``.  Before the matrix-free route existed this
module could not complete a ``p = 2000`` fit in three minutes; it now does
``p = 7129`` in a few seconds.  ``matrix_free=None`` picks by shape.

Honest caveat: ``||X - X V V'||_F^2`` is quartic in ``V`` and not convex, unlike the
anchored ``||V - X0||_F^2``, so SPG converges to a stationary point rather than to
a global minimum, and the relaxation path matters (see ``relax_into_nonneg``).
"""
import torch

from .diagnostics import default_tol, make_result, orth_terms, coerce_tensor
from .linalg import leading_eigenvectors, varimax
from .optim import minimise
from .project import project_nonneg, _resolve_column_sign_gauge
from .solve import NSAResult

__all__ = ["reconstruction_fidelity", "grad_reconstruction_fidelity", "nsa_flow_data",
           "relax_into_nonneg", "GramOperator"]


class GramOperator:
    r"""The action of ``S = X'X`` on ``V``, from either ``S`` or ``X``.

    Supplying ``X`` avoids forming ``S`` at all.  ``quad`` returns only ``V'SV``,
    which the matrix-free route gets from ``X V`` alone without the ``X'`` product;
    the line search evaluates the objective many times per accepted step, so that
    saving is worth having.
    """

    __slots__ = ("S", "X", "p", "c", "trS")

    def __init__(self, S=None, X=None):
        if (S is None) == (X is None):
            raise ValueError("give exactly one of S or X")
        self.S, self.X = S, X
        if S is not None:
            self.p = S.shape[-1]
            self.trS = S.diagonal(dim1=-2, dim2=-1).sum(-1)
        else:
            self.p = X.shape[-1]
            self.trS = X.pow(2).sum((-2, -1))
        self.c = self.trS                      # ||X||_F^2 = tr(X'X)

    @property
    def matrix_free(self):
        return self.X is not None

    def quad(self, V):
        """``V'SV`` only."""
        if self.X is not None:
            XV = self.X @ V
            return XV.transpose(-2, -1) @ XV
        return V.transpose(-2, -1) @ (self.S @ V)

    def both(self, V):
        """``(SV, V'SV)``."""
        if self.X is not None:
            XV = self.X @ V
            return self.X.transpose(-2, -1) @ XV, XV.transpose(-2, -1) @ XV
        SV = self.S @ V
        return SV, V.transpose(-2, -1) @ SV

    def leading(self, k):
        """Signed leading ``k`` eigenvectors of ``S`` -- the ``mu = 0`` optimum.

        Both routes produce the same result up to a global column permutation
        and sign convention.  We use: first non-negligible entry positive.
        """
        return leading_eigenvectors(k, S=self.S, X=self.X)


def _as_ops(S_or_ops):
    return S_or_ops if isinstance(S_or_ops, GramOperator) else GramOperator(S=S_or_ops)


def _fid(V, ops, c, trS=None):
    A = ops.quad(V)
    B = V.transpose(-2, -1) @ V
    t = ops.trS if trS is None else trS
    return (t - 2.0 * A.diagonal(dim1=-2, dim2=-1).sum(-1)
            + (A * B.transpose(-2, -1)).sum((-2, -1))) / c


def _grad_fid(V, ops, c):
    SV, A = ops.both(V)
    B = V.transpose(-2, -1) @ V
    return (2.0 / c) * (-2.0 * SV + SV @ B + V @ A)


def _fid_and_grad(V, ops, c, trS=None):
    r"""``(F, grad F)`` from **one** pass over the data.

    ``_fid`` needs ``A = V'SV`` and ``_grad_fid`` needs ``(SV, A)``; called
    separately they each form ``X V``, so every gradient evaluation multiplied by
    the data matrix twice.  Both quantities come from the single pair
    ``(SV, A) = ops.both(V)``, which is also fewer kernel launches -- and launch
    count, not arithmetic, is what this loop is bound by: one gradient on a
    ``500 x 200`` problem costs ~2 MFLOP and was taking 128 us on CPU and
    1.3 ms on MPS.
    """
    SV, A = ops.both(V)
    B = V.transpose(-2, -1) @ V
    t = ops.trS if trS is None else trS
    F = (t - 2.0 * A.diagonal(dim1=-2, dim2=-1).sum(-1)
         + (A * B.transpose(-2, -1)).sum((-2, -1))) / c
    G = (2.0 / c) * (-2.0 * SV + SV @ B + V @ A)
    return F, G, B


def reconstruction_fidelity(V, S, c, trS=None):
    r"""``||X - X V V'||_F^2 / ||X||_F^2``, expanded as ``tr S - 2 tr(V'SV) + tr(V'SV * V'V)``.

    ``S`` may be the ``p x p`` Gram matrix or a :class:`GramOperator` wrapping ``X``.
    """
    return _fid(V, _as_ops(S), c, trS)


def grad_reconstruction_fidelity(V, S, c):
    r"""``grad = (2/c) [ -2 S V + S V (V'V) + V (V'SV) ]``."""
    return _grad_fid(V, _as_ops(S), c)


def _smooth_descent(V, obj, grad, max_iter, tol, sigma):
    """BB + Armijo on an unconstrained smooth objective; returns the iterate."""
    on_device = V.device.type != "cpu"
    tiny = float(torch.finfo(V.dtype).tiny)
    E = obj(V)
    g = grad(V)
    gnorm = g.norm()
    if on_device:
        t = 1.0 / gnorm.clamp_min(tiny)
    else:
        t = 1.0 / max(float(gnorm), 1e-12)
    V_prev = g_prev = None
    for _ in range(max_iter):
        if V_prev is not None:
            s_ = V - V_prev
            r_ = g - g_prev
            sr = (s_ * r_).sum()
            ss = (s_ * s_).sum()
            if on_device:
                t = torch.where(sr > 0, ss / sr.clamp_min(tiny),
                                torch.as_tensor(1e12, device=V.device, dtype=V.dtype)).clamp(1e-12, 1e12)
            else:
                sr_f = float(sr)
                t = float(ss) / sr_f if sr_f > 0 else 1e12
                t = min(max(t, 1e-12), 1e12)
        ok = False
        for _ in range(60):
            V_new = V - t * g
            d2 = (V_new - V).pow(2).sum()
            E_new = obj(V_new)
            if on_device:
                if bool((E_new <= E - sigma * d2 / t).item()):
                    ok = True
                    break
            else:
                if float(E_new) <= float(E) - sigma * float(d2) / t:
                    ok = True
                    break
            t = t * 0.5
        if not ok:
            break
        if on_device:
            stop_check = bool(((d2.sqrt() / t) <= tol).item())
        else:
            stop_check = (float(d2) ** 0.5) / t <= tol
        if stop_check:
            V = V_new
            break
        V_prev, g_prev = V, g
        V = V_new
        E = E_new
        g = grad(V)
    return V



def relax_into_nonneg(S, c, k, w, mus=None, max_iter=600, tol=1e-10, sigma=1e-4,
                      trS=None, fast=False):
    r"""Penalty homotopy: follow the solution path from signed PCA into ``V >= 0``.

    Solves a sequence of *smooth unconstrained* problems

        E_w(V) + mu ||min(0, V)||_F^2,      mu = 0, mu_1, mu_2, ... increasing,

    warm-starting each from the last.  At ``mu = 0`` the ``w = 0`` minimiser is the
    signed PCA basis -- the global optimum of an easy problem -- and increasing
    ``mu`` deforms it continuously towards the feasible set.  The penalty is
    ``C^1`` (its gradient ``2 mu min(0, V)`` is continuous), so every subproblem is
    smooth and ordinary descent applies.

    When ``fast=True``, applies an adaptive 2-stage continuation (``mu in [0.0, 10.0]``)
    with relaxed tolerances (``max_iter=25, tol=1e-4``) ideal for warm-starting
    downstream quasi-Newton solvers without spending seconds on intermediate barriers.

    This exists because the alternative -- mapping a signed basis to a
    non-negative one in one shot -- has no variational justification.  ``abs()``
    is not even the projection (for an entry ``-3`` it moves distance 6 where the
    projection moves 3) and it fabricates wrongly-signed mass; and no one-shot map
    can work in principle, because a signed component encodes contrast that a
    single non-negative component cannot represent.
    """
    from .energy import grad_stiefel_defect, stiefel_defect_normalised
    ops = _as_ops(S)
    inv_k = 1.0 / (1.0 - 1.0 / k) if k > 1 else 0.0
    if fast:
        if mus is None:
            mus = [0.0, 10.0]
        if max_iter == 600:
            max_iter = 25
        if tol == 1e-10:
            tol = 1e-4
    elif mus is None:
        # Continuation in mu, which is NOT the `continuation` argument of
        # nsa_flow (that one steps in w and is only a diagnostic).
        # Nine stages, and the resolution of this path is load-bearing: on ADNI a
        # three-stage path yields basis reproducibility 0.708 at 150 iterations
        # and 0.725 at 3000, while this one yields 0.975.  Refining the path is
        # worth 0.25; converging twenty times harder on a coarse path is worth
        # 0.02.  Do not trim it for speed.
        mus = [0.0] + [10.0 ** e for e in range(-3, 5)]

    V = varimax(ops.leading(k))  # Varimax-rotated top-k subspace, dominant L2 lobe >= 0

    def make(mu):
        def obj(Vv):
            e = (1.0 - w) * _fid(Vv, ops, c, trS)
            if k > 1 and w != 0.0:
                e = e + w * stiefel_defect_normalised(Vv)
            if mu:
                e = e + mu * Vv.clamp_max(0.0).pow(2).sum()
            return e

        def grad(Vv):
            g = (1.0 - w) * _grad_fid(Vv, ops, c)
            if k > 1 and w != 0.0:
                g = g + (w * inv_k) * grad_stiefel_defect(Vv)
            if mu:
                g = g + 2.0 * mu * Vv.clamp_max(0.0)
            return g
        return obj, grad

    for mu in mus:
        obj, grad = make(mu)
        V = _smooth_descent(V, obj, grad, max_iter, tol, sigma)
    return V


def nsa_flow_data(X, k=None, w=0.5, *, init="clamp", orth="D", max_iter=None,
                  tol=None, sigma=1e-4, dtype=None, device=None, verbose=False,
                  keep_trace=False, matrix_free=None, optimizer=None,
                  sparseness=None, generator=None):
    """Fit a non-negative, near-orthonormal basis ``V`` reconstructing ``X``.

    Parameters
    ----------
    X : array-like ``[n, p]``
        The data matrix itself.  Only ``X'X`` is used.
    k : int
        Number of components.  Required unless ``init`` is given as a tensor.
    w : float in ``[0, 1]``
        ``w = 0`` fits the reconstruction alone (non-negative PCA-subspace
        fitting); ``w = 1`` ignores the data.
    init : str or Tensor
        Initialisation strategy.  String options:

        ``"clamp"`` *(default)*
            Project the top-k PCA eigenvectors onto the non-negative orthant:
            ``V = clamp_min(E, 0)``.  Converges in ~200 SPG iterations
            (~0.1 s at k=3, p=2000).  Equivalent to ``"relax"`` in final
            accuracy on the data-reconstruction objective and 22× faster.

        ``"relax"``
            Homotopy path from signed PCA into the feasible set via
            ``relax_into_nonneg``.  Designed for ``nsa_flow`` (anchored form);
            for the data objective ``"clamp"`` gives the same basin at a
            fraction of the cost.  Retained for backward compatibility.

        ``"nmf"``
            Warm-start from sklearn NMF (nndsvda init, 500 iterations).
            Finds a different basin than ``"clamp"`` -- higher reconstruction
            error but often better downstream discriminability, because NMF
            already optimises a related non-negative objective.  Costs one NMF
            fit (~0.01 s at k=3, p=2000) plus SPG refinement.  May not certify
            convergence within ``max_iter`` -- inspect ``stop_reason``.

        ``"random"``
            Uniform random in [0, 1].  **Not recommended**: the reconstruction
            objective is quartic and has large bad basins that absorb random
            starts.  Use ``"clamp"`` or ``"nmf"`` instead.

        A ``[p, k]`` Tensor or array may also be supplied directly as a
        warm start (e.g. the output of a previous run or an external estimator).
    matrix_free : bool, optional
        Work from ``X`` without forming ``S = X'X``.  The default picks by shape
        (``p > n``), which is both the cost crossover -- ``n p k`` against
        ``p^2 k`` per iteration -- and the point past which ``S`` stops fitting
        in memory (0.4 GB at ``p = 7129``, 3.2 GB at ``p = 20000``).
    dtype : torch.dtype, optional
        Working precision (default ``None`` infers from X).
    device : torch.device, str, or None, optional
        Target computing device. If None, computation stays on the device of
        the input tensor. If explicitly specified, moves inputs and executes
        all downstream solver routines on that device.
    """
    Xt = coerce_tensor(X, dtype=dtype, device=device, stacklevel=3)
    if Xt.ndim != 2:
        raise ValueError(f"X must be 2-D [n, p]; got shape {tuple(Xt.shape)}")
    if not torch.isfinite(Xt).all():
        raise ValueError("X contains non-finite values")
    if not (0.0 <= float(w) <= 1.0):
        raise ValueError(f"w must lie in [0, 1]; got {w}")

    n, p = Xt.shape
    if matrix_free is None:
        # per-iteration work is n p k against p^2 k, so this is the exact
        # crossover; it is also where forming S becomes unaffordable
        matrix_free = p > n
    ops = GramOperator(X=Xt) if matrix_free else GramOperator(S=Xt.transpose(-2, -1) @ Xt)
    c = ops.c                                 # ||X||_F^2
    if float(c) <= 0:
        raise ValueError("X is all zeros; fidelity is undefined")
    trS = ops.trS
    if tol is None:
        tol = default_tol(Xt.dtype)
    from .solve import DEFAULT_MAX_GRAD_EVALS, DEFAULT_OPTIMIZER
    optimizer = DEFAULT_OPTIMIZER if optimizer is None else optimizer
    max_iter = DEFAULT_MAX_GRAD_EVALS if max_iter is None else int(max_iter)

    if isinstance(init, str):
        if k is None:
            raise ValueError("give k when init is a strategy name")
        E = ops.leading(k)
        if init in ("clamp", "auto", "varimax"):
            # Rotate top-k PCA eigenvectors via orthogonal Varimax within the
            # k-subspace (preserving E E' and E'E = I_k) so the Perron-Frobenius
            # global mean mode is distributed into localized regional factors
            # before resolving column sign gauge and clamping at zero.
            V = varimax(E).clamp_min(0.0).clone()
        elif init == "pca_clamp":
            V = _resolve_column_sign_gauge(E).clamp_min(0.0).clone()
        elif init == "relax":
            # Homotopy path -- retained for backward compat and nsa_flow (anchored).
            V = relax_into_nonneg(ops, c, k, float(w), trS=trS)
        elif init == "nmf":
            # NMF warm start: sklearn NMF with nndsvda seeding.  Different basin
            # from "clamp"; often better discriminative structure.
            try:
                from sklearn.decomposition import NMF as _NMF
            except ImportError:
                raise ImportError(
                    'init="nmf" requires scikit-learn: pip install scikit-learn')
            Xnp = Xt.numpy() if Xt.device.type == "cpu" else Xt.cpu().numpy()
            Xnn = Xnp.clip(0)           # NMF requires non-negative input
            nmf = _NMF(n_components=k, init="nndsvda", max_iter=500,
                       random_state=0, tol=1e-4)
            nmf.fit(Xnn)
            V = torch.as_tensor(
                nmf.components_.T.clip(0), dtype=Xt.dtype, device=Xt.device)
            # NMF's components carry the data's scale (column norms of 10-30
            # here); the reconstruction term is quartic in the scale of V, so
            # that start sat at E = 5.7e5 and the first quasi-Newton step
            # overflowed to NaN.  Every other init is O(1)-normalised; so is this.
            V = V / V.norm(dim=0, keepdim=True).clamp_min(torch.finfo(V.dtype).tiny)
        elif init == "random":
            gen = generator if generator is not None else torch.Generator(device="cpu").manual_seed(0)
            V = torch.rand(p, k, generator=gen, dtype=Xt.dtype, device=gen.device).to(Xt.device)
        else:
            raise ValueError(
                f"unknown init strategy {init!r}; "
                "choose 'clamp', 'varimax', 'pca_clamp', 'relax', 'nmf', or 'random'")
    elif init is None:
        raise ValueError("give either k with an init strategy, or an explicit init tensor")
    else:
        V = torch.as_tensor(init).to(dtype=Xt.dtype, device=Xt.device).detach().clone()
        k = V.shape[-1]
    if V.shape != (p, k):
        raise ValueError(f"init shape {tuple(V.shape)} != [p, k] = {(p, k)}")

    orth_val, orth_grad = orth_terms(orth)

    def energy_of(Vv):
        f = _fid(Vv, ops, c, trS)
        d = orth_val(Vv) if k > 1 else torch.zeros((), dtype=Vv.dtype, device=Vv.device)
        return (1.0 - w) * f + w * d, f, d

    def grad_of(Vv):
        g = (1.0 - w) * _grad_fid(Vv, ops, c)
        if k > 1 and w != 0.0:
            g = g + w * orth_grad(Vv)
        return g

    def _energy(Vv):
        return energy_of(Vv)[0]

    inv_scale_k = (1.0 / (1.0 - 1.0 / k)) if k > 1 else 0.0
    eye_k_orth = torch.eye(k, dtype=V.dtype, device=V.device) if (k > 1 and orth == "D") else None

    def _grad_and_energy(Vv):
        """Fused: fidelity, orthogonality, and both gradients share one data pass and one Gram V'V."""
        f, gf, B_gram = _fid_and_grad(Vv, ops, c, trS)
        if k > 1:
            if orth == "D":
                t_b = B_gram.diagonal(dim1=-2, dim2=-1).sum(-1)
                G_b = B_gram / t_b
                d_val = (G_b - eye_k_orth / k).pow(2).sum((-2, -1)) * inv_scale_k
                E = (1.0 - w) * f + w * d_val
                g = (1.0 - w) * gf
                if w != 0.0:
                    N2 = (G_b * G_b).sum((-2, -1))
                    g = g + (w * inv_scale_k * (4.0 / t_b)) * (Vv @ G_b - N2 * Vv)
                return E, g
            if orth == "Cg":
                t_b = B_gram.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-12)
                A_b = B_gram - torch.diag_embed(B_gram.diagonal(dim1=-2, dim2=-1))
                a2 = A_b.pow(2).sum((-2, -1))
                d_val = (a2 / (t_b * t_b)) * inv_scale_k
                E = (1.0 - w) * f + w * d_val
                g = (1.0 - w) * gf
                if w != 0.0:
                    g = g + (w * inv_scale_k * (4.0 / (t_b * t_b))) * (Vv @ A_b - (a2 / t_b) * Vv)
                return E, g
            E = (1.0 - w) * f + w * orth_val(Vv)
            g = (1.0 - w) * gf
            if w != 0.0:
                g = g + w * orth_grad(Vv)
            return E, g
        return (1.0 - w) * f, (1.0 - w) * gf

    trace = [] if keep_trace else None
    problem_spec = {
        "mode": "data",
        "S": ops.S,
        "X": ops.X,
        "c": float(c),
        "w": float(w),
        "orth": orth,
    }
    rep = minimise(V, _energy, _grad_and_energy, project_nonneg,
                   optimizer=optimizer, max_iter=max_iter, tol=tol, sigma=sigma,
                   verbose=verbose, trace=trace, caller="nsa_flow_data", w=w,
                   problem_spec=problem_spec)
    V = rep.Y
    iters, stop, gmap = rep.iters, rep.stop, rep.grad_map
    n_grad, n_energy = rep.n_grad, rep.n_energy
    seconds = rep.seconds

    if sparseness is not None and float(sparseness) > 0.0:
        from .project import simlr_sparseness
        import warnings
        Vs = simlr_sparseness(V, float(sparseness), nonneg=True, alg="hard",
                              only_if_denser=True)
        if not torch.equal(Vs, V):
            mask = (Vs != 0).to(V.dtype)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                rep_sp = minimise(
                    Vs, _energy, _grad_and_energy, project_nonneg,
                    optimizer=optimizer, max_iter=max_iter, tol=tol,
                    sigma=sigma, mask=mask, verbose=False, trace=None,
                    caller="nsa_flow_data (sparse-support)", w=w,
                    problem_spec=problem_spec)
            V = rep_sp.Y * mask
            iters += rep_sp.iters
            n_grad += rep_sp.n_grad
            n_energy += rep_sp.n_energy
            seconds += rep_sp.seconds
            stop, gmap = rep_sp.stop, rep_sp.grad_map

    E_final, F_final, D_final = energy_of(V)

    return make_result(
        NSAResult, Y=V, w=w, orth=orth, mode="data", optimizer=rep["optimizer"],
        energy=float(E_final), fidelity=float(F_final), defect=float(D_final),
        iters=iters, stop=stop, grad_map=gmap, tol=tol,
        seconds=seconds,
        energy_start=rep["energy_start"],
        grad_map_start=rep["grad_map_start"],
        target=None, matrix_free=bool(matrix_free), nonneg=True, align=False,
        n_grad=n_grad, n_energy=n_energy, scale_ratio=float("nan"),
        w_schedule=[float(w)], trace=trace,
    )
