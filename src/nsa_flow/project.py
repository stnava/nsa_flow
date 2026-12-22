"""Projections used by NSA-Flow.

The polar factor is computed with an explicit, numerically robust derivative.
Routing it through ``torch.linalg.svd`` and letting autograd differentiate the
factorisation fails exactly where the polar factor is best behaved: SVD backward
divides by ``sigma_i^2 - sigma_j^2``, which vanishes whenever two singular values
coincide -- as they do, for instance, at any orthogonal initialisation.  The
polar factor itself is smooth wherever ``Y`` has full column rank; its derivative
divides by ``h_i + h_j > 0`` instead, and so never degenerates.
"""
import math

import torch

from .linalg import jacobi_svd_small, safe_eigh

__all__ = ["project_nonneg", "project_scaled_stiefel", "polar_factor",
           "fractional_whiten", "simlr_sparseness", "_resolve_column_sign_gauge"]


def _resolve_simlr_n_keep(p, sparseness, k=None):
    """Resolve scalar or length-``k`` ``sparseness`` into ``None``, scalar ``int``, or ``List[Optional[int]]``.

    A scalar ``sparseness`` keeps NSA-Flow's existing scalar contract. A 1-D
    sequence of length ``k`` returns ``None`` when every column is unconstrained
    (``None``, ``<= 0``, or ``n_keep >= p``), collapses to a scalar ``int``
    when every active column shares the same target count, and otherwise
    returns a length-``k`` list with ``None`` on unconstrained columns.
    """
    if sparseness is None:
        return None
    is_seq = False
    if isinstance(sparseness, torch.Tensor):
        if sparseness.ndim > 1:
            raise ValueError(
                f"sparseness tensor must be 0-D or 1-D; got shape {tuple(sparseness.shape)}"
            )
        is_seq = (sparseness.ndim == 1)
    elif isinstance(sparseness, (list, tuple)):
        is_seq = True
    elif hasattr(sparseness, "__len__") and not isinstance(sparseness, (str, bytes)):
        if getattr(sparseness, "ndim", 1) > 1:
            raise ValueError("per-column sparseness must be 1-D")
        is_seq = (getattr(sparseness, "ndim", 1) == 1)

    if not is_seq:
        if isinstance(sparseness, torch.Tensor):
            sparseness = sparseness.item()
        elif hasattr(sparseness, "item") and getattr(sparseness, "ndim", 0) == 0:
            sparseness = sparseness.item()
        q = float(sparseness)
        if not math.isfinite(q) or q > 1.0:
            raise ValueError(f"sparseness must lie in (-inf, 1] or be None; got {sparseness!r}")
        if q <= 0.0:
            return None
        q = min(q, 0.999)
        if p <= 1:
            return p
        return max(1, int(round(p * (1.0 - q))))

    seq = sparseness.tolist() if isinstance(sparseness, torch.Tensor) else list(sparseness)
    if k is not None and len(seq) != k:
        raise ValueError(
            f"per-column sparseness length ({len(seq)}) must match k={k}"
        )
    if len(seq) == 0:
        return None

    nks = []
    for qv in seq:
        if qv is None:
            nks.append(None)
            continue
        qf = float(qv)
        if not math.isfinite(qf) or qf > 1.0:
            raise ValueError(f"sparseness must lie in (-inf, 1] or be None; got {qv!r}")
        if qf <= 0.0 or p <= 1:
            nks.append(None)
            continue
        nk = max(1, int(round(p * (1.0 - min(qf, 0.999)))))
        nks.append(None if nk >= p else nk)

    if all(nk is None for nk in nks):
        return None
    if all(nk is not None for nk in nks) and len(set(nks)) == 1:
        return nks[0]
    return nks


def project_nonneg(Y):
    """Euclidean projection onto ``{Y >= 0}``."""
    return Y.clamp_min(0.0)


def _resolve_sign_ties_2d(Yd, sign, tied):
    """Resolve 2-D sign-gauge ties against unambiguous positive row mass."""
    unambig_pos = (Yd[:, ~tied] * sign[~tied].unsqueeze(0)).clamp_min(0.0)
    row_mass = unambig_pos.pow(2).sum(dim=1)
    sign_out = sign.clone()
    for j in torch.nonzero(tied, as_tuple=False).flatten().tolist():
        c_pos = Yd[:, j].clamp_min(0.0)
        c_neg = (-Yd[:, j]).clamp_min(0.0)
        neg_ov, pos_ov = torch.stack([
            (c_neg.pow(2) * row_mass).sum(),
            (c_pos.pow(2) * row_mass).sum(),
        ]).tolist()
        if neg_ov < pos_ov:
            sign_out[j] = -1.0
            row_mass = row_mass + c_neg.pow(2)
        else:
            sign_out[j] = 1.0
            row_mass = row_mass + c_pos.pow(2)
    return sign_out


def _resolve_column_sign_gauge(Y):
    """Flip any column j whose negative-part L2 norm exceeds its positive-part L2 norm.

    Supports 2-D ``[p, k]`` and 3-D ``[B, p, k]`` tensors natively on-device.
    When positive and negative lobe norms tie within working precision (e.g. a
    Hadamard contrast column ``[+s, -s]``), resolves the tie against the row
    energy of unambiguous columns so tied columns orient onto distinct rows.
    """
    if Y.numel() == 0 or Y.ndim < 2:
        return Y
    if Y.ndim not in (2, 3):
        raise ValueError(
            f"_resolve_column_sign_gauge expects 2-D [p, k] or 3-D [B, p, k] input; got shape {tuple(Y.shape)}"
        )
    pos = torch.linalg.vector_norm(Y.clamp_min(0.0), dim=-2)
    neg = torch.linalg.vector_norm((-Y).clamp_min(0.0), dim=-2)
    sign = torch.where(neg > pos, -torch.ones_like(pos), torch.ones_like(pos))
    if Y.shape[-1] > 1:
        eps_rel = 16.0 * torch.finfo(Y.dtype).eps
        scale = pos + neg
        tied = (scale > 0) & ((pos - neg).abs() <= eps_rel * scale)
        has_tie = tied.any()
        if (has_tie.tolist() if Y.device.type != "cpu" else bool(has_tie)):
            Yd = Y.detach()
            if Y.ndim == 2:
                sign = _resolve_sign_ties_2d(Yd, sign, tied)
            else:
                sign = sign.clone()
                tied_b = tied.any(dim=-1)
                for b in torch.nonzero(tied_b, as_tuple=False).flatten().tolist():
                    sign[b] = _resolve_sign_ties_2d(Yd[b], sign[b], tied[b])
    return Y * sign.unsqueeze(-2)


def _simlr_sparseness_tie_break_2d(Y_2d, out_2d, tied_1d, mag_d_2d, vals_2d,
                                   tol_j_1d, n_keep, use_soft, eps_dtype):
    """Pass-2 joint overlap-minimising tie-breaker for a single 2-D ``[p, k]`` matrix."""
    p, k = Y_2d.shape
    cols_out = [None] * k
    pending = []
    tied_flags = tied_1d.tolist()
    is_vec = isinstance(n_keep, list)
    for j in range(k):
        if not tied_flags[j]:
            cols_out[j] = out_2d[:, j]
            continue
        nk_j = n_keep[j] if is_vec else n_keep
        thresh = vals_2d[nk_j, j]
        tol_j = tol_j_1d[j]
        mag_dj = mag_d_2d[:, j]
        if use_soft:
            strict_mask = torch.zeros(p, dtype=torch.bool, device=Y_2d.device)
            tie_mask = mag_dj >= thresh - tol_j
            pending.append((int(tie_mask.sum().tolist()), j, strict_mask, tie_mask))
        else:
            strict_mask = mag_dj > thresh + tol_j
            tie_mask = (~strict_mask) & (mag_dj >= thresh - tol_j)
            pending.append((int(tie_mask.sum().tolist()), j, strict_mask, tie_mask))

    if not pending:
        return out_2d

    tiny = torch.finfo(Y_2d.dtype).tiny
    row_load = torch.zeros(p, dtype=torch.int64, device=Y_2d.device)
    committed = []
    for j in range(k):
        if cols_out[j] is not None:
            cj = cols_out[j].detach()
            nz = cj != 0
            if nz.any().tolist():
                row_load = row_load + nz.to(torch.int64)
                committed.append(cj / torch.linalg.vector_norm(cj).clamp_min(tiny))
    for _, _, strict_mask, _ in pending:
        if strict_mask.any().tolist():
            row_load = row_load + strict_mask.to(torch.int64)

    pending.sort(key=lambda item: (item[0], item[1]))
    q_step = 64.0 * eps_dtype
    is_mps = (Y_2d.device.type == "mps")
    for _, j, strict_mask, tie_mask in pending:
        col = Y_2d[:, j]
        col_d = col.detach()
        nk_j = n_keep[j] if is_vec else n_keep
        need = nk_j - int(strict_mask.sum().tolist())
        tie_idx = torch.nonzero(tie_mask, as_tuple=False).flatten()
        chosen_mask = strict_mask.clone()
        cur_vec = torch.where(chosen_mask, col_d, torch.zeros_like(col_d))
        cur_norm_sq = cur_vec.pow(2).sum()
        U = torch.stack(committed, dim=1) if committed else None
        g = (U.transpose(0, 1) @ cur_vec) if U is not None else None
        avail = torch.ones(tie_idx.numel(), dtype=torch.bool, device=Y_2d.device)

        for _ in range(min(need, tie_idx.numel())):
            pos_avail = torch.nonzero(avail, as_tuple=False).flatten()
            cand_idx = tie_idx[pos_avail]
            y_c = col_d[cand_idx]
            if U is not None:
                denom = (cur_norm_sq + y_c.pow(2)).clamp_min(tiny)
                dots = g.unsqueeze(0) + y_c.unsqueeze(1) * U[cand_idx]
                overlap = dots.pow(2).sum(dim=1) / denom
                ov_scaled = (overlap.float() if is_mps else overlap.double()) / q_step
                ov_bucket = torch.round(ov_scaled)
                m1 = ov_bucket == ov_bucket.min()
            else:
                m1 = torch.ones(cand_idx.numel(), dtype=torch.bool, device=Y_2d.device)
            sub_pos = pos_avail[m1]
            rl_sub = row_load[tie_idx[sub_pos]]
            pick_slot_t = sub_pos[rl_sub == rl_sub.min()][0]
            pick_row_t = tie_idx[pick_slot_t]
            pick_slot, pick_row = torch.stack([pick_slot_t, pick_row_t]).tolist()
            avail[pick_slot] = False
            chosen_mask[pick_row] = True
            val_pick = col_d[pick_row]
            cur_vec[pick_row] = val_pick
            cur_norm_sq = cur_norm_sq + val_pick * val_pick
            row_load[pick_row] += 1
            if U is not None:
                g = g + val_pick * U[pick_row]

        out_j = torch.where(chosen_mask, col, torch.zeros_like(col))
        cols_out[j] = out_j
        out_d = out_j.detach()
        if (out_d.abs().max() > 0.0).tolist():
            committed.append(out_d / torch.linalg.vector_norm(out_d).clamp_min(tiny))

    return torch.stack(cols_out, dim=1)


def simlr_sparseness(Y, sparseness=None, nonneg=False, alg="soft", only_if_denser=False):
    r"""Column-wise quantile soft/hard thresholding (R ``ANTsR::simlr`` convention).

    Accepts 2-D ``[p, k]`` or 3-D batched ``[B, p, k]`` tensors natively on-device.
    ``sparseness`` may be ``None``, a scalar float, or a length-``k`` sequence
    giving a separate target ``n_keep_j = max(1, round(p * (1 - sparseness_j)))``
    (or ``None`` for no truncation) per column ``j``. Shrinks surviving entries by
    the ``(1 - sparseness_j)`` order-statistic threshold when ``alg == 'soft'``.

    When magnitudes tie at the ``n_keep``-th order-statistic boundary, breaks
    ties jointly across columns to minimise squared cosine overlap with already-
    committed columns (and row usage count), preserving column rank and
    orthogonality on Hadamard and standardised symmetric bases while leaving
    untied columns unchanged.

    When ``nonneg=True``, resolves the per-column sign gauge first (flipping any
    column whose negative-part L2 norm exceeds its positive-part L2 norm) before
    clamping at zero, so a predominantly negative or all-negative column is not
    zeroed out or inverted onto noise.

    When ``only_if_denser=True``, any column whose existing zero fraction is
    already ``>= sparseness`` is left untouched so a naturally sparser non-negative
    parts column is never degraded by redundant shrinkage.
    """
    if Y.ndim not in (2, 3):
        raise ValueError(
            f"simlr_sparseness expects 2-D [p, k] or 3-D [B, p, k] input; got shape {tuple(Y.shape)}"
        )
    if nonneg:
        Y = _resolve_column_sign_gauge(Y).clamp_min(0.0)
    if sparseness is None or Y.numel() == 0:
        return Y
    p, k = Y.shape[-2], Y.shape[-1]
    if p <= 1 or k == 0:
        _resolve_simlr_n_keep(p, sparseness, k=k)
        return Y
    n_keep = _resolve_simlr_n_keep(p, sparseness, k=k)
    if n_keep is None:
        return Y
    is_vec = isinstance(n_keep, list)
    if not is_vec and n_keep >= p:
        return Y

    eps_dtype = torch.finfo(Y.dtype).eps
    eps_tie_rel = 16.0 * eps_dtype
    use_soft = (str(alg).lower() != "hard")

    mag = Y.abs()
    mag_d = mag.detach()
    max_mag = mag_d.amax(dim=-2, keepdim=True)
    zero_col = max_mag <= 0.0

    tol_j = eps_tie_rel * max_mag
    vals, idx_sort = torch.sort(mag_d, dim=-2, descending=True)

    if not is_vec:
        if only_if_denser:
            clean_mask = mag_d > (1e-12 * max_mag)
            nnz = clean_mask.sum(dim=-2, keepdim=True)
            already_sparse = (~zero_col) & (nnz <= n_keep)
            clean_Y = torch.where(clean_mask, Y, torch.zeros_like(Y))
        else:
            already_sparse = torch.zeros_like(zero_col)
            clean_Y = None

        thresh = vals[..., n_keep:n_keep + 1, :]
        val_last_keep = vals[..., n_keep - 1:n_keep, :]

        if use_soft:
            val_top = vals[..., 0:1, :]
            shrunk = torch.sign(Y) * torch.clamp(mag - thresh, min=0.0)
            near_tie = (val_last_keep - thresh) <= tol_j
            shrunk_clean = torch.where(mag_d > thresh + tol_j, shrunk, torch.zeros_like(shrunk))
            untied_out = torch.where(near_tie, shrunk_clean, shrunk)
            tied_col = (~zero_col) & (~already_sparse) & ((val_top - thresh) <= tol_j)
        else:
            keep_mask = torch.zeros_like(mag_d, dtype=torch.bool)
            keep_mask.scatter_(-2, idx_sort[..., :n_keep, :], True)
            untied_out = torch.where(keep_mask, Y, torch.zeros_like(Y))
            tied_col = (~zero_col) & (~already_sparse) & (thresh > tol_j) & ((val_last_keep - thresh) <= tol_j)

        out = torch.where(already_sparse, clean_Y, untied_out) if only_if_denser else untied_out
        out = torch.where(zero_col, torch.zeros_like(Y), out)
    else:
        col_shape = (1, 1, k) if Y.ndim == 3 else (1, k)
        nk_list = [p if nk is None else int(nk) for nk in n_keep]
        nk_t = torch.tensor(nk_list, dtype=torch.int64, device=Y.device).reshape(col_shape)
        sparse_col = torch.tensor([nk is not None for nk in n_keep], dtype=torch.bool, device=Y.device).reshape(col_shape)
        thresh_idx = torch.tensor(
            [p - 1 if nk is None else int(nk) for nk in n_keep],
            dtype=torch.long, device=Y.device,
        ).reshape(col_shape)
        if Y.ndim == 3:
            thresh_idx = thresh_idx.expand(Y.shape[0], 1, k)
        last_idx = (thresh_idx - 1).clamp_min(0)
        thresh = vals.gather(-2, thresh_idx)
        val_last_keep = vals.gather(-2, last_idx)

        if only_if_denser:
            clean_mask = mag_d > (1e-12 * max_mag)
            nnz = clean_mask.sum(dim=-2, keepdim=True)
            already_sparse = (~zero_col) & sparse_col & (nnz <= nk_t)
            clean_Y = torch.where(clean_mask, Y, torch.zeros_like(Y))
        else:
            already_sparse = torch.zeros_like(zero_col)
            clean_Y = None

        if use_soft:
            val_top = vals[..., 0:1, :]
            shrunk = torch.sign(Y) * torch.clamp(mag - thresh, min=0.0)
            near_tie = (val_last_keep - thresh) <= tol_j
            shrunk_clean = torch.where(mag_d > thresh + tol_j, shrunk, torch.zeros_like(shrunk))
            untied_out = torch.where(near_tie, shrunk_clean, shrunk)
            tied_col = (~zero_col) & sparse_col & (~already_sparse) & ((val_top - thresh) <= tol_j)
        else:
            row_shape = (1, p, 1) if Y.ndim == 3 else (p, 1)
            keep_ranks = torch.arange(p, dtype=torch.int64, device=Y.device).reshape(row_shape) < nk_t
            if Y.ndim == 3:
                keep_ranks = keep_ranks.expand(Y.shape[0], p, k)
            keep_mask = torch.zeros_like(mag_d, dtype=torch.bool)
            keep_mask.scatter_(-2, idx_sort, keep_ranks)
            untied_out = torch.where(keep_mask, Y, torch.zeros_like(Y))
            tied_col = (~zero_col) & sparse_col & (~already_sparse) & (thresh > tol_j) & ((val_last_keep - thresh) <= tol_j)

        sparse_out = torch.where(already_sparse, clean_Y, untied_out) if only_if_denser else untied_out
        sparse_out = torch.where(zero_col, torch.zeros_like(Y), sparse_out)
        out = torch.where(sparse_col, sparse_out, Y)

    has_tie = tied_col.any()
    if not (has_tie.tolist() if Y.device.type != "cpu" else bool(has_tie)):
        return out

    if Y.ndim == 2:
        return _simlr_sparseness_tie_break_2d(
            Y, out, tied_col.squeeze(0), mag_d, vals, tol_j.squeeze(0),
            n_keep, use_soft, eps_dtype,
        )

    tied_b = tied_col.squeeze(-2).any(dim=-1)
    out_slices = list(out.unbind(0))
    for b in torch.nonzero(tied_b, as_tuple=False).flatten().tolist():
        out_slices[b] = _simlr_sparseness_tie_break_2d(
            Y[b], out[b], tied_col[b, 0], mag_d[b], vals[b], tol_j[b, 0],
            n_keep, use_soft, eps_dtype,
        )
    return torch.stack(out_slices, dim=0)


class _PolarFactor(torch.autograd.Function):
    r"""``U`` in the polar decomposition ``Y = U H``, ``U'U = I``, ``H = (Y'Y)^{1/2}``.

    Forward: eigendecompose ``S = Y'Y = Q diag(lambda) Q'`` and set
    ``U = Y Q diag(lambda^{-1/2}) Q'``.

    Backward: differentiating ``Y = U H`` gives
    ``dU = U Omega + (I - U U') dY H^{-1}`` with ``Omega`` skew solving the
    Sylvester equation ``Omega H + H Omega = U' dY - dY' U``.  Taking adjoints,

        Ybar = 2 U Psi + (I - U U') Ubar H^{-1},
        Psi H + H Psi = skew(U' Ubar),

    which in the eigenbasis of ``H`` is ``Psi_ij = R_ij / (h_i + h_j)`` with
    ``h_i = sqrt(lambda_i) > 0``.  The denominator is a *sum* of singular values,
    so repeated singular values are harmless.
    """

    @staticmethod
    def forward(ctx, Y, eps):
        S = Y.transpose(-2, -1) @ Y
        lam, Q = safe_eigh(S)
        eps_eff = max(float(eps), float(torch.finfo(Y.dtype).tiny))
        lam = lam.clamp_min(eps_eff)
        h = lam.sqrt()
        inv_h = h.reciprocal()
        H_inv = (Q * inv_h.unsqueeze(-2)) @ Q.transpose(-2, -1)
        U = Y @ H_inv
        ctx.save_for_backward(U, Q, h)
        return U

    @staticmethod
    def backward(ctx, U_bar):
        U, Q, h = ctx.saved_tensors
        B = U.transpose(-2, -1) @ U_bar
        R = 0.5 * (B - B.transpose(-2, -1))                     # skew part
        R_t = Q.transpose(-2, -1) @ R @ Q                       # eigenbasis of H
        denom = h.unsqueeze(-1) + h.unsqueeze(-2)               # h_i + h_j > 0
        Psi = Q @ (R_t / denom) @ Q.transpose(-2, -1)
        H_inv = (Q * h.reciprocal().unsqueeze(-2)) @ Q.transpose(-2, -1)
        tangential = U_bar - U @ (U.transpose(-2, -1) @ U_bar)   # (I - UU') Ubar
        return 2.0 * (U @ Psi) + tangential @ H_inv, None


def _polar_cholesky_halley_no_grad(Y):
    r"""Zero-sync on-device Cholesky-Halley / QDWH polar factor for inference on MPS.

    Since ``I + c X'X >= I_k`` is strictly symmetric positive definite for every
    ``X`` (including rank-deficient or zero-column inputs), Cholesky factorisation
    never degenerates, leaves zero columns at zero, avoids squaring ``cond(Y)`` in
    ``(Y'Y)^{-1/2}``, and executes in 6 batched ``k x k`` solves + matmuls with
    zero D2H scalar syncs.
    """
    batch_shape = Y.shape[:-2]
    k = Y.shape[-1]
    if k == 0 or Y.numel() == 0:
        return Y.clone()
    tiny = float(torch.finfo(Y.dtype).tiny)
    alpha = Y.flatten(-2).norm(dim=-1, keepdim=True).clamp_min(tiny).unsqueeze(-1)
    X = Y / alpha
    eye = torch.eye(k, dtype=Y.dtype, device=Y.device)
    if batch_shape:
        eye = eye.expand(*batch_shape, k, k)
    l = 5e-3
    for _ in range(6):
        G = X.transpose(-2, -1) @ X
        if l > 0.99:
            X = X @ (1.5 * eye - 0.5 * G)
        else:
            l2 = l * l
            dd = (4.0 * (1.0 - l2) / (l2 * l2)) ** (1.0 / 3.0)
            sqd = (1.0 + dd) ** 0.5
            a = sqd + 0.5 * (8.0 - 4.0 * dd + 8.0 * (2.0 - l2) / (l2 * sqd)) ** 0.5
            b = (a - 1.0) ** 2 / 4.0
            c = a + b - 1.0
            L = torch.linalg.cholesky(eye + c * G)
            G_inv = torch.cholesky_solve(eye, L)
            X = X @ ((b / c) * eye + (a - b / c) * G_inv)
            l = l * (a + b * l2) / (1.0 + c * l2)
    return X


def polar_factor(Y, eps=1e-30):
    """Orthonormal polar factor of ``Y`` (columns orthonormal), safely differentiable.

    Requires ``Y`` to have full column rank; ``eps`` floors the Gram eigenvalues
    so that a numerically rank-deficient input degrades gracefully rather than
    producing ``inf``.  On MPS when gradients are not required, uses the 6-step
    Cholesky-Halley iteration (5-13x faster than Jacobi ``eigh`` with zero D2H syncs).
    Half/bfloat16 inputs promote to float32 internally so cuSOLVER/Cholesky never
    fail or overflow in ``Y'Y``.
    """
    orig_dtype = Y.dtype
    if orig_dtype in (torch.float16, torch.bfloat16):
        Y_work = Y.float()
    else:
        Y_work = Y
    if (Y_work.device.type == "mps"
            and not (torch.is_grad_enabled() and Y_work.requires_grad)
            and Y_work.shape[-1] > 1):
        out = _polar_cholesky_halley_no_grad(Y_work)
    else:
        out = _PolarFactor.apply(Y_work, eps)
    return out.to(orig_dtype) if out.dtype != orig_dtype else out


def _small_svd_on_device(R):
    """Exact ``(U, s, Vh)`` of a small ``[..., m, k]`` (``m >= k``) matrix without host fallback."""
    if R.device.type == "mps":
        return jacobi_svd_small(R)
    try:
        return torch.linalg.svd(R, full_matrices=False)
    except (NotImplementedError, RuntimeError):
        return jacobi_svd_small(R)


def _factor_fractional_whiten(Z, rtol):
    """Adaptive ``k x k`` Gram ``eigh`` vs ``QR + k x k SVD`` factorisation.

    Switching rule:
    - When ``n > 2 * k``, form ``S = Z'Z`` (``[..., k, k]``) and ``lam, V = safe_eigh(S)``.
      If every batch element has ``lam_max > 0`` and ``lam_min >= cond_gate * lam_max``
      (``cond_gate = 1e-6`` in float64, i.e. ``cond(Z) <= 1e3``; ``cond_gate = 1e-2`` in
      float32, i.e. ``cond(Z) <= 10``), squaring ``Z'Z`` loses at most ``~3e-12`` in
      float64 (``~1e-6`` in float32) and every singular value is well above ``rtol``,
      so ``gram_eigh`` is exact and avoids touching ``n x k`` factorisations.
    - Otherwise (high condition number up to ``1e6+``, rank deficiency / dead columns,
      or ``n <= 2 * k``), reduce ``Z = Q R`` via ``torch.linalg.qr`` (when ``n > k``)
      and take the ``k x k`` SVD of ``R`` on-device so ``cond(Z)`` is never squared
      and singular values down to ``1e-12 * sigma_max`` are resolved directly.
    """
    n, k = Z.shape[-2], Z.shape[-1]
    dtype, device = Z.dtype, Z.device
    cond_gate = 0.9999 * 1e-6 if dtype == torch.float64 else 0.999 * 1e-2
    rtol_gate = max(cond_gate, (rtol * rtol) * 16.0)

    if n > 2 * k:
        S = Z.transpose(-2, -1) @ Z
        lam_asc, V_asc = safe_eigh(S)
        lam = lam_asc.flip(-1)
        V = V_asc.flip(-1)
        lam_max = lam[..., :1]
        lam_min = lam[..., -1:]
        ok_gram = (lam_max > 0.0) & (lam_min >= rtol_gate * lam_max)
        all_ok = bool(ok_gram.all().tolist()) if device.type != "cpu" else bool(ok_gram.all())
        if all_ok:
            sig = lam.clamp_min(0.0).sqrt()
            live = torch.ones_like(sig, dtype=torch.bool)
            return None, sig, V, live, "gram_eigh"

    # Unsquared QR + small SVD route
    if n > k:
        Q, R = torch.linalg.qr(Z, mode="reduced")
        Ur, sig, Vh = _small_svd_on_device(R)
        U = Q @ Ur
        V = Vh.transpose(-2, -1)
    elif n == k:
        U, sig, Vh = _small_svd_on_device(Z)
        V = Vh.transpose(-2, -1)
    else:
        # Wide input (n < k): transpose so m = k > n, take QR + n x n SVD, pad dead k - n modes
        Zt = Z.transpose(-2, -1)  # [..., k, n]
        Q_v, R_t = torch.linalg.qr(Zt, mode="reduced")  # Q_v: [..., k, n], R_t: [..., n, n]
        Vr, sig_n, Uh_n = _small_svd_on_device(R_t)
        U_n = Uh_n.transpose(-2, -1)                     # [..., n, n]
        V_n = Q_v @ Vr                                   # [..., k, n]
        batch_shape = Z.shape[:-2]
        pad = k - n
        sig = torch.cat([sig_n, torch.zeros((*batch_shape, pad), dtype=dtype, device=device)], dim=-1)
        U = torch.cat([U_n, torch.zeros((*batch_shape, n, pad), dtype=dtype, device=device)], dim=-1)
        # Complete V to k x k with zeros on dead columns (zeroed by live mask)
        V = torch.cat([V_n, torch.zeros((*batch_shape, k, pad), dtype=dtype, device=device)], dim=-1)

    sig_max = sig[..., :1]
    live = (sig_max > 0.0) & (sig > rtol * sig_max)
    return U, sig, V, live, "qr_svd"


class _FractionalWhitenFn(torch.autograd.Function):
    """Autograd operator for :func:`fractional_whiten` with Daleckii-Krein backward."""

    @staticmethod
    def forward(ctx, Z, wf, scale_mode, rtol, info_sink):
        U, sig, V, live, route = _factor_fractional_whiten(Z, rtol)
        Vh = V.transpose(-2, -1)
        tiny = float(torch.finfo(Z.dtype).tiny)
        live_f = live.to(Z.dtype)
        n_live = live_f.sum(dim=-1, keepdim=True)
        n_live_safe = n_live.clamp_min(1.0)
        bar_lam = ((sig * live_f).pow(2).sum(dim=-1, keepdim=True) / n_live_safe).clamp_min(tiny)
        bar_sig = bar_lam.sqrt()
        safe_sig = torch.where(live, sig.clamp_min(tiny), torch.ones_like(sig))
        p_exp = 1.0 - wf

        if scale_mode == "raw":
            f_val = torch.where(live, safe_sig.pow(p_exp), torch.zeros_like(sig))
        else:
            f_polar = torch.where(live, (safe_sig / bar_sig).pow(p_exp), torch.zeros_like(sig))
            f_val = (bar_sig * f_polar) if scale_mode == "preserve" else f_polar

        if route == "gram_eigh":
            # Full-rank well-conditioned fast path: Y = Z @ (V diag(f_val / sig) V')
            phi = f_val / safe_sig
            M = (V * phi.unsqueeze(-2)) @ Vh
            Y = Z @ M
        else:
            Y = (U * f_val.unsqueeze(-2)) @ Vh

        if info_sink is not None:
            info_sink["singular_values"] = sig.detach()
            info_sink["live_directions"] = live.detach()
            info_sink["route"] = route

        ctx.wf = wf
        ctx.scale_mode = scale_mode
        ctx.route = route
        if route == "gram_eigh":
            ctx.save_for_backward(Z, sig, V, live, bar_sig, f_val)
        else:
            ctx.save_for_backward(U, sig, V, live, bar_sig, f_val)
        return Y

    @staticmethod
    def backward(ctx, Y_bar):
        wf = ctx.wf
        p_exp = 1.0 - wf
        scale_mode = ctx.scale_mode
        saved = ctx.saved_tensors
        sig, V, live, bar_sig, f_val = saved[1], saved[2], saved[3], saved[4], saved[5]
        Vh = V.transpose(-2, -1)
        tiny = float(torch.finfo(Y_bar.dtype).tiny)
        safe_sig = torch.where(live, sig.clamp_min(tiny), torch.ones_like(sig))
        if ctx.route == "gram_eigh":
            Z = saved[0]
            U = (Z @ V) / safe_sig.unsqueeze(-2)
        else:
            U = saved[0]

        live_f = live.to(Y_bar.dtype)
        n_live_safe = live_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        f_over_sig = torch.where(live, f_val / safe_sig, torch.zeros_like(sig))

        G = U.transpose(-2, -1) @ Y_bar @ V
        G_sym = 0.5 * (G + G.transpose(-2, -1))
        G_skew = 0.5 * (G - G.transpose(-2, -1))

        si = safe_sig.unsqueeze(-1)
        sj = safe_sig.unsqueeze(-2)
        fi = f_val.unsqueeze(-1)
        fj = f_val.unsqueeze(-2)
        both_live = live.unsqueeze(-1) & live.unsqueeze(-2)

        # Midpoint Taylor expansion for |s_i - s_j| <= 1e-4 * mu avoids 0/0 cancellation
        # with O((delta / mu)^4) <= 1e-16 truncation error at near-equal and equal singular values.
        mu = 0.5 * (si + sj)
        delta = si - sj
        close = delta.abs() <= 1e-4 * mu
        safe_delta = torch.where(close, torch.ones_like(delta), delta)
        if scale_mode == "raw":
            scale_fac = torch.ones_like(bar_sig).unsqueeze(-1)
        elif scale_mode == "preserve":
            scale_fac = (bar_sig ** wf).unsqueeze(-1)
        else:
            scale_fac = (bar_sig ** (wf - 1.0)).unsqueeze(-1)
        h1_mu = scale_fac * p_exp * mu.pow(p_exp - 1.0)
        h3_mu = scale_fac * (p_exp * (p_exp - 1.0) * (p_exp - 2.0)) * mu.pow(p_exp - 3.0)
        d_plus = torch.where(close, h1_mu + (delta * delta / 24.0) * h3_mu, (fi - fj) / safe_delta)

        d_plus = torch.where(both_live, d_plus, torch.zeros_like(d_plus))
        d_plus = torch.where(live.unsqueeze(-1) & (~live.unsqueeze(-2)), f_over_sig.unsqueeze(-1), d_plus)
        d_plus = torch.where((~live.unsqueeze(-1)) & live.unsqueeze(-2), f_over_sig.unsqueeze(-2), d_plus)

        denom_sum = (si * live_f.unsqueeze(-1) + sj * live_f.unsqueeze(-2)).clamp_min(tiny)
        d_minus = torch.where(live.unsqueeze(-1) | live.unsqueeze(-2), (fi + fj) / denom_sum, torch.zeros_like(fi))

        G_tilde = G_sym * d_plus + G_skew * d_minus

        if scale_mode != "raw":
            c0 = wf if scale_mode == "preserve" else (wf - 1.0)
            if c0 != 0.0:
                diag_G = torch.diagonal(G, dim1=-2, dim2=-1)
                dot_gf = (diag_G * f_val * live_f).sum(dim=-1, keepdim=True)
                gauge_diag = (c0 * dot_gf / (n_live_safe * bar_sig * bar_sig)) * (sig * live_f)
                G_tilde = G_tilde + torch.diag_embed(gauge_diag)

        tangential = Y_bar - U @ (U.transpose(-2, -1) @ Y_bar)
        Z_bar = (U @ G_tilde @ Vh) + tangential @ ((V * f_over_sig.unsqueeze(-2)) @ Vh)
        return Z_bar, None, None, None, None


def fractional_whiten(Z, w=0.5, *, scale="preserve", rtol=None,
                      allow_infeasible=False, return_info=False):
    r"""Fractional (power) whitening ``U diag(f(sigma)) V'`` for unconstrained consensus relaxation.

    Maps the live singular values ``sigma_i > rtol * sigma_max`` of ``Z`` to a
    power ``1 - w`` while zeroing dropped nullspace directions and preserving
    both singular frames ``(U, V)``.

    Why this differs from :func:`nsa_flow.retract_anchored`
    -------------------------------------------------------
    On an unconstrained consensus score matrix ``Z`` there is no orthant or
    support constraint breaking rotational symmetry, so relaxing toward the
    Stiefel manifold acts purely on the singular values and admits a closed
    form in one factorisation.  On non-negative or sparse loadings the orthant
    ``Y >= 0`` breaks rotational symmetry (clamping after a polar step destroys
    orthogonality), so an iterative constrained solver (:func:`retract_anchored`)
    is required there.  The two parameterisations produce nearly aligned columns
    on unconstrained matrices but are not identical dials in ``w``.

    Invariances (on live directions, ``r = n_live``)
    ------------------------------------------------
    * **Bi-orthogonal equivariance:** ``f(P Z R, w) = P f(Z, w) R`` for orthogonal ``P, R``.
    * **Condition-number contraction:** ``cond(f(Z, w)) = cond(Z)^{1 - w}``.
    * **Column-space preservation:** ``col(f(Z, w)) = col(Z_live) <= col(Z)``.
    * **Scale behaviour** (selected by ``scale``, with ``bar_sigma = sqrt(mean_{live} sigma_i^2)``):

      - ``scale="preserve"`` *(default)*: ``f_i = bar_sigma^w * sigma_i^{1-w}``, i.e.
        ``Z (Z'Z / bar_sigma^2)^{-w/2}`` on full-rank inputs.  1-homogeneous
        scale-equivariant (``f(c Z, w) = c f(Z, w)`` for ``c > 0``); ``w = 0``
        returns ``Z_live``; ``w = 1`` returns ``bar_sigma * polar_factor(Z_live)``.
      - ``scale="polar"``: ``f_i = (sigma_i / bar_sigma)^{1-w}``.  0-homogeneous
        scale-invariant (``f(c Z, w) = f(Z, w)``); ``w = 1`` returns the exact
        orthonormal ``polar_factor(Z_live)`` (``U_live V_live'``) at every input
        scale; ``w = 0`` returns the normalised input ``Z_live / bar_sigma``.
      - ``scale="raw"``: ``f_i = sigma_i^{1-w}`` (``U_live Sigma_live^{1-w} V_live'``).

    Factorisation rule
    ------------------
    When ``n > 2 k`` and ``Z`` is full rank with ``cond(Z) <= 1e3`` in float64
    (``cond(Z) <= 10`` in float32), uses one ``k x k`` symmetric eigendecomposition
    of ``Z'Z`` (``route="gram_eigh"``).  When ``cond(Z)`` is larger (tested up to
    ``1e6``) or any singular value is near/below ``rtol``, switches automatically
    to ``QR`` followed by a ``k x k`` on-device SVD (``route="qr_svd"``) so
    ``cond(Z)`` is never squared.  Differentiable at full rank via the exact
    Daleckii-Krein divided-difference adjoint (with midpoint Taylor limit at
    nearly equal and equal singular values).

    Parameters
    ----------
    Z : Tensor ``[..., n, k]``
        2-D ``[n, k]`` or batched ``[..., n, k]`` floating-point tensor.
    w : float in ``[0, 1]``, default ``0.5``
        Whitening exponent (``1 - w`` is the singular-value power).
    scale : {"preserve", "polar", "raw"}, default "preserve"
        Scale convention (see above).
    rtol : float, optional
        Relative singular-value cutoff ``sigma_i <= rtol * sigma_max`` for dead
        directions (default ``1e-12`` in float64, ``max(1e-6, 16 * eps)`` in float32).
    allow_infeasible : bool, default False
        When ``True``, non-finite or all-zero batch items return zeros with
        ``info["feasible"] = False`` instead of raising ``ValueError``.
    return_info : bool, default False
        When ``True``, returns ``(Y, info)`` where ``info`` contains
        ``live_directions`` (``BoolTensor[..., k]``), ``dropped_directions``
        (``BoolTensor[..., k]``), ``n_live``, ``n_dropped``, ``singular_values``,
        ``feasible``, and ``route``.
    """
    if not isinstance(Z, torch.Tensor) or not torch.is_floating_point(Z):
        Z = torch.as_tensor(Z)
        if not torch.is_floating_point(Z):
            Z = Z.double()
    if Z.ndim < 2:
        raise ValueError(f"fractional_whiten expects at least 2-D [..., n, k] input; got shape {tuple(Z.shape)}")
    wf = float(w)
    if not (math.isfinite(wf) and 0.0 <= wf <= 1.0):
        raise ValueError(f"w must lie in [0, 1]; got {w!r}")
    if scale not in ("preserve", "polar", "raw"):
        raise ValueError(f"scale must be 'preserve', 'polar', or 'raw'; got {scale!r}")

    orig_dtype = Z.dtype
    work_dtype = torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype

    if rtol is None:
        rtol_f = 1e-12 if work_dtype == torch.float64 else max(1e-6, 16.0 * float(torch.finfo(orig_dtype).eps))
    else:
        rtol_f = float(rtol)
        if not (math.isfinite(rtol_f) and rtol_f >= 0.0):
            raise ValueError(f"rtol must be finite and >= 0; got {rtol!r}")

    n, k = Z.shape[-2], Z.shape[-1]
    batch_shape = Z.shape[:-2]
    if Z.numel() == 0 or n == 0 or k == 0:
        Y_empty = Z.clone()
        if not return_info:
            return Y_empty
        empty_b = torch.zeros((*batch_shape, k), dtype=torch.bool, device=Z.device)
        empty_s = torch.zeros((*batch_shape, k), dtype=Z.dtype, device=Z.device)
        feas_e = torch.zeros(batch_shape, dtype=torch.bool, device=Z.device)
        return Y_empty, {
            "live_directions": empty_b,
            "dropped_directions": ~empty_b,
            "n_live": empty_b.sum(dim=-1),
            "n_dropped": (~empty_b).sum(dim=-1),
            "singular_values": empty_s,
            "feasible": feas_e,
            "route": "empty",
        }

    fin_lane = torch.isfinite(Z).all(dim=(-2, -1))
    if not allow_infeasible:
        all_fin = bool(fin_lane.all().tolist()) if Z.device.type != "cpu" else bool(fin_lane.all())
        if not all_fin:
            raise ValueError("fractional_whiten: input contains non-finite values")
        Z_work = Z if orig_dtype == work_dtype else Z.to(work_dtype)
    else:
        Z_clean = torch.where(fin_lane.unsqueeze(-1).unsqueeze(-1), Z, torch.zeros_like(Z))
        Z_work = Z_clean if orig_dtype == work_dtype else Z_clean.to(work_dtype)

    sink = {} if (return_info or allow_infeasible) else None
    Y_work = _FractionalWhitenFn.apply(Z_work, wf, scale, rtol_f, sink)
    Y = Y_work.to(orig_dtype) if Y_work.dtype != orig_dtype else Y_work

    if allow_infeasible:
        live_dirs = sink["live_directions"] & fin_lane.unsqueeze(-1)
        feas = fin_lane & live_dirs.any(dim=-1)
        Y = torch.where(feas.unsqueeze(-1).unsqueeze(-1), Y, torch.zeros_like(Y))
    elif return_info:
        live_dirs = sink["live_directions"]
        feas = fin_lane & live_dirs.any(dim=-1)

    if not return_info:
        return Y

    sigs_raw = sink["singular_values"].to(orig_dtype)
    sigs = torch.where(fin_lane.unsqueeze(-1), sigs_raw, torch.zeros_like(sigs_raw))
    dropped = ~live_dirs
    return Y, {
        "live_directions": live_dirs,
        "dropped_directions": dropped,
        "n_live": live_dirs.sum(dim=-1),
        "n_dropped": dropped.sum(dim=-1),
        "singular_values": sigs,
        "feasible": feas,
        "route": sink["route"],
    }


def project_scaled_stiefel(Y, eps=1e-30):
    r"""Euclidean projection onto ``R_{>0} * St(p, k)`` -- the zero set of ``D``.

    ``argmin_{c > 0, Q'Q = I} ||Y - cQ||_F^2`` is attained at ``Q = U`` (the polar
    factor) and ``c = (sum_i sigma_i) / k = <U, Y> / k``, giving

        P(Y) = (<U, Y> / k) U .

    This is *not* ``(||Y||_F / sqrt(k)) U``: rescaling the polar factor to
    preserve the Frobenius norm is a different, non-optimal map.
    """
    k = Y.shape[-1]
    if k <= 1:
        return Y
    U = polar_factor(Y, eps=eps)
    c = (U * Y).sum((-2, -1)) / k
    return c.reshape(*c.shape, 1, 1) * U
