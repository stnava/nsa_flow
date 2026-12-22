"""Tests for v3.12.0 fractional_whiten and cross-device CPU/MPS/CUDA speedups.

Verifies every specification item for fractional whitening and retraction acceleration:
1. Exact ends: w=1 matches polar_factor to <1e-10 (up to cond(Z)=1e6); w->0 returns
   Z (scale='preserve'/'raw') or Z / bar_sigma (scale='polar').
2. Invariances: bi-orthogonal equivariance f(P Z R) = P f(Z) R, scale equivariance
   f(c Z) = c f(Z) (scale='preserve') / scale invariance (scale='polar'), column-space
   preservation col(f(Z)) <= col(Z), and exact condition-number law cond(f(Z)) = cond(Z)^(1-w).
3. Rank deficiency: dead columns, sub-threshold singular values (<= 1e-12 * sigma_max),
   and narrow views (n < k) keep nullspace out of signal columns and report dropped
   directions in info['dropped_directions'] / info['live_directions'].
4. Stable Daleckii-Krein backward: gradcheck at well-separated, nearly equal (gap 1e-8),
   and exact repeated singular values across both 'gram_eigh' and 'qr_svd' routes.
5. Adaptive k x k Gram eigh vs QR + k x k SVD route selection up to cond(Z) = 1e6.
6. Batched [B, n, k] execution with per-item live_directions and allow_infeasible=True.
7. float64 and float32 accuracy on CPU and MPS (with zero CPU fallback on MPS).
8. Torch layers (NSAFlowLinear, NSAFlowConv2d, NSAFlowLayer) MPS execution & warm-start,
   batched GPU SPG D2H sync reduction, and C++ vector-sparseness / BLAS k > 8 parity.
"""
from unittest.mock import patch
import math
import pytest
import torch

import nsa_flow
from nsa_flow import (
    NSAFlowConv2d,
    NSAFlowLayer,
    NSAFlowLinear,
    fractional_whiten,
    offdiag_rms,
    polar_factor,
    retract_anchored,
    stiefel_defect,
)
from nsa_flow.reconstruct import nsa_flow_data
from nsa_flow.signed import nsa_flow_signed


F64 = torch.float64
F32 = torch.float32
HAS_MPS = bool(torch.backends.mps.is_available())
DEVICES = [torch.device("cpu")] + ([torch.device("mps")] if HAS_MPS else [])


class DeviceSyncCounter:
    """Count accelerator-to-host syncs (.tolist, .item, __float__, __bool__, __int__, .cpu)."""

    def __init__(self):
        self.calls = []

    def __enter__(self):
        self._orig_tolist = torch.Tensor.tolist
        self._orig_item = torch.Tensor.item
        self._orig_float = torch.Tensor.__float__
        self._orig_bool = torch.Tensor.__bool__
        self._orig_int = torch.Tensor.__int__
        self._orig_cpu = torch.Tensor.cpu
        calls = self.calls

        def wrap(name, orig):
            def fn(t, *a, **kw):
                if t.device.type != "cpu":
                    calls.append((name, t.device.type))
                return orig(t, *a, **kw)
            return fn

        torch.Tensor.tolist = wrap("tolist", self._orig_tolist)
        torch.Tensor.item = wrap("item", self._orig_item)
        torch.Tensor.__float__ = wrap("float", self._orig_float)
        torch.Tensor.__bool__ = wrap("bool", self._orig_bool)
        torch.Tensor.__int__ = wrap("int", self._orig_int)
        torch.Tensor.cpu = wrap("cpu", self._orig_cpu)
        return self

    def __exit__(self, *args):
        torch.Tensor.tolist = self._orig_tolist
        torch.Tensor.item = self._orig_item
        torch.Tensor.__float__ = self._orig_float
        torch.Tensor.__bool__ = self._orig_bool
        torch.Tensor.__int__ = self._orig_int
        torch.Tensor.cpu = self._orig_cpu


# =============================================================================
# 1. Exact Ends & Invariances of fractional_whiten
# =============================================================================

@pytest.mark.parametrize("shape", [(40, 5), (4, 30, 4), (2, 3, 25, 3)])
@pytest.mark.parametrize("scale", ["preserve", "polar", "raw"])
def test_fractional_whiten_exact_ends_2d_and_batched(shape, scale):
    gen = torch.Generator().manual_seed(17 + len(shape))
    Z = torch.randn(*shape, generator=gen, dtype=F64)
    k = shape[-1]
    Z = Z @ (torch.eye(k, dtype=F64) + 0.4 * torch.ones(k, k, dtype=F64))

    Y0 = fractional_whiten(Z, w=0.0, scale=scale)
    Y1 = fractional_whiten(Z, w=1.0, scale=scale)
    P_ref = polar_factor(Z)
    bar_sig = (Z.pow(2).sum(dim=(-2, -1), keepdim=True) / float(k)).sqrt()

    if scale in ("preserve", "raw"):
        assert torch.allclose(Y0, Z, atol=1e-13, rtol=1e-13)
    else:
        assert torch.allclose(Y0, Z / bar_sig, atol=1e-13, rtol=1e-13)

    if scale in ("polar", "raw"):
        assert torch.allclose(Y1, P_ref, atol=1e-12, rtol=1e-12)
    else:
        assert torch.allclose(Y1, bar_sig * P_ref, atol=1e-12, rtol=1e-12)
    assert float(stiefel_defect(Y1).max()) < 1e-24


def test_fractional_whiten_invariances_biorthogonal_scale_colspace_and_cond():
    gen = torch.Generator().manual_seed(99)
    n, k = 60, 5
    U0, _ = torch.linalg.qr(torch.randn(n, k, generator=gen, dtype=F64))
    V0, _ = torch.linalg.qr(torch.randn(k, k, generator=gen, dtype=F64))
    s0 = torch.tensor([12.0, 5.0, 2.4, 0.9, 0.3], dtype=F64)  # cond = 40
    Z = (U0 * s0) @ V0.T

    # Left P in O(n) and right R in O(k): f(P Z R) == P f(Z) R
    P, _ = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=F64))
    R, _ = torch.linalg.qr(torch.randn(k, k, generator=gen, dtype=F64))
    for scale in ("preserve", "polar", "raw"):
        Yw = fractional_whiten(Z, w=0.65, scale=scale)
        Y_rot = fractional_whiten(P @ Z @ R, w=0.65, scale=scale)
        assert torch.allclose(Y_rot, P @ Yw @ R, atol=1e-12, rtol=1e-12)

        # Column-space preservation: ||(I - U0 U0') Yw||_F == 0
        resid = Yw - U0 @ (U0.T @ Yw)
        assert float(resid.norm()) < 1e-13 * float(Yw.norm())

    # Scale equivariance (preserve) and scale invariance (polar) across 20 orders of magnitude
    Y_pres = fractional_whiten(Z, w=0.6, scale="preserve")
    Y_pol = fractional_whiten(Z, w=0.6, scale="polar")
    for c in [1e-10, 2.0 ** -16, 0.37, 2.0 ** 16, 1e10]:
        assert torch.allclose(fractional_whiten(c * Z, w=0.6, scale="preserve") / c, Y_pres, rtol=1e-12, atol=1e-12)
        assert torch.allclose(fractional_whiten(c * Z, w=0.6, scale="polar"), Y_pol, rtol=1e-12, atol=1e-12)

    # Exact condition-number law: cond(f(Z, w)) == cond(Z)^(1 - w)
    cond_Z = float(torch.linalg.cond(Z))
    for w in [0.0, 0.2, 0.5, 0.75, 1.0]:
        for scale in ("preserve", "polar", "raw"):
            Yw = fractional_whiten(Z, w=w, scale=scale)
            assert math.isclose(float(torch.linalg.cond(Yw)), cond_Z ** (1.0 - w), rel_tol=1e-11)


# =============================================================================
# 2. Conditioning up to 1e6 (Gram eigh vs QR+SVD Rule) & Float32 Accuracy
# =============================================================================

@pytest.mark.parametrize("cond", [10.0, 1e3, 1e4, 1e5, 1e6])
def test_fractional_whiten_high_conditioning_up_to_1e6_float64(cond):
    """Verify adaptive gram_eigh / qr_svd rule achieves <1e-10 accuracy up to cond(Z)=1e6."""
    gen = torch.Generator().manual_seed(4536)
    n, k = 400, 6
    U_true, _ = torch.linalg.qr(torch.randn(n, k, generator=gen, dtype=F64))
    V_true, _ = torch.linalg.qr(torch.randn(k, k, generator=gen, dtype=F64))
    s = torch.logspace(0.0, -math.log10(cond), k, dtype=F64)
    Z = (U_true * s) @ V_true.T

    Y_pol1, info1 = fractional_whiten(Z, w=1.0, scale="polar", return_info=True)
    expected_route = "gram_eigh" if cond <= 1e3 else "qr_svd"
    assert info1["route"] == expected_route
    P_true = U_true @ V_true.T
    assert float((Y_pol1 - P_true).norm()) < 1e-10

    Y_half = fractional_whiten(Z, w=0.5, scale="preserve")
    bar_s = s.pow(2).mean().sqrt()
    Y_half_true = (U_true * ((bar_s ** 0.5) * (s ** 0.5))) @ V_true.T
    assert float((Y_half - Y_half_true).norm() / Y_half_true.norm()) < 1e-10
    assert math.isclose(float(torch.linalg.cond(Y_half)), cond ** 0.5, rel_tol=1e-9)


@pytest.mark.parametrize("dev", DEVICES)
def test_fractional_whiten_float32_accuracy_and_mps_zero_fallback(dev):
    gen = torch.Generator().manual_seed(32)
    n, k = 200, 5
    U_true, _ = torch.linalg.qr(torch.randn(n, k, generator=gen, dtype=F64))
    V_true, _ = torch.linalg.qr(torch.randn(k, k, generator=gen, dtype=F64))

    for cond, tol_f32 in [(10.0, 5e-6), (1e3, 1e-4), (1e4, 1e-3)]:
        s = torch.logspace(0.0, -math.log10(cond), k, dtype=F64)
        Z64 = (U_true * s) @ V_true.T
        bar_s = s.pow(2).mean().sqrt()
        Y_true = ((U_true * ((s / bar_s) ** 0.5)) @ V_true.T).float()
        Z32 = Z64.float().to(dev)

        if dev.type == "mps":
            def forbidden_cpu(*_a, **_kw):
                raise AssertionError("Forbidden CPU fallback or torch.linalg.svd on MPS")
            with patch.object(torch.Tensor, "cpu", forbidden_cpu), patch("torch.linalg.svd", forbidden_cpu):
                Y32 = fractional_whiten(Z32, w=0.5, scale="polar")
            assert Y32.device.type == "mps"
            Y32_cpu = Y32.cpu()
        else:
            Y32_cpu = fractional_whiten(Z32, w=0.5, scale="polar")

        rel_err = float((Y32_cpu - Y_true).norm() / Y_true.norm())
        assert rel_err < tol_f32, (dev, cond, rel_err)


# =============================================================================
# 3. Rank Deficiency, Dead Columns, Narrow Views, & Batched Live Mask
# =============================================================================

def test_fractional_whiten_rank_deficiency_dead_columns_and_narrow_views():
    gen = torch.Generator().manual_seed(12)
    n, k = 50, 5
    U0, _ = torch.linalg.qr(torch.randn(n, k, generator=gen, dtype=F64))
    V0, _ = torch.linalg.qr(torch.randn(k, k, generator=gen, dtype=F64))
    # 3 live directions, 1 sub-threshold direction (1e-14), 1 exact zero direction
    s = torch.tensor([4.0, 2.0, 1.0, 1e-14, 0.0], dtype=F64)
    Z = (U0 * s) @ V0.T

    Y, info = fractional_whiten(Z, w=0.7, scale="polar", rtol=1e-12, return_info=True)
    assert info["route"] == "qr_svd"
    assert info["live_directions"].tolist() == [True, True, True, False, False]
    assert info["dropped_directions"].tolist() == [False, False, False, True, True]
    assert int(info["n_live"]) == 3 and int(info["n_dropped"]) == 2

    # Signal span strictly inside U0[:, :3]; nullspace U0[:, 3:] receives zero leakage
    U_live = U0[:, :3]
    U_null = U0[:, 3:]
    assert float((U_null.T @ Y).abs().max()) < 1e-14
    bar_s3 = s[:3].pow(2).mean().sqrt()
    Y_expected = (U_live * ((s[:3] / bar_s3) ** 0.3)) @ V0[:, :3].T
    assert torch.allclose(Y, Y_expected, atol=1e-12, rtol=1e-12)

    # Dead input column stays zero when basis isn't rotated into it
    Z_dead = torch.randn(40, 4, generator=gen, dtype=F64)
    Z_dead[:, 2] = 0.0
    Yd, inf_d = fractional_whiten(Z_dead, w=0.5, return_info=True)
    assert torch.allclose(Yd[:, 2], torch.zeros(40, dtype=F64), atol=1e-14)
    assert int(inf_d["n_live"]) == 3 and int(inf_d["n_dropped"]) == 1

    # Narrow view (n < k): rank <= n, remaining k - n directions dropped cleanly
    Z_narrow = torch.randn(3, 5, generator=gen, dtype=F64)
    Yn, inf_n = fractional_whiten(Z_narrow, w=0.5, scale="polar", return_info=True)
    assert Yn.shape == (3, 5) and torch.isfinite(Yn).all()
    assert int(inf_n["n_live"]) == 3 and int(inf_n["n_dropped"]) == 2


@pytest.mark.parametrize("dev", DEVICES)
def test_fractional_whiten_batched_per_item_live_mask_and_infeasible(dev):
    dtype = F32 if dev.type == "mps" else F64
    gen = torch.Generator().manual_seed(202)
    B, n, k = 5, 30, 4
    Z_cpu = torch.randn(B, n, k, generator=gen, dtype=dtype)
    # Lane 0: full rank 4
    # Lane 1: rank 2 (cols 2, 3 dead)
    Z_cpu[1, :, 2:] = 0.0
    # Lane 2: all zeros (infeasible)
    Z_cpu[2] = 0.0
    # Lane 3: NaN entry (infeasible)
    Z_cpu[3, 0, 1] = float("nan")
    # Lane 4: full rank 4

    Z = Z_cpu.to(dev)
    with pytest.raises(ValueError, match="non-finite"):
        fractional_whiten(Z, w=0.5, allow_infeasible=False)

    Y, info = fractional_whiten(Z, w=0.5, scale="polar", allow_infeasible=True, return_info=True)
    assert Y.shape == (B, n, k) and Y.device.type == dev.type
    assert info["feasible"].cpu().tolist() == [True, True, False, False, True]
    assert info["n_live"].cpu().tolist() == [4, 2, 0, 0, 4]
    assert info["n_dropped"].cpu().tolist() == [0, 2, 4, 4, 0]
    assert torch.all(Y[2] == 0.0) and torch.all(Y[3] == 0.0)
    assert torch.isfinite(Y).all()

    # Valid lanes match individual 2-D calls
    atol = 1e-4 if dtype == F32 else 1e-12
    for b in (0, 1, 4):
        Yb_ref = fractional_whiten(Z[b], w=0.5, scale="polar")
        assert torch.allclose(Y[b], Yb_ref, atol=atol, rtol=atol)


# =============================================================================
# 4. Daleckii-Krein Backward: Separated, Gap 1e-8, and Exact Equal Singular Values
# =============================================================================

@pytest.mark.parametrize("scale", ["preserve", "polar", "raw"])
@pytest.mark.parametrize("w", [0.0, 0.35, 0.85, 1.0])
@pytest.mark.parametrize("n_rows", [20, 6])  # n=20 -> gram_eigh route; n=6 -> qr_svd route (n <= 2*k)
@pytest.mark.parametrize("spectrum", [
    [3.1, 1.7, 0.8],             # well-separated
    [2.0, 2.0 + 1e-8, 0.9],      # nearly equal (gap 1e-8)
    [2.0, 2.0, 2.0],             # exact repeated singular values
])
def test_fractional_whiten_gradcheck_separated_near_equal_and_exact_equal(scale, w, n_rows, spectrum):
    gen = torch.Generator().manual_seed(73 + n_rows)
    U0, _ = torch.linalg.qr(torch.randn(n_rows, 3, generator=gen, dtype=F64))
    V0, _ = torch.linalg.qr(torch.randn(3, 3, generator=gen, dtype=F64))
    Z = ((U0 * torch.tensor(spectrum, dtype=F64)) @ V0.T).detach().requires_grad_(True)

    assert torch.autograd.gradcheck(
        lambda X: fractional_whiten(X, w=w, scale=scale),
        (Z,), eps=1e-6, atol=1e-7, rtol=1e-6,
    )


# =============================================================================
# 5. Torch Layers MPS Fix, Warm-Start, GPU SPG Sync Cap, & C++ BLAS/Vector Parity
# =============================================================================

@pytest.mark.parametrize("dev", DEVICES)
@pytest.mark.parametrize("nonneg", ["hard", "softplus", None])
def test_layers_run_and_backprop_on_all_devices_without_float64_crash(dev, nonneg):
    lin = NSAFlowLinear(32, 5, w=0.5, nonneg=nonneg).to(dev)
    x = torch.randn(6, 32, device=dev, requires_grad=True)
    y = lin(x)
    assert y.device.type == dev.type and y.shape == (6, 5)
    y.sum().backward()
    assert lin.weight.grad is not None and torch.isfinite(lin.weight.grad).all()

    with torch.no_grad():
        lin.weight.add_(1e-3 * torch.randn_like(lin.weight))
    y2 = lin(x)
    assert torch.isfinite(y2).all()

    res = lin.project_()
    assert lin.weight.device.type == dev.type and torch.isfinite(lin.weight).all()
    if nonneg is not None:
        assert float(lin.weight.detach().min().cpu()) >= 0.0

    layer3d = NSAFlowLayer(w=0.5, nonneg=nonneg).to(dev)
    B_in = torch.randn(4, 24, 4, device=dev, requires_grad=True)
    B_out = layer3d(B_in)
    assert B_out.device.type == dev.type and B_out.shape == (4, 24, 4)
    B_out.sum().backward()
    assert B_in.grad is not None and torch.isfinite(B_in.grad).all()

    conv = NSAFlowConv2d(2, 4, 3, w=0.5, nonneg=nonneg).to(dev)
    img = torch.randn(2, 2, 8, 8, device=dev, requires_grad=True)
    c_out = conv(img)
    assert c_out.device.type == dev.type and torch.isfinite(c_out).all()


def test_cpp_vs_pytorch_parity_k_gt_8_subspace_and_vector_sparseness():
    gen = torch.Generator().manual_seed(314)
    X12 = torch.rand(120, 12, generator=gen, dtype=F64) + 0.05
    Y_cpp_12, info_cpp_12 = retract_anchored(X12, w=0.6, nonneg=True, tol=1e-8, return_info=True)

    X_sub = torch.randn(150, 10, generator=gen, dtype=F64)
    Y_cpp_sub, info_cpp_sub = retract_anchored(X_sub, w=0.5, nonneg=True, fidelity="subspace", tol=1e-7, return_info=True)

    Xb_vec = torch.rand(6, 80, 4, generator=gen, dtype=F64) + 0.1
    q_vec = [None, 0.5, 0.75, 0.85]
    Yb_cpp, info_b_cpp = retract_anchored(
        Xb_vec, w=0.5, nonneg=True, sparseness=q_vec, tol=1e-7, scale_equivariant=True, return_info=True
    )

    X_dat = torch.rand(60, 90, generator=gen, dtype=F64)
    r_dat_cpp = nsa_flow_data(X_dat, k=10, w=0.5, tol=1e-8)
    X_sig = torch.randn(60, 90, generator=gen, dtype=F64)
    r_sig_cpp = nsa_flow_signed(X_sig, k=6, w=0.5, tol=1e-8)

    import nsa_flow.lbfgsb as lbfgsb_mod
    orig_native = lbfgsb_mod._native
    try:
        lbfgsb_mod._native = None
        Y_py_12, _ = retract_anchored(X12, w=0.6, nonneg=True, tol=1e-8, return_info=True)
        Y_py_sub, _ = retract_anchored(X_sub, w=0.5, nonneg=True, fidelity="subspace", tol=1e-7, return_info=True)
        Yb_py, info_b_py = retract_anchored(
            Xb_vec, w=0.5, nonneg=True, sparseness=q_vec, tol=1e-7, scale_equivariant=True, return_info=True
        )
        r_dat_py = nsa_flow_data(X_dat, k=10, w=0.5, tol=1e-8)
        r_sig_py = nsa_flow_signed(X_sig, k=6, w=0.5, tol=1e-8)
    finally:
        lbfgsb_mod._native = orig_native

    assert info_cpp_12["converged"] and torch.allclose(Y_cpp_12, Y_py_12, atol=1e-6, rtol=1e-5)
    assert info_cpp_sub["converged"]
    e_cpp_sub = nsa_flow.subspace_fidelity(Y_cpp_sub, X_sub) * 0.5 + 0.5 * nsa_flow.stiefel_defect_normalised(Y_cpp_sub)
    e_py_sub = nsa_flow.subspace_fidelity(Y_py_sub, X_sub) * 0.5 + 0.5 * nsa_flow.stiefel_defect_normalised(Y_py_sub)
    assert abs(float(e_cpp_sub - e_py_sub)) < 1e-10

    assert info_b_cpp["converged"] and info_b_py["converged"]
    assert info_b_cpp["n_keep"] == [None, 40, 20, 12]
    for b in range(6):
        assert int((Yb_cpp[b, :, 0] != 0).sum()) > 40
        assert int((Yb_cpp[b, :, 1] != 0).sum()) <= 40
        assert int((Yb_cpp[b, :, 2] != 0).sum()) <= 20
        assert int((Yb_cpp[b, :, 3] != 0).sum()) <= 12
    assert float((Yb_cpp - Yb_py).norm() / Yb_cpp.norm()) < 5e-4

    assert abs(r_dat_cpp.energy - r_dat_py.energy) < 1e-10
    assert abs(r_sig_cpp.energy - r_sig_py.energy) < 1e-10


@pytest.mark.skipif(not HAS_MPS, reason="MPS not available")
def test_batched_3d_mps_retract_anchored_reduced_syncs():
    """Verify pysimlr/batch.py call pattern on MPS executes with <= ~1.5 D2H syncs per SPG iteration."""
    gen = torch.Generator().manual_seed(42)
    X_mps = (torch.rand(16, 400, 6, generator=gen, dtype=F32) + 0.1).to("mps")
    with DeviceSyncCounter() as sc:
        Y, info = retract_anchored(
            X_mps, w=0.5, nonneg=True, scale_equivariant=True, allow_infeasible=True, return_info=True
        )
    assert info["converged"] is True
    assert Y.device.type == "mps" and torch.isfinite(Y).all()
    assert len(sc.calls) <= max(25, 2 * info["iters"] + 8), (len(sc.calls), info["iters"], sc.calls)
