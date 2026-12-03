"""Tests for per-column vector ``sparseness`` in ``simlr_sparseness``, ``retract_anchored``, and ``nsa_flow``."""

import pytest
import torch

import nsa_flow
from nsa_flow import nsa_flow_signed, retract_anchored, simlr_sparseness


def test_simlr_sparseness_vector_mixed_dense_and_sparse():
    gen = torch.Generator().manual_seed(0)
    Y = torch.randn(30, 3, generator=gen, dtype=torch.float64)
    q_vec = [None, 0.5, 0.8]

    for nonneg in (False, True):
        for alg in ("hard", "soft"):
            for only_if_denser in (False, True):
                out = simlr_sparseness(Y, sparseness=q_vec, nonneg=nonneg, alg=alg, only_if_denser=only_if_denser)
                out_cols = [
                    simlr_sparseness(Y[:, j:j + 1], sparseness=qj, nonneg=nonneg, alg=alg, only_if_denser=only_if_denser)
                    for j, qj in enumerate(q_vec)
                ]
                ref = torch.cat(out_cols, dim=1)
                assert torch.allclose(out, ref, atol=1e-13, rtol=1e-13)
                assert int((out[:, 1] != 0).sum()) <= 15
                assert int((out[:, 2] != 0).sum()) <= 6


def test_simlr_sparseness_vector_uniform_matches_scalar_3d_and_ties():
    gen = torch.Generator().manual_seed(1)
    Yb = torch.randn(4, 24, 3, generator=gen, dtype=torch.float64)
    for alg in ("hard", "soft"):
        out_vec = simlr_sparseness(Yb, sparseness=[0.5, 0.5, 0.5], nonneg=False, alg=alg)
        out_sca = simlr_sparseness(Yb, sparseness=0.5, nonneg=False, alg=alg)
        assert torch.equal(out_vec, out_sca)

    # 3-D mixed vector matches slice-by-slice 2-D
    q_mix = [None, 0.5, 0.75]
    out_3d = simlr_sparseness(Yb, sparseness=q_mix, nonneg=True, alg="hard", only_if_denser=True)
    for b in range(Yb.shape[0]):
        ref_2d = simlr_sparseness(Yb[b], sparseness=q_mix, nonneg=True, alg="hard", only_if_denser=True)
        assert torch.allclose(out_3d[b], ref_2d, atol=1e-13)
        assert int((out_3d[b, :, 1] != 0).sum()) <= 12
        assert int((out_3d[b, :, 2] != 0).sum()) <= 6

    # Joint overlap-minimizing tie-breaker with mixed column targets
    Y_tie = torch.ones(16, 3, dtype=torch.float64)
    out_tie = simlr_sparseness(Y_tie, sparseness=[None, 0.5, 0.75], nonneg=True, alg="hard")
    assert int((out_tie[:, 0] != 0).sum()) == 16
    assert int((out_tie[:, 1] != 0).sum()) == 8
    assert int((out_tie[:, 2] != 0).sum()) == 4


def test_retract_anchored_vector_sparseness_2d_and_3d():
    gen = torch.Generator().manual_seed(42)
    X_pos = torch.rand(40, 3, generator=gen, dtype=torch.float64) + 0.1
    X_sig = torch.randn(40, 3, generator=gen, dtype=torch.float64)
    q_mix = [None, 0.5, 0.85]  # n_keep = [None, 20, 6]

    for X0, nonneg in ((X_pos, True), (X_sig, False)):
        Y, info = retract_anchored(X0, w=0.5, nonneg=nonneg, sparseness=q_mix, tol=1e-6, return_info=True)
        assert info["converged"] is True
        assert info["sparse_stage"] is True
        assert info["n_keep"] == [None, 20, 6]
        # Dense column 0 must stay dense (not frozen to partial support!)
        assert int((Y[:, 0] != 0).sum()) > 20
        assert int((Y[:, 1] != 0).sum()) <= 20
        assert int((Y[:, 2] != 0).sum()) <= 6
        if nonneg:
            assert float(Y.min()) >= 0.0

        # Uniform sequence must match scalar identically
        Y_u, info_u = retract_anchored(X0, w=0.5, nonneg=nonneg, sparseness=[0.5, 0.5, 0.5], tol=1e-6, return_info=True)
        Y_s, info_s = retract_anchored(X0, w=0.5, nonneg=nonneg, sparseness=0.5, tol=1e-6, return_info=True)
        assert info_u["n_keep"] == 20 == info_s["n_keep"]
        assert torch.allclose(Y_u, Y_s, atol=1e-12, rtol=1e-12)

    # 3-D batched CPU C++ path and batched PyTorch path parity
    Xb = torch.rand(4, 30, 3, generator=gen, dtype=torch.float64) + 0.1
    Yb_cpp, info_b = retract_anchored(Xb, w=0.5, nonneg=True, sparseness=[None, 0.5, 0.8], tol=1e-6, return_info=True)
    assert info_b["converged"] is True
    assert info_b["n_keep"] == [None, 15, 6]
    for b in range(4):
        assert int((Yb_cpp[b, :, 0] != 0).sum()) > 15
        assert int((Yb_cpp[b, :, 1] != 0).sum()) <= 15
        assert int((Yb_cpp[b, :, 2] != 0).sum()) <= 6

    # Batched pure-PyTorch path (Cg avoids native C++ batched path if orth='C' or check _retract_anchored_batched_torch directly)
    Yc, info_c = retract_anchored(Xb, w=0.5, nonneg=True, orth="C", sparseness=[None, 0.5, 0.8], tol=1e-6, return_info=True)
    assert info_c["n_keep"] == [None, 15, 6]
    for b in range(4):
        assert int((Yc[b, :, 1] != 0).sum()) <= 15
        assert int((Yc[b, :, 2] != 0).sum()) <= 6

    if torch.backends.mps.is_available():
        Xb_mps = Xb.float().to("mps")
        Ym, info_m = retract_anchored(Xb_mps, w=0.5, nonneg=True, sparseness=[None, 0.5, 0.8], tol=1e-4, return_info=True)
        assert Ym.device.type == "mps"
        assert info_m["converged"] is True
        assert info_m["n_keep"] == [None, 15, 6]
        Ym_cpu = Ym.cpu()
        for b in range(4):
            assert int((Ym_cpu[b, :, 0] != 0).sum()) > 15
            assert int((Ym_cpu[b, :, 1] != 0).sum()) <= 15
            assert int((Ym_cpu[b, :, 2] != 0).sum()) <= 6

    # k = 1 sequence
    X1 = torch.rand(20, 1, generator=gen, dtype=torch.float64)
    Y1 = retract_anchored(X1, w=0.5, nonneg=True, sparseness=[0.75])
    assert int((Y1 != 0).sum()) <= 5

    # nsa_flow_signed also accepts per-column sequence
    X_data = torch.randn(35, 25, dtype=torch.float64)
    rs = nsa_flow_signed(X_data, k=3, w=0.5, sparseness=[None, 0.5, 0.8], max_iter=150)
    assert int((rs.Y[:, 1] != 0).sum()) <= 12
    assert int((rs.Y[:, 2] != 0).sum()) <= 5

    # Validation errors on wrong length
    with pytest.raises(ValueError, match="length"):
        simlr_sparseness(X_sig, sparseness=[0.5, 0.5])
    with pytest.raises(ValueError, match="length"):
        retract_anchored(X_sig, w=0.5, nonneg=False, sparseness=[0.5, 0.5])
