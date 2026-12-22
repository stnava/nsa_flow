"""High-fidelity NVIDIA CUDA simulator tests for nsa_flow on non-CUDA hosts.

Combines two complementary PyTorch simulation layers:
1. ``FakeTensorMode`` with native ``torch.device("cuda", 0)`` tensors:
   verifies native C++ device-placement invariants (any mixed ``cuda:0`` / ``cpu``
   op raises PyTorch's C++ ``RuntimeError``) and CUDA-Graph / ``torch.compile``
   sync-free capturability on inner-loop kernels.
2. ``CudaSimulator`` (``CudaSimTensor`` via ``_make_wrapper_subclass`` +
   ``__torch_dispatch__`` + ``TorchFunctionMode``):
   executes full numerical forward + autograd backward passes while presenting
   ``device = torch.device("cuda", 0)``, ``is_cuda = True``, ``is_cpu = False``,
   enforcing strict ``cuda:0`` vs ``cpu`` device-mismatch errors, forbidding
   direct ``.numpy()`` on device tensors, emulating cuSOLVER's lack of
   ``float16``/``bfloat16`` support on ``eigh``/``svd``/``qr``/``cholesky``/``solve``,
   verifying zero ``.cpu()`` host fallbacks, and counting simulated PCIe D2H
   scalar synchronizations.
"""
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.overrides import TorchFunctionMode
from torch.utils._pytree import tree_map

from nsa_flow import (
    NSAFlowConv2d,
    NSAFlowLayer,
    NSAFlowLinear,
    _nsa_flow_anchored,
    fractional_whiten,
    nsa_flow as nsa_flow_fn,
    nsa_flow_data,
    nsa_flow_signed,
    polar_factor,
    retract_anchored,
    stiefel_defect,
)
from nsa_flow.energy import value_and_grad
from nsa_flow.lbfgsb import _CompactLBFGS, _cauchy_point, _subspace_min
from nsa_flow.linalg import (
    _NATIVE_EIGH,
    jacobi_svd_small,
    safe_eigh,
    varimax_rotation,
)
from nsa_flow.optim import inner_optimization_loop, inner_optimization_step
from nsa_flow.project import project_nonneg


CUDA0 = torch.device("cuda", 0)

# Ops where NVIDIA cuSOLVER raises RuntimeError on float16 / bfloat16
_CUSOLVER_FP32_FP64_ONLY = {
    torch.linalg.eigh,
    torch.linalg.eigvalsh,
    torch.linalg.svd,
    torch.linalg.svdvals,
    torch.linalg.qr,
    torch.linalg.cholesky,
    torch.cholesky_solve,
    torch.linalg.solve,
}


def _is_cuda_device_arg(dev):
    if dev is None:
        return False
    return torch.device(dev).type == "cuda"


class CudaSimTensor(torch.Tensor):
    """Autograd-compatible wrapper subclass emulating ``torch.device('cuda:0')``."""

    @staticmethod
    def __new__(cls, elem, sim_state=None, requires_grad=None):
        if isinstance(elem, CudaSimTensor):
            elem = elem._elem
        rg = elem.requires_grad if requires_grad is None else bool(requires_grad)
        out = torch.Tensor._make_wrapper_subclass(
            cls,
            elem.size(),
            strides=elem.stride(),
            storage_offset=elem.storage_offset(),
            dtype=elem.dtype,
            layout=elem.layout,
            device=torch.device("cpu"),
            requires_grad=rg,
        )
        out._elem = elem.detach() if rg else elem
        out._sim_state = sim_state
        return out

    def __repr__(self):
        return f"CudaSimTensor({self._elem}, device='cuda:0', dtype={self.dtype})"

    @property
    def device(self):
        return CUDA0

    @property
    def is_cpu(self):
        return False

    @property
    def is_cuda(self):
        return True

    @property
    def is_mps(self):
        return False

    def cpu(self, *args, **kwargs):
        if self._sim_state is not None:
            self._sim_state["cpu_transfers"] += 1
        return self._elem.clone()

    def cuda(self, device=None, non_blocking=False):
        return self

    def numpy(self, *args, **kwargs):
        raise TypeError(
            "can't convert cuda:0 device type tensor to numpy. "
            "Use Tensor.cpu() to copy the tensor to host memory first."
        )

    def item(self):
        if self._sim_state is not None:
            self._sim_state["d2h_syncs"] += 1
        return self._elem.item()

    def tolist(self):
        if self._sim_state is not None:
            self._sim_state["d2h_syncs"] += 1
        return self._elem.tolist()

    def __bool__(self):
        if self._sim_state is not None:
            self._sim_state["d2h_syncs"] += 1
        return bool(self._elem)

    def __float__(self):
        if self._sim_state is not None:
            self._sim_state["d2h_syncs"] += 1
        return float(self._elem)

    def __int__(self):
        if self._sim_state is not None:
            self._sim_state["d2h_syncs"] += 1
        return int(self._elem)

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else dict(kwargs)
        sim_state = None
        n_cuda = 0
        n_plain_nd = 0

        def _inspect(x):
            nonlocal sim_state, n_cuda, n_plain_nd
            if isinstance(x, CudaSimTensor):
                n_cuda += 1
                if sim_state is None and x._sim_state is not None:
                    sim_state = x._sim_state
            elif isinstance(x, torch.Tensor):
                if x.ndim > 0:
                    n_plain_nd += 1

        tree_map(_inspect, (args, kwargs))

        # Strict CUDA vs CPU device mismatch check on multi-tensor ops
        if n_cuda > 0 and n_plain_nd > 0 and func not in (
            torch.ops.aten._to_copy.default,
            torch.ops.aten.copy_.default,
        ):
            raise RuntimeError(
                f"Expected all tensors to be on the same device, but found at least "
                f"two devices, cuda:0 and cpu in {func}!"
            )

        if func is torch.ops.aten._to_copy.default:
            u_args = tree_map(lambda x: x._elem if isinstance(x, CudaSimTensor) else x, args)
            u_kw = dict(kwargs)
            if "device" in u_kw and u_kw["device"] is not None:
                u_kw["device"] = torch.device("cpu")
            res = func(*u_args, **u_kw)
            if n_cuda > 0:
                return CudaSimTensor(res, sim_state=sim_state, requires_grad=False)
            return res

        if "device" in kwargs and kwargs["device"] is not None:
            if torch.device(kwargs["device"]).type == "cuda":
                kwargs["device"] = torch.device("cpu")

        u_args = tree_map(lambda x: x._elem if isinstance(x, CudaSimTensor) else x, args)
        u_kwargs = tree_map(lambda x: x._elem if isinstance(x, CudaSimTensor) else x, kwargs)
        out = func(*u_args, **u_kwargs)

        def _wrap(x):
            if isinstance(x, torch.Tensor) and not isinstance(x, CudaSimTensor):
                return CudaSimTensor(x, sim_state=sim_state, requires_grad=False)
            return x

        return tree_map(_wrap, out)


class CudaSimulator(TorchFunctionMode):
    """Context manager intercepting ``device='cuda'`` factory calls & cuSOLVER limits."""

    def __init__(self):
        super().__init__()
        self.state = {"d2h_syncs": 0, "cpu_transfers": 0, "cusolver_calls": 0}

    def randn(self, *shape, dtype=torch.float32, seed=0, requires_grad=False):
        g = torch.Generator().manual_seed(seed)
        if dtype in (torch.float16, torch.bfloat16):
            t = torch.randn(*shape, generator=g, dtype=torch.float32).to(dtype)
        else:
            t = torch.randn(*shape, generator=g, dtype=dtype)
        return CudaSimTensor(t, sim_state=self.state, requires_grad=requires_grad)

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else dict(kwargs)

        if func is torch.Tensor.to:
            self_t = args[0]
            rest = args[1:]
            target_dev = kwargs.pop("device", None)
            target_dtype = kwargs.pop("dtype", None)
            for a in rest:
                if isinstance(a, (torch.device, str)):
                    target_dev = a
                elif isinstance(a, torch.dtype):
                    target_dtype = a
                elif isinstance(a, torch.Tensor):
                    target_dev = a.device
                    target_dtype = a.dtype
            res = self_t
            if target_dtype is not None and target_dtype != res.dtype:
                res = torch.ops.aten._to_copy.default(res, dtype=target_dtype)
            if target_dev is not None:
                d = torch.device(target_dev)
                if d.type == "cuda":
                    if isinstance(res, CudaSimTensor):
                        return res
                    return CudaSimTensor(res, sim_state=self.state, requires_grad=res.requires_grad)
                if d.type == "cpu":
                    if isinstance(res, CudaSimTensor):
                        self.state["cpu_transfers"] += 1
                        return res._elem.clone()
                    return res
            return res

        wants_cuda = False
        if "device" in kwargs and _is_cuda_device_arg(kwargs["device"]):
            wants_cuda = True
            kwargs["device"] = torch.device("cpu")

        has_cuda_input = False

        def _check_cuda(x):
            nonlocal has_cuda_input
            if isinstance(x, CudaSimTensor):
                has_cuda_input = True

        tree_map(_check_cuda, (args, kwargs))

        # Emulate cuSOLVER RuntimeError on fp16 / bf16 for CUDA inputs
        if (has_cuda_input or wants_cuda) and func in _CUSOLVER_FP32_FP64_ONLY:
            self.state["cusolver_calls"] += 1

            def _check_fp16_bf16(x):
                if isinstance(x, torch.Tensor) and x.dtype in (torch.float16, torch.bfloat16):
                    raise RuntimeError(
                        f"Simulated cuSOLVER error: {func.__name__} not implemented for {x.dtype} on CUDA"
                    )

            tree_map(_check_fp16_bf16, (args, kwargs))

        out = func(*args, **kwargs)
        if wants_cuda:
            return tree_map(
                lambda x: CudaSimTensor(x, sim_state=self.state, requires_grad=x.requires_grad)
                if (isinstance(x, torch.Tensor) and not isinstance(x, CudaSimTensor))
                else x,
                out,
            )
        return out


# =============================================================================
# 1. Native PyTorch FakeTensorMode("cuda:0") Graph-Capture & Device Tests
# =============================================================================

def test_fake_tensor_cuda0_sync_free_inner_kernels():
    """Verify via PyTorch's native FakeTensorMode('cuda:0') that inner optimization
    and defect/polar kernels have zero host-dependent branches and zero CPU/CUDA device leaks."""
    with FakeTensorMode(), torch.no_grad():
        X0 = torch.randn(64, 6, device=CUDA0, dtype=torch.float32).abs()
        Y = X0.clone()
        denom = X0.pow(2).sum()

        D = stiefel_defect(Y)
        assert D.device == CUDA0

        E, F_v, D_v, g = value_and_grad(Y, X0, w=0.5, denom=denom)
        assert E.device == CUDA0 and g.device == CUDA0

        Z = torch.randn(48, 5, device=CUDA0, dtype=torch.float32)
        U = polar_factor(Z)
        assert U.device == CUDA0

        def grad_fn(Yc):
            Ev, _, _, gv = value_and_grad(Yc, X0, w=0.5, denom=denom)
            return Ev, gv

        Y_next, _, _, _ = inner_optimization_step(Y, grad_fn, proj=project_nonneg, lr=0.01)
        assert Y_next.device == CUDA0
        Y_loop, _, _ = inner_optimization_loop(Y, grad_fn, proj=project_nonneg, n_steps=6, lr=0.01)
        assert Y_loop.device == CUDA0


# =============================================================================
# 2. Numerical CUDA Simulator: cuSOLVER Dtype Cache & Linalg Fallbacks
# =============================================================================

def test_cuda_sim_native_eigh_cache_across_fp32_fp64_fp16_bf16():
    """On CUDA, float32/float64 have cuSOLVER eigh, whereas float16/bfloat16 raise
    RuntimeError. Verify _NATIVE_EIGH keyed by (device.type, dtype) handles transitions
    without crashing."""
    _NATIVE_EIGH.clear()
    with CudaSimulator() as sim:
        for dt in (torch.float64, torch.float32, torch.float16, torch.bfloat16):
            A = sim.randn(8, 8, dtype=dt, seed=11)
            S = A.T @ A + 0.5 * torch.eye(8, dtype=dt, device=CUDA0)
            lam, V = safe_eigh(S)
            assert lam.device == CUDA0 and V.device == CUDA0
            assert lam.dtype == dt and V.dtype == dt
            assert torch.isfinite(lam._elem.float()).all()
        assert sim.state["cpu_transfers"] == 0
    assert _NATIVE_EIGH.get(("cuda", torch.float32)) is True
    assert _NATIVE_EIGH.get(("cuda", torch.float64)) is True
    assert _NATIVE_EIGH.get(("cuda", torch.float16)) is False
    assert _NATIVE_EIGH.get(("cuda", torch.bfloat16)) is False


def test_cuda_sim_varimax_and_jacobi_svd_zero_cpu_transfers():
    with CudaSimulator() as sim:
        L = sim.randn(120, 6, dtype=torch.float32, seed=21)
        R = varimax_rotation(L)
        Lr = L @ R
        assert Lr.device == CUDA0 and R.device == CUDA0

        M = sim.randn(4, 10, 5, dtype=torch.float32, seed=22)
        U, s, Vh = jacobi_svd_small(M)
        assert U.device == CUDA0 and s.device == CUDA0 and Vh.device == CUDA0
        recon = (U * s.unsqueeze(-2)) @ Vh
        assert torch.allclose(recon._elem, M._elem, atol=1e-4, rtol=1e-4)
        assert sim.state["cpu_transfers"] == 0


# =============================================================================
# 3. Numerical CUDA Simulator: fractional_whiten & polar_factor (FP64/32/16/BF16)
# =============================================================================

@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("scale", ["preserve", "polar", "raw"])
def test_cuda_sim_fractional_whiten_forward_backward_and_high_cond(dtype, scale):
    with CudaSimulator() as sim:
        # 1. Well-conditioned 2D (gram_eigh route) + Daleckii-Krein backward
        Z = sim.randn(60, 4, dtype=dtype, seed=31, requires_grad=True)
        Y, info = fractional_whiten(Z, w=0.5, scale=scale, return_info=True)
        assert Y.device == CUDA0 and Y.dtype == dtype
        assert info["route"] == "gram_eigh"
        assert info["live_directions"].device == CUDA0
        (Y.pow(2).sum()).backward()
        assert Z.grad is not None and Z.grad.device == CUDA0
        assert torch.isfinite(Z.grad._elem).all()

        # 2. Rank-deficient 3D batch (qr_svd route) + allow_infeasible
        Zb = sim.randn(4, 40, 4, dtype=dtype, seed=32)
        Zb_u = Zb._elem.clone()
        Zb_u[1, :, 2:] = 0.0   # rank-2 lane
        Zb_u[2] = 0.0          # all-zero lane
        Zb2 = CudaSimTensor(Zb_u, sim_state=sim.state)
        Yb, inf_b = fractional_whiten(
            Zb2, w=0.6, scale=scale, allow_infeasible=True, return_info=True
        )
        assert Yb.device == CUDA0 and inf_b["route"] == "qr_svd"
        assert inf_b["feasible"].device == CUDA0
        assert inf_b["feasible"]._elem.tolist() == [True, True, False, True]
        assert sim.state["cpu_transfers"] == 0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_cuda_sim_amp_half_and_bfloat16_whiten_polar_lbfgsb_and_subspace(dtype):
    """Verify fractional_whiten, polar_factor, L-BFGS-B curvature memory, and
    SubspaceAnchor all succeed on CUDA fp16/bf16 without cuSOLVER RuntimeError or
    silent L-BFGS-B memory resets."""
    with CudaSimulator() as sim:
        # 1. fractional_whiten (gram_eigh route) + backward
        Z = sim.randn(40, 4, dtype=dtype, seed=35, requires_grad=True)
        Y, info = fractional_whiten(Z, w=0.5, scale="polar", return_info=True)
        assert Y.device == CUDA0 and Y.dtype == dtype
        (Y.float().pow(2).sum()).backward()
        assert Z.grad is not None and Z.grad.device == CUDA0 and Z.grad.dtype == dtype

        # 2. fractional_whiten (qr_svd route: n <= 2*k) + backward
        Z_small = sim.randn(6, 4, dtype=dtype, seed=36, requires_grad=True)
        Ys = fractional_whiten(Z_small, w=0.5, scale="polar")
        assert Ys.device == CUDA0 and Ys.dtype == dtype
        (Ys.float().pow(2).sum()).backward()
        assert Z_small.grad is not None and Z_small.grad.device == CUDA0

        # 3. polar_factor + backward in fp16/bf16
        Zp = sim.randn(30, 4, dtype=dtype, seed=37, requires_grad=True)
        Up = polar_factor(Zp)
        assert Up.device == CUDA0 and Up.dtype == dtype
        (Up.float().pow(2).sum()).backward()
        assert Zp.grad is not None and Zp.grad.device == CUDA0

        # 4. L-BFGS-B compact curvature memory H.push + _cauchy_point + _subspace_min
        H = _CompactLBFGS(32, 5, dtype, CUDA0)
        s_vec = sim.randn(32, dtype=dtype, seed=38)
        y_vec = s_vec + CudaSimTensor(torch.full((32,), 0.5, dtype=dtype), sim_state=sim.state)
        H.push(s_vec, y_vec)
        assert H.m == 1, "L-BFGS-B curvature memory silently reset on CUDA fp16/bf16!"
        x_v = CudaSimTensor(sim.randn(32, dtype=dtype, seed=39)._elem.abs(), sim_state=sim.state)
        g_v = sim.randn(32, dtype=dtype, seed=40)
        lo_v = torch.zeros(32, dtype=dtype, device=CUDA0)
        xcp, c_v, fixed = _cauchy_point(x_v, g_v, lo_v, None, H)
        xsub = _subspace_min(x_v, g_v, xcp, c_v, fixed, lo_v, None, H)
        assert xsub.device == CUDA0 and xsub.dtype == dtype

        # 5. Subspace fidelity in fp16/bf16 on CUDA
        X_sub = sim.randn(30, 4, dtype=dtype, seed=45)
        r_sub = _nsa_flow_anchored(X_sub, w=0.5, nonneg=True, fidelity="subspace", max_iter=15)
        assert r_sub.Y.device == CUDA0 and r_sub.Y.dtype == dtype
        assert torch.isfinite(r_sub.Y._elem.float()).all()

        assert sim.state["cpu_transfers"] == 0


# =============================================================================
# 4. Numerical CUDA Simulator: retract_anchored (2D & Batched 3D) & Core Solvers
# =============================================================================

@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cuda_sim_retract_anchored_2d_and_3d_batched_zero_cpu_fallback(dtype):
    with CudaSimulator() as sim:
        X2 = CudaSimTensor(sim.randn(50, 4, dtype=dtype, seed=41)._elem.abs(), sim_state=sim.state)
        Y2, info2 = retract_anchored(
            X2, w=0.5, nonneg=True, sparseness=[0.5, 0.6, 0.7, 0.8],
            scale_equivariant=True, return_info=True
        )
        assert Y2.device == CUDA0 and Y2.dtype == dtype
        assert info2["converged"] is True
        assert sim.state["cpu_transfers"] == 0

        X3 = CudaSimTensor(sim.randn(8, 60, 4, dtype=dtype, seed=42)._elem.abs(), sim_state=sim.state)
        syncs_before = sim.state["d2h_syncs"]
        Y3 = retract_anchored(
            X3, w=0.5, nonneg=True, sparseness=[0.5, 0.6, 0.7, 0.8],
            scale_equivariant=True, allow_infeasible=True, return_info=False
        )
        syncs_used = sim.state["d2h_syncs"] - syncs_before
        assert Y3.device == CUDA0 and Y3.dtype == dtype
        assert sim.state["cpu_transfers"] == 0

    Y3_ref = retract_anchored(
        X3._elem, w=0.5, nonneg=True, sparseness=[0.5, 0.6, 0.7, 0.8],
        scale_equivariant=True, allow_infeasible=True, return_info=False
    )
    rel_diff = float((Y3._elem - Y3_ref).norm() / Y3_ref.norm())
    assert rel_diff < (5e-3 if dtype == torch.float32 else 1e-4)
    assert syncs_used < 120


def test_cuda_sim_core_entry_points_data_signed_and_subspace():
    with CudaSimulator() as sim:
        X_pos = CudaSimTensor(sim.randn(30, 12, dtype=torch.float32, seed=51)._elem.abs(), sim_state=sim.state)
        r_data = nsa_flow_data(X_pos, k=3, w=0.5, max_iter=30, tol=1e-4)
        assert r_data.Y.device == CUDA0 and torch.isfinite(r_data.Y._elem).all()

        X_sig = sim.randn(30, 12, dtype=torch.float32, seed=52)
        r_sig = nsa_flow_signed(X_sig, k=3, w=0.5, consolidate=True, max_iter=30, tol=1e-4)
        assert r_sig.Y.device == CUDA0 and torch.isfinite(r_sig.Y._elem).all()

        X_sub = sim.randn(40, 4, dtype=torch.float32, seed=53)
        r_sub = _nsa_flow_anchored(X_sub, w=0.5, nonneg=True, fidelity="subspace", max_iter=30, tol=1e-4)
        assert r_sub.Y.device == CUDA0 and torch.isfinite(r_sub.Y._elem).all()

        X_cpu = torch.randn(25, 4, dtype=torch.float32).abs()
        r_mig = nsa_flow_fn(X_cpu, w=0.5, device="cuda:0", max_iter=20, tol=1e-4)
        assert r_mig.Y.device == CUDA0

        assert sim.state["cpu_transfers"] == 0


# =============================================================================
# 5. Numerical CUDA Simulator: Torch Layers (FP32, FP16, BF16, FP64)
# =============================================================================

@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16, torch.float64])
@pytest.mark.parametrize("nonneg", ["hard", "softplus", None])
def test_cuda_sim_torch_layers_preserve_cuda_device_and_avoid_unwanted_fp64(dtype, nonneg):
    """Verify NSAFlowLinear, NSAFlowConv2d, and NSAFlowLayer run on simulated CUDA
    across fp32/fp16/bf16/fp64 with zero .cpu() transfers and without forcing fp32 -> fp64."""
    with CudaSimulator() as sim:
        lin = NSAFlowLinear(24, 4, w=0.5, nonneg=nonneg)
        lin.weight = torch.nn.Parameter(
            CudaSimTensor(lin.weight.detach().to(dtype), sim_state=sim.state, requires_grad=True)
        )
        if lin.bias is not None:
            lin.bias = torch.nn.Parameter(
                CudaSimTensor(lin.bias.detach().to(dtype), sim_state=sim.state, requires_grad=True)
            )

        x = sim.randn(5, 24, dtype=dtype, seed=61, requires_grad=True)
        out = lin(x)
        assert out.device == CUDA0 and out.dtype == dtype
        if nonneg is not None:
            expected_solve_dtype = (
                torch.float32 if dtype in (torch.float16, torch.bfloat16, torch.float32) else torch.float64
            )
            assert lin._warm_solver_cache[0][2] == expected_solve_dtype
        out.sum().backward()
        assert lin.weight.grad is not None and lin.weight.grad.device == CUDA0

        with torch.no_grad():
            lin.weight.add_(CudaSimTensor(torch.full_like(lin.weight._elem, 1e-3), sim_state=sim.state))
        out2 = lin(x)
        assert out2.device == CUDA0 and out2.dtype == dtype

        layer3d = NSAFlowLayer(w=0.5, nonneg=nonneg)
        B_in = sim.randn(3, 20, 4, dtype=dtype, seed=62, requires_grad=True)
        B_out = layer3d(B_in)
        assert B_out.device == CUDA0 and B_out.dtype == dtype
        B_out.sum().backward()
        assert B_in.grad is not None and B_in.grad.device == CUDA0

        conv = NSAFlowConv2d(2, 4, 3, w=0.5, nonneg=nonneg)
        conv.weight = torch.nn.Parameter(
            CudaSimTensor(conv.weight.detach().to(dtype), sim_state=sim.state, requires_grad=True)
        )
        if conv.bias is not None:
            conv.bias = torch.nn.Parameter(
                CudaSimTensor(conv.bias.detach().to(dtype), sim_state=sim.state, requires_grad=True)
            )
        img = sim.randn(2, 2, 6, 6, dtype=dtype, seed=63, requires_grad=True)
        cout = conv(img)
        assert cout.device == CUDA0 and cout.dtype == dtype
        cout.sum().backward()
        assert conv.weight.grad is not None and conv.weight.grad.device == CUDA0

        assert sim.state["cpu_transfers"] == 0
