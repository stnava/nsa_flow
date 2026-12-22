"""NSA-Flow: Non-negative Stiefel-Approximating Flow.

A single calibration-free energy

    E_w(Y) = (1 - w) ||Y - X0||_F^2 / ||X0||_F^2  +  w Dtilde(Y),   Y >= 0

where ``Dtilde = D / (1 - 1/k)`` and ``D(Y) = ||Y'Y||_F^2 / ||Y||_F^4 - 1/k`` is
the squared distance from the normalised Gram matrix of ``Y`` to isotropy.
``D`` vanishes exactly on the scaled Stiefel manifold, equals
``k Var(lambda) = 1/EffectiveRank - 1/k``, and penalises rank collapse with the
floor ``D >= 1/r - 1/k`` at rank ``r``.

``w`` is a genuine convex weight: ``w = 0`` gives ``max(0, X0)`` and ``w = 1``
gives orthogonal columns, which under non-negativity means disjoint supports --
a hard clustering of the ``p`` features.

Quick Access & Module Layout
----------------------------
* Core solver:
  - :func:`nsa_flow.nsa_flow` (or :func:`nsa_flow.solve.nsa_flow`): main solver entry point.
  - :class:`nsa_flow.NSAResult` (or :class:`nsa_flow.solve.NSAResult`): solver certificate and solution container.
* PyTorch Neural Network Layers:
  - :class:`nsa_flow.NSAFlowLinear` (or :class:`nsa_flow.layers.NSAFlowLinear`): orthogonal/non-negative linear layer.
  - :class:`nsa_flow.NSAFlowConv2d` (or :class:`nsa_flow.layers.NSAFlowConv2d`): orthogonal conv2d layer.
* Scikit-Learn Estimator:
  - :class:`nsa_flow.NSAFlow` (lazy-loaded from :mod:`nsa_flow.sklearn`): transformer estimator.
* Diagnostics & Projections:
  - :mod:`nsa_flow.diagnostics`: gradient mapping certificate and convergence tests.
  - :mod:`nsa_flow.project`: Stiefel and non-negative projections, polar factors.
  - :mod:`nsa_flow.energy`: energy functionals, gradients, and effective rank.
"""
from .energy import (
    gram,
    stiefel_defect,
    stiefel_defect_normalised,
    grad_stiefel_defect,
    fidelity,
    grad_fidelity,
    energy,
    grad_energy,
    effective_rank,
    defect_floor,
    procrustes_rotation,
    aligned_target,
)
from .angle import (angle_defect, cosine_matrix, grad_angle_defect,
                    gram_offdiag_defect, grad_gram_offdiag_defect, offdiag_rms)
from .project import (project_nonneg, project_scaled_stiefel, polar_factor,
                      fractional_whiten, simlr_sparseness)
from .linalg import varimax, varimax_rotation
from .solve import nsa_flow, NSAResult, _nsa_flow_anchored, retract_anchored
from .target import retract_to_target
from .reconstruct import (GramOperator, nsa_flow_data, reconstruction_fidelity,
                          grad_reconstruction_fidelity, relax_into_nonneg)
from .signed import consolidate_supports, nsa_flow_signed, part_sparsity
from .subspace import (SubspaceAnchor, negative_mass, subspace_fidelity,
                       grad_subspace_fidelity)
from .layers import NSAFlowLinear, NSAFlowConv2d, NSAFlowLayer

__version__ = "3.12.1"


def __getattr__(name):
    # NSAFlow pulls in scikit-learn.  Importing it eagerly made `import
    # nsa_flow` import sklearn for every user -- including downstream packages
    # with a tested lazy-import contract (pysimlr) -- for an estimator most
    # calls never touch.  PEP 562: resolve it on first access instead.
    if name == "NSAFlow":
        from .sklearn import NSAFlow
        return NSAFlow
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    # energy
    "gram", "stiefel_defect", "stiefel_defect_normalised", "grad_stiefel_defect",
    "fidelity", "grad_fidelity", "energy", "grad_energy",
    "effective_rank", "defect_floor",
    "procrustes_rotation", "aligned_target",
    # orthogonality (as against orthonormality)
    "angle_defect", "cosine_matrix", "grad_angle_defect",
    "gram_offdiag_defect", "grad_gram_offdiag_defect", "offdiag_rms",
    # projections & rotations
    "project_nonneg", "project_scaled_stiefel", "polar_factor", "fractional_whiten", "simlr_sparseness",
    "varimax", "varimax_rotation",
    # solver
    "nsa_flow", "NSAResult", "_nsa_flow_anchored", "retract_anchored",
    "retract_to_target",
    "nsa_flow_data", "reconstruction_fidelity", "grad_reconstruction_fidelity",
    "relax_into_nonneg", "GramOperator",
    # signed lifting: V = V+ - V-, both lobes sparse
    "consolidate_supports", "part_sparsity",
    # sign-blind fidelity, for signed targets
    "SubspaceAnchor", "negative_mass", "subspace_fidelity",
    "grad_subspace_fidelity",
    # experimental; see nsa_flow/signed.py -- prefer nsa_flow_data
    "nsa_flow_signed",
    # layers
    "NSAFlowLinear", "NSAFlowConv2d", "NSAFlowLayer",
    # scikit-learn estimator
    "NSAFlow",
    "__version__",
]
