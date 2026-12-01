# What next — decision memo (updated 2026-12-01, v3.10.0)

## Done since the 2026-09-19 memo
- **Projected subspace step in L-BFGS-B (2026-12-01, v3.10.0):** `_subspace_min_tensor`
  (`nsa_flow/lbfgsb.py`) and `lbfgsb_direction_core` (`nsa_flow/_native/lbfgsb_cpu.cpp`) now project
  the subspace minimiser onto the box and keep it when the step from `x` is a descent direction,
  otherwise fall back to the truncated step (Morales & Nocedal 2011, "Remark on Algorithm 778:
  L-BFGS-B"). With a lower bound the truncated step stopped at the first bound met, so the active
  set grew by about 17 coordinates per iteration when about 10,000 had to be added. Measured on 29
  non-negative retraction solves saved from a `pysimlr` fit (TCGA breast cancer, 8,000 features per
  view, rank 5): old Python path 57.8 s and 3,538 iterations, new native path 1.9 s and 400
  iterations; answers agree to 8.9e-6 relative, zero patterns identical except one entry in one
  solve, all 29 stop on the stationarity certificate; the largest solve (16000 x 5) went from 602 to
  12 iterations. On 180 synthetic cold-start non-negative problems (p 60 to 16000, k 3 to 8,
  w 0.2/0.5/0.9, anchor and subspace fidelity) final energies differ by at most 8e-4 upward in 11
  problems and are lower in 23; total iterations 134,916 -> 119,624 (native). New test
  `tests/test_projected_subspace_step.py` (16000 x 5, subspace fidelity, w=0.9: 458 iterations in
  Python, 453 native, `grad_map` stop; the v3.9.0 step hit `max_iter` at 1994). The native kernel
  must be rebuilt to pick up the C++ change: `python setup.py build_ext --inplace` or reinstall.
  Test changes: `tests/test_native_parity.py::test_direction_parity_20_random_states` bound went
  from `1e-11` to `max(1e-11, 16 * eps * cond(N))` (one random state has an ill-conditioned subspace
  system; Python and C++ agree to 1.8e-7 on a step of size 5e9). `nsa-flow-bench check` now has
  `--info-tol` (default 1e-2) for estimates with `expect == "info"`; gated estimates keep
  `--tol` 1e-3. Reason: `fa_sim_n300|factor_analysis|hofmann|NSA rotation` is a signed rotation
  that moves -0.000698 -> -0.001714 on Python 3.12 on one Mac and matches on Python 3.13 on
  another (same torch 2.13.0), also on unmodified v3.9.0; the stored value is unchanged.
  `baseline_smoke.json` entry `noise|module_recovery|stability|NSA nonneg (multistart) w=0.5`
  changed from -0.009746 to -0.011639 (null-expected estimate on pure noise; the non-convex
  multistart reaches a different, equally valid optimum).
- **On-device GPU execution & D2H scalar-sync elimination (2026-11-03, v3.6.0):** exposed
  `device=None` and `dtype=None` across `nsa_flow`, `nsa_flow_data`, `nsa_flow_signed`, and
  `_nsa_flow_anchored` (`coerce_tensor` in `nsa_flow/diagnostics.py`, including MPS `float64`
  coercion and `float16`/`bfloat16` pure-PyTorch dispatch); eliminated intermediate host copies
  and per-step D2H scalar syncs (`torch.topk` replacing `torch.nonzero` in `_cauchy_point`,
  batched curvature/Wolfe/certificate checks in `lbfgsb.py`, branchless BB & `finfo.tiny` guards
  in `optim.py`, de-synced `_smooth_descent` in `reconstruct.py`, fused `jacobi_eigh` sweep norms
  and accelerator subspace iteration for `p > 512` Gram matrices in `linalg.py`); added 47 device
  and transfer-free tests in `tests/test_device.py` (508 total assertions passing) and multi-scale
  CPU vs MPS benchmark (`experiments/bench_device_performance.py`).
- **Manuscript audit, sync & Rmd deprecation (2026-11-01, v3.5.2):** reconciled `paper/nsaflow.tex`
  with `v3.5.1` code and `nsa_flow.bench` findings (removed Tecator Conclusion contradiction,
  replaced ADNI RF explanation with PCA-rotated axis-alignment control, aligned Eq. 4 with
  monotone Armijo `_spg`, updated matched-multistart module-recovery and oblique FA rotation
  metrics, qualified un-nested fixed-$k$ Prostate and 9-outcome cognitive battery claims, synced
  461-test count plus Orthogonal Varimax / Kaiser escape / `simlr_sparseness` documentation),
  deprecated legacy `paper/nsa_flow.Rmd` (`rmd-paper` in `Makefile`), and rebuilt `paper/nsaflow.pdf`.
- **Quantile-sparseness tie-breaking & Hadamard saddle escape (2026-11-01, v3.5.1):** fixed
  rank-1 collapse on tied/Hadamard bases in `simlr_sparseness` and `_resolve_column_sign_gauge`
  (`nsa_flow/project.py`), added Kaiser 2-column Givens saddle escape in `varimax_rotation`
  (`nsa_flow/linalg.py`), switched post-solve support selection in `solve.py`, `reconstruct.py`,
  and `signed.py` to `alg="hard"` (preventing `float32` soft-shrunk false stationarity), and
  added 5 regression tests in `tests/test_solver.py`.
- **A. Native kernel (CPU):** fused C++ L-BFGS-B iteration shipped v3.2.0–3.3.2 (6–11×,
  energy parity < 1e-12, `NSA_FLOW_DISABLE_NATIVE=1` falls back). Plan: `docs/NATIVE_KERNEL_PLAN.md`.
  Not done: a fused MPS/CUDA path (dispatch-bound, ~3 ms/gradient on MPS).
- **B. Nested CV of `w`, `k`:** `experiments/nested_cv.py` (`make nested`), equally tuned
  baselines, tests in `tests/test_nested_cv_no_leak.py`. Result (README §Evaluation): the ADNI
  CDRSB forest effect survives (+0.147 [0.078, 0.216]); the Golub gain does not (+0.03, CI
  includes 0). Paper abstract/results/limitations updated to say so.
- Makefile: `make nested`, `make speed`.

- **Ground-truth module benchmarks (2026-10-19):** null controls, Tecator contiguity,
  20 Newsgroups, METABRIC (`experiments/null_controls.py`, `tecator_contiguity.py`,
  `newsgroups_modules.py`, `metabric_modules.py`). NSA recovers planted structure and is not
  fooled by noise, but only ties k-means/NMF on real data (README §Evaluation).

## Open
0. **Benchmarks now live in `nsa_flow.bench`** (`nsa-flow-bench`, `make bench`; docs/BENCHMARKING.md). Standard run
   findings: ADNI forest gain survives nested CV; Golub does not; Tecator loses under forests; signed consolidated NSA
   loses to k-means on module recovery, the non-negative mode (`mode="data"`) is competitive. Follow-ups: (a) a
   non-negative *consolidated* mode; (b) choose `w` by stability for module tasks; (c) real pathway truth (MSigDB
   hallmark) instead of hand-typed lists; (d) port rapid_primary_benchmarks, benchmark_new_public_data,
   speed_vs_pca, adni_cdrsb_repeated, then shim them (PPMI is excluded: not public, not reproducible); (e) Golub point estimate differs
   from the earlier standalone script (+0.016 vs +0.032, both CIs include 0): cause not identified.
1. **Claims not yet nested-CV'd:** Prostate (0.824 vs 0.805), the 9-outcome cognitive battery,
   and trinary-diagnosis AUC (now explicitly qualified as fixed-$k$ single-setting benchmarks in
   `paper/nsaflow.tex`; Tecator's nested-CV linear parity and forest loss are now reconciled
   throughout `paper/nsaflow.tex`). Each remaining claim needs the nested-CV harness or should be cut.
2. **Replication:** ADNI is one restricted-access cohort. Replicate on public data only (PPMI is excluded: not public, not
   reproducible); NHANES and the public benchmarks in `nsa_flow.bench` are the replication tier.
3. **True orthogonal NMF** baseline (multiplicative updates) — current NMF baseline is plain NMF;
   k-means features covers the disjoint extreme.
4. Golub at full grid / more splits if the NSA grid is wanted at parity with ADNI (~20 min).
5. float32 `tol`/`patience`; MPS Jacobi eigensolver speed at n>200 (only if an MPS use case exists).
6. Remove `torch_lbfgs` at v4.0.
