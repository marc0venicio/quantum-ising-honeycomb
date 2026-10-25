# `qih.ipeps` — infinite Projected Entangled-Pair States (reserved, future work)

**Status: not implemented, and deliberately so.** Decision of 2026-10-25: iPEPS
stays outside the scope of the monograph and is documented here as future
work. The limiting factor is not hardware — bond dimensions `D ≤ 4` run on a
desktop — but the method itself: honeycomb-to-square mapping, corner-transfer-
matrix environments, gradient optimisation and the convergence study in `D`
and `χ` are weeks of specialised work with sparsely documented libraries.

## Why the article mentions it

Article Sec. XIV proposes the comparison chain `Ω_c^CSPI ↔ Ω_c^ED ↔ Ω_c^iPEPS`
(Eq. (123)): iPEPS works directly in the thermodynamic limit, so it is the
natural partner of the semiclassical theory for the *infinite* lattice, where
ED is limited to small clusters and QMC needs finite-size extrapolation.

## What a future implementation would need

1. **Lattice mapping.** A honeycomb unit cell (two sites) becomes one site of a
   square-lattice PEPS ("brick-wall" mapping), or a honeycomb PEPS with
   three-leg tensors is used directly.
2. **Ansatz.** Two tensors (sublattices A/B) with physical dimension 2 and bond
   dimension `D`; `D = 2, 3` reproduces the 2008 level, `D = 4-6` is the
   modern standard for the TFIM.
3. **Environment.** Corner-transfer-matrix renormalisation group (CTMRG) with
   environment dimension `χ` up to a few hundred; convergence in `χ` must be
   demonstrated for every `D`.
4. **Optimisation.** Either imaginary-time "simple/full update" or direct
   variational minimisation of the energy with automatic differentiation
   (the current best practice).
5. **Observables.** `e_0`, `m_s`, `m_x` as functions of `Ω`; `Ω_c` from the
   vanishing of `m_s` extrapolated in `D`; comparison with Eqs. (119)-(121).

## Hardware for a serious study (for the record)

`D ≤ 4`: any modern desktop (the author's Ryzen 5 3500X / 16 GB is enough).
`D = 6-8`: 12-16 cores, 64 GB RAM; a GPU only helps with double-precision
capability and ≥ 24 GB (RTX 4090 / A100 class), not a consumer card.

## References to read first (verify every DOI before citing)

* J. Jordan, R. Orús, G. Vidal, F. Verstraete, J. I. Cirac, *Classical
  simulation of infinite-size quantum lattice systems in two spatial
  dimensions*, Phys. Rev. Lett. **101**, 250602 (2008) — the original iPEPS
  paper, applied to the transverse-field Ising model (article ref. [9]).
* R. Orús, *A practical introduction to tensor networks: Matrix product states
  and projected entangled pair states*, Ann. Phys. **349**, 117 (2014)
  (article ref. [8]).
* T. Nishino, K. Okunishi, *Corner transfer matrix renormalization group
  method*, J. Phys. Soc. Jpn. **65**, 891 (1996) — CTMRG.
* R. Orús, G. Vidal, *Simulation of two-dimensional quantum systems on an
  infinite lattice revisited: Corner transfer matrix for tensor contraction*,
  Phys. Rev. B **80**, 094403 (2009).
* H. C. Jiang, Z. Y. Weng, T. Xiang, *Accurate determination of tensor network
  state of quantum lattice models in two dimensions*, Phys. Rev. Lett. **101**,
  090603 (2008) — simple update.
* P. Corboz, *Variational optimization with infinite projected entangled-pair
  states*, Phys. Rev. B **94**, 035133 (2016).
* L. Vanderstraeten, J. Haegeman, P. Corboz, F. Verstraete, *Gradient methods
  for variational optimization of projected entangled-pair states*, Phys. Rev.
  B **94**, 155123 (2016).
* H.-J. Liao, J.-G. Liu, L. Wang, T. Xiang, *Differentiable programming tensor
  networks*, Phys. Rev. X **9**, 031041 (2019) — automatic differentiation
  for iPEPS.

Candidate libraries (unverified for this project): `peps-torch` (PyTorch,
AD-based), `variPEPS` (JAX), `YASTN`/`yastn.tn.fpeps` (symmetric tensors).
