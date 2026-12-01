# `qih.monte_carlo` — Quantum Monte Carlo (Suzuki–Trotter + Wolff)

**Status: implemented** (decision of 2026-10-25, after `qih.ed`). Second
controlled numerical method of the framework; reaches clusters far beyond the
`N ≤ 26` of Exact Diagonalization at the price of statistical and Trotter
errors, both of which are controlled explicitly.

## Scope

`h = 0` only. The honeycomb torus is bipartite, so the unitary
`U = Π_{i∈B} σ^x_i` maps the model Hamiltonian onto the *ferromagnetic*
transverse-field Ising model

    H' = −J Σ_<ij> σ^z_i σ^z_j − Ω Σ_i σ^x_i ,

with every Boltzmann weight positive (no sign problem) and the Néel order
parameter `m_s` turned into the uniform magnetization. A
longitudinal field would become staggered under `U` and break the cluster
algorithm, so `h ≠ 0` is out of scope.

## Method (`trotter.py`, `kernels.py`)

1. **Suzuki–Trotter.** `β = M Δτ`, `x = ΔτΩ`. The partition function becomes an
   anisotropic classical Ising model on `N × M` spins with spatial coupling
   `K_s = ΔτJ` on the honeycomb bonds of each imaginary-time slice and
   temporal coupling `K_τ = ½ ln coth x` between consecutive slices (periodic
   in τ); the error is `O(Δτ²)`.
2. **Wolff clusters.** Bond activation `p = 1 − e^{−2K}` per direction. One
   *sweep* is a fixed number of clusters (`N M / ⟨cluster size⟩`, set at the
   end of thermalization). Measuring after a *state-dependent* number of
   clusters would bias the sample; this was caught by the single-spin test
   below.
3. **Estimators.** `⟨σ^x⟩ = coth 2x − s_τ s_{τ+1} / sinh 2x`,
   `e_zz = −(J/NM) Σ s s` (= `+J⟨σ^zσ^z⟩` per site of the model Hamiltonian),
   `e = e_zz − Ω m_x`. The order parameter is measured both *equal-time*
   (`⟨m_τ²⟩`, `⟨m_τ⁴⟩`: the thermal expectation values of `m_s²`, `m_s⁴`,
   comparable with ED) and *time-averaged* (`m = (1/M) Σ_τ m_τ`, lower
   variance; its Binder cumulant `U = 1 − ⟨m⁴⟩/3⟨m²⟩²` is the crossing
   estimator of `Ω_c`). Also `χ = βN(⟨m²⟩ − ⟨|m|⟩²)`.
4. **Errors (`statistics.py`).** Binning analysis (error at the largest bin
   size with ≥ 32 bins, `τ_int` reported) for means; bin-wise jackknife for the
   Binder cumulant and `χ`.
5. **Post-processing (`analysis.py`).** `binder_crossing` (interpolated
   crossing of consecutive sizes, uncertainty by resampling) and
   `extrapolate_trotter` (weighted fit `v₀ + c Δτ²`).

Implemented in Python + Numba (`kernels.py`, compiled once, cached in
`NUMBA_CACHE_DIR`). Independent `Ω` points of a scan run in separate processes
(`workers`).

## Validation (`tests/test_qmc.py`, `validation.py`)

* single spin `H = −Ωσ^x`: Trotter product exact for every `M`,
  `⟨σ^x⟩ = tanh βΩ`;
* Ising ring of `M` spins against the transfer-matrix `⟨ss'⟩`;
* `M = 1` is the classical honeycomb Ising model at `K = βJ`: compared with the
  exact thermal trace on a 2×2 cluster, and Binder cumulants of 4×4 / 6×6
  cross around `k_B T_c/J = 2/ln(2+√3) ≈ 1.519`;
* full simulation on the 2×2 cluster at `Ω = J, 2.5J`, three `Δτ`,
  extrapolated to `Δτ → 0`, against the **exact finite-temperature** values of
  the model Hamiltonian from the dense spectrum (`exact_thermal_reference`, `N ≤ 14`), which
  include the thermal admixture of the quasi-degenerate Néel doublet that a
  `T = 0` comparison would miss.

## Usage

```bash
qih qmc --cluster 6x6 --Omega 2 --beta 12 --delta-tau 0.1 --measurements 20000
qih qmc --cluster 6x6 --omega-min 1.5 --omega-max 2.7 --points 13 --workers 5 --output results/ --plot
python scripts/plot_qmc.py --clusters 4x4 6x6 8x8 10x10 12x12 --beta-factor 2 --delta-tau 0.1 \
    --omega-min 1.5 --omega-max 2.7 --points 13 --measurements 20000 --workers 5 \
    --ed results/ed_scan_N12.json results/ed_scan_N24.json --output results/
python scripts/plot_qmc_trotter.py --cluster 2x3 --Omega 2 --beta 12 --delta-taus 0.2 0.1 0.05 0.025
```

`plot_qmc.py` writes `qmc_scan_L<n1>x<n2>_dt<Δτ>.{csv,json}`, the Binder
crossings `qmc_crossings_dt<Δτ>.{csv,json}` and `qmc_scan.png` (energy,
`√⟨m_s²⟩`, `m_x` and Binder cumulant against ED and the saddle point); saved
tables are reloaded with `--load`. `plot_qmc_trotter.py` writes
`qmc_trotter.{csv,json,png}`.

Cost on a 6-core desktop (`Δτ = 0.1`, `β = 2L`, 20 000 sweeps per point):
`L = 4`: seconds; `L = 8` (`N = 128`, `M = 160`): about half a minute;
`L = 12` (`N = 288`, `M = 240`): a few minutes. A 13-point scan over
`L = 4…12` with 5 workers takes well under an hour.

## Error budget a reader must keep separate

* **Trotter** `O(Δτ²)`: run at least two `Δτ` or extrapolate
  (`scripts/plot_qmc_trotter.py`); at `Δτ = 0.1` the shift of `⟨m_s²⟩` near
  `Ω ≈ 2.5J` is about 0.015 on `N = 8`.
* **Finite size and finite temperature**: `β = cL` keeps the space-time
  aspect ratio fixed (`z = 1`), so Binder crossings of consecutive `L` drift
  towards `Ω_c` as `L → ∞`; a fixed `β` instead probes `T > 0`.
* **Statistics**: autocorrelation times of Wolff clusters are `τ_int ≈ 1`
  sweep in the whole range studied; the quoted errors come from binning and
  jackknife and are only meaningful after thermalization (≥ 10³ sweeps).

## References to verify (DOI) before citing

* M. Suzuki, Prog. Theor. Phys. 56, 1454 (1976) — Trotter decomposition of
  quantum spin systems.
* U. Wolff, Phys. Rev. Lett. 62, 361 (1989) — single-cluster algorithm.
* H. W. J. Blöte and Y. Deng, Phys. Rev. E 66, 066110 (2002) — cluster QMC of
  the transverse-field Ising model on several lattices; honeycomb critical
  field `Ω_c/J ≈ 2.1325` in the Pauli convention (check against the model Hamiltonian).
* H. Rieger and N. Kawashima, Eur. Phys. J. B 9, 233 (1999) — continuous-time
  cluster algorithm (the natural next step to remove the Trotter error).
* K. Binder, Z. Phys. B 43, 119 (1981) — fourth-order cumulant.
