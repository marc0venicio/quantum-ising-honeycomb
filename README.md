# quantum-ising-honeycomb (`qih`)

A reproducible mini-framework in Python for the **spin-1/2 antiferromagnetic
transverse-field Ising model (AF-TFIM) on the honeycomb lattice**, implementing
the spin-coherent-state path-integral theory of

> M. A. Neto, G. Rufo, S. Rufo, O. D. R. Salmon and J. R. Viana,
> *Spin-Coherent-State Path-Integral Theory of the Antiferromagnetic
> Transverse-Field Ising Model on the Honeycomb Lattice.*

Every implemented equation is traceable to a numbered equation of that article;
the docstrings carry the reference. Nothing that the article does not derive has
been invented here.

---

## 1. Scientific objective

Reproduce numerically, and make reusable, the analytical results of the article:

1. the two-sublattice saddle point, Eqs. (16)–(17);
2. the canted-Néel → transverse-polarized transition and the semiclassical
   critical field `Ω_c^(0) = 3J`, Eqs. (25)–(30);
3. the two Gaussian excitation branches `ω_±(k)`, Eq. (56), and their closed
   form at `h = 0`, Eqs. (60)–(61);
4. the honeycomb geometry and its structure factor `γ_k`, Eqs. (50)–(55);
5. the Brillouin-zone integrals of the one-loop theory, Eqs. (83)–(88);
6. **Exact Diagonalization** of Eq. (1) on periodic honeycomb clusters up to
   24 sites (`src/qih/ed/`, added after v0.1), with the finite-cluster
   counterparts of Eqs. (119)-(122) for direct comparison.
7. **Quantum Monte Carlo** (Suzuki–Trotter + Wolff clusters, `h = 0`) on
   periodic clusters up to 288 sites (`src/qih/monte_carlo/`, added after
   v0.1): Binder-cumulant estimate of `Ω_c` with explicit control of the
   Trotter, finite-size and statistical errors, validated against ED.

## 2. Physical model

Article Eq. (1):

$$\mathcal{H} = J\sum_{\langle i,j\rangle}\sigma^z_i\sigma^z_j - h\sum_i\sigma^z_i - \Omega\sum_i\sigma^x_i,\qquad J>0.$$

The honeycomb lattice is bipartite (sublattices `A`, `B`) with coordination
number `z = 3` (Eq. (3)).

## 3. Conventions

| Convention | Value | Where |
| --- | --- | --- |
| Spin operators | **Pauli matrices**, not `S = σ/2` | article Sec. II |
| Units | `ħ = k_B = 1`; energies in units of `J` | Sec. II |
| Extensive quantities | reported **per lattice site** (the cell holds 2 sites) | Eq. (83) |
| Control parameters | `Ω/J`, `h/J`, `T/J` | PRD Sec. 11.1 |
| Nearest-neighbour vectors | `δ₁ = a(0,1)`, `δ₂ = a(√3/2,−1/2)`, `δ₃ = a(−√3/2,−1/2)` | Eqs. (50)–(52) |
| `a` | **nearest-neighbour distance**, not the primitive-vector length | `qih.lattice.honeycomb` |
| Primitive vectors | `a₁ = δ₁−δ₂`, `a₂ = δ₁−δ₃`, both of length `√3 a` | module docstring |
| `K` point | `(4π/(3√3 a), 0)`, so that `γ_K = 0` | Eq. (55) |
| `M` point | `b₂/2`, giving `\|γ_M\| = 1` | derived from Eq. (53) |
| Sign of `m_s` | the solver always returns the branch with `m_s ≥ 0` | `qih.saddle_point.solver` |
| BZ quadrature | uniform half-step-shifted grid over the `b₁,b₂` parallelogram | `qih.lattice.brillouin` |

The shifted grid is the default because at `Ω = Ω_c` the lower branch vanishes at
`Γ` and the thermal integrand `ln(1−e^{−βω})` has an integrable logarithmic
singularity there; a Γ-centred grid would land exactly on it.

## 4. Installation

### With Docker (recommended — this is the reproducible path)

```bash
docker compose build
docker compose run --rm tests            # run the test suite
docker compose run --rm figures          # regenerate every table and figure into results/
docker compose run --rm qih --help       # the CLI
docker compose up jupyter                # notebooks at http://localhost:8888  (token: qih)
```

### Native (Python 3.11+)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,notebooks]"
pytest
```

## 5. Examples

```python
from qih import (
    HoneycombLattice, solve_saddle_point, analytic_saddle_point_h0,
    dispersion, high_symmetry_path, scan_transverse_field,
    free_energy, entropy, specific_heat,
)

# Saddle point at h = 0, Omega = 1 (article Eqs. (16)-(17))
result = solve_saddle_point(J=1.0, h=0.0, Omega=1.0)
result.m_staggered            # 0.9428...  = sqrt(1 - (1/3)^2), Eq. (27)
result.m_transverse           # 0.3333...  = Omega/(3J),        Eq. (28)

# Compare against the closed form
reference = analytic_saddle_point_h0(1.0, 1.0)
abs(result.m_staggered - reference.m_staggered) < 1e-8   # True

# Excitation branches along Gamma-K-M-Gamma (Eq. (56))
lattice = HoneycombLattice()
path = high_symmetry_path(lattice, ("Gamma", "K", "M", "Gamma"), points_per_segment=200)
bands = dispersion(path.k_points, saddle=result, lattice=lattice)

# One-loop thermodynamics per site (Eqs. (83), (87), (88))
f = free_energy(J=1.0, h=0.0, Omega=1.0, temperature=0.5)
f.classical, f.zero_point, f.thermal, f.total
```

### CLI

```bash
qih saddle-point     --J 1 --h 0 --Omega 1
qih phase-transition --J 1 --h 0 --omega-min 0 --omega-max 4 --points 500 \
                     --output results/ --format csv --format json --plot
qih dispersion       --J 1 --h 0 --Omega 1 --output results/ --plot
qih thermodynamics   --J 1 --h 0 --Omega 1 --t-min 0.05 --t-max 4 \
                     --points 121 --grid-size 128 --output results/ --plot
qih phase-boundary   --J 1 --output results/ --plot
qih ed               --J 1 --cluster 2x3 --points 31 --output results/ --plot
qih qmc              --J 1 --cluster 6x6 --Omega 2 --beta 12 --delta-tau 0.1 --measurements 20000
qih qmc              --J 1 --cluster 6x6 --omega-min 1.5 --omega-max 2.7 --points 13 \
                     --workers 5 --output results/ --plot
```

Every command accepts `--output` (directory), `--format` (`csv`, `json`, `npz`,
`all`; repeatable) and `--plot`. Result files carry the metadata needed to
reproduce them (parameters, ranges, resolutions, method, version, timestamp).

## 6. Project structure

```
quantum-ising-honeycomb/
├── pyproject.toml, README.md, LICENSE
├── Dockerfile, docker-compose.yml
├── src/qih/
│   ├── model/            parameters + classical energy      Eqs. (1), (14), (16)-(20)
│   ├── lattice/          honeycomb geometry, gamma_k, BZ    Eqs. (50)-(55), (84)
│   ├── saddle_point/     solver, analytic h=0, sweeps       Eqs. (16)-(17), (25)-(39)
│   ├── spin_wave/        Gaussian branches, gap, velocity   Eqs. (46)-(48), (56)-(76)
│   ├── thermodynamics/   BZ integration, F, S, C_V, V_eff   Eqs. (83)-(88), (96)-(100)
│   ├── io/               result tables with metadata
│   ├── visualization/    plotting only — no physics
│   ├── ed/               Exact Diagonalization on periodic clusters (see its README)
│   ├── monte_carlo/      Quantum Monte Carlo, Suzuki-Trotter + Wolff, h = 0 (see its README)
│   ├── dmrg/, ipeps/     reserved; READMEs with scope and references
│   └── cli.py
├── tests/                pytest suite (the acceptance criterion)
├── notebooks/            01..05 reproducible experiments; 06 symbolic (SymPy) verification
├── scripts/              figure/table generation
└── results/              generated output (git-ignored)
```

## 7. Running the tests

```bash
docker compose run --rm tests            # or: pytest
```

The suite encodes the minimum scientific tests of the PRD (Sec. 12):

| # | Assertion | Article |
| --- | --- | --- |
| 1 | `z = 3` | Eq. (3) |
| 2 | `\|γ_Γ\| = 3` | Eq. (54) |
| 3 | `\|γ_K\| = \|γ_K'\| = 0` | Eq. (55) |
| 4 | `Ω_c = 3` at `J = 1`, `h = 0` | Eq. (30) |
| 5 | `m_s = 1` at `Ω = 0` | Eq. (27) |
| 6 | `m_s = 0` at `Ω = 3J` | Eq. (27) |
| 7 | polarized regime for `Ω > 3J` | Sec. IV A |
| 8 | two branches `ω_∓(k)` | Eq. (56) |

Beyond those it checks: the numeric solver against the closed form across
`Ω/J`; that the returned angles are a *minimum* of Eq. (14), not just a
stationary point; `α_A = α_B = zJ` at `h = 0` (Eq. (58)) and `α_μ = Ω/s_μ`
(Eq. (49)); the Dirac-like degeneracy `ω_D = 6J` at `K`, `K'` (Eq. (71)); the gap
exponent `Δ ∝ |Ω−Ω_c|^{1/2}` (Eq. (68)) and `ξ ∝ (3J−Ω)^{−1/2}` (Eq. (111)); the
instability line against Eq. (39) *and* against the Hessian condition of
Eq. (B5); BZ-quadrature convergence; the closed-form entropy and specific heat
against numerical `−∂F/∂T` and `−T ∂²F/∂T²`; `C_V ∼ e^{−Δ/T}` in the gapped
phase (Eq. (90)); and `C_V ∝ T²` with the amplitude of Eq. (93) at the Gaussian
quantum critical point.

## 8. Reproducing the figures

```bash
docker compose run --rm figures                 # everything, into results/
# or individually:
python scripts/plot_phase_transition.py --J 1 --h 0 --omega-max 4.5 --points 451 --output results/
python scripts/plot_dispersion.py       --J 1 --h 0 --Omega 1 --output results/
python scripts/plot_thermodynamics.py   --J 1 --h 0 --Omega 1 --grid-size 128 --output results/
python scripts/plot_ed.py               --J 1 --clusters 2x2 2x3 3x3 --points 31 --one-loop --output results/
```

Or interactively through the notebooks (`docker compose up jupyter`):

| Notebook | Content |
| --- | --- |
| `01_saddle_point.ipynb` | `θ_A, θ_B` and `m_A, m_B`; numeric vs. analytic |
| `02_phase_transition.ipynb` | `m_s(Ω/J)` and the identification of `Ω_c/J = 3` |
| `03_honeycomb_brillouin_zone.ipynb` | lattice, sublattices, `δ_i`, BZ, `Γ, K, K', M` |
| `04_dispersion.ipynb` | `ω_±(k)` along `Γ–K–M–Γ` |
| `05_thermodynamics.ipynb` | `F(T)`, `S(T)`, `C_V(T)` |
| `06_verificacao_simbolica.ipynb` | SymPy proofs of the algebraic identities behind Eqs. (14)-(17), (46)-(49), (56)-(66), the Berry overlap, the sublattice rotation and the Trotter couplings (same checks as `tests/test_symbolic_identities.py`) |

Each notebook states its parameters, resolution, range and numerical method in
its first cell; no result depends on hidden global state (PRD Sec. 11.3).

## 9. What is analytical and what is numerical

**Closed-form (transcribed from the article, evaluated exactly):**

* `sin θ = Ω/(zJ)` and `m_s = √(1−(Ω/3J)²)`, `m_x = Ω/(3J)` — Eqs. (25)–(28);
* `Ω_c^(0) = zJ = 3J` — Eq. (30);
* the instability line `Ω_c = zJ s³`, `h_c = zJ c(1+s²)` — Eqs. (36)–(39);
* the fluctuation couplings `α_A, α_B, K` — Eqs. (46)–(48);
* the branch formula `ω_±²(k)` — Eq. (56), and its `h = 0` form Eqs. (60)–(61);
* the gap `Δ = 2√(9J²−Ω²)` — Eq. (66); `ω_D = 6J` at `K, K'` — Eq. (71);
* the velocity `v = 3Jas` — Eq. (75); `ξ = v/Δ` — Eqs. (109)–(110);
* the entropy and specific-heat integrands — Eqs. (87)–(88);
* the critical amplitude `C_V/A = 3ζ(3)k_B³T²/(πv_c²)` — Eq. (93).

**Numerical:**

* the saddle point at **finite `h`**, where the article gives no closed form:
  a multi-start minimisation of Eq. (14) polished by a root finder on
  Eqs. (16)–(17) (the global minimum is selected, and the Hessian eigenvalues are
  reported);
* every Brillouin-zone average `⟨·⟩_BZ` of Eqs. (83)–(88) and (99)–(100),
  by uniform quadrature — this is the only approximation in the thermodynamics;
* `Ω_c` *estimated from a sweep* (`TransverseFieldScan.estimated_critical_field`),
  reported next to the analytic `zJ` rather than replacing it;
* the optional finite-difference `S = −∂F/∂T` and `C_V = −T ∂²F/∂T²`, offered as
  a cross-check of the closed forms (`method="numeric"`);
* the one-loop effective potential `V_eff(θ)` — Eqs. (99)–(100) — whose BZ
  integral the article itself states must be evaluated numerically.

**Exact (numerical, beyond the article):** `qih.ed` diagonalises the
many-body Eq. (1) on periodic clusters (`N = 8, 12, 18, 24`) by Lanczos on a
matrix-free operator and reports `e_0`, `E_1 - E_0`, `sqrt(<m_s^2>)`, the Binder
cumulant, `m_x`, `S(k)` and the fidelity susceptibility next to the
saddle-point benchmarks of Eqs. (119)-(122) (`qih.ed.benchmarks()`). See
`src/qih/ed/README.md` for the finite-size caveats.

**Stochastic (numerical, beyond the article):** `qih.monte_carlo` simulates
Eq. (1) at `h = 0` on clusters up to `N = 288` (Suzuki–Trotter image of the
sublattice-rotated ferromagnet, Wolff clusters, binning/jackknife errors) and
locates `Ω_c` by Binder-cumulant crossings with `β = 2L`; the Trotter error is
removed by extrapolation in `Δτ²` (`scripts/plot_qmc_trotter.py`). Validated
against the exact thermal trace of Eq. (1) on small clusters. See
`src/qih/monte_carlo/README.md`.

**Not implemented:** DMRG (optional) and iPEPS (future work, references in
`src/qih/ipeps/README.md`).

## 10. Scope caveats

* `Ω_c^(0) = 3J` is the **semiclassical** critical field. The article is explicit
  (Sec. XV) that it is not the exact many-body value: quantum fluctuations
  renormalize both `Ω_c` and the exponents. The saddle-point exponents obtained
  here, `β_sp = ν_sp = 1/2` (Eqs. (32), (81), (112)), are mean-field values; the
  true quantum critical point belongs to the 3D Ising universality class.
* Within the two-sublattice manifold there is **no intermediate phase**
  (Eq. (118): `B_eff > 0`). Any intermediate phase found by controlled numerics
  would be a genuinely correlation-driven effect beyond this description.
* The `h = 0` closed forms (Eqs. (60)–(61), (66), (110)) assume the canted Néel
  background. Above `Ω_c` the code evaluates the general Eq. (56) on the
  polarized background instead, and says so in the docstrings.

## License

MIT — see [LICENSE](LICENSE).
