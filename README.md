# quantum-ising-honeycomb (`qih`)

A reproducible mini-framework in Python for the **spin-1/2 antiferromagnetic
transverse-field Ising model (AF-TFIM) on the honeycomb lattice**, built on the
spin-coherent-state path integral: a two-sublattice saddle point plus Gaussian
(one-loop) fluctuations around it. Standard textbook treatments of the method are
A. Auerbach, *Interacting Electrons and Quantum Magnetism* (Springer, 1994) and
E. Fradkin, *Field Theories of Condensed Matter Physics* (2nd ed., Cambridge, 2013).

The code accompanies an undergraduate monograph (UFAM). Every implemented
expression is written out in the docstring of the function that evaluates it.

---

## 1. Scientific objective

Evaluate numerically, and make reusable, the analytical results of the
coherent-state theory:

1. The two-sublattice saddle point (saddle-point equations, finite-`h` instability line);
2. The canted-Néel → transverse-polarized transition and the semiclassical
   critical field `Ω_c^(0) = 3J`, with the closed form at `h = 0`;
3. The two Gaussian excitation branches `ω_±(k)` and their closed form at `h = 0`;
4. The honeycomb geometry and its structure factor `γ_k`;
5. The Brillouin-zone integrals of the one-loop theory: free energy, entropy,
   specific heat, magnetizations and susceptibilities on the fixed `T = 0` saddle;
6. **Exact Diagonalization** of the model Hamiltonian on periodic honeycomb clusters up to
   24 sites (`src/qih/ed/`, added after v0.1), with the finite-cluster
   counterparts of the saddle-point benchmarks for direct comparison.
7. **Quantum Monte Carlo** (Suzuki–Trotter + Wolff clusters, `h = 0`) on
   periodic clusters up to 288 sites (`src/qih/monte_carlo/`, added after
   v0.1): Binder-cumulant estimate of `Ω_c` with explicit control of the
   Trotter, finite-size and statistical errors, validated against ED.

## 2. Physical model

Model Hamiltonian:

$$\mathcal{H} = J\sum_{\langle i,j\rangle}\sigma^z_i\sigma^z_j - h\sum_i\sigma^z_i - \Omega\sum_i\sigma^x_i,\qquad J>0.$$

The honeycomb lattice is bipartite (sublattices `A`, `B`) with coordination
number `z = 3`.

## 3. Conventions

| Convention | Value | Where |
| --- | --- | --- |
| Spin operators | **Pauli matrices**, not `S = σ/2` | `qih.model.parameters` |
| Units | `ħ = k_B = 1`; energies in units of `J` | `qih.model.parameters` |
| Extensive quantities | reported **per lattice site** (the cell holds 2 sites) | `qih.thermodynamics` |
| Control parameters | `Ω/J`, `h/J`, `T/J` | PRD Sec. 11.1 |
| Nearest-neighbour vectors | `δ₁ = a(0,1)`, `δ₂ = a(√3/2,−1/2)`, `δ₃ = a(−√3/2,−1/2)` | `qih.lattice.honeycomb` |
| `a` | **nearest-neighbour distance**, not the primitive-vector length | `qih.lattice.honeycomb` |
| Primitive vectors | `a₁ = δ₁−δ₂`, `a₂ = δ₁−δ₃`, both of length `√3 a` | module docstring |
| `K` point | `(4π/(3√3 a), 0)`, so that `γ_K = 0` | `qih.lattice.honeycomb` |
| `M` point | `b₂/2`, giving `\|γ_M\| = 1` | `qih.lattice.honeycomb` |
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

# Saddle point at h = 0, Omega = 1
result = solve_saddle_point(J=1.0, h=0.0, Omega=1.0)
result.m_staggered            # 0.9428...  = sqrt(1 - (1/3)^2)
result.m_transverse           # 0.3333...  = Omega/(3J)

# Compare against the closed form
reference = analytic_saddle_point_h0(1.0, 1.0)
abs(result.m_staggered - reference.m_staggered) < 1e-8   # True

# Excitation branches along Gamma-K-M-Gamma
lattice = HoneycombLattice()
path = high_symmetry_path(lattice, ("Gamma", "K", "M", "Gamma"), points_per_segment=200)
bands = dispersion(path.k_points, saddle=result, lattice=lattice)

# One-loop thermodynamics per site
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
│   ├── model/            parameters + classical energy eps_cl and its derivatives
│   ├── lattice/          honeycomb geometry, gamma_k, Brillouin zone
│   ├── saddle_point/     solver, analytic h=0, sweeps, instability line
│   ├── spin_wave/        Gaussian couplings and branches, gap, velocity
│   ├── thermodynamics/   BZ integration, F, S, C_V, V_eff, fixed-saddle curves
│   ├── eft/              effective-field theory of the same model (published references in the docstrings)
│   ├── io/               result tables with metadata
│   ├── visualization/    plotting only — no physics
│   ├── ed/               Exact Diagonalization on periodic clusters (see its README)
│   ├── monte_carlo/      Quantum Monte Carlo, Suzuki-Trotter + Wolff, h = 0 (see its README)
│   ├── dmrg/, ipeps/     reserved; READMEs with scope and references
│   └── cli.py
├── api/                  HTTP API (FastAPI) around the framework, with its own tests
├── web/                  React frontend that calls the API (served by nginx)
├── infra/aws/            CloudFormation + deploy/destroy scripts for AWS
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

| # | Assertion | Origin |
| --- | --- | --- |
| 1 | `z = 3` | honeycomb geometry |
| 2 | `\|γ_Γ\| = 3` | structure factor |
| 3 | `\|γ_K\| = \|γ_K'\| = 0` | structure factor |
| 4 | `Ω_c = 3` at `J = 1`, `h = 0` | semiclassical critical field `Ω_c = zJ` |
| 5 | `m_s = 1` at `Ω = 0` | closed-form `h = 0` order parameter |
| 6 | `m_s = 0` at `Ω = 3J` | closed-form `h = 0` order parameter |
| 7 | polarized regime for `Ω > 3J` | `h = 0` saddle point |
| 8 | two branches `ω_∓(k)` | Gaussian dispersion |

Beyond those it checks: the numeric solver against the closed form across
`Ω/J`; that the returned angles are a *minimum* of `ε_cl`, not just a
stationary point; `α_A = α_B = zJ` at `h = 0` and `α_μ = Ω/s_μ`; the
Dirac-like degeneracy `ω_D = 6J` at `K`, `K'`; the gap exponent
`Δ ∝ |Ω−Ω_c|^{1/2}` and `ξ ∝ (3J−Ω)^{−1/2}`; the parametric instability line
against its eliminated form *and* against the Hessian condition on the uniform
solution; BZ-quadrature convergence; the closed-form entropy and specific heat
against numerical `−∂F/∂T` and `−T ∂²F/∂T²`; `C_V ∼ e^{−Δ/T}` in the gapped
phase; and `C_V ∝ T²` with the analytic amplitude at the Gaussian quantum
critical point.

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
| `06_verificacao_simbolica.ipynb` | SymPy proofs of the algebraic identities behind the classical energy, the saddle-point equations, the Gaussian couplings and spectrum, the Berry overlap, the sublattice rotation and the Trotter couplings (same checks as `tests/test_symbolic_identities.py`) |

Each notebook states its parameters, resolution, range and numerical method in
its first cell; no result depends on hidden global state (PRD Sec. 11.3).

## 9. Web interface and HTTP API

The framework can be used from the browser. `api/` wraps it in a FastAPI
service (saddle point, phase diagram, transverse-field scan, Gaussian dispersion
and fixed-saddle thermodynamics; quantum Monte Carlo is not exposed) and `web/`
is a React app that plots the results. The thermodynamic
curves are kept in an appendix tab.

```bash
docker compose up -d --build api web
# web app:      http://localhost:8080
# API + docs:   http://localhost:8000/docs
docker build -f api/Dockerfile --target test -t qih-api:test . && docker run --rm qih-api:test   # API tests
```

For frontend development, run the API container and then `npm install && npm run dev`
inside `web/` (Vite on http://localhost:5173, `/api` forwarded to port 8000).

`scripts/validate_api.py` checks a running API against the result tables in
`results/` (thermodynamic curves, instability line, dispersion, order
parameters); every quantity agrees to round-off.

**AWS.** `infra/aws/` holds the CloudFormation templates and the scripts that
put the same platform online: the site on S3 + CloudFront and the API on AWS
Lambda (container image run by the Lambda Web Adapter) under `/api/*` of the
same distribution. `infra/aws/deploy.sh` builds, pushes and deploys
(`BUDGET_EMAIL=... ` adds a monthly cost alert); `infra/aws/destroy.sh` removes
everything.

## 10. What is analytical and what is numerical

**Closed-form (evaluated exactly):**

* `sin θ = Ω/(zJ)`, `m_s = √(1−(Ω/3J)²)`, `m_x = Ω/(3J)` at `h = 0`;
* the semiclassical critical field `Ω_c^(0) = zJ = 3J`;
* the instability line `Ω_c = zJ s³`, `h_c = zJ c(1+s²)`;
* the fluctuation couplings `α_A, α_B, K`;
* the branch formula `ω_±²(k)` and its `h = 0` form;
* the gap `Δ = 2√(9J²−Ω²)` and `ω_D = 6J` at `K, K'`;
* the velocity `v = 3Jas` and the correlation length `ξ = v/Δ`;
* the entropy and specific-heat integrands;
* the critical amplitude `C_V/A = 3ζ(3)k_B³T²/(πv_c²)`.

**Numerical:**

* the saddle point at **finite `h`**, where there is no closed form:
  a multi-start minimisation of `ε_cl` polished by a root finder on
  the saddle-point equations (the global minimum is selected, and the Hessian eigenvalues are
  reported);
* every Brillouin-zone average `⟨·⟩_BZ` of the one-loop thermodynamics and the effective potential,
  by uniform quadrature — this is the only approximation in the thermodynamics;
* `Ω_c` *estimated from a sweep* (`TransverseFieldScan.estimated_critical_field`),
  reported next to the analytic `zJ` rather than replacing it;
* the optional finite-difference `S = −∂F/∂T` and `C_V = −T ∂²F/∂T²`, offered as
  a cross-check of the closed forms (`method="numeric"`);
* the one-loop effective potential `V_eff(θ)`, whose BZ integral has no
  closed form.

**Exact (numerical, beyond the saddle point):** `qih.ed` diagonalises the
many-body Hamiltonian on periodic clusters (`N = 8, 12, 18, 24`) by Lanczos on a
matrix-free operator and reports `e_0`, `E_1 - E_0`, `sqrt(<m_s^2>)`, the Binder
cumulant, `m_x`, `S(k)` and the fidelity susceptibility next to the
saddle-point benchmarks (`qih.ed.benchmarks()`). See
`src/qih/ed/README.md` for the finite-size caveats.

**Stochastic (numerical, beyond the saddle point):** `qih.monte_carlo` simulates
the model Hamiltonian at `h = 0` on clusters up to `N = 288` (Suzuki–Trotter image of the
sublattice-rotated ferromagnet, Wolff clusters, binning/jackknife errors) and
locates `Ω_c` by Binder-cumulant crossings with `β = 2L`; the Trotter error is
removed by extrapolation in `Δτ²` (`scripts/plot_qmc_trotter.py`). Validated
against the exact thermal trace of the model Hamiltonian on small clusters. See
`src/qih/monte_carlo/README.md`.

**Not implemented:** DMRG (optional) and iPEPS (future work, references in
`src/qih/ipeps/README.md`).

## 11. Scope caveats

* `Ω_c^(0) = 3J` is the **semiclassical** critical field, not the exact
  many-body value: quantum fluctuations renormalize both `Ω_c` and the exponents. The saddle-point exponents obtained
  here, `β_sp = ν_sp = 1/2`, are mean-field values; the
  true quantum critical point belongs to the 3D Ising universality class.
* Within the two-sublattice manifold there is **no intermediate phase**
  (the Landau coefficient `B_eff = zJ(1+s²)/16` is positive). Any intermediate phase found by controlled numerics
  would be a genuinely correlation-driven effect beyond this description.
* The `h = 0` closed forms assume the canted Néel
  background. Above `Ω_c` the code evaluates the general Gaussian dispersion on the
  polarized background instead, and says so in the docstrings.

## License

MIT — see [LICENSE](LICENSE).
