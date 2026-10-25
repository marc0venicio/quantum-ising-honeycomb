# `qih.dmrg` — Density-Matrix Renormalization Group (reserved, optional)

**Status: not implemented.** Decision of 2026-10-25: DMRG is an *optional*
cross-check, to be attempted only after Exact Diagonalization (`qih.ed`) and
Quantum Monte Carlo (`qih.monte_carlo`) are complete.

Intended use: ground-state energy and `m_s(Ω)` on honeycomb **cylinders**
(periodic around the circumference, open along the length) of circumference
4-6 unit cells, through an established library (e.g. TeNPy) rather than a
home-grown implementation. The scientific work is the convergence study in
bond dimension and the extrapolation in circumference; both must be reported.

Reference: U. Schollwöck, *The density-matrix renormalization group in the age
of matrix product states*, Ann. Phys. **326**, 96 (2011) (article ref. [7]).
