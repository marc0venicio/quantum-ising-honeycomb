"""qih — Quantum Ising on the Honeycomb lattice.

A reproducible mini-framework for the spin-1/2 **antiferromagnetic
transverse-field Ising model** on the honeycomb lattice, built on the
spin-coherent-state path integral: a two-sublattice saddle point plus Gaussian
fluctuations around it (see, e.g., A. Auerbach, *Interacting Electrons and
Quantum Magnetism*, Springer, 1994; E. Fradkin, *Field Theories of Condensed
Matter Physics*, 2nd ed., Cambridge, 2013).

Hamiltonian:

.. math::

    \\mathcal{H} = J\\sum_{\\langle i,j\\rangle}\\sigma^z_i\\sigma^z_j
                 - h\\sum_i \\sigma^z_i - \\Omega\\sum_i \\sigma^x_i,
    \\qquad J > 0,\\; z = 3.

Conventions: Pauli matrices (not ``S = sigma/2``), ``hbar = k_B = 1``, energies
in units of ``J``, all extensive quantities reported **per lattice site**.

Layout
------
``qih.model``           parameters, the classical energy eps_cl and its derivatives
``qih.lattice``         honeycomb geometry, ``gamma_k``, Brillouin zone
``qih.saddle_point``    two-sublattice saddle point, closed form at h = 0, instability line
``qih.spin_wave``       Gaussian excitation branches omega_pm, gap, velocity, correlation length
``qih.thermodynamics``  BZ integration, one-loop ``f``, ``S``, ``C_V``, effective potential, fixed-saddle curves
``qih.visualization``   plotting only — never computes physics
``qih.ed``              Exact Diagonalization of the model on periodic clusters
``qih.monte_carlo``     Quantum Monte Carlo, Suzuki-Trotter + Wolff clusters (h = 0)
"""

from __future__ import annotations

__version__ = "0.1.0"

from .lattice.brillouin import HighSymmetryPath, high_symmetry_path
from .lattice.honeycomb import HoneycombLattice
from .model.parameters import HONEYCOMB_COORDINATION_NUMBER, ModelParameters
from .saddle_point.solver import (
    SaddlePointResult,
    TransverseFieldScan,
    analytic_saddle_point_h0,
    classify_regime,
    critical_transverse_field,
    instability_line,
    scan_transverse_field,
    solve_saddle_point,
)
from .spin_wave.dispersion import (
    DispersionResult,
    band_touching_energy,
    closed_form_dispersion_h0,
    correlation_length,
    dispersion,
    excitation_gap,
    mode_velocity,
)
from .thermodynamics.integration import BrillouinZoneIntegrator, IntegrationConfig
from .thermodynamics.observables import (
    effective_potential,
    entropy,
    free_energy,
    ground_state_energy,
    scan_field,
    scan_temperature,
    specific_heat,
)

__all__ = [
    "__version__",
    "HONEYCOMB_COORDINATION_NUMBER",
    "BrillouinZoneIntegrator",
    "DispersionResult",
    "HighSymmetryPath",
    "HoneycombLattice",
    "IntegrationConfig",
    "ModelParameters",
    "SaddlePointResult",
    "TransverseFieldScan",
    "analytic_saddle_point_h0",
    "band_touching_energy",
    "classify_regime",
    "closed_form_dispersion_h0",
    "correlation_length",
    "critical_transverse_field",
    "dispersion",
    "effective_potential",
    "entropy",
    "excitation_gap",
    "free_energy",
    "ground_state_energy",
    "high_symmetry_path",
    "instability_line",
    "mode_velocity",
    "scan_field",
    "scan_temperature",
    "scan_transverse_field",
    "solve_saddle_point",
    "specific_heat",
]
