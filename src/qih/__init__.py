"""qih — Quantum Ising on the Honeycomb lattice.

A reproducible mini-framework for the spin-1/2 **antiferromagnetic
transverse-field Ising model** on the honeycomb lattice, following the
spin-coherent-state path-integral theory of

    M. A. Neto, G. Rufo, S. Rufo, O. D. R. Salmon and J. R. Viana,
    *Spin-Coherent-State Path-Integral Theory of the Antiferromagnetic
    Transverse-Field Ising Model on the Honeycomb Lattice*.

Hamiltonian (article Eq. (1)):

.. math::

    \\mathcal{H} = J\\sum_{\\langle i,j\\rangle}\\sigma^z_i\\sigma^z_j
                 - h\\sum_i \\sigma^z_i - \\Omega\\sum_i \\sigma^x_i,
    \\qquad J > 0,\\; z = 3.

Conventions: Pauli matrices (not ``S = sigma/2``), ``hbar = k_B = 1``, energies
in units of ``J``, all extensive quantities reported **per lattice site**.

Layout
------
``qih.model``           parameters and the classical energy, Eqs. (1), (14)
``qih.lattice``         honeycomb geometry, ``gamma_k``, Brillouin zone, Eqs. (50)-(55)
``qih.saddle_point``    two-sublattice saddle point, Eqs. (16)-(17), (25)-(30), (36)-(39)
``qih.spin_wave``       Gaussian excitation branches, Eqs. (46)-(48), (56), (60)-(66)
``qih.thermodynamics``  BZ integration and ``f``, ``S``, ``C_V``, Eqs. (83)-(88), (96)-(100)
``qih.visualization``   plotting only — never computes physics
``qih.ed``              Exact Diagonalization on periodic clusters (Eq. (1) exactly)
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
