"""Exact Diagonalization of article Eq. (1) on periodic honeycomb clusters.

Added after v0.1 as the first controlled numerical method of the framework
(PRD Secs. 18-19 reserved this package).  See ``README.md`` in this directory.

The semiclassical benchmarks the ED results are compared against are still
available from :func:`benchmarks` (article Eqs. (119)-(122)).
"""

from __future__ import annotations

from .cluster import SUGGESTED_CLUSTERS, HoneycombCluster
from .hamiltonian import IsingHamiltonian, bond_energies, spin_configurations
from .solver import (
    EDScan,
    ExactDiagonalization,
    GroundStateResult,
    load_ed_scan,
    scan_transverse_field_ed,
)

__all__ = [
    "SUGGESTED_CLUSTERS",
    "EDScan",
    "ExactDiagonalization",
    "GroundStateResult",
    "HoneycombCluster",
    "IsingHamiltonian",
    "benchmarks",
    "bond_energies",
    "load_ed_scan",
    "scan_transverse_field_ed",
    "spin_configurations",
]


def benchmarks(J: float = 1.0, Omega: float = 1.0, z: int = 3) -> dict[str, float]:
    """Saddle-point predictions an ED calculation must be compared against.

    Article Eqs. (119)-(122), at ``h = 0``:

    * ``Omega_c = 3J``                     (Eq. (119))
    * ``m_s = sqrt(1 - (Omega/3J)^2)``     (Eq. (120))
    * ``m_x = Omega / (3J)``               (Eq. (121))
    * ``Delta = 2 sqrt(9 J^2 - Omega^2)``  (Eq. (122))

    Returns
    -------
    Mapping of benchmark name to value, for the given ``Omega``.
    """
    from ..saddle_point.solver import analytic_saddle_point_h0, critical_transverse_field
    from ..spin_wave.dispersion import band_touching_energy, excitation_gap

    reference = analytic_saddle_point_h0(J, Omega, z)
    return {
        "Omega_c": critical_transverse_field(J, z),
        "m_staggered": reference.m_staggered,
        "m_transverse": reference.m_transverse,
        "gap": excitation_gap(J, Omega, z),
        "dirac_energy": band_touching_energy(J, z),
    }
