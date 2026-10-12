"""Placeholder for Exact Diagonalization (deliberately not implemented in v0.1).

The architecture reserves this package so that ED can be added without touching
the existing modules (PRD Secs. 18-19).  See ``README.md`` in this directory for
the intended interface and the benchmarks it must reproduce.
"""

from __future__ import annotations

__all__ = ["NOT_IMPLEMENTED_MESSAGE", "benchmarks"]

NOT_IMPLEMENTED_MESSAGE = (
    "Exact Diagonalization is out of scope for version 0.1 of this framework "
    "(PRD Sec. 18).  The semiclassical benchmarks it will be compared against "
    "are available from qih.ed.benchmarks()."
)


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
