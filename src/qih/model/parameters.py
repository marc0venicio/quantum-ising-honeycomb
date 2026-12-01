"""Physical parameters of the model.

Model Hamiltonian
-----------------

.. math::

    \\mathcal{H} = J \\sum_{\\langle i,j \\rangle} \\sigma^z_i \\sigma^z_j
                 - h \\sum_i \\sigma^z_i
                 - \\Omega \\sum_i \\sigma^x_i

Conventions
-----------
* The operators are **Pauli matrices**, not spin operators ``S = sigma/2``.  Numerical values of couplings must be compared with the
  literature keeping this in mind.
* ``hbar = 1`` and ``k_B = 1`` (natural units).
* Energies are measured in units of ``J``; the natural dimensionless control
  parameters are ``Omega/J``, ``h/J`` and ``T/J``.
* The honeycomb lattice is bipartite with sublattices ``A`` and ``B`` and
  coordination number ``z = 3``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

#: Coordination number of the honeycomb lattice.
HONEYCOMB_COORDINATION_NUMBER: int = 3


@dataclass(frozen=True, slots=True)
class ModelParameters:
    """Container for the parameters entering the model Hamiltonian.

    Parameters
    ----------
    J:
        Nearest-neighbour antiferromagnetic exchange, ``J > 0``.  Sets the
        energy unit.
    h:
        Longitudinal magnetic field (real, any sign), same units as ``J``.
    Omega:
        Transverse magnetic field, ``Omega >= 0``, same units as ``J``.
    spin:
        Spin length.  The closed-form results are derived for
        ``spin = 1/2`` in the Pauli-matrix convention; other values are accepted
        but only carried around as metadata (see :attr:`is_spin_half`).
    z:
        Coordination number.  Defaults to ``3`` (honeycomb).
    lattice_constant:
        Nearest-neighbour distance ``a`` used by the geometric module.  It only
        enters the spectrum through the dimensionless combination
        ``k * a`` and the mode velocity ``v = z J a s``.
    h_s:
        Staggered longitudinal field (default ``0``), coupling
        ``-h_s sum_{i in A} sigma^z_i + h_s sum_{j in B} sigma^z_j``.  Not part
        of the model Hamiltonian; it is the field conjugate to the Néel order
        parameter and is used to obtain ``m_s`` and ``chi_s`` as derivatives
        of the free energy (see :mod:`qih.thermodynamics.curves`).

    Notes
    -----
    The dataclass is frozen: use :meth:`with_` to derive modified copies, which
    keeps scans free of hidden global state (PRD Sec. 11.3).
    """

    J: float = 1.0
    h: float = 0.0
    Omega: float = 1.0
    spin: float = 0.5
    z: int = HONEYCOMB_COORDINATION_NUMBER
    lattice_constant: float = 1.0
    h_s: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.J) or self.J <= 0.0:
            raise ValueError(
                f"J must be a finite positive number (antiferromagnetic model), got {self.J!r}"
            )
        if not math.isfinite(self.h):
            raise ValueError(f"h must be a finite real number, got {self.h!r}")
        if not math.isfinite(self.Omega) or self.Omega < 0.0:
            raise ValueError(f"Omega must be finite and non-negative, got {self.Omega!r}")
        if not math.isfinite(self.spin) or self.spin <= 0.0:
            raise ValueError(f"spin must be a finite positive number, got {self.spin!r}")
        if int(self.z) != self.z or self.z <= 0:
            raise ValueError(f"z must be a positive integer, got {self.z!r}")
        if not math.isfinite(self.lattice_constant) or self.lattice_constant <= 0.0:
            raise ValueError(
                f"lattice_constant must be finite and positive, got {self.lattice_constant!r}"
            )
        if not math.isfinite(self.h_s):
            raise ValueError(f"h_s must be a finite real number, got {self.h_s!r}")

    # -- derived quantities -------------------------------------------------

    @property
    def is_spin_half(self) -> bool:
        """True when the parameters match the spin-1/2 case solved analytically."""
        return math.isclose(self.spin, 0.5, rel_tol=0.0, abs_tol=1e-12)

    @property
    def critical_transverse_field(self) -> float:
        """Semiclassical critical transverse field at ``h = 0``.

        :math:`\\Omega_c^{(0)} = z J`, i.e. ``3 J`` on the
        honeycomb lattice.  Valid only for ``h = 0``; for finite ``h`` use
        :func:`qih.saddle_point.instability_line`.
        """
        return self.z * self.J

    @property
    def omega_over_J(self) -> float:
        """Dimensionless transverse field ``Omega / J``."""
        return self.Omega / self.J

    @property
    def h_over_J(self) -> float:
        """Dimensionless longitudinal field ``h / J``."""
        return self.h / self.J

    def with_(self, **changes: Any) -> "ModelParameters":
        """Return a validated copy with the given fields replaced."""
        return replace(self, **changes)

    def as_dict(self) -> dict[str, float | int]:
        """Serialisable representation used as metadata in result files."""
        return {
            "J": self.J,
            "h": self.h,
            "Omega": self.Omega,
            "spin": self.spin,
            "z": self.z,
            "lattice_constant": self.lattice_constant,
            "h_s": self.h_s,
        }
