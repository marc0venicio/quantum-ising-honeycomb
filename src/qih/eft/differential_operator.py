"""Differential-operator technique of the one-site-cluster effective-field theory.

The EFT of Neto and de Sousa, Phys. Lett. A 330, 322 (2004) (hereafter *PLA*),
and of Neto *et al.*, Physica B 742, 419323 (2026) (hereafter *PhysB*),
writes the sublattice magnetization of the Hamiltonian

.. math::

    \\mathcal{H} = J\\sum_{\\langle ij\\rangle}\\sigma^z_i\\sigma^z_j
                 - H\\sum_i\\sigma^z_i - \\Omega\\sum_i\\sigma^x_i

through the Callen–Suzuki identity and the van der Waerden identity
:math:`e^{a\\sigma^z} = \\cosh a + \\sigma^z \\sinh a` as (PLA Eqs. (6)-(8),
PhysB Eqs. (A.6)-(A.8))

.. math::

    m_A = \\Big\\langle \\prod_{\\delta=1}^{z}
          \\big(\\alpha_x + \\sigma^z_{(1+\\delta)B}\\,\\beta_x\\big)\\Big\\rangle
          F(x)\\Big|_{x=0},
    \\qquad \\alpha_x = \\cosh(J D_x),\\; \\beta_x = \\sinh(J D_x),

with :math:`D_x = \\partial/\\partial x` and :math:`e^{aD_x}F(x) = F(x+a)`.
After the decoupling :math:`\\langle\\sigma^z_i\\sigma^z_j\\cdots\\rangle
\\simeq m_B m_B\\cdots` (PhysB Eq. (A.9)) this becomes the polynomial
(PLA Eqs. (9)-(11), PhysB Eqs. (A.10)-(A.12))

.. math::

    m_A = \\sum_{p=0}^{z} A_p\\, m_B^p, \\qquad
    A_p = \\binom{z}{p}\\, \\alpha_x^{z-p}\\beta_x^{p} F(x)\\Big|_{x=0}.

This module evaluates the operator products **exactly** by expanding

.. math::

    \\alpha_x^{z-p}\\beta_x^{p}
      = \\Big(\\frac{e^{JD_x}+e^{-JD_x}}{2}\\Big)^{z-p}
        \\Big(\\frac{e^{JD_x}-e^{-JD_x}}{2}\\Big)^{p}
      = \\sum_{n} w_{p,n}\\, e^{nJD_x},

so that :math:`\\alpha_x^{z-p}\\beta_x^{p}F(x)|_{x=0} = \\sum_n w_{p,n}F(nJ)`:
each coefficient is a finite weighted sum of the one-site function ``F``
evaluated at the shifts ``x = nJ`` with ``n = -z, -z+2, ..., z``.  For the
honeycomb lattice (``z = 3``) the shifts are the odd multiples ``±J, ±3J``.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import comb
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from ..model.parameters import HONEYCOMB_COORDINATION_NUMBER

__all__ = ["OperatorExpansion", "operator_expansion", "shift_weights"]


def _multiply(a: dict[int, float], b: dict[int, float]) -> dict[int, float]:
    """Product of two Laurent polynomials in ``u = exp(J D_x)``."""
    out: dict[int, float] = {}
    for na, wa in a.items():
        for nb, wb in b.items():
            out[na + nb] = out.get(na + nb, 0.0) + wa * wb
    return out


def shift_weights(z: int, p: int) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Exponents ``n`` and weights ``w_{p,n}`` of ``cosh^{z-p}(JD) sinh^p(JD)``.

    Returns
    -------
    ``(n, w)`` such that
    ``cosh(JD)^{z-p} sinh(JD)^p F(x)|_{x=0} = sum_i w[i] * F(n[i] * J)``.
    The weights do **not** include the binomial factor ``C(z, p)``.
    """
    if not 0 <= p <= z:
        raise ValueError(f"p must lie in [0, z] = [0, {z}], got {p}")
    cosh = {1: 0.5, -1: 0.5}
    sinh = {1: 0.5, -1: -0.5}
    poly: dict[int, float] = {0: 1.0}
    for _ in range(z - p):
        poly = _multiply(poly, cosh)
    for _ in range(p):
        poly = _multiply(poly, sinh)
    exponents = np.array(sorted(poly), dtype=np.int64)
    weights = np.array([poly[n] for n in exponents], dtype=float)
    return exponents, weights


@dataclass(frozen=True, slots=True)
class OperatorExpansion:
    """Pre-computed expansion of the ``z + 1`` operator products of PLA Eq. (11).

    Attributes
    ----------
    z:
        Coordination number.
    shifts:
        One integer array per ``p``; ``shifts[p] * J`` are the arguments at
        which ``F`` is evaluated.
    weights:
        One float array per ``p``, **including** the binomial factor
        ``z! / (p! (z - p)!)`` of PLA Eq. (11).
    """

    z: int
    shifts: tuple[NDArray[np.int64], ...]
    weights: tuple[NDArray[np.float64], ...]

    def coefficients(
        self,
        function: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        J: float,
    ) -> NDArray[np.float64]:
        """Evaluate ``A_p = C(z,p) alpha^{z-p} beta^p function(x)|_{x=0}`` for all ``p``.

        Parameters
        ----------
        function:
            Vectorised one-site function of the shift ``x`` (e.g. ``F_0`` of
            PLA Eq. (8) at ``T = 0``, or ``F``/``G`` of PhysB Eqs. (A.8),
            (B.10)).  It receives the array of shifts ``x = n J``.
        J:
            Exchange coupling (energy unit).

        Returns
        -------
        Array of length ``z + 1`` with ``A_0, ..., A_z``.
        """
        return np.array(
            [float(np.sum(w * function(n * J))) for n, w in zip(self.shifts, self.weights)],
            dtype=float,
        )

    def all_shifts(self) -> NDArray[np.int64]:
        """Sorted union of the shifts, ``n = -z, -z+2, ..., z``."""
        return np.unique(np.concatenate(self.shifts))


def operator_expansion(z: int = HONEYCOMB_COORDINATION_NUMBER) -> OperatorExpansion:
    """Build the :class:`OperatorExpansion` for coordination number ``z``."""
    if int(z) != z or z <= 0:
        raise ValueError(f"z must be a positive integer, got {z!r}")
    shifts: list[NDArray[np.int64]] = []
    weights: list[NDArray[np.float64]] = []
    for p in range(int(z) + 1):
        n, w = shift_weights(int(z), p)
        shifts.append(n)
        weights.append(comb(int(z), p) * w)
    return OperatorExpansion(z=int(z), shifts=tuple(shifts), weights=tuple(weights))
