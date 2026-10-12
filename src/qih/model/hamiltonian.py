"""Classical (coherent-state) energy functional and its derivatives.

All expressions in this module are transcribed literally from the article,
Sec. IV and Appendix A.

Coherent-state parameterisation (article, Eqs. (11)-(13))
--------------------------------------------------------

.. math::

    \\mathbf{n}_A = (\\sin\\theta_A, 0, \\cos\\theta_A), \\qquad
    \\mathbf{n}_B = (\\sin\\theta_B, 0, \\cos\\theta_B),

with :math:`s_\\mu = \\sin\\theta_\\mu` and :math:`c_\\mu = \\cos\\theta_\\mu`.

Energy per lattice site (article, Eq. (14))
-------------------------------------------

.. math::

    \\varepsilon_{\\rm cl} = \\frac{zJ}{2} c_A c_B
                          - \\frac{h}{2}(c_A + c_B)
                          - \\frac{\\Omega}{2}(s_A + s_B)

Units: ``[energy] = [J]``; the result is *per lattice site* (not per unit cell,
which contains two sites).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .parameters import HONEYCOMB_COORDINATION_NUMBER

__all__ = [
    "classical_energy",
    "saddle_point_residuals",
    "energy_gradient",
    "energy_hessian",
    "sublattice_magnetizations",
    "uniform_magnetization",
    "staggered_magnetization",
    "transverse_magnetization",
    "antisymmetric_hessian_eigenvalue",
]


def classical_energy(
    theta_A: ArrayLike,
    theta_B: ArrayLike,
    J: float,
    h: float,
    Omega: float,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
) -> NDArray[np.float64] | float:
    """Classical coherent-state energy per lattice site, article Eq. (14).

    Parameters
    ----------
    theta_A, theta_B:
        Polar angles of the two sublattice coherent states, in radians.
    J, h, Omega:
        Model parameters in units of energy (see :mod:`qih.model.parameters`).
    z:
        Coordination number; ``3`` for the honeycomb lattice.

    Returns
    -------
    Energy per lattice site, in the same units as ``J``.
    """
    cA, sA = np.cos(theta_A), np.sin(theta_A)
    cB, sB = np.cos(theta_B), np.sin(theta_B)
    return 0.5 * z * J * cA * cB - 0.5 * h * (cA + cB) - 0.5 * Omega * (sA + sB)


def energy_gradient(
    theta_A: ArrayLike,
    theta_B: ArrayLike,
    J: float,
    h: float,
    Omega: float,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
) -> tuple[NDArray[np.float64] | float, NDArray[np.float64] | float]:
    """Gradient of Eq. (14), article Eqs. (A2)-(A3).

    .. math::

        \\partial_{\\theta_A}\\varepsilon_{\\rm cl}
            = -\\frac{zJ}{2} s_A c_B + \\frac{h}{2} s_A - \\frac{\\Omega}{2} c_A

    and the analogous expression with :math:`A \\leftrightarrow B`.
    """
    cA, sA = np.cos(theta_A), np.sin(theta_A)
    cB, sB = np.cos(theta_B), np.sin(theta_B)
    d_A = -0.5 * z * J * sA * cB + 0.5 * h * sA - 0.5 * Omega * cA
    d_B = -0.5 * z * J * sB * cA + 0.5 * h * sB - 0.5 * Omega * cB
    return d_A, d_B


def saddle_point_residuals(
    theta_A: ArrayLike,
    theta_B: ArrayLike,
    J: float,
    h: float,
    Omega: float,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
) -> tuple[NDArray[np.float64] | float, NDArray[np.float64] | float]:
    """Left-hand sides of the two saddle-point equations.

    Article Eqs. (16)-(17), obtained by multiplying Eqs. (A2)-(A3) by ``-2``:

    .. math::

        s_A (h - z J c_B) - \\Omega c_A = 0, \\qquad
        s_B (h - z J c_A) - \\Omega c_B = 0.

    Returns
    -------
    The pair ``(r_A, r_B)``; a saddle point satisfies ``r_A = r_B = 0``.
    """
    cA, sA = np.cos(theta_A), np.sin(theta_A)
    cB, sB = np.cos(theta_B), np.sin(theta_B)
    r_A = sA * (h - z * J * cB) - Omega * cA
    r_B = sB * (h - z * J * cA) - Omega * cB
    return r_A, r_B


def energy_hessian(
    theta_A: float,
    theta_B: float,
    J: float,
    h: float,
    Omega: float,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
) -> NDArray[np.float64]:
    """Hessian of the classical energy Eq. (14) with respect to ``(theta_A, theta_B)``.

    Obtained by differentiating Eqs. (A2)-(A3):

    .. math::

        \\partial^2_{\\theta_A}\\varepsilon_{\\rm cl}
            = \\tfrac12\\left(-zJ c_A c_B + h c_A + \\Omega s_A\\right)
            = \\tfrac12 \\alpha_A,

        \\partial_{\\theta_A}\\partial_{\\theta_B}\\varepsilon_{\\rm cl}
            = \\tfrac{zJ}{2} s_A s_B = \\tfrac{z}{2} K,

    where :math:`\\alpha_\\mu` and :math:`K` are the fluctuation couplings of
    article Eqs. (46)-(48).  The Hessian is therefore the classical-stability
    counterpart of the Gaussian fluctuation kernel.

    Returns
    -------
    ``(2, 2)`` symmetric array.
    """
    cA, sA = np.cos(theta_A), np.sin(theta_A)
    cB, sB = np.cos(theta_B), np.sin(theta_B)
    d_AA = 0.5 * (-z * J * cA * cB + h * cA + Omega * sA)
    d_BB = 0.5 * (-z * J * cA * cB + h * cB + Omega * sB)
    d_AB = 0.5 * z * J * sA * sB
    return np.array([[d_AA, d_AB], [d_AB, d_BB]], dtype=float)


def antisymmetric_hessian_eigenvalue(
    theta: float,
    J: float,
    h: float,
    Omega: float,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
) -> float:
    """Antisymmetric Hessian eigenvalue of the *uniform* solution, Eq. (B3).

    For ``theta_A = theta_B = theta`` the staggered (antisymmetric) eigenvalue is

    .. math::

        \\lambda_- = \\tfrac12\\left[-zJ + h c + \\Omega s\\right],

    and the continuous instability of the uniform solution towards a staggered
    distortion occurs at :math:`\\lambda_- = 0`, i.e. Eq. (35)
    :math:`h c + \\Omega s = z J`.
    """
    c, s = np.cos(theta), np.sin(theta)
    return 0.5 * (-z * J + h * c + Omega * s)


# ---------------------------------------------------------------------------
# Order parameters (article Eqs. (18)-(20))
# ---------------------------------------------------------------------------


def sublattice_magnetizations(
    theta_A: ArrayLike, theta_B: ArrayLike
) -> tuple[NDArray[np.float64] | float, NDArray[np.float64] | float]:
    """Longitudinal sublattice magnetizations ``m_A = cos(theta_A)``, ``m_B = cos(theta_B)``.

    These are expectation values of the Pauli operator :math:`\\sigma^z`
    (article Eq. (6)), hence normalised to ``|m| <= 1``.
    """
    return np.cos(theta_A), np.cos(theta_B)


def uniform_magnetization(m_A: ArrayLike, m_B: ArrayLike) -> NDArray[np.float64] | float:
    """Uniform longitudinal magnetization, article Eq. (18): ``m = (m_A + m_B)/2``."""
    return 0.5 * (np.asarray(m_A) + np.asarray(m_B))


def staggered_magnetization(m_A: ArrayLike, m_B: ArrayLike) -> NDArray[np.float64] | float:
    """Staggered (Néel) magnetization, article Eq. (19): ``m_s = (m_A - m_B)/2``."""
    return 0.5 * (np.asarray(m_A) - np.asarray(m_B))


def transverse_magnetization(
    theta_A: ArrayLike, theta_B: ArrayLike
) -> NDArray[np.float64] | float:
    """Transverse magnetization, article Eq. (20): ``m_x = (s_A + s_B)/2``."""
    return 0.5 * (np.sin(theta_A) + np.sin(theta_B))
