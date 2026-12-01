"""Gaussian fluctuation spectrum.

Every expression below is the Gaussian (one-loop) result of the coherent-state
expansion; nothing is replaced by a generic spin-wave formula (PRD Sec. 7.1).

Fluctuation couplings
---------------------

.. math::

    \\alpha_A = -zJ c_A c_B + h c_A + \\Omega s_A, \\qquad
    \\alpha_B = -zJ c_A c_B + h c_B + \\Omega s_B, \\qquad
    K = J s_A s_B.

At a stationary point the saddle-point equations give the equivalent forms
:math:`\\alpha_A = \\Omega / s_A` and :math:`\\alpha_B = \\Omega / s_B`
(valid for :math:`s_\\mu \\ne 0`).

General Gaussian spectrum
-------------------------

.. math::

    \\omega_\\pm^2(\\mathbf k) = 2(\\alpha_A^2 + \\alpha_B^2)
        \\pm 2\\sqrt{(\\alpha_A^2 - \\alpha_B^2)^2
                     + 4\\alpha_A\\alpha_B K^2 |\\gamma_{\\mathbf k}|^2}.

This is the eigenvalue problem of the quadratic coherent-state expansion,
:math:`\\omega^2 x = 4 M x` with
:math:`M = \\begin{pmatrix} \\alpha_A^2 & \\alpha_A K \\gamma_k \\\\
\\alpha_B K \\gamma_k^* & \\alpha_B^2\\end{pmatrix}`.

Closed form at ``h = 0``
------------------------

.. math::

    \\omega_\\pm(\\mathbf k) = 2J\\sqrt{z\\left[z \\pm s^2 |\\gamma_{\\mathbf k}|\\right]},
    \\qquad s = \\frac{\\Omega}{zJ},

which for the honeycomb lattice reads
:math:`\\omega_\\pm = 2J\\sqrt{3[3 \\pm (\\Omega/3J)^2|\\gamma_k|]}`.

Units
-----
Frequencies are energies (``hbar = 1``) in the same unit as ``J``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..lattice.honeycomb import HoneycombLattice
from ..model.parameters import HONEYCOMB_COORDINATION_NUMBER
from ..saddle_point.solver import SaddlePointResult, solve_saddle_point

__all__ = [
    "DispersionResult",
    "FluctuationCouplings",
    "band_touching_energy",
    "closed_form_dispersion_h0",
    "dispersion",
    "excitation_gap",
    "fluctuation_couplings",
    "mode_velocity",
    "correlation_length",
]


@dataclass(frozen=True, slots=True)
class FluctuationCouplings:
    """The three quantities entering the fluctuation kernel."""

    alpha_A: float
    alpha_B: float
    K: float

    @property
    def is_uniform(self) -> bool:
        """True when ``alpha_A == alpha_B`` to machine precision (e.g. at ``h = 0``)."""
        return math.isclose(self.alpha_A, self.alpha_B, rel_tol=1e-12, abs_tol=1e-14)


def fluctuation_couplings(
    theta_A: float,
    theta_B: float,
    J: float,
    h: float,
    Omega: float,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    *,
    h_s: float = 0.0,
) -> FluctuationCouplings:
    """Evaluate ``alpha_A``, ``alpha_B`` and ``K``.

    The angles need not be stationary: the couplings are defined for an
    arbitrary two-sublattice background, which is what the one-loop effective
    potential requires.  A staggered field ``h_s`` (default ``0``,
    see :mod:`qih.model.hamiltonian`) adds ``+h_s c_A`` to ``alpha_A`` and
    ``-h_s c_B`` to ``alpha_B``; ``K`` is unchanged.
    """
    cA, sA = math.cos(theta_A), math.sin(theta_A)
    cB, sB = math.cos(theta_B), math.sin(theta_B)
    return FluctuationCouplings(
        alpha_A=-z * J * cA * cB + (h + h_s) * cA + Omega * sA,  # Gaussian coupling alpha_A
        alpha_B=-z * J * cA * cB + (h - h_s) * cB + Omega * sB,  # Gaussian coupling alpha_B
        K=J * sA * sB,  # Gaussian coupling K
    )


@dataclass(frozen=True, slots=True)
class DispersionResult:
    """The two collective branches of the Gaussian dispersion.

    Attributes
    ----------
    omega_minus, omega_plus:
        Lower and upper branch, same shape as the input k-points (scalar for a
        single k-point).  Energies in units of ``J``'s unit.
    gamma_abs:
        ``|gamma_k|`` at the sampled points.
    couplings:
        The ``alpha_A, alpha_B, K`` used, for traceability.
    saddle:
        The saddle-point solution the spectrum was expanded around.
    stable:
        False if any ``omega^2`` came out negative beyond numerical noise, which
        signals that the background is not a local minimum.
    """

    omega_minus: NDArray[np.float64] | float
    omega_plus: NDArray[np.float64] | float
    gamma_abs: NDArray[np.float64] | float
    couplings: FluctuationCouplings
    saddle: SaddlePointResult | None
    stable: bool

    def as_arrays(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """``(omega_minus, omega_plus)`` guaranteed to be arrays."""
        return np.atleast_1d(self.omega_minus), np.atleast_1d(self.omega_plus)


def _omega_squared_from_couplings(
    couplings: FluctuationCouplings,
    gamma_abs: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Right-hand side of the Gaussian dispersion omega_pm, returning ``(omega_minus^2, omega_plus^2)``."""
    a, b, K = couplings.alpha_A, couplings.alpha_B, couplings.K
    a2, b2 = a * a, b * b
    discriminant = np.asarray(
        (a2 - b2) ** 2 + 4.0 * a * b * K**2 * gamma_abs**2, dtype=float
    )
    # A negative discriminant can only arise from a genuinely unstable
    # background (alpha_A * alpha_B < 0); it is propagated as NaN rather than
    # silently clipped, so callers can detect it.
    non_negative = discriminant >= 0.0
    sqrt_disc = np.where(non_negative, np.sqrt(np.where(non_negative, discriminant, 0.0)), np.nan)
    base = 2.0 * (a2 + b2)
    return base - 2.0 * sqrt_disc, base + 2.0 * sqrt_disc


def dispersion(
    k: ArrayLike,
    J: float = 1.0,
    h: float = 0.0,
    Omega: float = 1.0,
    *,
    lattice: HoneycombLattice | None = None,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    saddle: SaddlePointResult | None = None,
    approximation: Literal["gaussian"] = "gaussian",
    stability_tol: float = 1e-9,
    h_s: float = 0.0,
) -> DispersionResult:
    """Excitation branches ``omega_-(k)``, ``omega_+(k)`` from the Gaussian dispersion omega_pm.

    Parameters
    ----------
    k:
        Cartesian k-vector of shape ``(2,)`` or an array of shape ``(N, 2)``.
    J, h, Omega, h_s:
        Model parameters (``h_s`` is the staggered field, default ``0``).
        Ignored if ``saddle`` is supplied, whose parameters take precedence.
    lattice:
        Geometry used for ``gamma_k``; defaults to a honeycomb lattice with
        ``lattice_constant = 1``.
    saddle:
        Pre-computed background.  When ``None`` the saddle point is solved via
        :func:`qih.saddle_point.solve_saddle_point`.
    approximation:
        Only ``"gaussian"`` is implemented.  The keyword exists
        so that other fluctuation schemes can be plugged in later without
        changing call sites (PRD Sec. 7.1).
    stability_tol:
        Relative tolerance below which a small negative ``omega^2`` is treated as
        numerical noise and clipped to zero.

    Returns
    -------
    :class:`DispersionResult`.
    """
    if approximation != "gaussian":
        raise NotImplementedError(
            f"approximation {approximation!r} is not implemented; only the "
            "Gaussian (one-loop) spectrum is available"
        )

    if saddle is None:
        saddle = solve_saddle_point(J=J, h=h, Omega=Omega, z=z, h_s=h_s)
    else:
        J, h, Omega, z, h_s = (
            saddle.parameters.J,
            saddle.parameters.h,
            saddle.parameters.Omega,
            saddle.parameters.z,
            saddle.parameters.h_s,
        )

    lat = lattice if lattice is not None else HoneycombLattice(saddle.parameters.lattice_constant)

    k_arr = np.asarray(k, dtype=float)
    scalar_input = k_arr.ndim == 1
    gamma_abs = np.atleast_1d(np.asarray(lat.structure_factor_magnitude(k_arr), dtype=float))

    couplings = fluctuation_couplings(saddle.theta_A, saddle.theta_B, J, h, Omega, z, h_s=h_s)
    w2_minus, w2_plus = _omega_squared_from_couplings(couplings, gamma_abs)

    scale = max(abs(couplings.alpha_A), abs(couplings.alpha_B), abs(J)) ** 2
    stable = bool(np.all(np.nan_to_num(w2_minus, nan=-1.0) >= -stability_tol * scale))
    w2_minus = np.where(np.abs(w2_minus) <= stability_tol * scale, 0.0, w2_minus)

    with np.errstate(invalid="ignore"):
        omega_minus = np.sqrt(np.where(w2_minus >= 0.0, w2_minus, np.nan))
        omega_plus = np.sqrt(np.where(w2_plus >= 0.0, w2_plus, np.nan))

    if scalar_input:
        return DispersionResult(
            omega_minus=float(omega_minus[0]),
            omega_plus=float(omega_plus[0]),
            gamma_abs=float(gamma_abs[0]),
            couplings=couplings,
            saddle=saddle,
            stable=stable,
        )
    return DispersionResult(
        omega_minus=omega_minus,
        omega_plus=omega_plus,
        gamma_abs=gamma_abs,
        couplings=couplings,
        saddle=saddle,
        stable=stable,
    )


def closed_form_dispersion_h0(
    k: ArrayLike,
    J: float = 1.0,
    Omega: float = 1.0,
    *,
    lattice: HoneycombLattice | None = None,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
) -> tuple[NDArray[np.float64] | float, NDArray[np.float64] | float]:
    """Closed-form ``h = 0`` branches.

    .. math::

        \\omega_\\pm(\\mathbf k) = 2J\\sqrt{z\\left[z \\pm s^2|\\gamma_{\\mathbf k}|\\right]},
        \\qquad s = \\min(\\Omega/(zJ), 1).

    Provided as an independent analytic reference against which the general
    numerical evaluation of the Gaussian dispersion omega_pm is validated in the tests.

    Returns
    -------
    ``(omega_minus, omega_plus)``.
    """
    lat = lattice if lattice is not None else HoneycombLattice()
    gamma_abs = np.asarray(lat.structure_factor_magnitude(k), dtype=float)
    s = min(Omega / (z * J), 1.0)  # s = Omega/zJ
    omega_minus = 2.0 * J * np.sqrt(z * (z - s**2 * gamma_abs))
    omega_plus = 2.0 * J * np.sqrt(z * (z + s**2 * gamma_abs))
    if omega_minus.ndim == 0:
        return float(omega_minus), float(omega_plus)
    return omega_minus, omega_plus


def excitation_gap(
    J: float = 1.0,
    Omega: float = 1.0,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
) -> float:
    """Excitation gap at ``h = 0``.

    The minimum of the lower branch sits at ``Gamma``, where ``|gamma| = z``,
    giving

    .. math::  \\Delta = \\omega_-(\\Gamma) = 2 z J \\sqrt{1 - s^2}
                       = 2\\sqrt{(zJ)^2 - \\Omega^2},

    i.e. ``Delta = 2 sqrt(9 J^2 - Omega^2)`` on the honeycomb lattice.  The gap
    closes continuously at ``Omega_c = zJ``.

    Above ``Omega_c`` the closed form above does not apply, because it
    assumes the canted Néel background.  There the saddle point is the polarized
    state ``theta_A = theta_B = pi/2``, for which the couplings give
    ``alpha_A = alpha_B = Omega`` and ``K = J``; substituting into the Gaussian dispersion omega_pm at
    ``Gamma`` (``|gamma| = z``) yields ``Delta = 2 sqrt(Omega (Omega - zJ))``,
    which is what this function returns for ``Omega > Omega_c``.  The gap is
    exactly zero at ``Omega = Omega_c`` in both branches of the formula.
    """
    omega_c = z * J
    if Omega < omega_c:
        return float(2.0 * math.sqrt(omega_c**2 - Omega**2))
    return float(2.0 * math.sqrt(Omega * (Omega - omega_c)))


def band_touching_energy(J: float = 1.0, z: int = HONEYCOMB_COORDINATION_NUMBER) -> float:
    """Dirac-like band-touching energy at ``K`` and ``K'``.

    Since ``gamma_K = 0`` the two branches are degenerate there at
    ``omega_D = 2 z J``, i.e. ``6 J`` on the honeycomb lattice — independently of
    ``Omega``.
    """
    return float(2.0 * z * J)


def mode_velocity(
    J: float = 1.0,
    Omega: float = 1.0,
    lattice_constant: float = 1.0,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
) -> float:
    """Low-energy velocity of the soft branch at ``h = 0``.

    .. math::  v = z J a s, \\qquad s = \\min(\\Omega/(zJ), 1),

    which at the quantum critical point (``s = 1``) becomes
    ``v_c = zJ a = 3 J a``.
    """
    s = min(Omega / (z * J), 1.0)
    return float(z * J * lattice_constant * s)


def correlation_length(
    J: float = 1.0,
    Omega: float = 1.0,
    lattice_constant: float = 1.0,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
) -> float:
    """Gaussian correlation length at ``h = 0``.

    .. math::  \\xi = \\frac{v}{\\Delta} = \\frac{z J a s}{2\\sqrt{(zJ)^2 - \\Omega^2}},

    which diverges as :math:`(zJ - \\Omega)^{-1/2}`, i.e. with the
    Gaussian exponent ``nu = 1/2``.  Returns ``inf`` exactly at the
    critical field, where the gap closes.  Above ``Omega_c`` the ratio ``v/Delta``
    is still evaluated, using the polarized-phase gap documented in
    :func:`excitation_gap`; the closed form is derived only for the ordered
    phase, so that continuation should be read as such.
    """
    gap = excitation_gap(J, Omega, z)
    if gap == 0.0:
        return math.inf
    return mode_velocity(J, Omega, lattice_constant, z) / gap
