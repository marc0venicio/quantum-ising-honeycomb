"""Thermodynamic curves of the CSPI theory on the **fixed** ``T = 0`` saddle point.

Scheme
------
The background is the two-sublattice saddle point of the classical energy
``eps_cl`` at the given fields — a ``T = 0`` object — and the Gaussian spectrum
``omega_pm`` expanded around it is temperature independent.  Temperature enters
the one-loop free energy per site,

.. math::

    f(T; h, h_s) = \\varepsilon_{\\rm cl}
        + \\frac14\\sum_\\lambda\\langle\\omega_\\lambda\\rangle_{\\rm BZ}
        + \\frac{T}{2}\\sum_\\lambda
          \\big\\langle\\ln\\big(1 - e^{-\\omega_\\lambda/T}\\big)\\big\\rangle_{\\rm BZ},

**only** through the Bose occupation of the modes; no finite-``T``
potential is minimised and the saddle is never re-solved as a function of
``T``.  Consequently this scheme has **no Néel temperature**: the staggered
order of the background persists at every ``T`` and the thermal part only
depletes it monotonically.

Observables (all per lattice site, ``k_B = hbar = 1``)
------------------------------------------------------
* ``S`` and ``c_v`` from their closed forms
  (:func:`qih.thermodynamics.entropy`, :func:`qih.thermodynamics.specific_heat`);
* ``u = f + T S``;
* magnetizations and susceptibilities as **field derivatives of the one-loop
  free energy**, with the saddle re-solved at every shifted field:

  .. math::

      m = -\\frac{\\partial f}{\\partial h}, \\quad
      m_s = -\\frac{\\partial f}{\\partial h_s}\\Big|_{h_s\\to 0}, \\quad
      \\chi = -\\frac{\\partial^2 f}{\\partial h^2}, \\quad
      \\chi_s = -\\frac{\\partial^2 f}{\\partial h_s^2}\\Big|_{h_s\\to 0},

  where ``h_s`` is the staggered field conjugate to the Néel order parameter
  (:mod:`qih.model.hamiltonian`).  Central differences with a step of order
  ``1e-3 J`` are used (the stencil points also provide the second
  differences).  Because the saddle extremises ``eps_cl`` but not the
  one-loop ``f``, ``-df/dh_s`` differs from the saddle-point value
  ``(c_A - c_B)/2``: at ``T = 0`` it is ``-de_0/dh_s`` and **includes the
  zero-point depletion** ``-d(zero point)/dh_s``; the thermal term adds the
  thermal depletion.  The decomposition is exposed as the scalars
  ``m_s_classical`` (saddle level, ``(c_A - c_B)/2`` — equal to
  ``sqrt(1 - (Omega/zJ)^2)`` at ``h = 0``), ``m_s_zero_point`` and the remainder.

Branch selection at ``h = 0``
-----------------------------
The two Néel branches ``(theta, pi - theta)`` and ``(pi - theta, theta)`` are
degenerate at ``h = h_s = 0`` and the free energy is even in ``h_s`` if the
global minimum is followed.  The derivative with respect to ``h_s`` is
therefore taken on the branch with ``m_s > 0`` (the solver convention) by
seeding every shifted-field saddle with the reference solution and using
only the local search (``coarse_grid=0``); the ``h_s < 0`` point is then the
metastable continuation of the same branch.  Uniform-field shifts are
treated identically so that all stencil points lie on one branch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
from numpy.typing import NDArray

from ..lattice.honeycomb import HoneycombLattice
from ..model.parameters import HONEYCOMB_COORDINATION_NUMBER, ModelParameters
from ..saddle_point.solver import SaddlePointResult, solve_saddle_point
from .integration import BrillouinZoneIntegrator, IntegrationConfig
from .observables import _as_integrator, log1mexp, spectrum_on_grid

__all__ = [
    "FixedSaddleStencil",
    "STENCIL_KEYS",
    "ThermoCurves",
    "ThermoPoint",
    "build_stencil",
    "thermodynamic_curves",
    "thermodynamic_point",
]

#: Field stencil: reference point and the four shifted fields.
STENCIL_KEYS: tuple[str, ...] = ("centre", "h+", "h-", "hs+", "hs-")


# ---------------------------------------------------------------------------
# Stencil of fixed saddle points
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FixedSaddleStencil:
    """Saddle points and Gaussian spectra at the five stencil fields.

    Attributes
    ----------
    saddles:
        ``{key: SaddlePointResult}`` for the keys in :data:`STENCIL_KEYS`.
    classical, zero_point:
        ``eps_cl`` and ``(1/4) sum_lambda <omega_lambda>`` (the zero-point energy
        per site) at each stencil point.
    omegas:
        ``(N**2, 2)`` spectra at each stencil point.
    weights:
        Quadrature weights (sum to one).
    h_step, h_s_step:
        Field steps used for ``h+``/``h-`` and ``hs+``/``hs-``.
    """

    saddles: dict[str, SaddlePointResult]
    classical: dict[str, float]
    zero_point: dict[str, float]
    omegas: dict[str, NDArray[np.float64]]
    weights: NDArray[np.float64]
    h_step: float
    h_s_step: float

    def thermal(self, key: str, temperature: float) -> float:
        """``(T/2) sum_lambda <ln(1 - e^{-omega/T})>``, the thermal term of the one-loop ``f``."""
        if temperature <= 0.0:
            return 0.0
        x = self.omegas[key] / temperature
        return 0.5 * temperature * float(np.sum(self.weights[:, None] * log1mexp(x)))

    def free_energy(self, key: str, temperature: float, *, include_zero_point: bool = True) -> float:
        """One-loop ``f`` at a stencil point and temperature."""
        value = self.classical[key] + self.thermal(key, temperature)
        if include_zero_point:
            value += self.zero_point[key]
        return value

    def entropy(self, temperature: float, key: str = "centre") -> float:
        """Closed-form entropy on the stored spectrum (see :func:`qih.thermodynamics.entropy`)."""
        if temperature <= 0.0:
            return 0.0
        x = self.omegas[key] / temperature
        positive = x > 0.0
        integrand = np.zeros_like(x)
        xp = x[positive]
        integrand[positive] = xp / np.expm1(xp) - log1mexp(xp)
        return 0.5 * float(np.sum(self.weights[:, None] * integrand))

    def specific_heat(self, temperature: float, key: str = "centre") -> float:
        """Closed-form specific heat on the stored spectrum (see :func:`qih.thermodynamics.specific_heat`)."""
        if temperature <= 0.0:
            return 0.0
        x = self.omegas[key] / temperature
        positive = x > 0.0
        integrand = np.zeros_like(x)
        sinh_half = np.sinh(0.5 * np.clip(x[positive], 0.0, 700.0))
        integrand[positive] = x[positive] ** 2 / (4.0 * sinh_half**2)
        return 0.5 * float(np.sum(self.weights[:, None] * integrand))


def build_stencil(
    J: float = 1.0,
    h: float = 0.0,
    Omega: float = 1.0,
    *,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    lattice: HoneycombLattice | None = None,
    integration_config: IntegrationConfig | BrillouinZoneIntegrator | None = None,
    h_step: float = 1e-3,
    h_s_step: float = 1e-3,
) -> FixedSaddleStencil:
    """Solve the five saddle points and evaluate their spectra on the grid.

    The reference saddle is the global minimum (multi-start search, ``m_s >= 0``
    convention).  The shifted-field saddles are local minimisations seeded with
    the reference angles (``coarse_grid=0``) so that all five points lie on the
    same branch; each is checked to be converged and a local minimum.
    """
    if h_step <= 0.0 or h_s_step <= 0.0:
        raise ValueError("field steps must be positive")
    lat = lattice if lattice is not None else HoneycombLattice()
    integrator = _as_integrator(integration_config, lat)

    reference = solve_saddle_point(J=J, h=h, Omega=Omega, z=z)
    seed = (reference.theta_A, reference.theta_B)

    def local(h_value: float, h_s_value: float) -> SaddlePointResult:
        result = solve_saddle_point(
            J=J, h=h_value, Omega=Omega, z=z, initial_guess=seed, coarse_grid=0, h_s=h_s_value
        )
        if not result.converged or not result.is_local_minimum:
            raise RuntimeError(
                "the shifted-field saddle point did not converge to a local minimum "
                f"(h={h_value}, h_s={h_s_value}, residual={result.residual:.2e})"
            )
        return result

    saddles = {
        "centre": reference,
        "h+": local(h + h_step, 0.0),
        "h-": local(h - h_step, 0.0),
        "hs+": local(h, +h_s_step),
        "hs-": local(h, -h_s_step),
    }
    _, weights = integrator.sample()
    omegas = {key: spectrum_on_grid(integrator, s, lattice=lat) for key, s in saddles.items()}
    zero_point = {key: 0.25 * float(np.sum(weights[:, None] * w)) for key, w in omegas.items()}
    classical = {key: s.energy for key, s in saddles.items()}
    return FixedSaddleStencil(
        saddles=saddles,
        classical=classical,
        zero_point=zero_point,
        omegas=omegas,
        weights=np.asarray(weights, dtype=float),
        h_step=float(h_step),
        h_s_step=float(h_s_step),
    )


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ThermoCurves:
    """Temperature curves on the fixed ``T = 0`` saddle point (per site).

    Arrays share the shape of :attr:`temperature`.  The scalars decompose the
    ``T``-independent part of the magnetizations: ``m_classical`` and
    ``m_s_classical`` are the saddle-point values,
    ``m_zero_point`` and ``m_s_zero_point`` are ``-d(zero point)/dh`` and
    ``-d(zero point)/dh_s``; the remainder of ``m``, ``m_s`` is the thermal
    depletion, which vanishes at ``T = 0``.
    """

    temperature: NDArray[np.float64]
    f: NDArray[np.float64]
    u: NDArray[np.float64]
    S: NDArray[np.float64]
    c_v: NDArray[np.float64]
    m: NDArray[np.float64]
    m_s: NDArray[np.float64]
    chi: NDArray[np.float64]
    chi_s: NDArray[np.float64]
    e0: float
    m_classical: float
    m_s_classical: float
    m_zero_point: float
    m_s_zero_point: float
    saddle: SaddlePointResult
    parameters: ModelParameters
    integration: IntegrationConfig
    h_step: float
    h_s_step: float
    include_zero_point: bool
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dataframe(self):  # pragma: no cover - thin pandas wrapper
        import pandas as pd

        return pd.DataFrame(
            {
                "T": self.temperature,
                "f": self.f,
                "u": self.u,
                "S": self.S,
                "c_v": self.c_v,
                "m": self.m,
                "m_s": self.m_s,
                "chi": self.chi,
                "chi_s": self.chi_s,
            }
        )


@dataclass(frozen=True, slots=True)
class ThermoPoint:
    """The same quantities as :class:`ThermoCurves` at a single temperature."""

    temperature: float
    f: float
    u: float
    S: float
    c_v: float
    m: float
    m_s: float
    chi: float
    chi_s: float
    e0: float
    m_classical: float
    m_s_classical: float
    m_zero_point: float
    m_s_zero_point: float
    parameters: ModelParameters


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------


def thermodynamic_curves(
    J: float = 1.0,
    h: float = 0.0,
    Omega: float = 1.0,
    temperatures: Iterable[float] | None = None,
    *,
    t_min: float = 0.02,
    t_max: float = 4.0,
    points: int = 150,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    lattice: HoneycombLattice | None = None,
    integration_config: IntegrationConfig | BrillouinZoneIntegrator | None = None,
    h_step: float = 1e-3,
    h_s_step: float = 1e-3,
    include_zero_point: bool = True,
    stencil: FixedSaddleStencil | None = None,
) -> ThermoCurves:
    """Temperature scan of ``f, u, S, c_v, m, m_s, chi, chi_s`` (module docstring).

    Parameters
    ----------
    J, h, Omega, z:
        Model parameters; the saddle point is solved **once** at ``T = 0`` and
        kept fixed for every temperature.
    temperatures:
        Explicit values (``>= 0``); otherwise ``points`` values on
        ``[t_min, t_max]``.
    h_step, h_s_step:
        Central-difference steps for the uniform and staggered fields.
    include_zero_point:
        ``False`` drops the zero-point term from ``f`` before
        differentiating, which isolates the saddle-level magnetizations plus
        the thermal depletion (used for cross-checks against ``m_s = sqrt(1 - (Omega/zJ)^2)``).
    stencil:
        A pre-built :class:`FixedSaddleStencil` (reused across scans).
    """
    lat = lattice if lattice is not None else HoneycombLattice()
    integrator = _as_integrator(integration_config, lat)
    st = stencil if stencil is not None else build_stencil(
        J, h, Omega, z=z, lattice=lat, integration_config=integrator,
        h_step=h_step, h_s_step=h_s_step,
    )

    if temperatures is None:
        if points < 1:
            raise ValueError("points must be at least 1")
        temps = np.linspace(float(t_min), float(t_max), int(points))
    else:
        temps = np.asarray(list(temperatures), dtype=float)
    if np.any(temps < 0.0):
        raise ValueError("temperatures must be non-negative")

    dh, dhs = st.h_step, st.h_s_step
    n = temps.size
    cols = {k: np.empty(n, dtype=float) for k in ("f", "u", "S", "cv", "m", "ms", "chi", "chis")}
    for i, T in enumerate(temps):
        fc = st.free_energy("centre", T, include_zero_point=include_zero_point)
        fhp = st.free_energy("h+", T, include_zero_point=include_zero_point)
        fhm = st.free_energy("h-", T, include_zero_point=include_zero_point)
        fsp = st.free_energy("hs+", T, include_zero_point=include_zero_point)
        fsm = st.free_energy("hs-", T, include_zero_point=include_zero_point)
        S = st.entropy(T)
        cols["f"][i] = fc
        cols["S"][i] = S
        cols["u"][i] = fc + T * S
        cols["cv"][i] = st.specific_heat(T)
        cols["m"][i] = -(fhp - fhm) / (2.0 * dh)
        cols["chi"][i] = -(fhp - 2.0 * fc + fhm) / dh**2
        cols["ms"][i] = -(fsp - fsm) / (2.0 * dhs)
        cols["chis"][i] = -(fsp - 2.0 * fc + fsm) / dhs**2

    zp = st.zero_point
    reference = st.saddles["centre"]
    return ThermoCurves(
        temperature=temps,
        f=cols["f"], u=cols["u"], S=cols["S"], c_v=cols["cv"],
        m=cols["m"], m_s=cols["ms"], chi=cols["chi"], chi_s=cols["chis"],
        e0=st.free_energy("centre", 0.0, include_zero_point=include_zero_point),
        m_classical=reference.m_uniform,
        m_s_classical=reference.m_staggered,
        m_zero_point=-(zp["h+"] - zp["h-"]) / (2.0 * dh),
        m_s_zero_point=-(zp["hs+"] - zp["hs-"]) / (2.0 * dhs),
        saddle=reference,
        parameters=reference.parameters,
        integration=integrator.config,
        h_step=dh,
        h_s_step=dhs,
        include_zero_point=bool(include_zero_point),
        metadata={
            "scheme": "fixed T=0 saddle point; T enters only via Bose occupation",
            "equations": "classical energy eps_cl, saddle-point equations, Gaussian dispersion omega_pm, one-loop free energy, closed-form entropy and specific heat; m, m_s, chi, chi_s as field derivatives of the one-loop free energy",
            "neel_temperature": "none in this scheme (order of the background is T independent)",
        },
    )


def thermodynamic_point(
    J: float = 1.0,
    h: float = 0.0,
    Omega: float = 1.0,
    temperature: float = 0.0,
    *,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    lattice: HoneycombLattice | None = None,
    integration_config: IntegrationConfig | BrillouinZoneIntegrator | None = None,
    h_step: float = 1e-3,
    h_s_step: float = 1e-3,
    include_zero_point: bool = True,
    stencil: FixedSaddleStencil | None = None,
) -> ThermoPoint:
    """Single-temperature version of :func:`thermodynamic_curves`."""
    curves = thermodynamic_curves(
        J, h, Omega, [float(temperature)], z=z, lattice=lattice,
        integration_config=integration_config, h_step=h_step, h_s_step=h_s_step,
        include_zero_point=include_zero_point, stencil=stencil,
    )
    return ThermoPoint(
        temperature=float(temperature),
        f=float(curves.f[0]), u=float(curves.u[0]), S=float(curves.S[0]), c_v=float(curves.c_v[0]),
        m=float(curves.m[0]), m_s=float(curves.m_s[0]),
        chi=float(curves.chi[0]), chi_s=float(curves.chi_s[0]),
        e0=curves.e0,
        m_classical=curves.m_classical, m_s_classical=curves.m_s_classical,
        m_zero_point=curves.m_zero_point, m_s_zero_point=curves.m_s_zero_point,
        parameters=curves.parameters,
    )
