"""Thermodynamic observables from the Gaussian fluctuation determinant.

All expressions belong to the one-loop (Gaussian) thermodynamics.  Everything is
reported **per lattice site** (the primitive cell contains two sites), and we
work in units with ``hbar = k_B = 1``, energies measured in the unit of ``J``.

Free energy per site
--------------------

.. math::

    f = \\varepsilon_{\\rm cl}
      + \\frac{1}{4N_c}\\sum_{\\mathbf k,\\lambda}\\omega_\\lambda(\\mathbf k)
      + \\frac{k_B T}{2N_c}\\sum_{\\mathbf k,\\lambda}
        \\ln\\!\\left[1 - e^{-\\beta\\omega_\\lambda(\\mathbf k)}\\right],

which becomes, in the thermodynamic limit,

.. math::

    f = \\varepsilon_{\\rm cl}
      + \\frac14 \\sum_\\lambda \\langle \\omega_\\lambda\\rangle_{\\rm BZ}
      + \\frac{T}{2} \\sum_\\lambda
        \\left\\langle \\ln\\left(1 - e^{-\\omega_\\lambda/T}\\right)\\right\\rangle_{\\rm BZ}.

The three terms are exposed separately (classical / zero-point / thermal) as
required by PRD Sec. 8.4.  The middle term is the zero-point energy
divided by the number of sites.

Entropy
-------

.. math::

    \\frac{S}{N} = \\frac{k_B}{2N_c}\\sum_{\\mathbf k,\\lambda}
        \\left[(1+n)\\ln(1+n) - n\\ln n\\right],
    \\qquad n = n_B(\\omega) = \\frac{1}{e^{\\beta\\omega}-1}.

Using :math:`x = \\beta\\omega` the bracket simplifies **exactly** to
:math:`x\\,n(x) - \\ln(1 - e^{-x})`, which is the form evaluated here because it
is free of the ``0 * log 0`` cancellation that plagues the literal expression at
low temperature.

Specific heat
-------------

.. math::

    \\frac{C_V}{N} = \\frac{k_B}{2N_c}\\sum_{\\mathbf k,\\lambda}
        (\\beta\\omega)^2 n (1+n)
    \\;=\\; \\frac{1}{2}\\sum_\\lambda
        \\left\\langle \\frac{x^2}{4\\sinh^2(x/2)} \\right\\rangle_{\\rm BZ},

the ``sinh`` form again being the numerically stable rewriting of
``x^2 n (1+n)``.

One-loop effective potential
----------------------------
For ``h = 0`` and an arbitrary (not necessarily stationary) canted background
parameterised by ``theta``:

.. math::

    V_0(\\theta) = -\\frac{zJ}{2}c^2 - \\Omega s, \\qquad
    \\alpha(\\theta) = zJ c^2 + \\Omega s, \\qquad
    \\omega_\\pm^2(\\mathbf k;\\theta) = 4\\alpha\\left[\\alpha \\pm J s^2|\\gamma_{\\mathbf k}|\\right].
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..lattice.honeycomb import HoneycombLattice
from ..model.hamiltonian import classical_energy
from ..model.parameters import HONEYCOMB_COORDINATION_NUMBER, ModelParameters
from ..saddle_point.solver import SaddlePointResult, solve_saddle_point
from ..spin_wave.dispersion import dispersion, excitation_gap
from .integration import BrillouinZoneIntegrator, IntegrationConfig

__all__ = [
    "FreeEnergyResult",
    "TemperatureScan",
    "FieldScan",
    "bose_occupation",
    "effective_potential",
    "entropy",
    "free_energy",
    "ground_state_energy",
    "log1mexp",
    "scan_field",
    "scan_temperature",
    "specific_heat",
    "spectrum_on_grid",
    "zero_point_energy",
]


# ---------------------------------------------------------------------------
# Numerically stable helpers
# ---------------------------------------------------------------------------


def log1mexp(x: ArrayLike) -> NDArray[np.float64]:
    """Numerically stable ``log(1 - exp(-x))`` for ``x > 0`` (PRD Sec. 8.4).

    Uses the standard two-branch evaluation

    * ``x < ln 2``:  ``log(-expm1(-x))`` — accurate as ``x -> 0``,
    * ``x >= ln 2``: ``log1p(-exp(-x))`` — accurate as ``x -> inf``,

    returning ``-inf`` at ``x = 0`` and ``NaN`` for ``x < 0``.
    """
    arr = np.asarray(x, dtype=float)
    out = np.full(arr.shape, np.nan, dtype=float)
    small = (arr > 0.0) & (arr < math.log(2.0))
    large = arr >= math.log(2.0)
    with np.errstate(divide="ignore"):
        out[small] = np.log(-np.expm1(-arr[small]))
    out[large] = np.log1p(-np.exp(-arr[large]))
    out[arr == 0.0] = -np.inf
    return out


def bose_occupation(omega: ArrayLike, temperature: float) -> NDArray[np.float64]:
    """Bose factor ``n_B(omega) = 1/(exp(omega/T) - 1)``.

    Evaluated as ``1/expm1(omega/T)`` to stay accurate at both small and large
    ``omega/T``.  Returns ``0`` at ``T = 0`` for ``omega > 0`` and ``inf`` for
    ``omega = 0`` at any ``T > 0``.
    """
    w = np.asarray(omega, dtype=float)
    if temperature <= 0.0:
        return np.zeros_like(w)
    x = w / temperature
    with np.errstate(divide="ignore", over="ignore"):
        return 1.0 / np.expm1(x)


# ---------------------------------------------------------------------------
# Spectrum on the integration grid
# ---------------------------------------------------------------------------


def spectrum_on_grid(
    integrator: BrillouinZoneIntegrator,
    saddle: SaddlePointResult,
    *,
    lattice: HoneycombLattice | None = None,
) -> NDArray[np.float64]:
    """Evaluate both branches on the quadrature grid.

    Returns
    -------
    ``(N**2, 2)`` array whose columns are ``omega_-`` and ``omega_+``, i.e. the
    ``lambda = -, +`` summed over in the free energy, entropy and specific heat.
    """
    k, _ = integrator.sample()
    lat = lattice if lattice is not None else integrator.lattice
    result = dispersion(k, saddle=saddle, lattice=lat)
    omegas = np.stack([np.asarray(result.omega_minus), np.asarray(result.omega_plus)], axis=-1)
    if not np.all(np.isfinite(omegas)):
        raise FloatingPointError(
            "the Gaussian spectrum is not real on the whole Brillouin zone; "
            "the background is dynamically unstable for these parameters"
        )
    return omegas


# ---------------------------------------------------------------------------
# Free energy
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FreeEnergyResult:
    """Free energy per lattice site decomposed into its three contributions.

    Attributes
    ----------
    classical:
        ``eps_cl``.
    zero_point:
        ``(1/4) sum_lambda <omega_lambda>_BZ``, the ``T``-independent quantum
        fluctuation term of ``f`` (the zero-point energy per site).
    thermal:
        ``(T/2) sum_lambda <ln(1 - exp(-omega/T))>_BZ``, the thermal term of
        ``f``.  Zero at ``T = 0``.
    total:
        Their sum, ``f``.
    temperature:
        The temperature used, in units of ``J``'s unit.
    """

    classical: float
    zero_point: float
    thermal: float
    total: float
    temperature: float
    parameters: ModelParameters
    integration: IntegrationConfig

    def as_dict(self) -> dict[str, float | int | bool | str]:
        d: dict[str, float | int | bool | str] = {
            "T": self.temperature,
            "f_classical": self.classical,
            "f_zero_point": self.zero_point,
            "f_thermal": self.thermal,
            "f_total": self.total,
        }
        d.update({k: v for k, v in self.parameters.as_dict().items()})
        d.update({f"integration_{k}": v for k, v in self.integration.as_dict().items()})
        return d


def free_energy(
    J: float = 1.0,
    h: float = 0.0,
    Omega: float = 1.0,
    temperature: float = 0.0,
    *,
    lattice: HoneycombLattice | None = None,
    integration_config: IntegrationConfig | BrillouinZoneIntegrator | None = None,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    saddle: SaddlePointResult | None = None,
    h_s: float = 0.0,
) -> FreeEnergyResult:
    """One-loop free energy per lattice site.

    The background is the ``T = 0`` stationary point of the classical energy eps_cl for the
    given fields and the Gaussian spectrum is temperature independent:
    temperature enters **only** through the Bose occupation of the modes.

    Parameters
    ----------
    J, h, Omega:
        Model parameters (energy units).
    h_s:
        Staggered longitudinal field (default ``0``, see
        :mod:`qih.model.hamiltonian`).  Ignored when ``saddle`` is supplied,
        whose ``parameters.h_s`` is used instead.
    temperature:
        ``T`` in the same energy unit (``k_B = 1``).  ``T = 0`` drops the thermal
        term exactly.
    lattice:
        Geometry; defaults to ``HoneycombLattice()``.
    integration_config:
        Either an :class:`IntegrationConfig` or a ready
        :class:`BrillouinZoneIntegrator` (reused across calls in scans).
    saddle:
        Pre-computed saddle point; solved on demand when omitted.

    Returns
    -------
    :class:`FreeEnergyResult`.
    """
    if temperature < 0.0:
        raise ValueError(f"temperature must be non-negative, got {temperature!r}")

    lat = lattice if lattice is not None else HoneycombLattice()
    integrator = _as_integrator(integration_config, lat)
    if saddle is None:
        saddle = solve_saddle_point(J=J, h=h, Omega=Omega, z=z, h_s=h_s)
    else:
        h_s = saddle.parameters.h_s

    omegas = spectrum_on_grid(integrator, saddle, lattice=lat)
    _, weights = integrator.sample()
    w = weights.reshape(-1, 1)

    # Zero-point term: (1/4) * sum_lambda <omega_lambda>.
    zero_point = 0.25 * float(np.sum(w * omegas))

    # Thermal term: (T/2) * sum_lambda <log(1 - exp(-omega/T))>.
    if temperature > 0.0:
        x = omegas / temperature
        thermal = 0.5 * temperature * float(np.sum(w * log1mexp(x)))
    else:
        thermal = 0.0

    eps_cl = float(classical_energy(saddle.theta_A, saddle.theta_B, J, h, Omega, z, h_s=h_s))
    return FreeEnergyResult(
        classical=eps_cl,
        zero_point=zero_point,
        thermal=thermal,
        total=eps_cl + zero_point + thermal,
        temperature=float(temperature),
        parameters=saddle.parameters,
        integration=integrator.config,
    )


def zero_point_energy(
    J: float = 1.0,
    h: float = 0.0,
    Omega: float = 1.0,
    *,
    lattice: HoneycombLattice | None = None,
    integration_config: IntegrationConfig | BrillouinZoneIntegrator | None = None,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    saddle: SaddlePointResult | None = None,
) -> float:
    """Zero-point energy per lattice site divided by ``2 N_c``.

    Equals ``(1/4) sum_lambda <omega_lambda>_BZ``.
    """
    return free_energy(
        J, h, Omega, 0.0, lattice=lattice, integration_config=integration_config,
        z=z, saddle=saddle,
    ).zero_point


def ground_state_energy(
    J: float = 1.0,
    h: float = 0.0,
    Omega: float = 1.0,
    lattice: HoneycombLattice | None = None,
    integration_config: IntegrationConfig | BrillouinZoneIntegrator | None = None,
    *,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    saddle: SaddlePointResult | None = None,
) -> FreeEnergyResult:
    """Ground-state energy per lattice site in the semiclassical (one-loop) theory.

    This is the one-loop free energy per site evaluated at ``T = 0``, i.e. the
    ``T = 0`` effective potential at the stationary angle:

    .. math::

        e_0 = \\varepsilon_{\\rm cl}
            + \\frac14\\sum_{\\lambda=\\pm}\\int_{\\rm BZ}\\frac{d^2k}{A_{\\rm BZ}}
              \\omega_\\lambda(\\mathbf k).

    The classical part alone is ``eps_cl``; the second term is the zero-point
    energy.  Both are returned separately in the result so that the
    size of the quantum correction is visible.
    """
    return free_energy(
        J, h, Omega, 0.0, lattice=lattice, integration_config=integration_config,
        z=z, saddle=saddle,
    )


# ---------------------------------------------------------------------------
# Entropy and specific heat
# ---------------------------------------------------------------------------


def _numeric_derivative(
    f: Callable[[float], float],
    t: float,
    *,
    order: int,
    rel_step: float,
    min_step: float,
) -> float:
    """Central finite difference of order 1 or 2 with a guarded step size.

    The step is ``max(rel_step * t, min_step)``, which prevents differencing at
    points that are numerically too close together (PRD Sec. 8.6) while keeping
    the relative accuracy roughly constant across decades of ``T``.
    """
    dt = max(rel_step * abs(t), min_step)
    if t - dt <= 0.0:
        dt = 0.5 * t
    if dt <= 0.0:
        raise ValueError("cannot take a numerical temperature derivative at T = 0")
    if order == 1:
        return (f(t + dt) - f(t - dt)) / (2.0 * dt)
    if order == 2:
        return (f(t + dt) - 2.0 * f(t) + f(t - dt)) / dt**2
    raise ValueError(f"order must be 1 or 2, got {order!r}")


def entropy(
    J: float = 1.0,
    h: float = 0.0,
    Omega: float = 1.0,
    temperature: float = 0.1,
    *,
    lattice: HoneycombLattice | None = None,
    integration_config: IntegrationConfig | BrillouinZoneIntegrator | None = None,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    saddle: SaddlePointResult | None = None,
    method: Literal["analytic", "numeric"] = "analytic",
    rel_step: float = 1e-3,
    min_step: float = 1e-6,
    h_s: float = 0.0,
) -> float:
    """Entropy per lattice site.

    Two strategies (PRD Sec. 8.5), selected by ``method``:

    ``"analytic"`` (default)
        the closed-form entropy, evaluated with the exact rewriting
        ``(1+n)ln(1+n) - n ln n = x n(x) - ln(1 - e^{-x})``, ``x = omega/T``.
        This is the closed-form expression and involves no
        differentiation.

    ``"numeric"``
        Central finite difference of ``S = -dF/dT`` (the definition), used as a
        cross-check that the closed form is the true temperature derivative of
        the one-loop free energy.  The spectrum is temperature independent, so the two agree to
        the accuracy of the difference formula.

    Returns ``0`` at ``T = 0``.
    """
    if temperature < 0.0:
        raise ValueError(f"temperature must be non-negative, got {temperature!r}")
    if temperature == 0.0:
        return 0.0

    lat = lattice if lattice is not None else HoneycombLattice()
    integrator = _as_integrator(integration_config, lat)
    if saddle is None:
        saddle = solve_saddle_point(J=J, h=h, Omega=Omega, z=z, h_s=h_s)

    if method == "numeric":
        def f_of_T(t: float) -> float:
            return free_energy(
                J, h, Omega, t, lattice=lat, integration_config=integrator, z=z, saddle=saddle
            ).total

        return -_numeric_derivative(
            f_of_T, float(temperature), order=1, rel_step=rel_step, min_step=min_step
        )

    if method != "analytic":
        raise ValueError(f"method must be 'analytic' or 'numeric', got {method!r}")

    omegas = spectrum_on_grid(integrator, saddle, lattice=lat)
    _, weights = integrator.sample()
    w = weights.reshape(-1, 1)
    x = omegas / temperature
    # s(x) = x n(x) - log(1 - e^{-x}); identical to the bracket of the closed form, but free
    # of the 0*log(0) cancellation.  Zero modes carry no entropy in this
    # harmonic expression and are excluded explicitly.
    positive = x > 0.0
    integrand = np.zeros_like(x)
    xp = x[positive]
    integrand[positive] = xp / np.expm1(xp) - log1mexp(xp)
    return 0.5 * float(np.sum(w * integrand))


def specific_heat(
    J: float = 1.0,
    h: float = 0.0,
    Omega: float = 1.0,
    temperature: float = 0.1,
    *,
    lattice: HoneycombLattice | None = None,
    integration_config: IntegrationConfig | BrillouinZoneIntegrator | None = None,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    saddle: SaddlePointResult | None = None,
    method: Literal["analytic", "numeric"] = "analytic",
    rel_step: float = 1e-2,
    min_step: float = 1e-5,
    h_s: float = 0.0,
) -> float:
    """Specific heat per lattice site.

    ``"analytic"`` (default)
        the closed-form specific heat,
        ``C_V/N = (1/(2 N_c)) sum_{k,lambda} (beta omega)^2 n (1 + n)``,
        evaluated through the algebraically identical and numerically stable
        form ``x^2 / (4 sinh^2(x/2))``.

    ``"numeric"``
        ``C_V = -T d^2 F / dT^2`` by a guarded central second difference, the
        fallback required by PRD Sec. 8.6.

    Returns ``0`` at ``T = 0``.
    """
    if temperature < 0.0:
        raise ValueError(f"temperature must be non-negative, got {temperature!r}")
    if temperature == 0.0:
        return 0.0

    lat = lattice if lattice is not None else HoneycombLattice()
    integrator = _as_integrator(integration_config, lat)
    if saddle is None:
        saddle = solve_saddle_point(J=J, h=h, Omega=Omega, z=z, h_s=h_s)

    if method == "numeric":
        def f_of_T(t: float) -> float:
            return free_energy(
                J, h, Omega, t, lattice=lat, integration_config=integrator, z=z, saddle=saddle
            ).total

        second = _numeric_derivative(
            f_of_T, float(temperature), order=2, rel_step=rel_step, min_step=min_step
        )
        return -float(temperature) * second

    if method != "analytic":
        raise ValueError(f"method must be 'analytic' or 'numeric', got {method!r}")

    omegas = spectrum_on_grid(integrator, saddle, lattice=lat)
    _, weights = integrator.sample()
    w = weights.reshape(-1, 1)
    x = omegas / temperature
    # x^2 n (1 + n) = x^2 / (4 sinh^2(x/2)).  Clipping the argument at 350
    # keeps sinh finite (sinh(350) ~ 1e152, so its square is still finite) while
    # the resulting integrand is already zero to machine precision there.
    positive = x > 0.0
    integrand = np.zeros_like(x)
    sinh_half = np.sinh(0.5 * np.clip(x[positive], 0.0, 700.0))
    integrand[positive] = x[positive] ** 2 / (4.0 * sinh_half**2)
    return 0.5 * float(np.sum(w * integrand))


# ---------------------------------------------------------------------------
# One-loop effective potential
# ---------------------------------------------------------------------------


def effective_potential(
    theta: float,
    J: float = 1.0,
    Omega: float = 1.0,
    temperature: float = 0.0,
    *,
    lattice: HoneycombLattice | None = None,
    integration_config: IntegrationConfig | BrillouinZoneIntegrator | None = None,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
) -> float:
    """One-loop effective potential per site at ``h = 0``.

    .. math::

        V_{\\rm eff}(\\theta, T) = V_0(\\theta)
            + \\frac14\\sum_\\lambda \\langle\\omega_\\lambda(\\theta)\\rangle_{\\rm BZ}
            + \\frac{k_B T}{2}\\sum_\\lambda
              \\left\\langle\\ln\\left(1 - e^{-\\beta\\omega_\\lambda}\\right)\\right\\rangle_{\\rm BZ},

    with ``V_0 = -(zJ/2) c^2 - Omega s``,
    ``alpha(theta) = zJ c^2 + Omega s`` and
    ``omega_pm^2 = 4 alpha [alpha ± J s^2 |gamma_k|]``.

    The background ``theta`` need **not** be stationary; the fluctuation-corrected
    saddle point follows from ``dV_eff/dtheta = 0`` and the
    renormalised critical point from ``d^2 V_eff/dtheta^2 = 0``.
    Only ``h = 0`` is covered.

    Raises
    ------
    ValueError
        If ``omega_-^2`` becomes negative on the grid, i.e. the background is
        dynamically unstable and the one-loop expression is not defined.
    """
    lat = lattice if lattice is not None else HoneycombLattice()
    integrator = _as_integrator(integration_config, lat)

    c, s = math.cos(theta), math.sin(theta)
    V0 = -0.5 * z * J * c**2 - Omega * s  # classical part V_0
    alpha = z * J * c**2 + Omega * s  # alpha(theta) = zJ c^2 + Omega s

    k, weights = integrator.sample()
    gamma_abs = np.asarray(lat.structure_factor_magnitude(k), dtype=float)
    coupling = J * s**2 * gamma_abs
    w2 = np.stack(
        [4.0 * alpha * (alpha - coupling), 4.0 * alpha * (alpha + coupling)], axis=-1
    )  # effective-potential branches omega_pm^2
    if np.any(w2 < -1e-12 * max(alpha**2, 1.0)):
        raise ValueError(
            f"omega_-^2 < 0 at theta = {theta!r}: the background is dynamically unstable"
        )
    omegas = np.sqrt(np.clip(w2, 0.0, None))

    w = weights.reshape(-1, 1)
    value = V0 + 0.25 * float(np.sum(w * omegas))  # T = 0 effective potential
    if temperature > 0.0:
        value += 0.5 * temperature * float(np.sum(w * log1mexp(omegas / temperature)))  # thermal part of the effective potential
    return value


# ---------------------------------------------------------------------------
# Scans
# ---------------------------------------------------------------------------


def _as_integrator(
    config: IntegrationConfig | BrillouinZoneIntegrator | None,
    lattice: HoneycombLattice,
) -> BrillouinZoneIntegrator:
    """Accept a config, a ready integrator, or nothing (defaults)."""
    if isinstance(config, BrillouinZoneIntegrator):
        return config
    cfg = config if config is not None else IntegrationConfig()
    return BrillouinZoneIntegrator(lattice, grid_size=cfg.grid_size, shifted=cfg.shifted)


@dataclass(frozen=True, slots=True)
class TemperatureScan:
    """``F(T)``, ``S(T)``, ``C_V(T)`` at fixed fields, per lattice site."""

    temperature: NDArray[np.float64]
    free_energy: NDArray[np.float64]
    free_energy_classical: NDArray[np.float64]
    free_energy_zero_point: NDArray[np.float64]
    free_energy_thermal: NDArray[np.float64]
    entropy: NDArray[np.float64]
    specific_heat: NDArray[np.float64]
    parameters: ModelParameters
    integration: IntegrationConfig
    method: str
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dataframe(self):  # pragma: no cover - thin pandas wrapper
        import pandas as pd

        return pd.DataFrame(
            {
                "T": self.temperature,
                "T_over_J": self.temperature / self.parameters.J,
                "F": self.free_energy,
                "F_classical": self.free_energy_classical,
                "F_zero_point": self.free_energy_zero_point,
                "F_thermal": self.free_energy_thermal,
                "S": self.entropy,
                "C_V": self.specific_heat,
            }
        )


def scan_temperature(
    J: float = 1.0,
    h: float = 0.0,
    Omega: float = 1.0,
    temperatures: Iterable[float] | None = None,
    *,
    t_min: float = 0.05,
    t_max: float = 5.0,
    points: int = 101,
    lattice: HoneycombLattice | None = None,
    integration_config: IntegrationConfig | BrillouinZoneIntegrator | None = None,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    method: Literal["analytic", "numeric"] = "analytic",
) -> TemperatureScan:
    """Temperature sweep of ``F``, ``S`` and ``C_V`` (PRD Sec. 8.7).

    The saddle point and the Brillouin-zone spectrum are computed **once** and
    reused at every temperature, since the Gaussian spectrum ``omega_pm`` is
    temperature independent ("temperature-independent harmonic
    spectrum").
    """
    lat = lattice if lattice is not None else HoneycombLattice()
    integrator = _as_integrator(integration_config, lat)
    saddle = solve_saddle_point(J=J, h=h, Omega=Omega, z=z)

    if temperatures is None:
        if points < 2:
            raise ValueError("points must be at least 2")
        temps = np.linspace(float(t_min), float(t_max), int(points))
    else:
        temps = np.asarray(list(temperatures), dtype=float)
    if np.any(temps < 0.0):
        raise ValueError("temperatures must be non-negative")

    n = temps.size
    out = {name: np.empty(n, dtype=float) for name in
           ("F", "F_cl", "F_zp", "F_th", "S", "C")}
    for i, t in enumerate(temps):
        fe = free_energy(
            J, h, Omega, float(t), lattice=lat, integration_config=integrator, z=z, saddle=saddle
        )
        out["F"][i] = fe.total
        out["F_cl"][i] = fe.classical
        out["F_zp"][i] = fe.zero_point
        out["F_th"][i] = fe.thermal
        out["S"][i] = entropy(
            J, h, Omega, float(t), lattice=lat, integration_config=integrator,
            z=z, saddle=saddle, method=method,
        )
        out["C"][i] = specific_heat(
            J, h, Omega, float(t), lattice=lat, integration_config=integrator,
            z=z, saddle=saddle, method=method,
        )

    return TemperatureScan(
        temperature=temps,
        free_energy=out["F"],
        free_energy_classical=out["F_cl"],
        free_energy_zero_point=out["F_zp"],
        free_energy_thermal=out["F_th"],
        entropy=out["S"],
        specific_heat=out["C"],
        parameters=saddle.parameters,
        integration=integrator.config,
        method=method,
        metadata={
            "equations": "one-loop free energy per site, closed-form entropy and specific heat",
            "gap": excitation_gap(J, Omega, z) if h == 0.0 else float("nan"),
        },
    )


@dataclass(frozen=True, slots=True)
class FieldScan:
    """``F(Omega)``, ``m_s(Omega)`` and ``Delta(Omega)`` at fixed ``T`` and ``h``."""

    Omega: NDArray[np.float64]
    free_energy: NDArray[np.float64]
    free_energy_classical: NDArray[np.float64]
    free_energy_zero_point: NDArray[np.float64]
    free_energy_thermal: NDArray[np.float64]
    m_staggered: NDArray[np.float64]
    m_uniform: NDArray[np.float64]
    m_transverse: NDArray[np.float64]
    gap: NDArray[np.float64]
    entropy: NDArray[np.float64]
    specific_heat: NDArray[np.float64]
    J: float
    h: float
    z: int
    temperature: float
    integration: IntegrationConfig
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def omega_over_J(self) -> NDArray[np.float64]:
        return self.Omega / self.J

    def to_dataframe(self):  # pragma: no cover - thin pandas wrapper
        import pandas as pd

        return pd.DataFrame(
            {
                "Omega": self.Omega,
                "Omega_over_J": self.omega_over_J,
                "F": self.free_energy,
                "F_classical": self.free_energy_classical,
                "F_zero_point": self.free_energy_zero_point,
                "F_thermal": self.free_energy_thermal,
                "m_staggered": self.m_staggered,
                "m_uniform": self.m_uniform,
                "m_transverse": self.m_transverse,
                "gap": self.gap,
                "S": self.entropy,
                "C_V": self.specific_heat,
            }
        )


def scan_field(
    J: float = 1.0,
    h: float = 0.0,
    omega_values: Iterable[float] | None = None,
    temperature: float = 0.0,
    *,
    omega_min: float = 0.0,
    omega_max: float | None = None,
    points: int = 101,
    lattice: HoneycombLattice | None = None,
    integration_config: IntegrationConfig | BrillouinZoneIntegrator | None = None,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    method: Literal["analytic", "numeric"] = "analytic",
) -> FieldScan:
    """Transverse-field sweep of the one-loop thermodynamics (PRD Sec. 8.7).

    Produces ``F(Omega)``, the order parameters, and the gap ``Delta(Omega)``
    (the gap Delta = 2 sqrt((zJ)^2 - Omega^2) below ``Omega_c``).
    """
    lat = lattice if lattice is not None else HoneycombLattice()
    integrator = _as_integrator(integration_config, lat)

    if omega_values is None:
        if omega_max is None:
            omega_max = 1.5 * z * J
        if points < 2:
            raise ValueError("points must be at least 2")
        omegas = np.linspace(float(omega_min), float(omega_max), int(points))
    else:
        omegas = np.asarray(list(omega_values), dtype=float)

    n = omegas.size
    cols = {
        name: np.empty(n, dtype=float)
        for name in ("F", "F_cl", "F_zp", "F_th", "ms", "mu", "mx", "gap", "S", "C")
    }
    seed: tuple[float, float] | None = None
    for i, omega in enumerate(omegas):
        saddle = solve_saddle_point(J=J, h=h, Omega=float(omega), z=z, initial_guess=seed)
        seed = (saddle.theta_A, saddle.theta_B)
        fe = free_energy(
            J, h, float(omega), temperature, lattice=lat, integration_config=integrator,
            z=z, saddle=saddle,
        )
        cols["F"][i] = fe.total
        cols["F_cl"][i] = fe.classical
        cols["F_zp"][i] = fe.zero_point
        cols["F_th"][i] = fe.thermal
        cols["ms"][i] = saddle.m_staggered
        cols["mu"][i] = saddle.m_uniform
        cols["mx"][i] = saddle.m_transverse
        cols["gap"][i] = excitation_gap(J, float(omega), z) if h == 0.0 else np.nan
        cols["S"][i] = entropy(
            J, h, float(omega), temperature, lattice=lat, integration_config=integrator,
            z=z, saddle=saddle, method=method,
        )
        cols["C"][i] = specific_heat(
            J, h, float(omega), temperature, lattice=lat, integration_config=integrator,
            z=z, saddle=saddle, method=method,
        )

    return FieldScan(
        Omega=omegas,
        free_energy=cols["F"],
        free_energy_classical=cols["F_cl"],
        free_energy_zero_point=cols["F_zp"],
        free_energy_thermal=cols["F_th"],
        m_staggered=cols["ms"],
        m_uniform=cols["mu"],
        m_transverse=cols["mx"],
        gap=cols["gap"],
        entropy=cols["S"],
        specific_heat=cols["C"],
        J=float(J),
        h=float(h),
        z=int(z),
        temperature=float(temperature),
        integration=integrator.config,
        metadata={"equations": "one-loop free energy per site and gap Delta = 2 sqrt((zJ)^2 - Omega^2); order parameters m_u, m_s, m_x"},
    )
