"""Two-sublattice saddle-point solver.

Equations solved
----------------
Saddle-point equations:

.. math::

    s_A (h - z J c_B) - \\Omega c_A = 0, \\qquad
    s_B (h - z J c_A) - \\Omega c_B = 0,

which are the stationarity conditions of the classical energy per site
``eps_cl``.

Strategy
--------
The saddle-point equations admit several solutions (uniform, canted Néel, and
their mirror images).  The physically relevant one is the *global minimum* of
``eps_cl``.  We therefore

1. minimise :math:`\\varepsilon_{\\rm cl}(\\theta_A,\\theta_B)` from a
   deterministic set of starting angles (a coarse grid plus the analytic
   ``h = 0`` solution and the uniform solution), then
2. polish the best candidate with a Newton-type root finder applied directly to
   the saddle-point equations, and
3. report the residual and the Hessian eigenvalues so that the caller can verify
   both convergence and local stability.

Sign convention
---------------
At ``h = 0`` the two Néel solutions ``(theta, pi - theta)`` and
``(pi - theta, theta)`` are degenerate.  We always return the branch with
``c_A >= c_B``, i.e. ``m_s >= 0``.  The same convention is applied at finite
``h``, so the staggered magnetization returned by this module is non-negative.
With a staggered field ``h_s != 0`` the sublattices are inequivalent and the
labels are **not** swapped: the branch is whatever the search (or the seed,
when ``coarse_grid=0``) converges to.

Units
-----
``J``, ``h``, ``Omega`` and all energies share the same unit; angles are in
radians; magnetizations are Pauli-matrix expectation values, ``|m| <= 1``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize, root

from ..model.hamiltonian import (
    classical_energy,
    energy_hessian,
    saddle_point_residuals,
    staggered_magnetization,
    sublattice_magnetizations,
    transverse_magnetization,
    uniform_magnetization,
)
from ..model.parameters import HONEYCOMB_COORDINATION_NUMBER, ModelParameters

__all__ = [
    "SaddlePointResult",
    "TransverseFieldScan",
    "Regime",
    "analytic_saddle_point_h0",
    "classify_regime",
    "critical_transverse_field",
    "instability_line",
    "scan_transverse_field",
    "solve_saddle_point",
]

Regime = Literal["neel", "critical", "polarized"]


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SaddlePointResult:
    """Outcome of a saddle-point calculation.

    Attributes
    ----------
    theta_A, theta_B:
        Coherent-state polar angles (radians) of the two sublattices.
    m_A, m_B:
        Longitudinal sublattice magnetizations ``cos(theta_mu)``.
    m_uniform:
        ``(m_A + m_B) / 2``.
    m_staggered:
        ``(m_A - m_B) / 2``.
    m_transverse:
        ``(s_A + s_B) / 2``.
    energy:
        Classical energy per lattice site.
    converged:
        True when ``residual <= tol``.
    residual:
        Euclidean norm of the pair of left-hand sides of the saddle-point equations.
    hessian_eigenvalues:
        Eigenvalues of the ``(theta_A, theta_B)`` Hessian of the classical energy eps_cl; both
        positive means a local minimum (locally stable saddle point).
    is_local_minimum:
        Convenience flag derived from ``hessian_eigenvalues``.
    method:
        ``"analytic"`` when the closed-form ``h = 0`` solution was used,
        ``"numeric"`` otherwise.
    parameters:
        Copy of the parameters that produced the result (reproducibility).
    """

    theta_A: float
    theta_B: float
    m_A: float
    m_B: float
    m_uniform: float
    m_staggered: float
    m_transverse: float
    energy: float
    converged: bool
    residual: float
    hessian_eigenvalues: tuple[float, float]
    is_local_minimum: bool
    method: str
    parameters: ModelParameters

    def as_dict(self) -> dict[str, float | bool | str]:
        """Flat, serialisable view used by the result writers."""
        return {
            "J": self.parameters.J,
            "h": self.parameters.h,
            "Omega": self.parameters.Omega,
            "z": self.parameters.z,
            "theta_A": self.theta_A,
            "theta_B": self.theta_B,
            "m_A": self.m_A,
            "m_B": self.m_B,
            "m_uniform": self.m_uniform,
            "m_staggered": self.m_staggered,
            "m_transverse": self.m_transverse,
            "energy": self.energy,
            "converged": self.converged,
            "residual": self.residual,
            "hessian_eigenvalue_min": min(self.hessian_eigenvalues),
            "hessian_eigenvalue_max": max(self.hessian_eigenvalues),
            "is_local_minimum": self.is_local_minimum,
            "method": self.method,
        }


def _build_result(
    theta_A: float,
    theta_B: float,
    params: ModelParameters,
    *,
    method: str,
    tol: float,
) -> SaddlePointResult:
    """Assemble a :class:`SaddlePointResult` from a pair of angles."""
    J, h, Omega, z, h_s = params.J, params.h, params.Omega, params.z, params.h_s

    # Convention: the branch with the larger cos(theta) is labelled A (m_s >= 0).
    # Only meaningful while the sublattices are equivalent, i.e. at h_s = 0.
    if h_s == 0.0 and math.cos(theta_B) > math.cos(theta_A):
        theta_A, theta_B = theta_B, theta_A

    m_A, m_B = sublattice_magnetizations(theta_A, theta_B)
    r_A, r_B = saddle_point_residuals(theta_A, theta_B, J, h, Omega, z, h_s=h_s)
    residual = float(math.hypot(float(r_A), float(r_B)))
    hess = energy_hessian(theta_A, theta_B, J, h, Omega, z, h_s=h_s)
    eigenvalues = np.linalg.eigvalsh(hess)

    return SaddlePointResult(
        theta_A=float(theta_A),
        theta_B=float(theta_B),
        m_A=float(m_A),
        m_B=float(m_B),
        m_uniform=float(uniform_magnetization(m_A, m_B)),
        m_staggered=float(staggered_magnetization(m_A, m_B)),
        m_transverse=float(transverse_magnetization(theta_A, theta_B)),
        energy=float(classical_energy(theta_A, theta_B, J, h, Omega, z, h_s=h_s)),
        converged=bool(residual <= tol),
        residual=residual,
        hessian_eigenvalues=(float(eigenvalues[0]), float(eigenvalues[1])),
        is_local_minimum=bool(eigenvalues[0] > -tol),
        method=method,
        parameters=params,
    )


# ---------------------------------------------------------------------------
# Analytic reference solution at h = 0
# ---------------------------------------------------------------------------


def analytic_saddle_point_h0(
    J: float,
    Omega: float,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    *,
    spin: float = 0.5,
    lattice_constant: float = 1.0,
) -> SaddlePointResult:
    """Closed-form saddle point at ``h = 0``.

    In the ordered (canted Néel) phase the configuration is parameterised by
    ``n_A = (s, 0, c)`` and ``n_B = (s, 0, -c)``, i.e.
    ``theta_B = pi - theta_A``.  Minimising the ``h = 0`` classical energy gives

    .. math::  \\sin\\theta = \\frac{\\Omega}{zJ}, \\qquad \\Omega < zJ,

    hence :math:`m_s = \\sqrt{1 - (\\Omega/zJ)^2}` and
    :math:`m_x = \\Omega/(zJ)`.  For ``Omega >= zJ`` the minimum saturates at
    ``theta = pi/2`` (fully transverse-polarized state), so ``m_s = 0`` and
    ``m_x = 1``.  The order parameter vanishes at the semiclassical critical field
    :math:`\\Omega_c^{(0)} = zJ`.

    Returns
    -------
    A :class:`SaddlePointResult` with ``method="analytic"``.
    """
    params = ModelParameters(
        J=J, h=0.0, Omega=Omega, spin=spin, z=z, lattice_constant=lattice_constant
    )
    s = min(Omega / (z * J), 1.0)  # sin(theta) = Omega/zJ, saturating in the polarized regime
    theta = math.asin(s)
    return _build_result(theta, math.pi - theta, params, method="analytic", tol=1e-12)


def critical_transverse_field(J: float, z: int = HONEYCOMB_COORDINATION_NUMBER) -> float:
    """Semiclassical critical field at ``h = 0``: ``Omega_c = z J``."""
    return float(z * J)


def classify_regime(
    Omega: float,
    J: float,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    *,
    tol: float = 1e-12,
) -> Regime:
    """Classify the ``h = 0`` regime relative to ``Omega_c = z J``.

    Returns ``"neel"`` for ``0 <= Omega < Omega_c``, ``"critical"`` at
    ``Omega = Omega_c`` (within ``tol``), and ``"polarized"`` above it.
    """
    omega_c = critical_transverse_field(J, z)
    if abs(Omega - omega_c) <= tol * max(1.0, omega_c):
        return "critical"
    return "neel" if Omega < omega_c else "polarized"


# ---------------------------------------------------------------------------
# Numerical solver
# ---------------------------------------------------------------------------


def _initial_guesses(
    J: float,
    h: float,
    Omega: float,
    z: int,
    coarse: int,
) -> list[tuple[float, float]]:
    """Deterministic set of starting angles for the multi-start minimisation."""
    guesses: list[tuple[float, float]] = []

    # Analytic h = 0 Néel solution (both mirror images).
    s = min(Omega / (z * J), 1.0)
    theta = math.asin(s)
    guesses.append((theta, math.pi - theta))
    guesses.append((math.pi - theta, theta))

    # Uniform candidates: fully polarized along +z, -z and along +x.
    guesses.extend([(0.0, 0.0), (math.pi, math.pi), (math.pi / 2, math.pi / 2)])

    # Uniform solution of s (h - zJ c) = Omega c is unknown in closed form; a coarse grid on
    # [0, pi]^2 makes the search independent of the parameter values.
    grid = np.linspace(0.0, math.pi, coarse)
    guesses.extend((float(a), float(b)) for a in grid for b in grid)
    return guesses


def solve_saddle_point(
    J: float = 1.0,
    h: float = 0.0,
    Omega: float = 1.0,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    initial_guess: tuple[float, float] | None = None,
    *,
    spin: float = 0.5,
    lattice_constant: float = 1.0,
    tol: float = 1e-10,
    coarse_grid: int = 9,
    h_s: float = 0.0,
) -> SaddlePointResult:
    """Solve the saddle-point equations numerically and return the global-minimum branch.

    Parameters
    ----------
    J, h, Omega:
        Model parameters (units of energy, ``J > 0``, ``Omega >= 0``).
    z:
        Coordination number; ``3`` for the honeycomb lattice.
    initial_guess:
        Optional ``(theta_A, theta_B)`` seed.  When given it is prepended to the
        deterministic starting set, *not* used exclusively, so the result stays
        the global minimum.  Pass ``coarse_grid=0`` to restrict the search to the
        supplied seed.
    tol:
        Residual tolerance used to set :attr:`SaddlePointResult.converged` and to
        decide positivity of the Hessian eigenvalues.  The default ``1e-10`` is
        comfortably above what the Newton polish achieves away from the critical
        point (``~1e-15``) but still meaningful exactly at ``Omega = zJ``, where
        the Jacobian of the saddle-point equations becomes singular (the soft mode at
        Gamma) and full double precision is not attainable.
    coarse_grid:
        Linear size of the coarse starting grid on ``[0, pi]^2``.  ``0`` disables
        the multi-start search.
    h_s:
        Staggered longitudinal field (see :mod:`qih.model.hamiltonian`),
        default ``0``.  With ``h_s != 0`` the ``m_s >= 0`` relabelling is
        disabled; combine ``initial_guess`` with ``coarse_grid=0`` to stay on
        a chosen Néel branch (needed for ``-df/dh_s`` at ``h = 0``, where the
        two branches are degenerate).

    Returns
    -------
    :class:`SaddlePointResult` with ``method="numeric"``.

    Notes
    -----
    The angles are unconstrained during the optimisation and are reduced modulo
    ``2 pi`` at the end, which leaves the coherent state unchanged.
    For ``Omega > 0`` the classical energy eps_cl strictly prefers ``sin(theta) > 0``, so
    the returned angles lie in ``[0, pi]``; at ``Omega = 0`` the sign of
    ``sin(theta)`` is degenerate and either representative may be returned.
    """
    params = ModelParameters(
        J=J, h=h, Omega=Omega, spin=spin, z=z, lattice_constant=lattice_constant, h_s=h_s
    )
    h_A, h_B = h + h_s, h - h_s  # sublattice-resolved longitudinal fields

    def objective(x: NDArray[np.float64]) -> float:
        return float(classical_energy(x[0], x[1], J, h, Omega, z, h_s=h_s))

    def gradient(x: NDArray[np.float64]) -> NDArray[np.float64]:
        cA, sA = math.cos(x[0]), math.sin(x[0])
        cB, sB = math.cos(x[1]), math.sin(x[1])
        return np.array(
            [
                -0.5 * z * J * sA * cB + 0.5 * h_A * sA - 0.5 * Omega * cA,
                -0.5 * z * J * sB * cA + 0.5 * h_B * sB - 0.5 * Omega * cB,
            ],
            dtype=float,
        )

    def residual_vector(x: NDArray[np.float64]) -> NDArray[np.float64]:
        r_A, r_B = saddle_point_residuals(x[0], x[1], J, h, Omega, z, h_s=h_s)
        return np.array([float(r_A), float(r_B)], dtype=float)

    def residual_jacobian(x: NDArray[np.float64]) -> NDArray[np.float64]:
        cA, sA = math.cos(x[0]), math.sin(x[0])
        cB, sB = math.cos(x[1]), math.sin(x[1])
        return np.array(
            [
                [cA * (h_A - z * J * cB) + Omega * sA, sA * z * J * sB],
                [sB * z * J * sA, cB * (h_B - z * J * cA) + Omega * sB],
            ],
            dtype=float,
        )

    # Energy scale used to make the acceptance thresholds dimensionally sane.
    scale = max(z * J, abs(h) + abs(h_s), Omega, 1.0)

    def polish(x: NDArray[np.float64]) -> NDArray[np.float64]:
        """Newton polish on the saddle-point equations; accepted only if it truly improves.

        The minimiser stops on the energy, whose gradient is quadratically small
        near the minimum, so it typically leaves a residual around ``1e-9``.
        Solving the saddle equations directly recovers full double precision,
        but the step is rejected if it increases the residual or leaves the
        basin (the energy must not rise beyond round-off).
        """
        pol = root(residual_vector, x, jac=residual_jacobian, method="hybr")
        if not pol.success or not np.all(np.isfinite(pol.x)):
            return x
        candidate = np.asarray(pol.x, dtype=float)
        improves = float(np.linalg.norm(residual_vector(candidate))) <= float(
            np.linalg.norm(residual_vector(x))
        )
        same_basin = objective(candidate) <= objective(x) + 1e-12 * scale
        return candidate if (improves and same_basin) else x

    starts: list[tuple[float, float]] = []
    if initial_guess is not None:
        starts.append((float(initial_guess[0]), float(initial_guess[1])))
    if coarse_grid > 0:
        starts.extend(_initial_guesses(J, h, Omega, z, coarse_grid))
    if not starts:
        raise ValueError("no starting point: provide initial_guess or coarse_grid > 0")

    best: tuple[float, NDArray[np.float64]] | None = None
    for start in starts:
        x0 = np.asarray(start, dtype=float)
        opt = minimize(
            objective,
            x0,
            jac=gradient,
            method="L-BFGS-B",
            options={"ftol": 1e-16, "gtol": 1e-14, "maxiter": 500},
        )
        x = polish(np.asarray(opt.x, dtype=float))
        value = objective(x)
        if best is None or value < best[0] - 1e-15:
            best = (value, x)

    assert best is not None
    x_best = polish(best[1])
    theta_A, theta_B = (float(np.mod(v, 2.0 * math.pi)) for v in x_best)
    return _build_result(theta_A, theta_B, params, method="numeric", tol=tol)


# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TransverseFieldScan:
    """Result of a sweep in the transverse field at fixed ``J`` and ``h``.

    All arrays share the shape of :attr:`Omega`.  ``m_staggered_analytic`` is
    filled from the closed-form h = 0 order parameter only when ``h == 0``; otherwise it is ``NaN``
    (there is no closed form for finite ``h``).
    """

    Omega: NDArray[np.float64]
    theta_A: NDArray[np.float64]
    theta_B: NDArray[np.float64]
    m_A: NDArray[np.float64]
    m_B: NDArray[np.float64]
    m_uniform: NDArray[np.float64]
    m_staggered: NDArray[np.float64]
    m_transverse: NDArray[np.float64]
    energy: NDArray[np.float64]
    residual: NDArray[np.float64]
    converged: NDArray[np.bool_]
    m_staggered_analytic: NDArray[np.float64]
    J: float
    h: float
    z: int
    method: str
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def omega_over_J(self) -> NDArray[np.float64]:
        """Dimensionless control parameter ``Omega / J``."""
        return self.Omega / self.J

    @property
    def critical_field(self) -> float:
        """``Omega_c = z J``; exact only at ``h = 0``."""
        return critical_transverse_field(self.J, self.z)

    def estimated_critical_field(self, threshold: float = 1e-8) -> float:
        """Numerically estimated ``Omega_c`` from the sweep itself.

        Defined as the midpoint between the last sampled field with
        ``m_s > threshold`` and the first one with ``m_s <= threshold``.
        Returns ``NaN`` if the sweep does not bracket the transition.  This is a
        *numerical* estimate and is compared against the analytic value
        ``z J`` in the tests and notebooks.
        """
        ordered = self.m_staggered > threshold
        if not ordered.any() or ordered.all():
            return float("nan")
        last_ordered = int(np.max(np.flatnonzero(ordered)))
        if last_ordered + 1 >= self.Omega.size:
            return float("nan")
        return float(0.5 * (self.Omega[last_ordered] + self.Omega[last_ordered + 1]))

    def to_dataframe(self):  # pragma: no cover - thin pandas wrapper
        """Tabular view (requires pandas)."""
        import pandas as pd

        return pd.DataFrame(
            {
                "Omega": self.Omega,
                "Omega_over_J": self.omega_over_J,
                "theta_A": self.theta_A,
                "theta_B": self.theta_B,
                "m_A": self.m_A,
                "m_B": self.m_B,
                "m_uniform": self.m_uniform,
                "m_staggered": self.m_staggered,
                "m_transverse": self.m_transverse,
                "energy": self.energy,
                "residual": self.residual,
                "converged": self.converged,
                "m_staggered_analytic": self.m_staggered_analytic,
            }
        )


def scan_transverse_field(
    J: float = 1.0,
    h: float = 0.0,
    omega_values: Iterable[float] | None = None,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    *,
    method: Literal["numeric", "analytic"] = "numeric",
    points: int = 401,
    omega_min: float = 0.0,
    omega_max: float | None = None,
    tol: float = 1e-12,
    coarse_grid: int = 9,
) -> TransverseFieldScan:
    """Sweep ``Omega`` and collect the saddle-point order parameters.

    Parameters
    ----------
    J, h:
        Fixed model parameters.
    omega_values:
        Explicit field values.  When ``None`` a uniform grid of ``points``
        values on ``[omega_min, omega_max]`` is used, with ``omega_max``
        defaulting to ``1.5 * z * J`` so that the sweep brackets the transition.
    method:
        ``"numeric"`` solves the saddle-point equations at every point; ``"analytic"`` uses
        the closed-form ``h = 0`` solution and requires ``h == 0``.
    tol, coarse_grid:
        Forwarded to :func:`solve_saddle_point`.

    Returns
    -------
    :class:`TransverseFieldScan`.
    """
    if omega_values is None:
        if omega_max is None:
            omega_max = 1.5 * z * J
        if points < 2:
            raise ValueError("points must be at least 2")
        omegas = np.linspace(float(omega_min), float(omega_max), int(points))
    else:
        omegas = np.asarray(list(omega_values), dtype=float)
    if omegas.size == 0:
        raise ValueError("omega_values must not be empty")
    if np.any(omegas < 0.0):
        raise ValueError("Omega must be non-negative")

    if method == "analytic" and h != 0.0:
        raise ValueError("the analytic solution of the h = 0 saddle point is only valid at h = 0")

    n = omegas.size
    arrays = {
        name: np.empty(n, dtype=float)
        for name in (
            "theta_A",
            "theta_B",
            "m_A",
            "m_B",
            "m_uniform",
            "m_staggered",
            "m_transverse",
            "energy",
            "residual",
        )
    }
    converged = np.empty(n, dtype=bool)

    # Warm start: reuse the previous solution as the first seed, which keeps the
    # branch continuous across the sweep while the multi-start search still
    # guarantees the global minimum.
    seed: tuple[float, float] | None = None
    for i, omega in enumerate(omegas):
        if method == "analytic":
            res = analytic_saddle_point_h0(J, float(omega), z)
        else:
            res = solve_saddle_point(
                J,
                h,
                float(omega),
                z,
                initial_guess=seed,
                tol=tol,
                coarse_grid=coarse_grid,
            )
            seed = (res.theta_A, res.theta_B)
        arrays["theta_A"][i] = res.theta_A
        arrays["theta_B"][i] = res.theta_B
        arrays["m_A"][i] = res.m_A
        arrays["m_B"][i] = res.m_B
        arrays["m_uniform"][i] = res.m_uniform
        arrays["m_staggered"][i] = res.m_staggered
        arrays["m_transverse"][i] = res.m_transverse
        arrays["energy"][i] = res.energy
        arrays["residual"][i] = res.residual
        converged[i] = res.converged

    if h == 0.0:
        # m_s = sqrt(1 - (Omega / zJ)^2) below Omega_c, 0 above.
        ratio = np.clip(omegas / (z * J), 0.0, 1.0)
        analytic_ms = np.sqrt(1.0 - ratio**2)
    else:
        analytic_ms = np.full(n, np.nan)

    return TransverseFieldScan(
        Omega=omegas,
        theta_A=arrays["theta_A"],
        theta_B=arrays["theta_B"],
        m_A=arrays["m_A"],
        m_B=arrays["m_B"],
        m_uniform=arrays["m_uniform"],
        m_staggered=arrays["m_staggered"],
        m_transverse=arrays["m_transverse"],
        energy=arrays["energy"],
        residual=arrays["residual"],
        converged=converged,
        m_staggered_analytic=analytic_ms,
        J=float(J),
        h=float(h),
        z=int(z),
        method=method,
        metadata={
            "equations": "saddle-point equations; analytic reference: closed-form h = 0 order parameter",
            "critical_field_analytic": critical_transverse_field(J, z),
            "tol": tol,
            "coarse_grid": coarse_grid,
        },
    )


# ---------------------------------------------------------------------------
# Finite-h instability line
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class InstabilityLine:
    """Parametric semiclassical instability line in the ``(h, Omega)`` plane.

    Instability line:

    .. math::

        \\Omega_c = z J s^3, \\qquad h_c = z J c (1 + s^2), \\qquad c = \\sqrt{1 - s^2},

    with ``0 <= s <= 1``.  Endpoints are ``(h_c, Omega_c) =
    (zJ, 0)`` at ``s = 0`` and ``(0, zJ)`` at ``s = 1``.
    """

    s: NDArray[np.float64]
    h_c: NDArray[np.float64]
    Omega_c: NDArray[np.float64]
    J: float
    z: int

    def to_dataframe(self):  # pragma: no cover - thin pandas wrapper
        import pandas as pd

        return pd.DataFrame(
            {
                "s": self.s,
                "h_c": self.h_c,
                "Omega_c": self.Omega_c,
                "h_c_over_J": self.h_c / self.J,
                "Omega_c_over_J": self.Omega_c / self.J,
            }
        )


def instability_line(
    J: float = 1.0,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    points: int = 401,
) -> InstabilityLine:
    """Sample the parametric instability line.

    The line marks where the antisymmetric Hessian eigenvalue of the uniform
    solution vanishes, i.e. where the uniform state becomes
    unstable against a staggered distortion.
    """
    if points < 2:
        raise ValueError("points must be at least 2")
    s = np.linspace(0.0, 1.0, int(points))
    c = np.sqrt(np.clip(1.0 - s**2, 0.0, None))  # c = sqrt(1 - s^2)
    return InstabilityLine(
        s=s,
        h_c=z * J * c * (1.0 + s**2),  # h_c = zJ c (1 + s^2)
        Omega_c=z * J * s**3,  # Omega_c = zJ s^3
        J=float(J),
        z=int(z),
    )
