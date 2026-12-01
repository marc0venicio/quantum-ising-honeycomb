"""Ground-state (``T = 0``) phase boundary of the one-site-cluster EFT.

Reference: M. A. Neto and J. R. de Sousa, *Transverse Ising antiferromagnetic
in a longitudinal magnetic field: study of the ground state*, Phys. Lett. A
330, 322 (2004) — hereafter *PLA*.  Same Hamiltonian and Pauli convention as
:mod:`qih.model`; their longitudinal field ``H`` is our ``h``.

Equations implemented
---------------------
At ``T = 0`` the decoupled sublattice equations are PLA Eqs. (9)-(11),

.. math::

    m_A = \\sum_{p=0}^{z} A_p(H,\\Omega)\\, m_B^p, \\qquad
    m_B = \\sum_{p=0}^{z} A_p(H,\\Omega)\\, m_A^p, \\qquad
    A_p = \\binom{z}{p}\\,\\alpha_x^{z-p}\\beta_x^{p} F_0(x)\\Big|_{x=0},

with the ``T = 0`` one-site function (PLA Eq. (8) with ``tanh -> 1``)

.. math::

    F_0(x) = \\frac{H - x}{\\sqrt{\\Omega^2 + (H - x)^2}}.

The operator products are expanded exactly by
:mod:`qih.eft.differential_operator`.

Writing ``m_A = m_0 + m_s`` and ``m_B = m_0 - m_s`` (uniform and staggered
magnetizations) and linearising in the order parameter ``m_s`` gives
PLA Eqs. (12)-(14),

.. math::

    m_A \\simeq X_0(H,\\Omega,m_0) + X_1(H,\\Omega,m_0)\\, m_s, \\qquad
    X_0 = \\sum_p A_p m_0^p, \\qquad
    X_1 = -\\sum_p p A_p m_0^{p-1} = -\\partial X_0/\\partial m_0 .

The minus sign in ``X_1`` is not a convention but a consequence of the
expansion: ``m_A`` depends on ``m_B = m_0 - m_s``, so the term linear in
``m_s`` carries ``-\\partial X_0/\\partial m_0``.  Equating the orders in
``m_s`` yields the second-order critical line, PLA Eqs. (15)-(16),

.. math::

    m_0 = X_0(H_c, \\Omega, m_0), \\qquad X_1(H_c, \\Omega, m_0) = 1,

solved simultaneously for ``(H_c, m_0)``.  Equivalently, the symmetric
(paramagnetic) fixed point ``m_0`` becomes unstable against a staggered
perturbation when ``-\\partial X_0/\\partial m_0`` reaches ``+1``.

Validation values quoted in PLA: ``Omega_c(H=0)/J = 1.829`` (``z = 3``) and
``2.751`` (``z = 4``); ``H_c(Omega=0) = zJ``; the mean-field values are
``Omega_c^{MFA} = zJ``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq, root

from ..model.parameters import HONEYCOMB_COORDINATION_NUMBER
from .differential_operator import OperatorExpansion, operator_expansion

__all__ = [
    "EFTGroundState",
    "EFTPhaseBoundary",
    "critical_longitudinal_field",
    "critical_transverse_field_eft",
    "eft_coefficients",
    "ground_state_magnetizations",
    "one_site_function_t0",
    "phase_boundary",
    "newton_pair",
    "symmetric_fixed_point",
    "x0",
    "x1",
]


# ---------------------------------------------------------------------------
# One-site function and coefficients
# ---------------------------------------------------------------------------


def one_site_function_t0(x: ArrayLike, H: float, Omega: float) -> NDArray[np.float64]:
    """``F_0(x) = (H - x) / sqrt(Omega^2 + (H - x)^2)``, PLA Eq. (8) at ``T = 0``.

    At ``Omega = 0`` this is ``sign(H - x)`` (``0`` exactly at ``x = H``).
    """
    d = H - np.asarray(x, dtype=float)
    denominator = np.sqrt(Omega * Omega + d * d)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(denominator > 0.0, d / np.where(denominator > 0.0, denominator, 1.0), 0.0)
    return np.asarray(out, dtype=float)


def eft_coefficients(
    H: float,
    Omega: float,
    J: float = 1.0,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    *,
    expansion: OperatorExpansion | None = None,
) -> NDArray[np.float64]:
    """Coefficients ``A_0, ..., A_z`` of PLA Eq. (11) at ``T = 0``."""
    exp = expansion if expansion is not None else operator_expansion(z)
    return exp.coefficients(lambda x: one_site_function_t0(x, H, Omega), J)


def x0(m0: float, A: NDArray[np.float64]) -> float:
    """``X_0 = sum_p A_p m_0^p``, PLA Eq. (13)."""
    return float(np.polyval(A[::-1], m0))


def x1(m0: float, A: NDArray[np.float64]) -> float:
    """``X_1 = -sum_p p A_p m_0^{p-1} = -dX_0/dm_0``, PLA Eq. (14)."""
    p = np.arange(A.size, dtype=float)
    return float(-np.polyval((p * A)[1:][::-1], m0))


def newton_pair(
    A_A: NDArray[np.float64],
    A_B: NDArray[np.float64],
    guess: tuple[float, float] | NDArray[np.float64],
    *,
    tol: float = 1e-13,
    max_iter: int = 200,
) -> tuple[bool, NDArray[np.float64]]:
    """Damped Newton solution of ``m_A = X_0(m_B; A_A)``, ``m_B = X_0(m_A; A_B)``.

    The pair of polynomial equations (PLA Eqs. (9)-(10); PhysB
    Eqs. (A.10)-(A.11), with sublattice-resolved coefficients when a staggered
    field is present) is solved with the analytic Jacobian
    ``[[-1, X_0'(m_B)], [X_0'(m_A), -1]]`` and a backtracking line search on
    the residual norm.  Returns ``(converged, m)``.
    """
    m = np.array(guess, dtype=float)

    def residual(v: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array([x0(v[1], A_A) - v[0], x0(v[0], A_B) - v[1]], dtype=float)

    def slope(v: float, A: NDArray[np.float64]) -> float:
        return -x1(v, A)  # dX_0/dm

    r = residual(m)
    for _ in range(max_iter):
        norm = float(np.max(np.abs(r)))
        if norm < tol:
            return True, m
        jac = np.array([[-1.0, slope(m[1], A_A)], [slope(m[0], A_B), -1.0]], dtype=float)
        try:
            step = np.linalg.solve(jac, -r)
        except np.linalg.LinAlgError:
            return False, m
        damping = 1.0
        for _ in range(30):
            trial = m + damping * step
            r_trial = residual(trial)
            if float(np.max(np.abs(r_trial))) < norm or damping < 1e-6:
                break
            damping *= 0.5
        m, r = trial, r_trial
    return bool(float(np.max(np.abs(r))) < 1e-10), m


# ---------------------------------------------------------------------------
# Critical points on the axes
# ---------------------------------------------------------------------------


def critical_transverse_field_eft(
    J: float = 1.0,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    *,
    bracket: tuple[float, float] | None = None,
) -> float:
    """``Omega_c`` at ``H = 0`` from ``X_1(m_0 = 0) = -A_1(0, Omega) = 1``.

    At ``H = 0`` the function ``F_0`` is odd, so ``A_p = 0`` for even ``p``
    and ``m_0 = 0`` solves PLA Eq. (15) identically; Eq. (16) reduces to the
    one-dimensional condition ``-A_1(0, Omega_c) = 1``.  For ``z = 3`` this is
    ``(3/4)[3/sqrt(d^2+9) + 1/sqrt(d^2+1)] = 1`` with ``d = Omega/J``, whose
    root is ``d = 1.829`` (PLA text); for ``z = 4`` the root is ``2.751``.
    """
    exp = operator_expansion(z)

    def g(omega: float) -> float:
        return x1(0.0, eft_coefficients(0.0, omega, J, z, expansion=exp)) - 1.0

    lo, hi = bracket if bracket is not None else (1e-6 * J, z * J)
    return float(brentq(g, lo, hi, xtol=1e-14, rtol=1e-14, maxiter=200))


def critical_longitudinal_field(J: float = 1.0, z: int = HONEYCOMB_COORDINATION_NUMBER) -> float:
    """``H_c(Omega = 0) = zJ`` (PLA, text after Eq. (1)); exact in the classical limit."""
    return float(z * J)


# ---------------------------------------------------------------------------
# Symmetric fixed point and the two critical conditions
# ---------------------------------------------------------------------------


def symmetric_fixed_point(
    A: NDArray[np.float64],
    *,
    guess: float = 0.5,
) -> float:
    """Solve ``m_0 = X_0(m_0)`` (PLA Eq. (15)) on ``[-1, 1]``.

    ``X_0`` is a polynomial of degree ``z``; the uniform (paramagnetic)
    solution is found by bracketing the real root of ``X_0(m) - m`` on
    ``[-1, 1]`` nearest to ``guess``, with a Newton fallback.
    """
    coeffs = A[::-1].copy()
    coeffs[-2] -= 1.0  # X_0(m) - m
    roots = np.roots(coeffs)
    real = roots[np.abs(roots.imag) < 1e-9].real
    real = real[(real >= -1.0 - 1e-9) & (real <= 1.0 + 1e-9)]
    if real.size == 0:
        raise ValueError("no real solution of m_0 = X_0(m_0) on [-1, 1]")
    return float(real[np.argmin(np.abs(real - guess))])


def _boundary_residuals(y: NDArray[np.float64], J: float, exp: OperatorExpansion) -> NDArray[np.float64]:
    """``(X_0 - m_0, X_1 - 1)`` as a function of ``y = (H, Omega, m_0)``."""
    H, omega, m0 = (float(v) for v in y)
    A = eft_coefficients(H, abs(omega), J, exp.z, expansion=exp)
    return np.array([x0(m0, A) - m0, x1(m0, A) - 1.0], dtype=float)


def _jacobian_fd(y: NDArray[np.float64], J: float, exp: OperatorExpansion, step: float) -> NDArray[np.float64]:
    jac = np.empty((2, 3), dtype=float)
    for j in range(3):
        e = np.zeros(3)
        e[j] = step
        jac[:, j] = (_boundary_residuals(y + e, J, exp) - _boundary_residuals(y - e, J, exp)) / (2.0 * step)
    return jac


# ---------------------------------------------------------------------------
# Phase boundary by pseudo-arclength continuation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EFTPhaseBoundary:
    """Second-order AF–P line of PLA Eqs. (15)-(16), sampled by continuation.

    Attributes
    ----------
    H_c, Omega_c:
        Critical longitudinal and transverse fields along the line, from
        ``(H, Omega) = (0, Omega_c)`` to ``(H_c, 0)``.
    m0:
        Uniform magnetization ``m_0`` at the transition.
    residual:
        Norm of ``(X_0 - m_0, X_1 - 1)`` at each sampled point.
    J, z:
        Parameters.
    omega_c_h0:
        ``Omega_c(H = 0)``, the starting point of the continuation.
    h_c_omega0:
        ``H_c(Omega -> 0)`` reached by the continuation (``zJ`` expected).
    """

    H_c: NDArray[np.float64]
    Omega_c: NDArray[np.float64]
    m0: NDArray[np.float64]
    residual: NDArray[np.float64]
    J: float
    z: int
    omega_c_h0: float
    h_c_omega0: float
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def h_c_max(self) -> float:
        """Largest ``H_c`` along the line (``> zJ`` signals reentrance)."""
        return float(np.max(self.H_c))

    def is_reentrant(self, rel_tol: float = 1e-6) -> bool:
        """True if ``H_c(Omega)`` exceeds ``H_c(Omega -> 0) = zJ`` somewhere.

        Reentrance means two critical transverse fields for the same ``H``
        slightly below ``H_c``, as in the mean-field line.  The comparison uses the analytic endpoint ``zJ``
        and a relative tolerance so that the interpolated last point cannot
        trigger it.
        """
        return bool(self.h_c_max > self.z * self.J * (1.0 + rel_tol))

    def to_dataframe(self):  # pragma: no cover - thin pandas wrapper
        import pandas as pd

        return pd.DataFrame(
            {
                "Omega_c": self.Omega_c,
                "H_c": self.H_c,
                "Omega_c_over_J": self.Omega_c / self.J,
                "H_c_over_J": self.H_c / self.J,
                "m0": self.m0,
                "residual": self.residual,
            }
        )


def phase_boundary(
    J: float = 1.0,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    *,
    step: float = 0.01,
    max_steps: int = 10_000,
    tol: float = 1e-11,
) -> EFTPhaseBoundary:
    """Trace the ``T = 0`` AF–P critical line of PLA Eqs. (15)-(16).

    The two conditions ``m_0 = X_0(H, Omega, m_0)`` and
    ``X_1(H, Omega, m_0) = 1`` define a curve in the ``(H, Omega, m_0)`` space.
    It is followed by pseudo-arclength continuation (predictor along the
    tangent, corrector with the arclength constraint), starting at the
    ``H = 0`` point ``(0, Omega_c, 0)`` and stopping when ``Omega`` reaches
    ``0``.  Arclength parameterisation is used because ``H_c(Omega)`` need not
    be single-valued (PLA Fig. 1 shows a reentrant stretch near ``H_c``).

    Parameters
    ----------
    step:
        Arclength step in units of ``J`` (``m_0`` is dimensionless and counted
        with unit weight).
    """
    exp = operator_expansion(z)
    omega_c = critical_transverse_field_eft(J, z)
    y = np.array([0.0, omega_c, 0.0], dtype=float)
    scale = float(J)
    ds = step * scale

    def tangent(point: NDArray[np.float64], previous: NDArray[np.float64] | None) -> NDArray[np.float64]:
        jac = _jacobian_fd(point, J, exp, 1e-6 * scale)
        _, _, vt = np.linalg.svd(jac)
        t = vt[-1]
        t /= np.linalg.norm(t)
        if previous is None:
            if t[0] < 0.0:  # start towards increasing H
                t = -t
        elif np.dot(t, previous) < 0.0:
            t = -t
        return t

    points = [y.copy()]
    residuals = [float(np.linalg.norm(_boundary_residuals(y, J, exp)))]
    t_prev: NDArray[np.float64] | None = None
    accept = 1e-9  # residual norm below which a corrector step is accepted

    def correct(y_ref: NDArray[np.float64], t_ref: NDArray[np.float64], length: float):
        def corrector(v: NDArray[np.float64]) -> NDArray[np.float64]:
            r = _boundary_residuals(v, J, exp)
            return np.array([r[0], r[1], float(np.dot(v - y_ref, t_ref)) - length], dtype=float)

        sol = root(corrector, y_ref + length * t_ref, method="hybr", tol=tol)
        v = np.asarray(sol.x, dtype=float)
        # ``hybr`` may report "not making good progress" once the residual is
        # already at round-off level, so convergence is judged on the residual.
        ok = bool(np.all(np.isfinite(v))) and float(np.max(np.abs(sol.fun))) < accept
        return ok, v

    for _ in range(max_steps):
        t = tangent(y, t_prev)
        length = ds
        ok, y_new = correct(y, t, length)
        halvings = 0
        while not ok and halvings < 8:
            length *= 0.5
            halvings += 1
            ok, y_new = correct(y, t, length)
        if not ok:
            break
        # Never step onto the mirrored Omega < 0 branch: shrink the step until
        # the corrected point stays at Omega > 0, then finish by linear
        # extrapolation of the last two points to Omega = 0.
        shrink = 0
        while ok and y_new[1] <= 0.0 and shrink < 40:
            length *= 0.5
            shrink += 1
            ok, y_new = correct(y, t, length)
        if not ok or y_new[1] <= 0.0:
            break
        points.append(y_new)
        residuals.append(float(np.linalg.norm(_boundary_residuals(y_new, J, exp))))
        t_prev = t
        y = y_new
        if y[1] < 1e-4 * scale:
            break

    if len(points) >= 2 and points[-1][1] > 0.0:
        # Linear extrapolation of the last two points to Omega = 0 exactly.
        y_last, y_prev = points[-1], points[-2]
        slope = (y_last - y_prev) / (y_prev[1] - y_last[1])  # d(y)/d(-Omega)
        y_end = y_last + slope * y_last[1]
        y_end[1] = 0.0
        points.append(y_end)
        residuals.append(float("nan"))

    arr = np.array(points, dtype=float)
    return EFTPhaseBoundary(
        H_c=arr[:, 0],
        Omega_c=arr[:, 1],
        m0=arr[:, 2],
        residual=np.array(residuals, dtype=float),
        J=float(J),
        z=int(z),
        omega_c_h0=omega_c,
        h_c_omega0=float(arr[-1, 0]),
        metadata={
            "equations": "PLA Eqs. (9)-(16) at T = 0",
            "method": "pseudo-arclength continuation",
            "step": step,
        },
    )


# ---------------------------------------------------------------------------
# Ground-state magnetizations (both phases)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EFTGroundState:
    """Self-consistent ``T = 0`` solution of PLA Eqs. (9)-(10)."""

    m_A: float
    m_B: float
    H: float
    Omega: float
    J: float
    z: int
    residual: float

    @property
    def m_uniform(self) -> float:
        return 0.5 * (self.m_A + self.m_B)

    @property
    def m_staggered(self) -> float:
        return 0.5 * (self.m_A - self.m_B)

    @property
    def ordered(self) -> bool:
        return self.m_staggered > 1e-6


def ground_state_magnetizations(
    H: float,
    Omega: float,
    J: float = 1.0,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    *,
    tol: float = 1e-12,
) -> EFTGroundState:
    """Solve PLA Eqs. (9)-(10) at ``T = 0`` and return the stable branch.

    The symmetric solution ``m_A = m_B = m_0`` of Eq. (15) is computed first;
    if ``X_1(m_0) > 1`` it is unstable against a staggered perturbation and
    the antiferromagnetic solution (``m_A > m_B``) is obtained by Newton
    iteration on the coupled pair, seeded with the Néel configuration.
    """
    exp = operator_expansion(z)
    A = eft_coefficients(H, Omega, J, z, expansion=exp)
    m0 = symmetric_fixed_point(A)
    unstable = x1(m0, A) > 1.0

    def residual(m: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array([x0(m[1], A) - m[0], x0(m[0], A) - m[1]], dtype=float)

    m = np.array([m0, m0], dtype=float)
    if unstable:
        for seed in ((1.0, -1.0), (0.9, -0.5), (m0 + 0.5, m0 - 0.5)):
            ok, candidate = newton_pair(A, A, seed, tol=tol)
            if (
                ok
                and candidate[0] - candidate[1] > 1e-8
                and np.all(np.abs(candidate) <= 1.0 + 1e-9)
            ):
                m = candidate
                break
    if m[1] > m[0]:
        m = m[::-1]
    return EFTGroundState(
        m_A=float(m[0]),
        m_B=float(m[1]),
        H=float(H),
        Omega=float(Omega),
        J=float(J),
        z=int(z),
        residual=float(np.linalg.norm(residual(m))),
    )
