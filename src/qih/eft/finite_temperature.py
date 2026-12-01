"""Finite-temperature one-site-cluster EFT (Physica B 742, 419323 (2026)).

Reference: M. A. Neto, G. Rufo, S. Rufo, O. D. R. Salmon and J. R. Viana,
*Effective-field theory study of the thermodynamic properties of the
antiferromagnetic transverse-field Ising model on the honeycomb lattice*,
Physica B 742, 419323 (2026) — hereafter *PhysB*, Appendices A and B.

Equations implemented
---------------------
Decoupled sublattice equations, PhysB Eqs. (A.10)-(A.12),

.. math::

    m_A = \\sum_{p=0}^{z} A_p(T, H_A, \\Omega)\\, m_B^p, \\qquad
    m_B = \\sum_{p=0}^{z} A_p(T, H_B, \\Omega)\\, m_A^p,

with ``A_p`` built from the finite-temperature one-site function
(PhysB Eq. (A.8))

.. math::

    F(x) = \\frac{H - x}{\\sqrt{(H-x)^2 + \\Omega^2}}
           \\tanh\\!\\Big(\\beta\\sqrt{(H-x)^2 + \\Omega^2}\\Big).

A staggered field ``H_s`` (coupling ``-H_s(sum_A sigma^z - sum_B sigma^z)``)
is included through ``H_A = H + H_s`` and ``H_B = H - H_s``; it is the
conjugate field of the order parameter and gives the staggered
susceptibility by differentiation (PhysB Eq. (B.2)).

Critical temperature (PhysB Appendix B, ``Delta = -1``): writing
``m_A = m_0 + m_s``, ``m_B = m_0 - m_s`` and linearising,
``m_0 = omega_0(T, H, Omega, m_0)`` and ``omega_1 = -sum_p p A_p m_0^{p-1} = 1``
(Eqs. (A.14)-(A.17)); ``omega_1 = 1`` is the same as ``Delta = -1`` with
``Delta = sum_p p A_p m_0^{p-1}`` (Eq. (B.4)).  At ``H = 0`` the symmetric
fixed point is ``m_0 = 0`` and the condition reduces to ``A_1(T_c) = -1``.

Internal energy per spin, PhysB Eqs. (B.5)-(B.10).  With the one-site cluster
Hamiltonian ``H_{1A} = (a_{1A} - H_A) sigma^z_A - Omega sigma^x_A`` and the
Callen–Suzuki identity,

.. math::

    e_A \\equiv \\langle \\mathcal{H}_{1A}\\rangle
        = \\sum_p m_B^p \\Big\\{ A_p[(x - H_A)F] - \\Omega\\, A_p[G] \\Big\\},
    \\qquad
    G(x) = \\frac{\\Omega}{\\sqrt{(H-x)^2 + \\Omega^2}}
           \\tanh\\!\\Big(\\beta\\sqrt{(H-x)^2 + \\Omega^2}\\Big),

where ``A_p[Phi]`` denotes the operator product of Eq. (A.12) acting on
``Phi`` (the factor ``x`` of Eq. (B.7) is produced here by evaluating
``(x - H)F(x)`` at the shifts instead of differentiating with respect to
``D_x``).  Two normalisations are returned:

* ``u_cluster = (e_A + e_B)/2`` — PhysB Eq. (B.5) as plotted in their
  Fig. 6: the average of the two one-site cluster energies, in which every
  bond is counted **twice** (``u_cluster(T=0) = -zJ`` at ``H = Omega = 0``);
* ``u = (e_A + e_B)/4 - (H m + H_s m_s + Omega m_x)/2`` — the energy
  ``<\\mathcal{H}>/N`` of the lattice Hamiltonian with every bond counted
  once (``u(T=0) = -zJ/2`` at ``H = Omega = 0``), which is the quantity
  comparable with the CSPI energy per site of :mod:`qih.thermodynamics`.

The specific heat is ``c_v = du/dT`` by central differences (PhysB, text
after Eq. (B.10)); the susceptibilities ``chi = dm/dH`` and
``chi_s = dm_s/dH_s`` are central differences in the fields, re-solving the
self-consistent equations at the shifted fields.  The EFT provides no free
energy, so no entropy is computed (PhysB Sec. 5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from ..model.parameters import HONEYCOMB_COORDINATION_NUMBER
from .differential_operator import OperatorExpansion, operator_expansion
from .ground_state import newton_pair, symmetric_fixed_point, x0, x1

__all__ = [
    "EFTState",
    "EFTThermoCurves",
    "critical_temperature",
    "eft_coefficients_t",
    "internal_energy",
    "one_site_function",
    "solve_magnetizations",
    "thermodynamic_curves_eft",
    "transverse_one_site_function",
]


# ---------------------------------------------------------------------------
# One-site functions
# ---------------------------------------------------------------------------


def _thermal_factor(R: NDArray[np.float64], T: float) -> NDArray[np.float64]:
    """``tanh(R / T)``, equal to ``1`` at ``T = 0`` (for ``R > 0``)."""
    if T <= 0.0:
        return np.where(R > 0.0, 1.0, 0.0)
    return np.tanh(R / T)


def one_site_function(x: ArrayLike, H: float, Omega: float, T: float) -> NDArray[np.float64]:
    """``F(x)`` of PhysB Eq. (A.8) (PLA Eq. (8)); reduces to ``F_0`` at ``T = 0``."""
    d = H - np.asarray(x, dtype=float)
    R = np.sqrt(d * d + Omega * Omega)
    safe = np.where(R > 0.0, R, 1.0)
    return np.where(R > 0.0, d / safe * _thermal_factor(R, T), 0.0)


def transverse_one_site_function(
    x: ArrayLike, H: float, Omega: float, T: float
) -> NDArray[np.float64]:
    """``G(x)`` of PhysB Eq. (B.10): the ``sigma^x`` counterpart of ``F``."""
    d = H - np.asarray(x, dtype=float)
    R = np.sqrt(d * d + Omega * Omega)
    safe = np.where(R > 0.0, R, 1.0)
    return np.where(R > 0.0, Omega / safe * _thermal_factor(R, T), 0.0)


def eft_coefficients_t(
    T: float,
    H: float,
    Omega: float,
    J: float = 1.0,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    *,
    expansion: OperatorExpansion | None = None,
) -> NDArray[np.float64]:
    """``A_p(T, H, Omega)`` of PhysB Eq. (A.12) for ``p = 0, ..., z``."""
    exp = expansion if expansion is not None else operator_expansion(z)
    return exp.coefficients(lambda x: one_site_function(x, H, Omega, T), J)


# ---------------------------------------------------------------------------
# Self-consistent magnetizations
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EFTState:
    """Self-consistent solution of PhysB Eqs. (A.10)-(A.11)."""

    m_A: float
    m_B: float
    T: float
    H: float
    Omega: float
    H_s: float
    J: float
    z: int
    residual: float
    ordered: bool

    @property
    def m_uniform(self) -> float:
        return 0.5 * (self.m_A + self.m_B)

    @property
    def m_staggered(self) -> float:
        return 0.5 * (self.m_A - self.m_B)


def solve_magnetizations(
    T: float,
    H: float,
    Omega: float,
    J: float = 1.0,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    *,
    H_s: float = 0.0,
    seed: tuple[float, float] | None = None,
    expansion: OperatorExpansion | None = None,
    tol: float = 1e-13,
) -> EFTState:
    """Solve ``m_A = sum_p A_p(H_A) m_B^p``, ``m_B = sum_p A_p(H_B) m_A^p``.

    Branch selection
    ----------------
    At ``H_s = 0`` the symmetric (paramagnetic) fixed point ``m_0`` of
    Eq. (A.16) is computed first.  If ``omega_1(m_0) > 1`` (``Delta < -1``)
    it is unstable and the antiferromagnetic solution with ``m_A > m_B`` is
    found by Newton iteration from ``seed`` (defaults to the Néel
    configuration); otherwise the paramagnetic solution is returned.  At
    ``H_s != 0`` the pair is solved from ``seed`` (defaults to the ``H_s = 0``
    solution), which keeps the calculation on the branch continuously
    connected to the seed — the convention required for staggered-field
    derivatives.
    """
    exp = expansion if expansion is not None else operator_expansion(z)
    A_A = eft_coefficients_t(T, H + H_s, Omega, J, z, expansion=exp)
    A_B = eft_coefficients_t(T, H - H_s, Omega, J, z, expansion=exp)

    def residual(m: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.array([x0(m[1], A_A) - m[0], x0(m[0], A_B) - m[1]], dtype=float)

    def solve_from(guess: tuple[float, float]) -> tuple[bool, NDArray[np.float64]]:
        ok, m = newton_pair(A_A, A_B, guess, tol=tol)
        return ok and bool(np.all(np.abs(m) <= 1.0 + 1e-8)), m

    if H_s == 0.0:
        m0 = symmetric_fixed_point(A_A)
        ordered = x1(m0, A_A) > 1.0
        m = np.array([m0, m0], dtype=float)
        if ordered:
            seeds = [seed] if seed is not None else []
            seeds += [(1.0, -1.0), (0.95, -0.6), (m0 + 0.5, m0 - 0.5), (m0 + 0.1, m0 - 0.1)]
            found = False
            for guess in seeds:
                ok, candidate = solve_from(guess)
                if ok and candidate[0] - candidate[1] > 1e-7:
                    m = candidate
                    found = True
                    break
            if not found:
                ordered = False
        return EFTState(
            m_A=float(m[0]), m_B=float(m[1]), T=float(T), H=float(H), Omega=float(Omega),
            H_s=0.0, J=float(J), z=int(z), residual=float(np.linalg.norm(residual(m))),
            ordered=bool(ordered),
        )

    if seed is None:
        ref = solve_magnetizations(T, H, Omega, J, z, H_s=0.0, expansion=exp, tol=tol)
        seed = (ref.m_A, ref.m_B)
    ok, m = solve_from(seed)
    if not ok:
        raise RuntimeError(
            f"EFT self-consistency failed at T={T}, H={H}, Omega={Omega}, H_s={H_s}"
        )
    return EFTState(
        m_A=float(m[0]), m_B=float(m[1]), T=float(T), H=float(H), Omega=float(Omega),
        H_s=float(H_s), J=float(J), z=int(z), residual=float(np.linalg.norm(residual(m))),
        ordered=bool(m[0] - m[1] > 1e-7),
    )


# ---------------------------------------------------------------------------
# Critical temperature
# ---------------------------------------------------------------------------


def critical_temperature(
    H: float,
    Omega: float,
    J: float = 1.0,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    *,
    bracket: tuple[float, float] = (1e-3, 10.0),
) -> float:
    """Néel temperature ``T_c(H, Omega)`` from ``omega_1(m_0) = 1`` (``Delta = -1``).

    Solves PhysB Eqs. (A.16)-(A.17) simultaneously: for each ``T`` the
    paramagnetic fixed point ``m_0(T)`` of Eq. (A.16) is computed and the
    root of ``omega_1(T, m_0(T)) - 1`` is bracketed in ``T``.  Returns ``NaN``
    when the paramagnetic solution is already stable at the lower end of the
    bracket (no ordered phase).
    """
    exp = operator_expansion(z)

    def g(T: float) -> float:
        A = eft_coefficients_t(T, H, Omega, J, z, expansion=exp)
        return x1(symmetric_fixed_point(A), A) - 1.0

    lo, hi = bracket
    g_lo, g_hi = g(lo), g(hi)
    if g_lo <= 0.0:
        return float("nan")
    if g_hi >= 0.0:
        raise ValueError("bracket does not contain T_c; increase the upper end")
    return float(brentq(g, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200))


# ---------------------------------------------------------------------------
# Internal energy
# ---------------------------------------------------------------------------


def internal_energy(
    state: EFTState,
    *,
    expansion: OperatorExpansion | None = None,
) -> tuple[float, float, float]:
    """``(u, u_cluster, m_x)`` for a self-consistent state, PhysB Eqs. (B.5)-(B.10).

    ``u`` counts each bond once (``<H>/N``), ``u_cluster`` is PhysB Eq. (B.5)
    (each bond twice); ``m_x`` is the transverse magnetization
    ``(<sigma^x_A> + <sigma^x_B>)/2``.
    """
    exp = expansion if expansion is not None else operator_expansion(state.z)
    T, Omega, J = state.T, state.Omega, state.J

    def site_energy(H_site: float, m_other: float) -> tuple[float, float]:
        Phi = exp.coefficients(
            lambda x: (np.asarray(x, dtype=float) - H_site)
            * one_site_function(x, H_site, Omega, T),
            J,
        )
        Gp = exp.coefficients(lambda x: transverse_one_site_function(x, H_site, Omega, T), J)
        e = x0(m_other, Phi) - Omega * x0(m_other, Gp)
        mx = x0(m_other, Gp)
        return float(e), float(mx)

    e_A, mx_A = site_energy(state.H + state.H_s, state.m_B)
    e_B, mx_B = site_energy(state.H - state.H_s, state.m_A)
    m_x = 0.5 * (mx_A + mx_B)
    u_cluster = 0.5 * (e_A + e_B)
    u = 0.25 * (e_A + e_B) - 0.5 * (
        state.H * state.m_uniform + state.H_s * state.m_staggered + Omega * m_x
    )
    return float(u), float(u_cluster), float(m_x)


# ---------------------------------------------------------------------------
# Temperature scan
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EFTThermoCurves:
    """EFT thermodynamic curves versus temperature at fixed ``(H, Omega)``.

    All quantities per spin; ``u`` counts bonds once, ``u_cluster`` is PhysB
    Eq. (B.5) (bonds twice) and ``c_v``/``c_v_cluster`` are their temperature
    derivatives — PhysB Fig. 7 corresponds to ``c_v_cluster``, which at
    ``H = Omega = 0`` is exactly ``2 c_v``.  ``T_c`` is the Néel temperature of
    the ``Delta = -1`` condition (``NaN`` when the system is paramagnetic at
    all sampled temperatures).
    """

    temperature: NDArray[np.float64]
    m_A: NDArray[np.float64]
    m_B: NDArray[np.float64]
    m: NDArray[np.float64]
    m_s: NDArray[np.float64]
    m_x: NDArray[np.float64]
    chi: NDArray[np.float64]
    chi_s: NDArray[np.float64]
    u: NDArray[np.float64]
    u_cluster: NDArray[np.float64]
    c_v: NDArray[np.float64]
    c_v_cluster: NDArray[np.float64]
    T_c: float
    H: float
    Omega: float
    J: float
    z: int
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dataframe(self):  # pragma: no cover - thin pandas wrapper
        import pandas as pd

        return pd.DataFrame(
            {
                "T": self.temperature,
                "m_A": self.m_A,
                "m_B": self.m_B,
                "m": self.m,
                "m_s": self.m_s,
                "m_x": self.m_x,
                "chi": self.chi,
                "chi_s": self.chi_s,
                "u": self.u,
                "u_cluster": self.u_cluster,
                "c_v": self.c_v,
                "c_v_cluster": self.c_v_cluster,
            }
        )


def _field_derivative(value_at, centre: float, step: float) -> float:
    """Central difference, falling back to a one-sided one near a branch end.

    On the antiferromagnetic branch just below ``T_c`` the solution with
    ``m_A > m_B`` ceases to exist for a *negative* conjugate field (the
    metastable branch terminates), so the derivative is taken forward there;
    ``NaN`` if neither side can be solved.
    """
    try:
        plus = value_at(step)
    except RuntimeError:
        plus = None
    try:
        minus = value_at(-step)
    except RuntimeError:
        minus = None
    if plus is not None and minus is not None:
        return (plus - minus) / (2.0 * step)
    if plus is not None:
        return (plus - centre) / step
    if minus is not None:
        return (centre - minus) / step
    return float("nan")


def thermodynamic_curves_eft(
    H: float,
    Omega: float,
    J: float = 1.0,
    z: int = HONEYCOMB_COORDINATION_NUMBER,
    temperatures: Iterable[float] | None = None,
    *,
    t_min: float = 0.02,
    t_max: float = 4.0,
    points: int = 150,
    field_step: float = 1e-3,
    temperature_step: float = 1e-3,
) -> EFTThermoCurves:
    """Temperature scan of the EFT observables of PhysB Figs. 1-7.

    The self-consistent pair ``(m_A, m_B)`` is followed by continuation in
    ``T`` (each solution seeds the next); ``chi``, ``chi_s`` and ``c_v`` are
    central differences with the equations re-solved at the shifted field or
    temperature, seeded with the current solution so that the derivatives are
    taken on the same (antiferromagnetic or paramagnetic) branch.
    """
    exp = operator_expansion(z)
    if temperatures is None:
        temps = np.linspace(float(t_min), float(t_max), int(points))
    else:
        temps = np.asarray(list(temperatures), dtype=float)
    if np.any(temps <= 0.0):
        raise ValueError("temperatures must be positive")

    n = temps.size
    cols = {k: np.empty(n) for k in ("mA", "mB", "m", "ms", "mx", "chi", "chis", "u", "uc", "cv", "cvc")}
    seed: tuple[float, float] | None = None
    for i, T in enumerate(temps):
        st = solve_magnetizations(T, H, Omega, J, z, seed=seed, expansion=exp)
        seed = (st.m_A, st.m_B)
        u, uc, mx = internal_energy(st, expansion=exp)
        cols["mA"][i], cols["mB"][i] = st.m_A, st.m_B
        cols["m"][i], cols["ms"][i], cols["mx"][i] = st.m_uniform, st.m_staggered, mx
        cols["u"][i], cols["uc"][i] = u, uc

        d = field_step
        cols["chi"][i] = _field_derivative(
            lambda shift: solve_magnetizations(
                T, H + shift, Omega, J, z, seed=seed, expansion=exp
            ).m_uniform,
            st.m_uniform, d,
        )
        cols["chis"][i] = _field_derivative(
            lambda shift: solve_magnetizations(
                T, H, Omega, J, z, H_s=shift, seed=seed, expansion=exp
            ).m_staggered,
            st.m_staggered, d,
        )

        dT = min(temperature_step, 0.5 * T)
        hot = solve_magnetizations(T + dT, H, Omega, J, z, seed=seed, expansion=exp)
        cold = solve_magnetizations(T - dT, H, Omega, J, z, seed=seed, expansion=exp)
        e_hot = internal_energy(hot, expansion=exp)
        e_cold = internal_energy(cold, expansion=exp)
        cols["cv"][i] = (e_hot[0] - e_cold[0]) / (2.0 * dT)
        cols["cvc"][i] = (e_hot[1] - e_cold[1]) / (2.0 * dT)

    try:
        t_c = critical_temperature(H, Omega, J, z)
    except ValueError:
        t_c = float("nan")

    return EFTThermoCurves(
        temperature=temps,
        m_A=cols["mA"], m_B=cols["mB"], m=cols["m"], m_s=cols["ms"], m_x=cols["mx"],
        chi=cols["chi"], chi_s=cols["chis"], u=cols["u"], u_cluster=cols["uc"], c_v=cols["cv"],
        c_v_cluster=cols["cvc"],
        T_c=float(t_c), H=float(H), Omega=float(Omega), J=float(J), z=int(z),
        metadata={
            "equations": "PhysB Eqs. (A.10)-(A.17), (B.1)-(B.10)",
            "field_step": field_step,
            "temperature_step": temperature_step,
            "u_convention": "u counts each bond once; u_cluster is PhysB Eq. (B.5)",
        },
    )
