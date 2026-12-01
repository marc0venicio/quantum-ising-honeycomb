"""Thin layer between the HTTP models and the qih framework.

Every function takes plain numbers, calls the framework and returns plain
Python containers (lists, floats, bools) ready for JSON.  Results are memoised
per parameter set: the calculations are deterministic, so a repeated request
(e.g. a page reload) costs nothing.

Physics conventions follow the framework:
H = J sum_<ij> s^z_i s^z_j - h sum_i s^z_i - Omega sum_i s^x_i (Pauli matrices),
honeycomb lattice, z = 3.  Thermodynamics is computed on the T = 0 saddle
point held fixed (T enters only through the Bose occupation of the Gaussian
modes); the zero-point term is left out of f, u and of the field derivatives
m, m_s, chi, chi_s, while c_v and S do not depend on it.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Iterable

import numpy as np

from qih.lattice import HoneycombLattice, high_symmetry_path
from qih.saddle_point import (
    critical_transverse_field,
    instability_line,
    scan_transverse_field,
    solve_saddle_point,
)
from qih.spin_wave.dispersion import dispersion
from qih.thermodynamics import BrillouinZoneIntegrator, thermodynamic_curves

Z = 3
NEEL_TOL = 1e-6
PATH = ("Gamma", "K", "M", "Gamma")
LABELS_PT = {"Gamma": "Γ", "K": "K", "M": "M", "Kprime": "K′"}


def _num(x: Any) -> float | None:
    """float, with NaN/inf mapped to None (JSON has no NaN)."""
    x = float(x)
    return x if math.isfinite(x) else None


def _list(a: Iterable[Any], snap: float = 0.0) -> list[float | None]:
    """Array -> JSON list; values with |x| < snap are set to 0 (round-off of
    finite-difference derivatives that vanish by symmetry, e.g. m at h = 0)."""
    arr = np.asarray(a, dtype=float).ravel()
    if snap:
        arr = np.where(np.abs(arr) < snap, 0.0, arr)
    return [_num(v) for v in arr]


SNAP = 1e-9


def _params(J: float, h: float, Omega: float) -> dict[str, float]:
    return {"J": J, "h": h, "Omega": Omega, "z": Z}


# ------------------------------------------------------------ saddle point ----


@lru_cache(maxsize=512)
def _saddle(J: float, h: float, Omega: float):
    return solve_saddle_point(J=J, h=h, Omega=Omega, z=Z)


@lru_cache(maxsize=256)
def _path(points_per_segment: int):
    lattice = HoneycombLattice()
    return lattice, high_symmetry_path(lattice, PATH, points_per_segment=points_per_segment)


def _bands(J: float, h: float, Omega: float, points_per_segment: int):
    lattice, path = _path(points_per_segment)
    result = dispersion(path.k_points, saddle=_saddle(J, h, Omega), lattice=lattice)
    lower, upper = result.as_arrays()
    return lattice, path, result, lower, upper


def _gap(lower: np.ndarray) -> float | None:
    finite = lower[np.isfinite(lower)]
    return _num(finite.min()) if finite.size else None


def saddle_point(J: float, h: float, Omega: float) -> dict[str, Any]:
    s = _saddle(J, h, Omega)
    # omega(k) depends on k only through |gamma_k|, which takes every value in
    # [0, z] along Gamma -> K, so the minimum along the path is the band minimum.
    _, _, bands, lower, _ = _bands(J, h, Omega, 120)
    m_s = abs(s.m_staggered)
    return {
        "parameters": _params(J, h, Omega),
        "phase": "neel" if m_s > NEEL_TOL else "paramagnetic",
        "theta_A": s.theta_A,
        "theta_B": s.theta_B,
        "m_A": s.m_A,
        "m_B": s.m_B,
        "m_uniform": s.m_uniform,
        "m_staggered": m_s,
        "m_transverse": s.m_transverse,
        "energy_per_site": s.energy,
        "converged": bool(s.converged),
        "is_local_minimum": bool(s.is_local_minimum),
        "gap": _gap(lower),
        "stable": bool(bands.stable),
        "omega_critical_h0": critical_transverse_field(J, Z),
    }


# ----------------------------------------------------------- phase diagram ----


@lru_cache(maxsize=64)
def phase_diagram(J: float, points: int) -> dict[str, Any]:
    line = instability_line(J=J, z=Z, points=points)
    h_c = np.asarray(line.h_c, dtype=float)
    om = np.asarray(line.Omega_c, dtype=float)
    order = np.argsort(om)
    # d/ds [c (1 + s^2)] = 0  ->  s* = 1/sqrt(3): exact position of the maximum
    s_star = 1.0 / math.sqrt(3.0)
    c_star = math.sqrt(1.0 - s_star**2)
    return {
        "J": J,
        "z": Z,
        "Omega_c": _list(om[order]),
        "h_c": _list(h_c[order]),
        "maximum": {"Omega": Z * J * s_star**3, "h": Z * J * c_star * (1.0 + s_star**2)},
        "omega_critical_h0": critical_transverse_field(J, Z),
    }


# ------------------------------------------------------ transverse scan ----


@lru_cache(maxsize=64)
def transverse_scan(J: float, h: float, omega_max: float | None, points: int) -> dict[str, Any]:
    if omega_max is None:
        omega_max = 1.2 * Z * J
    # At h = 0 the saddle point is known in closed form (identical to the
    # numerical solution, see the API tests); use it to skip the root search.
    scan = scan_transverse_field(
        J=J, h=h, z=Z, points=points, omega_min=0.0, omega_max=omega_max,
        method="analytic" if h == 0.0 else "numeric",
    )
    analytic = getattr(scan, "m_staggered_analytic", None)
    return {
        "J": J,
        "h": h,
        "Omega": _list(scan.Omega),
        "m_staggered": _list(np.abs(scan.m_staggered), SNAP),
        "m_uniform": _list(scan.m_uniform, SNAP),
        "m_transverse": _list(scan.m_transverse),
        "energy_per_site": _list(scan.energy),
        "m_staggered_analytic": _list(analytic) if analytic is not None else None,
        "converged": [bool(c) for c in np.asarray(scan.converged).ravel()],
    }


# --------------------------------------------------------------- dispersion ----


@lru_cache(maxsize=128)
def dispersion_path(J: float, h: float, Omega: float, points_per_segment: int) -> dict[str, Any]:
    lattice, path, bands, lower, upper = _bands(J, h, Omega, points_per_segment)
    saddle = _saddle(J, h, Omega)
    corners = {}
    for name, k in lattice.high_symmetry_points().items():
        single = dispersion(k, saddle=saddle, lattice=lattice)
        lo, hi = single.as_arrays()
        corners[LABELS_PT.get(name, name)] = {"omega_minus": _num(lo[0]), "omega_plus": _num(hi[0])}
    return {
        "parameters": _params(J, h, Omega),
        "distance": [float(d) for d in path.distances],
        "omega_minus": _list(lower),
        "omega_plus": _list(upper),
        "labels": [LABELS_PT.get(p, p) for p in path.labels],
        "tick_positions": [float(t) for t in path.tick_positions],
        "stable": bool(bands.stable),
        "gap": _gap(lower),
        "high_symmetry": corners,
    }


# ----------------------------------------------------------- thermodynamics ----


@lru_cache(maxsize=32)
def thermodynamics(
    J: float, h: float, Omega: float, t_min: float, t_max: float, points: int, grid_size: int
) -> dict[str, Any]:
    integrator = BrillouinZoneIntegrator(HoneycombLattice(), grid_size=grid_size)
    c = thermodynamic_curves(
        J, h, Omega, t_min=t_min, t_max=t_max, points=points, z=Z,
        integration_config=integrator, include_zero_point=False,
    )
    s = c.saddle
    return {
        "parameters": _params(J, h, Omega),
        "T": [float(t) for t in c.temperature],
        "m_s": _list(np.abs(c.m_s), SNAP),
        "m": _list(c.m, SNAP),
        "chi_s": _list(c.chi_s),
        "chi": _list(c.chi),
        "u": _list(c.u),
        "c_v": _list(c.c_v),
        "S": _list(c.S),
        "f": _list(c.f),
        "saddle": {
            "m_staggered": abs(s.m_staggered),
            "m_uniform": s.m_uniform,
            "m_transverse": s.m_transverse,
            "energy_per_site": s.energy,
        },
        "grid_size": grid_size,
        "notes": [
            "Saddle point solved at T = 0 and held fixed; T enters through the Bose "
            "occupation of the Gaussian modes only.",
            "Zero-point energy excluded from f, u, m, m_s, chi and chi_s; c_v and S "
            "do not depend on it.",
            "There is no Neel temperature in this scheme.",
        ],
    }
