"""Post-processing of QMC scans: Binder crossings and Trotter extrapolation."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["binder_crossing", "extrapolate_trotter"]


def _crossing(x: np.ndarray, d: np.ndarray) -> float:
    """First zero of ``d(x)`` going from positive to negative, by linear interpolation."""
    for k in range(x.size - 1):
        if d[k] > 0.0 >= d[k + 1]:
            if d[k] == d[k + 1]:
                return float(x[k])
            return float(x[k] + (x[k + 1] - x[k]) * d[k] / (d[k] - d[k + 1]))
    return math.nan


def binder_crossing(
    omega_small: ArrayLike,
    binder_small: ArrayLike,
    omega_large: ArrayLike,
    binder_large: ArrayLike,
    *,
    err_small: ArrayLike | None = None,
    err_large: ArrayLike | None = None,
    n_resample: int = 400,
    seed: int = 0,
) -> tuple[float, float]:
    """``Omega*`` where ``U_large(Omega) - U_small(Omega)`` changes from ``+`` to ``-``.

    The two curves are linearly interpolated on the union of their grids.  If
    errors are given, ``Omega*`` is recomputed ``n_resample`` times with the
    values perturbed by Gaussian noise and the standard deviation is returned
    as the uncertainty (``nan`` otherwise).  Returns ``(nan, nan)`` when the
    curves do not cross in the common window.
    """
    xs, us = np.asarray(omega_small, float), np.asarray(binder_small, float)
    xl, ul = np.asarray(omega_large, float), np.asarray(binder_large, float)
    lo, hi = max(xs.min(), xl.min()), min(xs.max(), xl.max())
    grid = np.unique(np.concatenate([xs[(xs >= lo) & (xs <= hi)], xl[(xl >= lo) & (xl <= hi)]]))
    if grid.size < 2:
        return math.nan, math.nan

    def cross(u_s: np.ndarray, u_l: np.ndarray) -> float:
        return _crossing(grid, np.interp(grid, xl, u_l) - np.interp(grid, xs, u_s))

    value = cross(us, ul)
    if err_small is None or err_large is None or not math.isfinite(value):
        return value, math.nan
    es, el = np.asarray(err_small, float), np.asarray(err_large, float)
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(n_resample):
        c = cross(us + rng.normal(size=us.shape) * es, ul + rng.normal(size=ul.shape) * el)
        if math.isfinite(c):
            samples.append(c)
    if len(samples) < 2:
        return value, math.nan
    return value, float(np.std(samples, ddof=1))


def extrapolate_trotter(
    delta_tau: ArrayLike, values: ArrayLike, errors: ArrayLike | None = None
) -> tuple[float, float, float]:
    """Weighted fit ``v(delta_tau) = v0 + c delta_tau^2``; returns ``(v0, err_v0, c)``.

    The leading Suzuki–Trotter error of the symmetric decomposition is
    ``O(delta_tau^2)``; this removes it from a set of runs at different steps.
    """
    x = np.asarray(delta_tau, float) ** 2
    y = np.asarray(values, float)
    if x.size < 2:
        raise ValueError("need at least two delta_tau values")
    w = np.ones_like(y) if errors is None else 1.0 / np.maximum(np.asarray(errors, float), 1e-300) ** 2
    A = np.vstack([np.ones_like(x), x]).T
    Aw = A * np.sqrt(w)[:, None]
    yw = y * np.sqrt(w)
    coef, *_ = np.linalg.lstsq(Aw, yw, rcond=None)
    cov = np.linalg.inv(Aw.T @ Aw)
    if errors is None:
        resid = yw - Aw @ coef
        dof = max(x.size - 2, 1)
        cov = cov * float(resid @ resid) / dof
    return float(coef[0]), float(np.sqrt(cov[0, 0])), float(coef[1])
