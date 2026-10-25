"""Plots of Quantum-Monte-Carlo scans next to ED and the saddle-point benchmarks.

Consumes :class:`qih.monte_carlo.QMCScan` objects (one per cluster) and, when
given, :class:`qih.ed.EDScan` objects and the closed forms of article
Eqs. (120)-(121); performs no physics.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..ed.solver import EDScan
from ..monte_carlo.simulation import QMCScan
from .ed import _cluster_colors
from .style import mark_critical_field, new_axes

__all__ = ["plot_qmc_binder", "plot_qmc_summary", "plot_trotter_extrapolation"]


def _label(scan: QMCScan) -> str:
    return rf"QMC $L = {scan.linear_size}$ ($N = {scan.n_sites}$, $\beta J = {scan.beta * scan.J:g}$)"


def plot_qmc_binder(
    scans: Sequence[QMCScan],
    *,
    crossings: Sequence[tuple[float, float]] | None = None,
    critical_field: float | None = None,
    literature_critical_field: float | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Binder cumulant of the time-averaged ``m_s`` per cluster, with crossings marked."""
    fig, ax = new_axes(ax, figsize=(6.0, 4.0))
    for color, scan in zip(_cluster_colors(len(scans)), scans):
        ax.errorbar(scan.omega_over_J, scan.values["binder"], yerr=scan.errors["binder"],
                    color=color, marker="o", markersize=3, capsize=2, label=_label(scan))
    if crossings:
        for omega, err in crossings:
            if np.isfinite(omega):
                ax.axvline(omega, color="C3", linewidth=0.8, alpha=0.6)
                if np.isfinite(err):
                    ax.axvspan(omega - err, omega + err, color="C3", alpha=0.08, linewidth=0)
        ax.plot([], [], color="C3", linewidth=0.8, label="Binder crossings")
    if critical_field is not None:
        mark_critical_field(ax, critical_field, label=r"$\Omega_c^{(0)}/J$")
    if literature_critical_field is not None:
        ax.axvline(literature_critical_field, color="C2", linestyle="-.", linewidth=1.0, zorder=0,
                   label=rf"literature $\Omega_c/J \approx {literature_critical_field:.3g}$")
    ax.set_xlabel(r"$\Omega / J$")
    ax.set_ylabel(r"$U = 1 - \langle m_s^4\rangle / 3\langle m_s^2\rangle^2$")
    ax.set_title("Binder cumulant (QMC)")
    ax.legend(fontsize=8)
    return fig, ax


def plot_qmc_summary(
    scans: Sequence[QMCScan],
    *,
    omega_grid: np.ndarray,
    saddle_point_m_s: np.ndarray,
    saddle_point_m_x: np.ndarray,
    saddle_point_energy: np.ndarray,
    critical_field: float,
    ed_scans: Sequence[EDScan] = (),
    crossings: Sequence[tuple[float, float]] | None = None,
    literature_critical_field: float | None = None,
) -> Figure:
    """Four panels: energy, ``sqrt(<m_s^2>)``, ``m_x`` and the Binder cumulant."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.5))
    colors = _cluster_colors(len(scans))
    ed_styles = [dict(color="0.25", linestyle=ls, linewidth=1.0) for ls in ("-", "--", "-.", ":")]

    def ed_overlay(ax: Axes, attr: str) -> None:
        for style, ed in zip(ed_styles, ed_scans):
            ax.plot(ed.omega_over_J, getattr(ed, attr), label=rf"ED $N = {ed.n_sites}$ ($T = 0$)", **style)

    ax = axes[0, 0]
    for color, scan in zip(colors, scans):
        ax.errorbar(scan.omega_over_J, scan.values["energy"] / scan.J, yerr=scan.errors["energy"] / scan.J,
                    color=color, marker="o", markersize=3, capsize=2, linestyle="none", label=_label(scan))
    ed_overlay(ax, "energy_per_site")
    ax.plot(omega_grid, saddle_point_energy, color="k", linestyle="--", label=r"$\varepsilon_{\rm cl}$, Eq. (23)")
    mark_critical_field(ax, critical_field, label=r"$\Omega_c^{(0)}/J$")
    ax.set_xlabel(r"$\Omega / J$")
    ax.set_ylabel(r"$e / J$ (per site)")
    ax.set_title("Energy per site")
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for color, scan in zip(colors, scans):
        ax.errorbar(scan.omega_over_J, scan.m_staggered_rms, yerr=scan.m_staggered_rms_err,
                    color=color, marker="o", markersize=3, capsize=2, linestyle="none", label=_label(scan))
    ed_overlay(ax, "m_staggered_rms")
    ax.plot(omega_grid, saddle_point_m_s, color="k", linestyle="--", label="saddle point, Eq. (120)")
    mark_critical_field(ax, critical_field, label=r"$\Omega_c^{(0)}/J$")
    ax.set_xlabel(r"$\Omega / J$")
    ax.set_ylabel(r"$\sqrt{\langle m_s^2\rangle}$ (equal time)")
    ax.set_title("Néel order parameter")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for color, scan in zip(colors, scans):
        ax.errorbar(scan.omega_over_J, scan.values["m_transverse"], yerr=scan.errors["m_transverse"],
                    color=color, marker="o", markersize=3, capsize=2, linestyle="none", label=_label(scan))
    ed_overlay(ax, "m_transverse")
    ax.plot(omega_grid, saddle_point_m_x, color="k", linestyle="--", label="Eq. (121)")
    mark_critical_field(ax, critical_field, label=r"$\Omega_c^{(0)}/J$")
    ax.set_xlabel(r"$\Omega / J$")
    ax.set_ylabel(r"$m_x$")
    ax.set_title("Transverse magnetization")
    ax.legend(fontsize=8)

    plot_qmc_binder(scans, crossings=crossings, critical_field=critical_field,
                    literature_critical_field=literature_critical_field, ax=axes[1, 1])

    fig.suptitle(r"Quantum Monte Carlo (Suzuki–Trotter + Wolff) on periodic honeycomb clusters, $h = 0$")
    fig.tight_layout()
    return fig


def plot_trotter_extrapolation(
    delta_tau: np.ndarray,
    values: np.ndarray,
    errors: np.ndarray,
    *,
    fit: tuple[float, float, float] | None = None,
    reference: float | None = None,
    reference_label: str = "exact (dense ED at the same $\\beta$)",
    ylabel: str = "",
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """An observable against ``delta_tau^2`` with the quadratic fit and an exact reference."""
    fig, ax = new_axes(ax, figsize=(6.0, 4.0))
    x = np.asarray(delta_tau) ** 2
    ax.errorbar(x, values, yerr=errors, marker="o", markersize=4, capsize=3, linestyle="none",
                color="C0", label="QMC")
    if fit is not None:
        v0, e0, slope = fit
        grid = np.linspace(0.0, x.max() * 1.05, 50)
        ax.plot(grid, v0 + slope * grid, color="C0", linewidth=1.0, label=r"fit $v_0 + c\,\Delta\tau^2$")
        ax.errorbar([0.0], [v0], yerr=[e0], marker="s", markersize=5, capsize=3, color="C3",
                    linestyle="none", label=rf"extrapolated ${v0:.5f} \pm {e0:.5f}$")
    if reference is not None:
        ax.axhline(reference, color="k", linestyle="--", linewidth=1.0, label=reference_label)
    ax.set_xlabel(r"$\Delta\tau^2$")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=8)
    return fig, ax
