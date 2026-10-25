"""Plots of Exact-Diagonalization scans next to the saddle-point benchmarks.

Consumes :class:`qih.ed.EDScan` objects (one per cluster) and the closed forms
of article Eqs. (120)-(122) supplied by the caller; performs no physics.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..ed.solver import EDScan
from .style import mark_critical_field, new_axes

__all__ = ["plot_ed_summary", "plot_ed_energy", "plot_ed_order_parameter"]


def _cluster_colors(n: int):
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("viridis")
    return [cmap(0.15 + 0.7 * i / max(n - 1, 1)) for i in range(n)]


def plot_ed_order_parameter(
    scans: Sequence[EDScan],
    *,
    saddle_point_m_s: np.ndarray | None = None,
    omega_grid: np.ndarray | None = None,
    critical_field: float | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """``sqrt(<m_s^2>)`` per cluster against Eq. (120)."""
    fig, ax = new_axes(ax, figsize=(6.0, 4.0))
    for color, scan in zip(_cluster_colors(len(scans)), scans):
        ax.plot(scan.omega_over_J, scan.m_staggered_rms, color=color, marker="o", markersize=3,
                label=rf"ED, $N = {scan.n_sites}$")
    if saddle_point_m_s is not None and omega_grid is not None:
        ax.plot(omega_grid, saddle_point_m_s, color="k", linestyle="--",
                label=r"saddle point, Eq. (120)")
    if critical_field is not None:
        mark_critical_field(ax, critical_field, label=r"$\Omega_c^{(0)}/J$")
    ax.set_xlabel(r"$\Omega / J$")
    ax.set_ylabel(r"$\sqrt{\langle m_s^2\rangle}$")
    ax.set_title("Néel order parameter: ED vs. saddle point")
    ax.legend()
    return fig, ax


def plot_ed_energy(
    scans: Sequence[EDScan],
    *,
    saddle_point_energy: np.ndarray | None = None,
    one_loop_energy: np.ndarray | None = None,
    omega_grid: np.ndarray | None = None,
    critical_field: float | None = None,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Ground-state energy per site: ED clusters, Eq. (23) and the one-loop Eq. (83)."""
    fig, ax = new_axes(ax, figsize=(6.0, 4.0))
    for color, scan in zip(_cluster_colors(len(scans)), scans):
        ax.plot(scan.omega_over_J, scan.energy_per_site / scan.J, color=color, marker="o",
                markersize=3, label=rf"ED, $N = {scan.n_sites}$")
    if omega_grid is not None and saddle_point_energy is not None:
        ax.plot(omega_grid, saddle_point_energy, color="k", linestyle="--",
                label=r"$\varepsilon_{\rm cl}$, Eq. (23)")
    if omega_grid is not None and one_loop_energy is not None:
        ax.plot(omega_grid, one_loop_energy, color="0.5", linestyle=":",
                label=r"one loop, Eq. (83) at $T=0$")
    if critical_field is not None:
        mark_critical_field(ax, critical_field, label=r"$\Omega_c^{(0)}/J$")
    ax.set_xlabel(r"$\Omega / J$")
    ax.set_ylabel(r"$e_0 / J$ (per site)")
    ax.set_title("Ground-state energy")
    ax.legend()
    return fig, ax


def plot_ed_summary(
    scans: Sequence[EDScan],
    *,
    omega_grid: np.ndarray,
    saddle_point_m_s: np.ndarray,
    saddle_point_m_x: np.ndarray,
    saddle_point_gap: np.ndarray,
    saddle_point_energy: np.ndarray,
    one_loop_energy: np.ndarray | None = None,
    critical_field: float,
) -> Figure:
    """Six panels: energy, m_s, m_x, gap, Binder cumulant, fidelity susceptibility."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 8.5))
    colors = _cluster_colors(len(scans))

    plot_ed_energy(scans, saddle_point_energy=saddle_point_energy, one_loop_energy=one_loop_energy,
                   omega_grid=omega_grid, critical_field=critical_field, ax=axes[0, 0])
    plot_ed_order_parameter(scans, saddle_point_m_s=saddle_point_m_s, omega_grid=omega_grid,
                            critical_field=critical_field, ax=axes[0, 1])

    ax = axes[0, 2]
    for color, scan in zip(colors, scans):
        ax.plot(scan.omega_over_J, scan.m_transverse, color=color, marker="o", markersize=3,
                label=rf"ED, $N = {scan.n_sites}$")
    ax.plot(omega_grid, saddle_point_m_x, color="k", linestyle="--", label="Eq. (121)")
    mark_critical_field(ax, critical_field, label=r"$\Omega_c^{(0)}/J$")
    ax.set_xlabel(r"$\Omega / J$")
    ax.set_ylabel(r"$m_x$")
    ax.set_title("Transverse magnetization")
    ax.legend()

    ax = axes[1, 0]
    for color, scan in zip(colors, scans):
        ax.plot(scan.omega_over_J, scan.gap / scan.J, color=color, marker="o", markersize=3,
                label=rf"ED $E_0^{{\rm odd}} - E_0^{{\rm even}}$, $N = {scan.n_sites}$")
        if np.isfinite(scan.gap_even).any():
            ax.plot(scan.omega_over_J, scan.gap_even / scan.J, color=color, linestyle=":",
                    linewidth=1.2)
    ax.plot([], [], color="0.4", linestyle=":", linewidth=1.2, label=r"ED $E_1^{\rm even} - E_0^{\rm even}$")
    ax.plot(omega_grid, saddle_point_gap, color="k", linestyle="--", label=r"Gaussian $\Delta$, Eq. (122)")
    mark_critical_field(ax, critical_field, label=r"$\Omega_c^{(0)}/J$")
    ax.set_xlabel(r"$\Omega / J$")
    ax.set_ylabel(r"$\Delta / J$")
    ax.set_title("Excitation gap")
    ax.legend()

    ax = axes[1, 1]
    for color, scan in zip(colors, scans):
        ax.plot(scan.omega_over_J, scan.binder, color=color, marker="o", markersize=3,
                label=rf"$N = {scan.n_sites}$")
    mark_critical_field(ax, critical_field, label=r"$\Omega_c^{(0)}/J$")
    ax.set_xlabel(r"$\Omega / J$")
    ax.set_ylabel(r"$U = 1 - \langle m_s^4\rangle / 3\langle m_s^2\rangle^2$")
    ax.set_title("Binder cumulant")
    ax.legend()

    ax = axes[1, 2]
    any_fidelity = False
    for color, scan in zip(colors, scans):
        if np.isfinite(scan.fidelity_susceptibility).any():
            any_fidelity = True
            ax.plot(scan.omega_over_J, scan.fidelity_susceptibility, color=color, marker="o",
                    markersize=3, label=rf"$N = {scan.n_sites}$")
    mark_critical_field(ax, critical_field, label=r"$\Omega_c^{(0)}/J$")
    ax.set_xlabel(r"$\Omega / J$")
    ax.set_ylabel(r"$\chi_F / N$")
    ax.set_title("Fidelity susceptibility")
    if any_fidelity:
        ax.legend()

    fig.suptitle(r"Exact Diagonalization on periodic honeycomb clusters ($h = 0$)")
    fig.tight_layout()
    return fig
