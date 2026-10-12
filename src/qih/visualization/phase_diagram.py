"""Plots of the saddle-point order parameters and the phase boundary.

Consumes :class:`qih.saddle_point.TransverseFieldScan` and
:class:`qih.saddle_point.InstabilityLine` objects; performs no physics.
"""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..saddle_point.solver import InstabilityLine, TransverseFieldScan
from .style import mark_critical_field, new_axes

__all__ = [
    "plot_staggered_magnetization",
    "plot_uniform_magnetization",
    "plot_angles",
    "plot_phase_transition_summary",
    "plot_instability_line",
    "plot_honeycomb_lattice",
]


def plot_staggered_magnetization(
    scan: TransverseFieldScan,
    ax: Axes | None = None,
    *,
    show_analytic: bool = True,
) -> tuple[Figure, Axes]:
    """``m_s`` versus ``Omega/J`` with the analytic reference of Eq. (27)."""
    fig, ax = new_axes(ax, figsize=(6.0, 4.0))
    x = scan.omega_over_J
    ax.plot(x, scan.m_staggered, label=r"$m_s$ (numeric saddle point)")
    if show_analytic and np.isfinite(scan.m_staggered_analytic).any():
        ax.plot(
            x,
            scan.m_staggered_analytic,
            linestyle=":",
            color="crimson",
            label=r"$\sqrt{1-(\Omega/zJ)^2}$  (Eq. 27)",
        )
    mark_critical_field(ax, scan.critical_field / scan.J, label=r"$\Omega_c/J$")
    ax.set_xlabel(r"$\Omega / J$")
    ax.set_ylabel(r"$m_s$")
    ax.set_title(rf"Néel order parameter ($h/J = {scan.h / scan.J:g}$, $z = {scan.z}$)")
    ax.legend()
    return fig, ax


def plot_uniform_magnetization(
    scan: TransverseFieldScan,
    ax: Axes | None = None,
    *,
    show_transverse: bool = True,
) -> tuple[Figure, Axes]:
    """``m_u`` (Eq. (18)) and optionally ``m_x`` (Eq. (20)) versus ``Omega/J``."""
    fig, ax = new_axes(ax, figsize=(6.0, 4.0))
    x = scan.omega_over_J
    ax.plot(x, scan.m_uniform, label=r"$m_u = (m_A+m_B)/2$")
    if show_transverse:
        ax.plot(x, scan.m_transverse, linestyle="--", label=r"$m_x = (s_A+s_B)/2$")
    mark_critical_field(ax, scan.critical_field / scan.J, label=r"$\Omega_c/J$")
    ax.set_xlabel(r"$\Omega / J$")
    ax.set_ylabel("magnetization")
    ax.set_title(rf"Uniform components ($h/J = {scan.h / scan.J:g}$)")
    ax.legend()
    return fig, ax


def plot_angles(scan: TransverseFieldScan, ax: Axes | None = None) -> tuple[Figure, Axes]:
    """``theta_A`` and ``theta_B`` versus ``Omega/J``, in units of ``pi``."""
    fig, ax = new_axes(ax, figsize=(6.0, 4.0))
    x = scan.omega_over_J
    ax.plot(x, scan.theta_A / np.pi, label=r"$\theta_A/\pi$")
    ax.plot(x, scan.theta_B / np.pi, linestyle="--", label=r"$\theta_B/\pi$")
    mark_critical_field(ax, scan.critical_field / scan.J, label=r"$\Omega_c/J$")
    ax.set_xlabel(r"$\Omega / J$")
    ax.set_ylabel(r"$\theta / \pi$")
    ax.set_title("Coherent-state canting angles")
    ax.legend()
    return fig, ax


def plot_phase_transition_summary(scan: TransverseFieldScan) -> Figure:
    """Three-panel summary: ``m_s``, uniform components, and the angles."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2))
    plot_staggered_magnetization(scan, axes[0])
    plot_uniform_magnetization(scan, axes[1])
    plot_angles(scan, axes[2])
    fig.tight_layout()
    return fig


def plot_instability_line(
    line: InstabilityLine, ax: Axes | None = None
) -> tuple[Figure, Axes]:
    """Semiclassical instability line in the ``(Omega/J, h/J)`` plane, Eqs. (36)-(39)."""
    fig, ax = new_axes(ax, figsize=(5.5, 4.5))
    ax.plot(line.Omega_c / line.J, line.h_c / line.J, color="crimson")
    ax.fill_between(line.Omega_c / line.J, 0.0, line.h_c / line.J, alpha=0.12, color="crimson")
    ax.set_xlabel(r"$\Omega_c / J$")
    ax.set_ylabel(r"$h_c / J$")
    ax.set_title("Two-sublattice instability line (Eqs. 36-39)")
    ax.annotate(
        "canted Néel",
        xy=(0.25 * line.z, 0.25 * line.z),
        fontsize=10,
        color="crimson",
        ha="center",
    )
    ax.annotate("uniform / polarized", xy=(0.55 * line.z, 0.75 * line.z), fontsize=10, ha="center")
    return fig, ax


def plot_honeycomb_lattice(
    lattice,
    n1: int = 4,
    n2: int = 4,
    ax: Axes | None = None,
) -> tuple[Figure, Axes]:
    """Real-space picture of the bipartite lattice with the ``delta`` vectors.

    ``lattice`` is a :class:`qih.lattice.HoneycombLattice`; this helper only
    reads geometry from it (Notebook 03).
    """
    fig, ax = new_axes(ax, figsize=(5.5, 5.5))
    for start, end in lattice.bonds(n1, n2):
        ax.plot([start[0], end[0]], [start[1], end[1]], color="0.7", linewidth=1.0, zorder=0)
    positions = lattice.site_positions(n1, n2)
    ax.scatter(*positions["A"].T, s=45, color="tab:blue", label="sublattice A", zorder=2)
    ax.scatter(*positions["B"].T, s=45, color="tab:orange", label="sublattice B", zorder=2)

    origin = positions["A"][0]
    for i, delta in enumerate(lattice.nearest_neighbor_vectors(), start=1):
        ax.annotate(
            "",
            xy=origin + delta,
            xytext=origin,
            arrowprops={"arrowstyle": "->", "color": "crimson", "linewidth": 1.6},
        )
        ax.annotate(
            rf"$\delta_{i}$",
            xy=origin + 0.6 * delta,
            color="crimson",
            fontsize=11,
            xytext=(5, 5),
            textcoords="offset points",
        )
    ax.set_aspect("equal")
    ax.set_xlabel("$x / a$")
    ax.set_ylabel("$y / a$")
    ax.set_title("Honeycomb lattice, $z = 3$")
    ax.legend(loc="upper left")
    return fig, ax
