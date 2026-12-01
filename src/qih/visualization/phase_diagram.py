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
    "plot_phase_boundary_comparison",
]


def plot_staggered_magnetization(
    scan: TransverseFieldScan,
    ax: Axes | None = None,
    *,
    show_analytic: bool = True,
) -> tuple[Figure, Axes]:
    """``m_s`` versus ``Omega/J`` with the closed-form ``h = 0`` reference."""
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
    """``m_u`` and optionally ``m_x`` versus ``Omega/J``."""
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
    """Semiclassical instability line in the ``(Omega/J, h/J)`` plane."""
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


def plot_phase_boundary_comparison(
    eft,
    mean_field: InstabilityLine | None = None,
    ax: Axes | None = None,
    *,
    xlabel: str = r"$h / J$",
    ylabel: str = r"$\Omega / J$",
    eft_label: str = "EFT, Neto and de Sousa (2004)",
    mean_field_label: str = "CSPI saddle point (= mean field)",
    ordered_label: str = "AF",
    disordered_label: str = "P",
    annotate_endpoints: bool = True,
) -> tuple[Figure, Axes]:
    """EFT critical line (:class:`qih.eft.EFTPhaseBoundary`) versus the mean-field line.

    Same layout as PLA Fig. 1(a): longitudinal field ``h/J`` on the horizontal
    axis, transverse field ``Omega/J`` on the vertical axis, EFT as a solid line
    and the mean-field (saddle-point) line dotted.  The region enclosed by the
    EFT line and the axes is the antiferromagnetic phase.  Labels are keyword
    arguments so that scripts can localise them.
    """
    fig, ax = new_axes(ax, figsize=(5.8, 4.6))
    J, z = eft.J, eft.z
    x_eft, y_eft = eft.H_c / J, eft.Omega_c / J
    ax.fill(
        np.concatenate([[0.0], x_eft, [0.0]]),
        np.concatenate([[0.0], y_eft, [0.0]]),
        color="tab:blue",
        alpha=0.10,
        linewidth=0,
    )
    ax.plot(x_eft, y_eft, color="tab:blue", linestyle="-", label=eft_label)
    if mean_field is not None:
        ax.plot(
            mean_field.h_c / mean_field.J,
            mean_field.Omega_c / mean_field.J,
            linestyle=":",
            color="crimson",
            label=mean_field_label,
        )
    if annotate_endpoints:
        ax.plot([0.0, eft.h_c_omega0 / J], [eft.omega_c_h0 / J, 0.0], "o", color="tab:blue", ms=4)
        ax.annotate(
            rf"$\Omega_c/J = {eft.omega_c_h0 / J:.3f}$",
            xy=(0.0, eft.omega_c_h0 / J),
            xytext=(6, 6),
            textcoords="offset points",
            fontsize=9,
            color="tab:blue",
        )
        ax.annotate(
            rf"$h_c/J = {eft.h_c_omega0 / J:.2f}$",
            xy=(eft.h_c_omega0 / J, 0.0),
            xytext=(-6, 10),
            textcoords="offset points",
            fontsize=9,
            color="tab:blue",
            ha="right",
        )
        if mean_field is not None:
            ax.plot([0.0], [z], "s", color="crimson", ms=4)
            ax.annotate(
                rf"$\Omega_c/J = {z:g}$",
                xy=(0.0, float(z)),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=9,
                color="crimson",
            )
    ax.annotate(ordered_label, xy=(0.28 * eft.h_c_omega0 / J, 0.28 * eft.omega_c_h0 / J),
                fontsize=12, ha="center", color="tab:blue")
    ax.annotate(disordered_label, xy=(0.85 * z, 0.82 * z), fontsize=12, ha="center")
    ax.set_xlim(0.0, 1.18 * z)
    ax.set_ylim(0.0, 1.18 * z)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper right", fontsize=9)
    return fig, ax
