"""Plots of the excitation spectrum and of the Brillouin zone."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..lattice.brillouin import HighSymmetryPath
from ..lattice.honeycomb import HoneycombLattice
from ..spin_wave.dispersion import DispersionResult
from .style import new_axes

__all__ = ["plot_bands", "plot_brillouin_zone", "plot_structure_factor_map", "plot_gap_vs_field"]

_GREEK = {"Gamma": r"$\Gamma$", "K": "$K$", "Kprime": "$K^{\\prime}$", "M": "$M$"}


def _tick_label(name: str) -> str:
    return _GREEK.get(name, name)


def plot_bands(
    path: HighSymmetryPath,
    result: DispersionResult,
    ax: Axes | None = None,
    *,
    J: float = 1.0,
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Both branches of the Gaussian dispersion omega_pm along a high-symmetry path.

    Parameters
    ----------
    path:
        Output of :func:`qih.lattice.high_symmetry_path`.
    result:
        Output of :func:`qih.spin_wave.dispersion` evaluated at ``path.k_points``.
    J:
        Used only to label the ordinate as ``omega / J``.
    """
    fig, ax = new_axes(ax, figsize=(6.5, 4.5))
    omega_minus, omega_plus = result.as_arrays()
    ax.plot(path.distances, omega_plus / J, label=r"$\omega_+(\mathbf{k})$", color="tab:red")
    ax.plot(path.distances, omega_minus / J, label=r"$\omega_-(\mathbf{k})$", color="tab:blue")

    for position in path.tick_positions:
        ax.axvline(position, color="0.75", linewidth=0.8, zorder=0)
    ax.set_xticks(path.tick_positions)
    ax.set_xticklabels([_tick_label(name) for name in path.labels])
    ax.set_xlim(path.distances[0], path.distances[-1])
    ax.set_ylim(bottom=0.0)
    ax.set_ylabel(r"$\omega / J$")
    if title is None and result.saddle is not None:
        p = result.saddle.parameters
        title = rf"Gaussian spectrum, $\Omega/J = {p.Omega / p.J:g}$, $h/J = {p.h / p.J:g}$"
    if title:
        ax.set_title(title)
    ax.legend()
    return fig, ax


def plot_brillouin_zone(
    lattice: HoneycombLattice,
    ax: Axes | None = None,
    *,
    path: HighSymmetryPath | None = None,
) -> tuple[Figure, Axes]:
    """Hexagonal Brillouin zone with ``Gamma``, ``K``, ``K'`` and ``M`` marked."""
    fig, ax = new_axes(ax, figsize=(5.5, 5.5))
    corners = lattice.brillouin_zone_corners()
    closed = np.vstack([corners, corners[:1]])
    ax.plot(closed[:, 0], closed[:, 1], color="0.35", linewidth=1.5)

    b1, b2 = lattice.reciprocal_vectors()
    for vector, name in ((b1, r"$\mathbf{b}_1$"), (b2, r"$\mathbf{b}_2$")):
        ax.annotate(
            "",
            xy=vector,
            xytext=(0, 0),
            arrowprops={"arrowstyle": "->", "color": "0.55", "linewidth": 1.2},
        )
        ax.annotate(name, xy=0.55 * vector, color="0.4", fontsize=11)

    markers = {
        "Gamma": ("tab:green", r"$\Gamma$"),
        "K": ("tab:red", "$K$"),
        "Kprime": ("tab:purple", "$K^{\\prime}$"),
        "M": ("tab:blue", "$M$"),
    }
    for name, point in lattice.high_symmetry_points().items():
        color, label = markers[name]
        ax.scatter(*point, color=color, zorder=3, s=45)
        ax.annotate(label, xy=point, xytext=(6, 6), textcoords="offset points", color=color)

    if path is not None:
        ax.plot(path.k_points[:, 0], path.k_points[:, 1], color="k", linewidth=1.0, alpha=0.6)

    ax.set_aspect("equal")
    ax.set_xlabel("$k_x a$")
    ax.set_ylabel("$k_y a$")
    ax.set_title("First Brillouin zone")
    return fig, ax


def plot_structure_factor_map(
    lattice: HoneycombLattice,
    ax: Axes | None = None,
    *,
    extent: float = 1.6,
    resolution: int = 401,
) -> tuple[Figure, Axes]:
    """Colour map of ``|gamma_k|`` around the zone.

    ``extent`` is measured in units of ``|K|``, so the default window comfortably
    contains the hexagon.
    """
    fig, ax = new_axes(ax, figsize=(6.0, 5.2))
    k_scale = float(np.linalg.norm(lattice.k_point())) * extent
    axis = np.linspace(-k_scale, k_scale, resolution)
    kx, ky = np.meshgrid(axis, axis, indexing="xy")
    magnitude = lattice.structure_factor_magnitude(kx, ky)

    mesh = ax.pcolormesh(kx, ky, magnitude, shading="auto", cmap="viridis")
    fig.colorbar(mesh, ax=ax, label=r"$|\gamma_{\mathbf{k}}|$")
    corners = lattice.brillouin_zone_corners()
    closed = np.vstack([corners, corners[:1]])
    ax.plot(closed[:, 0], closed[:, 1], color="w", linewidth=1.4)
    ax.set_aspect("equal")
    ax.set_xlabel("$k_x a$")
    ax.set_ylabel("$k_y a$")
    ax.set_title(r"Structure factor $|\gamma_{\mathbf{k}}|$")
    return fig, ax


def plot_gap_vs_field(
    omega_values: np.ndarray,
    gaps: np.ndarray,
    critical_field: float,
    ax: Axes | None = None,
    *,
    J: float = 1.0,
) -> tuple[Figure, Axes]:
    """Excitation gap versus transverse field, with ``Omega_c`` marked."""
    from .style import mark_critical_field

    fig, ax = new_axes(ax, figsize=(6.0, 4.0))
    ax.plot(omega_values / J, gaps / J, color="tab:blue", label=r"$\Delta(\Omega)$")
    mark_critical_field(ax, critical_field / J, label=r"$\Omega_c/J$")
    ax.set_xlabel(r"$\Omega / J$")
    ax.set_ylabel(r"$\Delta / J$")
    ax.set_title("Excitation gap")
    ax.legend()
    return fig, ax
