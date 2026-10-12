"""Plots of the one-loop thermodynamic observables."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure

from ..thermodynamics.observables import FieldScan, TemperatureScan
from .style import mark_critical_field, new_axes

__all__ = [
    "plot_free_energy",
    "plot_entropy",
    "plot_specific_heat",
    "plot_temperature_summary",
    "plot_field_scan",
]


def plot_free_energy(scan: TemperatureScan, ax: Axes | None = None) -> tuple[Figure, Axes]:
    """``F(T)`` per site with its classical / zero-point / thermal decomposition."""
    fig, ax = new_axes(ax, figsize=(6.0, 4.0))
    J = scan.parameters.J
    t = scan.temperature / J
    ax.plot(t, scan.free_energy / J, label=r"$f$ total", color="k")
    ax.plot(t, scan.free_energy_classical / J, linestyle="--", label=r"$\varepsilon_{\rm cl}$")
    ax.plot(t, scan.free_energy_zero_point / J, linestyle=":", label="zero point")
    ax.plot(t, scan.free_energy_thermal / J, linestyle="-.", label="thermal")
    ax.set_xlabel(r"$T / J$")
    ax.set_ylabel(r"$f / J$  (per site)")
    ax.set_title(rf"One-loop free energy, $\Omega/J = {scan.parameters.Omega / J:g}$")
    ax.legend()
    return fig, ax


def plot_entropy(scan: TemperatureScan, ax: Axes | None = None) -> tuple[Figure, Axes]:
    """``S(T)`` per site (article Eq. (87))."""
    fig, ax = new_axes(ax, figsize=(6.0, 4.0))
    J = scan.parameters.J
    ax.plot(scan.temperature / J, scan.entropy, color="tab:green")
    ax.set_xlabel(r"$T / J$")
    ax.set_ylabel(r"$S / (N k_B)$")
    ax.set_title(rf"Entropy ({scan.method})")
    return fig, ax


def plot_specific_heat(
    scan: TemperatureScan,
    ax: Axes | None = None,
    *,
    show_t_squared: bool = False,
) -> tuple[Figure, Axes]:
    """``C_V(T)`` per site (article Eq. (88)).

    ``show_t_squared`` overlays a ``T^2`` guide line, the Gaussian quantum
    critical behaviour of Eqs. (93)-(94); it is only meaningful at
    ``Omega = Omega_c``.
    """
    fig, ax = new_axes(ax, figsize=(6.0, 4.0))
    J = scan.parameters.J
    t = scan.temperature / J
    ax.plot(t, scan.specific_heat, color="tab:red", label=r"$C_V/(N k_B)$")
    if show_t_squared:
        mask = (t > 0) & (scan.specific_heat > 0)
        if mask.any():
            i = int(np.flatnonzero(mask)[0])
            guide = scan.specific_heat[i] * (t / t[i]) ** 2
            ax.plot(t, guide, linestyle=":", color="0.4", label=r"$\propto T^2$ (Eq. 94)")
    ax.set_xlabel(r"$T / J$")
    ax.set_ylabel(r"$C_V / (N k_B)$")
    ax.set_title(rf"Specific heat ({scan.method})")
    ax.legend()
    return fig, ax


def plot_temperature_summary(scan: TemperatureScan) -> Figure:
    """Three-panel ``F(T)``, ``S(T)``, ``C_V(T)``."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2))
    plot_free_energy(scan, axes[0])
    plot_entropy(scan, axes[1])
    plot_specific_heat(scan, axes[2])
    fig.tight_layout()
    return fig


def plot_field_scan(scan: FieldScan) -> Figure:
    """Three-panel ``F(Omega)``, ``m_s(Omega)`` and ``Delta(Omega)`` (PRD Sec. 8.7)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.2))
    x = scan.omega_over_J
    critical = scan.z  # Omega_c / J = z, article Eq. (30)

    axes[0].plot(x, scan.free_energy / scan.J, color="k", label=r"$f$ total")
    axes[0].plot(
        x, scan.free_energy_classical / scan.J, linestyle="--", label=r"$\varepsilon_{\rm cl}$"
    )
    axes[0].set_ylabel(r"$f / J$")
    axes[0].legend()

    axes[1].plot(x, scan.m_staggered, label=r"$m_s$")
    axes[1].plot(x, scan.m_transverse, linestyle="--", label=r"$m_x$")
    axes[1].set_ylabel("magnetization")
    axes[1].legend()

    axes[2].plot(x, scan.gap / scan.J, color="tab:blue")
    axes[2].set_ylabel(r"$\Delta / J$")

    for ax in axes:
        ax.set_xlabel(r"$\Omega / J$")
        mark_critical_field(ax, critical, label=r"$\Omega_c/J$")
    fig.suptitle(rf"One-loop field scan at $T/J = {scan.temperature / scan.J:g}$")
    fig.tight_layout()
    return fig
