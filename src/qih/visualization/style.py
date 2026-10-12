"""Shared plotting helpers.

The visualization layer never computes physics: it only receives result objects
produced by the scientific modules (PRD Sec. 11.4).  Nothing here mutates global
matplotlib state at import time; :func:`scientific_style` returns an explicit
rcParams mapping that a caller may apply with ``plt.rc_context``.
"""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure

__all__ = ["scientific_style", "new_axes", "mark_critical_field"]


def scientific_style() -> dict[str, Any]:
    """rcParams suitable for publication-style figures."""
    return {
        "figure.dpi": 120,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "font.size": 11,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "legend.frameon": False,
        "lines.linewidth": 1.8,
    }


def new_axes(ax: Axes | None = None, **fig_kw: Any) -> tuple[Figure, Axes]:
    """Return ``(figure, axes)``, creating them only when ``ax`` is ``None``."""
    if ax is not None:
        return ax.figure, ax
    fig, axes = plt.subplots(**fig_kw)
    return fig, axes


def mark_critical_field(
    ax: Axes,
    critical_field: float,
    *,
    label: str | None = None,
    color: str = "0.35",
) -> None:
    """Draw the vertical marker at ``Omega_c / J``.

    The value must be supplied by the caller (typically
    ``scan.critical_field``, i.e. ``z J`` from article Eq. (30)); the plotting
    layer never hard-codes it (PRD Sec. 5.5).
    """
    ax.axvline(critical_field, color=color, linestyle="--", linewidth=1.2, zorder=0)
    if label:
        ax.annotate(
            label,
            xy=(critical_field, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(4, -12),
            textcoords="offset points",
            color=color,
            fontsize=10,
        )
