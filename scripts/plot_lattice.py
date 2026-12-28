#!/usr/bin/env python3
"""Geometry of the honeycomb lattice and of its Brillouin zone (monograph, Ch. 3).

Draws two figures from the vectors of :class:`qih.lattice.HoneycombLattice`:

* ``honeycomb_lattice`` — (a) sublattices, nearest-neighbour vectors, primitive
  vectors and primitive cell; (b) the Neel state;
* ``honeycomb_bz`` — reciprocal lattice, first Brillouin zone, reciprocal
  vectors and high-symmetry points.

Example
-------
::

    python scripts/plot_lattice.py --output results/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qih.lattice import HoneycombLattice  # noqa: E402
from qih.visualization.style import scientific_style  # noqa: E402

COLOR_A, COLOR_B, INK = "#c4501c", "#00808a", "0.15"


def arrow(ax, start, vector, color, label, offset, width=1.8, at=1.0, scale=1.0):
    """Arrow ``start -> start + vector`` with its label at fraction ``at``."""
    start, vector = np.asarray(start), np.asarray(vector)
    ax.annotate("", xy=start + vector, xytext=start, zorder=6,
                arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": width * scale,
                            "shrinkA": 0, "shrinkB": 0, "mutation_scale": 13 * scale})
    ax.text(*(start + at * vector + np.asarray(offset)), label, color=color, fontsize=max(13 * scale, 10),
            ha="center", va="center", zorder=7,
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.85})


def patch(lattice, half_x, half_y):
    """Sites and bonds inside a window centred on a hexagon."""
    a1, a2 = lattice.primitive_vectors()
    delta = lattice.nearest_neighbor_vectors()
    cells = np.array([i * a1 + j * a2 for i in range(-8, 9) for j in range(-8, 9)])
    # the centre of a hexagon is at -delta_1 from an A site; bring it to the origin
    a_sites = cells + delta[0]
    inside = lambda r: (np.abs(r[..., 0]) < half_x) & (np.abs(r[..., 1]) < half_y)  # noqa: E731
    bonds = [(r, r + d) for r in a_sites for d in delta if inside(r) and inside(r + d)]
    b_sites = a_sites + delta[0]
    return a_sites[inside(a_sites)], b_sites[inside(b_sites)], bonds


def frame(ax, half_x, half_y):
    ax.set_xlim(-half_x, half_x)
    ax.set_ylim(-half_y, half_y)
    ax.set_aspect("equal")
    ax.axis("off")


def lattice_figure(lattice, figsize=(10.2, 5.2), scale=1.0):
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    half_x, half_y = 3.7, 3.7
    a_sites, b_sites, bonds = patch(lattice, half_x, half_y)
    for ax in axes:
        for p, q in bonds:
            ax.plot(*zip(p, q), color="0.68", linewidth=1.6 * scale, zorder=1)
        frame(ax, half_x + 0.35, half_y + 0.35)

    ax = axes[0]
    ax.scatter(*a_sites.T, s=95 * scale**2, color=COLOR_A, zorder=4, label="sub-rede $A$")
    ax.scatter(*b_sites.T, s=95 * scale**2, facecolor="white", edgecolor=COLOR_B, linewidth=2.2 * scale, zorder=4, label="sub-rede $B$")
    a1, a2 = lattice.primitive_vectors()
    delta = lattice.nearest_neighbor_vectors()
    s3 = np.sqrt(3.0)
    # primitive cell from an A site below the centre
    o = np.array([0.0, -2.0])
    assert np.min(np.linalg.norm(a_sites - o, axis=1)) < 1e-9
    cell = np.array([o, o + a1, o + a1 + a2, o + a2])
    ax.fill(*cell.T, color="#7048d0", alpha=0.12, zorder=0)
    ax.plot(*np.vstack([cell, cell[:1]]).T, color="#7048d0", linewidth=1.0, linestyle="--", zorder=2)
    arrow(ax, o, a1, "#7048d0", r"$\mathbf{a}_1$", (-0.36, -0.1), at=0.62, scale=scale)
    arrow(ax, o, a2, "#7048d0", r"$\mathbf{a}_2$", (0.36, -0.1), at=0.62, scale=scale)
    # nearest-neighbour vectors from another A site
    r = np.array([s3, 1.0])
    assert np.min(np.linalg.norm(a_sites - r, axis=1)) < 1e-9
    for d, name, off in zip(delta, "123", [(0.36, 0.0), (0.12, 0.34), (-0.12, 0.34)]):
        arrow(ax, r, d, INK, rf"$\boldsymbol{{\delta}}_{name}$", off, at=0.5, scale=scale)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, fontsize=max(11 * scale, 10), handletextpad=0.2)
    ax.set_title("(a)", fontsize=max(13 * scale, 10))

    ax = axes[1]
    for sites, color, sign in ((a_sites, COLOR_A, 1), (b_sites, COLOR_B, -1)):
        ax.scatter(*sites.T, s=22 * scale**2, color=color, zorder=3)
        ax.quiver(sites[:, 0], sites[:, 1], 0 * sites[:, 0], np.full(len(sites), 0.72 * sign), color=color, pivot="mid",
                  angles="xy", scale_units="xy", scale=1, width=0.0115, headwidth=3.8, headlength=4.2, headaxislength=3.9,
                  zorder=5)
    ax.set_title("(b)", fontsize=max(13 * scale, 10))
    ax.text(0.5, -0.045, r"$A$: $\sigma^z = +1$", color=COLOR_A, transform=ax.transAxes, ha="right", va="center", fontsize=max(11.5 * scale, 10))
    ax.text(0.54, -0.045, r"$B$: $\sigma^z = -1$", color=COLOR_B, transform=ax.transAxes, ha="left", va="center", fontsize=max(11.5 * scale, 10))
    fig.subplots_adjust(left=0.0, right=1.0, top=0.93, bottom=0.09, wspace=0.04)
    return fig


def zone_figure(lattice, figsize=(5.8, 5.4), scale=1.0):
    fig, ax = plt.subplots(figsize=figsize)
    b1, b2 = lattice.reciprocal_vectors()
    corners = lattice.brillouin_zone_corners()
    points = lattice.high_symmetry_points()
    grid = np.array([i * b1 + j * b2 for i in range(-3, 4) for j in range(-3, 4)])
    half_x, half_y = 4.7, 4.6
    grid = grid[(np.abs(grid[:, 0]) < half_x) & (np.abs(grid[:, 1]) < half_y)]
    ax.scatter(*grid.T, s=26 * scale**2, color="0.6", zorder=2)
    closed = np.vstack([corners, corners[:1]])
    ax.fill(*corners.T, color="#7048d0", alpha=0.10, zorder=0)
    ax.plot(*closed.T, color=INK, linewidth=1.8 * scale, zorder=3)
    arrow(ax, (0, 0), b1, "#7048d0", r"$\mathbf{b}_1$", (-0.1, 0.38), scale=scale)
    arrow(ax, (0, 0), b2, "#7048d0", r"$\mathbf{b}_2$", (0.1, 0.38), scale=scale)
    path = np.array([points["Gamma"], points["K"], points["M"], points["Gamma"]])
    ax.plot(*path.T, color=COLOR_A, linewidth=2.6 * scale, zorder=6.5)
    for name, label, off in (("Gamma", r"$\Gamma$", (-0.05, -0.36)), ("K", "$K$", (0.34, -0.12)),
                             ("Kprime", "$K'$", (-0.38, -0.12)), ("M", "$M$", (0.42, -0.02))):
        ax.scatter(*points[name], s=52 * scale**2, color=COLOR_A if name != "Kprime" else COLOR_B, zorder=7)
        ax.text(*(points[name] + np.array(off)), label, fontsize=max(14 * scale, 10), ha="center", va="center", zorder=8)
    # axes directions
    o = np.array([-4.3, -4.2])
    for d, label, off in (((0.9, 0.0), "$k_x$", (0.3, 0.0)), ((0.0, 0.9), "$k_y$", (0.0, 0.28))):
        arrow(ax, o, d, "0.4", label, off, width=1.2, scale=scale)
    frame(ax, half_x, half_y)
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    lattice = HoneycombLattice()
    with plt.rc_context({**scientific_style(), "axes.grid": False, "mathtext.fontset": "cm"}):
        for name, make in (("honeycomb_lattice", lattice_figure), ("honeycomb_bz", zone_figure)):
            fig = make(lattice)
            for suffix in ("png", "pdf"):
                fig.savefig(args.output / f"{name}.{suffix}")
            plt.close(fig)
            print(args.output / f"{name}.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
