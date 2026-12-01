#!/usr/bin/env python3
"""Ground-state phase diagram of the two-sublattice saddle point (monograph, Ch. 5).

Plots the parametric instability line ``h_c = zJ c (1 + s^2)``,
``Omega_c = zJ s^3`` in the ``(h, Omega)`` plane, with ``h`` on the
horizontal axis, and marks the reentrance maximum at ``s^2 = 1/3``.

Example
-------
::

    python scripts/plot_phase_diagram.py --output results/
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qih.saddle_point import instability_line  # noqa: E402
from qih.visualization.style import scientific_style  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--z", type=int, default=3)
    parser.add_argument("--points", type=int, default=2001)
    parser.add_argument("--output", type=Path, default=Path("results"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    line = instability_line(J=args.J, z=args.z, points=args.points)
    h = np.asarray(line.h_c) / args.J
    om = np.asarray(line.Omega_c) / args.J
    zJ = args.z * args.J
    s_star = 1.0 / math.sqrt(3.0)
    h_max = zJ * math.sqrt(1 - s_star**2) * (1 + s_star**2) / args.J
    om_max = zJ * s_star**3 / args.J

    with plt.rc_context(scientific_style()):
        fig, ax = plt.subplots(figsize=(5.6, 4.6))
        ax.fill_betweenx(om, 0.0, h, color="tab:red", alpha=0.10, linewidth=0)
        ax.plot(h, om, color="tab:red", linewidth=2.0)
        ax.plot([h_max], [om_max], "o", color="tab:red", markersize=4)
        ax.annotate(rf"$h_c^{{\max}} = {h_max:.3f}J$".replace(".", "{,}") + "\n" + rf"em $\Omega = {om_max:.3f}J$".replace(".", "{,}"),
                    xy=(h_max, om_max), xytext=(h_max - 1.25, om_max + 0.45), fontsize=9,
                    arrowprops={"arrowstyle": "-", "color": "0.4", "linewidth": 0.8})
        ax.annotate(rf"$\Omega_c = {zJ / args.J:g}J$", xy=(0.0, zJ / args.J), xytext=(0.08, zJ / args.J + 0.12),
                    fontsize=9, color="tab:red")
        ax.annotate(rf"$h_c = {zJ / args.J:g}J$", xy=(zJ / args.J, 0.0), xytext=(zJ / args.J - 0.55, 0.12),
                    fontsize=9, color="tab:red")
        ax.text(0.9, 1.0, "AF\n(Néel inclinado)", ha="center", fontsize=11, color="tab:red")
        ax.text(2.6, 2.6, "P\n(uniforme)", ha="center", fontsize=11)
        ax.set_xlabel(r"campo longitudinal $h/J$")
        ax.set_ylabel(r"campo transverso $\Omega/J$")
        ax.set_xlim(0.0, 3.6)
        ax.set_ylim(0.0, 3.5)
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            path = args.output / f"phase_diagram_sela.{suffix}"
            fig.savefig(path)
            print(f"wrote {path}")
        plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
