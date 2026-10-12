#!/usr/bin/env python3
"""Reproduce the Néel -> polarized transition figure and table.

Every numerical choice is explicit on the command line (PRD Sec. 11.3):
parameters, range, resolution and method.

Example
-------
::

    python scripts/plot_phase_transition.py --J 1 --h 0 \\
        --omega-min 0 --omega-max 4 --points 500 --output results/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qih.io.results import ResultTable, save_table  # noqa: E402
from qih.saddle_point import instability_line, scan_transverse_field  # noqa: E402
from qih.visualization.phase_diagram import (  # noqa: E402
    plot_instability_line,
    plot_phase_transition_summary,
)
from qih.visualization.style import scientific_style  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--h", type=float, default=0.0)
    parser.add_argument("--z", type=int, default=3)
    parser.add_argument("--omega-min", type=float, default=0.0)
    parser.add_argument("--omega-max", type=float, default=4.5)
    parser.add_argument("--points", type=int, default=451)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--formats", nargs="+", default=["csv"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    scan = scan_transverse_field(
        J=args.J,
        h=args.h,
        z=args.z,
        omega_min=args.omega_min,
        omega_max=args.omega_max,
        points=args.points,
    )

    estimated = scan.estimated_critical_field()
    print(f"Omega_c analytic (Eq. 30) : {scan.critical_field:.12g}")
    print(f"Omega_c from the sweep    : {estimated:.12g}")
    if np.isfinite(scan.m_staggered_analytic).any():
        error = float(np.nanmax(np.abs(scan.m_staggered - scan.m_staggered_analytic)))
        print(f"max |m_s numeric - Eq. 27| : {error:.3e}")

    table = ResultTable(
        "phase_transition",
        {
            "Omega": scan.Omega,
            "Omega_over_J": scan.omega_over_J,
            "theta_A": scan.theta_A,
            "theta_B": scan.theta_B,
            "m_A": scan.m_A,
            "m_B": scan.m_B,
            "m_uniform": scan.m_uniform,
            "m_staggered": scan.m_staggered,
            "m_transverse": scan.m_transverse,
            "m_staggered_analytic": scan.m_staggered_analytic,
            "energy": scan.energy,
            "residual": scan.residual,
        },
        metadata={
            "script": Path(__file__).name,
            "J": scan.J,
            "h": scan.h,
            "z": scan.z,
            "omega_min": args.omega_min,
            "omega_max": args.omega_max,
            "points": args.points,
            "method": scan.method,
            "Omega_c_analytic": scan.critical_field,
            "Omega_c_estimated": estimated,
            **scan.metadata,
        },
    )
    for path in save_table(table, args.output, args.formats):
        print(f"wrote {path}")

    with plt.rc_context(scientific_style()):
        figure = plot_phase_transition_summary(scan)
        figure_path = args.output / "phase_transition.png"
        figure.savefig(figure_path)
        plt.close(figure)
        print(f"wrote {figure_path}")

        line = instability_line(J=args.J, z=args.z, points=401)
        fig, _ = plot_instability_line(line)
        boundary_path = args.output / "phase_boundary.png"
        fig.savefig(boundary_path)
        plt.close(fig)
        print(f"wrote {boundary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
