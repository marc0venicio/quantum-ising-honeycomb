#!/usr/bin/env python3
"""Exact Diagonalization scans on several clusters, tables and the summary figure.

::

    python scripts/plot_ed.py --J 1 --clusters 2x2 2x3 3x3 --points 31 --output results/
    python scripts/plot_ed.py --clusters 3x4 --points 13 --no-fidelity --output results/
    python scripts/plot_ed.py --clusters 2x2 2x3 3x3 --load results/ed_scan_N24.json --output results/

Writes ``ed_scan_N<sites>.{csv,json}`` per cluster, ``ed_scan.png`` with the
six-panel comparison against the saddle-point benchmarks of article
Eqs. (120)-(122) and the one-loop energy of Eq. (83), and prints the
cluster-size estimates of ``Omega_c`` (fidelity peak).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from qih.ed import HoneycombCluster, load_ed_scan, scan_transverse_field_ed
from qih.io.results import ResultTable, save_table
from qih.model import classical_energy
from qih.saddle_point import analytic_saddle_point_h0, critical_transverse_field
from qih.spin_wave.dispersion import excitation_gap


def parse_cluster(text: str) -> tuple[int, int]:
    try:
        n1, n2 = (int(part) for part in text.lower().split("x"))
    except ValueError as exc:  # pragma: no cover - argparse error path
        raise argparse.ArgumentTypeError(f"cluster must look like '2x3', got {text!r}") from exc
    return n1, n2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--h", type=float, default=0.0)
    parser.add_argument("--clusters", type=parse_cluster, nargs="*",
                        default=[(2, 2), (2, 3), (3, 3)], help="cells per cluster, e.g. 2x3")
    parser.add_argument("--omega-min", type=float, default=0.0)
    parser.add_argument("--omega-max", type=float, default=4.5)
    parser.add_argument("--points", type=int, default=31)
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--no-fidelity", action="store_true",
                        help="skip the fidelity susceptibility (2 extra diagonalisations per point)")
    parser.add_argument("--fidelity-delta", type=float, default=1e-3)
    parser.add_argument("--one-loop", action="store_true",
                        help="also draw the one-loop energy of Eq. (83) (BZ integral per point)")
    parser.add_argument("--grid-size", type=int, default=64, help="BZ grid for --one-loop")
    parser.add_argument("--load", type=Path, nargs="*", default=[],
                        help="JSON tables of previously computed scans to include in the figure")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--formats", nargs="+", default=["csv", "json"])
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    scans = []
    for n1, n2 in args.clusters:
        cluster = HoneycombCluster(n1, n2)
        print(f"== cluster {cluster.label()} (dim 2^{cluster.n_sites})", flush=True)
        scan = scan_transverse_field_ed(
            cluster,
            J=args.J,
            h=args.h,
            omega_min=args.omega_min,
            omega_max=args.omega_max,
            points=args.points,
            tol=args.tol,
            fidelity_delta=None if args.no_fidelity else args.fidelity_delta,
            progress=not args.quiet,
        )
        scans.append(scan)
        table = ResultTable(
            f"ed_scan_N{cluster.n_sites}",
            scan.columns(),
            metadata={"J": scan.J, "h": scan.h, **scan.metadata,
                      "Omega_c_fidelity_peak": scan.fidelity_peak(),
                      "Omega_c_saddle_point": critical_transverse_field(args.J, 3)},
        )
        for path in save_table(table, args.output, args.formats):
            print(f"wrote {path}")
        print(f"   total ED time {scan.wall_time_s.sum():.1f} s; "
              f"fidelity peak at Omega/J = {scan.fidelity_peak() / args.J:.4g}")

    for path in args.load:
        scan = load_ed_scan(path)
        print(f"== loaded {scan.cluster.label()} from {path}")
        scans.append(scan)
    scans.sort(key=lambda sc: sc.n_sites)
    if not scans:
        raise SystemExit("nothing to plot: give --clusters and/or --load")

    # Saddle-point references (closed forms, h = 0).
    grid = np.linspace(args.omega_min, args.omega_max, 301)
    sp = [analytic_saddle_point_h0(args.J, float(w), 3) for w in grid]
    sp_ms = np.array([s.m_staggered for s in sp])
    sp_mx = np.array([s.m_transverse for s in sp])
    sp_gap = np.array([excitation_gap(args.J, float(w), 3) for w in grid]) / args.J
    sp_energy = np.array([
        classical_energy(s.theta_A, s.theta_B, J=args.J, h=0.0, Omega=float(w)) for s, w in zip(sp, grid)
    ]) / args.J
    one_loop = None
    if args.one_loop:
        from qih.lattice.honeycomb import HoneycombLattice
        from qih.thermodynamics.integration import IntegrationConfig
        from qih.thermodynamics.observables import ground_state_energy

        lattice = HoneycombLattice(1.0)
        config = IntegrationConfig(grid_size=args.grid_size, shifted=True)
        coarse = np.linspace(args.omega_min, args.omega_max, 61)
        values = [ground_state_energy(args.J, 0.0, float(w), lattice, config).total for w in coarse]
        one_loop = np.interp(grid, coarse, np.asarray(values) / args.J)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from qih.visualization.ed import plot_ed_summary
    from qih.visualization.style import scientific_style

    with plt.rc_context(scientific_style()):
        fig = plot_ed_summary(
            scans,
            omega_grid=grid / args.J,
            saddle_point_m_s=sp_ms,
            saddle_point_m_x=sp_mx,
            saddle_point_gap=sp_gap,
            saddle_point_energy=sp_energy,
            one_loop_energy=one_loop,
            critical_field=critical_transverse_field(args.J, 3) / args.J,
        )
        path = args.output / "ed_scan.png"
        fig.savefig(path)
        plt.close(fig)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
