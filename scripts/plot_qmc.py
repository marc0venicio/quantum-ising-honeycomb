#!/usr/bin/env python3
"""Quantum Monte Carlo scans on several clusters, tables, Binder crossings and the figure.

::

    python scripts/plot_qmc.py --clusters 4x4 6x6 8x8 --beta-factor 2 --delta-tau 0.1 \\
        --omega-min 1.5 --omega-max 2.7 --points 13 --measurements 20000 --workers 5 --output results/
    python scripts/plot_qmc.py --load results/qmc_scan_L*_dt0.1.json --ed results/ed_scan_N*.json

Writes ``qmc_scan_L<n1>x<n2>_dt<delta_tau>.{csv,json}`` per cluster,
``qmc_crossings_dt<delta_tau>.{csv,json}`` with the Binder crossings of
consecutive sizes, and ``qmc_scan.png``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from qih.ed import load_ed_scan
from qih.io.results import ResultTable, save_table
from qih.model import classical_energy
from qih.monte_carlo import HoneycombCluster, binder_crossing, load_qmc_scan, scan_transverse_field_qmc
from qih.saddle_point import analytic_saddle_point_h0, critical_transverse_field

#: Blöte & Deng, Phys. Rev. E 66, 066110 (2002), honeycomb TFIM with Pauli
#: matrices, to be verified against the Pauli convention of this package before quoting.
LITERATURE_OMEGA_C = 2.1325


def parse_cluster(text: str) -> tuple[int, int]:
    try:
        n1, n2 = (int(part) for part in text.lower().split("x"))
    except ValueError as exc:  # pragma: no cover - argparse error path
        raise argparse.ArgumentTypeError(f"cluster must look like '6x6', got {text!r}") from exc
    return n1, n2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--clusters", type=parse_cluster, nargs="*", default=[(4, 4), (6, 6), (8, 8)],
                        help="cells per cluster, e.g. 6x6 (N = 72)")
    parser.add_argument("--omega-min", type=float, default=1.5)
    parser.add_argument("--omega-max", type=float, default=2.7)
    parser.add_argument("--points", type=int, default=13)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--beta", type=float, default=None, help="fixed inverse temperature (units 1/J)")
    group.add_argument("--beta-factor", type=float, default=2.0,
                       help="beta = factor * L / J with L = max(n1, n2) (z = 1 scaling)")
    parser.add_argument("--delta-tau", type=float, default=0.1)
    parser.add_argument("--thermalization", type=int, default=2000)
    parser.add_argument("--measurements", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1, help="processes (0 = all cores)")
    parser.add_argument("--load", type=Path, nargs="*", default=[], help="JSON tables of earlier QMC scans")
    parser.add_argument("--ed", type=Path, nargs="*", default=[], help="JSON tables of ED scans to overlay")
    parser.add_argument("--no-literature", action="store_true", help="do not mark the literature Omega_c")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--formats", nargs="+", default=["csv", "json"])
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    workers = None if args.workers == 0 else args.workers
    scans = []
    for n1, n2 in args.clusters:
        cluster = HoneycombCluster(n1, n2)
        beta = args.beta if args.beta is not None else args.beta_factor * max(n1, n2) / args.J
        print(f"== cluster {cluster.label()}, beta J = {beta * args.J:g}, delta_tau = {args.delta_tau:g}", flush=True)
        scan = scan_transverse_field_qmc(
            cluster, J=args.J, omega_min=args.omega_min, omega_max=args.omega_max, points=args.points,
            beta=beta, delta_tau=args.delta_tau, n_thermalization=args.thermalization,
            n_measurements=args.measurements, seed=args.seed, workers=workers, progress=not args.quiet,
        )
        scans.append(scan)
        table = ResultTable(
            f"qmc_scan_L{n1}x{n2}_dt{args.delta_tau:g}", scan.columns(),
            metadata={"J": scan.J, **scan.metadata, "Omega_c_saddle_point": critical_transverse_field(args.J, 3)},
        )
        for path in save_table(table, args.output, args.formats):
            print(f"wrote {path}")
        print(f"   total QMC time {scan.wall_time_s.sum():.1f} s")

    for path in args.load:
        scan = load_qmc_scan(path)
        print(f"== loaded {scan.cluster.label()} (beta J = {scan.beta * scan.J:g}) from {path}")
        scans.append(scan)
    scans.sort(key=lambda sc: sc.n_sites)
    if not scans:
        raise SystemExit("nothing to plot: give --clusters and/or --load")
    ed_scans = sorted((load_ed_scan(p) for p in args.ed), key=lambda sc: sc.n_sites)

    # Binder crossings of consecutive sizes.
    crossings = []
    rows = {"L_small": [], "L_large": [], "N_small": [], "N_large": [], "Omega_cross": [], "Omega_cross_err": []}
    for small, large in zip(scans[:-1], scans[1:]):
        omega, err = binder_crossing(
            small.Omega, small.values["binder"], large.Omega, large.values["binder"],
            err_small=small.errors["binder"], err_large=large.errors["binder"],
        )
        crossings.append((omega / args.J, err / args.J))
        rows["L_small"].append(small.linear_size)
        rows["L_large"].append(large.linear_size)
        rows["N_small"].append(small.n_sites)
        rows["N_large"].append(large.n_sites)
        rows["Omega_cross"].append(omega)
        rows["Omega_cross_err"].append(err)
        print(f"Binder crossing L = {small.linear_size} / {large.linear_size}: Omega/J = {omega / args.J:.4f}"
              f" +- {err / args.J:.4f}")
    if crossings:
        dt = scans[0].delta_tau[0]
        table = ResultTable(f"qmc_crossings_dt{dt:g}", rows,
                            metadata={"J": args.J, "delta_tau": dt, "beta_per_L": [s.beta / s.linear_size for s in scans],
                                      "Omega_c_saddle_point": critical_transverse_field(args.J, 3),
                                      "Omega_c_literature": LITERATURE_OMEGA_C * args.J})
        for path in save_table(table, args.output, args.formats):
            print(f"wrote {path}")

    lo = min(float(s.Omega.min()) for s in scans) / args.J
    hi = max(float(s.Omega.max()) for s in scans) / args.J
    grid = np.linspace(lo, hi, 201)
    sp = [analytic_saddle_point_h0(args.J, float(w) * args.J, 3) for w in grid]
    sp_energy = np.array([classical_energy(s.theta_A, s.theta_B, J=args.J, h=0.0, Omega=float(w) * args.J)
                          for s, w in zip(sp, grid)]) / args.J

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from qih.visualization.qmc import plot_qmc_summary
    from qih.visualization.style import scientific_style

    with plt.rc_context(scientific_style()):
        fig = plot_qmc_summary(
            scans, omega_grid=grid,
            saddle_point_m_s=np.array([s.m_staggered for s in sp]),
            saddle_point_m_x=np.array([s.m_transverse for s in sp]),
            saddle_point_energy=sp_energy,
            critical_field=critical_transverse_field(args.J, 3) / args.J,
            ed_scans=ed_scans, crossings=crossings,
            literature_critical_field=None if args.no_literature else LITERATURE_OMEGA_C,
        )
        path = args.output / "qmc_scan.png"
        fig.savefig(path)
        plt.close(fig)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
