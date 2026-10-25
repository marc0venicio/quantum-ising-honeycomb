#!/usr/bin/env python3
"""Regenerate every result table and figure in one go (PRD Sec. 17, Phase H).

::

    python scripts/generate_all.py --output results
    docker compose run --rm figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import plot_dispersion
import plot_ed
import plot_phase_transition
import plot_qmc
import plot_thermodynamics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--h", type=float, default=0.0)
    parser.add_argument("--Omega", type=float, default=1.0)
    parser.add_argument(
        "--formats", nargs="+", default=["csv", "json"], help="result file formats"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="coarser resolutions, for a fast smoke run",
    )
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=True)
    common = ["--J", str(args.J), "--h", str(args.h), "--output", str(args.output),
              "--formats", *args.formats]

    points = "121" if args.quick else "451"
    per_segment = "80" if args.quick else "300"
    t_points = "31" if args.quick else "121"
    grid = "48" if args.quick else "128"
    field_points = "21" if args.quick else "61"

    print("=" * 70)
    print("phase transition")
    print("=" * 70)
    plot_phase_transition.main([*common, "--omega-min", "0", "--omega-max", "4.5",
                                "--points", points])

    print("=" * 70)
    print("dispersion")
    print("=" * 70)
    plot_dispersion.main([*common, "--Omega", str(args.Omega),
                          "--points-per-segment", per_segment])

    print("=" * 70)
    print("thermodynamics")
    print("=" * 70)
    plot_thermodynamics.main([*common, "--Omega", str(args.Omega),
                              "--points", t_points, "--grid-size", grid,
                              "--field-points", field_points])

    print("=" * 70)
    print("exact diagonalization")
    print("=" * 70)
    ed_clusters = ["2x2", "2x3"] if args.quick else ["2x2", "2x3", "3x3"]
    ed_points = "11" if args.quick else "31"
    # The 24-site scan takes about an hour and is never recomputed here: it is
    # included from its saved table when present (scripts/plot_ed.py --clusters 3x4).
    saved_n24 = args.output / "ed_scan_N24.json"
    load = ["--load", str(saved_n24)] if saved_n24.exists() and not args.quick else []
    plot_ed.main([*common, "--clusters", *ed_clusters, "--omega-min", "0",
                  "--omega-max", "4.5", "--points", ed_points, "--one-loop", "--quiet", *load])

    print("=" * 70)
    print("quantum Monte Carlo")
    print("=" * 70)
    qmc_clusters = ["4x4"] if args.quick else ["4x4", "6x6"]
    qmc_points = "5" if args.quick else "13"
    qmc_sweeps = "2000" if args.quick else "20000"
    # Larger clusters take minutes each and are included from their saved tables
    # (scripts/plot_qmc.py --clusters 8x8 10x10 12x12 ...).
    saved = [] if args.quick else [
        p for p in sorted(args.output.glob("qmc_scan_L*_dt0.1.json"))
        if p.name.split("_")[2][1:] not in qmc_clusters
    ]
    ed_tables = [] if args.quick else [p for p in (args.output / "ed_scan_N12.json",
                                                   args.output / "ed_scan_N24.json") if p.exists()]
    plot_qmc.main(["--J", str(args.J), "--output", str(args.output), "--formats", *args.formats,
                   "--clusters", *qmc_clusters, "--beta-factor", "2", "--delta-tau", "0.1",
                   "--omega-min", "1.5", "--omega-max", "2.7", "--points", qmc_points,
                   "--thermalization", "1000", "--measurements", qmc_sweeps, "--workers", "0",
                   "--quiet", *(["--load", *map(str, saved)] if saved else []),
                   *(["--ed", *map(str, ed_tables)] if ed_tables else [])])

    print("=" * 70)
    print(f"all results written to {args.output.resolve()}")
    for path in sorted(args.output.iterdir()):
        print(f"  {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
