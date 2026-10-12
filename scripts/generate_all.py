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
import plot_phase_transition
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
    print(f"all results written to {args.output.resolve()}")
    for path in sorted(args.output.iterdir()):
        print(f"  {path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
