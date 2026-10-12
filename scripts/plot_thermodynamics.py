#!/usr/bin/env python3
"""Reproduce the one-loop thermodynamics figures and tables.

Produces ``F(T)``, ``S(T)``, ``C_V(T)`` (article Eqs. (83), (87), (88)) at fixed
fields, and a transverse-field scan of ``F(Omega)``, ``m_s(Omega)``,
``Delta(Omega)``.

Example
-------
::

    python scripts/plot_thermodynamics.py --J 1 --h 0 --Omega 1 \\
        --t-min 0.05 --t-max 4 --points 121 --grid-size 128 --output results/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from qih.io.results import ResultTable, save_table  # noqa: E402
from qih.lattice import HoneycombLattice  # noqa: E402
from qih.spin_wave import excitation_gap  # noqa: E402
from qih.thermodynamics import IntegrationConfig, scan_field, scan_temperature  # noqa: E402
from qih.visualization.style import scientific_style  # noqa: E402
from qih.visualization.thermodynamics import (  # noqa: E402
    plot_field_scan,
    plot_temperature_summary,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--h", type=float, default=0.0)
    parser.add_argument("--Omega", type=float, default=1.0)
    parser.add_argument("--z", type=int, default=3)
    parser.add_argument("--lattice-constant", type=float, default=1.0)
    parser.add_argument("--t-min", type=float, default=0.05)
    parser.add_argument("--t-max", type=float, default=4.0)
    parser.add_argument("--points", type=int, default=121)
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--field-points", type=int, default=61)
    parser.add_argument(
        "--derivative", choices=["analytic", "numeric"], default="analytic"
    )
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--formats", nargs="+", default=["csv"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    lattice = HoneycombLattice(args.lattice_constant)
    config = IntegrationConfig(grid_size=args.grid_size, shifted=True)

    if args.h == 0.0:
        print(f"gap Delta (Eq. 66) = {excitation_gap(args.J, args.Omega, args.z):.12g}")

    temperature_scan = scan_temperature(
        J=args.J,
        h=args.h,
        Omega=args.Omega,
        t_min=args.t_min,
        t_max=args.t_max,
        points=args.points,
        lattice=lattice,
        integration_config=config,
        z=args.z,
        method=args.derivative,
    )
    print(f"f(T_min) = {temperature_scan.free_energy[0]:.12g}, "
          f"f(T_max) = {temperature_scan.free_energy[-1]:.12g}")

    table = ResultTable(
        "thermodynamics",
        {
            "T": temperature_scan.temperature,
            "T_over_J": temperature_scan.temperature / args.J,
            "F": temperature_scan.free_energy,
            "F_classical": temperature_scan.free_energy_classical,
            "F_zero_point": temperature_scan.free_energy_zero_point,
            "F_thermal": temperature_scan.free_energy_thermal,
            "S": temperature_scan.entropy,
            "C_V": temperature_scan.specific_heat,
        },
        metadata={
            "script": Path(__file__).name,
            **temperature_scan.parameters.as_dict(),
            **{f"integration_{k}": v for k, v in temperature_scan.integration.as_dict().items()},
            "derivative_method": temperature_scan.method,
            "t_min": args.t_min,
            "t_max": args.t_max,
            "points": args.points,
            **temperature_scan.metadata,
        },
    )
    for path in save_table(table, args.output, args.formats):
        print(f"wrote {path}")

    field = scan_field(
        J=args.J,
        h=args.h,
        omega_min=0.0,
        omega_max=1.5 * args.z * args.J,
        points=args.field_points,
        temperature=0.0,
        lattice=lattice,
        integration_config=config,
        z=args.z,
        method=args.derivative,
    )
    field_table = ResultTable(
        "thermodynamics_field_scan",
        {
            "Omega": field.Omega,
            "Omega_over_J": field.omega_over_J,
            "F": field.free_energy,
            "F_classical": field.free_energy_classical,
            "F_zero_point": field.free_energy_zero_point,
            "m_staggered": field.m_staggered,
            "m_transverse": field.m_transverse,
            "gap": field.gap,
        },
        metadata={
            "script": Path(__file__).name,
            "J": field.J,
            "h": field.h,
            "z": field.z,
            "temperature": field.temperature,
            **{f"integration_{k}": v for k, v in field.integration.as_dict().items()},
            **field.metadata,
        },
    )
    for path in save_table(field_table, args.output, args.formats):
        print(f"wrote {path}")

    with plt.rc_context(scientific_style()):
        figure = plot_temperature_summary(temperature_scan)
        _save(figure, args.output / "thermodynamics.png")
        figure = plot_field_scan(field)
        _save(figure, args.output / "thermodynamics_field_scan.png")

    return 0


def _save(figure, path: Path) -> None:
    figure.savefig(path)
    plt.close(figure)
    print(f"wrote {path}")


if __name__ == "__main__":
    raise SystemExit(main())
