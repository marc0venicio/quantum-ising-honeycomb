#!/usr/bin/env python3
"""Reproduce the excitation-spectrum figures.

Produces:

* ``dispersion.png``            — ``omega_pm`` along ``Gamma-K-M-Gamma`` (article Eq. (56));
* ``dispersion_family.png``     — the same for several ``Omega/J``, showing the soft mode;
* ``brillouin_zone.png``        — the zone with ``Gamma``, ``K``, ``K'``, ``M``;
* ``structure_factor.png``      — ``|gamma_k|`` over the zone (article Eq. (53));
* ``gap.png``                   — ``Delta(Omega)`` (article Eq. (66));
* ``dispersion.csv``            — the tabulated bands with metadata.

Example
-------
::

    python scripts/plot_dispersion.py --J 1 --h 0 --Omega 1 --output results/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qih.io.results import ResultTable, save_table  # noqa: E402
from qih.lattice import HoneycombLattice, high_symmetry_path  # noqa: E402
from qih.saddle_point import solve_saddle_point  # noqa: E402
from qih.spin_wave import dispersion, excitation_gap  # noqa: E402
from qih.visualization.dispersion import (  # noqa: E402
    plot_bands,
    plot_brillouin_zone,
    plot_gap_vs_field,
    plot_structure_factor_map,
)
from qih.visualization.style import scientific_style  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--h", type=float, default=0.0)
    parser.add_argument("--Omega", type=float, default=1.0)
    parser.add_argument("--z", type=int, default=3)
    parser.add_argument("--lattice-constant", type=float, default=1.0)
    parser.add_argument("--points-per-segment", type=int, default=300)
    parser.add_argument(
        "--family",
        type=float,
        nargs="+",
        default=[0.0, 1.5, 2.5, 3.0],
        help="Omega values for the comparison figure",
    )
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--formats", nargs="+", default=["csv"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    lattice = HoneycombLattice(args.lattice_constant)
    path = high_symmetry_path(
        lattice, ("Gamma", "K", "M", "Gamma"), points_per_segment=args.points_per_segment
    )
    saddle = solve_saddle_point(
        J=args.J, h=args.h, Omega=args.Omega, z=args.z, lattice_constant=args.lattice_constant
    )
    result = dispersion(path.k_points, saddle=saddle, lattice=lattice)
    omega_minus, omega_plus = result.as_arrays()

    print(f"alpha_A = {result.couplings.alpha_A:.12g}  "
          f"alpha_B = {result.couplings.alpha_B:.12g}  K = {result.couplings.K:.12g}")
    for name, point in lattice.high_symmetry_points().items():
        single = dispersion(point, saddle=saddle, lattice=lattice)
        print(f"  {name:>7}: |gamma| = {single.gamma_abs:9.6f}  "
              f"omega_- = {single.omega_minus:9.6f}  omega_+ = {single.omega_plus:9.6f}")

    table = ResultTable(
        "dispersion",
        {
            "distance": path.distances,
            "kx": path.k_points[:, 0],
            "ky": path.k_points[:, 1],
            "gamma_abs": np.asarray(result.gamma_abs),
            "omega_minus": omega_minus,
            "omega_plus": omega_plus,
        },
        metadata={
            "script": Path(__file__).name,
            "J": args.J,
            "h": args.h,
            "Omega": args.Omega,
            "z": args.z,
            "lattice_constant": args.lattice_constant,
            "path": ["Gamma", "K", "M", "Gamma"],
            "points_per_segment": args.points_per_segment,
            "tick_positions": path.tick_positions,
            "theta_A": saddle.theta_A,
            "theta_B": saddle.theta_B,
            "alpha_A": result.couplings.alpha_A,
            "alpha_B": result.couplings.alpha_B,
            "K": result.couplings.K,
            "equations": "article Eq. (56); couplings Eqs. (46)-(48)",
        },
    )
    for output_path in save_table(table, args.output, args.formats):
        print(f"wrote {output_path}")

    with plt.rc_context(scientific_style()):
        fig, _ = plot_bands(path, result, J=args.J)
        _save(fig, args.output / "dispersion.png")

        fig, ax = plt.subplots(figsize=(7.0, 4.8))
        colors = plt.cm.viridis(np.linspace(0.05, 0.85, len(args.family)))
        for omega, color in zip(args.family, colors):
            member = solve_saddle_point(J=args.J, h=args.h, Omega=float(omega), z=args.z)
            bands = dispersion(path.k_points, saddle=member, lattice=lattice)
            low, high = bands.as_arrays()
            ax.plot(path.distances, high / args.J, color=color, linestyle="--")
            ax.plot(
                path.distances,
                low / args.J,
                color=color,
                label=rf"$\Omega/J = {omega / args.J:g}$",
            )
        ax.set_xticks(path.tick_positions)
        ax.set_xticklabels([r"$\Gamma$", "$K$", "$M$", r"$\Gamma$"])
        ax.set_xlim(path.distances[0], path.distances[-1])
        ax.set_ylim(bottom=0.0)
        ax.set_ylabel(r"$\omega / J$")
        ax.set_title(r"Solid: $\omega_-$   dashed: $\omega_+$")
        ax.legend()
        _save(fig, args.output / "dispersion_family.png")

        fig, _ = plot_brillouin_zone(lattice, path=path)
        _save(fig, args.output / "brillouin_zone.png")

        fig, _ = plot_structure_factor_map(lattice)
        _save(fig, args.output / "structure_factor.png")

        omegas = np.linspace(0.0, 1.5 * args.z * args.J, 400)
        gaps = np.array([excitation_gap(args.J, float(o), args.z) for o in omegas])
        fig, _ = plot_gap_vs_field(omegas, gaps, args.z * args.J, J=args.J)
        _save(fig, args.output / "gap.png")

    return 0


def _save(figure, path: Path) -> None:
    figure.savefig(path)
    plt.close(figure)
    print(f"wrote {path}")


if __name__ == "__main__":
    raise SystemExit(main())
