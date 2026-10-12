"""Command-line interface (PRD Sec. 13).

::

    qih saddle-point    --J 1 --h 0 --Omega 1
    qih phase-transition --J 1 --h 0 --omega-min 0 --omega-max 4 --points 500 --output results/
    qih dispersion      --J 1 --h 0 --Omega 1
    qih thermodynamics  --J 1 --h 0 --Omega 1
    qih phase-boundary  --J 1

Every command accepts ``--output`` (directory) and ``--format`` (``csv``,
``json``, ``npz``, ``all``, repeatable), plus resolution/range options.  Results
are written through :mod:`qih.io.results`, which attaches the metadata needed to
reproduce the run.  Adding ``--plot`` also writes the corresponding figure.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from . import __version__
from .io.results import SUPPORTED_FORMATS, ResultTable, save_table
from .lattice.brillouin import high_symmetry_path
from .lattice.honeycomb import HoneycombLattice
from .model.parameters import HONEYCOMB_COORDINATION_NUMBER
from .saddle_point.solver import (
    analytic_saddle_point_h0,
    classify_regime,
    critical_transverse_field,
    instability_line,
    scan_transverse_field,
    solve_saddle_point,
)
from .spin_wave.dispersion import dispersion, excitation_gap
from .thermodynamics.integration import IntegrationConfig
from .thermodynamics.observables import scan_temperature

__all__ = ["main", "build_parser"]


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def _add_model_arguments(parser: argparse.ArgumentParser, *, with_omega: bool = True) -> None:
    parser.add_argument("--J", type=float, default=1.0, help="exchange coupling (energy unit)")
    parser.add_argument("--h", type=float, default=0.0, help="longitudinal field")
    if with_omega:
        parser.add_argument("--Omega", type=float, default=1.0, help="transverse field")
    parser.add_argument(
        "--z",
        type=int,
        default=HONEYCOMB_COORDINATION_NUMBER,
        help="coordination number (3 for honeycomb)",
    )
    parser.add_argument(
        "--lattice-constant", type=float, default=1.0, help="nearest-neighbour distance a"
    )


def _add_output_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--output", type=Path, default=None, help="directory to write result files into"
    )
    parser.add_argument(
        "--format",
        dest="formats",
        action="append",
        choices=[*SUPPORTED_FORMATS, "all"],
        default=None,
        help="output format; repeatable (default: csv)",
    )
    parser.add_argument(
        "--plot", action="store_true", help="also save the corresponding figure as PNG"
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level argument parser."""
    parser = argparse.ArgumentParser(
        prog="qih",
        description=(
            "Semiclassical coherent-state framework for the antiferromagnetic "
            "transverse-field Ising model on the honeycomb lattice."
        ),
    )
    parser.add_argument("--version", action="version", version=f"qih {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # -- saddle-point -------------------------------------------------------
    sp = sub.add_parser("saddle-point", help="solve Eqs. (16)-(17) at one parameter point")
    _add_model_arguments(sp)
    _add_output_arguments(sp)
    sp.add_argument("--tol", type=float, default=1e-10, help="residual tolerance")
    sp.set_defaults(func=_cmd_saddle_point)

    # -- phase-transition ---------------------------------------------------
    pt = sub.add_parser("phase-transition", help="sweep Omega and track the order parameters")
    _add_model_arguments(pt, with_omega=False)
    _add_output_arguments(pt)
    pt.add_argument("--omega-min", type=float, default=0.0)
    pt.add_argument("--omega-max", type=float, default=None, help="default: 1.5 * z * J")
    pt.add_argument("--points", type=int, default=401, help="number of Omega values")
    pt.set_defaults(func=_cmd_phase_transition)

    # -- dispersion ---------------------------------------------------------
    dp = sub.add_parser("dispersion", help="excitation branches along a high-symmetry path")
    _add_model_arguments(dp)
    _add_output_arguments(dp)
    dp.add_argument(
        "--path",
        default="Gamma,K,M,Gamma",
        help="comma-separated high-symmetry points (Gamma, K, Kprime, M)",
    )
    dp.add_argument("--points-per-segment", type=int, default=200)
    dp.set_defaults(func=_cmd_dispersion)

    # -- thermodynamics -----------------------------------------------------
    th = sub.add_parser("thermodynamics", help="F(T), S(T) and C_V(T) at fixed fields")
    _add_model_arguments(th)
    _add_output_arguments(th)
    th.add_argument("--t-min", type=float, default=0.05)
    th.add_argument("--t-max", type=float, default=5.0)
    th.add_argument("--points", type=int, default=101, help="number of temperatures")
    th.add_argument("--grid-size", type=int, default=96, help="linear Brillouin-zone grid size")
    th.add_argument(
        "--unshifted-grid",
        action="store_true",
        help="use a Gamma-centred grid instead of the shifted Monkhorst-Pack grid",
    )
    th.add_argument(
        "--derivative",
        choices=["analytic", "numeric"],
        default="analytic",
        help="strategy for S and C_V (Eqs. (87)-(88) vs. finite differences)",
    )
    th.set_defaults(func=_cmd_thermodynamics)

    # -- phase-boundary -----------------------------------------------------
    pb = sub.add_parser(
        "phase-boundary", help="parametric instability line in the (h, Omega) plane"
    )
    pb.add_argument("--J", type=float, default=1.0)
    pb.add_argument("--z", type=int, default=HONEYCOMB_COORDINATION_NUMBER)
    pb.add_argument("--points", type=int, default=401)
    _add_output_arguments(pb)
    pb.set_defaults(func=_cmd_phase_boundary)

    return parser


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _formats(args: argparse.Namespace) -> tuple[str, ...]:
    return tuple(args.formats) if args.formats else ("csv",)


def _emit(
    args: argparse.Namespace,
    table: ResultTable,
    figure_factory=None,
) -> None:
    """Print a short summary and, when ``--output`` is given, write the files."""
    if args.output is None:
        print(json.dumps(table.metadata, indent=2))
        print(f"[no --output given: {len(table)} rows computed but not written]")
        return

    paths = save_table(table, args.output, _formats(args))
    for path in paths:
        print(f"wrote {path}")

    if getattr(args, "plot", False) and figure_factory is not None:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        from .visualization.style import scientific_style

        with plt.rc_context(scientific_style()):
            figure = figure_factory()
            figure_path = Path(args.output) / f"{table.name}.png"
            figure.savefig(figure_path)
            plt.close(figure)
        print(f"wrote {figure_path}")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def _cmd_saddle_point(args: argparse.Namespace) -> int:
    result = solve_saddle_point(
        J=args.J,
        h=args.h,
        Omega=args.Omega,
        z=args.z,
        lattice_constant=args.lattice_constant,
        tol=args.tol,
    )
    row = result.as_dict()
    row["regime"] = classify_regime(args.Omega, args.J, args.z) if args.h == 0.0 else "n/a (h != 0)"

    if args.h == 0.0:
        reference = analytic_saddle_point_h0(args.J, args.Omega, args.z)
        row["m_staggered_analytic"] = reference.m_staggered
        row["m_transverse_analytic"] = reference.m_transverse
        row["abs_error_m_staggered"] = abs(result.m_staggered - reference.m_staggered)

    for key, value in row.items():
        print(f"{key:>26} : {value}")

    table = ResultTable(
        "saddle_point",
        {key: [value] for key, value in row.items()},
        metadata={
            "equations": "article Eqs. (16)-(17); analytic reference Eqs. (25)-(28)",
            "Omega_c_analytic": critical_transverse_field(args.J, args.z),
            "tolerance": args.tol,
        },
    )
    _emit(args, table)
    return 0


def _cmd_phase_transition(args: argparse.Namespace) -> int:
    scan = scan_transverse_field(
        J=args.J,
        h=args.h,
        z=args.z,
        omega_min=args.omega_min,
        omega_max=args.omega_max,
        points=args.points,
    )
    estimated = scan.estimated_critical_field()
    print(f"Omega_c (analytic, Eq. 30) = {scan.critical_field:.12g}")
    print(f"Omega_c (from this sweep)  = {estimated:.12g}")
    if np.isfinite(scan.m_staggered_analytic).any():
        error = np.nanmax(np.abs(scan.m_staggered - scan.m_staggered_analytic))
        print(f"max |m_s(numeric) - m_s(Eq. 27)| = {error:.3e}")
    print(f"all points converged: {bool(scan.converged.all())}")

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
            "converged": scan.converged,
        },
        metadata={
            "J": scan.J,
            "h": scan.h,
            "z": scan.z,
            "method": scan.method,
            "omega_min": float(scan.Omega[0]),
            "omega_max": float(scan.Omega[-1]),
            "points": int(scan.Omega.size),
            "Omega_c_analytic": scan.critical_field,
            "Omega_c_estimated": estimated,
            **scan.metadata,
        },
    )

    def figure():
        from .visualization.phase_diagram import plot_phase_transition_summary

        return plot_phase_transition_summary(scan)

    _emit(args, table, figure)
    return 0


def _cmd_dispersion(args: argparse.Namespace) -> int:
    lattice = HoneycombLattice(args.lattice_constant)
    labels = tuple(name.strip() for name in args.path.split(","))
    path = high_symmetry_path(lattice, labels, points_per_segment=args.points_per_segment)
    saddle = solve_saddle_point(
        J=args.J, h=args.h, Omega=args.Omega, z=args.z, lattice_constant=args.lattice_constant
    )
    result = dispersion(path.k_points, saddle=saddle, lattice=lattice)
    omega_minus, omega_plus = result.as_arrays()

    print(f"saddle point: theta_A = {saddle.theta_A:.12g}, theta_B = {saddle.theta_B:.12g}")
    print(f"alpha_A = {result.couplings.alpha_A:.12g}, alpha_B = {result.couplings.alpha_B:.12g}, "
          f"K = {result.couplings.K:.12g}")
    print(f"stable spectrum: {result.stable}")
    for name in labels:
        point = lattice.high_symmetry_points()[name]
        single = dispersion(point, saddle=saddle, lattice=lattice)
        print(
            f"  {name:>7}: |gamma| = {single.gamma_abs:.12g}, "
            f"omega_- = {single.omega_minus:.12g}, omega_+ = {single.omega_plus:.12g}"
        )
    if args.h == 0.0:
        print(f"gap Delta (Eq. 66) = {excitation_gap(args.J, args.Omega, args.z):.12g}")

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
            "J": args.J,
            "h": args.h,
            "Omega": args.Omega,
            "z": args.z,
            "lattice_constant": args.lattice_constant,
            "path": labels,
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

    def figure():
        from .visualization.dispersion import plot_bands

        fig, _ = plot_bands(path, result, J=args.J)
        return fig

    _emit(args, table, figure)
    return 0


def _cmd_thermodynamics(args: argparse.Namespace) -> int:
    lattice = HoneycombLattice(args.lattice_constant)
    config = IntegrationConfig(grid_size=args.grid_size, shifted=not args.unshifted_grid)
    scan = scan_temperature(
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
    print(f"grid: {config.grid_size}^2 points, shifted={config.shifted}")
    print(f"f(T={scan.temperature[0]:.4g}) = {scan.free_energy[0]:.12g}")
    print(f"f(T={scan.temperature[-1]:.4g}) = {scan.free_energy[-1]:.12g}")
    if args.h == 0.0:
        print(f"gap Delta (Eq. 66) = {excitation_gap(args.J, args.Omega, args.z):.12g}")

    table = ResultTable(
        "thermodynamics",
        {
            "T": scan.temperature,
            "T_over_J": scan.temperature / args.J,
            "F": scan.free_energy,
            "F_classical": scan.free_energy_classical,
            "F_zero_point": scan.free_energy_zero_point,
            "F_thermal": scan.free_energy_thermal,
            "S": scan.entropy,
            "C_V": scan.specific_heat,
        },
        metadata={
            **scan.parameters.as_dict(),
            **{f"integration_{k}": v for k, v in scan.integration.as_dict().items()},
            "derivative_method": scan.method,
            "t_min": float(scan.temperature[0]),
            "t_max": float(scan.temperature[-1]),
            "points": int(scan.temperature.size),
            **scan.metadata,
        },
    )

    def figure():
        from .visualization.thermodynamics import plot_temperature_summary

        return plot_temperature_summary(scan)

    _emit(args, table, figure)
    return 0


def _cmd_phase_boundary(args: argparse.Namespace) -> int:
    line = instability_line(J=args.J, z=args.z, points=args.points)
    print(f"endpoints: (h_c, Omega_c) = ({line.h_c[0]:.12g}, {line.Omega_c[0]:.12g}) "
          f"and ({line.h_c[-1]:.12g}, {line.Omega_c[-1]:.12g})")
    table = ResultTable(
        "phase_boundary",
        {
            "s": line.s,
            "h_c": line.h_c,
            "Omega_c": line.Omega_c,
            "h_c_over_J": line.h_c / line.J,
            "Omega_c_over_J": line.Omega_c / line.J,
        },
        metadata={
            "J": line.J,
            "z": line.z,
            "points": args.points,
            "equations": "article Eqs. (36)-(39)",
        },
    )

    def figure():
        from .visualization.phase_diagram import plot_instability_line

        fig, _ = plot_instability_line(line)
        return fig

    _emit(args, table, figure)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, KeyError, NotImplementedError, FloatingPointError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
