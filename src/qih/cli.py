"""Command-line interface (PRD Sec. 13).

::

    qih saddle-point    --J 1 --h 0 --Omega 1
    qih phase-transition --J 1 --h 0 --omega-min 0 --omega-max 4 --points 500 --output results/
    qih dispersion      --J 1 --h 0 --Omega 1
    qih thermodynamics  --J 1 --h 0 --Omega 1
    qih phase-boundary  --J 1
    qih ed              --J 1 --cluster 2x3
    qih qmc             --J 1 --cluster 6x6 --Omega 2 --beta 12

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
    sp = sub.add_parser("saddle-point", help="solve the saddle-point equations at one parameter point")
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
        help="strategy for S and C_V (closed forms vs. finite differences)",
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

    # -- ed -----------------------------------------------------------------
    ed = sub.add_parser(
        "ed", help="exact diagonalization of the model Hamiltonian on a periodic honeycomb cluster"
    )
    ed.add_argument("--J", type=float, default=1.0)
    ed.add_argument("--h", type=float, default=0.0)
    ed.add_argument("--cluster", default="2x3", help="cells per cluster, e.g. 2x3 (N = 12)")
    ed.add_argument("--Omega", type=float, default=None,
                    help="single transverse field; omit to sweep")
    ed.add_argument("--omega-min", type=float, default=0.0)
    ed.add_argument("--omega-max", type=float, default=4.5)
    ed.add_argument("--points", type=int, default=31)
    ed.add_argument("--tol", type=float, default=1e-10, help="Lanczos tolerance")
    ed.add_argument("--no-fidelity", action="store_true",
                    help="skip the fidelity susceptibility (two extra diagonalisations per point)")
    ed.add_argument("--fidelity-delta", type=float, default=1e-3)
    _add_output_arguments(ed)
    ed.set_defaults(func=_cmd_ed)

    # -- qmc ----------------------------------------------------------------
    qmc = sub.add_parser(
        "qmc", help="quantum Monte Carlo (Suzuki-Trotter + Wolff) of the model Hamiltonian at h = 0"
    )
    qmc.add_argument("--J", type=float, default=1.0)
    qmc.add_argument("--cluster", default="4x4", help="cells per cluster, e.g. 6x6 (N = 72)")
    qmc.add_argument("--Omega", type=float, default=None,
                     help="single transverse field; omit to sweep")
    qmc.add_argument("--omega-min", type=float, default=1.5)
    qmc.add_argument("--omega-max", type=float, default=2.7)
    qmc.add_argument("--points", type=int, default=13)
    qmc.add_argument("--beta", type=float, default=None,
                     help="inverse temperature in 1/J (default: 2 L / J)")
    qmc.add_argument("--delta-tau", type=float, default=0.1, help="Trotter step")
    qmc.add_argument("--thermalization", type=int, default=1000, help="sweeps discarded")
    qmc.add_argument("--measurements", type=int, default=10000, help="sweeps measured")
    qmc.add_argument("--seed", type=int, default=1)
    qmc.add_argument("--workers", type=int, default=1, help="processes for a sweep (0 = all cores)")
    _add_output_arguments(qmc)
    qmc.set_defaults(func=_cmd_qmc)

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
            "equations": "saddle-point equations; analytic reference: closed-form h = 0 saddle point",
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
            "equations": "Gaussian dispersion omega_pm; couplings alpha_A, alpha_B, K",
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
            "equations": "instability line h_c = zJ c (1 + s^2), Omega_c = zJ s^3",
        },
    )

    def figure():
        from .visualization.phase_diagram import plot_instability_line

        fig, _ = plot_instability_line(line)
        return fig

    _emit(args, table, figure)
    return 0


def _cmd_ed(args: argparse.Namespace) -> int:
    from .ed import HoneycombCluster, benchmarks, scan_transverse_field_ed

    try:
        n1, n2 = (int(part) for part in args.cluster.lower().split("x"))
    except ValueError as exc:
        raise ValueError(f"--cluster must look like '2x3', got {args.cluster!r}") from exc
    cluster = HoneycombCluster(n1, n2)
    print(f"cluster: {cluster.label()}, {cluster.n_bonds} bonds, dim 2^{cluster.n_sites}")

    omegas = None if args.Omega is None else [args.Omega]
    scan = scan_transverse_field_ed(
        cluster,
        J=args.J,
        h=args.h,
        omega_values=omegas,
        omega_min=args.omega_min,
        omega_max=args.omega_max,
        points=args.points,
        tol=args.tol,
        fidelity_delta=None if args.no_fidelity else args.fidelity_delta,
        progress=args.Omega is None,
    )
    if args.Omega is not None:
        row = {key: float(value[0]) for key, value in scan.columns().items()}
        if args.h == 0.0:
            ref = benchmarks(args.J, args.Omega, 3)
            row["m_staggered_saddle_point"] = ref["m_staggered"]
            row["m_transverse_saddle_point"] = ref["m_transverse"]
            row["gap_gaussian"] = ref["gap"]
        for key, value in row.items():
            print(f"{key:>28} : {value}")
    else:
        print(f"fidelity peak at Omega/J = {scan.fidelity_peak() / args.J:.6g} "
              f"(saddle point: {critical_transverse_field(args.J, 3) / args.J:g})")

    table = ResultTable(
        f"ed_scan_N{cluster.n_sites}",
        scan.columns(),
        metadata={"J": scan.J, "h": scan.h, **scan.metadata,
                  "Omega_c_fidelity_peak": scan.fidelity_peak(),
                  "Omega_c_saddle_point": critical_transverse_field(args.J, 3)},
    )

    def figure():
        from .model import classical_energy
        from .visualization.ed import plot_ed_summary

        grid = np.linspace(args.omega_min, args.omega_max, 301)
        sp = [analytic_saddle_point_h0(args.J, float(w), 3) for w in grid]
        return plot_ed_summary(
            [scan],
            omega_grid=grid / args.J,
            saddle_point_m_s=np.array([s.m_staggered for s in sp]),
            saddle_point_m_x=np.array([s.m_transverse for s in sp]),
            saddle_point_gap=np.array([excitation_gap(args.J, float(w), 3) for w in grid]) / args.J,
            saddle_point_energy=np.array([
                classical_energy(s.theta_A, s.theta_B, J=args.J, h=0.0, Omega=float(w))
                for s, w in zip(sp, grid)
            ]) / args.J,
            critical_field=critical_transverse_field(args.J, 3) / args.J,
        )

    _emit(args, table, figure)
    return 0


def _cmd_qmc(args: argparse.Namespace) -> int:
    from .ed import HoneycombCluster, benchmarks
    from .monte_carlo import run_qmc, scan_transverse_field_qmc

    try:
        n1, n2 = (int(part) for part in args.cluster.lower().split("x"))
    except ValueError as exc:
        raise ValueError(f"--cluster must look like '6x6', got {args.cluster!r}") from exc
    cluster = HoneycombCluster(n1, n2)
    beta = args.beta if args.beta is not None else 2.0 * max(n1, n2) / args.J
    print(f"cluster: {cluster.label()}, beta J = {beta * args.J:g}, delta_tau = {args.delta_tau:g}")

    if args.Omega is not None:
        result = run_qmc(
            cluster, J=args.J, Omega=args.Omega, beta=beta, delta_tau=args.delta_tau,
            n_thermalization=args.thermalization, n_measurements=args.measurements, seed=args.seed,
        )
        print(result.summary())
        ref = benchmarks(args.J, args.Omega, 3)
        print(f"saddle point: m_s = {ref['m_staggered']:.6f}, m_x = {ref['m_transverse']:.6f}")
        row = result.as_dict()
        table = ResultTable(
            f"qmc_point_L{n1}x{n2}", {k: [v] for k, v in row.items() if not k.startswith("cluster_")},
            metadata={k: v for k, v in row.items() if k.startswith("cluster_")},
        )
        _emit(args, table, None)
        return 0

    scan = scan_transverse_field_qmc(
        cluster, J=args.J, omega_min=args.omega_min, omega_max=args.omega_max, points=args.points,
        beta=beta, delta_tau=args.delta_tau, n_thermalization=args.thermalization,
        n_measurements=args.measurements, seed=args.seed,
        workers=None if args.workers == 0 else args.workers, progress=True,
    )
    table = ResultTable(
        f"qmc_scan_L{n1}x{n2}_dt{args.delta_tau:g}", scan.columns(),
        metadata={"J": scan.J, **scan.metadata, "Omega_c_saddle_point": critical_transverse_field(args.J, 3)},
    )

    def figure():
        from .visualization.qmc import plot_qmc_binder

        fig, _ = plot_qmc_binder([scan], critical_field=critical_transverse_field(args.J, 3) / args.J)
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
