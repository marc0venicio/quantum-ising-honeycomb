#!/usr/bin/env python3
"""Trotter-step control: QMC at several ``delta_tau`` against the exact thermal reference.

::

    python scripts/plot_qmc_trotter.py --cluster 2x3 --Omega 2 --beta 12 \\
        --delta-taus 0.2 0.1 0.05 0.025 --measurements 20000 --output results/

Writes ``qmc_trotter.{csv,json}`` and ``qmc_trotter.png`` (energy and
``<m_s^2>`` against ``delta_tau^2`` with the quadratic extrapolation and the
dense-ED thermal values at the same ``beta``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from qih.io.results import ResultTable, save_table
from qih.monte_carlo import HoneycombCluster, exact_thermal_reference, extrapolate_trotter, run_qmc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--Omega", type=float, default=2.0)
    parser.add_argument("--cluster", default="2x3")
    parser.add_argument("--beta", type=float, default=12.0)
    parser.add_argument("--delta-taus", type=float, nargs="+", default=[0.2, 0.1, 0.05, 0.025])
    parser.add_argument("--thermalization", type=int, default=1000)
    parser.add_argument("--measurements", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--formats", nargs="+", default=["csv", "json"])
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    n1, n2 = (int(p) for p in args.cluster.lower().split("x"))
    cluster = HoneycombCluster(n1, n2)
    ref = exact_thermal_reference(cluster, J=args.J, Omega=args.Omega, beta=args.beta) if cluster.n_sites <= 14 else None
    results = [
        run_qmc(cluster, J=args.J, Omega=args.Omega, beta=args.beta, delta_tau=dt,
                n_thermalization=args.thermalization, n_measurements=args.measurements, seed=args.seed + k)
        for k, dt in enumerate(args.delta_taus)
    ]
    for r in results:
        print(f"delta_tau = {r.delta_tau:.4f} (M = {r.n_slices}): e = {r.values['energy']:.5f} +- {r.errors['energy']:.5f}, "
              f"<m_s^2> = {r.values['m2_equal_time']:.5f} +- {r.errors['m2_equal_time']:.5f}  ({r.wall_time_s:.1f} s)")
    dts = np.array([r.delta_tau for r in results])
    fits = {}
    for key in ("energy", "m2_equal_time", "m_transverse"):
        vals = np.array([r.values[key] for r in results])
        errs = np.array([r.errors[key] for r in results])
        fits[key] = extrapolate_trotter(dts, vals, errs)
        exact = {"energy": ref.energy_per_site, "m2_equal_time": ref.m2_equal_time,
                 "m_transverse": ref.m_transverse}[key] if ref else float("nan")
        print(f"{key:>14}: extrapolated {fits[key][0]:.5f} +- {fits[key][1]:.5f}   exact {exact:.5f}")

    columns = {"delta_tau": dts, "n_slices": [r.n_slices for r in results]}
    for key in ("energy", "m2_equal_time", "m4_equal_time", "m_transverse", "binder_equal_time"):
        columns[key] = [r.values[key] for r in results]
        columns[f"{key}_err"] = [r.errors[key] for r in results]
    meta = {"J": args.J, "Omega": args.Omega, "beta": args.beta, **{f"cluster_{k}": v for k, v in cluster.as_dict().items()},
            "n_thermalization": args.thermalization, "n_measurements": args.measurements,
            **{f"extrapolated_{k}": v[0] for k, v in fits.items()},
            **{f"extrapolated_{k}_err": v[1] for k, v in fits.items()}}
    if ref:
        meta.update({"exact_energy": ref.energy_per_site, "exact_m2_equal_time": ref.m2_equal_time,
                     "exact_m_transverse": ref.m_transverse})
    for path in save_table(ResultTable("qmc_trotter", columns, metadata=meta), args.output, args.formats):
        print(f"wrote {path}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from qih.visualization.qmc import plot_trotter_extrapolation
    from qih.visualization.style import scientific_style

    with plt.rc_context(scientific_style()):
        fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))
        plot_trotter_extrapolation(dts, np.array(columns["energy"]), np.array(columns["energy_err"]),
                                   fit=fits["energy"], reference=ref.energy_per_site if ref else None,
                                   ylabel=r"$e / J$ (per site)", ax=axes[0])
        plot_trotter_extrapolation(dts, np.array(columns["m2_equal_time"]), np.array(columns["m2_equal_time_err"]),
                                   fit=fits["m2_equal_time"], reference=ref.m2_equal_time if ref else None,
                                   ylabel=r"$\langle m_s^2\rangle$", ax=axes[1])
        fig.suptitle(rf"Trotter extrapolation, {cluster.label()}, $\Omega/J = {args.Omega / args.J:g}$, "
                     rf"$\beta J = {args.beta * args.J:g}$")
        fig.tight_layout()
        path = args.output / "qmc_trotter.png"
        fig.savefig(path)
        plt.close(fig)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
