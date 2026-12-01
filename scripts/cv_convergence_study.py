"""Convergence study of the critical specific heat with the Brillouin-zone grid.

Protocol of the monograph, Sec. 4.4 ("Estudos de convergência"): at the
semiclassical critical field ``Omega = 3J`` and low temperature, compute the
one-loop specific heat per site, on shifted grids of
increasing size ``N_k`` and compare with the analytic low-temperature amplitude
of the critical specific-heat amplitude, ``C_V/A = 3 zeta(3) T^2 / (pi v_c^2)`` (converted to
per site with the area ``A_cell / 2``).  The error ``E_{N_k} = |C_V^{(N_k)} -
C_V^{an}|`` is reported for two temperatures so that the residual of the
asymptotic formula itself (``T -> 0``) can be separated from the grid error.

Outputs (``--output`` directory): ``cv_convergence.json``, ``cv_convergence.csv``
and ``cv_convergence.png`` (log-log plot of ``E_{N_k}`` against ``N_k``).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import subprocess
from pathlib import Path

import numpy as np
from scipy.special import zeta

from qih.lattice import HoneycombLattice
from qih.saddle_point import solve_saddle_point
from qih.spin_wave import mode_velocity
from qih.thermodynamics import BrillouinZoneIntegrator, specific_heat

J = 1.0
Z = 3
OMEGA_C = 3.0 * J


def analytic_cv_per_site(lattice: HoneycombLattice, temperature: float) -> float:
    v_c = mode_velocity(J, OMEGA_C, lattice.lattice_constant, Z)
    area_per_site = lattice.unit_cell_area / 2.0
    return area_per_site * 3.0 * float(zeta(3)) * temperature**2 / (math.pi * v_c**2)


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--temperatures", type=float, nargs="+", default=[0.01, 0.005])
    parser.add_argument(
        "--grids", type=int, nargs="+", default=[32, 64, 128, 256, 512, 1024, 2048]
    )
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    lattice = HoneycombLattice()
    saddle = solve_saddle_point(J=J, h=0.0, Omega=OMEGA_C, z=Z)

    rows: list[dict[str, float | int]] = []
    fits: dict[str, dict[str, float]] = {}
    for T in args.temperatures:
        cv_an = analytic_cv_per_site(lattice, T)
        errs: list[float] = []
        for n in args.grids:
            integ = BrillouinZoneIntegrator(lattice, grid_size=n)
            cv = specific_heat(J, 0.0, OMEGA_C, T, lattice=lattice, integration_config=integ, saddle=saddle)
            err = abs(cv - cv_an)
            errs.append(err)
            rows.append(
                {
                    "T": T,
                    "N_k": n,
                    "C_V": cv,
                    "C_V_analytic": cv_an,
                    "E": err,
                    "E_rel": err / cv_an,
                }
            )
            print(f"T={T:<6} N_k={n:<5} C_V={cv:.6e} C_V^an={cv_an:.6e} E={err:.3e} E/C_V^an={err/cv_an:.3e}", flush=True)
        # The error saturates at the residual of the asymptotic formula (finite-T
        # corrections to the critical specific-heat amplitude).  Report that plateau, the grid at which it is
        # reached, and a local slope only on points well above the plateau.
        plateau = errs[-1]
        above = [(n, e) for n, e in zip(args.grids, errs) if e > 10.0 * plateau]
        reached = next((n for n, e in zip(args.grids, errs) if e <= 2.0 * plateau), None)
        info: dict[str, float | int | None] = {
            "plateau_abs": plateau,
            "plateau_rel": plateau / cv_an,
            "N_k_plateau": reached,
            "N_k_rel_err_below_1e-2": next((n for n, e in zip(args.grids, errs) if e / cv_an < 1e-2), None),
            "N_k_rel_err_below_1e-4": next((n for n, e in zip(args.grids, errs) if e / cv_an < 1e-4), None),
        }
        if len(above) >= 3:
            x = np.log([a[0] for a in above[-3:]])
            y = np.log([a[1] for a in above[-3:]])
            info["local_slope_last3_above_plateau"] = float(np.polyfit(x, y, 1)[0])
        fits[str(T)] = info
        print(f"T={T}: plateau E/C_V^an={plateau/cv_an:.2e} reached at N_k={reached}; local slope above plateau={info.get('local_slope_last3_above_plateau')}", flush=True)

    # Plateau diagnostic: E at the largest grid is the residual of the asymptotic formula
    # (plus whatever grid error remains); report the ratio between the two temperatures.
    largest = {T: [r for r in rows if r["T"] == T][-1] for T in args.temperatures}

    meta = {
        "script": "scripts/cv_convergence_study.py",
        "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "parameters": {"J": J, "h": 0.0, "Omega": OMEGA_C, "z": Z, "grid": "shifted (Monkhorst-Pack half step)"},
        "analytic_formula": "C_V/N = (A_cell/2) * 3 zeta(3) T^2 / (pi v_c^2); v_c = 3 J a",
        "v_c": mode_velocity(J, OMEGA_C, lattice.lattice_constant, Z),
        "area_per_site": lattice.unit_cell_area / 2.0,
    }
    payload = {"metadata": meta, "rows": rows, "convergence_summary": fits,
               "largest_grid": {str(T): largest[T] for T in args.temperatures}}
    (args.output / "cv_convergence.json").write_text(json.dumps(payload, indent=2))
    with (args.output / "cv_convergence.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for T in args.temperatures:
        rr = [r for r in rows if r["T"] == T]
        ax.loglog([r["N_k"] for r in rr], [r["E_rel"] for r in rr], "o-", label=rf"$T = {T}\,J$")
    ax.set_xlabel(r"$N_k$")
    ax.set_ylabel(r"$|C_V^{(N_k)} - C_V^{\mathrm{an}}|\,/\,C_V^{\mathrm{an}}$")
    ax.set_title(r"Convergência do calor específico em $\Omega = 3J$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output / "cv_convergence.png", dpi=200)
    print("saved", args.output / "cv_convergence.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
