#!/usr/bin/env python3
"""Ground-state phase diagram: EFT critical line versus the CSPI saddle-point line.

The effective-field-theory (EFT) line is the second-order AF–P boundary of
Neto and de Sousa, Phys. Lett. A 330, 322 (2004), Eqs. (9)-(16), traced by
:func:`qih.eft.phase_boundary`.  The comparison line is the two-sublattice
instability line ``h_c = zJ c (1 + s^2)``, ``Omega_c = zJ s^3``, which coincides with the
classical mean-field boundary (``Omega_c = zJ`` at ``h = 0``,
``h_c = zJ`` at ``Omega = 0``).

Outputs ``phase_diagram_eft.{csv,json}`` (EFT line), ``phase_diagram_mfa.{csv,json}``
(saddle-point line) and ``phase_diagram_eft.{png,pdf}``.

Example
-------
::

    python scripts/plot_phase_diagram_eft.py --J 1 --z 3 --step 0.005 --output results/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qih.eft import critical_longitudinal_field, phase_boundary  # noqa: E402
from qih.io.results import ResultTable, save_table  # noqa: E402
from qih.saddle_point import instability_line  # noqa: E402
from qih.visualization.phase_diagram import plot_phase_boundary_comparison  # noqa: E402
from qih.visualization.style import scientific_style  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--z", type=int, default=3)
    parser.add_argument("--step", type=float, default=0.005, help="arclength step of the EFT continuation (units of J)")
    parser.add_argument("--mfa-points", type=int, default=401)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--formats", nargs="+", default=["csv", "json"])
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    eft = phase_boundary(J=args.J, z=args.z, step=args.step)
    mfa = instability_line(J=args.J, z=args.z, points=args.mfa_points)

    print(f"EFT  Omega_c(h=0)/J = {eft.omega_c_h0 / args.J:.6f}   (PLA 2004: 1.829 for z=3, 2.751 for z=4)")
    print(f"EFT  h_c(Omega->0)/J = {eft.h_c_omega0 / args.J:.6f}   (exact: z = {args.z})")
    print(f"EFT  max h_c/J along the line = {eft.h_c_max / args.J:.6f}; reentrant: {eft.is_reentrant()}")
    print(f"MFA  Omega_c(h=0)/J = {args.z}, h_c(Omega=0)/J = {args.z}, "
          f"max h_c/J = {float(np.max(mfa.h_c)) / args.J:.6f} (reentrant)")
    print(f"EFT  points: {eft.H_c.size}, max residual {np.nanmax(eft.residual):.2e}")

    eft_table = ResultTable(
        "phase_diagram_eft",
        {
            "Omega_c": eft.Omega_c,
            "H_c": eft.H_c,
            "Omega_c_over_J": eft.Omega_c / args.J,
            "H_c_over_J": eft.H_c / args.J,
            "m0": eft.m0,
            "residual": eft.residual,
        },
        metadata={
            "script": Path(__file__).name,
            "theory": "one-site-cluster EFT, Neto & de Sousa, Phys. Lett. A 330, 322 (2004)",
            "J": args.J,
            "z": args.z,
            "Omega_c_h0": eft.omega_c_h0,
            "H_c_omega0": eft.h_c_omega0,
            "H_c_exact_omega0": critical_longitudinal_field(args.J, args.z),
            "h_c_max": eft.h_c_max,
            "reentrant": eft.is_reentrant(),
            "mfa_Omega_c_h0": args.z * args.J,
            "mfa_h_c_omega0": args.z * args.J,
            **eft.metadata,
        },
    )
    for path in save_table(eft_table, args.output, args.formats):
        print(f"wrote {path}")

    mfa_table = ResultTable(
        "phase_diagram_mfa",
        {
            "s": mfa.s,
            "Omega_c": mfa.Omega_c,
            "h_c": mfa.h_c,
            "Omega_c_over_J": mfa.Omega_c / args.J,
            "h_c_over_J": mfa.h_c / args.J,
        },
        metadata={
            "script": Path(__file__).name,
            "theory": "CSPI two-sublattice instability line = classical mean field",
            "J": args.J,
            "z": args.z,
        },
    )
    for path in save_table(mfa_table, args.output, args.formats):
        print(f"wrote {path}")

    with plt.rc_context(scientific_style()):
        fig, _ = plot_phase_boundary_comparison(
            eft,
            mfa,
            xlabel=r"campo longitudinal $h/J$",
            ylabel=r"campo transverso $\Omega/J$",
            eft_label="EFT, Neto e de Sousa (2004)",
            mean_field_label="ponto de sela CSPI (= campo médio)",
            ordered_label="AF",
            disordered_label="P",
        )
        for suffix in ("png", "pdf"):
            path = args.output / f"phase_diagram_eft.{suffix}"
            fig.savefig(path)
            print(f"wrote {path}")
        plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
