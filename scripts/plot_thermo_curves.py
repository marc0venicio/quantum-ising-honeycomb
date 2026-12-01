#!/usr/bin/env python3
"""CSPI thermodynamic curves on the fixed ``T = 0`` saddle point versus the EFT.

Parameter sets are those of Neto *et al.*, Physica B 742, 419323 (2026):

* Fig. 1: ``h = 0`` and ``delta = Omega/J = 0.0, 0.2, 0.4, 0.6, 0.8, 1.0``
  (staggered magnetization only);
* Figs. 2-7: ``(h, delta) = (0.0, 0.0), (0.2, 1.0), (1.4, 0.88)`` for
  ``m_s, m, chi_s, chi, u, c_v``.

CSPI curves come from :func:`qih.thermodynamics.thermodynamic_curves`
(fixed-saddle thermodynamics: spectrum fixed at the ``T = 0`` saddle, temperature only
through the Bose occupation — there is **no Néel temperature** in this scheme).
The CSPI curves **plotted** are the field derivatives of the one-loop free energy per site with the
zero-point term dropped (``u = eps_cl + u_th``, ``m_s(T=0) = sqrt(1 - (Omega/zJ)^2)``
at ``h = 0``): for spin 1/2 the ``h_s`` derivative of the zero-point term
is an artefact of the same origin as the ``+zJ`` constant in ``e_0`` (at
``Omega = 0`` it would give ``m_s = 0`` where the Néel state is exact).  ``S`` and
``c_v`` are unaffected.  The full derivatives (with the zero-point term) are kept
in the CSV columns ``m, m_s, chi, chi_s, u`` and in the summary JSON for the record;
the plotted columns are the ``*_no_zero_point`` ones.  EFT curves come from
:func:`qih.eft.thermodynamic_curves_eft` (Physica B Appendices A-B); the EFT
internal energy plotted is ``<H>/N`` with every bond counted once (their
Eq. (B.5) counts bonds twice and is stored as ``u_cluster`` in the CSV).

Outputs ``results/thermo_curves_cspi_h{h}_d{delta}.{csv,json}``,
``results/thermo_curves_eft_h{h}_d{delta}.{csv,json}``,
``results/thermo_curves_summary.json`` and the figures
``thermo_cspi_{ms,ms_h0,m,chis,chi,u,cv}.{png,pdf}``.

Example
-------
::

    python scripts/plot_thermo_curves.py --grid-size 128 --points 150 --output results/
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from qih import __version__  # noqa: E402
from qih.eft import thermodynamic_curves_eft  # noqa: E402
from qih.io.results import ResultTable, save_table  # noqa: E402
from qih.lattice import HoneycombLattice  # noqa: E402
from qih.thermodynamics import (  # noqa: E402
    BrillouinZoneIntegrator,
    build_stencil,
    thermodynamic_curves,
)
from qih.visualization.style import scientific_style  # noqa: E402
from qih.visualization.thermodynamics import plot_curve_family  # noqa: E402

#: (h, delta) of Physica B Figs. 2-7.
COMBOS: tuple[tuple[float, float], ...] = ((0.0, 0.0), (0.2, 1.0), (1.4, 0.88))
#: delta of Physica B Fig. 1 (h = 0).
FIG1_DELTAS: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)

X_LABEL = r"temperatura $k_B T / J$"
CSPI_LABEL = "CSPI (sela fixa)"
EFT_LABEL = "EFT"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--z", type=int, default=3)
    parser.add_argument("--grid-size", type=int, default=128)
    parser.add_argument("--t-min", type=float, default=0.02)
    parser.add_argument("--t-max", type=float, default=4.0)
    parser.add_argument("--points", type=int, default=150)
    parser.add_argument("--eft-points", type=int, default=600)
    parser.add_argument("--h-step", type=float, default=1e-3)
    parser.add_argument("--h-s-step", type=float, default=1e-3)
    parser.add_argument("--no-eft", action="store_true", help="skip the EFT curves")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--formats", nargs="+", default=["csv", "json"])
    return parser.parse_args(argv)


def label(h: float, delta: float) -> str:
    return rf"$h = {h:g},\ \Omega/J = {delta:g}$"


def tag(h: float, delta: float) -> str:
    return f"h{h:g}_d{delta:g}"


def _peak(t: np.ndarray, y: np.ndarray) -> dict[str, float] | None:
    """Interior maximum of ``y(t)`` on the grid, ``None`` if it sits at an end."""
    i = int(np.nanargmax(y))
    if 0 < i < y.size - 1:
        return {"T": float(t[i]), "value": float(y[i])}
    return None


def cspi_curves(args, integrator, h: float, delta: float):
    """CSPI curves with and without the zero-point term, sharing one stencil."""
    stencil = build_stencil(
        args.J, h * args.J, delta * args.J, z=args.z, integration_config=integrator,
        h_step=args.h_step, h_s_step=args.h_s_step,
    )
    common = dict(t_min=args.t_min, t_max=args.t_max, points=args.points, z=args.z,
                  integration_config=integrator, stencil=stencil)
    full = thermodynamic_curves(args.J, h * args.J, delta * args.J, **common)
    nozp = thermodynamic_curves(args.J, h * args.J, delta * args.J, include_zero_point=False, **common)
    return full, nozp


def save_cspi(args, h, delta, full, nozp) -> None:
    table = ResultTable(
        f"thermo_curves_cspi_{tag(h, delta)}",
        {
            "T": full.temperature,
            "T_over_J": full.temperature / args.J,
            "f": full.f, "u": full.u, "S": full.S, "c_v": full.c_v,
            "m": full.m, "m_s": full.m_s, "chi": full.chi, "chi_s": full.chi_s,
            "u_no_zero_point": nozp.u, "m_no_zero_point": nozp.m,
            "m_s_no_zero_point": nozp.m_s, "chi_no_zero_point": nozp.chi,
            "chi_s_no_zero_point": nozp.chi_s,
        },
        metadata={
            "script": Path(__file__).name,
            "theory": "CSPI one-loop on the fixed T=0 saddle point",
            "h_over_J": h, "delta_Omega_over_J": delta,
            **full.parameters.as_dict(),
            **{f"integration_{k}": v for k, v in full.integration.as_dict().items()},
            "h_step": full.h_step, "h_s_step": full.h_s_step,
            "e0": full.e0,
            "m_classical": full.m_classical, "m_s_classical": full.m_s_classical,
            "m_zero_point": full.m_zero_point, "m_s_zero_point": full.m_s_zero_point,
            **full.metadata,
        },
    )
    for path in save_table(table, args.output, args.formats):
        print(f"wrote {path}")


def save_eft(args, h, delta, eft) -> None:
    table = ResultTable(
        f"thermo_curves_eft_{tag(h, delta)}",
        {
            "T": eft.temperature, "T_over_J": eft.temperature / args.J,
            "m_A": eft.m_A, "m_B": eft.m_B, "m": eft.m, "m_s": eft.m_s, "m_x": eft.m_x,
            "chi": eft.chi, "chi_s": eft.chi_s, "u": eft.u, "u_cluster": eft.u_cluster, "c_v": eft.c_v,
            "c_v_cluster": eft.c_v_cluster,
        },
        metadata={
            "script": Path(__file__).name,
            "theory": "one-site-cluster EFT, Neto et al., Physica B 742, 419323 (2026)",
            "h_over_J": h, "delta_Omega_over_J": delta, "J": args.J, "z": args.z,
            "T_c": eft.T_c, **eft.metadata,
        },
    )
    for path in save_table(table, args.output, args.formats):
        print(f"wrote {path}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    integrator = BrillouinZoneIntegrator(HoneycombLattice(), grid_size=args.grid_size)

    summary: dict[str, object] = {
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "qih_version": __version__,
            "script": Path(__file__).name,
            "J": args.J, "z": args.z, "grid_size": args.grid_size,
            "t_min": args.t_min, "t_max": args.t_max, "points": args.points,
            "cspi_scheme": "fixed T=0 saddle; T only via Bose occupation; no Néel temperature",
            "eft_u_convention": "u counts bonds once (<H>/N); u_cluster = Physica B Eq. (B.5)",
        },
        "figs_2_to_7": [],
        "fig_1": [],
    }

    # ---- Figs. 2-7 combinations --------------------------------------------
    cspi: dict[tuple[float, float], tuple] = {}
    eft: dict[tuple[float, float], object] = {}
    for h, delta in COMBOS:
        print(f"CSPI h={h} delta={delta}")
        full, nozp = cspi_curves(args, integrator, h, delta)
        cspi[(h, delta)] = (full, nozp)
        save_cspi(args, h, delta, full, nozp)
        entry: dict[str, object] = {
            "h": h, "delta": delta,
            "cspi": {
                "e0": full.e0, "u_T0": full.e0,
                "m_s_T0": float(full.m_s[0]), "m_s_T0_no_zero_point": float(nozp.m_s[0]),
                "m_s_classical": full.m_s_classical, "m_s_zero_point": full.m_s_zero_point,
                "m_T0": float(full.m[0]), "m_classical": full.m_classical,
                "chi_T0": float(full.chi[0]), "chi_s_T0": float(full.chi_s[0]),
                "m_s_at_t_max": float(full.m_s[-1]), "m_s_no_zero_point_at_t_max": float(nozp.m_s[-1]),
                "c_v_peak": _peak(full.temperature, full.c_v),
                "c_v_at_t_max": float(full.c_v[-1]),
                "neel_temperature": None,
            },
        }
        if not args.no_eft:
            print(f"EFT  h={h} delta={delta}")
            e = thermodynamic_curves_eft(h * args.J, delta * args.J, args.J, args.z,
                                         t_min=args.t_min, t_max=args.t_max, points=args.eft_points)
            eft[(h, delta)] = e
            save_eft(args, h, delta, e)
            entry["eft"] = {
                "T_c": e.T_c, "m_s_T0": float(e.m_s[0]), "m_T0": float(e.m[0]),
                "u_T0": float(e.u[0]), "u_cluster_T0": float(e.u_cluster[0]),
                "c_v_peak": _peak(e.temperature, e.c_v), "c_v_cluster_peak": _peak(e.temperature, e.c_v_cluster),
                "chi_s_peak": _peak(e.temperature, e.chi_s),
            }
        summary["figs_2_to_7"].append(entry)

    # ---- Fig. 1: m_s(T) at h = 0 for six delta -----------------------------
    fig1_cspi: dict[float, tuple] = {}
    fig1_eft: dict[float, object] = {}
    for delta in FIG1_DELTAS:
        key = (0.0, delta)
        if key in cspi:
            full, nozp = cspi[key]
        else:
            print(f"CSPI h=0 delta={delta}")
            full, nozp = cspi_curves(args, integrator, 0.0, delta)
            save_cspi(args, 0.0, delta, full, nozp)
        fig1_cspi[delta] = (full, nozp)
        entry = {"delta": delta, "cspi": {"m_s_T0": float(full.m_s[0]),
                                         "m_s_T0_no_zero_point": float(nozp.m_s[0]),
                                         "m_s_classical": full.m_s_classical,
                                         "m_s_zero_point": full.m_s_zero_point}}
        if not args.no_eft:
            if key in eft:
                e = eft[key]
            else:
                print(f"EFT  h=0 delta={delta}")
                e = thermodynamic_curves_eft(0.0, delta * args.J, args.J, args.z,
                                             t_min=args.t_min, t_max=args.t_max, points=args.eft_points)
                save_eft(args, 0.0, delta, e)
            fig1_eft[delta] = e
            entry["eft"] = {"T_c": e.T_c, "m_s_T0": float(e.m_s[0])}
        summary["fig_1"].append(entry)

    with open(args.output / "thermo_curves_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"wrote {args.output / 'thermo_curves_summary.json'}")

    # ---- figures ----------------------------------------------------------
    def families(attr: str, *, eft_attr: str | None = None):
        # CSPI: the zero-point-free columns (c[1]); S and c_v are identical in c[0].
        fams = [
            (CSPI_LABEL, "-", [(label(h, d), c[1].temperature / args.J, getattr(c[1], attr))
                               for (h, d), c in cspi.items()]),
        ]
        if eft:
            fams.append((EFT_LABEL, "--", [(label(h, d), e.temperature / args.J, getattr(e, eft_attr or attr))
                                           for (h, d), e in eft.items()]))
        return fams

    figures = [
        # name, attribute, y label, xlim, ylim, legend locations
        ("thermo_cspi_ms", "m_s", r"magnetização alternada $m_s$", (0.0, 3.0), None,
         "lower left", "lower right"),
        ("thermo_cspi_m", "m", r"magnetização uniforme $m$", (0.0, 3.0), None,
         "upper left", "upper center"),
        ("thermo_cspi_chis", "chi_s", r"susceptibilidade alternada $\chi_s$", (0.0, 3.0), (0.0, 10.0),
         "upper left", "upper right"),
        ("thermo_cspi_chi", "chi", r"susceptibilidade uniforme $\chi$", (0.0, 3.0), None,
         "upper left", "center left"),
        ("thermo_cspi_u", "u", r"energia interna $u/J$", (0.0, 4.0), None,
         "upper left", "lower right"),
        ("thermo_cspi_cv", "c_v", r"calor específico $c_v/k_B$", (0.0, 4.0), None,
         "upper right", "center right"),
    ]
    with plt.rc_context(scientific_style()):
        for name, attr, ylabel, xlim, ylim, colour_loc, style_loc in figures:
            fig, ax = plot_curve_family(
                families(attr), xlabel=X_LABEL, ylabel=ylabel,
                xlim=xlim, ylim=(ylim if eft else None), style_legend_title="teoria", colour_legend_title="campos",
                colour_legend_loc=colour_loc, style_legend_loc=style_loc,
            )
            ax.axhline(0.0, color="0.6", linewidth=0.8, zorder=0)
            _save(fig, args.output, name)

        # Fig. 1 counterpart: two panels, CSPI (zero-point-free columns) | EFT.
        ncols = 2 if fig1_eft else 1
        fig, axes = plt.subplots(1, ncols, figsize=(6.0 * ncols, 4.2), squeeze=False)
        fams = [
            (CSPI_LABEL, "-", [(rf"$\Omega/J = {d:g}$", c[1].temperature / args.J, c[1].m_s)
                               for d, c in fig1_cspi.items()]),
        ]
        plot_curve_family(fams, ax=axes[0, 0], xlabel=X_LABEL, ylabel=r"magnetização alternada $m_s$",
                          xlim=(0.0, 3.0), ylim=(0.0, 1.05), colour_legend_title=r"$h = 0$",
                          colour_legend_loc="lower left")
        axes[0, 0].set_title("CSPI (sela fixa)")
        if fig1_eft:
            fams = [(EFT_LABEL, "-", [(rf"$\Omega/J = {d:g}$", e.temperature / args.J, e.m_s)
                                      for d, e in fig1_eft.items()])]
            plot_curve_family(fams, ax=axes[0, 1], xlabel=X_LABEL, ylabel=r"magnetização alternada $m_s$",
                              xlim=(0.0, 3.0), ylim=(0.0, 1.05), colour_legend_title=r"$h = 0$",
                              colour_legend_loc="upper right")
            axes[0, 1].set_title("EFT")
        fig.tight_layout()
        _save(fig, args.output, "thermo_cspi_ms_h0")
    return 0


def _save(figure, output: Path, name: str) -> None:
    for suffix in ("png", "pdf"):
        path = output / f"{name}.{suffix}"
        figure.savefig(path)
        print(f"wrote {path}")
    plt.close(figure)


if __name__ == "__main__":
    raise SystemExit(main())
