#!/usr/bin/env python3
"""One-loop effective potential study (article Sec. X; monograph Sec. 3.4).

::

    python scripts/plot_effective_potential.py --J 1 --omega-max 3.4 --points 69 --grid-size 128 --output results/

For every Omega the potential ``V_eff(theta)`` of article Eq. (99) is scanned on
the whole domain where it is real, ``sin(theta) <= s_max(Omega)`` with
``s_max = (Omega + sqrt(Omega^2 + 8 (zJ)^2)) / (4 zJ)``, the fluctuation-corrected
minimum ``theta*`` is located (interior or on the stability edge), and the
one-loop energy ``e_0^(1) = V_eff(theta*)``, the "corrected-minimum"
magnetization ``cos(theta*)``, the one-loop transverse magnetization
``m_x^(1) = -dV_eff/dOmega|_{theta*}`` and, for ``Omega >= zJ``, the curvature
``V_eff''(pi/2)`` are tabulated next to the saddle-point values.  Writes
``effective_potential_scan.{csv,json}``, ``effective_potential_curves.{csv,json}``,
``effective_potential_convergence.{csv,json}`` and ``effective_potential.png``.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from qih.io.results import ResultTable, save_table
from qih.lattice.honeycomb import HoneycombLattice
from qih.model import classical_energy
from qih.model.parameters import HONEYCOMB_COORDINATION_NUMBER as Z
from qih.saddle_point import analytic_saddle_point_h0, critical_transverse_field
from qih.thermodynamics.integration import BrillouinZoneIntegrator
from qih.thermodynamics.observables import effective_potential, ground_state_energy


def s_max(Omega: float, J: float, z: int = Z) -> float:
    """Upper edge of the stable canted backgrounds, monograph Eq. (3.42a)."""
    return (Omega + math.sqrt(Omega**2 + 8.0 * (z * J) ** 2)) / (4.0 * z * J)


def theta_max(Omega: float, J: float, margin: float = 1e-7) -> float:
    s = min(s_max(Omega, J), 1.0)
    return math.asin(s) - margin if s < 1.0 else math.pi / 2


def veff(theta: float, J: float, Omega: float, integrator: BrillouinZoneIntegrator, lattice) -> float:
    return effective_potential(theta, J, Omega, 0.0, lattice=lattice, integration_config=integrator)


def minimise(J: float, Omega: float, integrator, lattice, n_grid: int = 241):
    """Global minimum of V_eff on [0, theta_max]; returns (theta*, V*, on_edge, grid_theta, grid_V)."""
    tmax = theta_max(Omega, J)
    thetas = np.linspace(0.0, tmax, n_grid)
    values = np.array([veff(float(t), J, Omega, integrator, lattice) for t in thetas])
    k = int(np.argmin(values))
    lo, hi = thetas[max(k - 1, 0)], thetas[min(k + 1, n_grid - 1)]
    res = minimize_scalar(lambda t: veff(float(t), J, Omega, integrator, lattice),
                          bounds=(lo, hi), method="bounded", options={"xatol": 1e-9})
    theta_star, v_star = float(res.x), float(res.fun)
    if values[-1] <= v_star:  # the edge itself is lower than the interior candidate
        theta_star, v_star = float(tmax), float(values[-1])
    on_edge = tmax - theta_star < 1e-5 and s_max(Omega, J) < 1.0
    return theta_star, v_star, on_edge, thetas, values


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--J", type=float, default=1.0)
    parser.add_argument("--omega-min", type=float, default=0.0)
    parser.add_argument("--omega-max", type=float, default=3.4)
    parser.add_argument("--points", type=int, default=69)
    parser.add_argument("--grid-size", type=int, default=128, help="Brillouin-zone grid N x N")
    parser.add_argument("--curves", type=float, nargs="*", default=[0.0, 1.0, 2.0, 2.5, 2.9, 3.0, 3.2],
                        help="Omega/J values whose full V_eff(theta) curve is saved and drawn")
    parser.add_argument("--convergence", type=float, nargs="*", default=[1.5, 2.5, 2.9],
                        help="Omega/J values for the grid-size convergence table")
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--formats", nargs="+", default=["csv", "json"])
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    J = args.J
    lattice = HoneycombLattice(1.0)
    integrator = BrillouinZoneIntegrator(lattice, grid_size=args.grid_size, shifted=True)

    # -- scan in Omega ----------------------------------------------------------
    omegas = np.unique(np.concatenate([
        np.linspace(args.omega_min, args.omega_max, args.points),
        Z * J + np.array([-0.3, -0.2, -0.1, -0.05, -0.02, -0.01, 0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3]),
    ]))
    omegas = omegas[(omegas >= args.omega_min) & (omegas <= args.omega_max)]
    cols = {k: [] for k in ("Omega", "Omega_over_J", "s_max", "theta_max", "theta_star", "s_star",
                            "on_edge", "e0_one_loop", "e0_gaussian_saddle", "e_classical_saddle",
                            "theta_saddle", "m_s_saddle", "m_s_min_corr", "m_x_saddle", "m_x_partial_edge",
                            "m_x_hf_saddle", "veff_curv_pi_half", "zp_slope_saddle", "theta_pert", "m_s_pert",
                            "pert_beyond_edge", "veff_edge_approx", "m_x_total_saddle")}
    d_omega = 1e-4
    for Om in omegas:
        Om = float(Om)
        theta_star, v_star, on_edge, _, _ = minimise(J, Om, integrator, lattice)
        sp = analytic_saddle_point_h0(J, Om, Z)
        theta0 = sp.theta_A
        e_cl = classical_energy(sp.theta_A, sp.theta_B, J=J, h=0.0, Omega=Om)
        e0_gauss = ground_state_energy(J, 0.0, Om, lattice, integrator).total
        # one-loop transverse magnetization: -dV_eff/dOmega at fixed theta*
        if Om - d_omega >= 0.0 and math.sin(theta_star) <= min(s_max(Om - d_omega, J), 1.0) - 1e-7:
            mx1 = -(veff(theta_star, J, Om + d_omega, integrator, lattice)
                    - veff(theta_star, J, Om - d_omega, integrator, lattice)) / (2 * d_omega)
        else:
            mx1 = -(veff(theta_star, J, Om + d_omega, integrator, lattice) - v_star) / d_omega
        # Hellmann-Feynman-like partial derivative at the classical saddle (stationary for V_0 only)
        mx_hf = -(veff(theta0, J, Om + d_omega, integrator, lattice)
                  - veff(theta0, J, Om - d_omega, integrator, lattice)) / (2 * d_omega) if Om - d_omega >= 0.0 \
            else -(veff(theta0, J, Om + d_omega, integrator, lattice) - veff(theta0, J, Om, integrator, lattice)) / d_omega
        # first-order (perturbative) shift of the minimum: delta = -V_zp'(theta0) / V_0''(theta0)
        s0 = math.sin(theta0)
        if Om < Z * J:
            hh = 1e-4
            v_zp = lambda t: veff(t, J, Om, integrator, lattice) - (-0.5 * Z * J * math.cos(t) ** 2 - Om * math.sin(t))
            zp_slope = (v_zp(theta0 + hh) - v_zp(theta0 - hh)) / (2 * hh)
            v0_curv = Z * J * (1.0 - s0**2)
            theta_pert = theta0 - zp_slope / v0_curv
            beyond = math.sin(theta_pert) > s_max(Om, J) or theta_pert > math.pi / 2
        else:
            zp_slope, theta_pert, beyond = math.nan, math.pi / 2, False
        # leading small-coupling approximation of V_eff at the edge (monograph Eq. (3.xx)):
        # V_eff ~ (zJ/2) c^2 - z J^2 s^4 / (8 alpha), alpha = zJ c^2 + Omega s, <|gamma|^2>_BZ = z
        se, ce2 = math.sin(theta_star), math.cos(theta_star) ** 2
        alpha_e = Z * J * ce2 + Om * se
        v_approx = 0.5 * Z * J * ce2 - Z * J**2 * se**4 / (8.0 * alpha_e)
        # total derivative of the Gaussian energy along the saddle, by central differences
        d2 = 1e-3
        if d2 < Om < Z * J - d2 or Om > Z * J + d2:
            mx_tot = -(ground_state_energy(J, 0.0, Om + d2, lattice, integrator).total
                       - ground_state_energy(J, 0.0, Om - d2, lattice, integrator).total) / (2 * d2)
        else:
            mx_tot = math.nan
        if Om >= Z * J:
            hh = 1e-3
            curv = (veff(math.pi / 2 + hh, J, Om, integrator, lattice) - 2 * v_star
                    + veff(math.pi / 2 - hh, J, Om, integrator, lattice)) / hh**2 if abs(theta_star - math.pi / 2) < 1e-6 \
                else (veff(math.pi / 2 + hh, J, Om, integrator, lattice) - 2 * veff(math.pi / 2, J, Om, integrator, lattice)
                      + veff(math.pi / 2 - hh, J, Om, integrator, lattice)) / hh**2
        else:
            curv = math.nan
        row = dict(Omega=Om, Omega_over_J=Om / J, s_max=s_max(Om, J), theta_max=theta_max(Om, J),
                   theta_star=theta_star, s_star=math.sin(theta_star), on_edge=on_edge,
                   e0_one_loop=v_star, e0_gaussian_saddle=e0_gauss, e_classical_saddle=e_cl,
                   theta_saddle=theta0, m_s_saddle=sp.m_staggered, m_s_min_corr=math.cos(theta_star),
                   m_x_saddle=sp.m_transverse, m_x_partial_edge=mx1, m_x_hf_saddle=mx_hf, veff_curv_pi_half=curv,
                   zp_slope_saddle=zp_slope, theta_pert=theta_pert, m_s_pert=math.cos(theta_pert),
                   pert_beyond_edge=beyond, veff_edge_approx=v_approx, m_x_total_saddle=mx_tot)
        for k, v in row.items():
            cols[k].append(v)
        print(f"Omega/J={Om / J:6.3f}  s_max={row['s_max']:.4f}  theta*={theta_star:.4f} (s*={row['s_star']:.4f}"
              f"{', EDGE' if on_edge else ''})  e0^(1)={v_star:+.5f}  e0_gauss={e0_gauss:+.5f}  e_cl={e_cl:+.5f}"
              f"  m_s(min corr)={row['m_s_min_corr']:.4f}  m_s_sp={sp.m_staggered:.4f}  mx_HF={mx_hf:+.4f}"
              f"  theta_pert={theta_pert:.4f}{' (beyond edge)' if beyond else ''}  V_approx(edge)={v_approx:+.4f}"
              f"  V''(pi/2)={curv:+.4f}", flush=True)
    scan = ResultTable("effective_potential_scan", cols, metadata={
        "J": J, "h": 0.0, "z": Z, "grid_size": args.grid_size, "shifted": True,
        "equations": ["article Eqs. (96)-(103)", "monograph Sec. 3.4"],
        "Omega_c_saddle_point": critical_transverse_field(J, Z),
        "note": "on_edge = minimum sits on the stability edge s_max(Omega) (V_eff not real beyond it)"})
    for path in save_table(scan, args.output, args.formats):
        print(f"wrote {path}")

    # -- full curves -----------------------------------------------------------
    curve_cols = {"Omega_over_J": [], "theta": [], "s": [], "V_eff": [], "V_0": []}
    for Om in args.curves:
        Om = float(Om) * J
        _, _, _, thetas, values = minimise(J, Om, integrator, lattice, n_grid=121)
        for t, v in zip(thetas, values):
            curve_cols["Omega_over_J"].append(Om / J)
            curve_cols["theta"].append(float(t))
            curve_cols["s"].append(math.sin(float(t)))
            curve_cols["V_eff"].append(float(v))
            curve_cols["V_0"].append(-0.5 * Z * J * math.cos(float(t)) ** 2 - Om * math.sin(float(t)))
    for path in save_table(ResultTable("effective_potential_curves", curve_cols,
                                       metadata={"J": J, "grid_size": args.grid_size}), args.output, args.formats):
        print(f"wrote {path}")

    # -- convergence in the BZ grid -------------------------------------------
    conv = {"Omega_over_J": [], "grid_size": [], "theta_star": [], "e0_one_loop": [], "m_s_min_corr": []}
    for Om in args.convergence:
        for N in (32, 64, 128, 256, 512):
            integ = BrillouinZoneIntegrator(lattice, grid_size=N, shifted=True)
            th, v, _, _, _ = minimise(J, float(Om) * J, integ, lattice, n_grid=121)
            conv["Omega_over_J"].append(float(Om)); conv["grid_size"].append(N)
            conv["theta_star"].append(th); conv["e0_one_loop"].append(v); conv["m_s_min_corr"].append(math.cos(th))
            print(f"convergence Omega/J={Om:.2f} N={N:4d}: theta*={th:.7f} e0^(1)={v:.8f}")
    for path in save_table(ResultTable("effective_potential_convergence", conv, metadata={"J": J}),
                           args.output, args.formats):
        print(f"wrote {path}")

    # -- figure ------------------------------------------------------------------
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from qih.visualization.style import mark_critical_field, scientific_style

    om = np.array(cols["Omega_over_J"])
    with plt.rc_context(scientific_style()):
        fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.5))
        ax = axes[0, 0]
        cmap = plt.get_cmap("viridis")
        for i, Om in enumerate(args.curves):
            sel = np.isclose(np.array(curve_cols["Omega_over_J"]), Om)
            th = np.array(curve_cols["theta"])[sel]; v = np.array(curve_cols["V_eff"])[sel]
            ax.plot(th, v, color=cmap(i / max(len(args.curves) - 1, 1)), label=rf"$\Omega/J = {Om:g}$")
            ax.plot(th[-1], v[-1], marker="|", color=cmap(i / max(len(args.curves) - 1, 1)), markersize=10)
        ax.set_xlabel(r"$\theta$"); ax.set_ylabel(r"$V_{\rm eff}(\theta)/J$")
        ax.set_title(r"$V_{\rm eff}(\theta)$ on its real domain (tick = stability edge)")
        ax.legend(fontsize=8)

        ax = axes[0, 1]
        ax.plot(om, np.sin(cols["theta_star"]), color="C0", marker="o", markersize=3, label=r"$\sin\theta^*$ (one loop)")
        ax.plot(om, cols["s_max"], color="C3", linestyle="--", label=r"$s_{\max}(\Omega)$, stability edge")
        ax.plot(om, np.clip(om / Z, 0, 1), color="k", linestyle=":", label=r"$\sin\theta_0 = \Omega/3J$ (saddle)")
        edge = np.array(cols["on_edge"], dtype=bool)
        if edge.any():
            ax.plot(om[edge], np.sin(np.array(cols["theta_star"]))[edge], linestyle="none", marker="s", color="C3",
                    markersize=5, label="minimum on the edge")
        mark_critical_field(ax, Z, label=r"$\Omega_c^{(0)}/J$")
        ax.set_xlabel(r"$\Omega/J$"); ax.set_ylabel(r"$\sin\theta$"); ax.set_title("Corrected minimum vs. stability domain")
        ax.legend(fontsize=8)

        ax = axes[1, 0]
        ax.plot(om, np.array(cols["e_classical_saddle"]) / J, color="k", linestyle="--", label=r"$\varepsilon_{\rm cl}(\theta_0)$, saddle")
        ax.plot(om, np.array(cols["e0_gaussian_saddle"]) / J, color="0.5", linestyle=":", label=r"$e_0$, Gaussian at the saddle")
        ax.plot(om, np.array(cols["e0_one_loop"]) / J, color="C0", marker="o", markersize=3, label=r"$e_0^{(1)} = V_{\rm eff}(\theta^*)$")
        mark_critical_field(ax, Z, label=r"$\Omega_c^{(0)}/J$")
        ax.set_xlabel(r"$\Omega/J$"); ax.set_ylabel(r"$e/J$ (per site)"); ax.set_title("Energies"); ax.legend(fontsize=8)

        ax = axes[1, 1]
        ax.plot(om, cols["m_s_saddle"], color="k", linestyle="--", label=r"$m_s$, saddle (Eq. 120)")
        ax.plot(om, cols["m_s_min_corr"], color="C0", marker="o", markersize=3, label=r"$m_s^{(\rm min\,corr)} = \cos\theta^*$")
        ax.plot(om, cols["m_x_saddle"], color="k", linestyle="-.", label=r"$m_x$, saddle (Eq. 121)")
        ax.plot(om, cols["m_x_hf_saddle"], color="C1", marker="s", markersize=3, label=r"$-\partial_\Omega V_{\rm eff}|_{\theta_0}$ (one loop, Hellmann–Feynman)")
        ax.plot(om, cols["m_x_total_saddle"], color="C2", marker="^", markersize=3, label=r"$-\mathrm{d}e_0/\mathrm{d}\Omega$ along the saddle")
        mark_critical_field(ax, Z, label=r"$\Omega_c^{(0)}/J$")
        ax.set_xlabel(r"$\Omega/J$"); ax.set_ylabel("magnetization"); ax.set_title("Order parameters"); ax.legend(fontsize=8)
        fig.suptitle(r"One-loop effective potential, $h = 0$")
        fig.tight_layout()
        path = args.output / "effective_potential.png"
        fig.savefig(path); plt.close(fig)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
