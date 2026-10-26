"""Export the data tables used by Chapter 6 of the monograph (V2).

Reads the JSON result tables in ``results/`` (exact diagonalization, quantum
Monte Carlo, one-loop effective potential) and writes small CSV files to
``monografia/v2/figuras/dados/``, which the pgfplots figures of Chapter 6 read
directly.  It also prints, to stdout, the comparison tables (saddle point,
Gaussian correction, ED, QMC) with the discrepancy measures defined in
Sec. 6.1 of the monograph.

The script uses only the Python standard library on purpose: the analytic
curves above ``Omega = 3.4 J`` (the end of ``effective_potential_scan.json``)
are recomputed here with a pure-Python Brillouin-zone average on the same
shifted 128 x 128 Monkhorst-Pack grid used by ``qih``, and the agreement with
the ``qih`` values on the common range is printed as a check.

Usage (from the repository root)::

    python3 scripts/export_cap6_data.py
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "monografia" / "v2" / "figuras" / "dados"

J = 1.0
Z = 3


# ---------------------------------------------------------------------------
# one-loop energy at the saddle, pure Python
# ---------------------------------------------------------------------------


def _gamma_abs_grid(n: int = 128, shifted: bool = True) -> list[float]:
    """|gamma_k| on the shifted Monkhorst-Pack grid of the b1/b2 parallelogram."""
    sq3 = math.sqrt(3.0)
    deltas = [(0.0, 1.0), (sq3 / 2, -0.5), (-sq3 / 2, -0.5)]
    a1 = (-sq3 / 2, 1.5)
    a2 = (sq3 / 2, 1.5)
    det = a1[0] * a2[1] - a1[1] * a2[0]
    b1 = (2 * math.pi / det * a2[1], -2 * math.pi / det * a2[0])
    b2 = (-2 * math.pi / det * a1[1], 2 * math.pi / det * a1[0])
    off = 0.5 if shifted else 0.0
    out = []
    for i in range(n):
        u = (i + off) / n
        for j in range(n):
            v = (j + off) / n
            kx = u * b1[0] + v * b2[0]
            ky = u * b1[1] + v * b2[1]
            re = im = 0.0
            for dx, dy in deltas:
                ph = kx * dx + ky * dy
                re += math.cos(ph)
                im += math.sin(ph)
            out.append(math.hypot(re, im))
    return out


_GAMMA = _gamma_abs_grid()


def saddle(omega: float) -> tuple[float, float, float]:
    """(s, c, alpha) at the two-sublattice saddle in h = 0."""
    s = min(omega / (Z * J), 1.0)
    c = math.sqrt(max(0.0, 1.0 - s * s))
    alpha = Z * J * c * c + omega * s
    return s, c, alpha


def classical_energy(omega: float) -> float:
    s, c, _ = saddle(omega)
    return -0.5 * Z * J * c * c - omega * s


def zero_point_energy(omega: float) -> float:
    """(1/4) sum_lambda <omega_lambda>_BZ at the saddle, Eq. (3.e0-gaussiano)."""
    s, _, alpha = saddle(omega)
    acc = 0.0
    for g in _GAMMA:
        x = J * s * s * g / alpha
        x = min(x, 1.0)
        acc += 2.0 * alpha * (math.sqrt(1.0 + x) + math.sqrt(1.0 - x))
    return 0.25 * acc / len(_GAMMA)


def gaussian_energy(omega: float) -> float:
    return classical_energy(omega) + zero_point_energy(omega)


def mx_one_loop(omega: float, step: float = 0.005) -> float:
    """-d e_0 / d Omega by central differences (Eq. 3.mx-um-laco)."""
    return -(gaussian_energy(omega + step) - gaussian_energy(omega - step)) / (2 * step)


def mx_saddle(omega: float) -> float:
    return saddle(omega)[0]


def ms_saddle(omega: float) -> float:
    return saddle(omega)[1]


def s_max(omega: float) -> float:
    return (omega + math.sqrt(omega * omega + 8 * (Z * J) ** 2)) / (4 * Z * J)


def ms_min_corr(omega: float) -> float:
    return math.sqrt(max(0.0, 1.0 - min(s_max(omega), 1.0) ** 2))


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def load(name: str) -> dict:
    with open(RESULTS / name) as fh:
        return json.load(fh)["data"]


def write_csv(name: str, header: list[str], rows: list[list]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / name, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([f"{x:.6g}" if isinstance(x, float) else x for x in r])


def fmt(x: float, nd: int = 4) -> str:
    return f"{x:+.{nd}f}"


def weighted_fit_1_over_n(ns: list[int], ys: list[float], es: list[float]) -> tuple[float, float, float, float]:
    """Weighted least squares y = a + c / N. Returns (a, sigma_a, c, chi2)."""
    xs = [1.0 / n for n in ns]
    ws = [1.0 / e**2 for e in es]
    sw = sum(ws)
    sx = sum(w * x for w, x in zip(ws, xs))
    sy = sum(w * y for w, y in zip(ws, ys))
    sxx = sum(w * x * x for w, x in zip(ws, xs))
    sxy = sum(w * x * y for w, x, y in zip(ws, xs, ys))
    det = sw * sxx - sx * sx
    a = (sxx * sy - sx * sxy) / det
    c = (sw * sxy - sx * sy) / det
    sigma_a = math.sqrt(sxx / det)
    chi2 = sum(w * (y - a - c * x) ** 2 for w, x, y in zip(ws, xs, ys))
    return a, sigma_a, c, chi2


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    # --- check of the pure-Python one-loop energy against qih ---------------
    scan = load("effective_potential_scan.json")
    print("check: pure-Python e0 (gaussian at saddle) vs qih scan, grid 128 shifted")
    worst = 0.0
    for om, e_ref, mx_ref in zip(scan["Omega_over_J"], scan["e0_gaussian_saddle"], scan["m_x_total_saddle"]):
        e = gaussian_energy(om)
        worst = max(worst, abs(e - e_ref))
    print(f"  max |delta e0| over {len(scan['Omega_over_J'])} points: {worst:.2e}")
    for om in (1.0, 2.0, 2.9, 3.0, 3.4):
        i = min(range(len(scan["Omega_over_J"])), key=lambda k: abs(scan["Omega_over_J"][k] - om))
        print(f"  Omega={om}: e0={gaussian_energy(om):.6f} (qih {scan['e0_gaussian_saddle'][i]:.6f}),"
              f" mx1={mx_one_loop(om):.5f} (qih {scan['m_x_total_saddle'][i]:.5f})")

    # --- analytic curves on a fine grid -------------------------------------
    e_cl0 = classical_energy(0.0)
    e_g0 = gaussian_energy(0.0)
    rows = []
    om = 0.0
    while om <= 4.5 + 1e-9:
        ecl = classical_energy(om)
        eg = gaussian_energy(om)
        rows.append([round(om, 4), ecl, eg, ecl - e_cl0, eg - e_g0, ms_saddle(om), ms_min_corr(om),
                     mx_saddle(om), mx_one_loop(om) if abs(om - 3.0) > 1e-9 else float("nan")])
        om += 0.025
    write_csv("analitico.csv",
              ["Omega", "e_cl", "e0_gauss", "e_cl_shift", "e0_gauss_shift", "ms_sela", "ms_mincorr", "mx_sela", "mx_1loop"],
              rows)
    print(f"  e0_gauss(0) = {e_g0:.6f}, e_cl(0) = {e_cl0:.6f}")

    # --- exact diagonalization ----------------------------------------------
    ed = {}
    for n in (8, 12, 18, 24):
        d = load(f"ed_scan_N{n}.json")
        ed[n] = d
        e0 = d["energy_per_site"][0]
        rows = [[o, e, e - e0, ms, mx] for o, e, ms, mx in
                zip(d["Omega_over_J"], d["energy_per_site"], d["m_staggered_rms"], d["m_transverse"])]
        write_csv(f"ed_N{n}.csv", ["Omega", "e", "e_shift", "ms_rms", "mx"], rows)

    # --- quantum Monte Carlo ------------------------------------------------
    qmc = {}
    for L in (4, 6, 8, 10, 12):
        qmc[(L, 0.1)] = load(f"qmc_scan_L{L}x{L}_dt0.1.json")
    for L in (4, 6, 8):
        qmc[(L, 0.05)] = load(f"qmc_dt005/qmc_scan_L{L}x{L}_dt0.05.json")
    for L in (8, 12):
        d = qmc[(L, 0.1)]
        rows = [[o, e, ee, math.sqrt(m2), 0.5 * m2e / math.sqrt(m2), mx, mxe] for o, e, ee, m2, m2e, mx, mxe in
                zip(d["Omega_over_J"], d["energy"], d["energy_err"], d["m2_equal_time"], d["m2_equal_time_err"],
                    d["m_transverse"], d["m_transverse_err"])]
        write_csv(f"qmc_L{L}_dt01.csv", ["Omega", "e", "e_err", "ms_ti", "ms_ti_err", "mx", "mx_err"], rows)

    # Trotter extrapolation at L = 8 (two steps, dt^2 law): v0 = v05 + (v05 - v01)/3
    d1, d5 = qmc[(8, 0.1)], qmc[(8, 0.05)]
    trotter = {}
    rows = []
    for i, o in enumerate(d1["Omega_over_J"]):
        rec = {}
        for key in ("energy", "m_transverse", "m2_equal_time"):
            v1, e1 = d1[key][i], d1[key + "_err"][i]
            v5, e5 = d5[key][i], d5[key + "_err"][i]
            v0 = v5 + (v5 - v1) / 3.0
            err = math.sqrt((4.0 / 3.0 * e5) ** 2 + (e1 / 3.0) ** 2)
            rec[key] = (v0, err, v0 - v1)
        trotter[o] = rec
        rows.append([o, rec["energy"][0], rec["energy"][1], rec["m_transverse"][0], rec["m_transverse"][1],
                     math.sqrt(rec["m2_equal_time"][0]), 0.5 * rec["m2_equal_time"][1] / math.sqrt(rec["m2_equal_time"][0]),
                     rec["energy"][2], rec["m_transverse"][2], rec["m2_equal_time"][2]])
    write_csv("qmc_L8_trotter.csv",
              ["Omega", "e", "e_err", "mx", "mx_err", "ms_ti", "ms_ti_err", "shift_e", "shift_mx", "shift_m2"], rows)

    print("\nQMC L=8, Trotter-extrapolated (dt -> 0) vs ED")
    print(" Omega   e_qmc(0)        shift     ED18        ED24      | mx_qmc(0)      shift    ED18     ED24")
    for o, rec in trotter.items():
        i18 = [k for k, x in enumerate(ed[18]["Omega_over_J"]) if abs(x - o) < 1e-9]
        i24 = [k for k, x in enumerate(ed[24]["Omega_over_J"]) if abs(x - o) < 1e-9]
        e18 = f"{ed[18]['energy_per_site'][i18[0]]:.4f}" if i18 else "   --  "
        e24 = f"{ed[24]['energy_per_site'][i24[0]]:.4f}" if i24 else "   --  "
        x18 = f"{ed[18]['m_transverse'][i18[0]]:.4f}" if i18 else "  --  "
        x24 = f"{ed[24]['m_transverse'][i24[0]]:.4f}" if i24 else "  --  "
        print(f" {o:4.2f}  {rec['energy'][0]:+.4f}({rec['energy'][1]:.4f}) {rec['energy'][2]:+.4f}  {e18}  {e24}"
              f"  | {rec['m_transverse'][0]:.4f}({rec['m_transverse'][1]:.4f}) {rec['m_transverse'][2]:+.4f} {x18} {x24}")

    # --- staggered magnetization: 1/N extrapolation of <m^2>_ti, L = 6..12 ---
    print("\nQMC <m^2>_ti: fit a + c/N over L = 6, 8, 10, 12 (dt = 0.1), then Trotter shift from L = 8")
    print(" Omega   a(dt=0.1)   sigma_a    c      chi2/dof  shift(L=8)  ms_inf     sigma   ms_sela  ms_ED24/18")
    rows = []
    for i, o in enumerate(qmc[(12, 0.1)]["Omega_over_J"]):
        ns, ys, es = [], [], []
        for L in (6, 8, 10, 12):
            d = qmc[(L, 0.1)]
            ns.append(2 * L * L)
            ys.append(d["m2_equal_time"][i])
            es.append(d["m2_equal_time_err"][i])
        a, sa, c, chi2 = weighted_fit_1_over_n(ns, ys, es)
        shift, shift_err = trotter[o]["m2_equal_time"][2], trotter[o]["m2_equal_time"][1]
        m2 = a + shift
        m2_err = math.sqrt(sa**2 + shift_err**2)
        # the 1/N form only holds inside the ordered phase with a gap; the fit is
        # kept for Omega <= 2.0 J (chi2/dof below 2 and well below Omega_c = 2.13 J)
        usable = o <= 2.0 + 1e-9 and m2 > 0
        ms = math.sqrt(m2) if usable else float("nan")
        ms_err = 0.5 * m2_err / ms if usable else float("nan")
        rows.append([o, a, sa, c, chi2 / 2, shift, ms, ms_err])
        i18 = [k for k, x in enumerate(ed[18]["Omega_over_J"]) if abs(x - o) < 1e-9]
        i24 = [k for k, x in enumerate(ed[24]["Omega_over_J"]) if abs(x - o) < 1e-9]
        ref = (f"{ed[24]['m_staggered_rms'][i24[0]]:.4f}(24)" if i24 else
               f"{ed[18]['m_staggered_rms'][i18[0]]:.4f}(18)" if i18 else "   --   ")
        print(f" {o:4.2f}  {a:.5f}  {sa:.5f}  {c:+.3f}  {chi2/2:7.2f}   {shift:+.5f}   {ms:.4f}  {ms_err:.4f}   {ms_saddle(o):.4f}  {ref}")
    write_csv("qmc_ms_extrap.csv", ["Omega", "m2_fit", "m2_fit_err", "c", "chi2_dof", "shift_trotter", "ms", "ms_err"], rows)

    # --- discrepancy tables vs ED N = 24 (energy shift, mx) --------------------
    print("\nEnergy e(Omega) - e(0) and m_x: saddle, one loop, ED N=24; D = approx - ED; G = 1 - |D_1|/|D_sela|")
    print(" Omega   e_cl_sh   e0g_sh    ED24_sh   D_sela   D_1loop   G    | mx_sela  mx_1loop  ED24    D_sela   D_1loop   G")
    rows = []
    d = ed[24]
    e0_ed = d["energy_per_site"][0]
    for o, e, mx in zip(d["Omega_over_J"], d["energy_per_site"], d["m_transverse"]):
        ecl = classical_energy(o) - e_cl0
        eg = gaussian_energy(o) - e_g0
        ref = e - e0_ed
        ds, d1 = ecl - ref, eg - ref
        g = 1 - abs(d1) / abs(ds) if abs(ds) > 1e-12 else float("nan")
        xs, x1 = mx_saddle(o), (mx_one_loop(o) if abs(o - 3.0) > 1e-9 else float("nan"))
        dxs, dx1 = xs - mx, x1 - mx
        gx = 1 - abs(dx1) / abs(dxs) if abs(dxs) > 1e-12 else float("nan")
        rows.append([o, ecl, eg, ref, ds, d1, g, xs, x1, mx, dxs, dx1, gx])
        print(f" {o:5.3f}  {ecl:+.4f}  {eg:+.4f}  {ref:+.4f}  {ds:+.4f}  {d1:+.4f}  {g:+.2f} | {xs:.4f}  {x1:.4f}  {mx:.4f}  {dxs:+.4f}  {dx1:+.4f}  {gx:+.2f}")
    write_csv("diferencas_N24.csv",
              ["Omega", "e_cl_shift", "e0_gauss_shift", "ed_shift", "D_sela_e", "D_1loop_e", "G_e",
               "mx_sela", "mx_1loop", "mx_ed", "D_sela_mx", "D_1loop_mx", "G_mx"], rows)

    # same on the N = 18 grid (31 points), for the difference figure
    rows = []
    d = ed[18]
    e0_ed = d["energy_per_site"][0]
    for o, e, mx in zip(d["Omega_over_J"], d["energy_per_site"], d["m_transverse"]):
        ecl = classical_energy(o) - e_cl0
        eg = gaussian_energy(o) - e_g0
        ref = e - e0_ed
        xs, x1 = mx_saddle(o), (mx_one_loop(o) if abs(o - 3.0) > 1e-9 else float("nan"))
        rows.append([o, ecl - ref, eg - ref, xs - mx, x1 - mx])
    write_csv("diferencas_N18.csv", ["Omega", "D_sela_e", "D_1loop_e", "D_sela_mx", "D_1loop_mx"], rows)

    # discrepancies vs QMC L = 8, Trotter-extrapolated (N = 128), on the QMC grid
    print("\nSame, vs QMC L=8 (dt -> 0); e(0) of the QMC is the exact Neel value -1.5")
    print(" Omega   e_cl_sh   e0g_sh    QMC_sh    D_sela   D_1loop   G    | mx_sela  mx_1loop  QMC     D_sela   D_1loop   G")
    rows = []
    for o, rec in trotter.items():
        ecl = classical_energy(o) - e_cl0
        eg = gaussian_energy(o) - e_g0
        ref, ref_err = rec["energy"][0] + 1.5, rec["energy"][1]
        ds, d1 = ecl - ref, eg - ref
        g = 1 - abs(d1) / abs(ds)
        xs, x1 = mx_saddle(o), mx_one_loop(o)
        mx, mx_err = rec["m_transverse"][0], rec["m_transverse"][1]
        dxs, dx1 = xs - mx, x1 - mx
        gx = 1 - abs(dx1) / abs(dxs)
        rows.append([o, ecl, eg, ref, ref_err, ds, d1, g, xs, x1, mx, mx_err, dxs, dx1, gx])
        print(f" {o:5.3f}  {ecl:+.4f}  {eg:+.4f}  {ref:+.4f}  {ds:+.4f}  {d1:+.4f}  {g:+.2f} | {xs:.4f}  {x1:.4f}  {mx:.4f}  {dxs:+.4f}  {dx1:+.4f}  {gx:+.2f}")
    write_csv("diferencas_QMC.csv",
              ["Omega", "e_cl_shift", "e0_gauss_shift", "qmc_shift", "qmc_shift_err", "D_sela_e", "D_1loop_e", "G_e",
               "mx_sela", "mx_1loop", "mx_qmc", "mx_qmc_err", "D_sela_mx", "D_1loop_mx", "G_mx"], rows)

    # where does the one-loop m_x exceed the bound 1?
    o = 2.0
    while mx_one_loop(o) < 1.0:
        o += 0.005
    print(f"\none-loop m_x exceeds 1 from Omega = {o:.3f} J; m_x(3-) = {mx_one_loop(2.995):.3f}, m_x(3+) = {mx_one_loop(3.005):.3f}")

    # absolute energies at the ED N = 24 grid (for the table of Sec. 6.2)
    print("\nAbsolute energies on the N=24 grid: e_cl, e0_gauss, zero-point, ED18, ED24")
    d = ed[24]
    for o, e in zip(d["Omega_over_J"], d["energy_per_site"]):
        i18 = [k for k, x in enumerate(ed[18]["Omega_over_J"]) if abs(x - o) < 1e-9]
        e18 = f"{ed[18]['energy_per_site'][i18[0]]:+.4f}" if i18 else "   --  "
        print(f" {o:5.3f}  {classical_energy(o):+.4f}  {gaussian_energy(o):+.4f}  {zero_point_energy(o):+.4f}  {e18}  {e:+.4f}")

    print(f"\nCSV files written to {OUT}")


if __name__ == "__main__":
    main()
