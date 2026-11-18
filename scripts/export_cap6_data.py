"""Export the data tables used by Chapter 6 and Appendix D of the monograph (V2).

Reads the JSON result tables in ``results/`` (exact diagonalization, quantum
Monte Carlo, one-loop effective potential) and writes small CSV files to
``monografia/v2/figuras/dados/``, which the pgfplots figures of Chapter 6 read
directly, and the LaTeX tables of Appendix D (raw QMC statistics per point,
Trotter extrapolations, 1/N fits) to ``monografia/v2/tabelas/``.  It also
prints, to stdout, the comparison tables (saddle point, Gaussian correction,
ED, QMC) with the discrepancy measures defined in Sec. 6.1 of the monograph.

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
TAB = ROOT / "monografia" / "v2" / "tabelas"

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


# ---------------------------------------------------------------------------
# Appendix D: LaTeX tables
# ---------------------------------------------------------------------------


def pe(v: float, e: float) -> str:
    """value(err) with the error rounded to two significant digits, pt-BR decimal comma."""
    if not (e > 0) or math.isnan(v):
        return f"{v:.4f}".replace(".", ",").replace("-", "$-$")
    nd = max(0, -math.floor(math.log10(e)) + 1)  # two significant digits of the error
    if nd > 5:  # keep the tables narrow: one significant digit beyond five decimals
        nd -= 1
    ei = round(e * 10**nd)
    if ei >= 100:
        nd -= 1
        ei = round(e * 10**nd)
    ei = max(ei, 1)
    return f"{v:.{nd}f}({ei})".replace(".", ",").replace("-", "$-$")


def pt(x: float, nd: int = 4) -> str:
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "$-$")


def _table(caption: str, label: str, colspec: str, header: str, rows: list[str], note: str,
           size: str = "\\scriptsize", colsep: str = "4pt") -> str:
    body = " \\\\\n".join(rows)
    return (f"\\begin{{table}}[htbp]\n\\centering\n{size}\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
            f"\\setlength{{\\tabcolsep}}{{{colsep}}}\n\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header} \\\\\n\\midrule\n"
            f"{body} \\\\\n\\bottomrule\n\\end{{tabular}}\n\\\\[2pt] {{\\footnotesize {note}}}\n\\end{{table}}\n")


def write_appendix_tables() -> None:
    TAB.mkdir(parents=True, exist_ok=True)
    runs = []  # (L, dt, meta, data, file)
    for L in (4, 6, 8, 10, 12):
        f = f"qmc_scan_L{L}x{L}_dt0.1.json"
        d = json.load(open(RESULTS / f))
        runs.append((L, 0.1, d["metadata"], d["data"], f))
    for L in (4, 6, 8):
        f = f"qmc_dt005/qmc_scan_L{L}x{L}_dt0.05.json"
        d = json.load(open(RESULTS / f))
        runs.append((L, 0.05, d["metadata"], d["data"], f))
    runs.sort(key=lambda r: (r[0], -r[1]))

    # --- parameters ----------------------------------------------------------
    rows = []
    for L, dt, meta, data, f in runs:
        rows.append(f"{L} & {meta['cluster_n_sites']} & {pt(meta['beta'], 0)} & {pt(dt, 2)} & {data['n_slices'][0]} & "
                    f"{meta['n_thermalization']} & {meta['n_measurements']} & {meta['seed']}")
    tr = json.load(open(RESULTS / "qmc_trotter.json"))
    tm = tr["metadata"]
    for dt, M in zip(tr["data"]["delta_tau"], tr["data"]["n_slices"]):
        rows.append(f"$2 \\times 3$ & {tm['cluster_n_sites']} & {pt(tm['beta'], 0)} & {pt(dt, 3)} & {M} & "
                    f"{tm['n_thermalization']} & {tm['n_measurements']} & ---")
    txt = _table(
        "Execuções do Monte Carlo quântico: tamanho $L$ (aglomerado $L \\times L$ células, $N$ sítios), $\\beta J$, "
        "$\\dtau$, número de fatias $M$, varreduras de termalização e de medida e semente. "
        "As execuções $L \\times L$ cobrem 13 valores de $\\Omega/J$ de $1{,}5$ a $2{,}7$ e estão em "
        "\\texttt{results/qmc\\_scan\\_L$L$x$L$\\_dt0.1.json} e \\texttt{results/qmc\\_dt005/qmc\\_scan\\_L$L$x$L$\\_dt0.05.json}; "
        "as do aglomerado $2 \\times 3$ são em $\\Omega = 2J$ e estão em \\texttt{results/qmc\\_trotter.json}",
        "tab:qmc-parametros", "cccccccc",
        "$L$ & $N$ & $\\beta J$ & $\\dtau$ & $M$ & term. & medidas & semente", rows,
        "Fonte: elaborada pelo autor a partir dos metadados dos arquivos indicados.", size="\\footnotesize")
    (TAB / "qmc_parametros.tex").write_text(txt)

    # --- raw statistics ------------------------------------------------------
    parts = []
    for L, dt, meta, data, f in runs:
        tag = f"L{L}-dt{str(dt).replace('.', '')}"
        desc = f"$L = {L}$ ($N = {meta['cluster_n_sites']}$), $\\beta J = {pt(meta['beta'], 0)}$, $\\dtau = {pt(dt, 2)}$"
        ra, rb = [], []
        for i, o in enumerate(data["Omega_over_J"]):
            g = lambda k: (data[k][i], data[k + "_err"][i])
            ra.append(f"{pt(o, 1)} & {pe(*g('m_abs'))} & {pe(*g('m2'))} & {pe(*g('m4'))} & {pe(*g('binder'))} & "
                      f"{pe(*g('m2_equal_time'))} & {pe(*g('m4_equal_time'))} & {pe(*g('binder_equal_time'))}")
            rb.append(f"{pt(o, 1)} & {pe(*g('energy_zz'))} & {pe(*g('m_transverse'))} & {pe(*g('energy'))} & "
                      f"{pe(*g('susceptibility'))} & {pt(data['tau_int_m2'][i], 2)} & {pt(data['cluster_size_mean'][i], 1)} & "
                      f"{pt(data['wall_time_s'][i], 1)}")
        parts.append(_table(
            f"Parâmetro de ordem, {desc}: momentos da magnetização média no tempo imaginário e de tempo igual",
            f"tab:qmc-bruto-{tag}-a", "cccccccc",
            "$\\Omega/J$ & $\\ev{|m|}$ & $\\ev{m^2}$ & $\\ev{m^4}$ & $U$ & $\\ev{m^2}_{\\mathrm{ti}}$ & $\\ev{m^4}_{\\mathrm{ti}}$ & $U_{\\mathrm{ti}}$",
            ra, f"Fonte: \\texttt{{results/{f.replace('_', chr(92) + '_')}}}.", colsep="3pt"))
        parts.append(_table(
            f"Energias e diagnósticos, {desc}",
            f"tab:qmc-bruto-{tag}-b", "cccccccc",
            "$\\Omega/J$ & $e_{zz}/J$ & $\\mx$ & $e/J$ & $\\chi$ & $\\tau_{\\mathrm{int}}$ & $\\ev{n_c}$ & $t$ (s)",
            rb, f"Fonte: \\texttt{{results/{f.replace('_', chr(92) + '_')}}}.", colsep="3pt"))
    (TAB / "qmc_bruto.tex").write_text("\n".join(parts))

    # --- Trotter study 2x3 ---------------------------------------------------
    d = tr["data"]
    rows = []
    for i, dt in enumerate(d["delta_tau"]):
        g = lambda k: (d[k][i], d[k + "_err"][i])
        rows.append(f"{pt(dt, 3)} & {d['n_slices'][i]} & {pe(*g('energy'))} & {pe(*g('m2_equal_time'))} & "
                    f"{pe(*g('m4_equal_time'))} & {pe(*g('binder_equal_time'))} & {pe(*g('m_transverse'))}")
    rows.append(f"extrapolado & --- & {pe(tm['extrapolated_energy'], tm['extrapolated_energy_err'])} & "
                f"{pe(tm['extrapolated_m2_equal_time'], tm['extrapolated_m2_equal_time_err'])} & --- & --- & "
                f"{pe(tm['extrapolated_m_transverse'], tm['extrapolated_m_transverse_err'])}")
    rows.append(f"exato & --- & {pt(tm['exact_energy'])} & {pt(tm['exact_m2_equal_time'])} & --- & --- & "
                f"{pt(tm['exact_m_transverse'])}")
    txt = _table(
        f"Estudo de Trotter no aglomerado $2 \\times 3$ ($N = 12$), $\\Omega = {pt(tm['Omega'], 0)}J$, $\\beta J = {pt(tm['beta'], 0)}$, "
        f"{tm['n_thermalization']} + {tm['n_measurements']} varreduras por $\\dtau$; extrapolação ponderada $v_0 + c\\,\\dtau^2$ e traço térmico exato",
        "tab:qmc-trotter-2x3", "ccccccc",
        "$\\dtau$ & $M$ & $e/J$ & $\\ev{m^2}_{\\mathrm{ti}}$ & $\\ev{m^4}_{\\mathrm{ti}}$ & $U_{\\mathrm{ti}}$ & $\\mx$",
        rows, "Fonte: \\texttt{results/qmc\\_trotter.json}.", size="\\footnotesize")
    (TAB / "qmc_trotter_2x3.tex").write_text(txt)

    # --- Trotter extrapolation at L = 8 --------------------------------------
    d1 = json.load(open(RESULTS / "qmc_scan_L8x8_dt0.1.json"))["data"]
    d5 = json.load(open(RESULTS / "qmc_dt005/qmc_scan_L8x8_dt0.05.json"))["data"]
    rows_a, rows_b = [], []
    for i, o in enumerate(d1["Omega_over_J"]):
        cells, shifts = [pt(o, 1)], []
        for key in ("energy", "m_transverse", "m2_equal_time"):
            v1, e1 = d1[key][i], d1[key + "_err"][i]
            v5, e5 = d5[key][i], d5[key + "_err"][i]
            v0 = v5 + (v5 - v1) / 3.0
            e0 = math.sqrt((4.0 / 3.0 * e5) ** 2 + (e1 / 3.0) ** 2)
            cells += [pe(v1, e1), pe(v5, e5), pe(v0, e0)]
            shifts.append(pt(v0 - v1, 4))
        rows_a.append(" & ".join(cells[:7]))
        rows_b.append(" & ".join([cells[0]] + cells[7:10] + shifts))
    note = "Fonte: elaborada pelo autor; \\texttt{monografia/v2/figuras/dados/qmc\\_L8\\_trotter.csv}."
    txt = _table(
        "Extrapolação em $\\dtau$ no tamanho $L = 8$ ($N = 128$, $\\beta J = 16$), energia e magnetização transversa: valores com "
        "$\\dtau = 0{,}1$ e $0{,}05$ e extrapolação a dois pontos $X(0) = X(0{,}05) + \\tfrac13[X(0{,}05) - X(0{,}1)]$",
        "tab:qmc-trotter-L8", "c|ccc|ccc",
        " & \\multicolumn{3}{c|}{$e/J$} & \\multicolumn{3}{c}{$\\mx$} \\\\\n"
        "$\\Omega/J$ & $0{,}1$ & $0{,}05$ & $\\dtau \\to 0$ & $0{,}1$ & $0{,}05$ & $\\dtau \\to 0$",
        rows_a, note, colsep="3pt")
    txt += _table(
        "Extrapolação em $\\dtau$ no tamanho $L = 8$, momento de tempo igual, e deslocamentos de Trotter "
        "$X(0) - X(0{,}1)$ das três grandezas",
        "tab:qmc-trotter-L8-b", "c|ccc|ccc",
        " & \\multicolumn{3}{c|}{$\\ev{m^2}_{\\mathrm{ti}}$} & \\multicolumn{3}{c}{$X(0) - X(0{,}1)$} \\\\\n"
        "$\\Omega/J$ & $0{,}1$ & $0{,}05$ & $\\dtau \\to 0$ & $e/J$ & $\\mx$ & $\\ev{m^2}_{\\mathrm{ti}}$",
        rows_b, note, colsep="3pt")
    (TAB / "qmc_trotter_L8.tex").write_text(txt)

    # --- 1/N fit of <m^2>_ti ---------------------------------------------------
    rows = []
    with open(OUT / "qmc_ms_extrap.csv") as fh:
        for r in csv.DictReader(fh):
            ms = "---" if r["ms"] == "nan" else pe(float(r["ms"]), float(r["ms_err"]))
            rows.append(f"{pt(float(r['Omega']), 1)} & {pe(float(r['m2_fit']), float(r['m2_fit_err']))} & "
                        f"{pt(float(r['c']), 2)} & {pt(float(r['chi2_dof']), 2)} & {pt(float(r['shift_trotter']), 4)} & {ms}")
    txt = _table(
        "Ajuste ponderado $\\ev{m^2}_{\\mathrm{ti}}(L) = a + c/N$ aos tamanhos $L = 6$, $8$, $10$ e $12$ ($\\dtau = 0{,}1$), "
        "deslocamento de Trotter $\\delta = \\ev{m^2}_{\\mathrm{ti}}(\\dtau \\to 0) - \\ev{m^2}_{\\mathrm{ti}}(0{,}1)$ medido em $L = 8$ "
        "e magnetização \\emph{staggered} $\\ms = \\sqrt{a + \\delta}$, apresentada na fase ordenada ($\\Omega \\le 2J$), onde o ajuste é aceitável e $a > 0$",
        "tab:qmc-ms-ajuste", "cccccc",
        "$\\Omega/J$ & $a$ & $c$ & $\\chi^2/\\text{g.l.}$ & $\\delta$ & $\\ms$",
        rows, "Fonte: elaborada pelo autor; \\texttt{monografia/v2/figuras/dados/qmc\\_ms\\_extrap.csv}.", size="\\footnotesize")
    (TAB / "qmc_ms_ajuste.tex").write_text(txt)
    print(f"Appendix D tables written to {TAB}")


if __name__ == "__main__":
    main()
    write_appendix_tables()
