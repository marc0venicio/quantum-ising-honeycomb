#!/usr/bin/env python3
"""Every figure of the monograph, in Portuguese and at its printed size.

Nothing is recomputed except two closed forms, the instability line and the gap:
the other curves are read from the tables that ``plot_phase_transition.py``,
``plot_dispersion.py`` and ``plot_effective_potential.py`` wrote to ``results/``.  The figures
have no title of their own (ABNT NBR 14724: the title goes above the figure, in
the text), use the decimal comma and, with ``--font-dir``, the text font of the
monograph.

Example
-------
::

    python scripts/plot_monograph.py --results results --output results/monografia --font-dir fontes
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from plot_lattice import lattice_figure, zone_figure  # noqa: E402
from qih.lattice import HoneycombLattice  # noqa: E402
from qih.saddle_point import instability_line  # noqa: E402
from qih.spin_wave import excitation_gap  # noqa: E402

COMMA = FuncFormatter(lambda x, _: f"{x:.10g}".replace(".", ",").replace("-", "\N{MINUS SIGN}"))


def style(font_dir: Path | None) -> dict:
    family = "STIXGeneral"
    if font_dir is not None:
        for path in sorted(font_dir.glob("times*.ttf")):
            font_manager.fontManager.addfont(str(path))
        family = "Times New Roman"
        font_manager.findfont(family, fallback_to_default=False)
    return {
        "font.family": family, "mathtext.fontset": "stix", "pdf.fonttype": 42,
        "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 10, "legend.fontsize": 9,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.frameon": False,
        "axes.grid": True, "grid.alpha": 0.25, "lines.linewidth": 1.5, "savefig.dpi": 200,
    }


def read(results: Path, name: str) -> dict[str, np.ndarray]:
    with (results / f"{name}.csv").open() as handle:
        rows = list(csv.DictReader(line for line in handle if not line.startswith("#")))
    special = {"true": 1.0, "false": 0.0, "": math.nan}
    convert = lambda v: special[v.lower()] if v.lower() in special else float(v)  # noqa: E731
    out = {}
    for key in rows[0]:
        try:
            out[key] = np.array([convert(row[key]) for row in rows])
        except ValueError:
            continue
    return out


def commas(*axes, x=True, y=True):
    for ax in axes:
        if x:
            ax.xaxis.set_major_formatter(COMMA)
        if y:
            ax.yaxis.set_major_formatter(COMMA)


def phase_diagram(_results):
    line = instability_line(J=1.0, z=3, points=2001)
    h, om = np.asarray(line.h_c), np.asarray(line.Omega_c)
    s2 = 1.0 / 3.0  # maximum of h_c = 3J sqrt(1 - s^2)(1 + s^2)
    h_max, om_max = 3.0 * math.sqrt(1.0 - s2) * (1.0 + s2), 3.0 * s2**1.5
    assert abs(h_max - h.max()) < 1e-5
    fig, ax = plt.subplots(figsize=(4.9, 3.9), layout="constrained")
    ax.fill_betweenx(om, 0.0, h, color="tab:red", alpha=0.10, linewidth=0)
    ax.plot(h, om, color="tab:red", linewidth=2.0)
    ax.plot(h_max, om_max, "o", color="tab:red", markersize=4)
    label = f"$h_c^{{\\max}} = {h_max:.3f}J$\nem $\\Omega = {om_max:.3f}J$".replace(".", "{,}")
    ax.annotate(label, xy=(h_max, om_max), xytext=(1.95, 0.95),
                arrowprops={"arrowstyle": "-", "color": "0.4", "linewidth": 0.8})
    ax.text(0.08, 3.1, r"$\Omega_c = 3J$", color="tab:red")
    ax.text(2.4, 0.1, r"$h_c = 3J$", color="tab:red")
    ax.text(0.95, 1.5, "AF\n(Néel inclinado)", ha="center", fontsize=11, color="tab:red")
    ax.text(2.7, 2.6, "P\n(uniforme)", ha="center", fontsize=11)
    ax.set(xlabel=r"campo longitudinal $h/J$", ylabel=r"campo transverso $\Omega/J$", xlim=(0, 3.6), ylim=(0, 3.5))
    commas(ax)
    return fig


def bands(results):
    d = read(results, "dispersion")
    meta = json.loads((results / "dispersion.json").read_text())["metadata"]
    assert (meta["J"], meta["h"], meta["Omega"]) == (1.0, 0.0, 1.0)
    fig, ax = plt.subplots(figsize=(5.2, 3.5), layout="constrained")
    ax.plot(d["distance"], d["omega_plus"], color="tab:red", label=r"$\omega_+(\mathbf{k})$")
    ax.plot(d["distance"], d["omega_minus"], color="tab:blue", linestyle="--", label=r"$\omega_-(\mathbf{k})$")
    ax.set_xticks(meta["tick_positions"], [r"$\Gamma$", "$K$", "$M$", r"$\Gamma$"])
    ax.set(xlim=(d["distance"][0], d["distance"][-1]), ylim=(0, 7), ylabel=r"$\omega/J$",
           xlabel=r"caminho na zona de Brillouin")
    ax.legend(loc="lower left")
    commas(ax, x=False)
    return fig


def gap(_results):
    om = np.linspace(0.0, 4.5, 901)
    values = np.array([excitation_gap(J=1.0, Omega=float(x)) for x in om])
    fig, ax = plt.subplots(figsize=(5.2, 3.2), layout="constrained")
    ax.axvspan(0.0, 3.0, color="tab:red", alpha=0.10, linewidth=0)
    ax.plot(om, values, color="tab:red", linewidth=2.0)
    ax.axvline(3.0, color="0.35", linestyle="--", linewidth=1.0)
    ax.text(1.3, 1.3, "AF\n(Néel inclinado)", ha="center", color="tab:red")
    ax.text(3.95, 1.3, "P\n(polarizada)", ha="center")
    ax.annotate("", xy=(0.4, 6.75), xytext=(4.1, 6.75), arrowprops={"arrowstyle": "->", "color": "0.3"})
    ax.text(1.65, 6.9, "sentido da varredura no recozimento", ha="center", va="bottom", fontsize=9, color="0.25")
    ax.set(xlabel=r"campo transverso $\Omega/J$", ylabel=r"gap $\Delta/J$", xlim=(0, 4.5), ylim=(0, 7.6))
    commas(ax)
    return fig


def effective_potential(results):
    d, c = read(results, "effective_potential_scan"), read(results, "effective_potential_curves")
    om = d["Omega_over_J"]
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 5.9), layout="constrained")
    ax = axes[0, 0]
    values = np.unique(c["Omega_over_J"])
    for value, color in zip(values, plt.cm.viridis(np.linspace(0, 0.92, len(values)))):
        sel = c["Omega_over_J"] == value
        ax.plot(c["theta"][sel], c["V_eff"][sel], color=color, label=f"{value:g}".replace(".", ","))
        ax.plot(c["theta"][sel][-1], c["V_eff"][sel][-1], marker="|", color=color, markersize=9)
    ax.legend(title=r"$\Omega/J$", fontsize=8, title_fontsize=9, labelspacing=0.2, handlelength=1.4)
    ax.set(xlabel=r"$\theta$", ylabel=r"$V_{\mathrm{eff}}(\theta)/J$", title="(a)")

    ax = axes[0, 1]
    edge = d["on_edge"] == 1.0
    ax.plot(om, np.sin(d["theta_star"]), color="C0", marker="o", markersize=2.5, label=r"$\sin\theta^*$, um laço")
    ax.plot(om, d["s_max"], color="C3", linestyle="--", label=r"$s_{\max}(\Omega)$")
    ax.plot(om, np.clip(om / 3, 0, 1), color="k", linestyle=":", label=r"$\sin\theta_0$, sela")
    ax.plot(om[edge], np.sin(d["theta_star"])[edge], linestyle="none", marker="s", color="C3", markersize=3.5,
            label="no limite")
    ax.set(xlabel=r"$\Omega/J$", ylabel=r"$\sin\theta$", title="(b)", ylim=(-0.05, 1.12))
    ax.legend(loc="lower right", fontsize=8, bbox_to_anchor=(0.86, 0.0), labelspacing=0.3)

    ax = axes[1, 0]
    ax.plot(om, d["e_classical_saddle"], color="k", linestyle="--", label=r"$\varepsilon_{\mathrm{cl}}(\theta_0)$, sela")
    ax.plot(om, d["e0_gaussian_saddle"], color="0.45", linestyle=":", label=r"$e_0$, gaussiana na sela")
    ax.plot(om, d["e0_one_loop"], color="C0", marker="o", markersize=2.5, label=r"$e_0^{(1)} = V_{\mathrm{eff}}(\theta^*)$")
    ax.set(xlabel=r"$\Omega/J$", ylabel=r"energia por sítio, $e/J$", title="(c)", ylim=(-5.0, 1.8))
    ax.legend(loc="lower left", fontsize=8, labelspacing=0.3)

    ax = axes[1, 1]
    ax.plot(om, d["m_s_saddle"], color="k", linestyle="--", label=r"$m_s$, sela")
    ax.plot(om, d["m_s_min_corr"], color="C0", marker="o", markersize=2.5, label=r"$\cos\theta^*$")
    ax.plot(om, d["m_x_saddle"], color="k", linestyle="-.", label=r"$m_x$, sela")
    ax.plot(om, d["m_x_hf_saddle"], color="C1", marker="s", markersize=2.5,
            label=r"$-\partial_\Omega V_{\mathrm{eff}}|_{\theta_0}$")
    ax.plot(om, d["m_x_total_saddle"], color="C2", marker="^", markersize=2.5, label=r"$-\mathrm{d}e_0/\mathrm{d}\Omega$")
    ax.set(xlabel=r"$\Omega/J$", ylabel="magnetização", title="(d)", ylim=(-0.25, 2.3))
    ax.legend(loc="upper left", fontsize=8, ncol=2, labelspacing=0.3, columnspacing=1.0)
    for ax in (axes[0, 1], axes[1, 0], axes[1, 1]):
        ax.axvline(3.0, color="0.35", linestyle="--", linewidth=0.9, zorder=0)
    commas(*axes.flat)
    return fig


def saddle_error(results):
    d = read(results, "phase_transition")
    om, exact, numeric = d["Omega_over_J"], d["m_staggered_analytic"], d["m_staggered"]
    error = np.maximum(np.abs(numeric - exact), 1e-17)
    print("erro m_s: max", error.max(), "em Omega/J =", om[error.argmax()], "| nulos:", int((numeric == exact).sum()))
    fig, ax = plt.subplots(figsize=(5.2, 3.3), layout="constrained")
    ax.semilogy(om, error, color="tab:blue", linewidth=1.0)
    ax.axhline(1e-7, color="k", linestyle="--", linewidth=1.0)
    ax.text(0.1, 1.8e-7, "tolerância do teste, $10^{-7}$")
    ax.axvline(3.0, color="0.35", linestyle=":", linewidth=1.2)
    ax.text(3.06, 1e-9, r"$\Omega_c^{(0)}$", color="0.25")
    ax.set(xlabel=r"$\Omega/J$", ylabel=r"$|m_s^{\mathrm{num}} - m_s^{\mathrm{an}}|$", xlim=(0, 4.5), ylim=(3e-18, 1e-5))
    commas(ax, y=False)
    return fig


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/monografia"))
    parser.add_argument("--font-dir", type=Path, help="folder with the times*.ttf files (default: STIX)")
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    lattice = HoneycombLattice()
    figures = {
        "rede_honeycomb": lambda _: lattice_figure(lattice, figsize=(6.3, 3.5), scale=0.62),
        "zona_brillouin": lambda _: zone_figure(lattice, figsize=(3.6, 3.4), scale=0.75),
        "diagrama_fases": phase_diagram,
        "dispersao": bands,
        "gap": gap,
        "potencial_efetivo": effective_potential,
        "erro_sela": saddle_error,
    }
    with plt.rc_context(style(args.font_dir)):
        for name, make in figures.items():
            fig = make(args.results)
            for suffix in ("pdf", "png"):
                fig.savefig(args.output / f"{name}.{suffix}")
            plt.close(fig)
            print(args.output / f"{name}.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
