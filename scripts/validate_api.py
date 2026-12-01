"""Validate the HTTP API against the result tables behind the monograph figures.

Calls a running API (default http://localhost:8000) with the same parameters
used to produce the tables in ``results/`` and reports the largest deviation
per quantity.  The API and the scripts share the framework, so agreement is
expected to round-off; the tolerance only absorbs that and the closed-form
h = 0 path used by the transverse-field scan.

    docker compose up -d api
    python3 scripts/validate_api.py [--url http://localhost:8000]

Standard library only, so it runs on the host without the scientific stack.
Exit status 0 when every check passes.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

THERMO_CASES = [  # (h/J, Omega/J) of the thermodynamic figures
    (0.0, 0.0), (0.0, 0.2), (0.0, 0.4), (0.0, 0.6), (0.0, 0.8), (0.0, 1.0),
    (0.2, 1.0), (1.4, 0.88),
]
# API field -> column of the result table (zero-point term excluded, as in the text)
THERMO_COLUMNS = {
    "m_s": "m_s_no_zero_point",
    "m": "m_no_zero_point",
    "chi_s": "chi_s_no_zero_point",
    "chi": "chi_no_zero_point",
    "u": "u_no_zero_point",
    "c_v": "c_v",
    "S": "S",
}


def post(url: str, path: str, body: dict) -> dict:
    req = urllib.request.Request(
        f"{url}/api/{path}", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def max_dev(a: list, b: list, absolute: bool = False) -> float:
    """Largest |a - b| / max(1, |b|) (or plain |a - b| with absolute=True)."""
    if len(a) != len(b):
        return math.inf
    worst = 0.0
    for x, y in zip(a, b):
        if x is None or y is None:
            if x is None and y is None:
                continue
            return math.inf
        d = abs(x - y) if absolute else abs(x - y) / max(1.0, abs(y))
        worst = max(worst, d)
    return worst


def tag(v: float) -> str:
    return f"{v:g}"


class Report:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, float, float]] = []

    def add(self, check: str, quantity: str, dev: float, tol: float) -> None:
        self.rows.append((check, quantity, dev, tol))

    def print(self) -> bool:
        ok_all = True
        print(f"{'check':<34} {'quantity':<14} {'max deviation':>14}  status")
        for check, q, dev, tol in self.rows:
            ok = dev <= tol
            ok_all &= ok
            print(f"{check:<34} {q:<14} {dev:>14.2e}  {'ok' if ok else 'FAIL'}")
        print(f"\n{sum(d <= t for *_, d, t in self.rows)}/{len(self.rows)} checks passed")
        return ok_all


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", default="http://localhost:8000")
    args = ap.parse_args(argv)
    rep = Report()

    # 1. thermodynamics on the fixed saddle point -------------------------------
    for h, om in THERMO_CASES:
        ref = load(f"thermo_curves_cspi_h{tag(h)}_d{tag(om)}.json")
        meta, data = ref["metadata"], ref["data"]
        api = post(args.url, "thermodynamics", {
            "J": 1.0, "h": h, "Omega": om, "t_min": data["T"][0], "t_max": data["T"][-1],
            "points": len(data["T"]), "grid_size": meta["integration_grid_size"],
        })
        check = f"thermo h={h:g} Ω={om:g}"
        rep.add(check, "T", max_dev(api["T"], data["T"]), 1e-12)
        for field, column in THERMO_COLUMNS.items():
            ref_col = [abs(v) for v in data[column]] if field == "m_s" else data[column]
            # values below 1e-9 are set to 0 by the API (round-off of symmetric derivatives)
            rep.add(check, field, max_dev(api[field], ref_col, absolute=True), 1e-8)

    # 2. phase diagram: instability line ----------------------------------------
    ref = load("phase_diagram_mfa.json")["data"]
    api = post(args.url, "phase-diagram", {"J": 1.0, "points": len(ref["h_c"])})
    pairs = sorted(zip(ref["Omega_c"], ref["h_c"]))
    rep.add("phase diagram", "Omega_c", max_dev(api["Omega_c"], [p[0] for p in pairs]), 1e-12)
    rep.add("phase diagram", "h_c", max_dev(api["h_c"], [p[1] for p in pairs]), 1e-12)
    rep.add("phase diagram", "max h_c", abs(api["maximum"]["h"] - 3 * math.sqrt(32 / 27)), 1e-12)

    # 3. Gaussian dispersion along Γ-K-M-Γ ---------------------------------------
    ref = load("dispersion.json")
    meta, data = ref["metadata"], ref["data"]
    api = post(args.url, "dispersion", {
        "J": meta["J"], "h": meta["h"], "Omega": meta["Omega"],
        "points_per_segment": meta["points_per_segment"],
    })
    for field in ("distance", "omega_minus", "omega_plus"):
        rep.add("dispersion h=0 Ω=1", field, max_dev(api[field], data[field]), 1e-10)

    # 4. order parameters against Omega at h = 0 ---------------------------------
    ref = load("phase_transition.json")
    meta, data = ref["metadata"], ref["data"]
    api = post(args.url, "transverse-scan", {
        "J": 1.0, "h": 0.0, "omega_max": meta["omega_max"], "points": meta["points"],
    })
    rep.add("scan h=0 (closed form vs numeric)", "Omega", max_dev(api["Omega"], data["Omega"]), 1e-12)
    # At Omega = Omega_c = zJ the saddle-point energy is flat to fourth order in
    # m_s, so the numerical root search of the reference table stops at
    # m_s ~ 1e-6 while the closed form used by the API gives 0.  That point is
    # checked with its own tolerance; every other point must agree to round-off.
    crit = [i for i, om in enumerate(data["Omega"]) if abs(om - 3.0) < 1e-9]
    keep = [i for i in range(len(data["Omega"])) if i not in crit]
    rep.add("scan h=0 (closed form vs numeric)", "m_s",
            max_dev([api["m_staggered"][i] for i in keep],
                    [abs(data["m_staggered"][i]) for i in keep], absolute=True), 1e-10)
    rep.add("scan h=0 at Omega_c = 3J", "m_s",
            max_dev([api["m_staggered"][i] for i in crit],
                    [abs(data["m_staggered"][i]) for i in crit], absolute=True), 1e-5)
    rep.add("scan h=0 (closed form vs numeric)", "m_x",
            max_dev(api["m_transverse"], data["m_transverse"], absolute=True), 1e-6)

    # 5. single saddle points against the same table -----------------------------
    for i in (0, 100, 200, 290, 400):
        om = data["Omega"][i]
        sp = post(args.url, "saddle-point", {"J": 1.0, "h": 0.0, "Omega": om})
        rep.add(f"saddle point Ω={om:.2f}", "m_s", abs(sp["m_staggered"] - abs(data["m_staggered"][i])), 1e-6)
        rep.add(f"saddle point Ω={om:.2f}", "energy", abs(sp["energy_per_site"] - data["energy"][i]), 1e-8)

    return 0 if rep.print() else 1


if __name__ == "__main__":
    sys.exit(main())
