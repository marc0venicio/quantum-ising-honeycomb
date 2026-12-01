"""End-to-end tests of the HTTP API against closed-form results of the theory."""

from __future__ import annotations

import math

import pytest
from fastapi.testclient import TestClient

from app.main import app
from qih.spin_wave.dispersion import band_touching_energy

client = TestClient(app)


def post(path: str, **body):
    r = client.post(path, json=body)
    assert r.status_code == 200, r.text
    return r.json()


def test_health_and_info():
    assert client.get("/api/health").json()["status"] == "ok"
    info = client.get("/api/info").json()
    assert info["z"] == 3
    assert "/api/thermodynamics" in info["endpoints"]


@pytest.mark.parametrize("Omega", [0.0, 1.0, 2.5])
def test_saddle_point_h0_closed_form(Omega):
    d = post("/api/saddle-point", J=1.0, h=0.0, Omega=Omega)
    assert d["phase"] == "neel"
    assert d["m_staggered"] == pytest.approx(math.sqrt(1 - (Omega / 3) ** 2), abs=1e-8)
    assert d["gap"] == pytest.approx(2 * math.sqrt(9 - Omega**2), rel=1e-6)
    assert d["stable"] and d["converged"]


def test_saddle_point_paramagnetic():
    d = post("/api/saddle-point", J=1.0, h=0.0, Omega=4.0)
    assert d["phase"] == "paramagnetic"
    assert d["m_staggered"] < 1e-6


def test_phase_diagram_line():
    d = post("/api/phase-diagram", J=1.0, points=801)
    assert d["omega_critical_h0"] == pytest.approx(3.0)
    assert d["maximum"]["h"] == pytest.approx(3 * math.sqrt(32 / 27), rel=1e-4)
    assert d["maximum"]["Omega"] == pytest.approx(1 / math.sqrt(3), rel=1e-2)
    assert len(d["h_c"]) == len(d["Omega_c"]) == 801


def test_transverse_scan_h0_closed_form():
    d = post("/api/transverse-scan", J=1.0, h=0.0, points=61)
    assert len(d["Omega"]) == 61
    for om, ms in zip(d["Omega"], d["m_staggered"]):
        assert ms == pytest.approx(math.sqrt(max(0.0, 1 - (om / 3) ** 2)), abs=1e-9)


def test_transverse_scan_numeric_matches_point_solver():
    d = post("/api/transverse-scan", J=1.0, h=1.0, points=11, omega_max=3.0)
    for om, ms in zip(d["Omega"][::5], d["m_staggered"][::5]):
        assert ms == pytest.approx(post("/api/saddle-point", h=1.0, Omega=om)["m_staggered"], abs=1e-6)


def test_dispersion_dirac_touching():
    d = post("/api/dispersion", J=1.0, h=0.0, Omega=1.0, points_per_segment=40)
    assert d["labels"] == ["Γ", "K", "M", "Γ"]
    k = d["high_symmetry"]["K"]
    assert k["omega_minus"] == pytest.approx(k["omega_plus"], rel=1e-8)
    assert k["omega_minus"] == pytest.approx(band_touching_energy(1.0), rel=1e-8)
    assert d["gap"] == pytest.approx(2 * math.sqrt(8), rel=1e-6)


def test_thermodynamics_fixed_saddle():
    d = post("/api/thermodynamics", J=1.0, h=0.0, Omega=1.0,
             t_min=0.05, t_max=3.0, points=20, grid_size=48)
    assert len(d["T"]) == 20
    assert d["m_s"][0] == pytest.approx(math.sqrt(1 - 1 / 9), abs=1e-4)
    assert all(c is not None and c >= -1e-9 for c in d["c_v"])


@pytest.mark.parametrize(
    "path, body",
    [
        ("/api/saddle-point", {"J": 0.0}),
        ("/api/saddle-point", {"Omega": -1.0}),
        ("/api/thermodynamics", {"t_min": 2.0, "t_max": 1.0}),
        ("/api/thermodynamics", {"points": 10_000}),
    ],
)
def test_validation(path, body):
    assert client.post(path, json=body).status_code == 422


def test_origin_secret_header(monkeypatch):
    import app.main as main
    monkeypatch.setattr(main, "_ORIGIN_SECRET", "s3cret")
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/info").status_code == 403
    assert client.get("/api/info", headers={"x-origin-verify": "s3cret"}).status_code == 200
