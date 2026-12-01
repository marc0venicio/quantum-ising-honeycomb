"""Quantum Monte Carlo (``qih.monte_carlo``).

Checks the Suzuki–Trotter couplings, the Wolff kernel against exactly solvable
limits (single spin, Ising ring, classical honeycomb Ising at ``M = 1``), the
error analysis, and the full simulation against the exact thermal expectation
values of the model Hamiltonian on small clusters, after extrapolating ``delta_tau -> 0``.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qih.cli import main as cli_main
from qih.io.results import ResultTable, save_table
from qih.monte_carlo import (
    HoneycombCluster,
    binder_crossing,
    binning_analysis,
    exact_thermal_reference,
    extrapolate_trotter,
    jackknife,
    load_qmc_scan,
    run_qmc,
    scan_transverse_field_qmc,
    space_neighbor_table,
    temporal_coupling,
    trotter_couplings,
)
from qih.monte_carlo.kernels import simulate

NO_SPACE = np.zeros((1, 0), dtype=np.int64)
NO_BONDS = np.zeros((0, 2), dtype=np.int64)


# ---------------------------------------------------------------------------
# Trotter couplings
# ---------------------------------------------------------------------------


def test_temporal_coupling_identity():
    for x in (0.05, 0.3, 1.0):
        K = temporal_coupling(1.0, x)
        assert math.tanh(K) == pytest.approx(math.exp(-2.0 * x), rel=1e-12)
    assert temporal_coupling(0.1, 0.0) == math.inf


def test_trotter_couplings_fields_and_probabilities():
    c = trotter_couplings(1.0, 2.0, 10.0, delta_tau=0.1)
    assert c.n_slices == 100 and c.delta_tau == pytest.approx(0.1)
    assert c.K_space == pytest.approx(0.1)
    assert c.p_space == pytest.approx(1.0 - math.exp(-0.2))
    assert c.p_time == pytest.approx(1.0 - math.exp(-2.0 * c.K_time))
    assert 0.0 < c.p_space < 1.0 and 0.0 < c.p_time < 1.0
    zero = trotter_couplings(1.0, 0.0, 10.0, n_slices=5)
    assert zero.p_time == 1.0 and math.isinf(zero.K_time)
    with pytest.raises(ValueError):
        trotter_couplings(1.0, 1.0, 10.0)
    with pytest.raises(ValueError):
        trotter_couplings(1.0, 1.0, 10.0, delta_tau=0.1, n_slices=3)
    with pytest.raises(ValueError):
        trotter_couplings(-1.0, 1.0, 10.0, n_slices=3)


# ---------------------------------------------------------------------------
# Kernel against exactly solvable limits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_slices", [3, 8])
def test_single_spin_is_exact_for_every_trotter_number(n_slices):
    """``H = -Omega sigma^x``: the Trotter product is exact, ``<sigma^x> = tanh(beta Omega)``."""
    beta, Omega = 1.0, 1.0
    c = trotter_couplings(1.0, Omega, beta, n_slices=n_slices)
    spins = np.ones(n_slices, dtype=np.int8)
    samples, *_ = simulate(spins, NO_SPACE, NO_BONDS, 1, n_slices, 0.0, c.p_time, 500, 40000, 5)
    m_x = c.transverse_offset - c.transverse_slope * samples[:, 4] / n_slices
    res = binning_analysis(m_x)
    assert abs(res.mean - math.tanh(beta * Omega)) < 4.0 * res.error + 1e-3


def test_wolff_ring_reproduces_the_transfer_matrix():
    """Periodic Ising ring of ``M`` spins: ``<s s'> = (t + t^(M-1)) / (1 + t^M)``, ``t = tanh K``."""
    M, K = 8, 1.04
    p = -math.expm1(-2.0 * K)
    spins = np.ones(M, dtype=np.int8)
    samples, flipped, clusters, per_sweep = simulate(spins, NO_SPACE, NO_BONDS, 1, M, 0.0, p, 500, 40000, 2)
    corr = binning_analysis(samples[:, 4] / M)
    t = math.tanh(K)
    exact = (t + t ** (M - 1)) / (1.0 + t**M)
    assert abs(corr.mean - exact) < 4.0 * corr.error + 1e-3
    assert per_sweep >= 1 and flipped / clusters > 1.0


@pytest.mark.parametrize("beta", [0.4, 0.9])
def test_classical_limit_matches_the_exact_honeycomb_ising_cluster(beta):
    """``M = 1`` is the classical honeycomb Ising model at ``K = beta J``: compare with the
    exact thermal trace of the model Hamiltonian at ``Omega = 0`` on the same 2x2 cluster."""
    cluster = HoneycombCluster(2, 2)
    ref = exact_thermal_reference(cluster, J=1.0, Omega=0.0, beta=beta)
    res = run_qmc(cluster, J=1.0, Omega=0.0, beta=beta, n_slices=1, n_thermalization=500,
                  n_measurements=20000, seed=3)
    for key, exact in (("m2_equal_time", ref.m2_equal_time), ("m4_equal_time", ref.m4_equal_time),
                       ("energy_zz", ref.energy_zz)):
        value, err = res[key]
        assert abs(value - exact) < 4.0 * err + 1e-3, (key, value, err, exact)


def test_classical_binder_cumulants_cross_near_the_honeycomb_critical_point():
    """``T_c = 2 / ln(2 + sqrt 3) ~ 1.519 J``: ``U_6 > U_4`` below and ``U_6 < U_4`` above."""
    kwargs = dict(J=1.0, Omega=0.0, n_slices=1, n_thermalization=500, n_measurements=4000, seed=9)
    small, large = HoneycombCluster(4, 4), HoneycombCluster(6, 6)
    below = [run_qmc(c, beta=1.0 / 1.25, **kwargs)["binder"] for c in (small, large)]
    above = [run_qmc(c, beta=1.0 / 1.85, **kwargs)["binder"] for c in (small, large)]
    sigma_below = math.hypot(below[0][1], below[1][1])
    sigma_above = math.hypot(above[0][1], above[1][1])
    assert below[1][0] - below[0][0] > -2.0 * sigma_below
    assert above[1][0] - above[0][0] < -3.0 * sigma_above


# ---------------------------------------------------------------------------
# Full simulation against exact thermal values of the model Hamiltonian
# ---------------------------------------------------------------------------


def test_omega_zero_is_the_frozen_neel_state():
    res = run_qmc(HoneycombCluster(2, 3), J=1.0, Omega=0.0, beta=5.0, delta_tau=0.1,
                  n_thermalization=50, n_measurements=200, seed=1)
    assert res.values["m2_equal_time"] == pytest.approx(1.0)
    assert res.values["m_transverse"] == 0.0
    assert res.values["energy"] == pytest.approx(-1.5)
    assert res.values["binder"] == pytest.approx(2.0 / 3.0)


@pytest.mark.parametrize("Omega", [1.0, 2.5])
def test_trotter_extrapolation_recovers_the_exact_thermal_values(Omega):
    """Runs at three ``delta_tau`` extrapolate (``v0 + c delta_tau^2``) onto the dense-ED
    thermal expectation values at the same ``beta`` (which include the Néel doublet)."""
    cluster = HoneycombCluster(2, 2)
    beta = 6.0
    ref = exact_thermal_reference(cluster, J=1.0, Omega=Omega, beta=beta)
    results = [run_qmc(cluster, J=1.0, Omega=Omega, beta=beta, delta_tau=dt, n_thermalization=300,
                       n_measurements=10000, seed=20 + k) for k, dt in enumerate((0.1, 0.05, 0.025))]
    dts = [r.delta_tau for r in results]
    for key, exact in (("energy", ref.energy_per_site), ("m2_equal_time", ref.m2_equal_time),
                       ("m_transverse", ref.m_transverse)):
        v0, e0, _ = extrapolate_trotter(dts, [r.values[key] for r in results], [r.errors[key] for r in results])
        assert abs(v0 - exact) < 4.0 * e0 + 2e-3, (key, v0, e0, exact)
        finest = results[-1]
        assert abs(finest.values[key] - exact) < 0.01, (key, finest.values[key], exact)
    # the Trotter error must shrink monotonically with delta_tau for <m_s^2>
    deviations = [abs(r.values["m2_equal_time"] - ref.m2_equal_time) for r in results]
    assert deviations[0] > deviations[-1]


def test_equal_time_binder_agrees_with_exact_reference():
    cluster = HoneycombCluster(2, 2)
    ref = exact_thermal_reference(cluster, J=1.0, Omega=2.0, beta=6.0)
    res = run_qmc(cluster, J=1.0, Omega=2.0, beta=6.0, delta_tau=0.025, n_thermalization=300,
                  n_measurements=10000, seed=4)
    value, err = res["binder_equal_time"]
    assert abs(value - ref.binder_equal_time) < 4.0 * err + 5e-3


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def test_binning_analysis_white_noise_and_ar1():
    rng = np.random.default_rng(0)
    white = rng.normal(size=20000)
    res = binning_analysis(white)
    assert res.tau_int == pytest.approx(0.5, abs=0.2)
    assert res.error == pytest.approx(res.naive_error, rel=0.4)
    rho = 0.9
    ar = np.empty(200000)
    ar[0] = 0.0
    noise = rng.normal(size=ar.size)
    for k in range(1, ar.size):
        ar[k] = rho * ar[k - 1] + noise[k]
    res = binning_analysis(ar)
    expected_tau = (1.0 + rho) / (2.0 * (1.0 - rho))  # 9.5
    assert 0.6 * expected_tau < res.tau_int < 1.4 * expected_tau
    assert res.error > 2.0 * res.naive_error


def test_jackknife_of_a_linear_function_equals_the_binned_error():
    rng = np.random.default_rng(1)
    x = rng.normal(size=4096)
    value, err = jackknife(lambda a: 2.0 * a + 1.0, [x], bin_size=16)
    bins = x.reshape(-1, 16).mean(axis=1)
    assert value == pytest.approx(2.0 * x.mean() + 1.0)
    assert err == pytest.approx(2.0 * bins.std(ddof=1) / math.sqrt(bins.size), rel=1e-6)


def test_binder_crossing_on_synthetic_curves():
    omega = np.linspace(1.0, 3.0, 11)
    u_small = 0.6 - 0.5 * (omega - 2.0)
    u_large = 0.6 - 0.8 * (omega - 2.0)
    value, err = binder_crossing(omega, u_small, omega, u_large)
    assert value == pytest.approx(2.0)
    assert math.isnan(err)
    value, err = binder_crossing(omega, u_small, omega, u_large, err_small=np.full(11, 1e-3),
                                 err_large=np.full(11, 1e-3))
    assert value == pytest.approx(2.0) and 0.0 < err < 0.05
    assert math.isnan(binder_crossing(omega, u_small, omega, u_small + 0.1)[0])


def test_extrapolate_trotter_recovers_a_quadratic():
    dts = np.array([0.2, 0.1, 0.05, 0.025])
    values = -1.7 + 0.8 * dts**2
    v0, e0, slope = extrapolate_trotter(dts, values, np.full(4, 1e-4))
    assert v0 == pytest.approx(-1.7, abs=1e-9) and slope == pytest.approx(0.8, abs=1e-6) and e0 < 1e-3
    with pytest.raises(ValueError):
        extrapolate_trotter([0.1], [1.0])


# ---------------------------------------------------------------------------
# Scans, tables, CLI
# ---------------------------------------------------------------------------


def test_space_neighbor_table_is_symmetric_and_three_fold():
    cluster = HoneycombCluster(3, 4)
    table = space_neighbor_table(cluster)
    assert table.shape == (cluster.n_sites, 3)
    for i in range(cluster.n_sites):
        for j in table[i]:
            assert i in table[j]
            assert (i + j) % 2 == 1  # bipartite: A <-> B only


def test_scan_table_roundtrip(tmp_path):
    cluster = HoneycombCluster(2, 2)
    scan = scan_transverse_field_qmc(cluster, J=1.0, omega_values=[1.0, 2.0, 3.0], beta=4.0,
                                     delta_tau=0.1, n_thermalization=50, n_measurements=400, seed=1)
    assert scan.Omega.shape == (3,) and scan.n_slices.tolist() == [40, 40, 40]
    assert np.all(np.diff(scan.values["m2_equal_time"]) < 0.0)
    table = ResultTable("qmc_scan_L2x2_dt0.1", scan.columns(), metadata={"J": 1.0, **scan.metadata})
    (path,) = save_table(table, tmp_path, ["json"])
    loaded = load_qmc_scan(path)
    assert loaded.cluster == cluster and loaded.beta == 4.0
    np.testing.assert_allclose(loaded.values["binder"], scan.values["binder"])
    np.testing.assert_allclose(loaded.errors["energy"], scan.errors["energy"])
    np.testing.assert_allclose(loaded.m_staggered_rms, scan.m_staggered_rms)


def test_scan_with_workers_matches_serial_run():
    cluster = HoneycombCluster(2, 2)
    kw = dict(J=1.0, omega_values=[1.5, 2.5], beta=4.0, delta_tau=0.1, n_thermalization=50,
              n_measurements=300, seed=7)
    serial = scan_transverse_field_qmc(cluster, workers=1, **kw)
    parallel = scan_transverse_field_qmc(cluster, workers=2, **kw)
    np.testing.assert_allclose(parallel.values["m2"], serial.values["m2"])


def test_cli_qmc_single_point_and_sweep(tmp_path, capsys):
    assert cli_main(["qmc", "--cluster", "2x2", "--Omega", "1.5", "--beta", "3", "--delta-tau", "0.1",
                     "--thermalization", "20", "--measurements", "200", "--output", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "m2_equal_time" in out and "saddle point" in out
    assert (tmp_path / "qmc_point_L2x2.csv").exists()
    assert cli_main(["qmc", "--cluster", "2x2", "--omega-min", "1", "--omega-max", "2", "--points", "2",
                     "--beta", "3", "--thermalization", "20", "--measurements", "200",
                     "--output", str(tmp_path), "--plot"]) == 0
    assert (tmp_path / "qmc_scan_L2x2_dt0.1.csv").exists()
    assert (tmp_path / "qmc_scan_L2x2_dt0.1.png").exists()
