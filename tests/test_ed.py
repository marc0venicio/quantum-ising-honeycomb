"""Exact Diagonalization (``qih.ed``).

Checks the cluster combinatorics, the matrix-free operator against a dense
matrix, analytic limits of the model Hamiltonian on small systems, and the
finite-cluster observables against the saddle-point benchmarks in
the limits where they must agree.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qih.ed import (
    SUGGESTED_CLUSTERS,
    ExactDiagonalization,
    HoneycombCluster,
    IsingHamiltonian,
    benchmarks,
    scan_transverse_field_ed,
    spin_configurations,
)
from qih.model import ModelParameters

TOL = 1e-8


# ---------------------------------------------------------------------------
# Cluster geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n1,n2", SUGGESTED_CLUSTERS)
def test_cluster_counts_and_coordination(n1, n2):
    cluster = HoneycombCluster(n1, n2)
    N = cluster.n_sites
    assert N == 2 * n1 * n2
    assert cluster.n_bonds == 3 * N // 2
    assert np.all(cluster.degrees() == 3)
    # Bipartite: every bond joins A (even index) to B (odd index).
    assert np.all(cluster.bonds[:, 0] % 2 == 0)
    assert np.all(cluster.bonds[:, 1] % 2 == 1)
    assert cluster.hilbert_dimension == 2**N


def test_cluster_rejects_degenerate_sizes():
    with pytest.raises(ValueError):
        HoneycombCluster(1, 3)
    with pytest.raises(ValueError):
        HoneycombCluster(2, 0)


def test_cluster_bonds_have_nearest_neighbour_length():
    cluster = HoneycombCluster(3, 3, lattice_constant=1.0)
    pos = cluster.positions()
    from qih.lattice.honeycomb import HoneycombLattice

    a1, a2 = HoneycombLattice(1.0).primitive_vectors()
    # Each bond vector, reduced by lattice translations of the torus, has length a.
    for i, j in cluster.bonds:
        d = pos[j] - pos[i]
        best = min(
            np.linalg.norm(d + m1 * cluster.n1 * a1 + m2 * cluster.n2 * a2)
            for m1 in (-1, 0, 1)
            for m2 in (-1, 0, 1)
        )
        assert best == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Operator
# ---------------------------------------------------------------------------


def test_diagonal_matches_explicit_classical_energy():
    cluster = HoneycombCluster(2, 2)
    p = ModelParameters(J=1.3, h=0.4, Omega=0.0)
    H = IsingHamiltonian(cluster.n_sites, cluster.bonds, p)
    s = spin_configurations(cluster.n_sites).astype(float)
    expected = p.J * np.sum(s[:, cluster.bonds[:, 0]] * s[:, cluster.bonds[:, 1]], axis=1)
    expected -= p.h * s.sum(axis=1)
    assert np.allclose(H.diagonal, expected)


def test_matrix_free_operator_matches_dense_matrix():
    cluster = HoneycombCluster(2, 2)
    p = ModelParameters(J=1.0, h=0.3, Omega=0.7)
    H = IsingHamiltonian(cluster.n_sites, cluster.bonds, p)
    dense = H.dense()
    assert np.allclose(dense, dense.T)
    rng = np.random.default_rng(0)
    psi = rng.normal(size=H.dimension)
    assert np.allclose(H.matvec(psi), dense @ psi)


def test_lanczos_matches_dense_spectrum():
    """Sector-resolved Lanczos reproduces the two lowest levels of the dense matrix."""
    cluster = HoneycombCluster(2, 2)
    p = ModelParameters(J=1.0, h=0.0, Omega=1.2)
    ed = ExactDiagonalization(cluster, p, n_eigen=2)
    result = ed.ground_state()
    exact = np.linalg.eigvalsh(ed.hamiltonian.dense())
    assert result.sector_resolved
    assert result.energy == pytest.approx(exact[0], abs=1e-7)
    assert min(result.energy_odd, result.energies[1]) == pytest.approx(exact[1], abs=1e-7)
    assert result.converged
    # The ground state is even under the global spin flip.
    psi = result.ground_state
    assert np.allclose(psi, psi[::-1])


def test_finite_h_uses_the_full_spectrum():
    cluster = HoneycombCluster(2, 2)
    p = ModelParameters(J=1.0, h=0.4, Omega=1.2)
    ed = ExactDiagonalization(cluster, p, n_eigen=2)
    result = ed.ground_state()
    exact = np.linalg.eigvalsh(ed.hamiltonian.dense())[:2]
    assert not result.sector_resolved
    assert np.allclose(result.energies, exact, atol=1e-7)


# ---------------------------------------------------------------------------
# Analytic limits of the model Hamiltonian
# ---------------------------------------------------------------------------


def test_two_site_problem_is_exact():
    """Open dimer: E_0 = -sqrt(J^2 + 4 Omega^2) (symmetric sector of the model Hamiltonian)."""
    J, Omega = 1.0, 0.8
    H = IsingHamiltonian(2, np.array([[0, 1]]), ModelParameters(J=J, Omega=Omega))
    e0 = np.linalg.eigvalsh(H.dense())[0]
    assert e0 == pytest.approx(-math.sqrt(J * J + 4.0 * Omega * Omega), abs=TOL)


@pytest.mark.parametrize("n1,n2", [(2, 2), (2, 3)])
def test_zero_transverse_field_is_the_classical_neel_state(n1, n2):
    """Minimum test 5 on a cluster: m_s = 1 and e_0 = -zJ/2 at Omega = 0."""
    cluster = HoneycombCluster(n1, n2)
    ed = ExactDiagonalization(cluster, ModelParameters(J=1.0, Omega=0.0), n_eigen=2)
    result = ed.ground_state()
    assert result.energy_per_site == pytest.approx(-1.5, abs=TOL)
    assert result.gap == pytest.approx(0.0, abs=1e-7)  # two degenerate Néel states
    m2, m4 = ed.staggered_moments()
    assert m2 == pytest.approx(1.0, abs=TOL)
    assert m4 == pytest.approx(1.0, abs=TOL)


def test_strong_field_limit_is_polarized():
    """For Omega >> J the ground state is the x-polarised product state, e_0 -> -Omega."""
    cluster = HoneycombCluster(2, 2)
    Omega = 60.0
    ed = ExactDiagonalization(cluster, ModelParameters(J=1.0, Omega=Omega))
    e0 = ed.ground_state().energy_per_site
    # Second-order perturbation theory: e_0 = -Omega - (z/2) J^2 / (4 Omega) + O(1/Omega^3).
    assert e0 == pytest.approx(-Omega - 1.5 / (4.0 * Omega), rel=1e-4)
    assert ed.transverse_magnetization() == pytest.approx(1.0, abs=1e-3)
    assert ed.uniform_magnetization() == pytest.approx(0.0, abs=1e-8)


def test_sublattice_rotation_maps_af_to_fm_at_h_zero():
    """At h = 0, sigma^z -> -sigma^z on B maps J -> -J: identical spectra."""
    cluster = HoneycombCluster(2, 2)
    af = IsingHamiltonian(cluster.n_sites, cluster.bonds, ModelParameters(J=1.0, Omega=0.9))
    fm_diag = -af.diagonal  # J -> -J flips only the diagonal at h = 0
    dense_fm = af.dense() + np.diag(fm_diag - af.diagonal)
    assert np.allclose(np.linalg.eigvalsh(af.dense()), np.linalg.eigvalsh(dense_fm), atol=1e-9)


def test_hellmann_feynman_transverse_magnetization():
    """m_x = -(1/N) dE_0/dOmega (the transverse magnetisation m_x on a cluster)."""
    cluster = HoneycombCluster(2, 3)
    J, Omega, d = 1.0, 1.5, 1e-4
    ed = ExactDiagonalization(cluster, ModelParameters(J=J, Omega=Omega), n_eigen=1)
    mx = ed.transverse_magnetization()
    e_plus = ExactDiagonalization(cluster, ModelParameters(J=J, Omega=Omega + d), n_eigen=1)
    e_minus = ExactDiagonalization(cluster, ModelParameters(J=J, Omega=Omega - d), n_eigen=1)
    derivative = (e_plus.ground_state().energy - e_minus.ground_state().energy) / (2 * d)
    assert mx == pytest.approx(-derivative / cluster.n_sites, abs=1e-6)


def test_structure_factor_peaks_at_the_staggered_gamma_point():
    cluster = HoneycombCluster(2, 3)
    ed = ExactDiagonalization(cluster, ModelParameters(J=1.0, Omega=0.5))
    N = cluster.n_sites
    s_neel = ed.structure_factor([0.0, 0.0], staggered=True)
    s_uniform = ed.structure_factor([0.0, 0.0], staggered=False)
    m2, _ = ed.staggered_moments()
    assert s_neel == pytest.approx(N * m2, abs=1e-9)
    assert s_neel > s_uniform


# ---------------------------------------------------------------------------
# Relation to the saddle-point benchmarks
# ---------------------------------------------------------------------------


def test_benchmarks_still_report_the_saddle_point_values():
    b = benchmarks(J=1.0, Omega=1.0)
    assert b["Omega_c"] == pytest.approx(3.0)
    assert b["m_staggered"] == pytest.approx(math.sqrt(1 - 1 / 9))
    assert b["gap"] == pytest.approx(2 * math.sqrt(8))


def test_ed_energy_lies_below_the_saddle_point_energy():
    """The exact ground state is variationally below the product (saddle-point) state."""
    from qih.model import classical_energy
    from qih.saddle_point import analytic_saddle_point_h0

    cluster = HoneycombCluster(2, 3)
    for Omega in (0.5, 1.5, 2.5):
        ed = ExactDiagonalization(cluster, ModelParameters(J=1.0, Omega=Omega), n_eigen=1)
        sp = analytic_saddle_point_h0(1.0, Omega, 3)
        e_cl = classical_energy(sp.theta_A, sp.theta_B, J=1.0, h=0.0, Omega=Omega)
        assert ed.ground_state().energy_per_site < e_cl + 1e-9


def test_finite_size_bias_of_the_rms_order_parameter():
    """``sqrt(<m_s^2>)`` carries a positive O(1/N) bias.

    Measured on 2026-10-25: at ``Omega = J`` the 12-site value (0.9436) lies
    *above* the saddle-point 0.9428 while the 24-site value (0.9408) lies below;
    at ``Omega = 2.5 J`` every cluster is below the saddle point and the value
    decreases with ``N``.  Hypothesis H1 of the monograph plan must therefore be
    tested on extrapolated data, never on a single raw cluster.
    """
    small, medium = HoneycombCluster(2, 2), HoneycombCluster(2, 3)

    ed_small = ExactDiagonalization(small, ModelParameters(J=1.0, Omega=1.0), n_eigen=1)
    ed_medium = ExactDiagonalization(medium, ModelParameters(J=1.0, Omega=1.0), n_eigen=1)
    sp = benchmarks(1.0, 1.0)["m_staggered"]
    assert ed_small.staggered_magnetization_rms() > ed_medium.staggered_magnetization_rms()
    assert ed_medium.staggered_magnetization_rms() > sp  # the bias, on a 12-site cluster

    ed_small = ExactDiagonalization(small, ModelParameters(J=1.0, Omega=2.5), n_eigen=1)
    ed_medium = ExactDiagonalization(medium, ModelParameters(J=1.0, Omega=2.5), n_eigen=1)
    sp = benchmarks(1.0, 2.5)["m_staggered"]
    assert ed_small.staggered_magnetization_rms() > ed_medium.staggered_magnetization_rms()
    assert ed_medium.staggered_magnetization_rms() < sp


def test_finite_gap_at_the_semiclassical_critical_field():
    """At Omega = 3J every cluster has a sizeable gap: the exact transition lies below 3J.

    The Gaussian gap Delta = 2 sqrt((zJ)^2 - Omega^2) vanishes there; ED on 8-24 sites gives
    ``E_1 - E_0`` between 2.6J and 2.7J, growing *smaller* with ``N`` but far
    from zero (measured 2026-10-25: 2.72, 2.65, 2.60, 2.59).
    """
    for n1, n2 in ((2, 2), (2, 3)):
        ed = ExactDiagonalization(HoneycombCluster(n1, n2), ModelParameters(J=1.0, Omega=3.0))
        assert ed.ground_state().gap > 2.0


def test_scan_is_monotonic_and_fidelity_peaks_below_3J():
    cluster = HoneycombCluster(2, 2)
    scan = scan_transverse_field_ed(cluster, omega_values=np.linspace(0.0, 4.5, 10))
    assert np.all(np.diff(scan.m_staggered_rms) <= 1e-9)
    assert np.all(np.diff(scan.m_transverse) >= -1e-9)
    assert np.all(np.diff(scan.energy_per_site) <= 1e-9)
    assert scan.converged.all()
    assert np.isfinite(scan.fidelity_susceptibility).all()
    assert 0.0 < scan.fidelity_peak() < 3.0
    assert np.all(np.isfinite(scan.gap_even))
    assert scan.n_sites == 8


def test_gap_is_continuous_across_the_sweep():
    """No level-crossing jumps: the odd-even gap varies smoothly with Omega (N = 12)."""
    cluster = HoneycombCluster(2, 3)
    scan = scan_transverse_field_ed(
        cluster, omega_values=np.linspace(0.8, 2.4, 9), fidelity_delta=None
    )
    assert np.all(np.diff(scan.gap) >= -1e-9)  # monotonic in this window
    assert np.max(np.abs(np.diff(scan.gap))) < 0.8
