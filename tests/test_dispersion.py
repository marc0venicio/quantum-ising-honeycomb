"""Gaussian excitation branches (PRD Sec. 7.5, minimum test 8).

Article Sec. V: Eqs. (46)-(48), (56), (58), (60)-(72).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qih.lattice import HoneycombLattice, high_symmetry_path
from qih.saddle_point import analytic_saddle_point_h0, solve_saddle_point
from qih.spin_wave import (
    band_touching_energy,
    closed_form_dispersion_h0,
    correlation_length,
    dispersion,
    excitation_gap,
    fluctuation_couplings,
    mode_velocity,
)

J = 1.0
Z = 3


@pytest.fixture
def lattice() -> HoneycombLattice:
    return HoneycombLattice(1.0)


# ---------------------------------------------------------------------------
# Minimum test 8 and basic structure
# ---------------------------------------------------------------------------


def test_dispersion_returns_two_branches(lattice):
    """Minimum test 8: the dispersion produces omega_- and omega_+."""
    result = dispersion(lattice.m_point(), J=J, h=0.0, Omega=1.0, lattice=lattice)
    assert isinstance(result.omega_minus, float)
    assert isinstance(result.omega_plus, float)
    assert result.omega_plus >= result.omega_minus


def test_dispersion_accepts_arrays_and_preserves_shape(lattice):
    path = high_symmetry_path(lattice, points_per_segment=20)
    result = dispersion(path.k_points, J=J, h=0.0, Omega=1.2, lattice=lattice)
    omega_minus, omega_plus = result.as_arrays()
    assert omega_minus.shape == (path.k_points.shape[0],)
    assert omega_plus.shape == omega_minus.shape
    assert np.all(omega_plus >= omega_minus - 1e-12)


def test_unknown_approximation_is_rejected(lattice):
    with pytest.raises(NotImplementedError):
        dispersion(lattice.gamma_point(), approximation="linear_spin_wave", lattice=lattice)


# ---------------------------------------------------------------------------
# Fluctuation couplings (Eqs. (46)-(49), (58))
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("omega", [0.0, 0.5, 1.5, 2.5, 2.9])
def test_alpha_equals_zJ_at_h_zero(omega):
    """Article Eq. (58): alpha_A = alpha_B = zJ on the canted Néel solution."""
    saddle = analytic_saddle_point_h0(J, omega, Z)
    couplings = fluctuation_couplings(saddle.theta_A, saddle.theta_B, J, 0.0, omega, Z)
    assert couplings.alpha_A == pytest.approx(Z * J, abs=1e-12)
    assert couplings.alpha_B == pytest.approx(Z * J, abs=1e-12)
    assert couplings.is_uniform
    s = omega / (Z * J)
    assert couplings.K == pytest.approx(J * s**2, abs=1e-12)  # Eq. (48)


@pytest.mark.parametrize("omega", [0.5, 1.5, 2.5])
def test_stationarity_identity_alpha_equals_Omega_over_s(omega):
    """Article Eq. (49): alpha_mu = Omega / s_mu at a stationary point."""
    saddle = solve_saddle_point(J=J, h=0.6, Omega=omega, z=Z)
    couplings = fluctuation_couplings(saddle.theta_A, saddle.theta_B, J, 0.6, omega, Z)
    s_A, s_B = math.sin(saddle.theta_A), math.sin(saddle.theta_B)
    assert couplings.alpha_A == pytest.approx(omega / s_A, rel=1e-8)
    assert couplings.alpha_B == pytest.approx(omega / s_B, rel=1e-8)


# ---------------------------------------------------------------------------
# Closed form at h = 0 (Eqs. (60)-(62))
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("omega", [0.0, 0.8, 1.7, 2.4, 2.95])
def test_general_kernel_reproduces_the_closed_form(lattice, omega):
    """Eq. (56) evaluated at the h = 0 saddle point must equal Eqs. (60)-(61)."""
    path = high_symmetry_path(lattice, points_per_segment=40)
    saddle = analytic_saddle_point_h0(J, omega, Z)
    numeric = dispersion(path.k_points, saddle=saddle, lattice=lattice)
    ref_minus, ref_plus = closed_form_dispersion_h0(
        path.k_points, J=J, Omega=omega, lattice=lattice, z=Z
    )
    omega_minus, omega_plus = numeric.as_arrays()
    np.testing.assert_allclose(omega_minus, ref_minus, atol=1e-10)
    np.testing.assert_allclose(omega_plus, ref_plus, atol=1e-10)


def test_degenerate_spectrum_at_zero_transverse_field(lattice):
    """Article Eq. (62): omega_+ = omega_- = 6J at Omega = 0."""
    path = high_symmetry_path(lattice, points_per_segment=25)
    result = dispersion(path.k_points, J=J, h=0.0, Omega=0.0, lattice=lattice)
    omega_minus, omega_plus = result.as_arrays()
    np.testing.assert_allclose(omega_minus, 6.0 * J, atol=1e-9)
    np.testing.assert_allclose(omega_plus, 6.0 * J, atol=1e-9)


# ---------------------------------------------------------------------------
# High-symmetry values (PRD Sec. 7.5)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("omega", [0.0, 1.0, 2.0, 2.8])
def test_value_at_gamma_is_the_gap(lattice, omega):
    """Article Eqs. (63)-(66): omega_-(Gamma) = 2 sqrt((zJ)^2 - Omega^2)."""
    result = dispersion(lattice.gamma_point(), J=J, h=0.0, Omega=omega, lattice=lattice)
    assert result.gamma_abs == pytest.approx(3.0, abs=1e-10)
    assert result.omega_minus == pytest.approx(excitation_gap(J, omega, Z), abs=1e-8)
    assert result.omega_minus == pytest.approx(2.0 * math.sqrt(9.0 - omega**2), abs=1e-8)
    s = omega / (Z * J)
    assert result.omega_plus == pytest.approx(
        2.0 * J * math.sqrt(Z * (Z + s**2 * 3.0)), abs=1e-8
    )


@pytest.mark.parametrize("omega", [0.0, 1.0, 2.0, 2.8, 3.0])
def test_dirac_like_touching_at_K_and_Kprime(lattice, omega):
    """Article Eqs. (69)-(71): the branches are degenerate at 2zJ = 6J at K, K'."""
    for point in (lattice.k_point(), lattice.k_prime_point()):
        result = dispersion(point, J=J, h=0.0, Omega=omega, lattice=lattice)
        assert result.gamma_abs == pytest.approx(0.0, abs=1e-10)
        assert result.omega_minus == pytest.approx(band_touching_energy(J, Z), abs=1e-8)
        assert result.omega_plus == pytest.approx(6.0 * J, abs=1e-8)


@pytest.mark.parametrize("omega", [0.0, 1.4, 2.6])
def test_value_at_M(lattice, omega):
    """At M, |gamma| = 1 so omega_pm = 2J sqrt(z (z +- s^2))."""
    result = dispersion(lattice.m_point(), J=J, h=0.0, Omega=omega, lattice=lattice)
    s = omega / (Z * J)
    assert result.gamma_abs == pytest.approx(1.0, abs=1e-10)
    assert result.omega_minus == pytest.approx(2 * J * math.sqrt(Z * (Z - s**2)), abs=1e-8)
    assert result.omega_plus == pytest.approx(2 * J * math.sqrt(Z * (Z + s**2)), abs=1e-8)


def test_lower_branch_minimum_sits_at_gamma(lattice):
    """Article Sec. V D: the minimum of omega_- is at Gamma."""
    from qih.lattice import monkhorst_pack_grid

    grid = monkhorst_pack_grid(lattice, grid_size=41, shifted=False)
    result = dispersion(grid.k_points, J=J, h=0.0, Omega=2.0, lattice=lattice)
    omega_minus, _ = result.as_arrays()
    gamma_index = int(np.argmin(np.linalg.norm(grid.k_points, axis=1)))
    assert omega_minus[gamma_index] == pytest.approx(float(np.min(omega_minus)), abs=1e-10)


# ---------------------------------------------------------------------------
# Positivity and stability
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("omega", [0.0, 0.5, 1.0, 2.0, 2.9, 3.5, 5.0])
@pytest.mark.parametrize("h", [0.0, 0.5, 1.5])
def test_frequencies_are_real_and_positive_on_the_stable_saddle_point(lattice, h, omega):
    path = high_symmetry_path(lattice, points_per_segment=30)
    saddle = solve_saddle_point(J=J, h=h, Omega=omega, z=Z)
    result = dispersion(path.k_points, saddle=saddle, lattice=lattice)
    omega_minus, omega_plus = result.as_arrays()
    assert np.all(np.isfinite(omega_minus)) and np.all(np.isfinite(omega_plus))
    assert np.all(omega_minus >= -1e-9)
    assert np.all(omega_plus >= -1e-9)
    assert result.stable


# ---------------------------------------------------------------------------
# Gap, velocity, correlation length
# ---------------------------------------------------------------------------


def test_gap_closes_continuously_at_the_critical_field():
    """Article Eqs. (66)-(68): Delta -> 0 as Omega -> 3J, as |Omega - Omega_c|^(1/2)."""
    assert excitation_gap(J, 3.0, Z) == pytest.approx(0.0, abs=1e-12)
    assert excitation_gap(J, 0.0, Z) == pytest.approx(6.0, abs=1e-12)
    deltas = np.array([1e-2, 1e-3, 1e-4])
    gaps = np.array([excitation_gap(J, 3.0 - d, Z) for d in deltas])
    exponents = np.diff(np.log(gaps)) / np.diff(np.log(deltas))
    np.testing.assert_allclose(exponents, 0.5, atol=2e-3)


def test_gap_is_monotonically_decreasing_below_the_critical_field():
    omegas = np.linspace(0.0, 2.99, 60)
    gaps = np.array([excitation_gap(J, float(o), Z) for o in omegas])
    assert np.all(np.diff(gaps) < 0.0)


def test_gap_above_the_critical_field_matches_the_polarized_kernel(lattice):
    """Above Omega_c the polarized background gives Delta = 2 sqrt(Omega (Omega - zJ))."""
    for omega in (3.5, 4.0, 6.0):
        result = dispersion(lattice.gamma_point(), J=J, h=0.0, Omega=omega, lattice=lattice)
        assert result.omega_minus == pytest.approx(excitation_gap(J, omega, Z), abs=1e-7)
        assert result.omega_minus == pytest.approx(
            2.0 * math.sqrt(omega * (omega - 3.0)), abs=1e-7
        )


def test_mode_velocity_and_low_energy_expansion(lattice):
    """Article Eqs. (74)-(76): omega_-^2 ~ Delta^2 + v^2 k^2 with v = zJ a s."""
    omega = 2.0
    v = mode_velocity(J, omega, lattice_constant=1.0, z=Z)
    assert v == pytest.approx(Z * J * 1.0 * (omega / (Z * J)), abs=1e-14)
    assert mode_velocity(J, 3.0, 1.0, Z) == pytest.approx(3.0 * J, abs=1e-14)  # Eq. (76)

    gap = excitation_gap(J, omega, Z)
    for k_magnitude in (1e-3, 5e-4):
        k = np.array([k_magnitude, 0.0])
        result = dispersion(k, J=J, h=0.0, Omega=omega, lattice=lattice)
        predicted = math.sqrt(gap**2 + v**2 * k_magnitude**2)
        assert float(result.omega_minus) == pytest.approx(predicted, rel=1e-6)


def test_correlation_length_diverges_with_exponent_one_half():
    """Article Eqs. (109)-(112): xi = v/Delta ~ (3J - Omega)^(-1/2)."""
    assert correlation_length(J, 3.0, 1.0, Z) == math.inf
    deltas = np.array([1e-2, 1e-3, 1e-4])
    xis = np.array([correlation_length(J, 3.0 - d, 1.0, Z) for d in deltas])
    exponents = np.diff(np.log(xis)) / np.diff(np.log(deltas))
    np.testing.assert_allclose(exponents, -0.5, atol=2e-3)
    # Explicit form of Eq. (110).
    omega = 2.0
    s = omega / (Z * J)
    assert correlation_length(J, omega, 1.0, Z) == pytest.approx(
        3.0 * J * 1.0 * s / (2.0 * math.sqrt(9.0 * J**2 - omega**2)), rel=1e-12
    )
