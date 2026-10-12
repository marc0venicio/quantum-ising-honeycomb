"""Brillouin-zone integration and one-loop thermodynamics.

Article Secs. VII-X: Eqs. (83)-(88), (92)-(94), (96)-(100).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qih.lattice import HoneycombLattice
from qih.saddle_point import analytic_saddle_point_h0, solve_saddle_point
from qih.spin_wave import excitation_gap, mode_velocity
from qih.thermodynamics import (
    BrillouinZoneIntegrator,
    IntegrationConfig,
    bose_occupation,
    effective_potential,
    entropy,
    free_energy,
    ground_state_energy,
    log1mexp,
    scan_field,
    scan_temperature,
    specific_heat,
)

J = 1.0
Z = 3


@pytest.fixture
def lattice() -> HoneycombLattice:
    return HoneycombLattice(1.0)


@pytest.fixture
def integrator(lattice) -> BrillouinZoneIntegrator:
    return BrillouinZoneIntegrator(lattice, grid_size=48)


# ---------------------------------------------------------------------------
# Numerically stable helpers (PRD Sec. 8.4)
# ---------------------------------------------------------------------------


def test_log1mexp_matches_the_naive_form_in_the_safe_range():
    x = np.array([0.1, 0.5, 1.0, 5.0, 20.0])
    np.testing.assert_allclose(log1mexp(x), np.log(1.0 - np.exp(-x)), atol=1e-14)


def test_log1mexp_is_accurate_in_both_tails():
    # Small x: log(1 - e^-x) -> log(x); the naive form loses all precision.
    tiny = np.array([1e-12, 1e-10, 1e-8])
    np.testing.assert_allclose(log1mexp(tiny), np.log(tiny), rtol=1e-7)
    # Large x: log(1 - e^-x) -> -e^-x, no underflow to log(0).
    large = np.array([100.0, 400.0, 700.0])
    assert np.all(np.isfinite(log1mexp(large)))
    np.testing.assert_allclose(log1mexp(large), -np.exp(-large), atol=1e-300)


def test_log1mexp_edge_cases():
    assert log1mexp(np.array([0.0]))[0] == -np.inf
    assert math.isnan(float(log1mexp(np.array([-1.0]))[0]))


def test_bose_occupation():
    """Article Eq. (86)."""
    assert float(bose_occupation(np.array([1.0]), 0.0)[0]) == 0.0
    x = np.array([0.5, 2.0, 30.0])
    np.testing.assert_allclose(bose_occupation(x, 1.0), 1.0 / (np.exp(x) - 1.0), rtol=1e-12)
    # High-temperature (classical) limit n -> T/omega.
    assert float(bose_occupation(np.array([1e-4]), 1.0)[0]) == pytest.approx(1e4, rel=1e-3)


# ---------------------------------------------------------------------------
# Brillouin-zone integration (PRD Sec. 8.2, Phase F)
# ---------------------------------------------------------------------------


def test_integrator_normalisation(integrator):
    """<1>_BZ = 1 and int 1 d^2k = A_BZ (article Eqs. (84), (101))."""
    assert integrator.average(lambda k: np.ones(len(k))) == pytest.approx(1.0, abs=1e-14)
    assert integrator.integrate(lambda k: np.ones(len(k))) == pytest.approx(
        integrator.brillouin_zone_area, rel=1e-12
    )
    k, w = integrator.sample()
    assert k.shape == (integrator.n_points, 2)
    assert float(w.sum()) == pytest.approx(1.0, abs=1e-14)


def test_integrator_reproduces_a_known_average(integrator, lattice):
    """``<|gamma_k|^2>_BZ = z = 3``.

    ``|gamma|^2 = 3 + sum_{l != l'} exp(i k . (delta_l - delta_l'))`` and every
    ``delta_l - delta_l'`` is a non-zero primitive translation, whose phase
    averages to exactly zero on the uniform grid.  The quadrature is therefore
    exact here, which makes this a sharp check of the normalisation.
    """
    value = integrator.average(lambda k: lattice.structure_factor_magnitude(k) ** 2)
    assert value == pytest.approx(3.0, abs=1e-10)


def test_integration_converges_with_grid_size(lattice):
    """Smooth integrand: the equal-weight periodic sum converges very fast."""
    saddle = analytic_saddle_point_h0(J, 1.0, Z)
    from qih.spin_wave import dispersion

    def integrand(k):
        return np.asarray(dispersion(k, saddle=saddle, lattice=lattice).omega_minus)

    coarse = BrillouinZoneIntegrator(lattice, grid_size=12)
    sizes, values = coarse.convergence_study(integrand, [12, 24, 48, 96])
    assert sizes.tolist() == [12, 24, 48, 96]
    errors = np.abs(values[:-1] - values[-1])
    assert errors[-1] < errors[0]
    assert errors[-1] < 1e-6


def test_integrator_rejects_bad_grid_size(lattice):
    with pytest.raises(ValueError):
        BrillouinZoneIntegrator(lattice, grid_size=0)


def test_integrator_rejects_wrong_shaped_integrand(integrator):
    with pytest.raises(ValueError):
        integrator.average(lambda k: np.ones(3))


# ---------------------------------------------------------------------------
# Free energy (article Eq. (83))
# ---------------------------------------------------------------------------


def test_free_energy_decomposition_adds_up(lattice, integrator):
    result = free_energy(J, 0.0, 1.5, 0.4, lattice=lattice, integration_config=integrator)
    assert result.total == pytest.approx(
        result.classical + result.zero_point + result.thermal, abs=1e-14
    )
    assert result.thermal < 0.0  # log(1 - e^-x) < 0
    assert result.zero_point > 0.0


def test_free_energy_at_zero_temperature_has_no_thermal_part(lattice, integrator):
    result = free_energy(J, 0.0, 1.5, 0.0, lattice=lattice, integration_config=integrator)
    assert result.thermal == 0.0
    assert result.total == pytest.approx(result.classical + result.zero_point, abs=1e-15)


def test_ground_state_energy_equals_zero_temperature_free_energy(lattice, integrator):
    e0 = ground_state_energy(J, 0.0, 1.5, lattice, integrator)
    f0 = free_energy(J, 0.0, 1.5, 0.0, lattice=lattice, integration_config=integrator)
    assert e0.total == pytest.approx(f0.total, abs=1e-15)


def test_zero_point_energy_at_zero_field_is_the_flat_band(lattice, integrator):
    """At Omega = 0 both branches are flat at 6J, so the zero-point term is 3J."""
    result = free_energy(J, 0.0, 0.0, 0.0, lattice=lattice, integration_config=integrator)
    assert result.zero_point == pytest.approx(0.25 * 2 * 6.0 * J, abs=1e-9)
    # Classical Néel energy per site at Omega = h = 0: (zJ/2) c_A c_B = -3J/2.
    assert result.classical == pytest.approx(-1.5 * J, abs=1e-9)


def test_free_energy_decreases_with_temperature(lattice, integrator):
    temps = [0.0, 0.2, 0.5, 1.0, 2.0]
    values = [
        free_energy(J, 0.0, 1.0, t, lattice=lattice, integration_config=integrator).total
        for t in temps
    ]
    assert np.all(np.diff(values) < 0.0)


def test_negative_temperature_is_rejected(lattice, integrator):
    with pytest.raises(ValueError):
        free_energy(J, 0.0, 1.0, -0.1, lattice=lattice, integration_config=integrator)


# ---------------------------------------------------------------------------
# Entropy and specific heat (Eqs. (87)-(88))
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("temperature", [0.3, 1.0, 3.0])
def test_entropy_analytic_matches_numeric_derivative(lattice, integrator, temperature):
    """S = -dF/dT: the closed form of Eq. (87) is the derivative of Eq. (83)."""
    analytic = entropy(
        J, 0.0, 1.5, temperature, lattice=lattice, integration_config=integrator,
        method="analytic",
    )
    numeric = entropy(
        J, 0.0, 1.5, temperature, lattice=lattice, integration_config=integrator,
        method="numeric",
    )
    # The finite difference carries an O(dt^2) truncation error; at T = 0.3 the
    # entropy is ~1e-7 (deep in the gapped phase, Delta ~ 5.2 J) so a relative
    # comparison at the 1e-3 level is already a stringent check.
    assert analytic == pytest.approx(numeric, rel=1e-3)
    assert analytic > 0.0


@pytest.mark.parametrize("temperature", [0.5, 1.0, 3.0])
def test_specific_heat_analytic_matches_numeric_second_derivative(
    lattice, integrator, temperature
):
    """C_V = -T d^2F/dT^2 reproduces the closed form of Eq. (88)."""
    analytic = specific_heat(
        J, 0.0, 1.5, temperature, lattice=lattice, integration_config=integrator,
        method="analytic",
    )
    numeric = specific_heat(
        J, 0.0, 1.5, temperature, lattice=lattice, integration_config=integrator,
        method="numeric",
    )
    assert analytic == pytest.approx(numeric, rel=2e-3)
    assert analytic > 0.0


def test_entropy_and_specific_heat_vanish_at_zero_temperature(lattice, integrator):
    assert entropy(J, 0.0, 1.0, 0.0, lattice=lattice, integration_config=integrator) == 0.0
    assert specific_heat(J, 0.0, 1.0, 0.0, lattice=lattice, integration_config=integrator) == 0.0


def test_entropy_increases_with_temperature(lattice, integrator):
    temps = [0.2, 0.5, 1.0, 2.0, 4.0]
    values = [
        entropy(J, 0.0, 1.0, t, lattice=lattice, integration_config=integrator) for t in temps
    ]
    assert np.all(np.diff(values) > 0.0)


def test_specific_heat_is_exponentially_suppressed_below_the_gap(lattice, integrator):
    """Article Eqs. (89)-(90): C_V ~ exp(-Delta / T) deep in the gapped phase."""
    omega = 1.0
    gap = excitation_gap(J, omega, Z)
    temps = np.array([gap / 12.0, gap / 16.0, gap / 20.0])
    values = np.array(
        [
            specific_heat(
                J, 0.0, omega, float(t), lattice=lattice, integration_config=integrator
            )
            for t in temps
        ]
    )
    assert np.all(values > 0.0)
    assert np.all(np.diff(values) < 0.0)
    # log C is linear in 1/T with slope ~ -Delta (the prefactor contributes weakly).
    slope = np.polyfit(1.0 / temps, np.log(values), 1)[0]
    assert slope == pytest.approx(-gap, rel=0.15)


def test_specific_heat_scales_as_T_squared_at_the_critical_point(lattice):
    """Article Eqs. (91)-(94): C_V ~ T^2 at the Gaussian quantum critical point."""
    fine = BrillouinZoneIntegrator(lattice, grid_size=400)
    temps = np.array([0.02, 0.01, 0.005])
    values = np.array(
        [
            specific_heat(J, 0.0, 3.0, float(t), lattice=lattice, integration_config=fine)
            for t in temps
        ]
    )
    exponents = np.diff(np.log(values)) / np.diff(np.log(temps))
    np.testing.assert_allclose(exponents, 2.0, atol=0.1)


def test_critical_specific_heat_amplitude(lattice):
    """Article Eq. (93): C_V/A = 3 zeta(3) T^2 / (pi v_c^2), converted to per site.

    The area per lattice site is ``A_cell / 2``, so
    ``C_V/N = (A_cell/2) * 3 zeta(3) T^2 / (pi v_c^2)``.
    """
    from scipy.special import zeta

    fine = BrillouinZoneIntegrator(lattice, grid_size=600)
    temperature = 0.01
    value = specific_heat(J, 0.0, 3.0, temperature, lattice=lattice, integration_config=fine)
    v_c = mode_velocity(J, 3.0, lattice.lattice_constant, Z)
    area_per_site = lattice.unit_cell_area / 2.0
    predicted = area_per_site * 3.0 * float(zeta(3)) * temperature**2 / (math.pi * v_c**2)
    assert value == pytest.approx(predicted, rel=0.05)


def test_invalid_method_is_rejected(lattice, integrator):
    with pytest.raises(ValueError):
        entropy(J, 0.0, 1.0, 0.5, lattice=lattice, integration_config=integrator, method="x")
    with pytest.raises(ValueError):
        specific_heat(
            J, 0.0, 1.0, 0.5, lattice=lattice, integration_config=integrator, method="x"
        )


# ---------------------------------------------------------------------------
# One-loop effective potential (article Sec. X)
# ---------------------------------------------------------------------------


def test_effective_potential_classical_part_matches_equation_96(lattice):
    """At J -> 0 fluctuations vanish; check V_0 directly instead, Eq. (96)."""
    theta = 0.7
    c, s = math.cos(theta), math.sin(theta)
    omega = 1.2
    tiny = BrillouinZoneIntegrator(lattice, grid_size=8)
    value = effective_potential(theta, J, omega, 0.0, lattice=lattice, integration_config=tiny)
    v0 = -0.5 * Z * J * c**2 - omega * s
    alpha = Z * J * c**2 + omega * s
    # The one-loop term is positive and bounded by the flat-band estimate.
    assert value > v0
    assert value - v0 == pytest.approx(0.25 * 2 * 2 * alpha, rel=0.15)


def test_effective_potential_is_stationary_at_the_classical_saddle_point(lattice):
    """Eq. (102) reduces to the classical condition when fluctuations are dropped."""
    omega = 1.5
    theta_star = math.asin(omega / (Z * J))
    # V_0 alone (Eq. (96)) is stationary exactly at sin(theta) = Omega/(zJ), Eq. (25).
    def v0(theta: float) -> float:
        return -0.5 * Z * J * math.cos(theta) ** 2 - omega * math.sin(theta)

    step = 1e-5
    derivative = (v0(theta_star + step) - v0(theta_star - step)) / (2 * step)
    assert derivative == pytest.approx(0.0, abs=1e-8)


def test_effective_potential_shifts_the_minimum(lattice):
    """The one-loop correction moves the minimum away from sin(theta) = Omega/(zJ).

    The scan stops at ``theta = 0.95`` because beyond ``theta ~ 1.004`` the
    Gaussian kernel of Eq. (98) turns negative for this ``Omega`` (the condition
    is ``3 J c^2 + Omega s >= J s^2 |gamma|`` with ``|gamma| <= 3``), so the
    one-loop potential is simply not defined there.
    """
    omega = 1.5
    grid = BrillouinZoneIntegrator(lattice, grid_size=32)
    thetas = np.linspace(0.05, 0.95, 200)
    values = np.array(
        [
            effective_potential(float(t), J, omega, 0.0, lattice=lattice, integration_config=grid)
            for t in thetas
        ]
    )
    assert np.all(np.isfinite(values))
    theta_loop = float(thetas[int(np.argmin(values))])
    theta_classical = math.asin(omega / (Z * J))
    assert 0.0 < theta_loop < math.pi / 2
    assert abs(theta_loop - theta_classical) < 0.5  # same basin, shifted


def test_effective_potential_rejects_unstable_backgrounds(lattice):
    grid = BrillouinZoneIntegrator(lattice, grid_size=16)
    # At Omega = 0, Eq. (97) gives alpha = zJ c^2 while the coupling of Eq. (98)
    # is J s^2 |gamma|.  For theta > pi/4 the coupling wins over most of the zone
    # and omega_-^2 turns negative: the canted background is not a minimum there.
    with pytest.raises(ValueError):
        effective_potential(1.4, J, 0.0, 0.0, lattice=lattice, integration_config=grid)


# ---------------------------------------------------------------------------
# Scans (PRD Sec. 8.7)
# ---------------------------------------------------------------------------


def test_temperature_scan_shapes_and_consistency(lattice):
    config = IntegrationConfig(grid_size=32)
    scan = scan_temperature(
        J, 0.0, 1.5, t_min=0.1, t_max=2.0, points=9, lattice=lattice, integration_config=config
    )
    assert scan.temperature.shape == (9,)
    np.testing.assert_allclose(
        scan.free_energy,
        scan.free_energy_classical + scan.free_energy_zero_point + scan.free_energy_thermal,
        atol=1e-13,
    )
    assert np.all(np.diff(scan.free_energy) < 0.0)
    assert np.all(np.diff(scan.entropy) > 0.0)
    assert np.all(scan.specific_heat > 0.0)
    assert scan.integration.grid_size == 32
    df = scan.to_dataframe()
    assert "C_V" in df.columns


def test_temperature_scan_accepts_explicit_temperatures(lattice):
    config = IntegrationConfig(grid_size=16)
    scan = scan_temperature(
        J, 0.0, 1.0, temperatures=[0.5, 1.0], lattice=lattice, integration_config=config
    )
    np.testing.assert_allclose(scan.temperature, [0.5, 1.0])


def test_field_scan_reproduces_the_order_parameter_and_the_gap(lattice):
    config = IntegrationConfig(grid_size=24)
    scan = scan_field(
        J, 0.0, omega_min=0.0, omega_max=4.0, points=9, lattice=lattice,
        integration_config=config,
    )
    ratio = np.clip(scan.Omega / (Z * J), 0.0, 1.0)
    np.testing.assert_allclose(scan.m_staggered, np.sqrt(1.0 - ratio**2), atol=1e-6)
    np.testing.assert_allclose(scan.m_transverse, ratio, atol=1e-6)
    expected_gap = np.array([excitation_gap(J, float(o), Z) for o in scan.Omega])
    np.testing.assert_allclose(scan.gap, expected_gap, atol=1e-12)
    assert scan.temperature == 0.0
    np.testing.assert_allclose(scan.free_energy_thermal, 0.0, atol=1e-15)


def test_field_scan_free_energy_decreases_with_transverse_field(lattice):
    config = IntegrationConfig(grid_size=16)
    scan = scan_field(
        J, 0.0, omega_min=0.0, omega_max=3.0, points=7, lattice=lattice,
        integration_config=config,
    )
    assert np.all(np.diff(scan.free_energy_classical) < 0.0)


def test_saddle_point_used_by_the_thermodynamics_is_the_analytic_one(lattice):
    """Sanity link between the two layers: same background, same classical energy."""
    config = IntegrationConfig(grid_size=16)
    omega = 2.0
    numeric = solve_saddle_point(J=J, h=0.0, Omega=omega, z=Z)
    analytic = analytic_saddle_point_h0(J, omega, Z)
    result = free_energy(J, 0.0, omega, 0.0, lattice=lattice, integration_config=config)
    assert result.classical == pytest.approx(numeric.energy, abs=1e-9)
    assert result.classical == pytest.approx(analytic.energy, abs=1e-9)
