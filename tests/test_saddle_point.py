"""Saddle-point solver (PRD Sec. 4.4 and minimum tests 4-7).

Classical energy eps_cl, saddle-point equations, closed-form h = 0 saddle point and
the finite-h instability line.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qih.model import (
    ModelParameters,
    antisymmetric_hessian_eigenvalue,
    classical_energy,
    saddle_point_residuals,
)
from qih.saddle_point import (
    analytic_saddle_point_h0,
    classify_regime,
    critical_transverse_field,
    instability_line,
    scan_transverse_field,
    solve_saddle_point,
)

TOL = 1e-8


# ---------------------------------------------------------------------------
# Parameter validation (PRD Sec. 3.1)
# ---------------------------------------------------------------------------


def test_parameters_validate_their_domain():
    ModelParameters(J=1.0, h=-0.5, Omega=0.0, spin=0.5)  # h may be negative
    with pytest.raises(ValueError):
        ModelParameters(J=0.0)
    with pytest.raises(ValueError):
        ModelParameters(J=-1.0)
    with pytest.raises(ValueError):
        ModelParameters(Omega=-0.1)
    with pytest.raises(ValueError):
        ModelParameters(spin=0.0)
    with pytest.raises(ValueError):
        ModelParameters(h=float("nan"))


def test_parameters_are_immutable_and_derive_copies():
    p = ModelParameters(J=2.0, Omega=1.0)
    with pytest.raises(Exception):
        p.J = 3.0  # type: ignore[misc]
    q = p.with_(Omega=4.0)
    assert (p.Omega, q.Omega) == (1.0, 4.0)
    assert q.critical_transverse_field == pytest.approx(6.0)
    assert p.omega_over_J == pytest.approx(0.5)


# ---------------------------------------------------------------------------
# Minimum tests 4-7
# ---------------------------------------------------------------------------


def test_critical_field_is_three_J():
    """Minimum test 4: Omega_c = 3 J for J = 1, h = 0."""
    assert critical_transverse_field(J=1.0, z=3) == pytest.approx(3.0, abs=1e-15)
    assert ModelParameters(J=1.0).critical_transverse_field == pytest.approx(3.0)


def test_order_parameter_is_one_at_zero_transverse_field():
    """Minimum test 5: m_s = 1 for J = 1, h = 0, Omega = 0."""
    result = solve_saddle_point(J=1.0, h=0.0, Omega=0.0)
    assert result.m_staggered == pytest.approx(1.0, abs=TOL)
    assert result.m_uniform == pytest.approx(0.0, abs=TOL)
    assert result.converged


def test_order_parameter_vanishes_at_the_critical_field():
    """Minimum test 6: m_s = 0 at Omega = 3 J."""
    result = solve_saddle_point(J=1.0, h=0.0, Omega=3.0)
    assert result.m_staggered == pytest.approx(0.0, abs=1e-6)
    assert result.m_transverse == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("omega", [3.5, 4.0, 6.0])
def test_polarized_regime_above_the_critical_field(omega):
    """Minimum test 7: for Omega > 3J the saddle point is transverse-polarized."""
    result = solve_saddle_point(J=1.0, h=0.0, Omega=omega)
    assert classify_regime(omega, 1.0) == "polarized"
    assert result.m_staggered == pytest.approx(0.0, abs=TOL)
    assert result.m_uniform == pytest.approx(0.0, abs=TOL)
    assert result.m_transverse == pytest.approx(1.0, abs=TOL)
    assert result.theta_A == pytest.approx(math.pi / 2, abs=1e-7)
    assert result.theta_B == pytest.approx(math.pi / 2, abs=1e-7)


def test_regime_classification():
    assert classify_regime(0.0, 1.0) == "neel"
    assert classify_regime(2.999, 1.0) == "neel"
    assert classify_regime(3.0, 1.0) == "critical"
    assert classify_regime(3.001, 1.0) == "polarized"


# ---------------------------------------------------------------------------
# Numeric vs. analytic (PRD Sec. 4.4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("omega_over_J", [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 2.9, 3.0, 3.5, 5.0])
def test_numeric_solution_matches_the_analytic_one_at_h_zero(omega_over_J):
    """PRD Sec. 4.4: |m_numeric - m_analytic| below tolerance across Omega/J."""
    J = 1.0
    numeric = solve_saddle_point(J=J, h=0.0, Omega=omega_over_J * J)
    analytic = analytic_saddle_point_h0(J, omega_over_J * J)
    assert abs(numeric.m_staggered - analytic.m_staggered) < 1e-7
    assert abs(numeric.m_uniform - analytic.m_uniform) < 1e-7
    assert abs(numeric.m_transverse - analytic.m_transverse) < 1e-7
    assert abs(numeric.energy - analytic.energy) < 1e-10


@pytest.mark.parametrize("omega", [0.0, 0.7, 1.5, 2.5, 2.99])
def test_analytic_solution_reproduces_equations_25_to_28(omega):
    """The closed-form h = 0 saddle point and the constraint m_s^2 + m_x^2 = 1."""
    J, z = 1.0, 3
    result = analytic_saddle_point_h0(J, omega, z)
    s = omega / (z * J)
    assert math.sin(result.theta_A) == pytest.approx(s, abs=1e-14)  # sin(theta) = Omega/zJ
    assert result.m_staggered == pytest.approx(math.sqrt(1.0 - s**2), abs=1e-14)  # closed-form h = 0 order parameter
    assert result.m_transverse == pytest.approx(s, abs=1e-14)  # m_x = sin(theta)
    assert result.m_staggered**2 + result.m_transverse**2 == pytest.approx(1.0, abs=1e-14)  # (29)
    assert result.m_uniform == pytest.approx(0.0, abs=1e-14)


def test_analytic_energy_matches_equation_23():
    """eps_AF(theta) = -(zJ/2) cos^2(theta) - Omega sin(theta)."""
    J, z = 1.0, 3
    for omega in (0.0, 0.9, 2.0, 2.8):
        result = analytic_saddle_point_h0(J, omega, z)
        theta = result.theta_A
        expected = -0.5 * z * J * math.cos(theta) ** 2 - omega * math.sin(theta)
        assert result.energy == pytest.approx(expected, abs=1e-14)


def test_saddle_point_residuals_vanish_on_the_solution():
    for h in (0.0, 0.4, -1.2, 2.0):
        for omega in (0.0, 1.0, 2.5, 4.0):
            result = solve_saddle_point(J=1.0, h=h, Omega=omega)
            r_A, r_B = saddle_point_residuals(
                result.theta_A, result.theta_B, 1.0, h, omega, 3
            )
            assert abs(float(r_A)) < 1e-9
            assert abs(float(r_B)) < 1e-9
            assert result.residual < 1e-9


def test_solution_is_a_local_minimum_of_the_classical_energy():
    """The returned angles must minimise the classical energy eps_cl, not merely be stationary."""
    rng = np.random.default_rng(2026)
    for h in (0.0, 0.5, 1.5):
        for omega in (0.5, 2.0, 3.5):
            result = solve_saddle_point(J=1.0, h=h, Omega=omega)
            assert result.is_local_minimum
            base = result.energy
            for _ in range(50):
                da, db = rng.normal(scale=0.05, size=2)
                perturbed = float(
                    classical_energy(result.theta_A + da, result.theta_B + db, 1.0, h, omega, 3)
                )
                assert perturbed >= base - 1e-12


def test_staggered_magnetization_sign_convention_is_non_negative():
    for h in (0.0, 0.3, -0.3, 1.0):
        for omega in (0.0, 1.0, 2.0):
            assert solve_saddle_point(J=1.0, h=h, Omega=omega).m_staggered >= -1e-12


def test_uniform_magnetization_follows_the_longitudinal_field():
    """At Omega = 0 a longitudinal field must polarize the system along its sign."""
    positive = solve_saddle_point(J=1.0, h=4.0, Omega=0.1)
    negative = solve_saddle_point(J=1.0, h=-4.0, Omega=0.1)
    assert positive.m_uniform > 0.9
    assert negative.m_uniform < -0.9


def test_initial_guess_is_accepted_and_restricted_search_works():
    seeded = solve_saddle_point(J=1.0, h=0.0, Omega=1.5, initial_guess=(0.5, 2.6), coarse_grid=0)
    reference = analytic_saddle_point_h0(1.0, 1.5)
    assert seeded.m_staggered == pytest.approx(reference.m_staggered, abs=1e-7)
    with pytest.raises(ValueError):
        solve_saddle_point(J=1.0, Omega=1.0, initial_guess=None, coarse_grid=0)


def test_analytic_scan_requires_zero_longitudinal_field():
    with pytest.raises(ValueError):
        scan_transverse_field(J=1.0, h=0.5, method="analytic")


# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------


def test_transverse_field_scan_reproduces_the_transition():
    scan = scan_transverse_field(J=1.0, h=0.0, points=61, omega_min=0.0, omega_max=4.5)
    assert scan.converged.all()
    assert np.nanmax(np.abs(scan.m_staggered - scan.m_staggered_analytic)) < 1e-6
    assert scan.critical_field == pytest.approx(3.0)
    assert scan.estimated_critical_field(threshold=1e-4) == pytest.approx(3.0, abs=0.1)
    # m_s decreases monotonically, m_x increases monotonically.
    assert np.all(np.diff(scan.m_staggered) <= 1e-9)
    assert np.all(np.diff(scan.m_transverse) >= -1e-9)


def test_transverse_field_scan_uniform_component_vanishes_at_h_zero():
    scan = scan_transverse_field(J=1.0, h=0.0, points=31, omega_max=4.0)
    np.testing.assert_allclose(scan.m_uniform, 0.0, atol=1e-7)


def test_analytic_and_numeric_scans_agree():
    """Numeric and closed-form sweeps agree; the critical point is the loose spot.

    Exactly at ``Omega = zJ`` the h = 0 classical energy is quartic in the canting,
    ``eps = -3J + (J/2) delta^4`` with ``m_s = delta``, so an energy resolved to
    ``~1e-16`` only pins ``m_s`` to ``~1e-4``.  The tolerance below reflects that
    intrinsic limit, not a defect of the solver; everywhere else the agreement is
    at the ``1e-9`` level.
    """
    omegas = np.linspace(0.0, 4.0, 21)
    numeric = scan_transverse_field(J=1.0, h=0.0, omega_values=omegas, method="numeric")
    analytic = scan_transverse_field(J=1.0, h=0.0, omega_values=omegas, method="analytic")
    np.testing.assert_allclose(numeric.m_staggered, analytic.m_staggered, atol=1e-4)
    np.testing.assert_allclose(numeric.energy, analytic.energy, atol=1e-10)

    away_from_critical = np.abs(omegas - 3.0) > 1e-9
    np.testing.assert_allclose(
        numeric.m_staggered[away_from_critical],
        analytic.m_staggered[away_from_critical],
        atol=1e-9,
    )


def test_scan_rejects_negative_fields_and_empty_input():
    with pytest.raises(ValueError):
        scan_transverse_field(omega_values=[-1.0])
    with pytest.raises(ValueError):
        scan_transverse_field(omega_values=[])


def test_scan_metadata_is_reproducible():
    scan = scan_transverse_field(J=2.0, h=0.0, points=5, omega_max=6.0)
    assert scan.J == 2.0 and scan.z == 3
    assert scan.metadata["critical_field_analytic"] == pytest.approx(6.0)
    df = scan.to_dataframe()
    assert list(df.columns)[:2] == ["Omega", "Omega_over_J"]


# ---------------------------------------------------------------------------
# Finite-h instability line
# ---------------------------------------------------------------------------


def test_instability_line_endpoints():
    """The line runs from (3J, 0) to (0, 3J)."""
    line = instability_line(J=1.0, z=3, points=51)
    assert line.h_c[0] == pytest.approx(3.0, abs=1e-12)
    assert line.Omega_c[0] == pytest.approx(0.0, abs=1e-12)
    assert line.h_c[-1] == pytest.approx(0.0, abs=1e-12)
    assert line.Omega_c[-1] == pytest.approx(3.0, abs=1e-12)


def test_instability_line_satisfies_equation_39():
    """h_c/(zJ) = [1 + (Omega_c/zJ)^(2/3)] sqrt(1 - (Omega_c/zJ)^(2/3))."""
    J, z = 1.0, 3
    line = instability_line(J=J, z=z, points=101)
    ratio = line.Omega_c / (z * J)
    predicted = (1.0 + ratio ** (2.0 / 3.0)) * np.sqrt(
        np.clip(1.0 - ratio ** (2.0 / 3.0), 0.0, None)
    )
    np.testing.assert_allclose(line.h_c / (z * J), predicted, atol=1e-10)


def test_instability_line_satisfies_the_hessian_condition():
    """On the line the antisymmetric Hessian eigenvalue of the uniform solution vanishes."""
    J, z = 1.0, 3
    line = instability_line(J=J, z=z, points=41)
    for s, h_c, omega_c in zip(line.s, line.h_c, line.Omega_c):
        theta = math.asin(min(float(s), 1.0))
        value = antisymmetric_hessian_eigenvalue(theta, J, float(h_c), float(omega_c), z)
        assert value == pytest.approx(0.0, abs=1e-12)


def test_instability_line_uniform_solution_satisfies_equation_34():
    """On the line the uniform state solves s (h - zJ c) = Omega c."""
    J, z = 1.0, 3
    line = instability_line(J=J, z=z, points=41)
    for s, h_c, omega_c in zip(line.s, line.h_c, line.Omega_c):
        s_val = float(s)
        c_val = math.sqrt(max(0.0, 1.0 - s_val**2))
        lhs = s_val * (float(h_c) - z * J * c_val)
        rhs = float(omega_c) * c_val
        assert lhs == pytest.approx(rhs, abs=1e-12)
