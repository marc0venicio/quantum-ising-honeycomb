"""One-site-cluster effective-field theory (``qih.eft``).

Ground state: Neto & de Sousa, Phys. Lett. A 330, 322 (2004), Eqs. (9)-(16).
Finite temperature: Neto et al., Physica B 742, 419323 (2026), Appendices A-B.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qih.eft import (
    critical_longitudinal_field,
    critical_temperature,
    critical_transverse_field_eft,
    eft_coefficients,
    eft_coefficients_t,
    ground_state_magnetizations,
    internal_energy,
    one_site_function,
    one_site_function_t0,
    operator_expansion,
    phase_boundary,
    shift_weights,
    solve_magnetizations,
    symmetric_fixed_point,
    thermodynamic_curves_eft,
    x0,
    x1,
)
from qih.saddle_point import instability_line

J = 1.0


# ---------------------------------------------------------------------------
# Differential-operator expansion, PLA Eq. (11)
# ---------------------------------------------------------------------------


def test_shift_weights_reproduce_the_hand_expansion_for_z3():
    # cosh^2 sinh = (u^3 + u - u^-1 - u^-3)/8
    n, w = shift_weights(3, 1)
    np.testing.assert_array_equal(n, [-3, -1, 1, 3])
    np.testing.assert_allclose(w, [-1 / 8, -1 / 8, 1 / 8, 1 / 8])
    # sinh^3 = (u^3 - 3u + 3u^-1 - u^-3)/8
    n, w = shift_weights(3, 3)
    np.testing.assert_allclose(w, [-1 / 8, 3 / 8, -3 / 8, 1 / 8])


@pytest.mark.parametrize("z", [3, 4])
def test_operator_products_act_correctly_on_the_identity(z):
    """``alpha^{z-p} beta^p 1 = 1`` for ``p = 0`` and ``0`` for ``p >= 1`` (``sinh(0) = 0``)."""
    exp = operator_expansion(z)
    A = exp.coefficients(lambda x: np.ones_like(x), J)
    assert A[0] == pytest.approx(1.0)
    np.testing.assert_allclose(A[1:], 0.0, atol=1e-15)


def test_coefficients_vanish_for_even_p_at_h0():
    """At ``H = 0`` ``F_0`` is odd, so only odd ``p`` survive (and ``m_0 = 0`` solves Eq. (15))."""
    A = eft_coefficients(0.0, 1.0, J, 3)
    assert A[0] == pytest.approx(0.0, abs=1e-15)
    assert A[2] == pytest.approx(0.0, abs=1e-15)
    # A_1 = (3/4)[F(3J) + F(J)] < -1 inside the ordered phase (Omega < Omega_c);
    # A_3 = (1/4)[F(3J) - 3F(J)] changes sign with Omega (negative at Omega = 0).
    assert A[1] < -1.0
    assert A[3] == pytest.approx(0.25 * (-3 / math.sqrt(10) + 3 / math.sqrt(2)))
    # Omega = 0 (F_0 = sign(H - x)): A_3 = +1/2 at H = 0 and -1/4 for J < H < 3J.
    assert eft_coefficients(0.0, 0.0, J, 3)[3] == pytest.approx(0.5)
    assert eft_coefficients(2.0, 0.0, J, 3)[3] == pytest.approx(-0.25)


def test_x1_is_minus_the_derivative_of_x0():
    """PLA Eq. (14): ``X_1 = -dX_0/dm_0`` (sign fixed by ``m_B = m_0 - m_s``)."""
    A = eft_coefficients(1.0, 0.7, J, 3)
    m0, d = 0.3, 1e-6
    numeric = (x0(m0 + d, A) - x0(m0 - d, A)) / (2 * d)
    assert x1(m0, A) == pytest.approx(-numeric, rel=1e-7)


def test_linearisation_sign_convention_from_the_coupled_equations():
    """``m_A = X_0 + X_1 m_s`` follows from ``m_A = sum A_p m_B^p`` with ``m_B = m_0 - m_s``."""
    A = eft_coefficients(0.5, 1.2, J, 3)
    m0, ms = 0.2, 1e-4
    m_A_exact = x0(m0 - ms, A)
    assert m_A_exact == pytest.approx(x0(m0, A) + x1(m0, A) * ms, abs=1e-7)


# ---------------------------------------------------------------------------
# Critical points on the axes, PLA text
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("z, published", [(3, 1.829), (4, 2.751)])
def test_critical_transverse_field_matches_pla_to_three_decimals(z, published):
    # PLA quotes 1.829 and 2.751; the exact roots are 1.82968 and 2.75103 (their
    # z = 3 value is truncated rather than rounded), hence the 1e-3 tolerance.
    assert critical_transverse_field_eft(J, z) == pytest.approx(published, abs=1e-3)


def test_critical_transverse_field_closed_form_z3():
    """``(3/4)[3/sqrt(d^2+9) + 1/sqrt(d^2+1)] = 1`` at ``d = Omega_c/J``."""
    d = critical_transverse_field_eft(J, 3)
    assert 0.75 * (3 / math.sqrt(d * d + 9) + 1 / math.sqrt(d * d + 1)) == pytest.approx(1.0, abs=1e-12)


def test_mean_field_endpoints_for_comparison():
    line = instability_line(J, 3)
    assert critical_longitudinal_field(J, 3) == pytest.approx(3.0)
    assert line.Omega_c[-1] == pytest.approx(3.0) and line.h_c[-1] == pytest.approx(0.0)
    assert line.Omega_c[0] == pytest.approx(0.0) and line.h_c[0] == pytest.approx(3.0)
    assert float(np.max(line.h_c)) > 3.0  # the mean-field line is reentrant


# ---------------------------------------------------------------------------
# Phase boundary, PLA Eqs. (15)-(16)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def boundary_z3():
    return phase_boundary(J, 3, step=0.01)


def test_boundary_endpoints_z3(boundary_z3):
    b = boundary_z3
    assert b.H_c[0] == pytest.approx(0.0) and b.Omega_c[0] == pytest.approx(1.8297, abs=1e-4)
    assert b.Omega_c[-1] == pytest.approx(0.0)
    assert b.H_c[-1] == pytest.approx(3.0, abs=2e-3)  # H_c(Omega -> 0) = zJ
    assert b.m0[0] == pytest.approx(0.0)
    assert b.m0[-1] == pytest.approx(0.5, abs=1e-4)  # analytic Omega -> 0 limit


def test_boundary_satisfies_both_conditions(boundary_z3):
    b = boundary_z3
    assert np.nanmax(b.residual) < 1e-9
    i = b.H_c.size // 2
    A = eft_coefficients(b.H_c[i], b.Omega_c[i], J, 3)
    assert x0(b.m0[i], A) == pytest.approx(b.m0[i], abs=1e-9)
    assert x1(b.m0[i], A) == pytest.approx(1.0, abs=1e-9)


def test_boundary_shape_z3_is_monotonic_not_reentrant(boundary_z3):
    """For z = 3 the EFT line is monotonic: H_c -> zJ from below as Omega -> 0."""
    b = boundary_z3
    assert np.all(np.diff(b.Omega_c) < 0.0)
    assert np.all(np.diff(b.H_c) > 0.0)
    assert np.all(b.H_c <= 3.0 * (1 + 1e-9))
    assert not b.is_reentrant()
    # Analytic asymptote H_c = zJ - 0.1884 Omega near Omega -> 0 (m_0 = 1/2).
    small = (b.Omega_c > 0.01) & (b.Omega_c < 0.1)
    slope = (b.H_c[small] - 3.0) / b.Omega_c[small]
    np.testing.assert_allclose(slope, -0.1884, atol=3e-3)


def test_boundary_z4_is_mildly_reentrant():
    b = phase_boundary(J, 4, step=0.01)
    assert b.Omega_c[0] == pytest.approx(2.7510, abs=1e-4)
    assert b.H_c[-1] == pytest.approx(4.0, abs=2e-3)
    assert b.is_reentrant()
    assert b.h_c_max == pytest.approx(4.0034, abs=5e-4)


# ---------------------------------------------------------------------------
# Ground-state magnetizations, PLA Eqs. (9)-(10)
# ---------------------------------------------------------------------------


def test_ground_state_h0_closed_form():
    """At ``H = 0``: ``m_s^2 = (-1 - A_1)/A_3`` from ``m_A = -m_B``."""
    A = eft_coefficients(0.0, 1.0, J, 3)
    g = ground_state_magnetizations(0.0, 1.0, J, 3)
    assert g.m_B == pytest.approx(-g.m_A, abs=1e-12)
    assert g.m_staggered == pytest.approx(math.sqrt((-1.0 - A[1]) / A[3]), rel=1e-10)
    assert g.ordered


def test_ground_state_is_paramagnetic_outside_the_line(boundary_z3):
    assert not ground_state_magnetizations(0.0, 1.9, J, 3).ordered
    assert not ground_state_magnetizations(3.2, 0.3, J, 3).ordered
    # Just inside / outside the line at Omega = 1.
    b = boundary_z3
    h_line = float(np.interp(1.0, b.Omega_c[::-1], b.H_c[::-1]))
    assert ground_state_magnetizations(h_line - 0.02, 1.0, J, 3).ordered
    assert not ground_state_magnetizations(h_line + 0.02, 1.0, J, 3).ordered


def test_symmetric_fixed_point_solves_eq15():
    A = eft_coefficients(1.5, 0.8, J, 3)
    m0 = symmetric_fixed_point(A)
    assert x0(m0, A) == pytest.approx(m0, abs=1e-12)


# ---------------------------------------------------------------------------
# Finite temperature, Physica B 742 (2026)
# ---------------------------------------------------------------------------


def test_finite_temperature_function_reduces_to_t0():
    x = np.array([-3.0, -1.0, 1.0, 3.0])
    np.testing.assert_allclose(one_site_function(x, 0.4, 0.9, 0.0), one_site_function_t0(x, 0.4, 0.9))
    np.testing.assert_allclose(one_site_function(x, 0.4, 0.9, 1e-3), one_site_function_t0(x, 0.4, 0.9), atol=1e-12)
    np.testing.assert_allclose(eft_coefficients_t(0.0, 0.4, 0.9, J, 3), eft_coefficients(0.4, 0.9, J, 3))


PUBLISHED_TC = {0.0: 2.110, 0.2: 2.101, 0.4: 2.075, 0.6: 2.035, 0.8: 1.975, 1.0: 1.890}


@pytest.mark.parametrize("delta, tc", list(PUBLISHED_TC.items()))
def test_critical_temperature_table_1(delta, tc):
    """Physica B Table 1 (``h = 0``).  Their numbers are quoted to 3 decimals and
    include a ~0.3% offset from the exact root of ``Delta = -1`` (they also
    quote 2.104 as the 'previous EFT' value at ``delta = 0``, which is what
    the exact root gives)."""
    assert critical_temperature(0.0, delta, J, 3) == pytest.approx(tc, rel=4e-3)


def test_critical_temperature_closed_form_h0():
    """``(3/4)[3 tanh(b r3)/r3 + tanh(b r1)/r1] = 1``, ``r_k = sqrt(delta^2 + k^2)``."""
    delta = 0.6
    tc = critical_temperature(0.0, delta, J, 3)
    r3, r1 = math.sqrt(delta**2 + 9), math.sqrt(delta**2 + 1)
    assert 0.75 * (3 * math.tanh(r3 / tc) / r3 + math.tanh(r1 / tc) / r1) == pytest.approx(1.0, abs=1e-10)


def test_critical_temperature_decreases_with_the_transverse_field():
    tcs = [critical_temperature(0.0, d, J, 3) for d in (0.0, 0.5, 1.0, 1.5)]
    assert all(np.diff(tcs) < 0.0)
    assert critical_temperature(0.2, 1.0, J, 3) == pytest.approx(1.880, abs=2e-3)
    assert critical_temperature(1.4, 0.88, J, 3) == pytest.approx(1.652, abs=2e-3)


def test_solve_magnetizations_branches():
    low = solve_magnetizations(0.5, 0.0, 0.0, J, 3)
    # m_s = 1 - O(1 - tanh(3J/T)) = 1 - 1.2e-5 at T = 0.5 J
    assert low.ordered and low.m_staggered == pytest.approx(1.0, abs=1e-4) and low.m_uniform == pytest.approx(0.0, abs=1e-12)
    assert solve_magnetizations(0.1, 0.0, 0.0, J, 3).m_staggered == pytest.approx(1.0, abs=1e-12)
    high = solve_magnetizations(3.0, 0.0, 0.0, J, 3)
    assert not high.ordered and high.m_staggered == pytest.approx(0.0, abs=1e-12)
    # staggered field selects the branch continuously connected to the seed
    pos = solve_magnetizations(1.0, 0.0, 0.5, J, 3, H_s=1e-3)
    neg = solve_magnetizations(1.0, 0.0, 0.5, J, 3, H_s=-1e-3, seed=(pos.m_A, pos.m_B))
    assert pos.m_staggered > neg.m_staggered > 0.0


def test_internal_energy_conventions_at_t0():
    st = solve_magnetizations(0.0, 0.0, 0.0, J, 3)
    u, u_cluster, m_x = internal_energy(st)
    assert u == pytest.approx(-1.5)  # -zJ/2 per site, bonds counted once
    assert u_cluster == pytest.approx(-3.0)  # Physica B Eq. (B.5), bonds counted twice
    assert m_x == pytest.approx(0.0)


def test_eft_curves_h0_delta0():
    c = thermodynamic_curves_eft(0.0, 0.0, J, 3, points=40, t_min=0.1, t_max=3.0)
    assert c.T_c == pytest.approx(2.1038, abs=5e-4)
    below, above = c.temperature < c.T_c - 0.05, c.temperature > c.T_c + 0.05
    assert np.all(c.m_s[below] > 0.0) and np.all(np.abs(c.m_s[above]) < 1e-10)
    assert np.all(np.diff(c.m_s[below]) <= 1e-12)  # order parameter decreases with T
    np.testing.assert_allclose(c.m, 0.0, atol=1e-10)
    assert np.all(np.diff(c.u) > 0.0)
    assert c.u[0] == pytest.approx(-1.5, abs=1e-6)
    assert c.c_v[0] == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(c.c_v_cluster, 2.0 * c.c_v, atol=1e-9)  # PhysB Fig. 7 convention
    assert np.argmax(c.chi_s) == int(np.searchsorted(c.temperature, c.T_c)) - 1 or c.chi_s[np.argmax(c.chi_s)] > 5
