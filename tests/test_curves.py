"""Thermodynamic curves on the fixed ``T = 0`` saddle point (``qih.thermodynamics.curves``)
and the staggered field ``h_s`` threaded through the CSPI stack.

Covers eps_cl, the saddle-point equations, m_s = sqrt(1 - (Omega/zJ)^2), the Gaussian
couplings, the one-loop free energy and the closed-form entropy and specific heat.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qih.lattice import HoneycombLattice
from qih.model import (
    ModelParameters,
    classical_energy,
    energy_gradient,
    energy_hessian,
    saddle_point_residuals,
)
from qih.saddle_point import analytic_saddle_point_h0, solve_saddle_point
from qih.spin_wave import fluctuation_couplings
from qih.thermodynamics import (
    BrillouinZoneIntegrator,
    build_stencil,
    entropy,
    free_energy,
    specific_heat,
    thermodynamic_curves,
    thermodynamic_point,
)

J = 1.0
Z = 3


@pytest.fixture(scope="module")
def integrator() -> BrillouinZoneIntegrator:
    return BrillouinZoneIntegrator(HoneycombLattice(), grid_size=32)


# ---------------------------------------------------------------------------
# Staggered field in the classical energy and the fluctuation couplings
# ---------------------------------------------------------------------------


def test_parameters_carry_the_staggered_field():
    assert ModelParameters().h_s == 0.0
    p = ModelParameters(J=1.0, Omega=0.5, h_s=0.3)
    assert p.h_s == 0.3 and p.as_dict()["h_s"] == 0.3
    with pytest.raises(ValueError):
        ModelParameters(h_s=float("nan"))


def test_staggered_field_is_a_sublattice_resolved_longitudinal_field():
    thA, thB, h, hs, Om = 0.4, 2.3, 0.3, 0.2, 0.7
    cA, sA, cB, sB = math.cos(thA), math.sin(thA), math.cos(thB), math.sin(thB)
    expected = 1.5 * cA * cB - 0.5 * (h + hs) * cA - 0.5 * (h - hs) * cB - 0.5 * Om * (sA + sB)
    assert classical_energy(thA, thB, J, h, Om, Z, h_s=hs) == pytest.approx(expected, abs=1e-14)
    assert classical_energy(thA, thB, J, h, Om, Z) == pytest.approx(
        classical_energy(thA, thB, J, h, Om, Z, h_s=0.0)
    )
    # gradient and residuals
    d = 1e-6
    gA, gB = energy_gradient(thA, thB, J, h, Om, Z, h_s=hs)
    fdA = (classical_energy(thA + d, thB, J, h, Om, Z, h_s=hs) - classical_energy(thA - d, thB, J, h, Om, Z, h_s=hs)) / (2 * d)
    fdB = (classical_energy(thA, thB + d, J, h, Om, Z, h_s=hs) - classical_energy(thA, thB - d, J, h, Om, Z, h_s=hs)) / (2 * d)
    assert gA == pytest.approx(fdA, abs=1e-8) and gB == pytest.approx(fdB, abs=1e-8)
    rA, rB = saddle_point_residuals(thA, thB, J, h, Om, Z, h_s=hs)
    assert rA == pytest.approx(2 * gA, abs=1e-12) and rB == pytest.approx(2 * gB, abs=1e-12)
    # hessian
    hess = energy_hessian(thA, thB, J, h, Om, Z, h_s=hs)
    gAp, gBp = energy_gradient(thA + d, thB, J, h, Om, Z, h_s=hs)
    gAm, gBm = energy_gradient(thA - d, thB, J, h, Om, Z, h_s=hs)
    assert hess[0, 0] == pytest.approx((gAp - gAm) / (2 * d), abs=1e-7)
    assert hess[1, 0] == pytest.approx((gBp - gBm) / (2 * d), abs=1e-7)
    # fluctuation couplings: alpha_A += h_s c_A, alpha_B -= h_s c_B, K unchanged
    c0 = fluctuation_couplings(thA, thB, J, h, Om, Z)
    c1 = fluctuation_couplings(thA, thB, J, h, Om, Z, h_s=hs)
    assert c1.alpha_A == pytest.approx(c0.alpha_A + hs * cA)
    assert c1.alpha_B == pytest.approx(c0.alpha_B - hs * cB)
    assert c1.K == pytest.approx(c0.K)


def test_saddle_with_staggered_field_lifts_the_neel_degeneracy():
    ref = analytic_saddle_point_h0(J, 1.0, Z)
    plus = solve_saddle_point(J, 0.0, 1.0, Z, h_s=0.05)
    minus = solve_saddle_point(J, 0.0, 1.0, Z, h_s=-0.05)
    assert plus.converged and minus.converged and plus.is_local_minimum
    assert plus.m_staggered > ref.m_staggered  # field along the order parameter
    assert minus.m_staggered == pytest.approx(-plus.m_staggered, abs=1e-9)  # no relabelling at h_s != 0
    assert minus.energy == pytest.approx(plus.energy, abs=1e-12)
    assert plus.parameters.h_s == 0.05
    # h_s = 0 path is untouched
    zero = solve_saddle_point(J, 0.0, 1.0, Z)
    assert zero.m_staggered == pytest.approx(ref.m_staggered, abs=1e-9)


def test_free_energy_uses_the_saddles_staggered_field(integrator):
    s = solve_saddle_point(J, 0.0, 1.0, Z, h_s=0.05)
    a = free_energy(J, 0.0, 1.0, 0.0, integration_config=integrator, saddle=s)
    b = free_energy(J, 0.0, 1.0, 0.0, integration_config=integrator, h_s=0.05)
    assert a.total == pytest.approx(b.total, abs=1e-12)
    assert a.classical == pytest.approx(s.energy)


# ---------------------------------------------------------------------------
# Curves on the fixed saddle point
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def curves_h0(integrator):
    return thermodynamic_curves(J, 0.0, 1.0, t_min=0.02, t_max=4.0, points=12, integration_config=integrator)


def test_saddle_level_ms_reduces_to_eq26_without_the_zero_point_term(integrator):
    c = thermodynamic_curves(J, 0.0, 1.0, [0.0], integration_config=integrator, include_zero_point=False)
    assert c.m_s_classical == pytest.approx(math.sqrt(1 - (1 / 3) ** 2), rel=1e-10)
    assert c.m_s[0] == pytest.approx(math.sqrt(1 - (1 / 3) ** 2), abs=1e-6)  # envelope theorem
    assert c.m[0] == pytest.approx(0.0, abs=1e-8)


def test_full_ms_at_t0_includes_the_zero_point_depletion(curves_h0, integrator):
    c = curves_h0
    t0 = thermodynamic_point(J, 0.0, 1.0, 0.0, integration_config=integrator)
    assert t0.m_s == pytest.approx(c.m_s_classical + c.m_s_zero_point, abs=1e-6)
    assert c.m_s_zero_point < 0.0
    # Omega = 0: flat spectrum omega = 2(zJ + h_s) on both branches, so
    # -d(zero point)/dh_s = -1 exactly cancels the classical m_s = 1.
    flat = thermodynamic_point(J, 0.0, 0.0, 0.0, integration_config=integrator)
    assert flat.m_s_classical == pytest.approx(1.0)
    assert flat.m_s_zero_point == pytest.approx(-1.0, abs=1e-6)
    assert flat.m_s == pytest.approx(0.0, abs=1e-6)


def test_uniform_magnetization_vanishes_at_h0(curves_h0):
    np.testing.assert_allclose(curves_h0.m, 0.0, atol=1e-8)
    assert curves_h0.m_classical == pytest.approx(0.0, abs=1e-12)
    assert curves_h0.m_zero_point == pytest.approx(0.0, abs=1e-8)


def test_entropy_and_specific_heat_vanish_at_low_t_and_grow(curves_h0):
    c = curves_h0
    assert c.S[0] < 1e-8 and c.c_v[0] < 1e-8  # gapped: Delta = 2 sqrt(9 - 1)
    assert np.all(np.diff(c.S) > 0.0)
    assert np.all(np.diff(c.u) > 0.0)  # u(T) increasing
    assert np.all(np.diff(c.f) < 0.0)
    assert c.u[0] == pytest.approx(c.e0, abs=1e-8)


def test_cv_is_t_times_ds_dt_and_u_is_f_plus_ts(integrator):
    T, dT = 1.5, 1e-3
    pts = thermodynamic_curves(J, 0.0, 1.0, [T - dT, T, T + dT], integration_config=integrator)
    ds_dt = (pts.S[2] - pts.S[0]) / (2 * dT)
    assert pts.c_v[1] == pytest.approx(T * ds_dt, rel=1e-5)
    df_dt = (pts.f[2] - pts.f[0]) / (2 * dT)
    assert pts.u[1] == pytest.approx(pts.f[1] - T * df_dt, rel=1e-6)
    assert pts.S[1] == pytest.approx(-df_dt, rel=1e-6)


def test_curves_agree_with_the_observables_module(curves_h0, integrator):
    c = curves_h0
    saddle = solve_saddle_point(J, 0.0, 1.0, Z)
    i = 5
    T = float(c.temperature[i])
    assert c.S[i] == pytest.approx(entropy(J, 0.0, 1.0, T, integration_config=integrator, saddle=saddle), rel=1e-12)
    assert c.c_v[i] == pytest.approx(specific_heat(J, 0.0, 1.0, T, integration_config=integrator, saddle=saddle), rel=1e-12)
    assert c.f[i] == pytest.approx(free_energy(J, 0.0, 1.0, T, integration_config=integrator, saddle=saddle).total, rel=1e-12)


def test_thermal_depletion_is_monotonic_with_no_neel_temperature(integrator):
    c = thermodynamic_curves(J, 0.0, 1.0, t_min=0.02, t_max=4.0, points=10,
                             integration_config=integrator, include_zero_point=False)
    assert np.all(np.diff(c.m_s) < 0.0)
    assert np.all(c.m_s > 0.0)  # the fixed background never loses its order


def test_chi_is_the_field_derivative_of_m(integrator):
    h, dh = 0.3, 0.01
    centre = thermodynamic_point(J, h, 1.0, 1.0, integration_config=integrator)
    plus = thermodynamic_point(J, h + dh, 1.0, 1.0, integration_config=integrator)
    minus = thermodynamic_point(J, h - dh, 1.0, 1.0, integration_config=integrator)
    assert centre.chi == pytest.approx((plus.m - minus.m) / (2 * dh), rel=5e-3)
    assert centre.m > 0.0 and centre.chi > 0.0 and centre.chi_s > 0.0


def test_stencil_lies_on_one_branch_and_point_matches_curves(integrator):
    st = build_stencil(J, 0.0, 1.0, integration_config=integrator)
    signs = {k: np.sign(s.m_staggered) for k, s in st.saddles.items()}
    assert all(v > 0 for v in signs.values())  # even the h_s < 0 point stays on the m_s > 0 branch
    assert st.saddles["hs-"].is_local_minimum
    c = thermodynamic_curves(J, 0.0, 1.0, [1.0], integration_config=integrator, stencil=st)
    p = thermodynamic_point(J, 0.0, 1.0, 1.0, integration_config=integrator, stencil=st)
    assert p.m_s == pytest.approx(c.m_s[0]) and p.chi_s == pytest.approx(c.chi_s[0])
    assert c.metadata["neel_temperature"].startswith("none")
