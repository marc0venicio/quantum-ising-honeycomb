"""Structure factor gamma_k (PRD Sec. 6.5, minimum tests 2 and 3).

Article Eq. (53) and its properties, Eqs. (54)-(55).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from qih.lattice import HoneycombLattice

ATOL = 1e-10


@pytest.fixture
def lattice() -> HoneycombLattice:
    return HoneycombLattice(lattice_constant=1.0)


def test_gamma_at_gamma_point_is_three(lattice):
    """Minimum test 2: |gamma_Gamma| = 3, article Eq. (54)."""
    value = lattice.structure_factor(lattice.gamma_point())
    assert abs(value) == pytest.approx(3.0, abs=ATOL)
    assert value.real == pytest.approx(3.0, abs=ATOL)
    assert value.imag == pytest.approx(0.0, abs=ATOL)


def test_gamma_at_K_and_Kprime_vanishes(lattice):
    """Minimum test 3: |gamma_K| = |gamma_K'| = 0, article Eq. (55)."""
    assert lattice.structure_factor_magnitude(lattice.k_point()) == pytest.approx(0.0, abs=ATOL)
    assert lattice.structure_factor_magnitude(lattice.k_prime_point()) == pytest.approx(
        0.0, abs=ATOL
    )


def test_gamma_at_M_point_has_unit_modulus(lattice):
    """With the convention of Eqs. (50)-(52) the edge midpoint gives |gamma_M| = 1."""
    assert lattice.structure_factor_magnitude(lattice.m_point()) == pytest.approx(1.0, abs=ATOL)


def test_structure_factor_returns_a_complex_number(lattice):
    value = lattice.structure_factor(np.array([0.3, -0.2]))
    assert isinstance(value, complex)


def test_two_argument_and_vector_forms_agree(lattice):
    k = np.array([[0.0, 0.0], [0.4, 1.1], [-0.7, 0.2]])
    from_vectors = lattice.structure_factor(k)
    from_components = lattice.structure_factor(k[:, 0], k[:, 1])
    np.testing.assert_allclose(from_vectors, from_components, atol=1e-14)


def test_structure_factor_magnitude_is_reciprocal_lattice_periodic(lattice):
    """``|gamma|`` is strictly periodic; ``gamma`` itself only up to a global phase.

    The ``delta`` vectors are not lattice translations, so a shift by ``G``
    multiplies ``gamma`` by ``exp(i G . delta_1)`` — the same factor for all three
    terms.  Only ``|gamma|`` enters the spectrum of Eq. (56).
    """
    rng = np.random.default_rng(20260830)
    k = rng.normal(size=(25, 2)) * 2.0
    b1, b2 = lattice.reciprocal_vectors()
    reference = lattice.structure_factor(k)
    for shift in (b1, b2, b1 + b2, -3 * b1 + 2 * b2):
        shifted = lattice.structure_factor(k + shift)
        np.testing.assert_allclose(np.abs(shifted), np.abs(reference), atol=1e-9)
        # The phase is k-independent.
        nonzero = np.abs(reference) > 1e-6
        phases = shifted[nonzero] / reference[nonzero]
        np.testing.assert_allclose(phases, phases[0], atol=1e-9)


def test_gamma_of_minus_k_is_the_conjugate(lattice):
    rng = np.random.default_rng(7)
    k = rng.normal(size=(20, 2))
    np.testing.assert_allclose(
        lattice.structure_factor(-k), np.conjugate(lattice.structure_factor(k)), atol=1e-12
    )


def test_magnitude_never_exceeds_the_coordination_number(lattice):
    rng = np.random.default_rng(11)
    k = rng.normal(size=(500, 2)) * 5.0
    assert np.max(lattice.structure_factor_magnitude(k)) <= 3.0 + 1e-12


def test_small_k_expansion_near_gamma(lattice):
    """Article Eq. (73): |gamma_k| ~ 3 - (3 a^2 / 4) k^2 near Gamma."""
    a = lattice.lattice_constant
    for magnitude in (1e-3, 5e-4):
        for angle in (0.0, 0.7, 2.1):
            k = magnitude * np.array([math.cos(angle), math.sin(angle)])
            predicted = 3.0 - 0.75 * a**2 * magnitude**2
            actual = float(lattice.structure_factor_magnitude(k))
            assert actual == pytest.approx(predicted, abs=1e-9)


def test_linear_vanishing_around_K(lattice):
    """Article Eq. (72): |gamma_{K+q}| grows linearly in |q| around K."""
    K = lattice.k_point()
    magnitudes = np.array([1e-4, 2e-4, 4e-4])
    values = np.array(
        [float(lattice.structure_factor_magnitude(K + np.array([q, 0.0]))) for q in magnitudes]
    )
    ratios = values / magnitudes
    np.testing.assert_allclose(ratios, ratios[0], rtol=1e-3)


def test_scaling_with_the_lattice_constant():
    """gamma depends on k only through k*a, so K scales as 1/a and gamma stays zero."""
    for a in (0.5, 1.0, 2.0):
        lat = HoneycombLattice(a)
        assert lat.structure_factor_magnitude(lat.k_point()) == pytest.approx(0.0, abs=ATOL)
        assert lat.structure_factor_magnitude(lat.gamma_point()) == pytest.approx(3.0, abs=ATOL)
        assert lat.structure_factor_magnitude(lat.m_point()) == pytest.approx(1.0, abs=ATOL)
