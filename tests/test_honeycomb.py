"""Geometry of the honeycomb lattice (PRD Sec. 6.5, minimum test 1)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from qih.lattice import HoneycombLattice, high_symmetry_path, monkhorst_pack_grid

TOL = 1e-12


@pytest.fixture
def lattice() -> HoneycombLattice:
    return HoneycombLattice(lattice_constant=1.0)


def test_coordination_number_is_three(lattice):
    """Minimum test 1 (PRD Sec. 12): z = 3, article Eq. (3)."""
    assert lattice.coordination_number == 3
    assert lattice.nearest_neighbor_vectors().shape == (3, 2)
    assert lattice.sites_per_cell == 2


def test_nearest_neighbor_vectors_match_the_article(lattice):
    """Article Eqs. (50)-(52), verbatim."""
    expected = np.array(
        [[0.0, 1.0], [math.sqrt(3) / 2, -0.5], [-math.sqrt(3) / 2, -0.5]]
    )
    np.testing.assert_allclose(lattice.nearest_neighbor_vectors(), expected, atol=TOL)


def test_nearest_neighbor_vectors_have_unit_length_and_sum_to_zero(lattice):
    deltas = lattice.nearest_neighbor_vectors()
    np.testing.assert_allclose(np.linalg.norm(deltas, axis=1), 1.0, atol=TOL)
    np.testing.assert_allclose(deltas.sum(axis=0), 0.0, atol=TOL)


def test_nearest_neighbor_vectors_are_120_degrees_apart(lattice):
    deltas = lattice.nearest_neighbor_vectors()
    for i, j in ((0, 1), (1, 2), (2, 0)):
        cosine = float(np.dot(deltas[i], deltas[j]))
        assert cosine == pytest.approx(-0.5, abs=1e-12)


def test_primitive_vectors_have_length_sqrt3(lattice):
    a1, a2 = lattice.primitive_vectors()
    assert float(np.linalg.norm(a1)) == pytest.approx(math.sqrt(3.0), abs=TOL)
    assert float(np.linalg.norm(a2)) == pytest.approx(math.sqrt(3.0), abs=TOL)


def test_unit_cell_area(lattice):
    assert lattice.unit_cell_area == pytest.approx(1.5 * math.sqrt(3.0), abs=TOL)


def test_reciprocal_vectors_are_dual_to_the_primitive_ones(lattice):
    a = lattice.primitive_vectors()
    b = lattice.reciprocal_vectors()
    np.testing.assert_allclose(b @ a.T, 2.0 * np.pi * np.eye(2), atol=1e-10)


def test_brillouin_zone_area_matches_the_cell_area(lattice):
    expected = (2.0 * np.pi) ** 2 / lattice.unit_cell_area
    assert lattice.brillouin_zone_area == pytest.approx(expected, rel=1e-12)


def test_lattice_constant_scales_real_and_reciprocal_space():
    small, big = HoneycombLattice(1.0), HoneycombLattice(2.5)
    np.testing.assert_allclose(
        big.nearest_neighbor_vectors(), 2.5 * small.nearest_neighbor_vectors(), atol=TOL
    )
    np.testing.assert_allclose(
        big.reciprocal_vectors(), small.reciprocal_vectors() / 2.5, atol=1e-12
    )


def test_invalid_lattice_constant_is_rejected():
    with pytest.raises(ValueError):
        HoneycombLattice(0.0)
    with pytest.raises(ValueError):
        HoneycombLattice(-1.0)


def test_brillouin_zone_corners_alternate_between_K_and_Kprime(lattice):
    corners = lattice.brillouin_zone_corners()
    assert corners.shape == (6, 2)
    np.testing.assert_allclose(corners[0], lattice.k_point(), atol=1e-12)
    # Every corner is a zero of gamma, article Eq. (55).
    np.testing.assert_allclose(lattice.structure_factor_magnitude(corners), 0.0, atol=1e-10)


def test_sublattice_offsets_and_bonds(lattice):
    offsets = lattice.sublattice_offsets()
    np.testing.assert_allclose(offsets["A"], [0.0, 0.0], atol=TOL)
    np.testing.assert_allclose(offsets["B"], lattice.nearest_neighbor_vectors()[0], atol=TOL)
    bonds = lattice.bonds(3, 3)
    assert len(bonds) > 0
    for start, end in bonds:
        assert float(np.linalg.norm(end - start)) == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Brillouin-zone sampling and paths
# ---------------------------------------------------------------------------


def test_monkhorst_pack_grid_shape_and_weights(lattice):
    grid = monkhorst_pack_grid(lattice, grid_size=12)
    assert grid.k_points.shape == (144, 2)
    assert float(grid.weights.sum()) == pytest.approx(1.0, abs=1e-14)


def test_shifted_grid_never_samples_gamma(lattice):
    grid = monkhorst_pack_grid(lattice, grid_size=8, shifted=True)
    assert np.min(np.linalg.norm(grid.k_points, axis=1)) > 1e-3
    unshifted = monkhorst_pack_grid(lattice, grid_size=8, shifted=False)
    assert np.min(np.linalg.norm(unshifted.k_points, axis=1)) == pytest.approx(0.0, abs=1e-14)


def test_high_symmetry_path_endpoints_and_ticks(lattice):
    path = high_symmetry_path(lattice, ("Gamma", "K", "M", "Gamma"), points_per_segment=50)
    assert path.labels == ("Gamma", "K", "M", "Gamma")
    assert path.k_points.shape == (1 + 3 * 49, 2)
    np.testing.assert_allclose(path.k_points[0], lattice.gamma_point(), atol=TOL)
    np.testing.assert_allclose(path.k_points[-1], lattice.gamma_point(), atol=1e-12)
    assert path.tick_positions.shape == (4,)
    assert path.distances[0] == 0.0
    assert np.all(np.diff(path.distances) >= -1e-15)
    # Ticks sit exactly on the corner points.
    for position, name in zip(path.tick_positions, path.labels):
        index = int(np.argmin(np.abs(path.distances - position)))
        np.testing.assert_allclose(
            path.k_points[index], lattice.high_symmetry_points()[name], atol=1e-10
        )


def test_high_symmetry_path_rejects_bad_input(lattice):
    with pytest.raises(ValueError):
        high_symmetry_path(lattice, ("Gamma",))
    with pytest.raises(ValueError):
        high_symmetry_path(lattice, ("Gamma", "K"), points_per_segment=1)
    with pytest.raises(KeyError):
        high_symmetry_path(lattice, ("Gamma", "X"))
