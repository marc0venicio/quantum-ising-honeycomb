"""Brillouin-zone sampling and high-symmetry paths.

Discretisation convention
-------------------------
The Brillouin zone of the honeycomb lattice is a hexagon, but every quantity
integrated in this project (the dispersions of article Eq. (56)) is periodic
under reciprocal-lattice translations.  The integral over the hexagon is
therefore equal to the integral over the primitive parallelogram spanned by
``b_1`` and ``b_2``, which has the same area ``A_BZ``.  We sample that
parallelogram with a uniform Monkhorst-Pack grid

.. math::

    \\mathbf k_{ij} = \\frac{i + \\tfrac12 \\sigma}{N}\\mathbf b_1
                    + \\frac{j + \\tfrac12 \\sigma}{N}\\mathbf b_2,
    \\qquad i, j = 0, \\dots, N-1,

with ``sigma = 1`` for the shifted grid (default) and ``sigma = 0`` for the
Gamma-centred grid.  All ``N^2`` points carry equal weight ``1 / N^2``, so that

.. math::

    \\langle X \\rangle_{\\rm BZ}
        = \\frac{1}{A_{\\rm BZ}} \\int_{\\rm BZ} d^2k\\, X(\\mathbf k)
        \\;\\simeq\\; \\frac{1}{N^2} \\sum_{ij} X(\\mathbf k_{ij}),

which is exactly the replacement of article Eq. (84) at finite ``N_c = N^2``.

The shifted grid is the default because at the quantum critical point the lower
branch vanishes at ``Gamma`` (article Eq. (67)) and the thermal integrand
``ln(1 - e^{-beta omega})`` has an integrable logarithmic singularity there; a
Gamma-centred grid would evaluate it exactly on the singular point.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from .honeycomb import HoneycombLattice

__all__ = ["BrillouinZoneGrid", "HighSymmetryPath", "high_symmetry_path", "monkhorst_pack_grid"]


@dataclass(frozen=True, slots=True)
class BrillouinZoneGrid:
    """A uniform sample of the Brillouin zone.

    Attributes
    ----------
    k_points:
        ``(N**2, 2)`` array of Cartesian k-vectors.
    weights:
        ``(N**2,)`` array of normalised weights summing to one.
    grid_size:
        Linear grid size ``N``.
    shifted:
        Whether the Monkhorst-Pack half-step shift was applied.
    """

    k_points: NDArray[np.float64]
    weights: NDArray[np.float64]
    grid_size: int
    shifted: bool

    def __len__(self) -> int:
        return int(self.k_points.shape[0])


def monkhorst_pack_grid(
    lattice: HoneycombLattice, grid_size: int = 200, shifted: bool = True
) -> BrillouinZoneGrid:
    """Build the uniform grid described in the module docstring.

    Parameters
    ----------
    lattice:
        Provides the reciprocal basis.
    grid_size:
        Linear size ``N``; the grid holds ``N**2`` points.
    shifted:
        Apply the half-step Monkhorst-Pack shift (recommended, see module
        docstring).
    """
    if grid_size <= 0:
        raise ValueError(f"grid_size must be a positive integer, got {grid_size!r}")
    b1, b2 = lattice.reciprocal_vectors()
    offset = 0.5 if shifted else 0.0
    frac = (np.arange(grid_size, dtype=float) + offset) / grid_size
    f1, f2 = np.meshgrid(frac, frac, indexing="ij")
    k_points = f1.reshape(-1, 1) * b1 + f2.reshape(-1, 1) * b2
    weights = np.full(grid_size**2, 1.0 / grid_size**2, dtype=float)
    return BrillouinZoneGrid(
        k_points=k_points, weights=weights, grid_size=int(grid_size), shifted=bool(shifted)
    )


@dataclass(frozen=True, slots=True)
class HighSymmetryPath:
    """A piecewise-linear path through reciprocal space.

    Attributes
    ----------
    k_points:
        ``(M, 2)`` Cartesian k-vectors along the path.
    distances:
        ``(M,)`` cumulative Euclidean path length, used as the abscissa of a
        band plot.
    labels:
        Names of the corner points, in order.
    tick_positions:
        Values of ``distances`` at which each label sits.
    """

    k_points: NDArray[np.float64]
    distances: NDArray[np.float64]
    labels: tuple[str, ...]
    tick_positions: NDArray[np.float64]


def high_symmetry_path(
    lattice: HoneycombLattice,
    points: Sequence[str] = ("Gamma", "K", "M", "Gamma"),
    points_per_segment: int = 200,
) -> HighSymmetryPath:
    """Generate the path ``Gamma -> K -> M -> Gamma`` (or any other corner list).

    Each segment is sampled with ``points_per_segment`` points; the shared
    endpoint between consecutive segments is emitted only once, so the total
    number of points is ``1 + n_segments * (points_per_segment - 1)``.

    Parameters
    ----------
    lattice:
        Supplies the high-symmetry points (``Gamma``, ``K``, ``Kprime``, ``M``).
    points:
        Sequence of labels; at least two.
    points_per_segment:
        Number of samples per segment, at least two.
    """
    if len(points) < 2:
        raise ValueError("a path needs at least two high-symmetry points")
    if points_per_segment < 2:
        raise ValueError("points_per_segment must be at least 2")

    special = lattice.high_symmetry_points()
    unknown = [p for p in points if p not in special]
    if unknown:
        raise KeyError(f"unknown high-symmetry point(s) {unknown}; available: {sorted(special)}")

    corners = [special[p] for p in points]
    k_chunks: list[NDArray[np.float64]] = [corners[0].reshape(1, 2)]
    for start, end in zip(corners[:-1], corners[1:]):
        t = np.linspace(0.0, 1.0, points_per_segment)[1:].reshape(-1, 1)
        k_chunks.append(start + t * (end - start))
    k_points = np.concatenate(k_chunks, axis=0)

    steps = np.linalg.norm(np.diff(k_points, axis=0), axis=1)
    distances = np.concatenate([[0.0], np.cumsum(steps)])

    tick_indices = [0]
    for i in range(len(corners) - 1):
        tick_indices.append(1 + (i + 1) * (points_per_segment - 1) - 1)
    tick_positions = distances[np.asarray(tick_indices, dtype=int)]

    return HighSymmetryPath(
        k_points=k_points,
        distances=distances,
        labels=tuple(points),
        tick_positions=tick_positions,
    )
