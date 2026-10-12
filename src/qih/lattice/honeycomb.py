"""Honeycomb lattice geometry and structure factor.

Geometric convention (fixed once and for all)
---------------------------------------------

The three nearest-neighbour vectors are taken **exactly** as in the article,
Eqs. (50)-(52):

.. math::

    \\boldsymbol\\delta_1 = a\\,(0, 1), \\qquad
    \\boldsymbol\\delta_2 = a\\left(\\tfrac{\\sqrt3}{2}, -\\tfrac12\\right), \\qquad
    \\boldsymbol\\delta_3 = a\\left(-\\tfrac{\\sqrt3}{2}, -\\tfrac12\\right),

where ``a`` is the **nearest-neighbour distance** (``lattice_constant`` in this
code), *not* the length of the primitive translation vector.  A site of
sublattice ``A`` placed at the origin has its three ``B`` neighbours at
:math:`\\boldsymbol\\delta_\\ell`.

Primitive translations connect sites of the same sublattice and are built from
differences of the ``delta`` vectors::

    a_1 = delta_1 - delta_2 = a (-sqrt(3)/2,  3/2)
    a_2 = delta_1 - delta_3 = a ( sqrt(3)/2,  3/2)

Both have length ``sqrt(3) a`` and the unit cell (area ``3*sqrt(3)/2 * a^2``)
contains **two** lattice sites, one of each sublattice.  Sublattice offsets used
for real-space plotting are ``r_A = (0, 0)`` and ``r_B = delta_1``.

Reciprocal basis, defined by ``b_i . a_j = 2 pi delta_ij``::

    b_1 = (2 pi / a) (-1/sqrt(3), 1/3)
    b_2 = (2 pi / a) ( 1/sqrt(3), 1/3)

Structure factor (article Eq. (53))
-----------------------------------

.. math::

    \\gamma_{\\mathbf k} = \\sum_{\\ell=1}^{3} e^{i \\mathbf k \\cdot \\boldsymbol\\delta_\\ell},

which satisfies :math:`|\\gamma_\\Gamma| = 3` (Eq. (54)) and
:math:`|\\gamma_K| = |\\gamma_{K'}| = 0` (Eq. (55)).  With the convention above
one also finds :math:`|\\gamma_M| = 1`.

Note on periodicity: the ``delta`` vectors are *not* lattice translations, so
under a reciprocal-lattice shift ``gamma`` picks up a global phase,
:math:`\\gamma_{\\mathbf k + \\mathbf G} = e^{i\\mathbf G\\cdot\\boldsymbol\\delta_1}
\\gamma_{\\mathbf k}` (the three phases ``G . delta_l`` coincide modulo
:math:`2\\pi`).  That phase is a basis-convention artefact; the **modulus**
:math:`|\\gamma_{\\mathbf k}|` is strictly periodic, and only the modulus enters
the spectrum of Eq. (56).

Units
-----
Real-space vectors are in units of the nearest-neighbour distance ``a`` times
whatever unit the user assigns to ``lattice_constant``; reciprocal vectors carry
the inverse unit.  ``gamma`` is dimensionless.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["HoneycombLattice"]

_SQRT3 = math.sqrt(3.0)


def _as_kpoints(k: ArrayLike) -> tuple[NDArray[np.float64], bool]:
    """Normalise ``k`` to shape ``(N, 2)``; report whether input was a single point."""
    arr = np.asarray(k, dtype=float)
    if arr.ndim == 1:
        if arr.shape[0] != 2:
            raise ValueError(f"a single k-point must have 2 components, got shape {arr.shape}")
        return arr.reshape(1, 2), True
    if arr.ndim == 2 and arr.shape[-1] == 2:
        return arr, False
    raise ValueError(f"k must have shape (2,) or (N, 2), got {arr.shape}")


@dataclass(frozen=True, slots=True)
class HoneycombLattice:
    """Bipartite honeycomb lattice with coordination number ``z = 3``.

    Parameters
    ----------
    lattice_constant:
        Nearest-neighbour distance ``a`` (article Eqs. (50)-(52)).
    """

    lattice_constant: float = 1.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.lattice_constant) or self.lattice_constant <= 0.0:
            raise ValueError(
                f"lattice_constant must be finite and positive, got {self.lattice_constant!r}"
            )

    # -- basic combinatorics ------------------------------------------------

    @property
    def coordination_number(self) -> int:
        """``z = 3``, article Eq. (3)."""
        return 3

    @property
    def sites_per_cell(self) -> int:
        """Two sites per primitive cell (one per sublattice)."""
        return 2

    # -- real space ---------------------------------------------------------

    def nearest_neighbor_vectors(self) -> NDArray[np.float64]:
        """The three vectors ``delta_1, delta_2, delta_3``, article Eqs. (50)-(52).

        Returns
        -------
        ``(3, 2)`` array, rows ordered as ``delta_1, delta_2, delta_3``.
        """
        a = self.lattice_constant
        return a * np.array(
            [
                [0.0, 1.0],
                [_SQRT3 / 2.0, -0.5],
                [-_SQRT3 / 2.0, -0.5],
            ],
            dtype=float,
        )

    def primitive_vectors(self) -> NDArray[np.float64]:
        """Primitive translation vectors ``a_1 = delta_1 - delta_2``, ``a_2 = delta_1 - delta_3``.

        Returns
        -------
        ``(2, 2)`` array whose rows are ``a_1`` and ``a_2``, each of length
        ``sqrt(3) * lattice_constant``.
        """
        d = self.nearest_neighbor_vectors()
        return np.array([d[0] - d[1], d[0] - d[2]], dtype=float)

    def sublattice_offsets(self) -> dict[str, NDArray[np.float64]]:
        """Positions of the ``A`` and ``B`` basis sites inside the unit cell."""
        return {
            "A": np.zeros(2, dtype=float),
            "B": self.nearest_neighbor_vectors()[0].copy(),
        }

    @property
    def unit_cell_area(self) -> float:
        """Area of the primitive cell, ``|a_1 x a_2| = 3*sqrt(3)/2 * a^2``."""
        a1, a2 = self.primitive_vectors()
        return abs(float(a1[0] * a2[1] - a1[1] * a2[0]))

    def site_positions(self, n1: int, n2: int) -> dict[str, NDArray[np.float64]]:
        """Real-space positions of a finite ``n1 x n2`` patch, per sublattice.

        Intended for visualisation only (Notebook 03); the physics modules work
        directly in reciprocal space.

        Returns
        -------
        Mapping ``{"A": (n1*n2, 2), "B": (n1*n2, 2)}``.
        """
        if n1 <= 0 or n2 <= 0:
            raise ValueError("n1 and n2 must be positive integers")
        a1, a2 = self.primitive_vectors()
        i, j = np.meshgrid(np.arange(n1), np.arange(n2), indexing="ij")
        cells = i.reshape(-1, 1) * a1 + j.reshape(-1, 1) * a2
        offsets = self.sublattice_offsets()
        return {name: cells + offset for name, offset in offsets.items()}

    def bonds(self, n1: int, n2: int) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
        """Nearest-neighbour bonds of an ``n1 x n2`` patch (visualisation helper).

        Only bonds whose ``B`` end lies inside the patch are returned, so the
        boundary is open (no periodic wrapping).
        """
        positions = self.site_positions(n1, n2)
        a_sites, b_sites = positions["A"], positions["B"]
        b_set = {(round(x, 9), round(y, 9)) for x, y in b_sites}
        out: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
        for site in a_sites:
            for delta in self.nearest_neighbor_vectors():
                target = site + delta
                if (round(target[0], 9), round(target[1], 9)) in b_set:
                    out.append((site.copy(), target))
        return out

    # -- reciprocal space ---------------------------------------------------

    def reciprocal_vectors(self) -> NDArray[np.float64]:
        """Reciprocal basis ``b_1, b_2`` satisfying ``b_i . a_j = 2 pi delta_ij``.

        Returns
        -------
        ``(2, 2)`` array with rows ``b_1``, ``b_2``.
        """
        a1, a2 = self.primitive_vectors()
        # 2D inversion of the matrix whose rows are a_1, a_2.
        A = np.array([a1, a2], dtype=float)
        return 2.0 * np.pi * np.linalg.inv(A).T

    @property
    def brillouin_zone_area(self) -> float:
        """Area of the Brillouin zone, ``(2 pi)^2 / A_cell``."""
        b1, b2 = self.reciprocal_vectors()
        return abs(float(b1[0] * b2[1] - b1[1] * b2[0]))

    # -- structure factor ---------------------------------------------------

    def structure_factor(
        self, kx: ArrayLike, ky: ArrayLike | None = None
    ) -> NDArray[np.complex128] | complex:
        """Complex structure factor ``gamma_k``, article Eq. (53).

        Parameters
        ----------
        kx, ky:
            Either two broadcastable arrays of Cartesian components, or a single
            array of shape ``(2,)`` / ``(N, 2)`` passed as ``kx`` with ``ky=None``.

        Returns
        -------
        ``gamma_k = sum_l exp(i k . delta_l)`` as a complex scalar or array with
        the broadcast shape of the input.
        """
        deltas = self.nearest_neighbor_vectors()
        if ky is None:
            k, scalar = _as_kpoints(kx)
            phases = k @ deltas.T  # (N, 3)
            gamma = np.exp(1j * phases).sum(axis=-1)
            return complex(gamma[0]) if scalar else gamma
        kx_arr, ky_arr = np.broadcast_arrays(
            np.asarray(kx, dtype=float), np.asarray(ky, dtype=float)
        )
        gamma = np.zeros(kx_arr.shape, dtype=complex)
        for dx, dy in deltas:
            gamma += np.exp(1j * (kx_arr * dx + ky_arr * dy))
        if gamma.ndim == 0:
            return complex(gamma)
        return gamma

    def structure_factor_magnitude(
        self, kx: ArrayLike, ky: ArrayLike | None = None
    ) -> NDArray[np.float64] | float:
        """``|gamma_k|``; equals ``3`` at ``Gamma``, ``0`` at ``K`` and ``K'``, ``1`` at ``M``."""
        gamma = self.structure_factor(kx, ky)
        return np.abs(gamma)

    # -- high-symmetry points ----------------------------------------------

    def gamma_point(self) -> NDArray[np.float64]:
        """Brillouin-zone centre ``Gamma = (0, 0)``.  There ``|gamma| = z = 3``."""
        return np.zeros(2, dtype=float)

    def k_point(self) -> NDArray[np.float64]:
        """Corner ``K = (4 pi / (3 sqrt(3) a), 0)``, where ``gamma_K = 0`` (Eq. (55)).

        With the ``delta`` convention of Eqs. (50)-(52) the phases at this point
        are ``0, 2 pi/3, -2 pi/3`` and the three unit phasors sum to zero.
        """
        q = 4.0 * np.pi / (3.0 * _SQRT3 * self.lattice_constant)
        return np.array([q, 0.0], dtype=float)

    def k_prime_point(self) -> NDArray[np.float64]:
        """Inequivalent corner ``K' = -K``; also a zero of ``gamma``."""
        return -self.k_point()

    def m_point(self) -> NDArray[np.float64]:
        """Edge midpoint ``M = b_2 / 2 = (pi/(sqrt(3) a), pi/(3 a))``, where ``|gamma_M| = 1``."""
        return 0.5 * self.reciprocal_vectors()[1]

    def high_symmetry_points(self) -> dict[str, NDArray[np.float64]]:
        """Mapping of the labels used by the path generator to their k-vectors."""
        return {
            "Gamma": self.gamma_point(),
            "K": self.k_point(),
            "Kprime": self.k_prime_point(),
            "M": self.m_point(),
        }

    def brillouin_zone_corners(self) -> NDArray[np.float64]:
        """The six hexagon corners, ordered by angle (visualisation helper).

        Obtained by rotating ``K`` in steps of ``60`` degrees; corners alternate
        between the ``K`` and ``K'`` families.
        """
        k = self.k_point()
        angles = np.arange(6) * (np.pi / 3.0)
        cos, sin = np.cos(angles), np.sin(angles)
        return np.stack([cos * k[0] - sin * k[1], sin * k[0] + cos * k[1]], axis=-1)
