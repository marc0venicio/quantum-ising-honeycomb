"""Finite periodic honeycomb clusters for Exact Diagonalization.

Geometry
--------
The cluster is an ``n1 x n2`` block of primitive cells with periodic boundary
conditions along both primitive vectors ``a_1`` and ``a_2`` of
:class:`qih.lattice.honeycomb.HoneycombLattice` (a torus).  Each cell holds one
``A`` and one ``B`` site, so ``N = 2 n1 n2`` sites and ``3N/2`` bonds.

Site indexing::

    index(c1, c2, sublattice) = 2 * (c1 * n2 + c2) + sublattice,   sublattice: A = 0, B = 1

Bonds follow the three nearest-neighbour vectors of :mod:`qih.lattice.honeycomb`.
With ``r_B = r_A + delta_1`` inside a cell and ``a_1 = delta_1 - delta_2``,
``a_2 = delta_1 - delta_3``, site ``A(c1, c2)`` is bonded to::

    B(c1, c2)       via delta_1
    B(c1 - 1, c2)   via delta_2
    B(c1, c2 - 1)   via delta_3

(indices taken modulo ``n1`` and ``n2``).  Both ``n1`` and ``n2`` must be at
least 2, otherwise the periodic wrap would make two of the three bonds of a
site coincide.

Every such torus is bipartite (translations connect same-sublattice sites), so
the two-sublattice Néel pattern fits on every cluster.  The staggered sign
``epsilon_i = +1`` on ``A`` and ``-1`` on ``B`` defines the Néel order
parameter ``m_s = (1/N) sum_i epsilon_i sigma^z_i``, the finite-cluster analogue
of the saddle-point ``m_s``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from ..lattice.honeycomb import HoneycombLattice

__all__ = ["HoneycombCluster", "SUGGESTED_CLUSTERS"]

#: Cluster shapes used throughout the ED scans, smallest first.
SUGGESTED_CLUSTERS: tuple[tuple[int, int], ...] = ((2, 2), (2, 3), (3, 3), (3, 4))


@dataclass(frozen=True)
class HoneycombCluster:
    """A periodic ``n1 x n2``-cell honeycomb cluster (``N = 2 n1 n2`` sites).

    Parameters
    ----------
    n1, n2:
        Number of primitive cells along ``a_1`` and ``a_2``; both ``>= 2``.
    lattice_constant:
        Nearest-neighbour distance ``a``, only used for real-space positions.
    """

    n1: int
    n2: int
    lattice_constant: float = 1.0
    _bonds: NDArray[np.int64] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        for name, value in (("n1", self.n1), ("n2", self.n2)):
            if int(value) != value or value < 2:
                raise ValueError(f"{name} must be an integer >= 2, got {value!r}")
        if not math.isfinite(self.lattice_constant) or self.lattice_constant <= 0.0:
            raise ValueError("lattice_constant must be finite and positive")
        object.__setattr__(self, "_bonds", self._build_bonds())

    # -- combinatorics --------------------------------------------------------

    @property
    def n_cells(self) -> int:
        return int(self.n1 * self.n2)

    @property
    def n_sites(self) -> int:
        """``N = 2 n1 n2``."""
        return 2 * self.n_cells

    @property
    def n_bonds(self) -> int:
        """``3N/2`` nearest-neighbour bonds (coordination number ``z = 3``)."""
        return int(self._bonds.shape[0])

    @property
    def hilbert_dimension(self) -> int:
        """``2^N`` for spin-1/2 (Pauli) degrees of freedom."""
        return 1 << self.n_sites

    def index(self, c1: int, c2: int, sublattice: int) -> int:
        """Site index of ``(cell c1, cell c2, sublattice)`` with periodic wrap."""
        if sublattice not in (0, 1):
            raise ValueError("sublattice must be 0 (A) or 1 (B)")
        return 2 * ((c1 % self.n1) * self.n2 + (c2 % self.n2)) + sublattice

    def _build_bonds(self) -> NDArray[np.int64]:
        bonds = []
        for c1 in range(self.n1):
            for c2 in range(self.n2):
                a = self.index(c1, c2, 0)
                bonds.append((a, self.index(c1, c2, 1)))  # delta_1
                bonds.append((a, self.index(c1 - 1, c2, 1)))  # delta_2
                bonds.append((a, self.index(c1, c2 - 1, 1)))  # delta_3
        arr = np.asarray(bonds, dtype=np.int64)
        if len({tuple(sorted(b)) for b in arr.tolist()}) != arr.shape[0]:
            raise ValueError("duplicate bonds: the cluster is too small to be a honeycomb torus")
        return arr

    @property
    def bonds(self) -> NDArray[np.int64]:
        """``(3N/2, 2)`` array of ``(A site, B site)`` pairs."""
        return self._bonds

    def sublattice(self) -> NDArray[np.int64]:
        """``0`` for ``A`` sites, ``1`` for ``B`` sites, indexed by site."""
        return np.arange(self.n_sites, dtype=np.int64) % 2

    def staggered_sign(self) -> NDArray[np.float64]:
        """``epsilon_i = +1`` on ``A`` and ``-1`` on ``B`` (Néel order parameter)."""
        return np.where(self.sublattice() == 0, 1.0, -1.0)

    def degrees(self) -> NDArray[np.int64]:
        """Number of bonds touching each site (must be ``3`` everywhere)."""
        counts = np.zeros(self.n_sites, dtype=np.int64)
        np.add.at(counts, self._bonds[:, 0], 1)
        np.add.at(counts, self._bonds[:, 1], 1)
        return counts

    # -- real space -----------------------------------------------------------

    def positions(self) -> NDArray[np.float64]:
        """``(N, 2)`` real-space positions (one representative per site, no wrap)."""
        lattice = HoneycombLattice(self.lattice_constant)
        a1, a2 = lattice.primitive_vectors()
        offsets = lattice.sublattice_offsets()
        out = np.zeros((self.n_sites, 2), dtype=float)
        for c1 in range(self.n1):
            for c2 in range(self.n2):
                cell = c1 * a1 + c2 * a2
                out[self.index(c1, c2, 0)] = cell + offsets["A"]
                out[self.index(c1, c2, 1)] = cell + offsets["B"]
        return out

    def allowed_momenta(self) -> NDArray[np.float64]:
        """The ``n1 * n2`` momenta compatible with the torus, ``k = (m1/n1) b_1 + (m2/n2) b_2``."""
        lattice = HoneycombLattice(self.lattice_constant)
        b1, b2 = lattice.reciprocal_vectors()
        ks = []
        for m1 in range(self.n1):
            for m2 in range(self.n2):
                ks.append(m1 / self.n1 * b1 + m2 / self.n2 * b2)
        return np.asarray(ks, dtype=float)

    def label(self) -> str:
        return f"{self.n1}x{self.n2} cells, N={self.n_sites}"

    def as_dict(self) -> dict[str, int | float]:
        return {
            "n1": self.n1,
            "n2": self.n2,
            "n_sites": self.n_sites,
            "n_bonds": self.n_bonds,
            "lattice_constant": self.lattice_constant,
        }
