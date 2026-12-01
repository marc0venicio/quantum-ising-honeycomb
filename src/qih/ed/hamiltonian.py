"""Matrix-free many-body form of the model Hamiltonian on a finite cluster.

Basis and conventions
---------------------
Computational basis of ``sigma^z`` eigenstates.  A basis state is an integer
``0 <= n < 2^N`` whose bit ``i`` encodes site ``i``::

    bit_i = 1  ->  sigma^z_i = +1 (up),      bit_i = 0  ->  sigma^z_i = -1 (down),
    s_i = 2 bit_i - 1.

The Hamiltonian

.. math::

    \\mathcal{H} = J\\sum_{\\langle i,j\\rangle}\\sigma^z_i\\sigma^z_j
                 - h\\sum_i \\sigma^z_i - \\Omega\\sum_i \\sigma^x_i

splits into a part diagonal in this basis (the ``J`` and ``h`` terms) and the
transverse-field part, which flips one spin at a time: ``sigma^x_i`` maps
``|n>`` to ``|n XOR (1 << i)>`` with matrix element ``1``.

Implementation
--------------
No matrix is ever stored.  The diagonal is precomputed once as a vector of
length ``2^N`` (the model Hamiltonian evaluated on every classical configuration), and the
action of the transverse field is obtained by viewing the state vector as an
``N``-dimensional ``(2, 2, ..., 2)`` array and reversing one axis per site
(``np.flip`` returns a view, so the cost is one pass of memory traffic per
site).  Site ``i`` corresponds to axis ``N - 1 - i`` of that array because the
most significant bit comes first in C order.

Memory: one ``float64`` vector of ``2^N`` entries is 128 MB at ``N = 24``;
Lanczos needs a handful of them, which fits in a few GB.

Pauli convention: ``(sigma^alpha)^2 = 1``.  The operator is
real and symmetric.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse.linalg import LinearOperator

from ..model.parameters import ModelParameters

__all__ = ["IsingHamiltonian", "spin_configurations", "bond_energies"]


def spin_configurations(n_sites: int) -> NDArray[np.int8]:
    """``(2^N, N)`` matrix of classical spins ``s_i = +-1`` for every basis state.

    Only meant for small ``N`` (tests, dense checks).
    """
    if n_sites > 20:
        raise ValueError("spin_configurations is for small clusters only (N <= 20)")
    states = np.arange(1 << n_sites, dtype=np.int64)
    bits = (states[:, None] >> np.arange(n_sites, dtype=np.int64)[None, :]) & 1
    return (2 * bits - 1).astype(np.int8)


def _site_spins(states: NDArray[np.int64], site: int) -> NDArray[np.int8]:
    """``s_i = +-1`` of every state for one site, as an ``int8`` vector."""
    return (2 * ((states >> site) & 1) - 1).astype(np.int8)


def bond_energies(
    n_sites: int, bonds: NDArray[np.int64], J: float, h: float
) -> NDArray[np.float64]:
    """Diagonal part of the model Hamiltonian, ``J sum_<ij> s_i s_j - h sum_i s_i``, on all ``2^N`` states.

    Computed bond by bond with ``int8`` intermediates to keep the memory
    footprint at ``~2 bytes * 2^N`` beyond the ``float64`` result.
    """
    dim = 1 << n_sites
    states = np.arange(dim, dtype=np.int64)
    zz = np.zeros(dim, dtype=np.int32)
    for i, j in bonds:
        zz += _site_spins(states, int(i)).astype(np.int32) * _site_spins(states, int(j))
    diag = J * zz.astype(np.float64)
    if h != 0.0:
        total_sz = np.zeros(dim, dtype=np.int32)
        for i in range(n_sites):
            total_sz += _site_spins(states, i)
        diag -= h * total_sz.astype(np.float64)
    return diag


@dataclass(frozen=True)
class IsingHamiltonian:
    """Matrix-free representation of the model Hamiltonian on ``n_sites`` spins with the given bonds.

    Parameters
    ----------
    n_sites:
        Number of spin-1/2 sites ``N``.
    bonds:
        ``(n_bonds, 2)`` integer array of nearest-neighbour pairs.
    parameters:
        ``J``, ``h``, ``Omega`` (``z`` and ``spin`` are carried as metadata only;
        the operator is exact for spin-1/2 in the Pauli convention).
    """

    n_sites: int
    bonds: NDArray[np.int64]
    parameters: ModelParameters

    def __post_init__(self) -> None:
        if self.n_sites < 1:
            raise ValueError("n_sites must be positive")
        bonds = np.asarray(self.bonds, dtype=np.int64)
        if bonds.ndim != 2 or bonds.shape[1] != 2:
            raise ValueError("bonds must have shape (n_bonds, 2)")
        if bonds.min() < 0 or bonds.max() >= self.n_sites:
            raise ValueError("bond indices out of range")
        object.__setattr__(self, "bonds", bonds)
        object.__setattr__(
            self,
            "_diagonal",
            bond_energies(self.n_sites, bonds, self.parameters.J, self.parameters.h),
        )

    # -- basic properties -----------------------------------------------------

    @property
    def dimension(self) -> int:
        return 1 << self.n_sites

    @property
    def diagonal(self) -> NDArray[np.float64]:
        """``<n|H|n>`` for every basis state (the ``J`` and ``h`` terms)."""
        return self._diagonal  # type: ignore[attr-defined]

    def _as_tensor(self, psi: NDArray[np.float64]) -> NDArray[np.float64]:
        return psi.reshape((2,) * self.n_sites)

    # -- operator action ------------------------------------------------------

    def apply_transverse(self, psi: NDArray[np.float64]) -> NDArray[np.float64]:
        """``sum_i sigma^x_i |psi>``, i.e. the sum of all single-spin flips."""
        tensor = self._as_tensor(psi)
        out = np.zeros_like(tensor)
        for site in range(self.n_sites):
            out += np.flip(tensor, axis=self.n_sites - 1 - site)
        return out.reshape(psi.shape)

    def matvec(self, psi: NDArray[np.float64]) -> NDArray[np.float64]:
        """``H |psi>``."""
        psi = np.asarray(psi, dtype=np.float64).reshape(-1)
        if psi.shape[0] != self.dimension:
            raise ValueError(f"state vector must have length {self.dimension}")
        out = self.diagonal * psi
        if self.parameters.Omega != 0.0:
            out -= self.parameters.Omega * self.apply_transverse(psi)
        return out

    def as_linear_operator(self) -> LinearOperator:
        """SciPy ``LinearOperator`` view for Lanczos (``eigsh``)."""
        dim = self.dimension
        return LinearOperator(
            shape=(dim, dim), matvec=self.matvec, rmatvec=self.matvec, dtype=np.float64
        )

    def dense(self) -> NDArray[np.float64]:
        """Explicit ``2^N x 2^N`` matrix (small clusters only, for cross-checks)."""
        if self.n_sites > 14:
            raise ValueError("dense matrices are only built for N <= 14")
        dim = self.dimension
        matrix = np.diag(self.diagonal)
        states = np.arange(dim)
        for site in range(self.n_sites):
            flipped = states ^ (1 << site)
            matrix[flipped, states] -= self.parameters.Omega
        return matrix

    # -- diagonal observables -------------------------------------------------

    def site_spins(self, site: int) -> NDArray[np.int8]:
        """``s_i`` on every basis state."""
        return _site_spins(np.arange(self.dimension, dtype=np.int64), site)

    def weighted_sum_z(self, weights: NDArray[np.float64]) -> NDArray[np.float64]:
        """``sum_i w_i s_i`` on every basis state (e.g. the staggered magnetization)."""
        out = np.zeros(self.dimension, dtype=np.float64)
        for site, w in enumerate(weights):
            if w != 0.0:
                out += float(w) * self.site_spins(site)
        return out

    def weighted_sum_z_complex(self, weights: NDArray[np.complex128]) -> NDArray[np.complex128]:
        """Complex-weighted ``sum_i w_i s_i`` (plane-wave structure factors)."""
        out = np.zeros(self.dimension, dtype=np.complex128)
        for site, w in enumerate(weights):
            if w != 0.0:
                out += complex(w) * self.site_spins(site)
        return out

    def expectation_transverse(self, psi: NDArray[np.float64]) -> float:
        """``<psi| sum_i sigma^x_i |psi>``."""
        return float(np.dot(psi, self.apply_transverse(psi)))

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        p = self.parameters
        return (
            f"IsingHamiltonian(N={self.n_sites}, bonds={self.bonds.shape[0]}, "
            f"J={p.J}, h={p.h}, Omega={p.Omega}, dim=2^{self.n_sites})"
        )


def _check_finite(x: float, name: str) -> None:
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite")
