"""Exact finite-temperature references for small clusters (dense diagonalization).

QMC samples ``Tr[O e^{-beta H}] / Z`` at finite ``beta``; on clusters with
``N <= 14`` that trace is computed exactly from the dense spectrum of the model Hamiltonian, which
validates the Monte Carlo *including* the thermal admixture of
the quasi-degenerate Néel doublet that a ground-state comparison would miss.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..ed.cluster import HoneycombCluster
from ..ed.hamiltonian import IsingHamiltonian
from ..model.parameters import ModelParameters

__all__ = ["ThermalReference", "exact_thermal_reference"]


@dataclass(frozen=True)
class ThermalReference:
    beta: float
    energy_per_site: float
    energy_zz: float
    m_transverse: float
    m2_equal_time: float
    m4_equal_time: float

    @property
    def binder_equal_time(self) -> float:
        return 1.0 - self.m4_equal_time / (3.0 * self.m2_equal_time**2)


def exact_thermal_reference(
    cluster: HoneycombCluster, *, J: float, Omega: float, beta: float
) -> ThermalReference:
    """Thermal expectation values of the model Hamiltonian at ``h = 0`` on a cluster with ``N <= 14``."""
    params = ModelParameters(J=J, h=0.0, Omega=Omega)
    ham = IsingHamiltonian(cluster.n_sites, cluster.bonds, params)
    H = ham.dense()
    energies, vectors = np.linalg.eigh(H)
    weights = np.exp(-beta * (energies - energies[0]))
    weights /= weights.sum()
    probs = vectors**2  # |<config|n>|^2, shape (2^N, levels)
    m_s = ham.weighted_sum_z(cluster.staggered_sign()) / cluster.n_sites
    bond_e = ham.diagonal  # J sum_<ij> sigma^z sigma^z per configuration (h = 0)
    m2 = float(weights @ (probs.T @ m_s**2))
    m4 = float(weights @ (probs.T @ m_s**4))
    e_zz = float(weights @ (probs.T @ bond_e)) / cluster.n_sites
    energy = float(weights @ energies) / cluster.n_sites
    m_x = (e_zz - energy) / Omega if Omega > 0.0 else 0.0
    return ThermalReference(beta, energy, e_zz, m_x, m2, m4)
