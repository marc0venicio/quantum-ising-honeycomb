"""Suzuki–Trotter mapping of the model Hamiltonian at ``h = 0`` onto a classical model.

Sublattice rotation
-------------------
The honeycomb torus is bipartite, so the unitary ``U = prod_{i in B} sigma^x_i``
sends ``sigma^z_B -> -sigma^z_B`` while leaving every ``sigma^x`` unchanged.
At ``h = 0`` the model Hamiltonian becomes the *ferromagnetic* transverse-field Ising
model::

    H' = U H U^dagger = -J sum_<ij> sigma^z_i sigma^z_j - Omega sum_i sigma^x_i ,

and the Néel order parameter ``m_s`` becomes the
uniform magnetization of ``H'``.  Every weight below is positive, so there is
no sign problem.  A longitudinal field would become staggered under ``U`` and is
therefore out of scope of this package.

Trotter decomposition
---------------------
With ``beta = M delta_tau`` and ``x = delta_tau Omega``,

    Z = Tr e^{-beta H'} = sum_{s} prod_{tau=1}^{M} <s_tau| e^{delta_tau J sum sigma^z sigma^z}
                                                      e^{delta_tau Omega sum sigma^x} |s_{tau+1}>
      + O(delta_tau^2)

    <s| e^{x sigma^x} |s'> = Lambda exp(K_tau s s'),
        tanh K_tau = e^{-2x}  <=>  K_tau = (1/2) ln coth x,   Lambda^2 = (1/2) sinh 2x .

The result is an anisotropic classical Ising model on ``N x M`` spins
``s_{i,tau} = +-1`` with spatial coupling ``K_s = delta_tau J`` on the honeycomb
bonds of each slice and temporal coupling ``K_tau`` between consecutive slices
(periodic in ``tau``).  This module only computes those couplings and the
Wolff bond-activation probabilities ``p = 1 - e^{-2K}``.

Estimators (per configuration, derived in :mod:`.simulation`)::

    <sigma^x_i> = coth 2x - s_{i,tau} s_{i,tau+1} / sinh 2x
    e_zz        = -(J / N M) sum_{tau,<ij>} s_{i,tau} s_{j,tau}     (= +J <sigma^z sigma^z> of the model Hamiltonian)
    e           = e_zz - Omega m_x                                    (energy per site of the model Hamiltonian)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = ["TrotterCouplings", "trotter_couplings", "temporal_coupling"]


def temporal_coupling(delta_tau: float, Omega: float) -> float:
    """``K_tau = (1/2) ln coth(delta_tau Omega)``; ``+inf`` at ``Omega = 0``."""
    x = delta_tau * Omega
    if x < 0.0:
        raise ValueError("delta_tau * Omega must be non-negative")
    if x == 0.0:
        return math.inf
    return 0.5 * math.log(1.0 / math.tanh(x))


@dataclass(frozen=True)
class TrotterCouplings:
    """Couplings of the classical ``N x M`` model equivalent to the model Hamiltonian at ``h = 0``."""

    J: float
    Omega: float
    beta: float
    n_slices: int

    def __post_init__(self) -> None:
        if not (math.isfinite(self.J) and self.J > 0.0):
            raise ValueError("J must be finite and positive (antiferromagnetic convention)")
        if not (math.isfinite(self.Omega) and self.Omega >= 0.0):
            raise ValueError("Omega must be finite and non-negative")
        if not (math.isfinite(self.beta) and self.beta > 0.0):
            raise ValueError("beta must be finite and positive")
        if int(self.n_slices) != self.n_slices or self.n_slices < 1:
            raise ValueError("n_slices (M) must be an integer >= 1")

    @property
    def delta_tau(self) -> float:
        """``delta_tau = beta / M``."""
        return self.beta / self.n_slices

    @property
    def x(self) -> float:
        """``delta_tau Omega``."""
        return self.delta_tau * self.Omega

    @property
    def K_space(self) -> float:
        """``K_s = delta_tau J`` (same-slice honeycomb bonds, ferromagnetic after rotation)."""
        return self.delta_tau * self.J

    @property
    def K_time(self) -> float:
        """``K_tau = (1/2) ln coth(delta_tau Omega)``."""
        return temporal_coupling(self.delta_tau, self.Omega)

    @property
    def p_space(self) -> float:
        """Wolff activation probability of a spatial bond, ``1 - e^{-2 K_s}``."""
        return -math.expm1(-2.0 * self.K_space)

    @property
    def p_time(self) -> float:
        """Wolff activation probability of a temporal bond, ``1 - e^{-2 K_tau} = 1 - tanh x``."""
        return 1.0 - math.tanh(self.x)

    @property
    def transverse_offset(self) -> float:
        """``coth 2x`` in the ``<sigma^x>`` estimator (``nan`` at ``Omega = 0``)."""
        return math.nan if self.x == 0.0 else 1.0 / math.tanh(2.0 * self.x)

    @property
    def transverse_slope(self) -> float:
        """``1 / sinh 2x`` in the ``<sigma^x>`` estimator (``nan`` at ``Omega = 0``)."""
        return math.nan if self.x == 0.0 else 1.0 / math.sinh(2.0 * self.x)

    def as_dict(self) -> dict[str, float | int]:
        return {
            "J": self.J,
            "Omega": self.Omega,
            "beta": self.beta,
            "n_slices": int(self.n_slices),
            "delta_tau": self.delta_tau,
            "K_space": self.K_space,
            "K_time": self.K_time,
            "p_space": self.p_space,
            "p_time": self.p_time,
        }


def trotter_couplings(
    J: float, Omega: float, beta: float, *, delta_tau: float | None = None, n_slices: int | None = None
) -> TrotterCouplings:
    """Build :class:`TrotterCouplings` from either ``delta_tau`` or ``n_slices``.

    With ``delta_tau`` the number of slices is ``M = round(beta / delta_tau)``
    (at least 1) and the actual step is ``beta / M``.
    """
    if (delta_tau is None) == (n_slices is None):
        raise ValueError("give exactly one of delta_tau or n_slices")
    if n_slices is None:
        if not (delta_tau is not None and math.isfinite(delta_tau) and delta_tau > 0.0):
            raise ValueError("delta_tau must be finite and positive")
        n_slices = max(1, int(round(beta / delta_tau)))
    return TrotterCouplings(J=J, Omega=Omega, beta=beta, n_slices=int(n_slices))
