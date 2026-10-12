"""Numerical integration over the Brillouin zone.

Implements the thermodynamic-limit replacement of article Eq. (84),

.. math::

    \\frac{1}{N_c}\\sum_{\\mathbf k} \\longrightarrow
    \\frac{1}{A_{\\rm BZ}} \\int_{\\rm BZ} d^2k,

and the Brillouin-zone average notation of Eq. (101),
:math:`\\langle X\\rangle_{\\rm BZ} = A_{\\rm BZ}^{-1}\\int_{\\rm BZ} d^2k\\, X`.

The discretisation is documented in :mod:`qih.lattice.brillouin`: a uniform
(optionally half-step shifted) grid over the primitive parallelogram spanned by
``b_1`` and ``b_2``, with ``N^2`` equally weighted points.  Because the
integrands are reciprocal-lattice periodic, integrating over the parallelogram
is equivalent to integrating over the hexagonal zone.

Convergence
-----------
For smooth integrands the equal-weight sum on a periodic domain converges
faster than any power of ``1/N`` (trapezoidal rule on a periodic function).
At the quantum critical point the thermal integrand has an integrable
logarithmic singularity at ``Gamma`` and the convergence degrades to algebraic;
:meth:`BrillouinZoneIntegrator.convergence_study` makes that measurable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from ..lattice.brillouin import BrillouinZoneGrid, monkhorst_pack_grid
from ..lattice.honeycomb import HoneycombLattice

__all__ = ["BrillouinZoneIntegrator", "IntegrationConfig"]

#: Signature of an integrand: maps ``(N, 2)`` k-points to ``(N,)`` values.
Integrand = Callable[[NDArray[np.float64]], NDArray[np.float64]]


@dataclass(frozen=True, slots=True)
class IntegrationConfig:
    """Reproducible description of a Brillouin-zone quadrature."""

    grid_size: int = 200
    shifted: bool = True

    def as_dict(self) -> dict[str, int | bool | str]:
        return {
            "grid_size": self.grid_size,
            "shifted": self.shifted,
            "scheme": "uniform Monkhorst-Pack grid over the b1/b2 parallelogram",
            "reference": "article Eqs. (84) and (101)",
        }


class BrillouinZoneIntegrator:
    """Uniform-grid quadrature over the Brillouin zone.

    Parameters
    ----------
    lattice:
        Supplies the reciprocal basis and the zone area.
    grid_size:
        Linear grid size ``N``; the quadrature uses ``N**2`` points.
    shifted:
        Use the half-step Monkhorst-Pack shift (default ``True``), which avoids
        sampling ``Gamma`` exactly — relevant at the critical point where the
        lower branch vanishes there.

    Examples
    --------
    >>> lattice = HoneycombLattice()
    >>> integrator = BrillouinZoneIntegrator(lattice, grid_size=48)
    >>> abs(integrator.average(lambda k: np.ones(len(k))) - 1.0) < 1e-12
    True
    """

    def __init__(
        self,
        lattice: HoneycombLattice,
        grid_size: int = 200,
        *,
        shifted: bool = True,
    ) -> None:
        self.lattice = lattice
        self.config = IntegrationConfig(grid_size=int(grid_size), shifted=bool(shifted))
        self._grid: BrillouinZoneGrid = monkhorst_pack_grid(
            lattice, grid_size=int(grid_size), shifted=bool(shifted)
        )

    # -- accessors ----------------------------------------------------------

    @property
    def grid_size(self) -> int:
        """Linear grid size ``N``."""
        return self._grid.grid_size

    @property
    def n_points(self) -> int:
        """Number of quadrature points, ``N**2`` (``= N_c`` primitive cells)."""
        return len(self._grid)

    @property
    def brillouin_zone_area(self) -> float:
        """``A_BZ``, the area appearing in Eqs. (84) and (101)."""
        return self.lattice.brillouin_zone_area

    def sample(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return ``(k_points, weights)`` of the quadrature.

        ``k_points`` has shape ``(N**2, 2)``; ``weights`` sums to one, so that
        ``sum(weights * f(k_points))`` is the Brillouin-zone *average*.
        """
        return self._grid.k_points, self._grid.weights

    # -- quadrature ---------------------------------------------------------

    def average(self, function: Integrand) -> float | NDArray[np.float64]:
        """Brillouin-zone average, article Eq. (101).

        Parameters
        ----------
        function:
            Callable receiving the ``(N**2, 2)`` array of k-points and returning
            an array whose leading axis matches the k-points.  Extra trailing
            axes are preserved (useful to average both branches at once).

        Returns
        -------
        ``<f>_BZ`` — a scalar for scalar integrands, otherwise an array over the
        trailing axes.
        """
        k, w = self.sample()
        values = np.asarray(function(k), dtype=float)
        if values.shape[0] != k.shape[0]:
            raise ValueError(
                f"integrand returned leading axis {values.shape[0]}, expected {k.shape[0]}"
            )
        weights = w.reshape((-1,) + (1,) * (values.ndim - 1))
        result = np.sum(weights * values, axis=0)
        return float(result) if result.ndim == 0 else result

    def integrate(self, function: Integrand) -> float | NDArray[np.float64]:
        """Un-normalised integral ``int_BZ d^2k f(k) = A_BZ * <f>_BZ``.

        Most thermodynamic expressions in the article (Eqs. (83), (87), (88))
        use the *average*; use :meth:`average` for those.
        """
        return self.brillouin_zone_area * self.average(function)

    # -- diagnostics --------------------------------------------------------

    def convergence_study(
        self,
        function: Integrand,
        grid_sizes: Sequence[int],
    ) -> tuple[NDArray[np.int_], NDArray[np.float64]]:
        """Evaluate :meth:`average` on a sequence of grid sizes.

        Returns ``(grid_sizes, values)``; the caller inspects the differences to
        judge convergence (PRD Sec. 17, Phase F).
        """
        sizes = np.asarray(list(grid_sizes), dtype=int)
        values = np.empty(sizes.size, dtype=float)
        for i, n in enumerate(sizes):
            integrator = BrillouinZoneIntegrator(
                self.lattice, grid_size=int(n), shifted=self.config.shifted
            )
            values[i] = float(integrator.average(function))
        return sizes, values

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"BrillouinZoneIntegrator(grid_size={self.grid_size}, "
            f"shifted={self.config.shifted}, n_points={self.n_points})"
        )
