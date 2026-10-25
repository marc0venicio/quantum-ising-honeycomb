"""Error analysis for correlated Monte Carlo time series: binning and jackknife.

* :func:`binning_analysis` — the statistical error of a mean, corrected for
  autocorrelations, together with the integrated autocorrelation time
  ``tau_int``.  Bin sizes ``1, 2, 4, ...`` are tried while at least
  ``min_bins`` bins remain; the largest error over those sizes is reported
  (conservative plateau estimate).
* :func:`jackknife` — mean and error of a non-linear function of several
  averages (the Binder cumulant, the energy with its ``coth``/``sinh``
  coefficients, ...), using bin-wise leave-one-out resampling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = ["BinningResult", "binning_analysis", "jackknife", "bin_series"]


@dataclass(frozen=True)
class BinningResult:
    mean: float
    error: float
    naive_error: float
    tau_int: float
    bin_size: int
    n_bins: int
    n_samples: int

    def as_tuple(self) -> tuple[float, float]:
        return self.mean, self.error


def bin_series(series: ArrayLike, bin_size: int) -> NDArray[np.float64]:
    """Averages of consecutive blocks of ``bin_size`` samples (trailing remainder dropped)."""
    arr = np.asarray(series, dtype=float)
    if arr.ndim != 1:
        raise ValueError("series must be one-dimensional")
    if bin_size < 1:
        raise ValueError("bin_size must be >= 1")
    n_bins = arr.shape[0] // bin_size
    if n_bins < 1:
        raise ValueError("series shorter than one bin")
    return arr[: n_bins * bin_size].reshape(n_bins, bin_size).mean(axis=1)


def binning_analysis(series: ArrayLike, *, min_bins: int = 32) -> BinningResult:
    """Mean, autocorrelation-corrected error and ``tau_int`` of a time series."""
    arr = np.asarray(series, dtype=float)
    if arr.ndim != 1 or arr.shape[0] < 2:
        raise ValueError("need a one-dimensional series with at least two samples")
    n = arr.shape[0]
    mean = float(arr.mean())
    var = float(arr.var(ddof=1))
    naive = np.sqrt(var / n) if var > 0.0 else 0.0
    best_err, best_size, best_bins = naive, 1, n
    size = 1
    while n // (2 * size) >= max(min_bins, 2):
        size *= 2
        bins = bin_series(arr, size)
        err = float(np.sqrt(bins.var(ddof=1) / bins.shape[0]))
        if err > best_err:
            best_err, best_size, best_bins = err, size, bins.shape[0]
    tau_int = 0.5 * (best_err / naive) ** 2 if naive > 0.0 else 0.5
    return BinningResult(mean, best_err, float(naive), float(tau_int), best_size, best_bins, n)


def jackknife(
    func: Callable[..., float],
    columns: Sequence[ArrayLike],
    *,
    bin_size: int,
) -> tuple[float, float]:
    """``(value, error)`` of ``func(mean_1, mean_2, ...)`` by bin-wise jackknife.

    ``columns`` are time series of equal length; they are binned with
    ``bin_size`` (chosen from a :func:`binning_analysis` of the most correlated
    column) and ``func`` is evaluated on the full means and on every
    leave-one-bin-out set of means.
    """
    binned = [bin_series(col, bin_size) for col in columns]
    n_bins = binned[0].shape[0]
    if any(b.shape[0] != n_bins for b in binned):
        raise ValueError("columns must have the same length")
    if n_bins < 2:
        raise ValueError("jackknife needs at least two bins")
    totals = [b.sum() for b in binned]
    value = float(func(*[t / n_bins for t in totals]))
    estimates = np.empty(n_bins, dtype=float)
    for k in range(n_bins):
        estimates[k] = func(*[(t - b[k]) / (n_bins - 1) for t, b in zip(totals, binned)])
    error = float(np.sqrt((n_bins - 1) / n_bins * np.sum((estimates - estimates.mean()) ** 2)))
    return value, error
