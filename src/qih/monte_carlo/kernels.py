"""Numba kernels: Wolff cluster updates and measurements on the ``N x M`` lattice.

Layout
------
``spins`` is a flat ``int8`` array of length ``N * M`` with ``s_{i,tau}`` at
``tau * N + i``.  ``space_neighbors`` is an ``(N, z)`` table of same-slice
neighbours (``z = 3`` on the honeycomb; ``z = 0`` is allowed and gives
decoupled single-spin chains, used by the tests).  Temporal neighbours are
``tau +- 1`` modulo ``M``; for ``M = 2`` the two temporal bonds of a pair are
both tested, which reproduces the doubled coupling of the two-slice ring, and
for ``M = 1`` the spin is its own temporal neighbour and nothing happens.

Wolff algorithm (anisotropic couplings)
---------------------------------------
Pick a random spin, flip it and push it on the stack.  Pop a spin; each of its
neighbours that still carries the *old* sign is flipped and pushed with
probability ``p_space`` (same slice) or ``p_time`` (adjacent slice).  Flipping
before pushing guarantees that every spin enters the cluster at most once, so
the stack never exceeds ``N * M`` entries.

A *sweep* is a fixed number of clusters, ``clusters_per_sweep``, chosen once
at the end of thermalization as ``N M / <cluster size>`` (so one sweep flips
about ``N M`` spins).  Measurements must be taken after a *fixed* number of
updates: stopping "as soon as ``N M`` spins were flipped" would be a
state-dependent stopping rule and biases the sample (configurations right
after a large cluster are over-represented).  :func:`wolff_sweep` with the
adaptive rule is therefore used only to thermalize.
"""

from __future__ import annotations

import numpy as np
from numba import njit

__all__ = ["seed_rng", "wolff_cluster", "wolff_sweep", "measure", "simulate"]


@njit(cache=True)
def seed_rng(seed: int) -> None:
    """Seed Numba's internal generator (must be called from compiled code)."""
    np.random.seed(seed)


@njit(cache=True)
def wolff_cluster(spins, space_neighbors, n_sites, n_slices, p_space, p_time, stack) -> int:
    """Grow and flip one Wolff cluster from a random seed spin; return its size."""
    total = n_sites * n_slices
    z = space_neighbors.shape[1]
    start = np.random.randint(0, total)
    old = spins[start]
    spins[start] = -old
    stack[0] = start
    top = 1
    size = 1
    while top > 0:
        top -= 1
        cur = stack[top]
        tau = cur // n_sites
        i = cur - tau * n_sites
        base = tau * n_sites
        for k in range(z):
            nb = base + space_neighbors[i, k]
            if spins[nb] == old and np.random.random() < p_space:
                spins[nb] = -old
                stack[top] = nb
                top += 1
                size += 1
        up = ((tau + 1) % n_slices) * n_sites + i
        if spins[up] == old and np.random.random() < p_time:
            spins[up] = -old
            stack[top] = up
            top += 1
            size += 1
        down = ((tau - 1 + n_slices) % n_slices) * n_sites + i
        if spins[down] == old and np.random.random() < p_time:
            spins[down] = -old
            stack[top] = down
            top += 1
            size += 1
    return size


@njit(cache=True)
def wolff_sweep(spins, space_neighbors, n_sites, n_slices, p_space, p_time, stack):
    """Clusters until at least ``N M`` spins were flipped; returns ``(flipped, n_clusters)``."""
    target = n_sites * n_slices
    flipped = 0
    n_clusters = 0
    while flipped < target:
        flipped += wolff_cluster(spins, space_neighbors, n_sites, n_slices, p_space, p_time, stack)
        n_clusters += 1
    return flipped, n_clusters


@njit(cache=True)
def measure(spins, bonds, n_sites, n_slices):
    """Per-configuration estimators.

    Returns ``(m_avg, m2_eq, m4_eq, sum_space, sum_time)`` where ``m_avg`` is the
    magnetization averaged over all slices, ``m2_eq``/``m4_eq`` the slice
    averages of ``m_tau^2`` and ``m_tau^4`` (equal-time moments),
    ``sum_space = sum_{tau,<ij>} s s`` over the ``bonds`` table of every slice
    and ``sum_time = sum_{tau,i} s_{i,tau} s_{i,tau+1}``.
    """
    m_sum = 0.0
    m2 = 0.0
    m4 = 0.0
    sum_space = 0
    sum_time = 0
    n_bonds = bonds.shape[0]
    for tau in range(n_slices):
        base = tau * n_sites
        nxt = ((tau + 1) % n_slices) * n_sites
        s = 0
        for i in range(n_sites):
            s += spins[base + i]
            sum_time += spins[base + i] * spins[nxt + i]
        m = s / n_sites
        m_sum += m
        m2 += m * m
        m4 += m * m * m * m
        for b in range(n_bonds):
            sum_space += spins[base + bonds[b, 0]] * spins[base + bonds[b, 1]]
    return m_sum / n_slices, m2 / n_slices, m4 / n_slices, sum_space, sum_time


@njit(cache=True)
def simulate(spins, space_neighbors, bonds, n_sites, n_slices, p_space, p_time,
             n_thermalization, n_measurements, seed):
    """Thermalize, fix ``clusters_per_sweep``, then measure after every sweep.

    Returns ``(samples, flipped, clusters, clusters_per_sweep)``: ``samples``
    has one row per measurement with the five numbers of :func:`measure`;
    ``flipped`` and ``clusters`` count the spins flipped and clusters built
    during the measurement phase (their ratio is the mean cluster size).
    """
    np.random.seed(seed)
    total = n_sites * n_slices
    stack = np.empty(total, dtype=np.int64)
    therm_flipped = 0
    therm_clusters = 0
    for _ in range(max(n_thermalization, 1)):
        f, c = wolff_sweep(spins, space_neighbors, n_sites, n_slices, p_space, p_time, stack)
        therm_flipped += f
        therm_clusters += c
    mean_size = therm_flipped / therm_clusters
    clusters_per_sweep = max(1, int(round(total / mean_size)))
    samples = np.empty((n_measurements, 5), dtype=np.float64)
    flipped = 0
    clusters = 0
    for n in range(n_measurements):
        for _ in range(clusters_per_sweep):
            flipped += wolff_cluster(spins, space_neighbors, n_sites, n_slices, p_space, p_time, stack)
        clusters += clusters_per_sweep
        m_avg, m2, m4, s_space, s_time = measure(spins, bonds, n_sites, n_slices)
        samples[n, 0] = m_avg
        samples[n, 1] = m2
        samples[n, 2] = m4
        samples[n, 3] = s_space
        samples[n, 4] = s_time
    return samples, flipped, clusters, clusters_per_sweep
