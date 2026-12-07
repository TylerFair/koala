"""Independent reference for exposure-integrated light curves.

Contacts are found with ``scipy.optimize.brentq`` on a NumPy Keplerian
separation that shares no code with :mod:`models.exposure`.  Each exposure is
split at those contacts, every piece is divided into equal panels, and each
panel uses a plain (unmapped) Gauss-Legendre rule.  With the default 16 x 64
nodes per piece the quadrature error is below 1e-12 in relative flux on the
validation grid, far inside the 1e-9 parity gate.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq


def _kepler_numpy(mean, ecc):
    mean = np.asarray(mean, dtype=np.float64)
    if ecc == 0.0:
        return np.sin(mean), np.cos(mean)
    eccentric = mean + ecc * np.sin(mean)
    for _ in range(60):
        eccentric = eccentric - (eccentric - ecc * np.sin(eccentric) - mean) / (1.0 - ecc * np.cos(eccentric))
    cos_e, sin_e = np.cos(eccentric), np.sin(eccentric)
    denominator = 1.0 - ecc * cos_e
    return np.sqrt(1.0 - ecc ** 2) * sin_e / denominator, (cos_e - ecc) / denominator


def separation_numpy(dt, period, a_rs, b, ecc=0.0, omega=0.0):
    """Projected separation and foreground flag ``dt`` days after transit."""
    f0 = 0.5 * np.pi - omega
    e0 = 2.0 * np.arctan2(np.sqrt(1.0 - ecc) * np.sin(f0 / 2.0), np.sqrt(1.0 + ecc) * np.cos(f0 / 2.0))
    mean = e0 - ecc * np.sin(e0) + 2.0 * np.pi * np.asarray(dt) / period
    sinf, cosf = _kepler_numpy(mean, ecc)
    sinarg = sinf * np.cos(omega) + cosf * np.sin(omega)
    cosarg = cosf * np.cos(omega) - sinf * np.sin(omega)
    radius = a_rs * (1.0 - ecc ** 2) / (1.0 + ecc * cosf)
    cosi = b * (1.0 + ecc * np.sin(omega)) / (a_rs * (1.0 - ecc ** 2))
    distance = radius * np.sqrt(cosi ** 2 + (1.0 - cosi ** 2) * cosarg ** 2)
    return distance, sinarg > 0.0


def contact_times_numpy(period, t0, a_rs, b, rors, ecc=0.0, omega=0.0, *, eclipse=False,
                        radii=None):
    """All contact times within one period of ``t0`` (sorted), by bracketing."""
    radii = (1.0 + rors, abs(1.0 - rors)) if radii is None else radii
    grid = np.linspace(-0.5 * period, 0.5 * period, 400001)
    distance, foreground = separation_numpy(grid, period, a_rs, b, ecc, omega)
    contacts = []
    for radius in radii:
        values = distance - radius
        for i in np.flatnonzero(np.sign(values[:-1]) != np.sign(values[1:])):
            side = foreground[i]
            if side or eclipse:
                root = brentq(lambda x: separation_numpy(x, period, a_rs, b, ecc, omega)[0] - radius,
                              grid[i], grid[i + 1], xtol=1e-15, rtol=1e-15, maxiter=500)
                contacts.append(t0 + root)
    return np.sort(np.asarray(contacts))


def integrate_reference(evaluate, t, exposure_days, period, contacts, *, panels=16, order=64):
    """Boxcar average of ``evaluate`` (vectorized over times) at every cadence."""
    t = np.asarray(t, dtype=np.float64)
    xi, wi = np.polynomial.legendre.leggauss(order)
    nodes, weights, owners = [], [], []
    half = 0.5 * exposure_days
    contacts = np.asarray(contacts, dtype=np.float64)
    for index, centre in enumerate(t):
        lower, upper = centre - half, centre + half
        epochs = np.round((centre - contacts) / period)
        local = np.sort(contacts + epochs * period)
        inside = local[(local > lower) & (local < upper)]
        edges = np.concatenate([[lower], inside, [upper]])
        for a, b in zip(edges[:-1], edges[1:]):
            panel_edges = np.linspace(a, b, panels + 1)
            for pa, pb in zip(panel_edges[:-1], panel_edges[1:]):
                nodes.append(0.5 * (pa + pb) + 0.5 * (pb - pa) * xi)
                weights.append(0.5 * (pb - pa) * wi)
                owners.append(np.full(order, index))
    nodes = np.concatenate(nodes)
    weights = np.concatenate(weights)
    owners = np.concatenate(owners)
    values = np.asarray(evaluate(nodes), dtype=np.float64)
    total = np.bincount(owners, weights * values, minlength=t.size)
    return total / exposure_days
