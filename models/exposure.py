"""Finite-exposure integration of light-curve signals.

A JWST integration records the mean flux over its exposure, not the flux at
its mid-time.  Every model path in koala evaluates an instantaneous signal
``f(t)`` and, when an :class:`ExposureIntegration` is attached, replaces it
with the boxcar average

    F_i = (1 / t_exp) * integral_{t_i - t_exp/2}^{t_i + t_exp/2} f(t) dt.

Transit and eclipse signals are analytic in time except at the contact
points, where the occulted area behaves like ``(t - t_c)^{3/2}``.  Away from
the contacts a few Gauss-Legendre nodes per integration are exact to well
below 1e-10.  Near a contact a fixed rule converges only algebraically, so the
integrations closest to each contact are integrated again:

1. the exposure is split at the contacts it contains, so no piece has a
   contact in its interior;
2. each piece is integrated in ``theta``, with ``t = c_L + (c_R - c_L)
   sin^2(theta)`` and ``c_L``, ``c_R`` the nearest contacts at or beyond the
   two ends of the piece (clamped to ``_ANCHOR_CLAMP`` half-exposures).
   ``sqrt(t - c)`` is analytic in ``theta`` at both anchors, whether the
   contact is a piece boundary or lies just outside the exposure, so
   Gauss-Legendre converges geometrically again.

The number of re-integrated cadences is a static bound computed on the host
from the time span, the period and the cadence; which cadences they are is
decided from the sampled orbit, so the nodes move with the geometry and stay
differentiable.  Contacts come from the circular closed form, refined by
Newton iterations on the projected separation for eccentric orbits.
Derivatives do not flow through the node positions: the gradient is the
same rule applied to the derivative of the signal.  Trends
are not integrated: polynomial and exponential trends change by far less than
their uncertainties over one integration.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import jax
import jax.numpy as jnp
import numpy as np

SECONDS_PER_DAY = 86400.0
EXPOSURE_KEY = "_exposure"

# Anchors further than this many half-exposures from a cadence are clamped;
# beyond that distance the map is linear to far below double-precision
# relevance and the clamp keeps every node well conditioned.
_ANCHOR_CLAMP = 1.0e3
_MISSING = 1.0e30
_NEWTON_STEPS = 8

# Automatic settings as a function of t_exp / tau_ingress, from a convergence
# study against tests/reference_exposure_integration.py.  Each row is
# (largest ratio, nodes per integration, nodes per contact piece, integrations
# re-integrated per contact, contacts an exposure may contain).  With these
# rows every cadence of the validation grid is within ~1e-10 of the
# converged integral, a factor of ten inside the 1e-9 parity gate.  For
# example, at WASP-39 b G395H (64 s, ratio 0.04) three plain nodes are within
# 1e-10 once a contact is more than 1.25 exposures away, and the seven
# integrations nearest each contact are re-integrated with five nodes per piece.
_AUTO_TABLE = (
    (0.005, 2, 4, 5, 1),
    (0.06, 3, 5, 7, 1),
    (0.3, 4, 6, 5, 1),
    (1.5, 4, 8, 5, 2),
    (math.inf, 4, 10, 5, 2),
)


@jax.tree_util.register_static
@dataclass(frozen=True)
class ExposureIntegration:
    """Static description of the exposure average applied to a model.

    ``exposure_time`` is in days (the unit of the time axis).  ``nodes`` are
    Gauss-Legendre points per ordinary integration.  The ``refine_cadences``
    integrations nearest a contact are integrated again with ``split_nodes``
    points per piece; the nearest ``split_cadences`` of them (those that can
    contain a contact) are split into ``split_contacts + 1`` pieces.
    ``refine_cadences=None`` treats every cadence this way, which is exact for
    any geometry but slower.
    """

    exposure_time: float
    nodes: int = 3
    split_nodes: int = 5
    refine_cadences: int | None = None
    split_cadences: int | None = None
    split_contacts: int = 2

    def __post_init__(self):
        exposure = float(self.exposure_time)
        if not np.isfinite(exposure) or exposure <= 0.0:
            raise ValueError("exposure_time must be finite and positive (days).")
        if exposure > 0.5:
            raise ValueError(
                "exposure_time is in days; values above 0.5 d are not JWST integrations."
            )
        for name in ("nodes", "split_nodes"):
            value = getattr(self, name)
            if int(value) != value or not 1 <= int(value) <= 64:
                raise ValueError(f"{name} must be an integer between 1 and 64.")
        if self.split_contacts not in (1, 2):
            raise ValueError("split_contacts must be 1 or 2.")
        for name in ("refine_cadences", "split_cadences"):
            value = getattr(self, name)
            if value is not None and (int(value) != value or value < 0):
                raise ValueError(f"{name} must be a non-negative integer or None.")
            if value is not None:
                object.__setattr__(self, name, int(value))
        if self.refine_cadences is not None:
            split = self.refine_cadences if self.split_cadences is None else self.split_cadences
            object.__setattr__(self, "split_cadences", min(split, self.refine_cadences))
        object.__setattr__(self, "exposure_time", exposure)
        object.__setattr__(self, "nodes", int(self.nodes))
        object.__setattr__(self, "split_nodes", int(self.split_nodes))

    @property
    def exposure_seconds(self):
        return self.exposure_time * SECONDS_PER_DAY


@lru_cache(maxsize=None)
def _gauss_legendre(order):
    nodes, weights = np.polynomial.legendre.leggauss(int(order))
    return nodes, weights


def _safe_sqrt(value):
    positive = value > 0.0
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, value, 1.0)), 0.0)


def _anchored_rule(lower, upper, left, right, order):
    """Gauss-Legendre nodes and weights on ``[lower, upper]``.

    The rule integrates in ``theta`` with ``x = left + (right - left) *
    sin(theta)^2`` and ``left <= lower <= upper <= right``.  Zero-length
    pieces receive zero weight and finite derivatives.
    """
    span = right - left
    valid = (span > 0.0) & (upper > lower)
    safe_span = jnp.where(valid, span, 1.0)
    safe_left = jnp.where(valid, left, lower - 0.5)
    safe_right = jnp.where(valid, right, lower + 0.5)

    def angle(x):
        return jnp.arctan2(_safe_sqrt(x - safe_left), _safe_sqrt(safe_right - x))

    theta_lower = angle(lower)
    theta_upper = angle(jnp.where(valid, upper, lower))
    xi, wi = _gauss_legendre(order)
    half = 0.5 * (theta_upper - theta_lower)
    theta = theta_lower[..., None] + half[..., None] * (1.0 + jnp.asarray(xi))
    x = safe_left[..., None] + safe_span[..., None] * jnp.sin(theta) ** 2
    weights = half[..., None] * jnp.asarray(wi) * safe_span[..., None] * jnp.sin(2.0 * theta)
    x = jnp.where(valid[..., None], x, lower[..., None])
    weights = jnp.where(valid[..., None], weights, 0.0)
    return x, weights


def _contact_offsets(t, period, contact_times, contact_valid):
    """Offsets of each contact (nearest epoch) from every cadence, unsorted."""
    t = jnp.asarray(t, dtype=jnp.float64)
    contact_times = jnp.atleast_1d(jnp.asarray(contact_times, dtype=jnp.float64))
    contact_valid = jnp.atleast_1d(jnp.asarray(contact_valid, dtype=bool))
    period = jnp.asarray(period, dtype=jnp.float64)
    elapsed = t[:, None] - contact_times[None, :]
    offsets = jnp.round(elapsed / period) * period - elapsed
    return jnp.where(contact_valid[None, :], offsets, _MISSING)


def _anchors(offsets, lower, upper, clamp):
    """Nearest contacts at or below ``lower`` and at or above ``upper``."""
    left = jnp.max(jnp.where(offsets <= lower[..., None], offsets, -clamp), axis=-1)
    right = jnp.min(jnp.where(offsets >= upper[..., None], offsets, clamp), axis=-1)
    return jnp.maximum(left, -clamp), jnp.minimum(right, clamp)


def _split_rule(offsets, half, clamp, order, contacts):
    """Rule for exposures split at up to ``contacts`` interior contacts."""
    interior = (offsets > -half) & (offsets < half)
    breaks = jnp.sort(jnp.where(interior, offsets, half), axis=-1)
    shape = offsets.shape[:-1]
    edges = [jnp.full(shape, -half)]
    for index in range(contacts):
        edges.append(breaks[..., index] if offsets.shape[-1] > index else jnp.full(shape, half))
    edges.append(jnp.full(shape, half))
    pieces_x, pieces_w = [], []
    for lower, upper in zip(edges[:-1], edges[1:]):
        left, right = _anchors(offsets, lower, upper, clamp)
        x, w = _anchored_rule(lower, upper, left, right, order)
        pieces_x.append(x)
        pieces_w.append(w)
    return jnp.concatenate(pieces_x, axis=-1), jnp.concatenate(pieces_w, axis=-1)


def _weighted_mean(values, weights):
    return jnp.sum(weights * values, axis=-1) / jnp.sum(weights, axis=-1)


def exposure_average(evaluate, t, exposure, period, contact_times, contact_valid):
    """Boxcar-average ``evaluate`` over each cadence's exposure.

    ``evaluate`` maps a one-dimensional array of times to the instantaneous
    signal at those times.  ``contact_times`` holds one reference time per
    contact (any epoch); ``contact_valid`` masks contacts that do not exist
    (for example the inner contacts of a grazing transit).
    """
    t = jnp.asarray(t, dtype=jnp.float64)
    if t.ndim != 1:
        raise ValueError("exposure_average expects one-dimensional cadence times.")
    n = int(t.shape[0])
    if n == 0:
        return jnp.zeros_like(t)
    half = 0.5 * exposure.exposure_time
    clamp = _ANCHOR_CLAMP * half
    # The nodes follow the contacts, but the exact average does not depend on
    # where the rule splits or anchors, so no derivative flows through them:
    # the gradient is the same rule applied to the derivative of the signal,
    # which the contact anchors keep accurate.  (Differentiating the node
    # positions would add only the derivative of the quadrature error, which
    # is unbounded when a contact sits exactly on an exposure edge.)
    offsets = jax.lax.stop_gradient(_contact_offsets(t, period, contact_times, contact_valid))
    capacity = exposure.refine_cadences
    if capacity is None or capacity >= n:
        x, w = _split_rule(offsets, half, clamp, exposure.split_nodes, exposure.split_contacts)
        values = jnp.reshape(evaluate(jnp.reshape(t[:, None] + x, (-1,))), x.shape)
        return _weighted_mean(values, w)

    xi, wi = _gauss_legendre(exposure.nodes)
    base_times = jnp.reshape(t[:, None] + half * jnp.asarray(xi)[None, :], (-1,))
    if capacity == 0:
        values = jnp.reshape(evaluate(base_times), (n, exposure.nodes))
        return values @ jnp.asarray(0.5 * wi)
    # Re-integrate the cadences closest to a contact; the rest are smooth.
    # top_k returns them nearest first, so the exposures that can contain a
    # contact (distance below half an exposure) lead the selection.
    distance = jnp.min(jnp.abs(offsets), axis=-1)
    _, selected = jax.lax.top_k(-distance, capacity)
    split_count = exposure.split_cadences
    split_index, near_index = selected[:split_count], selected[split_count:]
    x_split, w_split = _split_rule(offsets[split_index], half, clamp, exposure.split_nodes,
                                   exposure.split_contacts)
    lower = jnp.full(near_index.shape, -half)
    upper = jnp.full(near_index.shape, half)
    left, right = _anchors(offsets[near_index], lower, upper, clamp)
    x_near, w_near = _anchored_rule(lower, upper, left, right, exposure.split_nodes)
    values = evaluate(jnp.concatenate((
        base_times,
        jnp.reshape(t[split_index, None] + x_split, (-1,)),
        jnp.reshape(t[near_index, None] + x_near, (-1,)),
    )))
    base_count = n * exposure.nodes
    split_count_nodes = x_split.size
    averaged = jnp.reshape(values[:base_count], (n, exposure.nodes)) @ jnp.asarray(0.5 * wi)
    split = _weighted_mean(
        jnp.reshape(values[base_count:base_count + split_count_nodes], x_split.shape), w_split)
    near = _weighted_mean(jnp.reshape(values[base_count + split_count_nodes:], x_near.shape), w_near)
    return averaged.at[split_index].set(split).at[near_index].set(near)


# --------------------------------------------------------------------------- #
# Contact times
# --------------------------------------------------------------------------- #

def _mean_anomaly_at(true_anomaly, ecc):
    eccentric = 2.0 * jnp.arctan2(
        jnp.sqrt(1.0 - ecc) * jnp.sin(0.5 * true_anomaly),
        jnp.sqrt(1.0 + ecc) * jnp.cos(0.5 * true_anomaly),
    )
    return eccentric - ecc * jnp.sin(eccentric)


def _squared_separation(dt, period, a_rs, b, ecc, omega, circular):
    """Projected separation squared at ``dt`` after inferior conjunction.

    This is the same Keplerian parameterization as
    :func:`models.jaxoplanet.core.orbit_separation` (angles in radians).
    """
    from jaxoplanet.core.kepler import kepler

    f0 = 0.5 * jnp.pi - omega
    mean = _mean_anomaly_at(f0, ecc) + 2.0 * jnp.pi * dt / period
    if circular:
        sinf, cosf = jnp.sin(mean), jnp.cos(mean)
    else:
        sinf, cosf = kepler(mean, ecc)
    cosarg = cosf * jnp.cos(omega) - sinf * jnp.sin(omega)
    radius = a_rs * (1.0 - ecc ** 2) / (1.0 + ecc * cosf)
    cosi = b * (1.0 + ecc * jnp.sin(omega)) / (a_rs * (1.0 - ecc ** 2))
    return radius ** 2 * (cosi ** 2 + (1.0 - cosi ** 2) * cosarg ** 2)


def _conjunction_geometry(period, a_rs, b, ecc, omega, eclipse):
    """Distance, impact parameter, and angular speed at a conjunction."""
    sign = -1.0 if eclipse else 1.0
    factor = 1.0 + sign * ecc * jnp.sin(omega)
    distance = a_rs * (1.0 - ecc ** 2) / factor
    cosi = b * (1.0 + ecc * jnp.sin(omega)) / (a_rs * (1.0 - ecc ** 2))
    impact = distance * cosi
    rate = 2.0 * jnp.pi / period * factor ** 2 / (1.0 - ecc ** 2) ** 1.5
    return distance, impact, rate


def _contact_guess(distance, impact, rate, radius):
    numerator = radius ** 2 - impact ** 2
    denominator = distance ** 2 - impact ** 2
    valid = (numerator > 0.0) & (denominator > 0.0) & (radius > 0.0)
    ratio = jnp.where(valid, numerator / jnp.where(denominator > 0.0, denominator, 1.0), 0.25)
    ratio = jnp.where(ratio < 1.0, ratio, 0.999999)
    return jnp.arcsin(jnp.sqrt(ratio)) / rate, valid


def orbit_contact_times(period, t0, a_rs, b, rors, ecc=0.0, omega=0.0, *,
                        circular=False, eclipse=False, transit=True, radii=None):
    """Reference contact times of one planet (days) and their validity.

    Returns four transit contacts (outer ingress, inner ingress, inner
    egress, outer egress) followed, with ``eclipse=True``, by the four
    eclipse contacts.  ``radii`` optionally replaces ``(1 + rors, |1 - rors|)``
    with other occultation radii (used for non-circular planet outlines).
    ``omega`` is in radians and ``t0`` is the time of inferior conjunction.
    """
    period = jnp.asarray(period, dtype=jnp.float64)
    t0 = jnp.asarray(t0, dtype=jnp.float64)
    a_rs = jnp.asarray(a_rs, dtype=jnp.float64)
    b = jnp.asarray(b, dtype=jnp.float64)
    rors = jnp.asarray(rors, dtype=jnp.float64)
    ecc = jnp.asarray(ecc, dtype=jnp.float64)
    omega = jnp.asarray(omega, dtype=jnp.float64)
    if radii is None:
        radii = (1.0 + rors, jnp.abs(1.0 - rors))

    def side(centre, eclipse_side):
        distance, impact, rate = _conjunction_geometry(period, a_rs, b, ecc, omega, eclipse_side)
        times, valid = [], []
        for sign in (-1.0, 1.0):
            for radius in (radii if sign < 0 else radii[::-1]):
                guess, ok = _contact_guess(distance, impact, rate, radius)
                dt = centre + sign * guess
                if not circular:
                    def residual(x):
                        return _squared_separation(x, period, a_rs, b, ecc, omega, False) - radius ** 2
                    for _ in range(_NEWTON_STEPS):
                        value, slope = jax.jvp(residual, (dt,), (jnp.ones_like(dt),))
                        step = jnp.where(jnp.abs(slope) > 0.0, value / jnp.where(
                            jnp.abs(slope) > 0.0, slope, 1.0), 0.0)
                        step = jnp.clip(step, -0.5 * guess - 1e-12, 0.5 * guess + 1e-12)
                        dt = dt - jnp.where(ok, step, 0.0)
                times.append(t0 + dt)
                valid.append(ok)
        return times, valid

    times, valid = [], []
    if transit:
        side_times, side_valid = side(jnp.zeros_like(t0), False)
        times += side_times
        valid += side_valid
    if eclipse:
        f_transit = 0.5 * jnp.pi - omega
        f_eclipse = 1.5 * jnp.pi - omega
        delta = jnp.mod(_mean_anomaly_at(f_eclipse, ecc) - _mean_anomaly_at(f_transit, ecc),
                        2.0 * jnp.pi)
        centre = period * delta / (2.0 * jnp.pi)
        side_times, side_valid = side(centre, True)
        times += side_times
        valid += side_valid
    return jnp.stack(times), jnp.stack(valid)


def integrate_planet_signal(evaluate, t, exposure, *, period, t0, a_rs, b, rors,
                            ecc=0.0, omega=0.0, circular=False, eclipse=False,
                            radii=None):
    """Exposure-average one planet's signal with its own contact points."""
    contacts, valid = orbit_contact_times(
        period, t0, a_rs, b, rors, ecc, omega, circular=circular,
        eclipse=eclipse, radii=radii,
    )
    return exposure_average(evaluate, t, exposure, period, contacts, valid)


# --------------------------------------------------------------------------- #
# Host-side resolution
# --------------------------------------------------------------------------- #

def outer_half_duration(period, a_rs, b, rors, ecc=0.0, omega=0.0):
    """Half the first-to-fourth-contact duration (days), host-side, approximate."""
    period, a_rs, b, rors = (float(np.ravel(v)[0]) for v in (period, a_rs, b, rors))
    ecc, omega = float(np.ravel(ecc)[0]), float(np.ravel(omega)[0])
    factor = 1.0 + ecc * np.sin(omega)
    distance = a_rs * (1.0 - ecc ** 2) / factor
    rate = 2.0 * np.pi / period * factor ** 2 / (1.0 - ecc ** 2) ** 1.5
    num, den = (1.0 + rors) ** 2 - b ** 2, distance ** 2 - b ** 2
    if num <= 0.0 or den <= 0.0:
        return 0.0
    return float(np.arcsin(np.sqrt(min(num / den, 1.0))) / rate)


def ingress_duration(period, a_rs, b, rors, ecc=0.0, omega=0.0):
    """Circular-orbit ingress duration (days) from host-side geometry."""
    period, a_rs, b, rors = (float(np.ravel(v)[0]) for v in (period, a_rs, b, rors))
    ecc, omega = float(np.ravel(ecc)[0]), float(np.ravel(omega)[0])
    factor = 1.0 + ecc * np.sin(omega)
    distance = a_rs * (1.0 - ecc ** 2) / factor
    impact = abs(b)
    rate = 2.0 * np.pi / period * factor ** 2 / (1.0 - ecc ** 2) ** 1.5
    den = distance ** 2 - impact ** 2

    def half(radius):
        num = radius ** 2 - impact ** 2
        if num <= 0.0 or den <= 0.0:
            return 0.0
        return float(np.arcsin(np.sqrt(min(num / den, 1.0))) / rate)

    outer, inner = half(1.0 + rors), half(abs(1.0 - rors))
    # A grazing transit has no inner contacts; its whole half-duration is
    # the steep part of the light curve.
    return outer - inner if inner > 0.0 else outer


def auto_settings(ratio):
    """Nodes, contact-piece nodes, cadences per contact and contacts per exposure."""
    ratio = float(ratio)
    if not (ratio >= 0.0):
        raise ValueError("t_exp / tau_ingress must be non-negative.")
    for bound, nodes, split, per_contact, contacts in _AUTO_TABLE:
        if ratio <= bound:
            return nodes, split, per_contact, contacts
    raise AssertionError("unreachable")


def _epochs_touching(times, period, centre, half_window, exposure_time):
    """Number of epochs with a conjunction window that overlaps the data."""
    lower, upper = times[0] - exposure_time, times[-1] + exposure_time
    first = int(np.floor((lower - centre - half_window) / period))
    last = int(np.ceil((upper - centre + half_window) / period))
    count = 0
    for epoch in range(first, last + 1):
        middle = centre + epoch * period
        if np.any(np.abs(times - middle) <= half_window + exposure_time):
            count += 1
    return count


def max_contact_cadences(t, exposure_time, periods, *, t0s=None, half_windows=None,
                         eclipse=False, outline=False, per_contact=1):
    """Static bounds on the cadences re-integrated and split near contacts.

    Returns ``(refine, split)``: each contact needs ``per_contact``
    neighbouring cadences, and one contact falls inside up to
    ``ceil(t_exp / min spacing)`` overlapping exposures, which are split.
    With reference epochs ``t0s`` and conjunction half-windows the number of
    epochs in the data is counted directly; otherwise it is bounded from the
    time span.  ``outline`` doubles the contacts for non-circular planets.
    """
    times = np.sort(np.asarray(t, dtype=np.float64).ravel())
    n = times.size
    if n == 0:
        return 0, 0
    periods = np.atleast_1d(np.asarray(periods, dtype=np.float64))
    if np.any(~np.isfinite(periods)) or np.any(periods <= 0):
        return n, n
    span = float(times[-1] - times[0]) + float(exposure_time)
    contacts = 0
    for index, period in enumerate(periods):
        if t0s is None or half_windows is None:
            transit = eclipse_epochs = int(np.floor(span / period)) + 2
        else:
            t0 = float(np.ravel(t0s)[index])
            window = float(np.ravel(half_windows)[index])
            transit = _epochs_touching(times, period, t0, window, exposure_time)
            eclipse_epochs = _epochs_touching(times, period, t0 + 0.5 * period,
                                              max(window, 0.25 * period), exposure_time)
        contacts += 4 * transit + (4 * eclipse_epochs if eclipse else 0)
    if outline:
        contacts *= 2
    spacing = np.diff(times)
    spacing = spacing[spacing > 0]
    overlap = 1 if spacing.size == 0 else max(1, int(np.ceil(exposure_time / np.min(spacing) - 1e-9)))
    return int(min(n, contacts * overlap * per_contact)), int(min(n, contacts * overlap))


def parse_exposure_setting(value):
    """Validate ``flags.exposure_integration``: ``auto``, ``off`` or a node count."""
    if value is None:
        return "auto"
    if isinstance(value, bool):
        # YAML reads an unquoted off/on as a Boolean.
        return "auto" if value else "off"
    if isinstance(value, (int, np.integer)):
        if not 1 <= int(value) <= 64:
            raise ValueError("flags.exposure_integration node count must be between 1 and 64.")
        return int(value)
    text = str(value).strip().lower()
    if text in {"auto", "off"}:
        return text
    if text.isdigit():
        return parse_exposure_setting(int(text))
    raise ValueError("flags.exposure_integration must be 'auto', 'off', or a positive integer.")


def resolve_exposure_integration(setting, exposure_seconds, t, *, period, a_rs, b, rors,
                                 ecc=0.0, omega=0.0, t0=None, eclipse=False, outline=False,
                                 label="data", log=print):
    """Build the :class:`ExposureIntegration` for one data set (or ``None``).

    ``setting`` is the parsed ``flags.exposure_integration`` value.  ``auto``
    chooses the node counts from ``t_exp / tau_ingress`` of the reference
    geometry; an integer uses that many nodes per piece everywhere.
    """
    setting = parse_exposure_setting(setting)
    if setting == "off":
        log(f"[exposure] {label}: exposure integration off (instantaneous model).")
        return None
    exposure_seconds = float(exposure_seconds)
    if not np.isfinite(exposure_seconds) or exposure_seconds <= 0.0:
        raise ValueError(
            f"{label}: exposure time must be positive to integrate the model; "
            "set exposure_time (seconds) or flags.exposure_integration: off."
        )
    exposure_days = exposure_seconds / SECONDS_PER_DAY
    periods = np.atleast_1d(np.asarray(period, dtype=np.float64))
    n_planets = periods.size
    geometry = [np.broadcast_to(np.atleast_1d(np.asarray(v, dtype=np.float64)), (n_planets,))
                for v in (a_rs, b, rors, ecc, omega)]
    taus = [ingress_duration(periods[i], *(g[i] for g in geometry)) for i in range(n_planets)]
    tau = min(taus) if taus else 0.0
    ratio = exposure_days / tau if tau > 0 else math.inf
    nodes, split, per_contact, contacts = auto_settings(ratio)
    if setting != "auto":
        nodes = split = int(setting)
    # Conjunction half-windows: the longest transit any radius up to sqrt(0.5)
    # and any impact parameter can give, plus 0.1 d for a sampled epoch.
    half_windows = [0.1 + outer_half_duration(periods[i], geometry[0][i], 0.0, 0.5 ** 0.5,
                                              geometry[3][i], geometry[4][i])
                    for i in range(n_planets)]
    refine, split_cadences = max_contact_cadences(
        t, exposure_days, periods, t0s=None if t0 is None else np.atleast_1d(t0),
        half_windows=half_windows, eclipse=eclipse, outline=outline, per_contact=per_contact,
    )
    spec = ExposureIntegration(
        exposure_time=exposure_days, nodes=nodes, split_nodes=split,
        refine_cadences=refine, split_cadences=split_cadences, split_contacts=contacts,
    )
    log(
        f"[exposure] {label}: integrating over t_exp = {exposure_seconds:.4g} s "
        f"(t_exp/tau_ingress = {ratio:.3g}); {nodes} nodes per integration, "
        f"{split} for the {refine} integrations nearest a contact."
    )
    return spec


def exposure_identity(exposure):
    """JSON-ready identity of an exposure setting for artifact fingerprints."""
    if exposure is None:
        return "instantaneous"
    return {"exposure_time_days": exposure.exposure_time, "nodes": exposure.nodes,
            "split_nodes": exposure.split_nodes,
            "refine_cadences": exposure.refine_cadences,
            "split_cadences": exposure.split_cadences,
            "split_contacts": exposure.split_contacts}


def pad_window_duration(duration, exposure):
    """Transit-window envelope widened so every overlapping exposure is kept."""
    if exposure is None:
        return duration
    return np.asarray(duration, dtype=np.float64) + float(exposure.exposure_time) * (1.0 + 1e-6)


__all__ = [
    "EXPOSURE_KEY",
    "ExposureIntegration",
    "auto_settings",
    "exposure_average",
    "exposure_identity",
    "ingress_duration",
    "integrate_planet_signal",
    "max_contact_cadences",
    "orbit_contact_times",
    "outer_half_duration",
    "pad_window_duration",
    "parse_exposure_setting",
    "resolve_exposure_integration",
]
