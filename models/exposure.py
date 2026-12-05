"""Finite-exposure integration of light-curve signals.

A JWST integration records the mean flux over its exposure, not the flux at
its mid-time.  Every model path in koala evaluates an instantaneous signal
``f(t)`` and, when an :class:`ExposureIntegration` is attached, replaces it
with the boxcar average

    F_i = (1 / t_exp) * integral_{t_i - t_exp/2}^{t_i + t_exp/2} f(t) dt.

Transit and eclipse signals are analytic in time except at the contact
points, where the occulted area behaves like ``(t - t_c)^{3/2}``.

Two rules are available.

``full`` (``selective=False``) averages every cadence with a few
Gauss-Legendre nodes, and integrates the cadences closest to each contact
again:

1. the exposure is split at the contacts it contains, so no piece has a
   contact in its interior;
2. each piece is integrated in ``theta``, with ``t = c_L + (c_R - c_L)
   sin^2(theta)`` and ``c_L``, ``c_R`` the nearest contacts at or beyond the
   two ends of the piece (clamped to ``_ANCHOR_CLAMP`` half-exposures).
   ``sqrt(t - c)`` is analytic in ``theta`` at both anchors, whether the
   contact is a piece boundary or lies just outside the exposure, so
   Gauss-Legendre converges geometrically again.

``selective`` (the default) evaluates the model once per cadence.  Away from
the contacts the average follows from the mid-time values of the cadence and
its four neighbours: the five weights reproduce the boxcar average of any
quartic exactly, so the error is set by the sixth derivative of the signal
(``~t_exp^6 f^(6)``), and the largest sixth derivatives are those of the
``(t - t_c)^{3/2}`` terms at the contacts.  :func:`contact_error_bound`
bounds that error from the contact amplitude and the distance to the contact,
and only the cadences inside the resulting margin, plus any cadence without a
usable set of neighbours, get the contact rule above.  The margin follows
from the tolerance (``flags.exposure_tolerance``, default 1e-8 in relative
flux).

The number of re-integrated cadences is a static bound computed on the host
from the time span, the period and the cadence; which cadences they are is
decided from the sampled orbit, so the nodes move with the geometry and stay
differentiable.  Contacts come from the circular closed form, refined by
Newton iterations on the projected separation for eccentric orbits.
Derivatives do not flow through the node positions: the gradient is the
same rule applied to the derivative of the signal.  Trends are not
integrated: the boxcar average of a polynomial or exponential trend is a
trend of the same family, so it only relabels the trend coefficients.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache, partial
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
    Gauss-Legendre points per ordinary integration of the full rule.  The
    ``refine_cadences`` integrations nearest a contact are integrated again
    with ``split_nodes`` points per piece; the nearest ``split_cadences`` of
    them (those that can contain a contact) are split into ``split_contacts +
    1`` pieces.  ``refine_cadences=None`` treats every cadence this way, which
    is exact for any geometry but slower.

    With ``selective=True`` every other cadence uses the five-cadence
    mid-time rule instead of ``nodes`` evaluations.  A cadence is integrated
    by the contact rule when a contact is closer than ``margin`` exposures
    (``uneven_margin`` for uneven neighbour sets) to the span of the cadence
    and its neighbours, or when it has no usable neighbours; the ones that
    cannot contain a contact use ``close_nodes`` (within one exposure of a
    contact; default ``split_nodes``) or ``near_nodes`` points.
    ``refine_cadences`` is the static bound on those cadences for the time
    axis the setting was resolved on, of which ``split_cadences`` can contain
    a contact and ``close_cadences`` are within one exposure of one;
    ``refine_two_sided`` is the same bound when the signal does not vanish
    outside the outer contacts (``outer_contacts`` says the bound used that).
    ``contacts`` is the number of contacts allowed for, so the bounds can be
    recomputed for another axis, and ``tolerance`` the error the margins were
    chosen for.
    """

    exposure_time: float
    nodes: int = 3
    split_nodes: int = 5
    refine_cadences: int | None = None
    split_cadences: int | None = None
    split_contacts: int = 2
    selective: bool = False
    near_nodes: int = 3
    margin: float = 0.0
    uneven_margin: float = 0.0
    contacts: int | None = None
    close_cadences: int = 0
    close_nodes: int | None = None
    outer_contacts: bool = False
    refine_two_sided: int | None = None
    tolerance: float | None = None

    def __post_init__(self):
        exposure = float(self.exposure_time)
        if not np.isfinite(exposure) or exposure <= 0.0:
            raise ValueError("exposure_time must be finite and positive (days).")
        if exposure > 0.5:
            raise ValueError(
                "exposure_time is in days; values above 0.5 d are not JWST integrations."
            )
        for name in ("nodes", "split_nodes", "near_nodes"):
            value = getattr(self, name)
            if int(value) != value or not 1 <= int(value) <= 64:
                raise ValueError(f"{name} must be an integer between 1 and 64.")
        if self.split_contacts not in (1, 2):
            raise ValueError("split_contacts must be 1 or 2.")
        for name in ("refine_cadences", "split_cadences", "refine_two_sided"):
            value = getattr(self, name)
            if value is not None and (int(value) != value or value < 0):
                raise ValueError(f"{name} must be a non-negative integer or None.")
            if value is not None:
                object.__setattr__(self, name, int(value))
        if self.refine_cadences is not None:
            split = self.refine_cadences if self.split_cadences is None else self.split_cadences
            object.__setattr__(self, "split_cadences", min(split, self.refine_cadences))
        for name in ("margin", "uneven_margin"):
            if np.isnan(float(getattr(self, name))):
                raise ValueError(f"{name} must be a number of exposures (or +-inf).")
            object.__setattr__(self, name, float(getattr(self, name)))
        if self.close_nodes is not None:
            if int(self.close_nodes) != self.close_nodes or not 1 <= int(self.close_nodes) <= 64:
                raise ValueError("close_nodes must be an integer between 1 and 64 or None.")
            object.__setattr__(self, "close_nodes", int(self.close_nodes))
        if int(self.close_cadences) != self.close_cadences or self.close_cadences < 0:
            raise ValueError("close_cadences must be a non-negative integer.")
        object.__setattr__(self, "close_cadences", int(self.close_cadences))
        if self.contacts is not None:
            if int(self.contacts) != self.contacts or self.contacts < 0:
                raise ValueError("contacts must be a non-negative integer or None.")
            object.__setattr__(self, "contacts", int(self.contacts))
        if self.tolerance is not None:
            tolerance = float(self.tolerance)
            if not np.isfinite(tolerance) or tolerance <= 0.0:
                raise ValueError("tolerance must be finite and positive.")
            object.__setattr__(self, "tolerance", tolerance)
        object.__setattr__(self, "exposure_time", exposure)
        object.__setattr__(self, "nodes", int(self.nodes))
        object.__setattr__(self, "split_nodes", int(self.split_nodes))
        object.__setattr__(self, "near_nodes", int(self.near_nodes))
        object.__setattr__(self, "selective", bool(self.selective))
        object.__setattr__(self, "outer_contacts", bool(self.outer_contacts))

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
    # All pieces in one call (a smaller program to trace and compile).
    edges = jnp.stack(edges, axis=-1)
    lower, upper = edges[..., :-1], edges[..., 1:]
    left, right = _anchors(offsets[..., None, :], lower, upper, clamp)
    x, w = _anchored_rule(lower, upper, left, right, order)
    return (jnp.reshape(x, shape + (-1,)), jnp.reshape(w, shape + (-1,)))


def _weighted_mean(values, weights):
    return jnp.sum(weights * values, axis=-1) / jnp.sum(weights, axis=-1)


# Five-cadence rule.  Window offsets are tried centred first, so a uniform
# grid always gets the symmetric stencil; the window with the smallest reach
# wins.  Weights whose absolute sum exceeds _LEBESGUE_MAX, or whose reach
# exceeds _REACH_MAX exposures, are not used (fine or broken grids).
_STENCIL = 5
_STENCIL_OFFSETS = (-2, -1, -3, 0, -4)
_BOX_MOMENTS = (1.0, 0.0, 1.0 / 3.0, 0.0, 1.0 / 5.0)
_LEBESGUE_MAX = 3.0
_REACH_MAX = 4.5
_EVEN_TOLERANCE = 0.01
_MAX_MARGIN = 40.0


def _stencil_arrays(xp, solve, t, half):
    """The five-cadence rule with array module ``xp`` (NumPy or jax.numpy)."""
    n = int(t.shape[0])
    rows = xp.arange(n)
    starts = xp.clip(rows[:, None] + xp.asarray(_STENCIL_OFFSETS)[None, :], 0, n - _STENCIL)
    reach = xp.maximum(t[starts + _STENCIL - 1] - t[:, None], t[:, None] - t[starts])
    # A relative nudge makes near-ties (rounding) prefer the earlier, more
    # central offsets, so the choice does not depend on the backend.
    bias = 1.0 + 1e-9 * xp.arange(len(_STENCIL_OFFSETS))
    choice = xp.argmin(reach * bias[None, :], axis=1)
    start = starts[rows, choice]
    reach = reach[rows, choice]
    index = start[:, None] + xp.arange(_STENCIL)[None, :]
    tau = (t[index] - t[:, None]) / half
    vandermonde = tau[:, None, :] ** xp.arange(_STENCIL)[None, :, None]
    moments = xp.broadcast_to(xp.asarray(_BOX_MOMENTS), (n, _STENCIL))
    weights = solve(vandermonde, moments[..., None])[..., 0]
    lebesgue = xp.sum(xp.abs(weights), axis=1)
    valid = (xp.all(xp.isfinite(weights), axis=1) & (lebesgue <= _LEBESGUE_MAX)
             & (reach <= 2.0 * half * _REACH_MAX))
    # Symmetric node sets cancel the odd error terms; uneven ones (gaps)
    # converge more slowly away from a contact and get their own margin.
    even = xp.max(xp.abs(tau + tau[:, ::-1]), axis=1) * half <= _EVEN_TOLERANCE * reach
    own = (index == rows[:, None]).astype(xp.float64)
    weights = xp.where(valid[:, None], weights, own)
    return weights, index, reach, valid, even


def _numpy_solve(matrix, rhs):
    with np.errstate(all="ignore"):
        out = np.full(rhs.shape, np.nan)
        for row in range(matrix.shape[0]):
            try:
                out[row] = np.linalg.solve(matrix[row], rhs[row])
            except np.linalg.LinAlgError:
                pass
        return out


@lru_cache(maxsize=64)
def _host_stencil_cached(times_bytes, n, half):
    t = np.frombuffer(times_bytes, dtype=np.float64, count=n)
    with np.errstate(all="ignore"):
        out = _stencil_arrays(np, _batched_numpy_solve, padded_axis_numpy(t), half)
    rows = slice(2, n + 2)
    return tuple(np.ascontiguousarray(v[rows]) for v in out) + (padded_axis_numpy(t),)


def _batched_numpy_solve(matrix, rhs):
    try:
        return np.linalg.solve(matrix, rhs)
    except np.linalg.LinAlgError:  # a singular row (repeated times)
        return _numpy_solve(matrix, rhs)


def host_stencil(t, half):
    """Host (NumPy) version of the padded five-cadence rule, cached per axis.

    Returns ``(weights, index, reach, valid, even, padded_times)``.
    """
    t = np.ascontiguousarray(np.asarray(t, dtype=np.float64))
    return _host_stencil_cached(t.tobytes(), int(t.size), float(half))


def padded_axis_numpy(t):
    first, last = t[1] - t[0], t[-1] - t[-2]
    return np.concatenate([t[:1] - 2.0 * first, t[:1] - first, t,
                           t[-1:] + last, t[-1:] + 2.0 * last])


def cadence_stencil(t, half):
    """Five-cadence weights that average quartics over each exposure exactly.

    Returns ``(weights, index, reach, valid, even)``: the boxcar average of cadence
    ``i`` is approximated by ``sum_k weights[i, k] * f(t[index[i, k]])``.
    ``reach`` is the largest distance from ``t[i]`` to a neighbour used, and
    ``valid`` is False where the neighbours are too close together (the
    weights would amplify rounding) or too far apart; those cadences keep a
    one-hot weight and must be integrated by the contact rule.  ``even`` marks
    symmetric neighbour sets.  ``t`` must be
    sorted.  Nothing here depends on the model, so it is computed once per
    time axis and carries no gradient.
    """
    t = jax.lax.stop_gradient(jnp.asarray(t, dtype=jnp.float64))
    return _stencil_arrays(jnp, jnp.linalg.solve, t, half)


def _class_margin(exposure, even):
    """Margin in days for each cadence (very negative when none is needed)."""
    def days(margin):
        if margin == -math.inf:
            return -1.0e6
        return 1.0e6 if margin == math.inf else margin * exposure.exposure_time
    return jnp.where(even, days(exposure.margin), days(exposure.uneven_margin))


def padded_axis(t):
    """The time axis with two virtual cadences at each end.

    The virtual cadences continue the first and last spacing, so the end
    cadences get symmetric neighbours; the model is evaluated there too (four
    extra evaluations) but they are not returned.
    """
    first = t[1] - t[0]
    last = t[-1] - t[-2]
    return jnp.concatenate([t[:1] - 2.0 * first, t[:1] - first, t,
                            t[-1:] + last, t[-1:] + 2.0 * last])


def _stencil_on_padded(t, half):
    weights, index, reach, valid, even = cadence_stencil(padded_axis(t), half)
    rows = slice(2, int(t.shape[0]) + 2)
    return weights[rows], index[rows], reach[rows], valid[rows], even[rows]


_BAND = 2 * (_STENCIL - 1) + 1


def _band_weights(weights, index):
    """Neighbour weights as a band, column ``j`` multiplying cadence ``i + j - 4``.

    Applying the rule then needs only static slices of the padded values
    (no gather, whose gradient is a slow scatter on CPU).
    """
    xp = np if isinstance(weights, np.ndarray) else jnp
    n = weights.shape[0]
    shift = index - (xp.arange(n)[:, None] + 2) + (_STENCIL - 1)
    columns = xp.arange(_BAND)
    return xp.sum(weights[:, :, None] * (shift[:, :, None] == columns[None, None, :]), axis=1)


def selective_capacity(exposure, t, groups=False, outer=None):
    """Static bounds ``(refine, split)`` for the selective rule on a sorted axis.

    With ``groups=True`` also returns the bound on the cadences within one
    exposure of a contact that cannot contain it.  ``outer`` (default: the
    setting's ``outer_contacts``) counts the outer contacts one-sided, for
    signals that vanish outside them.

    Cadences without usable neighbours and cadences with uneven neighbours
    count once each; each of the ``exposure.contacts`` contacts can then
    claim at most the largest number of even cadences whose margin interval
    covers one point.
    """
    times = np.asarray(t, dtype=np.float64).ravel()
    n = times.size
    if n < _STENCIL or exposure.contacts is None:
        return (n, n, 0) if groups else (n, n)
    half = 0.5 * exposure.exposure_time
    _, _, reach, valid, even, _ = host_stencil(times, half)
    invalid = int(np.count_nonzero(~valid))
    count = invalid
    if exposure.uneven_margin != -math.inf:
        count += int(np.count_nonzero(valid & ~even))
    if outer is None:
        outer = exposure.outer_contacts
    contacts = exposure.contacts
    outer_count = contacts // 2 if outer else 0  # two of every four transit contacts
    near = near_outer = 0
    if exposure.margin != -math.inf:
        radius = np.maximum(reach, half) + exposure.margin * exposure.exposure_time
        use = valid & even & (radius > 2.0 * half)
        if np.any(use):
            centre, reach_use = times[use], radius[use]
            # Contacts c for which cadence i is beyond one exposure but inside
            # its margin: c in (t_i - r_i, t_i - 2h) or (t_i + 2h, t_i + r_i).
            before = (centre - reach_use, centre - 2.0 * half)
            after = (centre + 2.0 * half, centre + reach_use)
            near = _max_overlap(np.concatenate([before[0], after[0]]),
                                np.concatenate([before[1], after[1]]))
            # An outer contact of a signal that vanishes outside it only needs
            # the cadences on its inner side.
            near_outer = max(_max_overlap(*before), _max_overlap(*after))
    needs_contact_rule = exposure.margin != -math.inf or exposure.uneven_margin != -math.inf
    straddle = contacts * _max_covering(times, half)
    close = contacts * _max_annulus(times, half, 2.0 * half)
    if not needs_contact_rule:
        straddle, close = min(straddle, invalid), min(close, invalid)
    # Each class is capped at the number of cadences on its own (the classes
    # are disjoint, but their bounds are not tight jointly).
    near_total = min(n, outer_count * near_outer + (contacts - outer_count) * near + count)
    straddle, close = min(straddle, n), min(close, n)
    refine = straddle + close + near_total
    if groups:
        return int(refine), int(straddle), int(close)
    return int(refine), int(straddle)


def _max_annulus(times, inner, outer):
    """Largest number of cadences with inner < |t - c| <= outer for one c."""
    eps = 1e-9 * max(outer, 1e-30)
    lower = np.concatenate([times - outer - eps, times + inner - eps])
    upper = np.concatenate([times - inner + eps, times + outer + eps])
    return _max_overlap(lower, upper)


def _max_overlap(lower, upper):
    """Largest number of the open intervals (lower, upper) sharing a point."""
    ones = np.ones(lower.size)
    events = np.concatenate([np.stack([lower, ones], 1), np.stack([upper, -ones], 1)])
    events = events[np.lexsort((events[:, 1], events[:, 0]))]  # closings first
    return int(np.max(np.cumsum(events[:, 1])))


def _max_covering(times, radius):
    """Largest number of cadences within ``radius`` (inclusive) of one point."""
    ones = np.ones(times.size)
    events = np.concatenate([np.stack([times - radius, ones], 1),
                             np.stack([times + radius, -ones], 1)])
    events = events[np.lexsort((-events[:, 1], events[:, 0]))]  # openings first
    return int(np.max(np.cumsum(events[:, 1])))


def _is_concrete(value):
    return not isinstance(value, jax.core.Tracer)


def evaluate_parts(evaluate, parts):
    """Evaluate the signal on several time arrays with one call.

    A signal may provide ``evaluate.parts(list_of_times)``, for example to
    keep the mid-time orbit shared across channels while the contact nodes
    differ per channel; otherwise the arrays are joined.
    """
    many = getattr(evaluate, "parts", None)
    if many is not None:
        return tuple(many(list(parts)))
    sizes = [int(part.shape[0]) for part in parts]
    values = evaluate(jnp.concatenate(parts))
    out, position = [], 0
    for size in sizes:
        out.append(values[position:position + size])
        position += size
    return tuple(out)


def _contact_nodes(t, exposure, offsets, half, clamp, reach, valid, even, capacity,
                   straddle_cadences, close_cadences, outside):
    """Static-size set of cadences near contacts, and their quadrature nodes."""
    # Classes: exposures that can contain a contact (split rule), those
    # within one exposure of it (full node count), and the rest of the
    # cadences inside their margin or without usable neighbours.  Each class
    # has a static size from the host; jnp.nonzero compacts it in O(n)
    # (top_k sorts and is far slower on CPU).  Unused slots point past the
    # end and are dropped.
    n = int(t.shape[0])
    distance = jnp.min(jnp.abs(offsets), axis=-1)
    key = distance - jnp.maximum(reach, half) - _class_margin(exposure, even)
    needs = jnp.where(valid, key < 0.0, True)
    if outside is not None:
        needs = needs & ~outside  # exact at the mid-time value
    straddle_count = min(int(straddle_cadences or 0), capacity)
    close_count = min(int(close_cadences or 0), capacity - straddle_count)
    masks = (needs & (distance <= half),
             needs & (distance > half) & (distance <= 2.0 * half),
             needs & (distance > 2.0 * half))
    sizes = (straddle_count, close_count, capacity - straddle_count - close_count)
    rules = (("split", exposure.split_nodes),
             ("anchored", exposure.split_nodes if exposure.close_nodes is None
              else exposure.close_nodes),
             ("anchored", exposure.near_nodes))
    groups = [(jnp.nonzero(mask, size=size, fill_value=n)[0], rule, nodes)
              for mask, size, (rule, nodes) in zip(masks, sizes, rules)]
    pieces = []
    for rows, rule, order_count in groups:
        if rows.shape[0] == 0:
            continue
        safe = jnp.minimum(rows, n - 1)
        if rule == "split":
            x, w = _split_rule(offsets[safe], half, clamp, order_count, exposure.split_contacts)
        else:
            lower = jnp.full(rows.shape, -half)
            upper = jnp.full(rows.shape, half)
            left, right = _anchors(offsets[safe], lower, upper, clamp)
            x, w = _anchored_rule(lower, upper, left, right, order_count)
        pieces.append((rows, t[safe, None] + x, w))
    return jnp.concatenate([jnp.reshape(x, (-1,)) for _, x, _ in pieces]), pieces


@partial(jax.jit, static_argnames=("exposure", "capacity", "straddle", "close", "outer_pair"))
def _plan_contact_nodes(t, period, contact_times, contact_valid, reach, valid, even, *,
                        exposure, capacity, straddle, close, outer_pair):
    """Contact-rule nodes and weights for a concrete time axis.

    Jitted so that the trace is cached: koala traces the same model many
    times (optimizer, Laplace, samplers, diagnostics), and with a cached
    plan only the signal itself is traced again.
    """
    half = 0.5 * exposure.exposure_time
    clamp = _ANCHOR_CLAMP * half
    offsets = jax.lax.stop_gradient(_contact_offsets(t, period, contact_times, contact_valid))
    outside = _outside_mask(offsets, half, outer_pair)
    if capacity == 0:
        return outside, jnp.zeros((0,)), ()
    node_times, pieces = _contact_nodes(t, exposure, offsets, half, clamp, reach, valid, even,
                                        capacity, straddle, close, outside)
    return outside, node_times, tuple((rows, w) for rows, _, w in pieces)


def _outside_mask(offsets, half, outer_pair):
    if outer_pair is None:
        return None
    first, last = outer_pair
    return (offsets[:, first] > half) | (offsets[:, last] < -half)


@partial(jax.jit, static_argnames=("columns",))
def _combine(band, values, node_values, outside, refined_rows, *, columns):
    n = band.shape[0]
    padded = jnp.pad(values, (2, 2))
    averaged = sum(band[:, j] * padded[j:j + n] for j in columns)
    if outside is not None:
        # Exposures wholly outside the outer contacts of a signal that
        # vanishes there are exact at their mid-time value (zero).
        averaged = jnp.where(outside, values[2:n + 2], averaged)
    position = 0
    for rows, w in refined_rows:
        size = w.size
        refined = _weighted_mean(jnp.reshape(node_values[position:position + size], w.shape), w)
        averaged = averaged.at[rows].set(refined, mode="drop")
        position += size
    return averaged


def _selective_concrete(evaluate, t, exposure, period, contact_times, contact_valid,
                        concrete_t, outer_pair):
    """The selective rule on a concrete axis: host weights, cached plans."""
    half = 0.5 * exposure.exposure_time
    weights, index, reach, valid, even, padded = host_stencil(concrete_t, half)
    capacity, straddle, close = selective_capacity(exposure, concrete_t, groups=True,
                                                   outer=outer_pair is not None)
    band = _band_weights(weights, index)
    columns = tuple(j for j in range(_BAND) if np.any(band[:, j] != 0.0))
    outside, node_times, refined_rows = _plan_contact_nodes(
        t, period, contact_times, contact_valid, reach, valid, even, exposure=exposure,
        capacity=capacity, straddle=straddle, close=close, outer_pair=outer_pair)
    if capacity == 0:
        values = evaluate(jnp.asarray(padded))
        node_values = jnp.zeros((0,))
    else:
        values, node_values = evaluate_parts(evaluate, (jnp.asarray(padded), node_times))
    return _combine(band, values, node_values, outside, refined_rows, columns=columns)


def _selective_average(evaluate, t, exposure, offsets, half, clamp, outside=None):
    """The selective rule on a traced time axis (weights computed in the trace)."""
    n = int(t.shape[0])
    weights, index, reach, valid, even = _stencil_on_padded(t, half)
    padded = padded_axis(t)
    refine = exposure.refine_cadences
    if outside is None and exposure.outer_contacts:
        refine = exposure.refine_two_sided  # counted for a signal that need not vanish
    capacity = 3 * n if refine is None else int(refine)
    straddle_cadences = n if refine is None else exposure.split_cadences
    close_cadences = n if refine is None else exposure.close_cadences
    if capacity == 0:
        values, node_values, pieces = evaluate(padded), jnp.zeros((0,)), []
    else:
        node_times, pieces = _contact_nodes(t, exposure, offsets, half, clamp, reach, valid, even,
                                            capacity, straddle_cadences, close_cadences, outside)
        values, node_values = evaluate_parts(evaluate, (padded, node_times))
    return _combine(_band_weights(weights, index), values, node_values, outside,
                    tuple((rows, w) for rows, _, w in pieces), columns=tuple(range(_BAND)))


def exposure_average(evaluate, t, exposure, period, contact_times, contact_valid,
                     outer_contacts=None):
    """Boxcar-average ``evaluate`` over each cadence's exposure.

    ``evaluate`` maps a one-dimensional array of times to the instantaneous
    signal at those times.  ``contact_times`` holds one reference time per
    contact (any epoch); ``contact_valid`` masks contacts that do not exist
    (for example the inner contacts of a grazing transit).
    ``outer_contacts=(first, last)`` names the outer contacts of a signal that
    is zero outside them; the selective rule then keeps the mid-time value
    for exposures entirely outside.
    """
    concrete_t = np.asarray(t, dtype=np.float64) if _is_concrete(t) else None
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
    if exposure.selective and n >= _STENCIL and concrete_t is not None:
        pair = outer_contacts if (outer_contacts is not None and exposure.outer_contacts) else None
        return _selective_concrete(evaluate, t, exposure, period, contact_times, contact_valid,
                                   concrete_t, pair)
    offsets = jax.lax.stop_gradient(_contact_offsets(t, period, contact_times, contact_valid))
    if exposure.selective and n >= _STENCIL:
        pair = outer_contacts if (outer_contacts is not None and exposure.outer_contacts) else None
        return _selective_average(evaluate, t, exposure, offsets, half, clamp,
                                  _outside_mask(offsets, half, pair))
    if exposure.selective:
        exposure = ExposureIntegration(exposure.exposure_time, exposure.split_nodes,
                                       exposure.split_nodes, None,
                                       split_contacts=exposure.split_contacts)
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


_orbit_contact_times_jit = jax.jit(orbit_contact_times,
                                   static_argnames=("circular", "eclipse", "transit"))


def integrate_planet_signal(evaluate, t, exposure, *, period, t0, a_rs, b, rors,
                            ecc=0.0, omega=0.0, circular=False, eclipse=False,
                            radii=None, vanishes_outside=False):
    """Exposure-average one planet's signal with its own contact points.

    ``vanishes_outside`` declares that the signal is exactly zero outside
    the outer transit contacts (a transit with no eclipse, phase curve or
    spots), so exposures there are exact at their mid-time value.
    """
    if radii is None:
        # Jitted so repeated traces of the same model reuse the cached trace.
        contacts, valid = _orbit_contact_times_jit(
            period, t0, a_rs, b, rors, ecc, omega, circular=circular, eclipse=eclipse)
    else:
        contacts, valid = orbit_contact_times(
            period, t0, a_rs, b, rors, ecc, omega, circular=circular,
            eclipse=eclipse, radii=radii,
        )
    outer = (0, 3) if vanishes_outside and not eclipse and radii is None else None
    return exposure_average(evaluate, t, exposure, period, contacts, valid, outer_contacts=outer)


# --------------------------------------------------------------------------- #
# Error bound of the five-cadence rule
# --------------------------------------------------------------------------- #

# Largest error of the five-cadence rule for the unit contact term
# g(t) = ((t - t_c) / t_exp)_+^{3/2}, over every usable cadence whose clearance
# (distance from the contact to the span of the cadence and its neighbours,
# in exposures) is at least -5, -4.75, ..., 14.  The maximum runs over
# spacings 0.2-2.25 t_exp, 48 phases, array ends, one- and two-cadence gaps
# and both orientations, rounded up; beyond the sampled range the uneven
# table falls as clearance^-1.5, slower than the sampled decay.
# tests/test_exposure_integration.py recomputes a subset.
_TABLE_START, _TABLE_STEP = -5.0, 0.25
_EVEN_ERROR = (
    0.0481, 0.0481, 0.0481, 0.0469, 0.0461, 0.0436, 0.0436, 0.0404, 0.0404, 0.0382,
    0.0356, 0.0335, 0.0319, 0.0283, 0.0234, 0.017, 0.0116, 0.00751, 0.00342, 0.00278,
    0.000303, 0.00011, 7.51e-05, 5.63e-05, 4.12e-05, 3.25e-05, 2.61e-05, 2.04e-05,
    1.68e-05, 1.4e-05, 1.13e-05, 9.55e-06, 8.14e-06, 6.77e-06, 5.85e-06, 5.08e-06,
    4.31e-06, 3.78e-06, 3.33e-06, 2.87e-06, 2.55e-06, 2.27e-06, 1.98e-06, 1.78e-06,
    1.6e-06, 1.41e-06, 1.27e-06, 1.15e-06, 1.03e-06, 9.32e-07, 8.5e-07, 7.63e-07,
    6.99e-07, 6.41e-07, 5.79e-07, 5.33e-07, 4.92e-07, 4.47e-07, 4.14e-07, 3.83e-07,
    3.5e-07, 3.25e-07, 3.03e-07, 2.78e-07, 2.59e-07, 2.42e-07, 2.23e-07, 2.09e-07,
    1.95e-07, 1.81e-07, 1.7e-07, 1.59e-07, 1.48e-07, 1.39e-07, 1.31e-07, 1.22e-07,
    1.16e-07,
)
_UNEVEN_ERROR = (
    0.106, 0.106, 0.106, 0.106, 0.106, 0.106, 0.106, 0.106, 0.106, 0.106, 0.104, 0.103,
    0.103, 0.0782, 0.0718, 0.0587, 0.0418, 0.0328, 0.021, 0.0106, 0.00576, 0.00288,
    0.00187, 0.00131, 0.000959, 0.000725, 0.000562, 0.000445, 0.000358, 0.000292,
    0.000242, 0.000205, 0.000173, 0.000147, 0.000126, 0.000109, 9.4e-05, 8.2e-05,
    7.2e-05, 6.35e-05, 5.63e-05, 5.01e-05, 4.52e-05, 4.05e-05, 3.64e-05, 3.29e-05,
    2.97e-05, 2.7e-05, 2.46e-05, 2.24e-05, 2.05e-05, 1.88e-05, 1.73e-05, 1.6e-05,
    1.48e-05, 1.36e-05, 1.02e-05, 8.33e-06, 7.83e-06, 7.36e-06, 6.93e-06, 6.68e-06,
    6.44e-06, 6.22e-06, 6.01e-06, 5.81e-06, 5.62e-06, 5.44e-06, 5.27e-06, 5.11e-06,
    4.96e-06, 4.81e-06, 4.68e-06, 4.54e-06, 4.42e-06, 4.3e-06, 4.18e-06,
)


def table_clearance(table, level):
    """Smallest tabulated clearance whose error, and all beyond, is <= level."""
    values = np.asarray(table)
    if values[0] <= level:
        return -math.inf
    above = np.flatnonzero(values > level)
    index = int(above[-1]) + 1
    if index < values.size:
        return _TABLE_START + _TABLE_STEP * index
    last = _TABLE_START + _TABLE_STEP * (values.size - 1)
    return last * (values[-1] / level) ** (1.0 / 1.5)


def contact_amplitude(exposure_days, period, a_rs, rors, ecc=0.0, ingress=None):
    """Conservative size of the ``(t - t_c)^{3/2}`` term, in flux per t_exp^{3/2}.

    Near a contact the occulted (or uncovered) lens has area
    ``(4 sqrt(2) / 3) sqrt(R) s^{3/2}`` for penetration depth ``s``, with
    ``R = p / (1 + p)`` at the outer and ``p / (1 - p)`` at the inner contact.
    The flux is that area times the intensity at the limb over the stellar
    flux, ``I(0) / F <= 1 / pi`` for any limb-darkened (not brightened) star,
    and ``s = zdot (t - t_c)`` with ``zdot`` at most the orbital speed.  The
    radius ratio is widened by 1.5 (capped at 0.5) and the speed by 1.25 to
    cover the posterior; eclipses obey the same bound when the planet's
    surface brightness is below the star's.  The factor ``1 + 4 t_exp /
    tau_ingress`` covers the next terms of the expansion, which are smaller by
    roughly the planet's motion across the neighbours over its diameter.
    """
    period, a_rs, rors = (float(np.ravel(v)[0]) for v in (period, a_rs, rors))
    ecc = min(max(float(np.ravel(ecc)[0]), 0.0), 0.99)
    speed = 1.25 * 2.0 * np.pi * a_rs / period * np.sqrt((1.0 + ecc) / (1.0 - ecc))
    radius = min(1.5 * abs(rors), 0.5)
    curvature = radius / (1.0 - radius)
    amplitude = 4.0 * np.sqrt(2.0) / (3.0 * np.pi) * np.sqrt(curvature)
    amplitude *= (speed * float(exposure_days)) ** 1.5
    if ingress is None or not ingress > 0.0:
        return 2.0 * amplitude
    return amplitude * (1.0 + 4.0 * float(exposure_days) / float(ingress))


def selective_margins(tolerance, amplitudes, ingresses, exposure_days):
    """Margins (exposures) for even and uneven neighbour sets.

    Each cadence's error is at most ``N A e(c)`` with ``A`` the largest
    contact amplitude, ``e`` the tabulated unit error at clearance ``c`` and
    ``N`` the number of contacts that can be near one cadence: one when an
    ingress lasts longer than twice the margin plus the neighbours' reach,
    two otherwise.
    """
    amplitude = max(amplitudes)
    margins = []
    for table in (_EVEN_ERROR, _UNEVEN_ERROR):
        margin = table_clearance(table, tolerance / amplitude)
        tau = min(ingresses) if ingresses else 0.0
        if not (tau > 2.0 * (max(margin, 0.0) + _REACH_MAX) * exposure_days):
            margin = table_clearance(table, tolerance / (2.0 * amplitude))
        margins.append(margin)
    return tuple(margins)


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
    contacts = count_contacts(times, exposure_time, periods, t0s=t0s, half_windows=half_windows,
                              eclipse=eclipse, outline=outline)
    spacing = np.diff(times)
    spacing = spacing[spacing > 0]
    overlap = 1 if spacing.size == 0 else max(1, int(np.ceil(exposure_time / np.min(spacing) - 1e-9)))
    return int(min(n, contacts * overlap * per_contact)), int(min(n, contacts * overlap))


def count_contacts(t, exposure_time, periods, *, t0s=None, half_windows=None, eclipse=False,
                   outline=False):
    """Number of contacts (all epochs) whose exposures can touch the data."""
    times = np.sort(np.asarray(t, dtype=np.float64).ravel())
    periods = np.atleast_1d(np.asarray(periods, dtype=np.float64))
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
    return 2 * contacts if outline else contacts


def parse_exposure_setting(value):
    """Validate ``flags.exposure_integration``: ``auto``, ``full``, ``off`` or a node count."""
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
    if text in {"auto", "full", "off"}:
        return text
    if text.isdigit():
        return parse_exposure_setting(int(text))
    raise ValueError(
        "flags.exposure_integration must be 'auto', 'full', 'off', or a positive integer.")


DEFAULT_TOLERANCE = 1.0e-8


def parse_exposure_tolerance(value):
    """Validate ``flags.exposure_tolerance`` (relative flux, default 1e-8)."""
    if value is None:
        return DEFAULT_TOLERANCE
    tolerance = float(value)
    if not np.isfinite(tolerance) or not 1e-13 <= tolerance <= 1e-4:
        raise ValueError("flags.exposure_tolerance must be between 1e-13 and 1e-4 (relative flux).")
    return tolerance


def resolve_exposure_integration(setting, exposure_seconds, t, *, period, a_rs, b, rors,
                                 ecc=0.0, omega=0.0, t0=None, eclipse=False, outline=False,
                                 tolerance=None, label="data", log=print):
    """Build the :class:`ExposureIntegration` for one data set (or ``None``).

    ``setting`` is the parsed ``flags.exposure_integration`` value.  ``auto``
    is the selective rule: one evaluation per cadence plus the contact rule
    where :func:`contact_amplitude` and the tabulated error say the
    five-cadence rule could miss ``tolerance`` (default 1e-8).  ``full``
    integrates every cadence with nodes chosen from ``t_exp / tau_ingress``;
    an integer uses that many nodes per piece everywhere.  Non-circular
    planet outlines (``outline``) and unsorted time axes use ``full``.
    """
    setting = parse_exposure_setting(setting)
    if setting == "off":
        log(f"[exposure] {label}: exposure integration off (instantaneous model).")
        return None
    tolerance = parse_exposure_tolerance(tolerance)
    exposure_seconds = float(exposure_seconds)
    if not np.isfinite(exposure_seconds) or exposure_seconds <= 0.0:
        raise ValueError(
            f"{label}: exposure time must be positive to integrate the model; "
            "set exposure_time (seconds) or flags.exposure_integration: off."
        )
    exposure_days = exposure_seconds / SECONDS_PER_DAY
    times = np.asarray(t, dtype=np.float64).ravel()
    periods = np.atleast_1d(np.asarray(period, dtype=np.float64))
    n_planets = periods.size
    geometry = [np.broadcast_to(np.atleast_1d(np.asarray(v, dtype=np.float64)), (n_planets,))
                for v in (a_rs, b, rors, ecc, omega)]
    taus = [ingress_duration(periods[i], *(g[i] for g in geometry)) for i in range(n_planets)]
    tau = min(taus) if taus else 0.0
    ratio = exposure_days / tau if tau > 0 else math.inf
    nodes, split, per_contact, contacts = auto_settings(ratio)
    if setting not in ("auto", "full"):
        nodes = split = int(setting)
    # Conjunction half-windows: the longest transit any radius up to sqrt(0.5)
    # and any impact parameter can give, plus 0.1 d for a sampled epoch.
    half_windows = [0.1 + outer_half_duration(periods[i], geometry[0][i], 0.0, 0.5 ** 0.5,
                                              geometry[3][i], geometry[4][i])
                    for i in range(n_planets)]
    t0s = None if t0 is None else np.atleast_1d(t0)
    selective = setting == "auto"
    if selective and outline:
        log(f"[exposure] {label}: non-circular outline; using the full rule.")
        selective = False
    if selective and (times.size < _STENCIL or np.any(np.diff(times) < 0.0)
                      or np.any(~np.isfinite(periods)) or np.any(periods <= 0.0)):
        selective = False
    if selective:
        amplitudes = [contact_amplitude(exposure_days, periods[i], geometry[0][i],
                                        geometry[2][i], geometry[3][i], taus[i])
                      for i in range(n_planets)]
        margin, uneven = selective_margins(tolerance, amplitudes, taus, exposure_days)
        if uneven > _MAX_MARGIN:
            uneven = math.inf  # integrate every cadence with uneven neighbours
        if margin > _MAX_MARGIN:
            log(f"[exposure] {label}: contact margin above {_MAX_MARGIN:g} exposures; "
                "using the full rule.")
            selective = False
    if selective:
        # Nodes at a contact (from a convergence study on the validation
        # grid): when t_exp/tau_ingress <= 0.1, four per piece and for the
        # cadences within one exposure of a contact and three further out;
        # otherwise the full counts and four further out.
        near, close_nodes = 4, None
        if tolerance >= 5e-9 and ratio <= 0.1:
            near = 3
            split = close_nodes = min(4, split)
        spec = ExposureIntegration(
            exposure_time=exposure_days, nodes=nodes, split_nodes=split,
            split_contacts=contacts, selective=True, near_nodes=near, close_nodes=close_nodes,
            margin=margin,
            uneven_margin=uneven, tolerance=tolerance,
            outer_contacts=not eclipse,
            contacts=count_contacts(times, exposure_days, periods, t0s=t0s,
                                    half_windows=half_windows, eclipse=eclipse),
        )
        spec = _sized(spec, times)
        reach = "no" if margin == -math.inf else f"{margin:.3g}"
        log(
            f"[exposure] {label}: integrating over t_exp = {exposure_seconds:.4g} s "
            f"(t_exp/tau_ingress = {ratio:.3g}) to {tolerance:.0e}: one evaluation per "
            f"integration with a five-integration correction; the contact rule ({split} nodes "
            f"per piece, {near} to {close_nodes or split} beside a contact) for at most "
            f"{spec.refine_cadences} integrations "
            f"(contact margin {reach} exposures)."
        )
        return spec
    refine, split_cadences = max_contact_cadences(
        times, exposure_days, periods, t0s=t0s, half_windows=half_windows, eclipse=eclipse,
        outline=outline, per_contact=per_contact,
    )
    spec = ExposureIntegration(
        exposure_time=exposure_days, nodes=nodes, split_nodes=split,
        refine_cadences=refine, split_cadences=split_cadences, split_contacts=contacts,
    )
    log(
        f"[exposure] {label}: integrating over t_exp = {exposure_seconds:.4g} s "
        f"(t_exp/tau_ingress = {ratio:.3g}) with the full rule; {nodes} nodes per integration, "
        f"{split} for the {refine} integrations nearest a contact."
    )
    return spec


def exposure_for_times(exposure, t):
    """The same setting with its static bounds sized for another time axis."""
    if exposure is None or not exposure.selective:
        return exposure
    return _sized(exposure, t)


def _sized(exposure, t):
    refine, split, close = selective_capacity(exposure, t, groups=True)
    two_sided = selective_capacity(exposure, t, outer=False)[0]
    return replace(exposure, refine_cadences=refine, split_cadences=split,
                   close_cadences=close, refine_two_sided=two_sided)


def exposure_identity(exposure):
    """JSON-ready identity of an exposure setting for artifact fingerprints."""
    if exposure is None:
        return "instantaneous"
    identity = {"exposure_time_days": exposure.exposure_time, "nodes": exposure.nodes,
                "split_nodes": exposure.split_nodes,
                "refine_cadences": exposure.refine_cadences,
                "split_cadences": exposure.split_cadences,
                "split_contacts": exposure.split_contacts}
    if exposure.selective:
        identity.update(rule="selective", near_nodes=exposure.near_nodes,
                        margin=exposure.margin, uneven_margin=exposure.uneven_margin,
                        contacts=exposure.contacts, close_cadences=exposure.close_cadences,
                        close_nodes=exposure.close_nodes,
                        outer_contacts=exposure.outer_contacts,
                        refine_two_sided=exposure.refine_two_sided,
                        tolerance=exposure.tolerance)
    return identity


def pad_window_duration(duration, exposure):
    """Transit-window envelope widened so every overlapping exposure is kept."""
    if exposure is None:
        return duration
    return np.asarray(duration, dtype=np.float64) + float(exposure.exposure_time) * (1.0 + 1e-6)


__all__ = [
    "EXPOSURE_KEY",
    "ExposureIntegration",
    "DEFAULT_TOLERANCE",
    "auto_settings",
    "cadence_stencil",
    "contact_amplitude",
    "count_contacts",
    "exposure_average",
    "exposure_for_times",
    "exposure_identity",
    "ingress_duration",
    "integrate_planet_signal",
    "max_contact_cadences",
    "orbit_contact_times",
    "outer_half_duration",
    "pad_window_duration",
    "parse_exposure_setting",
    "parse_exposure_tolerance",
    "resolve_exposure_integration",
    "selective_capacity",
    "selective_margins",
]
