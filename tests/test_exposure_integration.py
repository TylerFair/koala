"""Exposure integration: parity, gradients, and coverage of every model path.

The reference integrates koala's own instantaneous model with an independent
contact search and plain composite Gauss-Legendre quadrature
(tests/reference_exposure_integration.py).  The gate is 1e-9 in flux for the
full rule and the selective rule at tolerance 1e-9, and the tolerance itself
for the default selective rule (1e-8).
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "1")

import hashlib

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import pytest

from models.exposure import (
    DEFAULT_TOLERANCE,
    EXPOSURE_KEY,
    ExposureIntegration,
    _EVEN_ERROR,
    _TABLE_START,
    _TABLE_STEP,
    _UNEVEN_ERROR,
    auto_settings,
    cadence_stencil,
    exposure_for_times,
    ingress_duration,
    max_contact_cadences,
    orbit_contact_times,
    pad_window_duration,
    parse_exposure_setting,
    parse_exposure_tolerance,
    resolve_exposure_integration,
    selective_capacity,
)
from models.jaxoplanet.core import build_transit_window_indices, compute_transit_model
from reference_exposure_integration import contact_times_numpy, integrate_reference

jax.config.update("jax_enable_x64", True)

DAY = 86400.0
GATE = 1e-9


def _params(period, a_rs, b, rors, u=(0.35, 0.2), ecc=0.0, omega=0.0, **extra):
    return dict(
        period=jnp.array([period]), t0=jnp.array([0.0]), a_rs=jnp.array([a_rs]),
        b=jnp.array([b]), rors=jnp.array([rors]), u=jnp.asarray(u, dtype=jnp.float64),
        ecc=jnp.array([ecc]), omega=jnp.array([omega]), **extra,
    )


def _cadences(contacts, exposure_days, period):
    """Cadences straddling, touching and just missing every contact."""
    shifts = np.linspace(-1.5, 1.5, 25) * exposure_days
    special = np.array([-0.5, 0.5, -0.5 - 1e-9, 0.5 + 1e-9]) * exposure_days
    near = [c + np.concatenate([shifts, special]) for c in contacts]
    span = np.linspace(contacts[0] - 3 * exposure_days, contacts[-1] + 3 * exposure_days, 60)
    return np.sort(np.concatenate(near + [span, [0.0, 0.3 * period]]))


# (setting, tolerance, gate): the full rule, the default selective rule, and
# the selective rule asked for 1e-9.
RULES = [("full", None, GATE), ("auto", None, DEFAULT_TOLERANCE), ("auto", 1e-9, GATE)]


def _spec(params, exposure_seconds, t, period, setting="auto", **options):
    """The setting koala would choose for this geometry and cadence."""
    value = lambda name, default=0.0: float(np.ravel(params.get(name, default))[0])
    return resolve_exposure_integration(
        setting, exposure_seconds, np.asarray(t), period=period, a_rs=value("a_rs"),
        b=value("b"), rors=value("rors"), ecc=value("ecc"), omega=value("omega"),
        t0=value("t0"), log=lambda *_: None, **options)


def _reference(params, t, exposure_days, contacts, period, evaluate=compute_transit_model):
    instantaneous = jax.jit(lambda times: evaluate(params, times))
    return integrate_reference(lambda x: np.asarray(instantaneous(jnp.asarray(x))),
                               t, exposure_days, period, contacts)


GEOMETRIES = [
    # period, a_rs, b, rors: WASP-39 b, small planet, giant, grazing, near-grazing
    (4.055, 11.4, 0.45, 0.146),
    (3.0, 15.0, 0.0, 0.01),
    (1.5, 5.0, 0.3, 0.3),
    (3.0, 8.0, 1.0, 0.1),
    (3.0, 8.0, 0.899, 0.1),
    (3.0, 8.0, 1.09, 0.1),
]


def _regular_grids(contacts, exposure_days, phases=6):
    """Contiguous cadences (3% dead time) at several phases relative to the contacts."""
    cadence = 1.03 * exposure_days
    start = contacts[0] - 30 * cadence
    count = int((contacts[-1] - contacts[0]) / cadence) + 60
    return [start + phase * cadence / phases + cadence * np.arange(count) for phase in range(phases)]


@pytest.mark.parametrize("geometry", GEOMETRIES)
@pytest.mark.parametrize("exposure_seconds", [1.0, 64.0, 300.0])
def test_quadratic_parity_against_reference_integral(geometry, exposure_seconds):
    period, a_rs, b, rors = geometry
    params = _params(period, a_rs, b, rors)
    contacts = contact_times_numpy(period, 0.0, a_rs, b, rors)
    days = exposure_seconds / DAY
    # Exposures that straddle, touch or just miss every contact.
    t = _cadences(contacts, days, period)
    reference = _reference(params, t, days, contacts, period)
    full = _spec(params, exposure_seconds, t, period, "full")
    assert full.refine_cadences == t.size
    for setting, tolerance, gate in RULES:
        spec = _spec(params, exposure_seconds, t, period, setting, tolerance=tolerance)
        flux = compute_transit_model({**params, EXPOSURE_KEY: spec}, jnp.asarray(t))
        assert np.max(np.abs(np.asarray(flux) - reference)) <= gate, (setting, tolerance)
    # Contiguous cadences with the automatic static bounds.
    if exposure_seconds < 10.0:
        return  # covered by the dense set; keeps the CPU test short
    for grid in _regular_grids(contacts, days):
        reference = _reference(params, grid, days, contacts, period)
        for setting, tolerance, gate in RULES:
            spec = _spec(params, exposure_seconds, grid, period, setting, tolerance=tolerance)
            if setting == "full":
                assert spec.refine_cadences < grid.size
            evaluate = jax.jit(lambda x, spec=spec: compute_transit_model(
                {**params, EXPOSURE_KEY: spec}, x))  # traced time axis
            flux = evaluate(jnp.asarray(grid))
            assert np.max(np.abs(np.asarray(flux) - reference)) <= gate, (setting, tolerance)


@pytest.mark.parametrize("exposure_seconds", [10.0, 150.0])
def test_power2_and_high_order_laws_match_reference(exposure_seconds):
    period, a_rs, b, rors = 4.055, 11.4, 0.45, 0.146
    days = exposure_seconds / DAY
    contacts = contact_times_numpy(period, 0.0, a_rs, b, rors)
    t = _cadences(contacts, days, period)
    cases = [
        _params(period, a_rs, b, rors, u=jnp.zeros(12), c1=0.7, c2=0.6, _power2_exact=True,
                _ld_profile="power2"),
        _params(period, a_rs, b, rors, u=(0.4, 0.1, -0.05, 0.02), _jaxoplanet_kernel="stock"),
    ]
    grid = _regular_grids(contacts, days, phases=1)[0]
    for params in cases:
        for times in (t, grid):
            reference = _reference(params, times, days, contacts, period)
            for setting, tolerance, gate in RULES:
                spec = _spec(params, exposure_seconds, times, period, setting, tolerance=tolerance)
                flux = compute_transit_model({**params, EXPOSURE_KEY: spec}, jnp.asarray(times))
                assert np.max(np.abs(np.asarray(flux) - reference)) <= gate, (setting, tolerance)


def test_eccentric_orbit_contacts_and_parity():
    period, a_rs, b, rors, ecc, omega = 4.9, 15.0, 0.2, 0.06, 0.26, 0.33
    times, valid = orbit_contact_times(period, 0.0, a_rs, b, rors, ecc, omega)
    expected = contact_times_numpy(period, 0.0, a_rs, b, rors, ecc, omega)
    assert np.all(np.asarray(valid))
    np.testing.assert_allclose(np.asarray(times), expected, rtol=0, atol=1e-11)
    params = _params(period, a_rs, b, rors, ecc=ecc, omega=omega)
    days = 120.0 / DAY
    t = _cadences(expected, days, period)
    for times in (t, _regular_grids(expected, days, phases=1)[0]):
        reference = _reference(params, times, days, expected, period)
        for setting, tolerance, gate in RULES:
            spec = _spec(params, 120.0, times, period, setting, tolerance=tolerance)
            flux = compute_transit_model({**params, EXPOSURE_KEY: spec}, jnp.asarray(times))
            assert np.max(np.abs(np.asarray(flux) - reference)) <= gate, (setting, tolerance)


def test_eclipse_and_phase_curve_match_reference():
    from models.jaxoplanet.surface import compute_surface_model
    period, a_rs, b, rors = 1.27, 3.8, 0.1, 0.12
    days = 60.0 / DAY
    # Transit and eclipse contacts, foreground and background.
    contacts = contact_times_numpy(period, 0.0, a_rs, b, rors, eclipse=True)
    grids = (_cadences(contacts, days, period), np.arange(-0.15, 0.5 * period + 0.15, 1.03 * days))
    for model in ("eclipse", "phase_curve"):
        params = dict(period=period, t0=0.0, a_rs=a_rs, b=b, rors=rors, u=jnp.array([0.3, 0.2]),
                      eclipse_depth=800e-6, phase_c1=300e-6, phase_d1=-50e-6)
        evaluate = lambda p, times, model=model: compute_surface_model(p, times, model=model)
        for t in grids:
            reference = _reference(params, t, days, contacts, period, evaluate)
            for setting, tolerance, gate in RULES:
                spec = _spec(params, 60.0, t, period, setting, eclipse=True, tolerance=tolerance)
                flux = compute_surface_model({**params, EXPOSURE_KEY: spec}, jnp.asarray(t),
                                             model=model)
                assert np.max(np.abs(np.asarray(flux) - reference)) <= gate, (model, setting)


def test_gradients_match_finite_differences_of_reference():
    period, a_rs, b, rors = 4.055, 11.4, 0.45, 0.146
    days = 64.0 / DAY
    contacts = contact_times_numpy(period, 0.0, a_rs, b, rors)
    base = _params(period, a_rs, b, rors)
    # The full rule's gradient matches to 1e-7; the selective rule's gradient
    # is that of an approximation good to 1e-8 in flux, whose error varies on
    # the time scale of an exposure, so it is held to a looser 2e-6.
    for t, setting, atol, rtol in ((_cadences(contacts, days, period), "full", 1e-7, 1e-6),
                                   (_regular_grids(contacts, days, phases=1)[0], "auto",
                                    2e-6, 1e-5)):
        _check_gradients(base, t, days, period, _spec(base, 64.0, t, period, setting),
                         atol, rtol)


def _check_gradients(base, t, days, period, spec, atol, rtol):
    b, rors, a_rs = (float(base[name][0]) for name in ("b", "rors", "a_rs"))
    weights = np.cos(np.arange(t.size))  # a generic linear functional of the curve

    def loss(theta):
        params = {**base, "b": theta[0:1], "rors": theta[1:2], "a_rs": theta[2:3],
                  "t0": theta[3:4], "u": theta[4:6], EXPOSURE_KEY: spec}
        return jnp.sum(weights * compute_transit_model(params, jnp.asarray(t)))

    theta = np.array([b, rors, a_rs, 0.0, 0.35, 0.2])
    gradient = np.asarray(jax.grad(loss)(jnp.asarray(theta)))
    steps = np.array([1e-5, 1e-6, 1e-4, 1e-7, 1e-5, 1e-5])
    for index, step in enumerate(steps):
        values = []
        for sign in (1.0, -1.0):
            x = theta.copy()
            x[index] += sign * step
            params = {**base, "b": jnp.array([x[0]]), "rors": jnp.array([x[1]]),
                      "a_rs": jnp.array([x[2]]), "t0": jnp.array([x[3]]), "u": jnp.asarray(x[4:6])}
            shifted = contact_times_numpy(period, x[3], x[2], x[0], x[1])
            values.append(np.sum(weights * _reference(params, t, days, shifted, period)))
        numeric = (values[0] - values[1]) / (2 * step)
        assert abs(gradient[index] - numeric) <= atol + rtol * abs(numeric), index


def test_integration_changes_the_model_as_expected():
    # Sanity: integrated minus instantaneous is ~(t_exp^2/24) F'' mid-ingress.
    period, a_rs, b, rors = 4.055, 11.4, 0.45, 0.146
    params = _params(period, a_rs, b, rors)
    days = 64.0 / DAY
    contacts = contact_times_numpy(period, 0.0, a_rs, b, rors)
    centre = 0.5 * (contacts[0] + contacts[1])
    instantaneous = lambda x: compute_transit_model(params, jnp.atleast_1d(x))[0]
    second = jax.grad(jax.grad(instantaneous))(centre)
    spec = ExposureIntegration(days, 6, 6, None, split_contacts=1)
    integrated = compute_transit_model({**params, EXPOSURE_KEY: spec}, jnp.array([centre]))[0]
    difference = float(integrated - instantaneous(centre))
    assert difference != 0.0
    assert abs(difference - days ** 2 / 24 * float(second)) <= 0.02 * abs(difference)


def test_transit_window_padded_by_exposure_keeps_every_overlapping_cadence():
    period, a_rs, b, rors = 4.055, 11.4, 0.45, 0.146
    params = _params(period, a_rs, b, rors)
    days = 300.0 / DAY
    t = np.arange(-0.12, 0.12, days)
    duration = 2 * (contact_times_numpy(period, 0.0, a_rs, b, rors)[-1])
    spec = _spec(params, 300.0, t, period)
    full = compute_transit_model({**params, EXPOSURE_KEY: spec}, jnp.asarray(t))
    padded = build_transit_window_indices(t, period, 0.0, pad_window_duration(duration, spec))
    unpadded = build_transit_window_indices(t, period, 0.0, duration)
    windowed = compute_transit_model(
        {**params, EXPOSURE_KEY: spec, "_transit_window_indices": padded}, jnp.asarray(t))
    # Equal up to the choice of refined cadences (both converged).
    np.testing.assert_allclose(np.asarray(windowed), np.asarray(full), rtol=0, atol=1e-12)
    lost = np.setdiff1d(np.flatnonzero(np.asarray(full) != 0), unpadded)
    assert lost.size > 0  # the old envelope would have zeroed real signal


def test_prepared_separations_refuse_integration():
    params = _params(4.055, 11.4, 0.45, 0.146)
    params["_transit_separation"] = jnp.ones((1, 3))
    params[EXPOSURE_KEY] = ExposureIntegration(64 / DAY)
    with pytest.raises(ValueError, match="exposure-integrated"):
        compute_transit_model(params, jnp.zeros(3))


def test_vectorized_model_integrates_every_channel_including_free_t0():
    from models.jaxoplanet.builder import create_vectorized_model
    period, a_rs, b = 4.055, 11.4, 0.45
    days = 64.0 / DAY
    t = jnp.asarray(np.arange(-0.1, 0.1, days))
    spec = _spec(_params(period, a_rs, b, 0.145), 64.0, t, period)
    rors = jnp.array([[0.14], [0.15]])
    for free_t0 in (False, True):
        surface = {"model": "transit", "spots": (), "spectro_free_t0": True} if free_t0 else None
        model = create_vectorized_model(
            detrend_type="linear", ld_mode="fixed", n_planets=1, param_method="a_rs",
            surface_config=surface, exposure=spec)
        data = {"rors": rors, "c": jnp.ones(2), "v": jnp.zeros(2), "log_jitter": jnp.full(2, -9.0)}
        if free_t0:
            data["dt0"] = jnp.array([[0.0], [1e-3]])
        trace = numpyro.handlers.trace(numpyro.handlers.substitute(
            numpyro.handlers.seed(model, 0), data=data)).get_trace(
            t, jnp.full((2, t.size), 1e-3), mu_t0=jnp.array([0.0]), mu_b=jnp.array([b]),
            PERIOD=jnp.array([period]), mu_a_rs=jnp.array([a_rs]),
            ld_fixed=jnp.array([[0.3, 0.2], [0.3, 0.2]]))
        mean = trace["obs"]["fn"].base_dist.loc if hasattr(trace["obs"]["fn"], "base_dist") else trace["obs"]["fn"].loc
        for lane in range(2):
            t0 = 0.0 if not free_t0 else float(data["dt0"][lane, 0])
            params = _params(period, a_rs, b, float(rors[lane, 0]), u=(0.3, 0.2))
            params["t0"] = jnp.array([t0])
            expected = 1.0 + compute_transit_model({**params, EXPOSURE_KEY: spec}, t)
            np.testing.assert_allclose(np.asarray(mean[lane]), np.asarray(expected), rtol=0, atol=1e-12)


def test_whitelight_model_uses_the_integrated_signal():
    from koala.config import parse_planet_parameter_specs
    from models.jaxoplanet.builder import create_whitelight_model
    days = 64.0 / DAY
    t = jnp.asarray(np.arange(-0.1, 0.1, days))
    spec = _spec(_params(4.055, 11.4, 0.45, 0.146), 64.0, t, 4.055)
    specs = parse_planet_parameter_specs({
        "period": {"value": 4.055, "prior": "fixed"}, "t0": {"value": 0.0, "prior": "gaussian", "sigma": 0.01},
        "a_rs": {"value": 11.4, "prior": "uniform", "low": 5, "high": 20},
        "b": {"value": 0.45, "prior": "uniform", "low": 0, "high": 1},
        "rprs": {"value": 0.146, "prior": "uniform", "low": 0.01, "high": 0.3},
    })
    model = create_whitelight_model(detrend_type="linear", ld_mode="fixed", param_method="a_rs",
                                    parameter_priors=specs, exposure=spec)
    trace = numpyro.handlers.trace(numpyro.handlers.seed(model, 1)).get_trace(
        t, jnp.full(t.size, 1e-3), prior_params={"u": jnp.array([0.3, 0.2])})
    value = lambda name: float(trace[f"{name}_0"]["value"])
    sampled = _params(4.055, value("a_rs"), value("b"), value("rors"), u=(0.3, 0.2))
    sampled["t0"] = jnp.array([value("t0")])
    trend = trace["c"]["value"] + trace["v"]["value"] * (t - jnp.min(t))
    expected = (1.0 + compute_transit_model({**sampled, EXPOSURE_KEY: spec}, t)) * trend
    np.testing.assert_allclose(np.asarray(trace["obs"]["fn"].loc), np.asarray(expected),
                               rtol=0, atol=1e-12)


def test_harmonica_integration_matches_reference():
    pytest.importorskip("harmonica")
    from models.harmonica.core import compute_transit_model_harmonica
    period, a_rs, b, rors = 4.055, 11.4, 0.45, 0.146
    inc = float(np.arccos(b / a_rs))
    days = 64.0 / DAY
    for a1, gate in ((0.0, GATE), (0.004, 1e-7)):
        params = dict(period=period, t0=0.0, a_rs=a_rs, inc=inc, rors=rors, a1=a1,
                      u1_ld=0.3, u2_ld=0.2)
        radii = (1 + rors + abs(a1), 1 + rors - abs(a1), 1 - rors + abs(a1), 1 - rors - abs(a1))
        contacts = contact_times_numpy(period, 0.0, a_rs, b, rors, radii=radii)
        t = _cadences(contacts, days, period)
        reference = _reference(params, t, days, contacts, period, compute_transit_model_harmonica)
        spec = _spec(dict(a_rs=a_rs, b=b, rors=rors), 64.0, t, period, outline=True)
        flux = compute_transit_model_harmonica({**params, EXPOSURE_KEY: spec}, jnp.asarray(t))
        assert np.max(np.abs(np.asarray(flux) - reference)) <= gate


def test_settings_and_resolution():
    assert parse_exposure_setting(None) == "auto"
    assert parse_exposure_setting("OFF") == "off"
    assert parse_exposure_setting(6) == 6
    assert parse_exposure_setting("8") == 8
    assert parse_exposure_setting(False) == "off"  # YAML's unquoted off
    assert parse_exposure_setting(True) == "auto"
    for bad in (0, "fast", 100, 2.5):
        with pytest.raises(ValueError):
            parse_exposure_setting(bad)
    with pytest.raises(ValueError):
        ExposureIntegration(0.0)
    with pytest.raises(ValueError):
        ExposureIntegration(64.0)  # seconds passed instead of days
    assert parse_exposure_setting("Full") == "full"
    assert parse_exposure_tolerance(None) == DEFAULT_TOLERANCE == 1e-8
    assert parse_exposure_tolerance("1e-9") == 1e-9
    for bad in (0.0, -1e-8, 1.0, float("nan")):
        with pytest.raises(ValueError):
            parse_exposure_tolerance(bad)
    t = np.arange(0.0, 0.3, 64 / DAY)
    spec = resolve_exposure_integration("full", 64.0, t, period=4.055, a_rs=11.4, b=0.45,
                                        rors=0.146, t0=0.15)
    assert not spec.selective
    assert (spec.nodes, spec.split_nodes, spec.split_contacts) == (3, 5, 1)
    assert (spec.refine_cadences, spec.split_cadences) == (28, 4)
    assert auto_settings(0.0009)[:2] == (2, 4)
    assert auto_settings(2.0)[3] == 2
    eclipse = resolve_exposure_integration("full", 64.0, t, period=4.055, a_rs=11.4, b=0.45,
                                           rors=0.146, t0=0.15, eclipse=True)
    assert eclipse.refine_cadences == 28  # no eclipse within 0.3 d of this transit
    unknown = resolve_exposure_integration("full", 64.0, t, period=4.055, a_rs=11.4, b=0.45,
                                           rors=0.146)
    assert unknown.refine_cadences == 4 * 2 * 7  # bounded from the span alone
    # The default: one evaluation per cadence, and the contact rule for the
    # cadences within 2.5 exposures (beyond their neighbours) of a contact.
    # With 64 s exposures on a 64 s cadence a contact on a shared edge lies in
    # two exposures (4 x 2 split) and two more cadences lie within one
    # exposure (4 x 2 close); beyond that 8 cadences for each inner contact
    # and 4 on the inner side of each outer one (the transit is exactly zero
    # outside), 2 x 8 + 2 x 4 = 24.
    auto = resolve_exposure_integration("auto", 64.0, t, period=4.055, a_rs=11.4, b=0.45,
                                        rors=0.146, t0=0.15)
    assert auto.selective and auto.tolerance == 1e-8 and auto.contacts == 4
    assert (auto.margin, auto.near_nodes, auto.close_nodes, auto.split_nodes) == (2.5, 3, 4, 4)
    assert (auto.refine_cadences, auto.split_cadences, auto.close_cadences) == (40, 8, 8)
    assert auto.outer_contacts and auto.refine_two_sided == 16 + 4 * 8
    tight = resolve_exposure_integration("auto", 64.0, t, period=4.055, a_rs=11.4, b=0.45,
                                         rors=0.146, t0=0.15, tolerance=1e-9)
    assert tight.margin > auto.margin and tight.near_nodes == 4 and tight.close_nodes is None
    long = resolve_exposure_integration("auto", 300.0, t, period=4.055, a_rs=11.4, b=0.45,
                                        rors=0.146, t0=0.15)
    assert long.near_nodes == 4 and long.close_nodes is None and long.split_nodes == 6
    outline = resolve_exposure_integration("auto", 64.0, t, period=4.055, a_rs=11.4, b=0.45,
                                           rors=0.146, t0=0.15, outline=True)
    assert not outline.selective
    assert resolve_exposure_integration("off", 64.0, t, period=4.055, a_rs=11.4, b=0.45,
                                        rors=0.146) is None
    with pytest.raises(ValueError, match="positive"):
        resolve_exposure_integration("auto", 0.0, t, period=4.055, a_rs=11.4, b=0.45, rors=0.146)
    fixed = resolve_exposure_integration(7, 64.0, t, period=4.055, a_rs=11.4, b=0.45, rors=0.146)
    assert (fixed.nodes, fixed.split_nodes) == (7, 7)
    assert max_contact_cadences(t, 300 / DAY, [4.055], t0s=[0.15], half_windows=[0.2],
                                per_contact=5) == (100, 20)  # 300 s exposures on 64 s overlap 5x


def test_exposure_settings_hash_deterministically():
    from koala.artifacts import _update_checkpoint_hash
    digests = []
    for _ in range(2):
        hasher = hashlib.sha256()
        _update_checkpoint_hash(hasher, {"exposure": ExposureIntegration(64 / DAY, 3, 5, 28, 4, 1)})
        digests.append(hasher.hexdigest())
    assert digests[0] == digests[1]
    other = hashlib.sha256()
    _update_checkpoint_hash(other, {"exposure": ExposureIntegration(64 / DAY, 4, 5, 28, 4, 1)})
    assert other.hexdigest() != digests[0]


def test_exposure_time_sources(tmp_path):
    from astropy.io import fits
    from koala.readers import read_exposure_time, resolve_exposure_seconds
    path = tmp_path / "spectra.fits"
    header = fits.Header({"NGROUPS": 70, "TGROUP": 0.90156})
    fits.HDUList([fits.PrimaryHDU(header=header)]).writeto(path)
    assert read_exposure_time(path) == pytest.approx(69 * 0.90156)
    effective = tmp_path / "effective.fits"
    fits.HDUList([fits.PrimaryHDU(header=fits.Header({"EFFINTTM": 62.2}))]).writeto(effective)
    assert read_exposure_time(effective) == 62.2
    bare = tmp_path / "bare.fits"
    fits.HDUList([fits.PrimaryHDU()]).writeto(bare)
    times = np.arange(10) * 63.0 / DAY
    assert resolve_exposure_seconds(50.0, bare, times) == (50.0, "config")
    assert resolve_exposure_seconds(None, path, times)[1] == "header"
    value, source = resolve_exposure_seconds(None, bare, times)
    assert source == "cadence" and value == pytest.approx(63.0)
    with pytest.raises(ValueError):
        resolve_exposure_seconds(-1.0, bare, times)


def test_batman_supersampled_light_curves_agree_as_well_as_instantaneous_ones():
    batman = pytest.importorskip("batman")
    if not hasattr(batman, "TransitParams"):
        pytest.skip("a different package is installed under the name batman")
    period, a_rs, b, rors, u = 4.0552843, 11.39, 0.45, 0.1457, (0.35, 0.2)
    days = 64.0 / DAY
    contacts = contact_times_numpy(period, 0.0, a_rs, b, rors)
    t = _regular_grids(contacts, days, phases=1)[0]
    setting = batman.TransitParams()
    setting.t0, setting.per, setting.rp, setting.a = 0.0, period, rors, a_rs
    setting.inc = float(np.degrees(np.arccos(b / a_rs)))
    setting.ecc, setting.w, setting.u, setting.limb_dark = 0.0, 90.0, list(u), "quadratic"
    instantaneous = batman.TransitModel(setting, t).light_curve(setting) - 1.0
    integrated = batman.TransitModel(setting, t, supersample_factor=20001,
                                     exp_time=days).light_curve(setting) - 1.0
    params = _params(period, a_rs, b, rors, u=u)
    koala_instantaneous = np.asarray(compute_transit_model(params, jnp.asarray(t)))
    koala_integrated = np.asarray(compute_transit_model(
        {**params, EXPOSURE_KEY: _spec(params, 64.0, t, period)}, jnp.asarray(t)))
    floor = np.max(np.abs(koala_instantaneous - instantaneous))  # the two point models
    assert floor < 1e-8
    assert np.max(np.abs(koala_integrated - integrated)) <= floor + GATE
    assert np.max(np.abs(koala_integrated - koala_instantaneous)) > 1e-5  # a real effect


def test_five_cadence_rule_averages_quartics_exactly():
    rng = np.random.default_rng(3)
    half = 0.5 * 64.0 / DAY
    for t in (np.arange(40) * 1.03 * 2 * half, np.sort(rng.uniform(0, 80 * half, 40)),
              np.delete(np.arange(40) * 2 * half, [10, 11, 25])):
        weights, index, reach, valid, even = (np.asarray(v) for v in cadence_stencil(t, half))
        coefficients = rng.normal(size=5)
        poly = lambda x: np.polyval(coefficients, (x - t[0]) / (40 * half))
        exact = np.array([np.polynomial.legendre.leggauss(5)[1] @ poly(c + half *
                          np.polynomial.legendre.leggauss(5)[0]) / 2 for c in t])
        estimate = np.sum(weights * poly(t[index]), axis=1)
        np.testing.assert_allclose(estimate[valid], exact[valid], rtol=0, atol=1e-12)
        assert np.all(np.sum(np.abs(weights[valid]), axis=1) <= 3.0 + 1e-12)
    # Uniform grids get symmetric neighbours away from the ends.
    _, _, _, valid, even = cadence_stencil(np.arange(30) * 2 * half, half)
    assert np.all(np.asarray(valid)) and np.all(np.asarray(even)[2:-2])


def test_error_table_bounds_the_unit_contact_term():
    # Recompute a subset of the embedded table: the five-cadence error for
    # (t - t_c)_+^{3/2} in units of t_exp, on uniform, end and gap grids.
    def box(c):
        a, b = np.maximum(c - 0.5, 0.0), np.maximum(c + 0.5, 0.0)
        return 0.4 * (b ** 2.5 - a ** 2.5)

    table = {True: np.asarray(_EVEN_ERROR), False: np.asarray(_UNEVEN_ERROR)}
    worst = 0.0
    for spacing in (0.3, 1.0, 1.03, 1.5, 2.0):
        for phase in np.linspace(0.0, 1.0, 7, endpoint=False):
            base = (np.arange(-30, 31) + phase) * spacing
            grids = [base, base[:28], base[33:], np.delete(base, [31])] if spacing <= 1.5 else [base]
            for t in grids:
                weights, index, reach, valid, even = (np.asarray(v) for v in cadence_stencil(t, 0.5))
                for sign in (1.0, -1.0):
                    x = sign * t
                    g = np.where(x > 0, np.abs(x) ** 1.5, 0.0)
                    error = np.abs(np.sum(weights * g[index], axis=1) - box(x))
                    clearance = np.abs(t) - np.maximum(reach, 0.5)
                    position = np.floor((clearance - _TABLE_START) / _TABLE_STEP).astype(int)
                    usable = valid & (position >= 0) & (np.abs(t) < 20)
                    for e, k, cls in zip(error[usable], position[usable], even[usable]):
                        bound = table[bool(cls)][min(k, table[bool(cls)].size - 1)]
                        worst = max(worst, e / bound)
    assert worst <= 1.0


def test_selective_capacity_covers_clipped_axes_and_matches_full_rule():
    period, a_rs, b, rors = 4.055, 11.4, 0.45, 0.146
    params = _params(period, a_rs, b, rors)
    days = 64.0 / DAY
    contacts = contact_times_numpy(period, 0.0, a_rs, b, rors)
    grid = _regular_grids(contacts, days, phases=1)[0]
    spec = _spec(params, 64.0, grid, period)
    # Clip cadences next to every contact, as an outlier cut would.
    nearest = [int(np.argmin(np.abs(grid - c))) for c in contacts]
    clipped = np.delete(grid, sorted({i + k for i in nearest for k in (-3, 1)}))
    resized = exposure_for_times(spec, clipped)
    assert resized.refine_cadences > spec.refine_cadences
    assert selective_capacity(resized, clipped)[0] == resized.refine_cadences
    reference = _reference(params, clipped, days, contacts, period)
    traced = jax.jit(lambda x: compute_transit_model({**params, EXPOSURE_KEY: resized}, x))
    for flux in (traced(jnp.asarray(clipped)),
                 compute_transit_model({**params, EXPOSURE_KEY: spec}, clipped)):  # concrete axis
        assert np.max(np.abs(np.asarray(flux) - reference)) <= DEFAULT_TOLERANCE
    full = _spec(params, 64.0, clipped, period, "full")
    exact = compute_transit_model({**params, EXPOSURE_KEY: full}, jnp.asarray(clipped))
    selective = compute_transit_model({**params, EXPOSURE_KEY: spec}, clipped)
    assert np.max(np.abs(np.asarray(exact) - np.asarray(selective))) <= DEFAULT_TOLERANCE
