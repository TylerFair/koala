"""Exposure integration: parity, gradients, and coverage of every model path.

The reference integrates koala's own instantaneous model with an independent
contact search and plain composite Gauss-Legendre quadrature
(tests/reference_exposure_integration.py).  The gate is 1e-9 in flux.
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
    EXPOSURE_KEY,
    ExposureIntegration,
    auto_settings,
    ingress_duration,
    max_contact_cadences,
    orbit_contact_times,
    pad_window_duration,
    parse_exposure_setting,
    resolve_exposure_integration,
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


def _spec(params, exposure_seconds, t, period, **options):
    """The automatic setting koala would choose for this geometry and cadence."""
    value = lambda name, default=0.0: float(np.ravel(params.get(name, default))[0])
    return resolve_exposure_integration(
        "auto", exposure_seconds, np.asarray(t), period=period, a_rs=value("a_rs"),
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
    # Exposures that straddle, touch or just miss every contact, every
    # cadence re-integrated with the contact-split rule.
    t = _cadences(contacts, days, period)
    reference = _reference(params, t, days, contacts, period)
    spec = _spec(params, exposure_seconds, t, period)
    assert spec.refine_cadences == t.size
    flux = compute_transit_model({**params, EXPOSURE_KEY: spec}, jnp.asarray(t))
    assert np.max(np.abs(np.asarray(flux) - reference)) <= GATE
    # Contiguous cadences with the automatic static bound on refined cadences.
    if exposure_seconds < 10.0:
        return  # covered by the dense set; keeps the CPU test short
    for grid in _regular_grids(contacts, days):
        spec = _spec(params, exposure_seconds, grid, period)
        assert spec.refine_cadences < grid.size
        reference = _reference(params, grid, days, contacts, period)
        flux = compute_transit_model({**params, EXPOSURE_KEY: spec}, jnp.asarray(grid))
        assert np.max(np.abs(np.asarray(flux) - reference)) <= GATE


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
    for params in cases:
        reference = _reference(params, t, days, contacts, period)
        spec = _spec(params, exposure_seconds, t, period)
        flux = compute_transit_model({**params, EXPOSURE_KEY: spec}, jnp.asarray(t))
        assert np.max(np.abs(np.asarray(flux) - reference)) <= GATE


def test_eccentric_orbit_contacts_and_parity():
    period, a_rs, b, rors, ecc, omega = 4.9, 15.0, 0.2, 0.06, 0.26, 0.33
    times, valid = orbit_contact_times(period, 0.0, a_rs, b, rors, ecc, omega)
    expected = contact_times_numpy(period, 0.0, a_rs, b, rors, ecc, omega)
    assert np.all(np.asarray(valid))
    np.testing.assert_allclose(np.asarray(times), expected, rtol=0, atol=1e-11)
    params = _params(period, a_rs, b, rors, ecc=ecc, omega=omega)
    days = 120.0 / DAY
    t = _cadences(expected, days, period)
    reference = _reference(params, t, days, expected, period)
    flux = compute_transit_model({**params, EXPOSURE_KEY: _spec(params, 120.0, t, period)},
                                 jnp.asarray(t))
    assert np.max(np.abs(np.asarray(flux) - reference)) <= GATE


def test_eclipse_and_phase_curve_match_reference():
    from models.jaxoplanet.surface import compute_surface_model
    period, a_rs, b, rors = 1.27, 3.8, 0.1, 0.12
    days = 60.0 / DAY
    # Transit and eclipse contacts, foreground and background.
    contacts = contact_times_numpy(period, 0.0, a_rs, b, rors, eclipse=True)
    t = _cadences(contacts, days, period)
    for model in ("eclipse", "phase_curve"):
        params = dict(period=period, t0=0.0, a_rs=a_rs, b=b, rors=rors, u=jnp.array([0.3, 0.2]),
                      eclipse_depth=800e-6, phase_c1=300e-6, phase_d1=-50e-6)
        evaluate = lambda p, times, model=model: compute_surface_model(p, times, model=model)
        reference = _reference(params, t, days, contacts, period, evaluate)
        spec = _spec(params, 60.0, t, period, eclipse=True)
        flux = compute_surface_model({**params, EXPOSURE_KEY: spec}, jnp.asarray(t), model=model)
        assert np.max(np.abs(np.asarray(flux) - reference)) <= GATE


def test_gradients_match_finite_differences_of_reference():
    period, a_rs, b, rors = 4.055, 11.4, 0.45, 0.146
    days = 64.0 / DAY
    contacts = contact_times_numpy(period, 0.0, a_rs, b, rors)
    t = _cadences(contacts, days, period)
    weights = np.cos(np.arange(t.size))  # a generic linear functional of the curve
    base = _params(period, a_rs, b, rors)
    spec = _spec(base, 64.0, t, period)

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
        assert abs(gradient[index] - numeric) <= 1e-7 + 1e-6 * abs(numeric), index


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
    t = np.arange(0.0, 0.3, 64 / DAY)
    spec = resolve_exposure_integration("auto", 64.0, t, period=4.055, a_rs=11.4, b=0.45,
                                        rors=0.146, t0=0.15)
    assert (spec.nodes, spec.split_nodes, spec.split_contacts) == (3, 5, 1)
    assert (spec.refine_cadences, spec.split_cadences) == (28, 4)
    assert auto_settings(0.0009)[:2] == (2, 4)
    assert auto_settings(2.0)[3] == 2
    eclipse = resolve_exposure_integration("auto", 64.0, t, period=4.055, a_rs=11.4, b=0.45,
                                           rors=0.146, t0=0.15, eclipse=True)
    assert eclipse.refine_cadences == 28  # no eclipse within 0.3 d of this transit
    unknown = resolve_exposure_integration("auto", 64.0, t, period=4.055, a_rs=11.4, b=0.45,
                                           rors=0.146)
    assert unknown.refine_cadences == 4 * 2 * 7  # bounded from the span alone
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
