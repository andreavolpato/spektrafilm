"""Numerical checks for the example. The swatches are synthetic stimuli."""

from types import SimpleNamespace

import colour
import numpy as np
import pytest

from examples.selective_scan import GOLD, PORTRA, selective_scan
from examples.selective_scan.color import (
    Decision, _concentration, _source_evidence, apply_decision, make_meter,
)
from examples.selective_scan.reader import _density, _density_grid, _read_bands
from spektrafilm import init_params, simulate
from spektrafilm.config import SPECTRAL_SHAPE
from spektrafilm.runtime.topology import Tap


@pytest.mark.unit
def test_flat_spectral_density_survives_band_integration():
    wavelengths = SPECTRAL_SHAPE.wavelengths
    film = SimpleNamespace(
        wavelengths=wavelengths,
        channel_density=np.ones((len(wavelengths), 3)),
        base_density=np.full(len(wavelengths), 0.25),
    )
    cmy = np.array([[[0, 0, 0], [0.2, 0.3, 0.4]]])
    actual = _read_bands(cmy, film)
    np.testing.assert_allclose(actual, [[[0.25]*3, [1.15]*3]], atol=1e-6)


@pytest.mark.integration
@pytest.mark.parametrize("stock", [GOLD, PORTRA])
def test_interpolated_density_against_direct_development(stock):
    # Log-uniform off-grid inputs. This checks interpolation error only,
    # with a local regression tolerance in units of optical density.
    rng = np.random.default_rng(37)
    scene = np.exp2(rng.uniform(-8, 2, (32, 32, 3)))
    params = init_params(film_profile=stock)
    params.io.input_color_space = "ITU-R BT.2020"
    params.debug.lut_mode = True
    params.taps.collect = Tap.CMY_FILM
    direct = _read_bands(simulate(scene, params), params.film.data)
    difference = np.abs(_density(scene, _density_grid(stock)) - direct)
    assert np.percentile(difference, 99) < 0.0025
    assert difference.max() < 0.005


@pytest.mark.integration
@pytest.mark.parametrize("stock, strength", [(GOLD, 0.8273), (PORTRA, 0.9511)])
def test_cool_highlight_triggers_separation_with_open_reader(stock, strength):
    """Check the selective step at a fixed exposure, including the tile boundary.

    References
    ----------
    ISO/CIE 11664-4:2019, CIE 1976 L*a*b* colour space.
    """
    # Three muted colors repeated across tiles, plus a strong blue strip
    # that pulls the automatic window away from the stock's neutral window.
    colors = np.array([[0.85, 1, 0.85], [1, 1, 0.85], [1, 1, 1.15]] * 3 + [[1, 1, 4]])
    strips = colors[:, None] * np.geomspace(0.025, 0.45, 32)[None, :, None]
    scene = strips.repeat(21, axis=0).repeat(7, axis=1)
    metered, selected, decision = selective_scan(scene, stock)
    assert metered.dtype == selected.dtype == np.uint16
    assert selected.shape == scene.shape
    assert decision.strength == pytest.approx(strength, abs=0.005)
    assert decision.green_return == pytest.approx(0.52)
    np.testing.assert_array_equal(selected[:63], selected[126:189])

    # Check lightness independently of the example's own conversion.
    def lab(codes):
        return colour.XYZ_to_Lab(colour.sRGB_to_XYZ(codes / 65535))

    delta = lab(selected) - lab(metered)
    assert np.abs(delta[..., 0]).max() < 0.01
    assert np.median(np.linalg.norm(delta[..., 1:], axis=-1)) > 1


@pytest.mark.integration
@pytest.mark.parametrize("stock", [GOLD, PORTRA])
def test_neutral_scale_preserves_lightness_order_and_bypasses(stock):
    ramp = np.geomspace(0.001, 8, 2048)
    image = np.repeat(ramp[None, :, None], 3, axis=2)
    metered, selected, decision = selective_scan(image, stock)
    assert decision == Decision(0, 0)
    np.testing.assert_array_equal(metered, selected)
    luminance = colour.sRGB_to_XYZ(selected[0] / 65535)[:, 1]
    assert np.all(np.diff(luminance) >= 0)
    # Near black, individual channels can round down by one code as Y rises.
    assert np.diff(selected.astype(int), axis=1).min() >= -1


@pytest.mark.unit
def test_source_protects_warm_and_nearly_aligned_hues():
    warm = np.array([[[0.20, 0.12, 0.06], [0.14, 0.11, 0.04]]])
    assert _source_evidence(warm) == 0

    # Vary the hue of just one blue patch through the alignment transition.
    def evidence(red):
        return _source_evidence(np.array([[[0.08, 0.15, 0.24], [red, 0.15, 0.24]]]))

    assert evidence(0.12) == 0
    assert 0 < evidence(0.13) < 1
    assert evidence(0.14) == 1


@pytest.mark.unit
def test_two_hue_windows_wrap_without_double_counting():
    angles = np.deg2rad([359, 1, 120, 240])
    share = _concentration(np.cos(angles), np.sin(angles), np.ones(4))
    assert share == pytest.approx(0.75)


@pytest.mark.unit
def test_green_return_only_restores_lost_yellow():
    # The same warm neutral reference for every lightness. Include blue
    # and black controls so a uniform warming of the frame fails the test.
    axis = np.tile(np.array([0, 22], dtype=np.float32), (1001, 1))
    codes = np.array([[24000, 36000, 19000], [18000, 25000, 39000], [0, 0, 0]], np.uint16)
    separated = apply_decision(codes, axis, Decision(1, 0))
    restored = apply_decision(codes, axis, Decision(1, 0.52))
    np.testing.assert_array_equal(restored[1:], separated[1:])
    np.testing.assert_array_equal(restored[-1], codes[-1])
    before, after, result = colour.XYZ_to_Lab(
        colour.sRGB_to_XYZ(np.stack([codes[0], separated[0], restored[0]]) / 65535)
    )
    assert before[2] > result[2] > after[2]
    assert (result[2] - after[2]) / (before[2] - after[2]) <= 0.521
    np.testing.assert_allclose(result[:2], after[:2], atol=0.01)


@pytest.mark.unit
@pytest.mark.parametrize("stock", [GOLD, PORTRA])
def test_only_shadow_dominated_frames_use_fixed_color(stock):
    auto = np.full((1, 3), 0.5, dtype=np.float32)
    fixed = np.array([[0.4, 0.6, 0.45]], dtype=np.float32)
    bright = make_meter(np.full((2, 2, 3), 0.18), stock, 0, 0)
    dark = make_meter(np.full((2, 2, 3), 0.005), stock, 0, 0)
    np.testing.assert_array_equal(bright(auto, auto), bright(auto, fixed))
    assert not np.array_equal(dark(auto, auto), dark(auto, fixed))


@pytest.mark.unit
def test_exposure_hints_affect_the_grade_by_stock():
    sample = np.full((2, 2, 3), 0.09)
    gray = np.full((1, 3), 0.5, dtype=np.float32)

    def exposure(stock, baseline=0, bias=0):
        return make_meter(sample, stock, baseline, bias)(gray, gray)

    assert np.all(exposure(GOLD, baseline=0.6) > exposure(GOLD))
    np.testing.assert_array_equal(exposure(GOLD, baseline=0.6), exposure(GOLD, baseline=2))
    np.testing.assert_array_equal(exposure(PORTRA, baseline=0.6), exposure(PORTRA))
    assert np.all(exposure(PORTRA, bias=0.5) > exposure(PORTRA))


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad", [np.zeros((1, 2)), np.zeros((2, 3, 3), np.uint8), np.full((1, 1, 3), np.nan)]
)
def test_reject_invalid_scene(bad):
    with pytest.raises(ValueError):
        selective_scan(bad, GOLD)
