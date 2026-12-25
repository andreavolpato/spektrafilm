"""Exposure-domain contrast reduction before paper development."""

import numpy as np
import pytest

from spektrafilm.model.contrast_mask import apply_contrast_mask
from spektrafilm.runtime.pipeline import SimulationPipeline
from spektrafilm.runtime.topology import Tap


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_bypass_and_uniform_exposure_are_exact(dtype):
    uniform = np.broadcast_to(np.array([-.17, .01, .25], dtype=dtype), (13, 9, 3))
    ramp = np.linspace(-10, 1, 9 * 13 * 3, dtype=dtype).reshape(9, 13, 3)
    for values, strength in [(uniform, .5), (ramp, 0)]:
        before = values.copy()
        result, stops = apply_contrast_mask(values, sigma_px=2., strength=strength)
        np.testing.assert_array_equal(values, before)
        np.testing.assert_array_equal(result, before)
        np.testing.assert_array_equal(stops, np.zeros(values.shape[:2]))


def test_holdback_is_neutral_bounded_and_only_reduces_high_paper_exposure():
    # Left, middle and right have geometric means two stops apart.
    field = np.repeat([-2., 0., 2.], 25)
    log_e = np.broadcast_to((field * np.log10(2))[None, :, None] + [-.1, 0., .1], (7, 75, 3))
    result, stops = apply_contrast_mask(log_e, sigma_px=2., strength=.5, max_stops=.75)
    np.testing.assert_array_equal(result[:, :37], log_e[:, :37])
    np.testing.assert_allclose(stops[3, [10, 37, 64]], [0., 0., .75], atol=1e-14)
    assert np.all((stops >= 0.) & (stops <= .75))
    assert np.all(result <= log_e)
    assert np.any((stops > 0.) & (stops < .75))
    # Remove the numerical floor used by PrintingStage.expose before checking
    # that all three actual linear doses were attenuated by the same factor.
    expected = (10.**log_e - 1e-10) * np.exp2(-stops[..., None])
    np.testing.assert_allclose(10.**result - 1e-10, expected, rtol=1e-13)
    _, unclipped = apply_contrast_mask(log_e, sigma_px=2., strength=.25)
    assert unclipped[3, 64] == pytest.approx(.5)


def test_lowering_the_start_reaches_a_shadow_covering_most_of_the_frame():
    values = np.full((9, 101, 3), -1.)
    values[:, -65:] = 1.
    # More than half the blurred field sits at the top plateau.
    _, default = apply_contrast_mask(values, sigma_px=2.)
    np.testing.assert_array_equal(default, 0.)
    _, stops = apply_contrast_mask(values, sigma_px=2., start_percentile=20)
    assert stops[0, 0] == 0
    assert stops[0, -1] == 1.


def test_floor_and_faint_channel_with_a_bright_neighbour():
    values = np.full((3, 41, 3), -8.)
    values[:, 25:] = [-10., -9.999, 0.]
    result, stops = apply_contrast_mask(values, sigma_px=2.)
    assert stops[0, -1] > 0
    assert result[0, -1, 0] == -10.
    factor = (10.**result[0, -1, 1] - 1e-10) / (10.**values[0, -1, 1] - 1e-10)
    assert factor == pytest.approx(np.exp2(-stops[0, -1]), abs=1e-10)


def test_mask_operates_on_broad_areas_and_does_not_wrap_or_blur_the_image():
    values = np.zeros((12, 101, 3))
    values[:, 60:] = .4
    values[:, 60::2] += .1
    result, stops = apply_contrast_mask(values, sigma_px=3., max_stops=2.)
    np.testing.assert_array_equal(stops[:, :30], 0.)
    assert stops[0, -1] > .5
    assert 0. < stops[0, 60] < stops[0, 80]
    # Fine texture on the high plateau still has very nearly its original amplitude.
    assert result[0, 80, 0] - result[0, 81, 0] == pytest.approx(.1, abs=1e-4)


@pytest.mark.parametrize("options", [
    dict(sigma_px=0.), dict(sigma_px=np.inf), dict(sigma_px=-1.), dict(sigma_px=True),
    dict(strength=-.1), dict(strength=1.1), dict(strength=np.nan),
    dict(max_stops=-1.), dict(max_stops=np.inf), dict(start_percentile=-1.),
    dict(start_percentile=101.), dict(start_percentile=np.nan), dict(sigma_px=6.),
])
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        apply_contrast_mask(np.zeros((5, 5, 3)), **{"sigma_px": 1., **options})


@pytest.mark.parametrize("image", [
    np.zeros((1, 3)), np.zeros((1, 0, 3)), np.zeros((1, 1, 4)),
    np.full((2, 2, 3), np.nan), np.full((1, 1, 3), -10.1), np.zeros((2, 2, 3), np.uint8),
    np.ma.masked_array(np.zeros((4, 4, 3)), mask=True), np.full((2, 2, 3), 400.),
])
def test_invalid_log_exposure(image):
    with pytest.raises(ValueError):
        apply_contrast_mask(image, sigma_px=1.)


@pytest.mark.integration
@pytest.mark.parametrize("correct", [False, True])
def test_log_print_tap_reuses_the_same_negative_and_scan_references(default_params, small_rgb_image, correct):
    default_params.scanner.black_correction = correct
    default_params.scanner.white_correction = correct
    expected = SimulationPipeline(default_params).process(small_rgb_image)
    pipeline = SimulationPipeline(default_params)
    log_e = pipeline.process(small_rgb_image, collect=Tap.LOG_E_PRINT)
    before = log_e.copy()
    bypass, _ = apply_contrast_mask(log_e, sigma_px=2., strength=0.)
    np.testing.assert_array_equal(pipeline.process(bypass, inject=Tap.LOG_E_PRINT), expected)
    masked, stops = apply_contrast_mask(log_e, sigma_px=2.)
    result = pipeline.process(masked, inject=Tap.LOG_E_PRINT)
    assert np.any(stops > 0.) and np.all(np.isfinite(result)) and not np.array_equal(result, expected)
    np.testing.assert_array_equal(log_e, before)
    np.testing.assert_array_equal(pipeline.process(log_e, inject=Tap.LOG_E_PRINT), expected)
