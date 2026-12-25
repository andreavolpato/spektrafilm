from __future__ import annotations

import numpy as np
import pytest

from spektrafilm.runtime.multiple_exposure import simulate_multiple_exposure
from spektrafilm.runtime.params_builder import init_params
from spektrafilm.runtime.pipeline import SimulationPipeline
from spektrafilm.runtime.process import simulate
from spektrafilm.runtime.stages import FilmingStage, PrintingStage, ScanningStage
from spektrafilm.runtime.topology import Tap


pytestmark = pytest.mark.integration


@pytest.mark.parametrize("scan_film", [True, False])
def test_two_half_exposures_match_one_frame(default_params, small_rgb_image, scan_film):
    params = default_params
    params.io.scan_film = scan_film
    image = small_rgb_image.copy()
    original = simulate(image, params)
    single = simulate_multiple_exposure([image], params)
    double = simulate_multiple_exposure((image for _ in range(2)), params, offsets_ev=(-1, -1))

    np.testing.assert_allclose(single, original, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(double, original, rtol=1e-9, atol=1e-10)
    np.testing.assert_array_equal(image, small_rgb_image)


def test_sum_exposure_at_the_film_plane(default_params, small_rgb_image):
    params = default_params
    first = small_rgb_image * [1, 0, 0.25]
    second = small_rgb_image[:, ::-1] * [0, 0.5, 1]
    reference = SimulationPipeline(params)
    a = reference.process(first, collect=Tap.LOG_E_FILM)
    b = reference.process(second, collect=Tap.LOG_E_FILM)
    # Remove the log guard on both inputs. Only the sum gets a new guard.
    total = (10 ** a - 1e-10) * 2 + (10 ** b - 1e-10) / 4
    expected = reference.process(np.log10(total + 1e-10), inject=Tap.LOG_E_FILM)
    result = simulate_multiple_exposure([first, second], params, offsets_ev=[1, -2])
    reverse = simulate_multiple_exposure([second, first], params, offsets_ev=[-2, 1])
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(reverse, expected, rtol=1e-9, atol=1e-10)


def test_unweighted_frames_add_light_without_lifting_black(default_params, monkeypatch):
    default_params.taps.collect = Tap.LOG_E_FILM
    monkeypatch.setattr(FilmingStage, "expose", lambda self, image: np.log10(image + 1e-10))
    a = np.array([[[0, 0, 0], [1, 0, 0.4]]])
    b = np.array([[[0, 0, 0], [0, 1, 0.6]]])
    result = simulate_multiple_exposure([a, b], default_params)
    np.testing.assert_allclose(result, np.log10(a + b + 1e-10), rtol=0, atol=1e-13)


def test_one_development_and_one_scan_with_crop(monkeypatch, small_rgb_image):
    params = init_params(film_profile="kodak_portra_400", print_profile="kodak_portra_endura")
    params.debug.deactivate_stochastic_effects = True
    params.camera.auto_exposure = False
    params.settings.use_enlarger_lut = params.settings.use_scanner_lut = False
    params.io.crop = True
    params.io.crop_size = (0.5, 0.5)
    active = params.film_render.grain.active
    calls = []

    def trace(cls, method):
        original = getattr(cls, method)

        def wrapped(self, *args, **kwargs):
            calls.append((cls, method))
            return original(self, *args, **kwargs)

        monkeypatch.setattr(cls, method, wrapped)

    trace(FilmingStage, "expose")
    trace(FilmingStage, "develop")
    trace(PrintingStage, "expose")
    trace(ScanningStage, "scan")
    result = simulate_multiple_exposure([small_rgb_image] * 3, params)
    assert result.shape == (8, 8, 3)
    assert calls == [
        (FilmingStage, "expose"), (FilmingStage, "expose"), (FilmingStage, "expose"),
        (FilmingStage, "develop"), (PrintingStage, "expose"), (ScanningStage, "scan"),
    ]
    assert params.film_render.grain.active == active


@pytest.mark.parametrize("offsets", [(), [0], (0, 0, 0), (0, np.nan), (np.inf, 1), (0, 1e6), (True, 0)])
def test_invalid_offsets(default_params, small_rgb_image, offsets):
    with pytest.raises(ValueError):
        simulate_multiple_exposure([small_rgb_image] * 2, default_params, offsets_ev=offsets)


def test_require_registered_rgb_inputs(default_params, small_rgb_image):
    for frames in ([], [small_rgb_image, small_rgb_image[:4]], [small_rgb_image[..., 0]],
                   [np.full_like(small_rgb_image, np.nan)]):
        with pytest.raises(ValueError):
            simulate_multiple_exposure(frames, default_params)

    default_params.taps.inject = Tap.CMY_FILM
    with pytest.raises(ValueError):
        simulate_multiple_exposure([small_rgb_image], default_params)
    default_params.taps.inject = None
    default_params.taps.collect = Tap.RGB_PRE
    with pytest.raises(ValueError):
        simulate_multiple_exposure([small_rgb_image], default_params)


def test_meter_each_frame_before_applying_the_offsets(default_params, small_rgb_image):
    params = default_params
    params.camera.auto_exposure = True
    params.taps.collect = Tap.LOG_E_FILM
    a = small_rgb_image * 0.2
    b = small_rgb_image[:, ::-1] * 1.5
    e1 = 10 ** simulate(a, params) - 1e-10
    e2 = 10 ** simulate(b, params) - 1e-10
    result = simulate_multiple_exposure([a, b], params, offsets_ev=[-2, 0])
    np.testing.assert_allclose(result, np.log10(e1 / 4 + e2 + 1e-10), rtol=1e-12, atol=1e-12)


def test_an_input_generator_cannot_redirect_the_output_tap(default_params, small_rgb_image):
    expected = simulate(small_rgb_image, default_params)

    def shots():
        yield small_rgb_image
        default_params.taps.collect = Tap.LOG_E_FILM

    result = simulate_multiple_exposure(shots(), default_params)
    np.testing.assert_allclose(result, expected, rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("image", [
    np.full((8, 8, 3), 128, dtype=np.uint8),
    np.ma.array(np.ones((8, 8, 3)), mask=True),
])
def test_do_not_infer_integer_encoding_or_discard_a_mask(default_params, image):
    with pytest.raises(ValueError):
        simulate_multiple_exposure([image], default_params)


def test_reject_overflow_while_accumulating(default_params, monkeypatch):
    monkeypatch.setattr(FilmingStage, "expose", lambda self, image: np.log10(image + 1e-10))
    frame = np.ones((4, 4, 3))
    with pytest.raises(ValueError, match="frame 2"):
        simulate_multiple_exposure([frame, frame], default_params, offsets_ev=[1023, 1023])
