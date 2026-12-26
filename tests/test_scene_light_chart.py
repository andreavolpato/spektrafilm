"""Check the exposure scale and linked patch readout of the scene-light example."""
import sys

import colour
import numpy as np
import pytest
from matplotlib.backend_bases import KeyEvent, MouseEvent, ResizeEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from examples import scene_light_chart as example
from spektrafilm import Simulator, digest_params, init_params
from spektrafilm.config import STANDARD_OBSERVER_CMFS
from spektrafilm.model.illuminants import standard_illuminant
from spektrafilm.runtime.topology import Tap


@pytest.fixture(scope="module")
def charts():
    return [example.simulate_chart(film, example.LIGHTS) for film in example.STOCKS]


@pytest.mark.integration
@pytest.mark.parametrize("index, reference", [(0, "D55"), (1, "T")])
def test_reference_grey_and_spectral_exposure(charts, index, reference):
    chart = charts[index]
    ref = chart.lights.index(reference)
    fl = chart.lights.index("FL11")
    assert chart.reference == reference
    assert chart.log_exposure.shape == chart.rgb.shape == (5, 25, 3)
    assert np.isfinite(chart.rgb).all()
    np.testing.assert_allclose(chart.residual_ev[ref], 0, atol=1e-12)
    np.testing.assert_allclose(chart.residual_ev[:, -1], 0, atol=1e-12)

    p = init_params(chart.film, "kodak_2383")
    p.debug.lut_mode = True
    p.io.input_color_space = p.io.output_color_space = "sRGB"
    p.io.input_cctf_decoding = False
    p.io.output_cctf_encoding = True
    p = digest_params(p)
    grey = np.full((1, 1, 3), .184)
    np.testing.assert_allclose(chart.rgb[ref, -1], Simulator(p).process(grey)[0, 0], atol=1e-7)
    p.taps.collect = Tap.LOG_E_FILM
    np.testing.assert_allclose(chart.log_exposure[ref, -1], Simulator(p).process(grey)[0, 0], atol=1e-10)

    # Check one measured patch directly, without using the example's normalization.
    blue = colour.SDS_COLOURCHECKERS["ColorChecker N Ohta"]["blue"].values
    layers = np.nan_to_num(10.0 ** p.film.data.log_sensitivity)

    def exposure(lamp, reflectance):
        spd = standard_illuminant(lamp)
        return (spd * reflectance) @ layers / np.dot(spd, STANDARD_OBSERVER_CMFS[:, 1])

    i = chart.patches.index("blue")
    raw = 10.0 ** chart.log_exposure - 1e-10
    change = exposure("FL11", blue) / exposure(reference, blue)
    np.testing.assert_allclose(raw[fl, i] / raw[ref, i], change, rtol=1e-8)
    grey_change = exposure("FL11", .184) / exposure(reference, .184)
    np.testing.assert_allclose(raw[fl, -1] / raw[ref, -1], grey_change, rtol=1e-8)
    r, g, b = np.log2(change / grey_change)
    np.testing.assert_allclose(chart.residual_ev[fl, i], (r - g, b - g), atol=1e-9)


@pytest.mark.integration
def test_reference_is_independent_of_requested_lights_and_lamp_scale(charts, monkeypatch):
    chart = charts[0]
    lamp = "FL11"
    monkeypatch.setattr(example, "standard_illuminant",
                        lambda name: standard_illuminant(name) * (7 if name == lamp else .25))
    single = example.simulate_chart(chart.film, [lamp])
    j = chart.lights.index(lamp)
    np.testing.assert_allclose(single.log_exposure[0], chart.log_exposure[j], atol=1e-10)
    np.testing.assert_allclose(single.rgb[0], chart.rgb[j], atol=1e-7)
    np.testing.assert_allclose(single.residual_ev[0], chart.residual_ev[j], atol=1e-10)


@pytest.mark.integration
def test_click_and_key_keep_four_markers_in_sync(charts):
    fig = Figure()
    canvas = FigureCanvasAgg(fig)
    example.draw_sheet(fig, charts, "FL11", 0)
    fig.set_size_inches(8.8, 5.5)
    canvas.callbacks.process("resize_event", ResizeEvent("resize_event", canvas))
    x, y = fig.axes[-1].transData.transform((3, 1))
    canvas.callbacks.process("button_press_event", MouseEvent("button_press_event", canvas, x, y, button=1))
    canvas.callbacks.process("key_press_event", KeyEvent("key_press_event", canvas, key="4"))
    labels = [text.get_text() for text in fig.texts]
    assert labels.count(charts[0].patches[9].capitalize()) == 2
    assert labels.count(example.LIGHTS["BB3200"]) == 3
    assert len(fig.axes) == 4
    for label in fig.texts:
        bounds = label.get_window_extent()
        assert bounds.xmin >= 0 and bounds.xmax <= fig.bbox.xmax
        assert bounds.ymin >= 0 and bounds.ymax <= fig.bbox.ymax
    for ax in fig.axes:
        np.testing.assert_allclose(ax.patches[0].get_center(), (3, 1))


@pytest.mark.unit
@pytest.mark.parametrize("power", [-1, 0, np.nan])
def test_invalid_power_is_rejected(power):
    with pytest.raises(ValueError, match="photopic power"):
        example._equal_illuminance(np.full(len(STANDARD_OBSERVER_CMFS), power))


@pytest.mark.unit
def test_refuses_to_overwrite_an_existing_sheet(tmp_path, monkeypatch):
    path = tmp_path / "chart.png"
    path.write_bytes(b"original")
    monkeypatch.setattr(sys, "argv", ["scene_light_chart", "--save", str(path)])
    with pytest.raises(SystemExit) as exc:
        example.main()
    assert exc.value.code == 2 and path.read_bytes() == b"original"
