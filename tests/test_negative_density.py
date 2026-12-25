"""Inspect the developed film, never infer layer densities from the print."""
import csv
import sys
from fractions import Fraction

import numpy as np
import pytest

from examples import negative_density as demo
from spektrafilm import digest_params, init_params
from spektrafilm.runtime.pipeline import SimulationPipeline
from spektrafilm.runtime.topology import Tap


@pytest.mark.parametrize("line", [(1, 0, 9, 6), (1, 0, 2, 6), (7, 2, 7, 2), (5, 6, 5, 0)])
def test_sample_visits_the_same_centres_in_reverse(line):
    density = np.arange(7 * 10 * 3).reshape(7, 10, 3) / 16 - 2
    x0, y0, x1, y1 = line
    d, x, y, values = demo.sample(density, 3.5, line)
    n = max(abs(x1 - x0), abs(y1 - y0))
    assert len(d) == n + 1
    for i in range(n + 1):
        t = Fraction(i, max(1, n))
        col = int(x0 + (x1 - x0) * t + Fraction(1, 2))
        row = int(y0 + (y1 - y0) * t + Fraction(1, 2))
        assert (x[i], y[i]) == (col, row)
        assert d[i] == pytest.approx(3.5 * np.hypot(x1 - x0, y1 - y0) * float(t))
        np.testing.assert_array_equal(values[i], density[row, col])
    reverse = demo.sample(density, 3.5, (x1, y1, x0, y0))
    np.testing.assert_array_equal(reverse[-1], values[::-1])


@pytest.mark.parametrize("line", [(-1, 0, 0, 0), (0, 0, 5, 0), (0, 3, 0, 0)])
def test_invalid_endpoint_never_wraps_or_clips(line):
    with pytest.raises(ValueError, match="endpoints"):
        demo.sample(np.zeros((3, 5, 3)), 5, line)


@pytest.mark.integration
def test_print_and_samples_share_one_formation(small_rgb_image, monkeypatch):
    def settings():
        params = init_params()
        params.debug.deactivate_stochastic_effects = True
        return params

    params = digest_params(settings())
    expected = SimulationPipeline(params).process(small_rgb_image)
    expected_density = SimulationPipeline(params).process(small_rgb_image, collect=Tap.CMY_FILM)
    process = SimulationPipeline.process
    calls = []

    def record(self, pixels, **kwargs):
        calls.append((pixels, kwargs))
        return process(self, pixels, **kwargs)

    monkeypatch.setattr(SimulationPipeline, "process", record)
    monkeypatch.setattr(demo, "init_params", settings)
    photo, negative, pitch = demo.develop(small_rgb_image)
    assert [kw for _, kw in calls] == [{"collect": Tap.CMY_FILM}, {"inject": Tap.CMY_FILM}]
    assert calls[1][0] is negative
    assert pitch == pytest.approx(1000 * params.camera.film_format_mm / max(photo.shape[:2]))
    np.testing.assert_allclose(photo, np.clip(expected, 0, 1), rtol=0, atol=1e-12)
    np.testing.assert_allclose(negative, expected_density, rtol=0, atol=1e-12)


def test_csv_exports_the_selected_cells_once(tmp_path, monkeypatch):
    target = tmp_path / "trace.csv"
    pixels = np.zeros((3, 5, 3))
    density = np.arange(pixels.size).reshape(pixels.shape) / 10 - 2.4
    monkeypatch.setattr(sys, "argv", ["demo", "--line", "4", "0", "0", "2",
                                     "--csv", str(target), "--no-show"])
    monkeypatch.setattr(demo, "load_image_oiio", lambda _: pixels)
    monkeypatch.setattr(demo, "develop", lambda *_a, **_kw: (pixels, density, 1.5))
    demo.main()
    saved = target.read_bytes()
    with target.open(encoding="utf-8", newline="") as f:
        header, *rows = csv.reader(f)
    assert header == ["distance_um", "column", "row", "simulated_D_C", "simulated_D_M", "simulated_D_Y"]
    assert len(rows) == 5
    for row, x, y in zip(rows, (4, 3, 2, 1, 0), (0, 1, 1, 2, 2)):
        assert row[1:3] == [str(x), str(y)]
        assert [float(c) for c in row[3:]] == density[y, x].tolist()
    with pytest.raises(SystemExit):
        demo.main()
    assert target.read_bytes() == saved


def test_srgb_decodes_before_resizing_and_metering(monkeypatch):
    from colour.models import eotf_sRGB
    from spektrafilm.utils.preview import resize_for_preview

    pixels = np.full((8, 2048, 3), .25)
    pixels[:, 1024::2, :] = 1
    monkeypatch.setattr(demo, "load_image_oiio", lambda _: pixels)
    result = demo.read_photo("image.png", srgb=True)
    expected = resize_for_preview(eotf_sRGB(pixels), 1024)
    np.testing.assert_array_equal(result, expected)
    assert np.isclose(result[0, 0, 0], .05087608817)
    assert result[0, 900, 0] > .5
    np.testing.assert_array_equal(demo.read_photo("scene.tif", srgb=False), resize_for_preview(pixels, 1024))


def test_reselect_after_zoom_and_outside_release(monkeypatch):
    import matplotlib.pyplot as plt
    from matplotlib.backend_bases import MouseEvent

    negative = np.ones((9, 13, 3))
    negative[3:, :, :] = (.5, -.1, .2)
    photo = np.zeros_like(negative)

    def interact(*, block):
        assert block
        fig = plt.gcf()
        try:
            frame, plot = fig.axes
            fig.canvas.draw()
            plot.set_ylim(.95, 1.05)

            def event(kind, ax, xy):
                px, py = ax.transData.transform(xy)
                mouse = MouseEvent(kind, fig.canvas, px, py, button=1)
                fig.canvas.callbacks.process(kind, mouse)

            event("button_press_event", frame, (2, 4))
            event("button_release_event", frame, (10, 6))
            low, high = plot.get_ylim()
            assert low < -.1 < .5 < high
            for channel, curve in enumerate(plot.lines[:3]):
                np.testing.assert_array_equal(curve.get_ydata(), negative[4, 2:11, channel])
            event("motion_notify_event", plot, (.2, .2))
            assert plot.lines[-1].get_xdata()[0] == 0
            event("button_press_event", frame, (4, 5))
            event("button_release_event", plot, (1, .2))
        finally:
            plt.close(fig)

    monkeypatch.setattr(plt, "show", interact)
    line = demo.inspect_print(photo, negative, 2.5, (0, 1, 12, 1))
    assert line == (2, 4, 10, 6)


def test_nonblocking_show_does_not_silently_export(tmp_path, monkeypatch):
    import matplotlib.pyplot as plt

    target = tmp_path / "not-reviewed.csv"
    image = np.zeros((4, 8, 3))
    monkeypatch.setattr(plt, "show", lambda **kw: None)
    monkeypatch.setattr(sys, "argv", ["demo", "--csv", str(target)])
    monkeypatch.setattr(demo, "load_image_oiio", lambda _: image)
    monkeypatch.setattr(demo, "develop", lambda *a, **kw: (image, image, 2.5))
    with pytest.raises(RuntimeError, match="--no-show"):
        demo.main()
    assert not target.exists()
