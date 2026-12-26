"""Check local paper exposure against the enlarger on the same negative."""

import numpy as np
import pytest

from examples import print_dodge_burn as example
from spektrafilm.runtime.stages.printing import PrintingStage
from spektrafilm.runtime.topology import Tap


@pytest.mark.unit
def test_feather_is_radial_and_clipped_at_the_image_edge():
    stops = example.exposure_map((11, 17), [(2, 1, 8, 1.5)])
    assert stops.shape == (11, 17) and stops.dtype.kind == "f"
    y, x = np.indices(stops.shape)
    distance = np.hypot(x - 2, y - 1)
    assert np.all(stops[distance <= 4] == 1.5)
    assert np.all(stops[distance >= 8] == 0)
    assert np.all(np.diff(stops[1, 6:11]) < 0)
    np.testing.assert_allclose(stops[1, 2:11], stops[1:10, 2])


@pytest.mark.unit
@pytest.mark.parametrize("sign", [-1, 1])
def test_overlapping_moves_add_in_stops_and_cancel_even_in_the_feather(sign):
    shape = (13, 17)
    move = (8, 6, 6, 2 * sign)
    assert example.exposure_map(shape, [move, move])[6, 8] == 4 * sign
    cancelled = example.exposure_map(shape, [move, (8, 6, 6, -2 * sign)])
    np.testing.assert_array_equal(cancelled, np.zeros(shape))
    with pytest.raises(ValueError):
        example.exposure_map(shape, [(8, 6, 6, 2.01 * sign)])
    with pytest.raises(ValueError):
        example.exposure_map(shape, [move, move, move])


@pytest.mark.unit
def test_invalid_moves_and_mismatched_arrays_are_rejected():
    for move in [(1, 1, 0, 1), (1, 1, -2, 1), (1, 1, np.inf, 1),
                 (np.nan, 1, 2, 1), (1, np.inf, 2, 1), (1, 1, 2, np.nan)]:
        with pytest.raises(ValueError):
            example.exposure_map((4, 6), [move])
    with pytest.raises(ValueError):
        example.apply_exposure(np.zeros((4, 6, 3)), np.zeros((1, 6)))
    with pytest.raises(ValueError):
        example.apply_exposure(np.zeros((4, 6, 4)), np.zeros((4, 6)))


@pytest.mark.unit
def test_only_the_paper_dose_is_scaled_leaving_the_log_guard_alone():
    dose = np.array([[[0, 1e-10, .125], [0, 1e-10, .5], [.01, .07, .24]]])
    log_e = np.log10(dose + 1e-10)
    stops = np.array([[1., -1., 0.]])
    before = log_e.copy()
    adjusted = example.apply_exposure(log_e, stops)
    expected = np.log10(dose * np.array([2., .5, 1.])[None, :, None] + 1e-10)
    np.testing.assert_allclose(adjusted, expected, rtol=0, atol=2e-12)
    np.testing.assert_array_equal(adjusted[:, 2], before[:, 2])
    np.testing.assert_array_equal(log_e, before)
    np.testing.assert_array_equal(stops, [[1., -1., 0.]])
    assert not np.shares_memory(adjusted, log_e)


@pytest.mark.integration
def test_uniform_stops_match_the_enlarger_on_the_same_negative(small_rgb_image, monkeypatch):
    negatives = []
    expose = PrintingStage.expose

    def capture(stage, negative):
        negatives.append(negative.copy())
        return expose(stage, negative)

    with monkeypatch.context() as patch:
        patch.setattr(PrintingStage, "expose", capture)
        pipeline, log_e = example.make_print(small_rgb_image)
    negative, = negatives
    base = pipeline.enlarger.print_exposure
    for stops in (-1., 1.):
        pipeline.soft_update(print_exposure=base * 2**stops)
        expected = pipeline.process(negative, inject=Tap.CMY_FILM, collect=Tap.LOG_E_PRINT)
        adjusted = example.apply_exposure(log_e, np.full(log_e.shape[:2], stops))
        np.testing.assert_allclose(adjusted, expected, rtol=0, atol=2e-11)


@pytest.mark.integration
def test_click_reprints_the_touched_area_and_undo_restores_the_same_negative(small_rgb_image):
    from matplotlib.backend_bases import MouseEvent, NavigationToolbar2
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    pipeline, log_e = example.make_print(small_rgb_image)
    fig = Figure()
    canvas = FigureCanvasAgg(fig)
    amount, radius, undo, clear = example.draw_prints(fig, pipeline, log_e)
    canvas.draw()
    left, right, mask = fig.axes[:3]

    def click(ax, button=1):
        x, y = ax.transAxes.transform((.5, .5))
        for name in ("button_press_event", "button_release_event"):
            canvas.callbacks.process(name, MouseEvent(name, canvas, x, y, button=button))

    original = np.asarray(left.images[0].get_array()).copy()
    radius.set_val(3)
    amount.set_val(-.7)
    toolbar = NavigationToolbar2(canvas)
    toolbar.pan()
    click(left)
    toolbar.pan()
    click(right, button=3)
    assert not mask.images[0].get_array().any()
    click(left)
    stops = np.asarray(mask.images[0].get_array()).copy()
    assert stops.min() == -.7 and stops.max() == 0.
    full = pipeline.process(example.apply_exposure(log_e, stops), inject=Tap.LOG_E_PRINT)
    np.testing.assert_allclose(right.images[0].get_array(), full.clip(0, 1), atol=1e-10, rtol=0)
    click(clear.ax, button=3)
    np.testing.assert_array_equal(mask.images[0].get_array(), stops)
    click(undo.ax)
    np.testing.assert_array_equal(right.images[0].get_array(), original)
    assert not mask.images[0].get_array().any()
