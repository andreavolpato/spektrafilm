"""Check the fixed print, spectral integration, and linked sample on the viewing sheet."""

from dataclasses import replace

import colour
import numpy as np
import pytest
from matplotlib import rc_context
from matplotlib.backend_bases import MouseEvent
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from examples import print_viewing_light as example
from spektrafilm.config import SPECTRAL_SHAPE, STANDARD_OBSERVER_CMFS
from spektrafilm.runtime.pipeline import SimulationPipeline
from spektrafilm.runtime.topology import Tap


@pytest.mark.integration
def test_only_one_development_and_no_filter_or_exposure_change(small_rgb_image, monkeypatch):
    calls = []
    process = SimulationPipeline.process

    def record(self, image, **kw):
        output = process(self, image, **kw)
        calls.append((kw, image, output))
        return output

    original = small_rgb_image.copy()
    monkeypatch.setattr(SimulationPipeline, "process", record)
    views = example.view_print(small_rgb_image)
    np.testing.assert_array_equal(small_rgb_image, original)
    assert list(views) == ["D50", "D65", "A", "FL11"]
    development, *scans = calls
    assert development[0]["collect"] == Tap.CMY_PRINT
    assert len(scans) == 4
    for kwargs, density, _ in scans:
        assert kwargs["inject"] == Tap.CMY_PRINT and density is development[2]
    params = example.print_settings()
    native = process(SimulationPipeline(params), original)
    expected = np.rint(np.clip(native, 0, 1) * 255).astype(np.uint8)
    np.testing.assert_array_equal(views["D50"], expected)


@pytest.mark.integration
def test_light_is_bound_before_scanning_and_matches_spectral_sum():
    p = example.print_settings()
    p.io.output_cctf_encoding = False
    p.io.output_gamut_compress = replace(p.io.output_gamut_compress, algorithm="off")
    density = np.array([[[0.3, 0.6, 0.2], [1.2, 0.4, 0.55]]])
    before = density.copy()
    paper = p.print.data
    absorbance = density @ np.asarray(paper.channel_density).T + paper.base_density
    # A missing dye sample transmits no light in the model. The adapting
    # white and its normalization still use the entire illuminant spectrum.
    supported = np.isfinite(absorbance).all(axis=(0, 1))
    cmf = STANDARD_OBSERVER_CMFS.values
    for name in ("D65", "A", "FL11", "D50", "A"):
        rgb = example.scan_print(density, p, name)
        # Separate quadrature, without the scanner LUT or a second print exposure.
        spd = colour.SDS_ILLUMINANTS[name].copy().align(SPECTRAL_SHAPE).values
        white = spd @ cmf
        radiance = 10.0 ** -absorbance[..., supported] * spd[supported]
        xyz = radiance @ cmf[supported] / white[1]
        expected = colour.XYZ_to_RGB(xyz, "sRGB", illuminant=colour.XYZ_to_xy(white))
        np.testing.assert_allclose(rgb, expected, rtol=0, atol=2e-8)
        assert p.print.info.viewing_illuminant == "D50"
    np.testing.assert_array_equal(density, before)


@pytest.mark.unit
def test_click_on_last_view_moves_every_patch_to_the_same_clipped_edge():
    views = {}
    for i, name in enumerate(("D50", "D65", "A", "FL11")):
        photo = np.zeros((16, 23, 3), np.uint8)
        photo[:6, -6:] = [180 + i, 60, 90]
        views[name] = photo
    fig = Figure()
    canvas = FigureCanvasAgg(fig)
    example.draw_sheet(fig, views, (.5, .5))
    canvas.draw()
    axes = fig.axes[:4]
    event = MouseEvent("button_press_event", canvas, *axes[3].transData.transform((22, 0)), button=1)
    canvas.callbacks.process(event.name, event)
    for i, ax in enumerate(axes):
        marker = ax.patches[0]
        assert marker.get_bbox().bounds == (16.5, -.5, 6, 6)
        assert f"{180+i}  60  90" in fig.axes[i+4].get_xlabel()
    assert "0.00" in fig.axes[4].get_xlabel()
    assert "0.00" not in fig.axes[7].get_xlabel()


@pytest.mark.integration
def test_srgb_is_decoded_before_the_camera_and_matches_its_linear_scan(small_rgb_image):
    encoded = colour.models.eotf_inverse_sRGB(small_rgb_image)
    views = example.view_print(encoded, srgb=True)
    native = SimulationPipeline(example.print_settings(srgb=True)).process(small_rgb_image)
    np.testing.assert_array_equal(views["D50"], np.rint(np.clip(native, 0, 1) * 255))


@pytest.mark.unit
def test_unscaled_codes_and_missing_channels_are_rejected():
    for invalid in (np.full((4, 4, 3), 128, np.uint8), np.full((4, 4, 3), 128.0),
                    np.ones((4, 4, 4)), np.full((4, 4, 3), np.nan)):
        with pytest.raises(ValueError, match="RGB"):
            example.view_print(invalid, srgb=True)


@pytest.mark.unit
def test_mean_pixel_difference_and_click_on_empty_space_after_panning():
    photo = np.full((11, 11, 3), 128, np.uint8)
    views = {name: photo.copy() for name in example.LIGHTS}
    # Swatches with exactly the same mean can have different per-pixel colours.
    views["A"][:5] = 85
    views["A"][-5:] = 171
    fig = Figure()
    canvas = FigureCanvasAgg(fig)
    with rc_context({"image.origin": "lower"}):
        example.draw_sheet(fig, views, (.5, .5))
    ax = fig.axes[0]
    assert ax.images[0].origin == "upper"
    labels = [a.get_xlabel() for a in fig.axes[4:]]
    assert labels[0].split("/")[0] == labels[2].split("/")[0]
    lab = colour.XYZ_to_Lab(colour.sRGB_to_XYZ(np.tile([[85], [128], [171]], 3) / 255))
    expected = 5 * sum(colour.delta_E(lab[1], shade) for shade in lab[[0, 2]]) / 11
    assert labels[2].endswith(f"{expected:.2f}")
    ax.set_xlim(-16, 24)
    canvas.draw()
    event = MouseEvent("button_press_event", canvas, *ax.transData.transform((-10, 5)), button=1)
    canvas.callbacks.process(event.name, event)
    assert [a.get_xlabel() for a in fig.axes[4:]] == labels
    assert ax.patches[0].get_bbox().bounds == (-.5, -.5, 11, 11)
