"""The proof grid varies print filtration, never the underlying negative."""

from io import BytesIO

import numpy as np
import pytest
from colour.models import eotf_inverse_sRGB
from PIL import Image, ImageCms

from examples import print_filter_grid as grid
from spektrafilm import digest_params, init_params
from spektrafilm.runtime.pipeline import SimulationPipeline
from spektrafilm.runtime.topology import Tap


@pytest.mark.integration
def test_shifts_match_individual_prints_from_one_negative(small_rgb_image, monkeypatch):
    # Remove grain on both sides so nine independent developments are comparable.
    def settings():
        params = init_params()
        params.debug.deactivate_stochastic_effects = True
        return params

    shifts = [(y, m) for m in (-10, -3, 4) for y in (-5, 2, 9)]
    expected = []
    for y, m in shifts:
        params = settings()
        params.enlarger.y_filter_shift = y
        params.enlarger.m_filter_shift = m
        expected.append(SimulationPipeline(digest_params(params)).process(small_rgb_image))

    calls = []
    process = SimulationPipeline.process

    def record(pipeline, image, **kwargs):
        calls.append((image, kwargs))
        return process(pipeline, image, **kwargs)

    monkeypatch.setattr(grid, "init_params", settings)
    monkeypatch.setattr(SimulationPipeline, "process", record)
    prints = grid.filter_grid(small_rgb_image, yellow=2, magenta=-3, step=7)
    assert [(y, m) for y, m, _ in prints] == shifts
    assert len(calls) == 10
    assert calls[0][1] == {"collect": Tap.CMY_FILM}
    assert all(data is calls[1][0] and kw == {"inject": Tap.CMY_FILM} for data, kw in calls[1:])
    for (_, _, pixels), reference in zip(prints, expected, strict=True):
        np.testing.assert_allclose(pixels, reference, atol=1e-10, rtol=0)
    assert not np.array_equal(expected[0], expected[4])


def test_photo_rotation_and_profile(tmp_path):
    path = tmp_path / "vertical.jpg"
    exif = Image.Exif()
    exif[274] = 6
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    Image.new("RGB", (60, 40), "#4080c0").save(path, icc_profile=icc, exif=exif)
    result = grid.load_photo(path)
    assert result.shape == (60, 40, 3)
    np.testing.assert_allclose(eotf_inverse_sRGB(result[10, 10]) * 255, (64, 128, 192), atol=2)


def test_sheet_contains_same_region_from_each_result(tmp_path):
    pixels = np.zeros((20, 60, 3))
    pixels[5:15, 30:60] = [0.25, 0.5, 1]
    prints = [(y, m, pixels) for m in (-10, 0, 10) for y in (-10, 0, 10)]
    path = tmp_path / "proof.png"
    grid.save_grid(prints, path, (0.5, 0.25, 1, 0.75))
    with Image.open(path) as image:
        profile = ImageCms.ImageCmsProfile(BytesIO(image.info["icc_profile"]))
        assert "srgb" in ImageCms.getProfileDescription(profile).lower()
        assert np.all(np.asarray(image) == (64, 128, 255), axis=-1).sum() == 9 * 30 * 10
    with pytest.raises(FileExistsError):
        grid.save_grid(prints, path, (0, 0, 1, 1))


@pytest.mark.parametrize("options", [dict(step=0), dict(magenta=-90), dict(yellow=-85), dict(yellow=200)])
def test_invalid_filter_pack_is_rejected_before_simulation(small_rgb_image, options):
    with pytest.raises(ValueError, match="filter"):
        grid.filter_grid(small_rgb_image, **options)


@pytest.mark.parametrize("region", [(0, 0, 1, 1.1), (0.5, 0, 0.1, 1), (0, 0, 0, 1)])
def test_invalid_region_rejected(region):
    with pytest.raises(ValueError, match="Crop"):
        grid.check_crop(region)


def test_transparent_photo_not_flattened_silently(tmp_path):
    path = tmp_path / "mask.png"
    Image.new("RGBA", (32, 24), (10, 20, 30, 64)).save(path)
    with pytest.raises(ValueError, match="opaque"):
        grid.load_photo(path)
