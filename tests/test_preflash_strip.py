from importlib.resources import files

import numpy as np
import OpenImageIO as oiio
import pytest
from PIL import ImageCms

from examples import preflash_strip as strip
from spektrafilm import simulate


@pytest.mark.integration
def test_tapped_negative_matches_full_prints_and_controls_show_the_tradeoff():
    photo = np.full((24, 32, 3), 0.18)
    photo[:, :8] = 0.08
    frame = strip.add_controls(photo)
    rows = list(strip.print_strip(frame))
    assert [level for level, _ in rows] == [0, 0.005, 0.010, 0.020, 0.040]
    for level, result in (rows[0], rows[3]):
        params = strip.settings()
        params.enlarger.preflash_exposure = level
        np.testing.assert_allclose(result, simulate(frame, params), rtol=0, atol=1e-12)
    for _, scan in rows:
        assert np.isfinite(scan).all()
    first, last = (strip.read_controls(np.rint(255 * np.clip(scan, 0, 1)).astype(np.uint8))
                   for _, scan in (rows[0], rows[-1]))
    assert last[0] > first[0] and last[1] < first[1]


def test_measurement_uses_the_printed_bars_and_gray():
    codes = np.full((2 * strip.PATCH, 32, 3), 100, dtype=np.uint8)
    codes[:strip.PATCH, :8] = codes[:strip.PATCH, 16:24] = 208
    codes[:strip.PATCH, 8:16] = codes[:strip.PATCH, 24:] = 214
    np.testing.assert_allclose(strip.read_controls(codes), [6, 100])


def write_tiff(path, *, width=96, height=64, kind=oiio.FLOAT, orientation=1, icc=None):
    spec = oiio.ImageSpec(width, height, 3, kind)
    spec.attribute("Orientation", orientation)
    if icc is not None:
        spec.attribute("ICCProfile", oiio.TypeDesc(f"uint8[{len(icc)}]"), np.frombuffer(icc, dtype=np.uint8))
    output = oiio.ImageOutput.create(str(path))
    assert output.open(str(path), spec)
    assert output.write_image(np.full((height, width, 3), 0.18, np.float32))
    assert output.close()
    if icc is not None:
        src = oiio.ImageInput.open(str(path))
        try:
            assert bytes(src.spec().getattribute("ICCProfile")) == icc
        finally:
            src.close()
    return path


def test_profile_check(tmp_path):
    path = tmp_path / "input.tif"
    with pytest.warns(UserWarning, match="Assuming linear ProPhoto"):
        strip.read_photo(write_tiff(path))
    linear = files("spektrafilm.data.icc").joinpath("ellelstone", "LargeRGB-elle-V2-g10.icc")
    assert strip.read_photo(write_tiff(path, icc=linear.read_bytes())).shape == (64, 96, 3)
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    with pytest.raises(ValueError, match="ICC profile"):
        strip.read_photo(write_tiff(path, icc=srgb))


@pytest.mark.parametrize("options", [
    {"kind": oiio.UINT16}, {"orientation": 6}, {"height": 63}, {"width": 385},
])
def test_reject_incompatible_tiff(tmp_path, options):
    with pytest.raises(ValueError):
        strip.read_photo(write_tiff(tmp_path / "input.tif", **options))


@pytest.mark.parametrize("ev", [np.nan, np.inf, -np.inf, 1025.0, -1200.0])
def test_reject_invalid_meter_or_gain(monkeypatch, ev):
    monkeypatch.setattr(strip, "measure_autoexposure_ev", lambda *a: ev)
    with pytest.raises(ValueError):
        strip.add_controls(np.ones((64, 64, 3)))


def test_reject_overflow_after_metering(monkeypatch):
    monkeypatch.setattr(strip, "measure_autoexposure_ev", lambda *a: 1.0)
    with pytest.raises(ValueError):
        strip.add_controls(np.full((64, 64, 3), np.finfo(float).max))


def test_detail_stays_in_photo():
    assert strip.detail_box(256, 384, (1, 0)) == (128, 0, 256, 48)
    assert strip.detail_box(256, 384, (0, 1)) == (0, 336, 128, 384)
    with pytest.raises(ValueError):
        strip.detail_box(256, 384, (np.nan, 0))


@pytest.mark.parametrize("value", [0., -0.1])
def test_unmeterable_photograph(value):
    with pytest.raises(ValueError, match="meter"):
        strip.add_controls(np.full((64, 64, 3), value))
