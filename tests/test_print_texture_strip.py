"""Print geometry, linear-light filtering and one-scan output safeguards."""

from io import BytesIO
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageCms
import pytest

from examples import print_texture_strip as strip


def test_sheet_from_one_print_scan(tmp_path):
    path = tmp_path / "proof.png"
    scan = np.full((300, 200, 3), (0.0, 0.18, 1.0), dtype=np.float32)
    with patch.object(strip, "simulate", return_value=scan) as simulate:
        strip.main([str(path)])
    simulate.assert_called_once()
    source, params = simulate.call_args.args
    assert source.shape == (1000, 667, 3)
    assert params.io.input_color_space == "ProPhoto RGB" and not params.io.input_cctf_decoding
    assert params.io.output_color_space == "sRGB" and not params.io.output_cctf_encoding
    assert params.film_render.grain.active and not params.io.scan_film and not params.settings.preview_mode

    with Image.open(path) as image:
        assert image.size == (1800, 1200) and image.mode == "RGB"
        assert image.info["dpi"] == pytest.approx((300, 300), abs=0.01)
        profile = ImageCms.ImageCmsProfile(BytesIO(image.info["icc_profile"]))
        assert "sRGB" in ImageCms.getProfileName(profile)
        pixels = np.asarray(image)
    for x in (490, 922, 1354):
        for y in (216, 606):
            assert (pixels[y:y+360, x:x+360] == [0, 118, 255]).all()
    # The distance between the centers of the outer ticks is exactly two inches.
    ticks = np.flatnonzero(pixels[1050, :720, 0] < 100).reshape(3, 3)
    np.testing.assert_array_equal(ticks[:, 1], [90, 390, 690])


def test_detail_matches_resizing_whole_image_before_cropping():
    # Odd width and a non-centered point exercise print-grid rounding.
    plane = np.random.default_rng(14).uniform(0.2, 0.8, (1000, 667)).astype(np.float32)
    image = Image.fromarray(plane)
    point = (0.625, 0.65)
    for inches, width, height in [(3, 600, 900), (6, 1201, 1800), (9, 1801, 2700)]:
        full = image.resize((width, height), Image.Resampling.LANCZOS)
        x = round(width * point[0] - 180)
        y = round(height * point[1] - 180)
        linear = np.asarray(full.crop((x, y, x + 360, y + 360)))
        expected = np.rint(255 * strip.colour.models.eotf_inverse_sRGB(np.clip(linear, 0, 1)))
        box = strip.sample_box(image.size, inches, point)
        tile = strip.resize_rgb([image] * 3, (360, 360), box)
        np.testing.assert_allclose(np.asarray(tile)[..., 0], expected, atol=1)


def test_custom_points_move_both_rows(tmp_path):
    path = tmp_path / "custom.png"
    scan = np.zeros((300, 200, 3), dtype=np.float32)
    scan[:150, :, 0] = 1
    scan[150:, :, 2] = 1
    with patch.object(strip, "simulate", return_value=scan):
        strip.main([str(path), "--a", "0.5", "0.75", "--b", "0.5", "0.25"])
    with Image.open(path) as image:
        for x in (670, 1102, 1534):
            assert image.getpixel((x, 396)) == (0, 0, 255)
            assert image.getpixel((x, 786)) == (255, 0, 0)


@pytest.mark.parametrize("xy", [("0.1", "0.5"), ("0.5", "0.9"), ("nan", "0.5"), ("0.5", "inf")])
def test_refuse_out_of_bounds_before_simulation(tmp_path, xy):
    path = tmp_path / "invalid.png"
    with patch.object(strip, "simulate") as simulate, pytest.raises(SystemExit):
        strip.main([str(path), "--b", *xy])
    simulate.assert_not_called()
    assert not path.exists()


def test_existing_path_is_checked_before_and_after_simulation(tmp_path):
    path = tmp_path / "proof.png"

    def concurrent_output(source, params):
        path.write_bytes(b"other proof")
        return np.zeros((300, 200, 3), dtype=np.float32)

    with patch.object(strip, "simulate", side_effect=concurrent_output) as simulate:
        for _ in range(2):
            with pytest.raises(SystemExit):
                strip.main([str(path)])
    simulate.assert_called_once()
    assert path.read_bytes() == b"other proof"


def test_refuse_identical_crops_before_simulation(tmp_path):
    path = tmp_path / "identical.png"
    with patch.object(strip, "simulate") as simulate, pytest.raises(SystemExit, match="2"):
        strip.main([str(path), "--a", "0.50001", "0.50001", "--b", "0.50002", "0.50002"])
    simulate.assert_not_called()
    assert not path.exists()
