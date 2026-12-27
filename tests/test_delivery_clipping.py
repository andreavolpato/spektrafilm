"""Range checks on the RGB values sent to the integer writer."""
import colour
import numpy as np
import OpenImageIO as oiio
from PIL import Image
import pytest

from examples.delivery_clipping import check_delivery, load_scan, main
from spektrafilm.utils.io import save_image_oiio


LINEAR = ("ProPhoto RGB", "linear")
SRGB = ("sRGB", "encoded")


def test_endpoints_and_mixed_channels():
    rgb = np.array([[
        [0, 0.5, 1], [-0.1, 0, 1], [1.1, 1, 0], [-1, 2, 0],
    ]])
    original = rgb.copy()
    check = check_delivery(rgb, source=SRGB, target=SRGB)
    np.testing.assert_array_equal(rgb, original)
    np.testing.assert_array_equal(check.values[:, :4], rgb[:, :4])
    assert check.below.sum(axis=(0, 1)).tolist() == [2, 0, 0]
    assert check.above.sum(axis=(0, 1)).tolist() == [1, 1, 0]
    assert check.warning_map()[0, 1:].tolist() == [
        [0, 160, 255], [255, 70, 0], [255, 0, 220],
    ]


@pytest.mark.parametrize("source,target", [
    (LINEAR, SRGB), (SRGB, LINEAR), (SRGB, ("sRGB", "linear")),
])
def test_matches_save_transform_across_rows(source, target):
    rgb = np.random.default_rng(9).uniform(0, 1, (131, 10, 3))[:, ::2]
    expected = colour.RGB_to_RGB(
        rgb, source[0], target[0],
        apply_cctf_decoding=source[1] == "encoded",
        apply_cctf_encoding=target[1] == "encoded",
    )
    check = check_delivery(rgb, source=source, target=target)
    np.testing.assert_array_equal(check.values, expected)
    np.testing.assert_array_equal(check.below, expected < 0)
    np.testing.assert_array_equal(check.above, expected > 1)


@pytest.mark.parametrize("ext,dtype,maximum", [("png", np.uint8, 255), ("tif", np.uint16, 65535)])
def test_actual_integer_codes(tmp_path, ext, dtype, maximum):
    rgb = np.array([[[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.25, 0.5, 0.75]]])
    check = check_delivery(rgb, source=LINEAR, target=SRGB)
    assert check.above.any() and check.below.any()
    path = tmp_path / f"delivery.{ext}"
    save_image_oiio(str(path), check.values, color_space="sRGB", cctf_encoding=True)
    reader = oiio.ImageInput.open(str(path))
    try:
        pixels = reader.read_image(format=reader.spec().format)
    finally:
        reader.close()
    assert pixels.dtype == dtype
    expected = (np.clip(check.values, 0, 1) * maximum).astype(dtype)
    np.testing.assert_array_equal(pixels, expected)
    with pytest.raises(ValueError):
        load_scan(path)


def test_float_scan_and_new_map_only(tmp_path, capsys):
    rgb = np.array([[[1.2, 0, 0], [1, 0.5, -0.1]]], dtype=np.float32)
    scan = tmp_path / "scan.tif"
    out = tmp_path / "check.png"
    save_image_oiio(str(scan), rgb, bit_depth=32)
    np.testing.assert_array_equal(load_scan(scan), rgb)
    args = [str(scan), "--source", *LINEAR, "--target", *LINEAR,
            "--map", str(out), "--point", "0", "0"]
    main(args)
    report = capsys.readouterr().out
    assert "(0, 0) source" in report and "R = 1.2 at (0, 0)" in report
    assert "B = -0.1 at (1, 0)" in report
    with Image.open(out) as image:
        assert image.size == (2, 1)
        assert image.getpixel((0, 0)) == (255, 70, 0)
        assert image.getpixel((1, 0)) == (0, 160, 255)
    out_before = out.read_bytes()
    with pytest.raises(SystemExit):
        main(args)
    assert out.read_bytes() == out_before


def test_requires_explicit_valid_settings_and_float_rgb():
    rgb = np.zeros((1, 2, 3))
    for invalid in (rgb.astype(np.uint8), rgb[:, :, :2], np.ma.array(rgb), rgb[:0]):
        with pytest.raises(ValueError):
            check_delivery(invalid, source=SRGB, target=SRGB)
    for bad in (("unknown", "linear"), ("sRGB", "auto"), None, ("sRGB",), (None, "linear")):
        with pytest.raises(ValueError):
            check_delivery(rgb, source=bad, target=SRGB)


@pytest.mark.parametrize("encoding", ["linear", "encoded"])
def test_aliases_preserve_exact_endpoints_and_float64(encoding):
    rgb = np.array([[[1, 1, 1], [0, 1, 0], [0, 0, 0], [np.nextafter(1., 2.), 0, 0]]])
    check = check_delivery(rgb, source=("sRGB", encoding), target=("srgb", encoding))
    assert check.values.dtype == np.float64 and not np.shares_memory(check.values, rgb)
    np.testing.assert_array_equal(check.values, rgb)
    assert not check.below.any() and np.argwhere(check.above).tolist() == [[0, 3, 0]]


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_last_band_never_creates_map(tmp_path, bad):
    rgb = np.zeros((129, 2, 3), dtype=np.float32)
    rgb[-1, -1, -1] = bad
    with pytest.raises(ValueError, match="Non-finite source"):
        check_delivery(rgb, source=LINEAR, target=SRGB)
    scan = tmp_path / "invalid.tif"
    save_image_oiio(str(scan), rgb, bit_depth=32)
    out = tmp_path / "check.png"
    with pytest.raises(SystemExit):
        main([str(scan), "--source", *LINEAR, "--target", *LINEAR, "--map", str(out)])
    assert not out.exists()


def test_half_exr_to_tiff16_uses_representable_multiplier(tmp_path):
    rgb = np.array([[[.25, .5, 1], [0, -1, 2]]], dtype=np.float32)
    scan, out = tmp_path / "half.exr", tmp_path / "integer.tif"
    save_image_oiio(str(scan), rgb, bit_depth=16)
    source = load_scan(scan)
    assert source.dtype == np.float16
    check = check_delivery(source, source=LINEAR, target=LINEAR)
    assert check.values.dtype == np.float32
    with np.errstate(over="raise", invalid="raise"):
        save_image_oiio(str(out), check.values, bit_depth=16)
    reader = oiio.ImageInput.open(str(out))
    try:
        pixels = reader.read_image(format=oiio.UINT16)
    finally:
        reader.close()
    assert pixels.tolist() == [[[16383, 32767, 65535], [0, 0, 65535]]]


def test_last_band_point_counts_extremes_and_map(tmp_path, capsys):
    rgb = np.zeros((257, 3, 3), dtype=np.float32)
    rgb[0, 1] = [-.5, 1.5, 0]
    rgb[128, 2] = [0, -2, 0]
    rgb[256, 0] = [0, -2, 3]
    scan, out = tmp_path / "scan.tif", tmp_path / "map.png"
    save_image_oiio(str(scan), rgb, bit_depth=32)
    main([str(scan), "--source", *SRGB, "--target", "SRGB", "encoded",
          "--point", "0", "256", "--map", str(out)])
    text = " ".join(capsys.readouterr().out.split())
    assert "Below 0 3 pixels" in text and "Above 1 2 pixels" in text
    assert "Both 2 pixels" in text and "Outside [0, 1] 3 pixels" in text
    assert "Below 0 by channel (R G B) 1 2 0" in text
    assert "Above 1 by channel (R G B) 0 1 1" in text
    assert "G = -2.0 at (2, 128)" in text and "B = 3.0 at (0, 256)" in text
    assert "(0, 256) source [0.0, -2.0, 3.0] -> target [0.0, -2.0, 3.0]" in text
    with Image.open(out) as image:
        np.testing.assert_array_equal(np.asarray(image), check_delivery(rgb, source=SRGB, target=SRGB).warning_map())
        assert image.getpixel((0, 256)) == (255, 0, 220)


def test_encoding_failure_does_not_reserve_map_path(tmp_path, monkeypatch):
    scan, out = tmp_path / "scan.tif", tmp_path / "map.png"
    save_image_oiio(str(scan), np.ones((1, 1, 3), dtype=np.float32), bit_depth=32)

    def fail(*args, **kwargs):
        raise OSError("PNG encoder failed")

    monkeypatch.setattr(Image.Image, "save", fail)
    with pytest.raises(SystemExit):
        main([str(scan), "--source", *LINEAR, "--target", *SRGB, "--map", str(out)])
    assert not out.exists()
