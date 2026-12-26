"""Reference metering and safe batch output for examples/lock_exposure.py."""

from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import OpenImageIO as oiio
import pytest
from PIL import Image, ImageCms

from examples import lock_exposure as lock
from spektrafilm.utils.autoexposure import measure_autoexposure_ev


@pytest.mark.parametrize("dtype", ["uint16", "float32", "float64", "int16"])
def test_tiff_input_depth(tmp_path, dtype):
    path = tmp_path / "patch.tif"
    data = np.full((4, 6, 3), 0.125, dtype=np.float32)
    fmt = {"uint16": oiio.UINT16, "float32": oiio.FLOAT,
           "float64": oiio.DOUBLE, "int16": oiio.INT16}[dtype]
    output = oiio.ImageOutput.create(str(path))
    assert output.open(str(path), oiio.ImageSpec(6, 4, 3, fmt))
    try:
        assert output.write_image(data)
    finally:
        output.close()
    if dtype in ("float32", "uint16"):
        frame = lock.read_frame(path)
        assert lock.meter_ev(frame, (0, 0, 6, 4)) == pytest.approx(np.log2(.184 / .125), abs=3e-5)
    else:
        with pytest.raises(ValueError, match="sample type"):
            lock.read_frame(path)


def test_reference_from_the_example():
    path = Path(__file__).resolve().parents[1] / "img/test/portrait_leaves_32bit_linear_prophoto_rgb.tif"
    frame = lock.read_frame(path)
    ev = lock.meter_ev(frame, (405, 636, 453, 669))
    expected = measure_autoexposure_ev(frame[636:669, 405:453], "ProPhoto RGB", False, "median")
    assert ev == pytest.approx(expected)


def test_refuses_non_upright_pixels_and_srgb_profile(tmp_path):
    image = Image.new("RGB", (6, 4), (128, 128, 128))
    path = tmp_path / "frame.tif"
    image.save(path, tiffinfo={274: 6})
    with pytest.raises(ValueError, match="upright"):
        lock.read_frame(path)
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
    image.save(path, icc_profile=profile.tobytes())
    with pytest.raises(ValueError, match="ProPhoto"):
        lock.read_frame(path)


def test_unreadable_image_names_the_path(tmp_path, capsys):
    bad = tmp_path / "truncated.tif"
    Image.new("RGB", (32, 32)).save(bad, compression="raw")
    bad.write_bytes(bad.read_bytes()[:-2000])
    with pytest.raises(SystemExit, match="2"):
        lock.main(["--reference", str(bad), "--box", "0", "0", "3", "3", "--out", str(tmp_path)])
    assert bad.name in capsys.readouterr().err
    assert not list(tmp_path.glob("*.png"))


def test_box_meters_only_the_selected_pixels():
    image = np.ones((6, 8, 3))
    image[2:5, 3:7] = 0.092
    image[2, 3] = 0.9
    ev = lock.meter_ev(image, (3, 2, 7, 5), offset=-0.25)
    assert ev == pytest.approx(0.75)
    patch_ev = measure_autoexposure_ev(image[2:5, 3:7], "ProPhoto RGB", False, "median")
    assert ev == pytest.approx(patch_ev - 0.25)


@pytest.mark.parametrize("box", [(-1, 0, 1, 1), (2, 2, 2, 4), (1, 0, 4, 5)])
def test_invalid_box(box):
    with pytest.raises(ValueError, match="box"):
        lock.meter_ev(np.ones((4, 4, 3)), box)


@pytest.mark.parametrize("level", [0, -0.5, np.nan])
def test_invalid_metering_patch(level):
    with pytest.raises(ValueError, match="luminance"):
        lock.meter_ev(np.full((2, 2, 3), level), (0, 0, 2, 2))


def test_series_and_reused_ev(tmp_path, capsys):
    files = []
    for i, level in enumerate((24, 48)):
        path = tmp_path / str(i) / "frame.tif"
        path.parent.mkdir()
        Image.fromarray(np.full((4, 6, 3), level, np.uint8)).save(path)
        files.append(str(path))
    out = tmp_path / "prints"
    with patch.object(lock, "Simulator") as simulator:
        # Observe exactly what enters the film, without stochastic grain or glare.
        process = simulator.return_value.process
        process.side_effect = lambda image: image
        lock.main(["--reference", files[0], "--box", "0", "0", "6", "4",
                   "--out", str(out), *files])
        params = simulator.call_args.args[0]
        assert not params.camera.auto_exposure
        assert params.camera.exposure_compensation_ev == 0
        assert process.call_count == 2
        a, b = (call.args[0] for call in process.call_args_list)
        np.testing.assert_allclose(a, 0.184)
        np.testing.assert_array_equal(b, 2 * a)

        ev = capsys.readouterr().out.splitlines()[0].split("=")[1]
        lock.main(["--ev", ev, "--out", str(tmp_path / "again"), files[1]])
        np.testing.assert_array_equal(process.call_args.args[0], b)

    for i, expected in enumerate((a, b), 1):
        with Image.open(out / f"{i:03d}_frame.png") as saved:
            assert saved.mode == "RGB" and saved.format == "PNG"
            icc = ImageCms.ImageCmsProfile(BytesIO(saved.info["icc_profile"]))
            assert "sRGB" in ImageCms.getProfileName(icc)
            np.testing.assert_array_equal(np.asarray(saved), np.rint(expected * 255))


def test_exclusive_create(tmp_path):
    dest = tmp_path / "existing.png"
    dest.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        lock.save_proof(dest, np.zeros((2, 2, 3)))
    assert dest.read_bytes() == b"keep"


def test_preflight_refuses_existing_output(tmp_path):
    existing = tmp_path / "002_b.png"
    existing.write_bytes(b"existing")
    with pytest.raises(SystemExit, match="2"):
        lock.main(["--ev", "0", "--out", str(tmp_path), "a.tif", "b.tif"])
    assert existing.read_bytes() == b"existing"
    assert not (tmp_path / "001_a.png").exists()


@pytest.mark.parametrize("args", [
    ["--reference", "ref.tif"], ["--ev", "0", "--offset", "1"],
    ["--ev", "inf"], ["--ev", "-200"], ["--ev", "200"],
])
def test_invalid_options_stop_before_rendering(tmp_path, args):
    with patch.object(lock, "Simulator") as simulator, pytest.raises(SystemExit, match="2"):
        lock.main(["--out", str(tmp_path), *args, "a.tif"])
    simulator.assert_not_called()
