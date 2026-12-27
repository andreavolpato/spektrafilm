from io import BytesIO
from zipfile import BadZipFile

import numpy as np
import OpenImageIO as oiio
import pytest
from PIL import Image, ImageCms

from examples import saved_negative as negative
from spektrafilm import init_params, simulate
from spektrafilm.runtime.stages.filming import FilmingStage


def test_round_trip_preserves_density_range_and_camera_ev(tmp_path):
    path = tmp_path / "frame.npz"
    cmy = np.tile([-0.125, 0.375, 2.25], (64, 96, 1))
    negative.save_negative(path, cmy, -0.75)
    loaded, ev = negative.load_negative(path)
    np.testing.assert_array_equal(loaded, cmy)
    assert ev == -0.75


def test_save_leaves_existing_file_untouched(tmp_path):
    path = tmp_path / "frame.npz"
    path.write_bytes(b"original")
    with pytest.raises((FileExistsError, ValueError)):
        negative.save_negative(path, np.ones((64, 96, 3)), 0.0)
    assert path.read_bytes() == b"original"


def test_reject_unrelated_archive_and_truncated_negative(tmp_path):
    unrelated = tmp_path / "photo.npz"
    np.savez(unrelated, rgb=np.zeros((64, 96, 3)))
    with pytest.raises(ValueError):
        negative.load_negative(unrelated)

    path = tmp_path / "frame.npz"
    negative.save_negative(path, np.ones((64, 96, 3)), 0.0)
    path.write_bytes(path.read_bytes()[:-32])
    with pytest.raises((ValueError, BadZipFile)):
        negative.load_negative(path)


@pytest.mark.integration
@pytest.mark.parametrize("paper, stock", [("endura", "kodak_portra_endura"), ("fuji", "fujifilm_crystal_archive_typeii")])
def test_reprint_matches_a_full_run_with_the_same_grain(tmp_path, monkeypatch, paper, stock):
    photo = np.full((64, 96, 3), 0.18)
    photo[:, :32] = [0.08, 0.04, 0.02]
    photo[:, 64:] = [0.3, 0.45, 0.6]
    params = init_params("kodak_portra_400", stock)
    params.camera.exposure_compensation_ev = 0.75
    params.enlarger.print_exposure = 1.2
    params.enlarger.y_filter_shift = 5
    params.enlarger.m_filter_shift = -3
    params.print_render.glare.active = False

    # Take the actual grains that went into this print, without a second film pass.
    frames = []
    develop = FilmingStage.develop

    def capture(self, log_raw):
        frame = develop(self, log_raw)
        frames.append(frame.copy())
        return frame

    def unexpected(*args, **kwargs):
        pytest.fail("Reprinting should start from the developed CMY densities")

    monkeypatch.setattr(FilmingStage, "develop", capture)
    expected = simulate(photo, params)
    frame, = frames
    path = tmp_path / "frame.npz"
    negative.save_negative(path, frame, 0.75)
    monkeypatch.setattr(FilmingStage, "expose", unexpected)
    monkeypatch.setattr(FilmingStage, "develop", unexpected)
    loaded, ev = negative.load_negative(path)
    actual = negative.reprint(loaded, ev, paper=paper, exposure=1.2, yellow=5, magenta=-3)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(loaded, frame)


def write_photo(path, icc=None):
    spec = oiio.ImageSpec(96, 64, 3, oiio.FLOAT)
    if icc is not None:
        spec.attribute("ICCProfile", oiio.TypeDesc(f"uint8[{len(icc)}]"), np.frombuffer(icc, dtype=np.uint8))
    writer = oiio.ImageOutput.create(str(path))
    assert writer.open(str(path), spec)
    try:
        assert writer.write_image(np.full((64, 96, 3), 0.18, dtype=np.float32))
    finally:
        writer.close()


def test_reject_an_srgb_tiff_and_an_incorrect_negative_extension(tmp_path):
    source = tmp_path / "encoded.tif"
    write_photo(source, ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    with pytest.raises(ValueError, match="profile"):
        negative.read_photo(source)
    with pytest.raises(SystemExit):
        negative.main(["develop", str(tmp_path / "frame.jpg")])
    assert not (tmp_path / "frame.jpg").exists()


@pytest.mark.integration
def test_reprint_cli_uses_saved_cmy_and_writes_only_a_new_srgb_proof(tmp_path, monkeypatch):
    path, output = tmp_path / "frame.npz", tmp_path / "print.png"
    source = tmp_path / "linear.tif"
    write_photo(source)
    with pytest.warns(UserWarning, match="Assuming linear ProPhoto"):
        negative.main(["develop", str(path), "--photo", str(source), "--ev", "-0.5"])
    cmy, ev = negative.load_negative(path)
    assert ev == -0.5
    monkeypatch.setattr(negative, "read_photo", lambda source: pytest.fail("Source must not be read"))
    negative.main(["print", str(path), str(output), "--paper", "fuji"])
    expected = negative.reprint(cmy, ev, paper="fuji")
    with Image.open(output) as image:
        assert image.format == "PNG" and image.mode == "RGB" and image.size == (96, 64)
        assert "sRGB" in ImageCms.getProfileName(ImageCms.ImageCmsProfile(BytesIO(image.info["icc_profile"])))
        np.testing.assert_array_equal(np.asarray(image), np.rint(np.clip(expected, 0, 1) * 255))
    original = output.read_bytes()
    for target in (output, tmp_path / "print.tif"):
        with pytest.raises(SystemExit):
            negative.main(["print", str(path), str(target)])
    assert output.read_bytes() == original and not (tmp_path / "print.tif").exists()


@pytest.mark.parametrize("key, value", [
    ("ev", 0.25), ("recipe", "another"), ("film", "another"), ("profile_sha256", "0" * 64),
    ("cmy", np.ones((24, 32, 3))), ("cmy", np.zeros((24, 32, 4))), ("cmy", np.zeros((24, 32, 3), dtype=object)),
])
def test_reject_edited_negative(tmp_path, key, value):
    path = tmp_path / "frame.npz"
    cmy = np.zeros((24, 32, 3), dtype=np.float32)
    data = dict(cmy=cmy, **negative.metadata(cmy, 0.0))
    data[key] = value
    np.savez(path, **data)
    with pytest.raises(ValueError):
        negative.load_negative(path)


def test_reject_nonfinite_density_or_ev_before_writing(tmp_path):
    path = tmp_path / "frame.npz"
    cmy = np.zeros((24, 32, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        negative.save_negative(path, cmy, np.nan)
    cmy[0, 0, 1] = np.inf
    with pytest.raises(ValueError):
        negative.save_negative(path, cmy, 0.0)
    assert not path.exists()
