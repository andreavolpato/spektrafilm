"""Frame previews use delivered table order, domains and interpolation."""

from dataclasses import replace
from itertools import permutations

import numpy as np
import pytest

from spektrafilm_lut_creator.formats import Lut, get_format
from spektrafilm_lut_creator.qa import frame
from spektrafilm_lut_creator.qa.frame import preview_lut


def _affine_lut():
    b, g, r = np.indices((2, 2, 2), dtype=float)
    return Lut(
        np.stack([r - 0.25, g, b * 2], axis=-1),
        domain_min=(-1, 0, 1),
        domain_max=(3, 1, 3),
    )


@pytest.mark.parametrize("method", ["trilinear", "tetrahedral"])
def test_delivered_cube_clamps_input_only(tmp_path, method):
    fmt = get_format("cube")
    path = tmp_path / "frame.cube"
    fmt.write(_affine_lut(), path)
    lut = fmt.read(path)
    rgb = np.array([[[-1, 0, 1], [3, 1, 3], [1, 0.25, 2], [4, -0.5, 2.5]]], dtype=np.float32)
    rgb.setflags(write=False)
    lut.table.setflags(write=False)
    preview = preview_lut(lut, rgb, interpolation=method)
    assert preview.rgb.dtype == np.float64 and preview.input_clamped.dtype == np.bool_
    np.testing.assert_array_equal(
        preview.rgb, [[[-0.25, 0, 0], [0.75, 1, 2], [0.25, 0.25, 1], [0.75, 0, 1.5]]]
    )
    np.testing.assert_array_equal(preview.input_clamped, [[False, False, False, True]])


@pytest.mark.parametrize("method", ["trilinear", "tetrahedral"])
def test_off_grid_all_six_channel_orderings(method):
    # A pairwise product at the binary corners interpolates to the product
    # under trilinear interpolation and the smaller value under tetrahedral.
    b, g, r = np.indices((2, 2, 2), dtype=float)
    lut = Lut(np.stack([r * g, g * b, b * r], axis=-1))
    rgb = np.array(list(permutations([0.25, 0.5, 0.75]))).reshape(2, 3, 3)
    other = np.roll(rgb, -1, axis=-1)
    expected = rgb * other if method == "trilinear" else np.minimum(rgb, other)
    np.testing.assert_array_equal(preview_lut(lut, rgb, interpolation=method).rgb, expected)


def test_exact_stored_value_at_domain_limit():
    lut = replace(_affine_lut(), domain_max=(0.8, 1, 3))
    rgb = np.array([[[0.8, 1, 2]]])
    assert float(np.float32(0.8)) > 0.8
    assert not preview_lut(lut, rgb, interpolation="trilinear").input_clamped.item()
    assert preview_lut(lut, rgb.astype(np.float32), interpolation="trilinear").input_clamped.item()


@pytest.mark.parametrize("height,width", [(85, 1301), (1, 70001)])
def test_bounded_batches_on_strided_and_extra_wide_frames(monkeypatch, height, width):
    seen = []
    original = frame.apply_trilinear

    def record(table, samples):
        seen.append(len(samples))
        return original(table, samples)

    monkeypatch.setattr(frame, "apply_trilinear", record)
    rgb = np.zeros((height, width, 3), dtype=np.float32)
    rgb[..., 2] = 1
    rgb[-1, 0] = [2, 1.25, 0.5]
    rgb = rgb[:, ::-1]
    proof = preview_lut(_affine_lut(), rgb, interpolation="trilinear")
    assert max(seen) <= 65_536 and sum(seen) == height * width
    assert proof.rgb.nbytes + proof.input_clamped.nbytes == 25 * height * width
    assert proof.input_clamped.sum() == 1 and proof.input_clamped[-1, -1]
    np.testing.assert_array_equal(proof.rgb[-1, -1], [0.5, 1, 0])
    assert np.count_nonzero(proof.rgb) == 2


@pytest.mark.parametrize("key", ["rgb", "table", "domain_min", "domain_max"])
def test_reject_mask_before_array_conversion(key):
    rgb = np.ones((1, 1, 3))
    lut = _affine_lut()
    if key == "rgb":
        rgb = np.ma.array(rgb, mask=True)
    else:
        lut = replace(lut, **{key: np.ma.array(getattr(lut, key), mask=True)})
    with pytest.raises(ValueError, match="Masked"):
        preview_lut(lut, rgb, interpolation="trilinear")


@pytest.mark.parametrize("bad", [
    np.zeros((1, 1, 3), dtype=np.uint8),
    np.zeros((1, 1, 4)),
    np.zeros((0, 8, 3)),
    np.full((1, 1, 3), np.nan),
    np.full((1, 1, 3), np.inf),
])
def test_invalid_frame(bad):
    with pytest.raises(ValueError):
        preview_lut(_affine_lut(), bad, interpolation="trilinear")


@pytest.mark.parametrize("change", [
    dict(domain_min=(3, 0, 0)),
    dict(domain_max=(np.inf, 1, 3)),
    dict(domain_max=(1, 2)),
    dict(table=np.ones((1, 1, 1, 3))),
    dict(table=np.full((2, 2, 2, 3), np.nan)),
    dict(table=np.ones((2, 2, 2, 3), dtype=complex)),
])
def test_invalid_lut(change):
    with pytest.raises(ValueError):
        preview_lut(replace(_affine_lut(), **change), np.ones((1, 1, 3)), interpolation="tetrahedral")


def test_unknown_interpolation():
    with pytest.raises(ValueError, match="interpolation"):
        preview_lut(_affine_lut(), np.ones((1, 1, 3)), interpolation="cubic")


def test_fail_closed_on_nonfinite_interpolation():
    # A finite table can overflow intermediate tetrahedral additions.
    table = np.full((2, 2, 2, 3), 0.5)
    table[..., 0] = np.finfo(np.float64).max
    with pytest.raises(ValueError, match="Non-finite interpolated"):
        preview_lut(Lut(table), np.array([[[0.1, 0.05, 0.05]]]), interpolation="tetrahedral")
