"""Preview one delivered 3D LUT on a frame in its input encoding.

    from spektrafilm_lut_creator.formats import get_format
    from spektrafilm_lut_creator.qa.frame import preview_lut

    lut = get_format("cube").read(path)
    preview = preview_lut(lut, rgb, interpolation="tetrahedral")
    print(preview.input_clamped.mean())  # fraction outside the LUT input domain
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spektrafilm_lut_creator.formats import Lut
from spektrafilm_lut_creator.qa.evaluators import apply_tetrahedral, apply_trilinear


_BATCH_PIXELS = 65_536


@dataclass(frozen=True)
class FramePreview:
    rgb: np.ndarray
    input_clamped: np.ndarray


def preview_lut(lut: Lut, rgb: np.ndarray, *, interpolation: str) -> FramePreview:
    """Apply a 3D LUT to a finite H x W x 3 floating RGB frame.

    Choose "trilinear" or "tetrahedral". Supply the LUT's expected input
    encoding. No transfer, gamut or video range conversion is performed.
    The H x W boolean mask marks any pixel with a stored channel value
    strictly outside its declared input interval, before clamping. It cannot
    detect clipping already baked into the table or the frame.

    Output RGB is float64 in the LUT's output encoding, without clipping.
    Non-finite interpolation results raise ValueError. The two result
    arrays use 25 bytes per pixel. To keep less in memory,
    call this function on successive row slices of the input frame.
    """
    if interpolation == "trilinear":
        evaluate = apply_trilinear
    elif interpolation == "tetrahedral":
        evaluate = apply_tetrahedral
    else:
        raise ValueError("Choose trilinear or tetrahedral interpolation")

    if any(np.ma.isMaskedArray(a) for a in (rgb, lut.table, lut.domain_min, lut.domain_max)):
        raise ValueError("Masked RGB, LUT tables and domains are not supported")
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size or rgb.dtype.kind != "f":
        raise ValueError("Expected a non-empty H x W x 3 floating RGB frame")
    if lut.resolution < 2 or lut.table.dtype.kind not in "fiu":
        raise ValueError("Expected a real 3D table with at least two nodes per axis")
    table = np.asarray(lut.table, dtype=float)
    if not np.isfinite(table).all():
        raise ValueError("Non-finite LUT entry")
    bounds = np.asarray((lut.domain_min, lut.domain_max))
    if bounds.shape != (2, 3) or bounds.dtype.kind not in "fiu" or not np.isfinite(bounds).all():
        raise ValueError("Expected two finite RGB domain bounds")
    lo, hi = bounds.astype(float, copy=False)
    with np.errstate(over="ignore"):
        span = hi - lo
    if not np.isfinite(span).all() or np.any(span <= 0):
        raise ValueError("Expected three finite, increasing LUT domain intervals")

    count = rgb.size // 3
    output = np.empty((count, 3), dtype=float)
    mask = np.empty(count, dtype=bool)
    # Slice before reshaping to bound copies even for strided or extra-wide frames.
    for start in range(0, count, _BATCH_PIXELS):
        end = min(start + _BATCH_PIXELS, count)
        pixels = rgb.flat[3 * start : 3 * end].reshape(-1, 3)
        if not np.isfinite(pixels).all():
            raise ValueError("Non-finite input RGB")
        mask[start:end] = ((pixels < lo) | (pixels > hi)).any(axis=1)
        unit = (np.clip(pixels, lo, hi) - lo) / span
        # Extreme but finite nodes can overflow the weighted sum.
        with np.errstate(over="ignore", invalid="ignore"):
            output[start:end] = evaluate(table, unit)
        if not np.isfinite(output[start:end]).all():
            raise ValueError("Non-finite interpolated RGB")
    return FramePreview(output.reshape(rgb.shape), mask.reshape(rgb.shape[:2]))
