"""Selective Scan for positive scene-linear Rec.2020 camera images."""

import numpy as np
from skimage.transform import resize

from .color import GOLD, PORTRA, apply_decision, decide, make_meter, neutral_axis
from .reader import make_reader


def selective_scan(image, stock, *, baseline_ev=0.0, bias_ev=0.0, reader=make_reader):
    """Return metered and selective uint16 sRGB images plus the frame decision.

    Supply an H x W x 3 floating-point image. Optional baseline exposure and
    exposure bias are in stops. They inform the grade, without re-exposing
    the negative. The default reader needs no camera metadata.

    An optional reader(preview, stock) can freeze different scan settings.
    Its returned function must accept (..., 3) linear Rec.2020 samples and
    return two matching float sRGB arrays in [0, 1], automatic and fixed.
    """
    if stock not in (GOLD, PORTRA):
        raise ValueError(f"Unsupported film profile {stock!r}")
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[-1] != 3 or not image.size or image.dtype.kind != "f":
        raise ValueError("Expected a nonempty floating-point H x W x 3 image")
    image = image.astype(np.float32, copy=False)
    if not np.isfinite(image).all() or not np.isfinite([baseline_ev, bias_ev]).all():
        raise ValueError("Image and exposure inputs must be finite")

    preview = image
    scale = 1600 / max(image.shape[:2])
    if scale < 1:
        shape = tuple(max(1, int(n * scale)) for n in image.shape[:2])
        preview = resize(image, shape, order=1, anti_aliasing=True, preserve_range=True)
    sample = preview[::7, ::7]
    read = reader(preview, stock)
    meter = make_meter(sample, stock, baseline_ev, bias_ev)
    gray = 0.18 * np.exp2(np.linspace(-12, 6, 1153))
    wedge = np.repeat(gray[:, None], 3, axis=1)
    axis = neutral_axis(meter(*read(wedge)))
    decision = decide(sample, meter(*read(sample)), axis)

    # Keep the same levels, reference axis and decision across all tiles.
    metered = np.empty(image.shape, dtype=np.uint16)
    selected = np.empty_like(metered)
    for start in range(0, len(image), 128):
        rows = slice(start, start + 128)
        metered[rows] = meter(*read(image[rows]))
        selected[rows] = apply_decision(metered[rows], axis, decision)
    return metered, selected, decision
