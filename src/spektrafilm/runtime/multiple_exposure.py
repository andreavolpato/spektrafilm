"""Expose the same piece of film to several registered RGB images."""

from __future__ import annotations

from collections.abc import Iterable
from math import exp2, isfinite
from numbers import Real

import numpy as np

from spektrafilm.runtime.params_builder import clone_runtime_params, digest_params
from spektrafilm.runtime.params_schema import RuntimePhotoParams
from spektrafilm.runtime.pipeline import SimulationPipeline
from spektrafilm.runtime.topology import Tap


# FilmingStage.expose adds this before log10. It represents no incident light.
_LOG_GUARD = 1e-10


def _scale(ev: float) -> float:
    if not isinstance(ev, Real) or isinstance(ev, bool):
        raise ValueError("Each exposure offset must be a real number of stops")
    try:
        factor = exp2(ev)
    except OverflowError as exc:
        raise ValueError("Exposure offset out of range") from exc
    if not isfinite(factor) or factor == 0:
        raise ValueError("Exposure offset out of range")
    return factor


def simulate_multiple_exposure(
    images: Iterable[np.ndarray],
    params: RuntimePhotoParams,
    *,
    offsets_ev: Iterable[float] | None = None,
) -> np.ndarray:
    """Add film exposures, then develop, print and scan the combined frame once.

    Supply aligned floating-point H x W x 3 images of the same size in the
    configured input color space and encoding. Auto exposure meters each
    frame independently when enabled. Disable it to preserve relative light levels.

    One optional offset per image scales its contribution *after* the camera
    effects. A stop doubles the light. With no offsets the exposures add at
    full strength. For example, to give each of two frames half weight::

        params.camera.auto_exposure = False
        result = simulate_multiple_exposure(
            [portrait, trees], params, offsets_ev=[-1, -1]
        )

    Output follows params.taps.collect, from LOG_E_FILM onwards. This is an
    additive approximation without reciprocity failure or latent image decay.
    """
    if params.taps.inject not in (None, Tap.RGB_IN):
        raise ValueError("Multiple exposure starts with RGB inputs")
    if params.taps.collect in (Tap.RGB_IN, Tap.RGB_PRE):
        raise ValueError("Collect the combined frame at LOG_E_FILM or later")

    pipeline = SimulationPipeline(digest_params(clone_runtime_params(params)))
    offsets = iter(offsets_ev) if offsets_ev is not None else None
    missing = object()
    total = None
    index = 0
    # Iterate directly so a generator can release large images between shots.
    for image in images:
        index += 1
        ev = next(offsets, missing) if offsets is not None else 0.0
        if ev is missing:
            raise ValueError(f"Missing exposure offset for frame {index}")
        scale = _scale(ev)
        if np.ma.is_masked(image):
            raise ValueError(f"Resolve masked pixels in frame {index} before exposing it")
        image = np.asarray(image)
        if (image.ndim != 3 or image.shape[2] != 3 or not image.size
                or image.dtype.kind != "f" or not np.isfinite(image).all()):
            raise ValueError(f"Expected a finite floating-point RGB image for frame {index}")
        if total is None:
            shape = image.shape
        elif image.shape != shape:
            raise ValueError("All exposures must have the same input dimensions")

        # The tap produces a fresh array. Accumulate in place, then release
        # this frame before asking for the next one or developing the film.
        light = pipeline.process(image, collect=Tap.LOG_E_FILM)
        try:
            with np.errstate(over="raise", invalid="raise"):
                np.power(10.0, light, out=light)
                light -= _LOG_GUARD
                np.maximum(light, 0.0, out=light)
                light *= scale
                if total is None:
                    total = light
                else:
                    total += light
        except FloatingPointError as exc:
            raise ValueError(f"Exposure out of range at frame {index}") from exc
        del light, image

    if total is None:
        raise ValueError("Supply at least one exposure")
    if offsets is not None and next(offsets, missing) is not missing:
        raise ValueError("More exposure offsets than images")
    if not np.isfinite(total).all():
        raise ValueError("Non-finite film exposure")
    total += _LOG_GUARD
    np.log10(total, out=total)
    if pipeline.taps.collect == Tap.LOG_E_FILM:
        return total
    return pipeline.process(total, inject=Tap.LOG_E_FILM)
