"""Local contrast reduction on the way from a developed negative to paper."""

from numbers import Real

import numpy as np
from scipy.ndimage import gaussian_filter


def apply_contrast_mask(log_exposure: np.ndarray, *, sigma_px: float, strength: float = 0.5,
                        max_stops: float = 1.0, start_percentile: float = 50) -> tuple[np.ndarray, np.ndarray]:
    """Return a new LOG_E_PRINT array and a 2-D map of light held back in stops.

    Work on the full H x W x 3 log10 paper exposure, before paper development.
    Blur a single proxy for the light through the negative (the mean of the
    three log exposures), with reflected edges. sigma_px is the Gaussian
    standard deviation in pixels at the current resolution.

    Above start_percentile of this blurred field (by default the median),
    hold back a fraction (strength, 0 to 1) of the excess in stops, capped at
    max_stops. Lower the percentile to reach more of the frame, particularly
    when a uniform high-exposure area occupies most of the print.

    This approximates a low-contrast positive mask, not a calibrated stock.
    The same transmission applies to all three layers, including any preflash
    already present at this tap. The developed and scanned RGB can change hue.
    Inspect strong edges for halos when increasing the strength or blur.
    """
    if np.ma.is_masked(log_exposure):
        raise ValueError("Expected a complete paper exposure without missing pixels")
    values = np.asarray(log_exposure)
    if (values.ndim != 3 or values.shape[2] != 3 or values.size == 0
            or not np.issubdtype(values.dtype, np.floating)
            or not np.isfinite(values).all() or values.min() < -10.0
            or values.max() > np.log10(np.finfo(np.float64).max)):
        raise ValueError("Expected H x W x 3 floating LOG_E_PRINT values for finite nonnegative doses")
    for value in (sigma_px, strength, max_stops, start_percentile):
        if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value):
            raise ValueError("Mask settings must be finite real numbers")
    if not 0 < sigma_px <= max(values.shape[:2]):
        raise ValueError("sigma_px must be positive and no larger than the longest image side")
    if not 0 <= strength <= 1 or max_stops <= 0:
        raise ValueError("Use strength between 0 and 1 and a positive max_stops")
    if not 0 <= start_percentile <= 100:
        raise ValueError("Use a start percentile between 0 and 100")
    if strength == 0:
        return values.copy(), np.zeros(values.shape[:2])

    proxy = values.mean(axis=2, dtype=np.float64)
    broad = gaussian_filter(proxy, sigma_px, mode="reflect")
    start = np.percentile(broad, start_percentile)
    stops = np.clip((broad - start) * (strength / np.log10(2)), 0, max_stops)
    transmission = np.exp2(-stops)

    # PrintingStage.expose stores log10(dose + 1e-10). Attenuate the dose
    # alone, preserving that floor and leaving unmasked pixels exactly intact.
    masked = np.empty_like(values)
    for layer in range(3):
        channel = values[..., layer].astype(np.float64, copy=False)
        floor_fraction = 10.0 ** (-10.0 - channel)
        ratio = transmission + (1 - transmission) * floor_fraction
        masked[..., layer] = np.maximum(channel + np.log10(ratio), -10.0)
    return masked, stops
