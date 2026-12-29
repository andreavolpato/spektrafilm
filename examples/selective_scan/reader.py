"""A simple negative reader for the Selective Scan example."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import map_coordinates

from spektrafilm import init_params, simulate
from spektrafilm.model.develop import compute_density_spectral
from spektrafilm.model.illuminants import standard_illuminant
from spektrafilm.runtime.topology import Tap
from spektrafilm.utils.conversions import density_to_light


def _read_bands(cmy, film):
    """Optical density relative to the open beam, including the film base."""
    light = standard_illuminant("D50")
    # Illustrative detector responses on the profile's wavelength grid.
    bands = np.exp(-0.5 * ((film.wavelengths[:, None] - [650, 550, 450]) / 22)**2)
    bands /= light @ bands
    pixels = cmy.reshape(-1, 3)
    result = np.empty(pixels.shape, dtype=np.float32)
    # Only expand a few thousand pixels into full spectra at a time.
    for start in range(0, len(pixels), 8192):
        block = slice(start, start + 8192)
        spectral = compute_density_spectral(
            film.channel_density, pixels[None, block], film.base_density
        )
        # As in the runtime, missing spectral samples transmit no light.
        # The open beam above uses the full wavelength range.
        transmission = density_to_light(spectral[0], light) @ bands
        result[block] = -np.log10(transmission)
    return result.reshape(cmy.shape)


@lru_cache(maxsize=2)
def _density_grid(stock):
    """Sample the deterministic negative once per stock, in memory."""
    params = init_params(film_profile=stock)
    params.debug.lut_mode = True
    params.io.input_color_space = "ITU-R BT.2020"
    params.io.input_cctf_decoding = False
    params.io.scan_film = True
    params.settings.neutral_print_filters_from_database = False
    params.taps.collect = Tap.CMY_FILM
    axis = np.expm1(np.linspace(0, np.log1p(16 * 256), 65)) / 256
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1)
    cmy = simulate(grid.reshape(65, -1, 3), params)
    return _read_bands(cmy, params.film.data).reshape(grid.shape)


def _density(scene, grid):
    # Trilinear interpolation with finer sampling near black.
    coords = np.log1p(256 * scene.clip(0, 16)) * (64 / np.log1p(16 * 256))
    coords = np.moveaxis(coords, -1, 0)
    return np.stack([
        map_coordinates(channel, coords, order=1, mode="nearest")
        for channel in np.moveaxis(grid, -1, 0)
    ], axis=-1)


def make_reader(preview, stock):
    """Freeze automatic and fixed density windows for all samples of a frame."""
    grid = _density_grid(stock)
    gray = np.repeat((0.18 * np.exp2([-6, 4]))[:, None], 3, axis=1)
    fixed = _density(gray, grid)
    measured = np.percentile(_density(preview, grid), [0.5, 99.5], axis=(0, 1))
    # Anchor a quarter of the window to the stock. Fade to the fixed window
    # on flat frames so that a few codes of noise cannot fill the display.
    span = (measured[1] - measured[0]) / (fixed[1] - fixed[0])
    weight = 0.75 * np.clip(4 * span.min(), 0, 1)
    automatic = fixed + weight * (measured - fixed)

    def read(scene):
        density = _density(scene, grid)

        def positive(window):
            low, high = window
            # An explicit rendering choice. High negative density maps to a
            # bright display code. These three bands are not sRGB primaries.
            return ((density - low) / (high - low)).clip(0, 1).astype(np.float32)

        return positive(automatic), positive(fixed)

    return read
