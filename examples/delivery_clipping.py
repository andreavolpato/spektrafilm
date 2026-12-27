"""Find where an integer export would clip a floating-point RGB scan.

From the repository root, try the bundled linear ProPhoto photograph::

    python examples/delivery_clipping.py img/test/portrait_leaves_32bit_linear_prophoto_rgb.tif \
        --source "ProPhoto RGB" linear --target sRGB encoded --map check.png --point 405 636

Compare different targets on the same scan. Supply the actual source space
and transfer function. File tags, ICC profiles and display transforms are
not used. The check uses the supplied pixels, including float64 precision.
The GUI stores its own completed scan as float32.

The limits are [0, 1] before integer quantization (JPEG, PNG, 8/16-bit TIFF).
Float TIFF and EXR skip that clipping step. One high channel need not mean
a white highlight. This cannot diagnose sensor clipping or printer gamut.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import colour
import numpy as np
import OpenImageIO as oiio
from PIL import Image


ROWS = 128


def _resolve(setting, transfer):
    if (not isinstance(setting, (tuple, list)) or len(setting) != 2
            or not all(isinstance(item, str) for item in setting)
            or setting[0] not in colour.RGB_COLOURSPACES or setting[1] not in ("linear", "encoded")):
        raise ValueError(f"Expected an RGB space and 'linear' or 'encoded', got {setting!r}")
    space = colour.RGB_COLOURSPACES[setting[0]]
    encoded = setting[1] == "encoded"
    if encoded and getattr(space, transfer) is None:
        raise ValueError(f"{space.name} has no {transfer} in colour-science")
    return space, encoded


def _converted_rows(rgb, source, target):
    if (not isinstance(rgb, np.ndarray) or np.ma.isMaskedArray(rgb)
            or rgb.dtype.kind != "f" or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size):
        raise ValueError("Expected an unmasked, nonempty H x W x 3 floating RGB array")
    src, decode = _resolve(source, "cctf_decoding")
    dst, encode = _resolve(target, "cctf_encoding")
    for start in range(0, len(rgb), ROWS):
        values = rgb[start:start + ROWS]
        if not np.isfinite(values).all():
            raise ValueError("Non-finite source pixels")
        # Half cannot represent the TIFF16 multiplier 65535. Keep double precision.
        if values.dtype.itemsize < 4:
            values = values.astype(np.float32)
        # Aliases like sRGB and srgb must not trigger a matrix round trip at 0 or 1.
        if src is not dst or decode != encode:
            values = colour.RGB_to_RGB(values, src, dst, apply_cctf_decoding=decode,
                                       apply_cctf_encoding=encode)
            if not np.isfinite(values).all():
                raise ValueError("Non-finite target pixels")
        yield start, values


def _paint(image, values, low, high):
    gray = np.clip(values, 0, 1).mean(axis=-1)
    image[:] = (gray * 255).astype(np.uint8)[..., None]
    image[low] = (0, 160, 255)
    image[high] = (255, 70, 0)
    image[low & high] = (255, 0, 220)


@dataclass(frozen=True)
class RangeCheck:
    values: np.ndarray
    below: np.ndarray
    above: np.ndarray

    def warning_map(self) -> np.ndarray:
        """Mark affected pixels over a grayscale guide made from target codes."""
        image = np.empty(self.values.shape, dtype=np.uint8)
        for start in range(0, len(image), ROWS):
            rows = slice(start, start + ROWS)
            _paint(image[rows], self.values[rows], self.below[rows].any(-1), self.above[rows].any(-1))
        return image


def check_delivery(rgb, *, source, target) -> RangeCheck:
    """Return target samples and per-channel masks for finite H x W x 3 float RGB.

    Pass pairs like ("ProPhoto RGB", "linear") and ("sRGB", "encoded").
    This array API retains the full result. The CLI only keeps one target band.
    """
    for start, band in _converted_rows(rgb, source, target):
        if start == 0:
            values = np.empty(rgb.shape, dtype=band.dtype)
        values[start:start + len(band)] = band
    return RangeCheck(values, values < 0, values > 1)


def load_scan(path: Path) -> np.ndarray:
    """Read one upright floating RGB image, without normalizing integer files."""
    reader = oiio.ImageInput.open(str(path))
    if not reader:
        raise OSError(f"Could not open {path}")
    try:
        spec = reader.spec()
        if (spec.format.basetype not in (oiio.FLOAT, oiio.HALF, oiio.DOUBLE)
                or tuple(spec.channelnames) != ("R", "G", "B") or spec.depth != 1
                or any(fmt != spec.format for fmt in spec.channelformats)
                or spec.get_int_attribute("Orientation", 1) != 1):
            raise ValueError("Supply an upright floating-point RGB scan, e.g. a float TIFF or EXR")
        data = reader.read_image(format=spec.format)
        if data is None:
            raise OSError(f"Could not read {path}")
        if reader.seek_subimage(1, 0):
            raise ValueError("Supply a single image")
        return data
    finally:
        reader.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scan", type=Path)
    for name in ("source", "target"):
        parser.add_argument("--" + name, nargs=2, required=True, metavar=("SPACE", "ENCODING"),
                            help='RGB space and transfer, e.g. "ProPhoto RGB" linear or sRGB encoded')
    parser.add_argument("--map", type=Path, help="New PNG warning map")
    parser.add_argument("--point", type=int, nargs=2, metavar=("X", "Y"),
                        help="Inspect a pixel, counting from zero at the top left")
    args = parser.parse_args(argv)
    if args.map and args.map.suffix.lower() != ".png":
        parser.error("Use a .png file for the warning map")
    try:
        if args.map and args.map.exists():
            parser.error("Choose a new PNG path for the warning map")
        rgb = load_scan(args.scan)
        height, width = rgb.shape[:2]
        if args.point:
            x, y = args.point
            if not (0 <= x < width and 0 <= y < height):
                parser.error(f"Point outside {width} x {height} image")

        image = np.empty(rgb.shape, dtype=np.uint8) if args.map else None
        channels = np.zeros((2, 3), dtype=np.int64)
        counts = np.zeros(3, dtype=np.int64)
        extremes = [None, None]
        for start, values in _converted_rows(rgb, args.source, args.target):
            below, above = values < 0, values > 1
            low, high = below.any(-1), above.any(-1)
            counts += (low.sum(), high.sum(), (low & high).sum())
            for i, (mask, locate) in enumerate(((below, np.argmin), (above, np.argmax))):
                channels[i] += mask.sum(axis=(0, 1))
                if mask.any():
                    row, col, channel = np.unravel_index(locate(values), values.shape)
                    value = values[row, col, channel]
                    old = extremes[i]
                    if old is None or (value > old[0] if i else value < old[0]):
                        extremes[i] = value, col, start + row, channel
            if image is not None:
                _paint(image[start:start + len(values)], values, low, high)
            if args.point and start <= y < start + len(values):
                point = values[y - start, x].tolist()

        print(f"{width} x {height}   {' '.join(args.source)} -> {' '.join(args.target)}")
        lo, hi, both = counts
        for label, count in (("Below 0", lo), ("Above 1", hi), ("Both", both), ("Outside [0, 1]", lo + hi - both)):
            print(f"{label:15} {count:9d} pixels   {count / (height * width):.4%}")
        for label, totals, extreme in zip(("Below 0", "Above 1"), channels, extremes):
            print(label, "by channel (R G B)", *totals)
            if extreme is not None:
                value, col, row, channel = extreme
                print(f"    Furthest outside: {'RGB'[channel]} = {value!s} at ({col}, {row})")
        if args.point:
            print(f"({x}, {y}) source {rgb[y, x].tolist()} -> target {point}")
        if image is not None:
            png = BytesIO()
            Image.fromarray(image).save(png, format="PNG")
            with args.map.open("xb") as stream:
                stream.write(png.getbuffer())
            print("Blue = below, orange = above, magenta = both")
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
