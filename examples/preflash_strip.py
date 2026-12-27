"""Print a preflash test strip from one simulated negative.

Run python examples/preflash_strip.py strip.png for the bundled portrait.
For your own photograph use --linear-prophoto-tiff image.tif. Supply upright
float32 RGB in linear ProPhoto. Untagged files rely on your declaration.
Only the bundled portrait and runtime linear ProPhoto ICC profiles are accepted.

The multiplier scales light through the film base before the common print
exposure. Compare the bright bars with the change in the gray patch. This
simulation has no time calibration. It cannot establish detail recovery.
"""
import argparse
import warnings
from hashlib import sha256
from pathlib import Path

import numpy as np
import OpenImageIO as oiio
from PIL import Image, ImageCms, ImageDraw, ImageFont

from spektrafilm import init_params, simulate
from spektrafilm.runtime.topology import Tap
from spektrafilm.utils.autoexposure import measure_autoexposure_ev
from spektrafilm.utils.preview import resize_for_preview


PORTRAIT = Path(__file__).resolve().parents[1] / "img/test/portrait_leaves_32bit_linear_prophoto_rgb.tif"
LINEAR_PROPHOTO = {
    "41bb564ccb07e32e009d3210f10caf76d0ae2c413abc2e891c9667b842d1bbe3",  # Portrait
    "df7b2c677645f1ca5364b52e62f8db04ca61f80163792942f3e409a84a6b12ed",  # LargeRGB-elle-V2-g10
}
LEVELS = (0, 0.005, 0.010, 0.020, 0.040)
PATCH = 32


def read_photo(path):
    source = oiio.ImageInput.open(str(path))
    if not source:
        raise ValueError("Could not open the photograph")
    try:
        spec = source.spec()
        if (source.format_name() != "tiff" or spec.format != oiio.FLOAT
                or spec.get_int_attribute("oiio:BitsPerSample") != 32
                or spec.get_int_attribute("Orientation", 1) != 1
                or spec.get_int_attribute("tiff:PhotometricInterpretation") != 2
                or spec.depth != 1 or any(kind != oiio.FLOAT for kind in spec.channelformats)
                or tuple(spec.channelnames) != ("R", "G", "B")):
            raise ValueError("Use an upright float32 RGB TIFF")
        short, long = sorted((spec.width, spec.height))
        if short < 64 or long > 6 * short:
            raise ValueError("The shorter side must retain 64 pixels at preview size")
        profile = spec.getattribute("ICCProfile")
        if profile is None:
            warnings.warn("No embedded ICC profile. Assuming linear ProPhoto RGB.")
        elif sha256(bytes(profile)).hexdigest() not in LINEAR_PROPHOTO:
            raise ValueError("Unrecognized ICC profile for linear ProPhoto RGB")
        photo = source.read_image(format=oiio.FLOAT)
        if photo is None or not np.isfinite(photo).all():
            raise ValueError("Could not read finite RGB values")
        if source.seek_subimage(1, 0):
            raise ValueError("Use a single-image TIFF")
    finally:
        source.close()
    preview = resize_for_preview(photo, 384)
    if min(preview.shape[:2]) < 64 or not np.isfinite(preview).all():
        raise ValueError("Invalid preview after resizing")
    return preview


def add_controls(photo):
    """Meter the photograph without the controls. Add gray and bars three and four stops above gray."""
    try:
        with np.errstate(divide="raise", invalid="raise", over="raise"):
            ev = measure_autoexposure_ev(photo, "ProPhoto RGB", False)
            gain = np.exp2(ev)
            exposed = photo * gain
    except FloatingPointError as exc:
        raise ValueError("Cannot meter this photograph") from exc
    if not np.isfinite(ev) or not 0 < gain < np.inf or not np.isfinite(exposed).all():
        raise ValueError("Invalid metered exposure")
    width = photo.shape[1]
    target = np.full((2 * PATCH, width, 3), 0.18)
    target[:PATCH] *= np.where(np.arange(width)[:, None] // 8 % 2, 16, 8)
    return np.vstack((exposed, target))


def settings():
    params = init_params("kodak_portra_400", "kodak_portra_endura")
    params.io.input_color_space = "ProPhoto RGB"
    params.io.input_cctf_decoding = False
    params.io.output_color_space = "sRGB"
    params.io.output_cctf_encoding = True
    params.camera.auto_exposure = False
    params.enlarger.print_exposure = 1.0
    # Both exposures use the stock pair's neutral filtration (zero CC shifts).
    # Isolate tone response from grain, glare and spill between control patches.
    params.debug.deactivate_stochastic_effects = True
    params.debug.deactivate_spatial_effects = True
    return params


def print_strip(frame):
    params = settings()
    params.taps.collect = Tap.CMY_FILM
    negative = simulate(frame, params)
    negative.flags.writeable = False
    params.taps.collect = None
    params.taps.inject = Tap.CMY_FILM
    for level in LEVELS:
        params.enlarger.preflash_exposure = level
        yield level, simulate(negative, params)


def read_controls(rgb8):
    """Measure the displayed 8-bit sRGB codes, without a separate stretch per print."""
    luma = rgb8[-2 * PATCH:] @ np.array([0.2126, 0.7152, 0.0722])
    bright = np.arange(luma.shape[1]) // 8 % 2 == 1
    bars = luma[:PATCH]
    return bars[:, bright].mean() - bars[:, ~bright].mean(), luma[PATCH:].mean()


def detail_box(width, height, point):
    """Center a 2x view on a normalized location, clamped to the photograph."""
    if not all(0 <= v <= 1 for v in point):
        raise ValueError("Choose a detail point between 0 and 1 on both axes")
    w, h = width // 2, min(48, height)
    x = max(0, min(width - w, round(point[0] * width - w / 2)))
    y = max(0, min(height - h, round(point[1] * height - h / 2)))
    return x, y, x + w, y + h


def make_sheet(photo, point):
    h, w = photo.shape[:2]
    box = detail_box(w, h, point)
    frame = add_controls(photo)
    column = max(256, w)
    sheet = Image.new("RGB", (48 + len(LEVELS) * (column + 12), h + 408), "#f6f4ee")
    draw = ImageDraw.Draw(sheet)

    def label(x, y, text, size=16):
        draw.text((x, y), text, font=ImageFont.load_default(size), fill="#253838")

    label(30, 18, "Paper preflash   /   Portra 400 on Portra Endura", 28)
    label(30, 56, "One negative   /   print exposure 1.0   /   neutral filters   /   preflash multiplier")
    print("Multiplier  Bar gap    Gray    Gray change    (8-bit sRGB luma)")
    for i, (level, scan) in enumerate(print_strip(frame)):
        if not np.isfinite(scan).all():
            raise ValueError("Non-finite simulated print")
        rgb = np.rint(255 * np.clip(scan, 0, 1)).astype(np.uint8)
        gap, gray = read_controls(rgb)
        if i == 0:
            baseline = gray
        change = gray - baseline
        print(f"{level:8.3f}    {gap:7.1f}   {gray:5.1f}   {change:+6.1f}")
        x = 30 + i * (column + 12)
        left = x + (column - w) // 2
        label(x, 96, "0   Straight print" if not level else f"{level:.3f}", 20)
        image = Image.fromarray(rgb)
        sheet.paste(image.crop((0, 0, w, h)), (left, 128))
        detail = image.crop(box)
        sheet.paste(detail.resize((2 * detail.width, 2 * detail.height), Image.Resampling.NEAREST),
                    (left, h + 136))
        sheet.paste(image.crop((0, h, w, h + PATCH)), (left, h + 246))
        label(x, h + 283, f"Bright bar gap   {gap:.1f}")
        sheet.paste(image.crop((0, h + PATCH, w, h + 2 * PATCH)), (left, h + 311))
        label(x, h + 349, f"18% gray   {gray:.1f}   ({change:+.1f})")
    label(30, h + 381, f"Detail at 2x from preview pixel {box[0]}, {box[1]}   /   synthetic bars and gray below"
          "   /   8-bit sRGB luma   /   gray change from straight print", 14)
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New sRGB PNG")
    parser.add_argument("--linear-prophoto-tiff", type=Path, default=PORTRAIT,
                        help="Declare an upright float32 linear ProPhoto RGB TIFF")
    parser.add_argument("--point", nargs=2, type=float, default=(1, 0), metavar=("X", "Y"),
                        help="Detail center in the resized preview, from 0 to 1 from the top left")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("Choose a new .png file")
    try:
        sheet = make_sheet(read_photo(args.linear_prophoto_tiff), args.point)
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        with args.output.open("xb") as stream:
            sheet.save(stream, format="PNG", icc_profile=profile)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
