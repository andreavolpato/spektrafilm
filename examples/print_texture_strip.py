"""Compare two details from one simulated print scan at three print sizes.

    python examples/print_texture_strip.py proof.png
    python examples/print_texture_strip.py other.png --a 0.42 0.35 --b 0.58 0.72

For this portrait try X from 0.30 to 0.70 and Y from 0.20 to 0.80.
Print the whole sheet at 6 by 4 inches with fitting, borderless expansion and
automatic sharpening off. Measure the check line, then compare each row at
your usual viewing distance. The column sizes refer to the full image.

Each run draws grain once. All six squares include scene detail, simulated
grain and the effects of resampling to 300 ppi. The 1000 px scan needs
interpolation above 3.33 inches. This is a visual proof for this print path,
not a grain measurement or a prediction of paper texture.
"""

import argparse
from pathlib import Path

import colour
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageFont

from spektrafilm import init_params, simulate
from spektrafilm.utils.io import load_image_oiio


SOURCE = Path(__file__).resolve().parents[1] / "img/test/portrait_leaves_32bit_linear_prophoto_rgb.tif"
PPI = 300
TILE = 360  # 1.2 inches
LONG_EDGES = (3, 6, 9)
POINTS = ((0.51, 0.24), (0.625, 0.65))


def sample_box(size, inches, point):
    """Map an integer square on the full print grid back to the source raster."""
    scale = inches * PPI / max(size)
    width, height = (round(n * scale) for n in size)
    if not all(0 <= coordinate <= 1 for coordinate in point):
        raise ValueError("Choose fractional coordinates from 0 to 1 for each detail.")
    x = round(point[0] * width - TILE / 2)
    y = round(point[1] * height - TILE / 2)
    if x < 0 or y < 0 or x + TILE > width or y + TILE > height:
        raise ValueError("Move the detail farther from the edge so a 1.2-inch square fits.")
    sx, sy = size[0] / width, size[1] / height
    return x * sx, y * sy, (x + TILE) * sx, (y + TILE) * sy


def resize_rgb(channels, size, box=None):
    """Resample in linear light with filter support beyond the selected box."""
    planes = [c.resize(size, Image.Resampling.LANCZOS, box=box) for c in channels]
    linear = np.stack(planes, axis=-1)
    encoded = colour.models.eotf_inverse_sRGB(np.clip(linear, 0, 1))
    return Image.fromarray(np.rint(encoded * 255).astype(np.uint8))


def make_sheet(scan, points):
    """Lay out a single linear-sRGB scan on a 6 × 4 inch sheet."""
    if scan.ndim != 3 or scan.shape[2] != 3 or not scan.size or not np.isfinite(scan).all():
        raise ValueError("Expected a nonempty, finite RGB scan.")
    channels = [Image.fromarray(c) for c in np.moveaxis(np.asarray(scan, dtype=np.float32), 2, 0)]
    size = channels[0].size
    sheet = Image.new("RGB", (PPI * 6, PPI * 4), "white")
    pen = ImageDraw.Draw(sheet)
    ink, grey = "#152128", "#42515a"
    regular = font_manager.findfont("DejaVu Sans")
    bold = font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight="bold"))

    def text(x, y, value, px, *, strong=False, color=ink):
        font = ImageFont.truetype(bold if strong else regular, px)
        pen.text((x, y), value, fill=color, font=font, anchor="lt")

    text(86, 79, "Print texture", 43, strong=True)
    text(86, 152, "One scan", 29)
    text(86, 187, "Portra 400 / Endura", 23, color=grey)
    thumb = resize_rgb(channels, (348, round(348 * size[1] / size[0])))
    sheet.paste(thumb, (86, 216))
    sides = (-1, 1) if points[0][0] <= points[1][0] else (1, -1)
    for i, ((u, v), side) in enumerate(zip(points, sides)):
        cx, cy = 86 + round(thumb.width * u), 216 + round(thumb.height * v)
        pen.ellipse((cx-12, cy-12, cx+12, cy+12), outline="black", width=5)
        pen.ellipse((cx-10, cy-10, cx+10, cy+10), outline="white", width=3)
        pen.line((cx + 12 * side, cy, cx + 33 * side, cy), fill="white", width=3)
        tag = cx + 50 * side
        pen.ellipse((tag-17, cy-17, tag+17, cy+17), fill="white")
        text(tag - 9, cy - 8, "AB"[i], 22, strong=True)
        label = ("Leaf edge", "Eye and cheek")[i] if (u, v) == POINTS[i] else f"{u:.1%}, {v:.1%}"
        text(86, 780 + 45 * i, f"{'AB'[i]}    {label}", 27, strong=True)
    text(86, 892, "Each square prints at", 24, color=grey)
    text(86, 928, "1.2 in / 30.48 mm.", 24, color=grey)

    for left, inches in zip((490, 922, 1354), LONG_EDGES):
        text(left, 81, f"{inches} in", 39, strong=True)
        label = "Long edge · enlarged" if max(size) < PPI * inches else "Image long edge"
        text(left, 138, label, 24, color=grey)
        text(left, 178, f"{max(size) / inches:.0f} source ppi", 25, strong=True)
        for top, point in zip((216, 606), points):
            box = sample_box(size, inches, point)
            sheet.paste(resize_rgb(channels, (TILE, TILE), box), (left, top))

    pen.line((86, 1002, 1714, 1002), fill="#b7bcbe", width=2)
    pen.line((90, 1066, 90 + 2 * PPI, 1066), fill=ink, width=3)
    for x in (90, 90 + PPI, 90 + 2 * PPI):
        pen.line((x, 1050, x, 1082), fill=ink, width=3)
    text(220, 1098, "Check 2 in / 50.8 mm", 24, strong=True)
    text(770, 1044, "Print at 6 × 4 in. Disable fit and borderless expansion.", 28, strong=True)
    text(770, 1094, "View at your usual distance. Screen zoom does not set print size.", 25, color=grey)
    return sheet


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="new PNG file")
    for row, default in zip("ab", POINTS):
        parser.add_argument(f"--{row}", type=float, nargs=2, default=default, metavar=("X", "Y"),
                            help=f"row {row.upper()} center as fractions from top left (default {default})")
    args = parser.parse_args(argv)
    if (args.output.suffix.lower() != ".png" or not args.output.parent.is_dir()
            or args.output.exists() or args.output.is_symlink()):
        parser.error("Choose a new .png file.")
    points = (args.a, args.b)
    source = load_image_oiio(str(SOURCE))
    try:
        size = source.shape[1::-1]
        boxes = [[sample_box(size, n, point) for n in LONG_EDGES] for point in points]
        if boxes[0] == boxes[1]:
            raise ValueError("Choose two distinct details. Both points select the same squares.")
    except ValueError as exc:
        parser.error(str(exc))

    params = init_params(film_profile="kodak_portra_400", print_profile="kodak_portra_endura")
    params.io.input_color_space, params.io.input_cctf_decoding = "ProPhoto RGB", False
    params.io.output_color_space, params.io.output_cctf_encoding = "sRGB", False
    params.io.scan_film = False
    params.settings.preview_mode = False
    params.film_render.grain.active = True
    scan = simulate(source, params)
    sheet = make_sheet(scan, points)
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
    try:
        with args.output.open("xb") as file:
            sheet.save(file, format="PNG", dpi=(PPI, PPI), icc_profile=profile.tobytes())
    except OSError as exc:
        parser.error(str(exc))
    print(f"Print {args.output} at 6 x 4 inches and check that the line measures 2 inches.")


if __name__ == "__main__":
    main()
