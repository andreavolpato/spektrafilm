r"""Compare yellow and magenta enlarger shifts on one developed negative.

From a checkout with spektrafilm installed, try the bundled portrait first:

    python examples/print_filter_grid.py proof.png
    python examples/print_filter_grid.py detail.png --photo scene.jpg \
        --yellow 10 --magenta -10 --step 5 --crop .2 .1 .6 .5

Start at the center. Read the preferred tile's signed Y and M numbers as
the GUI's Print Y and Print M filter shifts (CC from the neutral balance).
Use those as the next center with a smaller step. Recheck print exposure
after choosing filtration. Equal exposure settings do not ensure equal
brightness. These Portra 400 / Portra Endura previews disable print glare
and preflash. Each run develops a new negative, so grain can vary between sheets.
"""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
from colour.models import eotf_sRGB
from PIL import Image, ImageCms, ImageDraw, ImageFont, ImageOps

from spektrafilm import digest_params, init_params
from spektrafilm.runtime.pipeline import SimulationPipeline
from spektrafilm.runtime.topology import Tap
from spektrafilm.utils.io import load_image_oiio
from spektrafilm.utils.preview import resize_for_preview


def load_photo(path):
    """Decode to linear sRGB before auto-exposure scales the signal."""
    with Image.open(path, formats=("JPEG", "PNG")) as source:
        if source.mode != "RGB" or "transparency" in source.info:
            raise ValueError("Use an opaque RGB JPEG or PNG")
        photo = ImageOps.exif_transpose(source)
        profile = source.info.get("icc_profile")
        if profile:
            photo = ImageCms.profileToProfile(photo, BytesIO(profile), ImageCms.createProfile("sRGB"))
        photo.thumbnail((480, 480), Image.Resampling.LANCZOS)
        return eotf_sRGB(np.asarray(photo, dtype=np.float64) / 255)


def filter_grid(image, *, color_space="ProPhoto RGB", yellow=0, magenta=0, step=10):
    """Develop a linear RGB image once and print it nine ways with the same grain."""
    params = init_params()
    if max(yellow, magenta) + step > 200:
        raise ValueError("Choose smaller shifts to keep this filter comparison within 200 CC of neutral")
    params.io.input_color_space = color_space
    params.io.input_cctf_decoding = False
    params.io.output_color_space = "sRGB"
    params.io.output_cctf_encoding = True
    params.print_render.glare.active = False  # No new random glare between prints.
    params.enlarger.preflash_exposure = 0
    params = digest_params(params)
    base_y = params.enlarger.y_filter_neutral
    base_m = params.enlarger.m_filter_neutral
    if step <= 0 or min(base_y + yellow, base_m + magenta) < step:
        raise ValueError("Use a positive step that keeps every filter setting nonnegative")

    pipeline = SimulationPipeline(params)
    negative = pipeline.process(image, collect=Tap.CMY_FILM)
    prints = []
    for m in (magenta - step, magenta, magenta + step):
        for y in (yellow - step, yellow, yellow + step):
            # With preflash off, setting the filter to neutral + shift here
            # is equivalent to the GUI shift. Always start at the same base.
            pipeline.soft_update(y_filter_neutral=base_y + y, m_filter_neutral=base_m + m)
            pixels = pipeline.process(negative, inject=Tap.CMY_FILM)
            if not np.isfinite(pixels).all():
                raise ValueError(f"Non-finite print at Y {y:+d} M {m:+d}")
            prints.append((y, m, pixels))
    return prints


def check_crop(crop):
    left, top, right, bottom = crop
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("Crop must be left top right bottom, between 0 and 1")


def save_grid(prints, path, crop):
    """Crop after printing so the chosen region cannot change metering or blur."""
    left, top, right, bottom = crop
    height, width = prints[0][2].shape[:2]
    x0, y0 = int(left * width), int(top * height)
    x1, y1 = int(np.ceil(right * width)), int(np.ceil(bottom * height))
    tile_w, tile_h = max(x1 - x0, 170), y1 - y0
    gap, label_h, header_h = 12, 34, 36
    size = (3 * (tile_w + gap) + gap, header_h + 3 * (tile_h + label_h + gap) + gap)
    sheet = Image.new("RGB", size, "#282828")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=17)
    draw.text((gap, 24), "Portra 400  /  Portra Endura", fill="white", font=font, anchor="lm")
    draw.text((sheet.width - gap, 24), "Y and M filter shifts (CC)", fill="#dddddd", font=font, anchor="rm")
    for i, (y, m, pixels) in enumerate(prints):
        patch = pixels[y0:y1, x0:x1]
        tile = Image.fromarray(np.rint(np.clip(patch, 0, 1) * 255).astype(np.uint8))
        x = gap + (i % 3) * (tile_w + gap)
        tile_top = header_h + gap + (i // 3) * (tile_h + label_h + gap)
        sheet.paste(tile, (x + (tile_w - tile.width) // 2, tile_top))
        if i == 4:
            frame = (x - 3, tile_top - 3, x + tile_w + 2, tile_top + tile_h + label_h)
            draw.rectangle(frame, outline="#acacac")
        draw.text((x + tile_w // 2, tile_top + tile_h + label_h // 2), f"Y {y:+d}    M {m:+d}",
                  fill="white", font=font, anchor="mm")
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
    encoded = BytesIO()
    sheet.save(encoded, "PNG", icc_profile=profile.tobytes())
    with path.open("xb") as output:
        output.write(encoded.getbuffer())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="New PNG file")
    parser.add_argument("--photo", type=Path, help="RGB JPEG or PNG (untagged assumed sRGB)")
    parser.add_argument("--yellow", type=int, default=0, help="Center Y shift in CC")
    parser.add_argument("--magenta", type=int, default=0, help="Center M shift in CC")
    parser.add_argument("--step", type=int, default=10, help="Filter step in CC")
    parser.add_argument("--crop", nargs=4, type=float, default=(0, 0, 1, 1),
                        metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"), help="Detail box in fractions of the image")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".png" or args.output.exists():
        parser.error("Choose a new .png file")
    try:
        check_crop(args.crop)
        if args.photo:
            image = load_photo(args.photo)
        else:
            portrait = Path(__file__).resolve().parents[1] / "img/test/portrait_leaves_32bit_linear_prophoto_rgb.tif"
            image = resize_for_preview(load_image_oiio(str(portrait)), 480)
        prints = filter_grid(image, color_space="sRGB" if args.photo else "ProPhoto RGB",
                             yellow=args.yellow, magenta=args.magenta, step=args.step)
        save_grid(prints, args.output, args.crop)
    except (ValueError, OSError, ImageCms.PyCMSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
