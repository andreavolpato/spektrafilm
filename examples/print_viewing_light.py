"""Inspect the same simulated paper print under four viewing lights.

    python examples/print_viewing_light.py
    python examples/print_viewing_light.py --srgb portrait.jpg --point .58 .42
    python examples/print_viewing_light.py --point .64 .66 --save cheek.png

Click in any view to move all four samples. Each swatch shows the mean of the
displayed 8-bit sRGB codes. The number beside it is the mean per-pixel CIEDE2000
difference from the D50 rendering, calculated on those codes. Sampling uses
an 11 x 11 neighbourhood, truncated at image edges. Coordinates are zero-based
on the resized print. Use a prepared, correctly oriented sRGB image for --srgb.

The scanner normalizes the illuminant and adapts its white before rendering.
This illustrates changes in dye appearance after adaptation. It does not model
room brightness, fluorescent paper brighteners or monitor calibration.
As in the normal scan, wavelengths missing dye data contribute no light.
"""

import argparse
from copy import deepcopy
from pathlib import Path

import colour
import numpy as np
from matplotlib import patheffects
from matplotlib.patches import Rectangle
from PIL import ImageCms

from spektrafilm import digest_params, init_params
from spektrafilm.runtime.pipeline import SimulationPipeline
from spektrafilm.runtime.topology import Tap
from spektrafilm.utils.io import load_image_oiio
from spektrafilm.utils.preview import resize_for_preview


LIGHTS = {"D50": "Reference", "D65": "Daylight", "A": "Tungsten", "FL11": "Fluorescent"}


def print_settings(*, srgb=False):
    p = init_params()
    p.io.input_color_space = "sRGB" if srgb else "ProPhoto RGB"
    p.io.input_cctf_decoding = False
    p.io.output_color_space = "sRGB"
    p.io.output_cctf_encoding = True
    p.io.scan_film = False
    p.debug.deactivate_stochastic_effects = True  # Includes print glare.
    p.settings.use_scanner_lut = False
    p.scanner.unsharp_mask = (0, 0)
    p.scanner.lens_blur = 0
    p.scanner.white_correction = p.scanner.black_correction = False
    return digest_params(p)


def scan_print(density, params, light):
    # The scanner binds the illuminant at construction. A shallow runtime
    # snapshot shares the paper profile, so give each view its own copy.
    p = deepcopy(params)
    p.print.info.viewing_illuminant = light
    return SimulationPipeline(p).process(density, inject=Tap.CMY_PRINT)


def view_print(image, *, srgb=False):
    """Use the bundled image's linear ProPhoto space or an encoded sRGB photo."""
    if image.ndim != 3 or image.shape[2] != 3 or not image.size or not np.isfinite(image).all():
        raise ValueError("Expected a finite RGB photograph with three channels")
    if min(image.shape[:2]) * 420 < max(image.shape[:2]):
        raise ValueError("Photo is too narrow for the preview")
    if image.dtype.kind != "f" or (srgb and (image.min() < 0 or image.max() > 1)):
        raise ValueError("Use floating-point RGB values, with sRGB scaled to [0, 1]")
    p = print_settings(srgb=srgb)
    if srgb:
        # Apply resizing and the camera's auto-exposure multiplier in linear light.
        image = colour.models.eotf_sRGB(image)
    preview = resize_for_preview(image, 420)
    density = SimulationPipeline(p).process(preview, collect=Tap.CMY_PRINT)
    views = {}
    for name in LIGHTS:
        rgb = scan_print(density, p, name)
        if not np.isfinite(rgb).all():
            raise ValueError(f"Non-finite scan under {name}")
        views[name] = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    return views


def draw_sheet(fig, views, point):
    h, w = views["D50"].shape[:2]
    height = min(5.5, max(1.38, 2.82 * h / w))
    fig.set_size_inches(12, height + 2.1)
    fig.set_facecolor("#f5f4ef")
    photos, chips = fig.subplots(2, 4, height_ratios=[height, .35])
    fig.subplots_adjust(left=.025, right=.975, top=1 - .88 / (height + 2.1),
                        bottom=.69 / (height + 2.1), wspace=.028, hspace=.04)
    fig.text(.025, .94, "Portra Endura under four lights", fontsize=14, weight="bold", va="center")
    position = fig.text(.975, .94, "", ha="right", va="center", fontsize=10)
    fig.text(.025, .025, "Mean sRGB codes  /  mean pixel ΔE00 from D50 after adaptation", fontsize=9)
    for ax, chip, name in zip(photos, chips, LIGHTS):
        ax.imshow(views[name], origin="upper", interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(f"{name}   {LIGHTS[name]}", loc="left", fontsize=10)
        box = Rectangle((0, 0), 1, 1, fill=False, edgecolor="white", linewidth=1)
        box.set_path_effects([patheffects.withStroke(linewidth=3, foreground="black")])
        ax.add_patch(box)
        chip.set(xticks=[], yticks=[])
        chip.spines[:].set_visible(False)

    def select(x, y):
        x0, x1 = max(0, x - 5), min(w, x + 6)
        y0, y1 = max(0, y - 5), min(h, y + 6)
        position.set_text(f"({x}, {y})   /   {x1-x0} × {y1-y0} px")
        for ax, chip, name in zip(photos, chips, LIGHTS):
            ax.patches[0].set_bounds(x0 - .5, y0 - .5, x1 - x0, y1 - y0)
            patch = views[name][y0:y1, x0:x1]
            lab = colour.XYZ_to_Lab(colour.sRGB_to_XYZ(patch / 255))
            if name == "D50":
                reference = lab
            delta = colour.delta_E(reference, lab, method="CIE 2000").mean()
            rgb = patch.mean(axis=(0, 1))
            chip.set_facecolor(rgb / 255)
            codes = "  ".join(f"{v:.0f}" for v in rgb)
            chip.set_xlabel(f"{codes}  /  {delta:.2f}", fontsize=9)
        fig.canvas.draw_idle()

    def click(event):
        if event.button != 1 or event.inaxes not in photos or event.inaxes.get_navigate_mode():
            return
        x, y = event.xdata, event.ydata
        if x is not None and y is not None and -.5 <= x < w - .5 and -.5 <= y < h - .5:
            select(int(x + .5), int(y + .5))

    fig.canvas.mpl_connect("button_press_event", click)
    select(round(point[0] * (w - 1)), round(point[1] * (h - 1)))


def main():
    from matplotlib import pyplot as plt

    parser = argparse.ArgumentParser(description="Compare one Portra Endura print under four lights.")
    parser.add_argument("--srgb", type=Path, help="oriented, three-channel sRGB photo (no ICC conversion)")
    parser.add_argument("--point", type=float, nargs=2, default=(.5, .5), metavar=("X", "Y"),
                        help="initial position from the top left, as fractions from 0 to 1")
    parser.add_argument("--save", type=Path, help="write a new PNG instead of opening the interactive view")
    args = parser.parse_args()
    if not all(0 <= v <= 1 for v in args.point):
        parser.error("Point coordinates must be between 0 and 1")
    if args.save and (args.save.suffix.lower() != ".png" or args.save.exists()):
        parser.error("Choose a new PNG path")
    sample = Path(__file__).resolve().parents[1] / "img/test/portrait_leaves_32bit_linear_prophoto_rgb.tif"
    try:
        views = view_print(load_image_oiio(str(args.srgb or sample)), srgb=args.srgb is not None)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    with plt.style.context("default"):
        fig = plt.figure()
        draw_sheet(fig, views, args.point)
        if args.save:
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
            with args.save.open("xb") as output:
                fig.savefig(output, format="png", dpi=125, pil_kwargs={"icc_profile": profile.tobytes()})
        else:
            fig.text(.975, .025, "Click any view to sample", ha="right", fontsize=9)
            plt.show()


if __name__ == "__main__":
    main()
