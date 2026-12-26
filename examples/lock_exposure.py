"""Meter one frame, then make 8-bit sRGB PNG proofs of a series in the same light.

Prepare scene-linear ProPhoto RGB TIFFs with consistent white balance and
development. Supply upright RGB pixels (8/16-bit unsigned or half/float).
This example does no colour conversion. It accepts untagged inputs on that
assumption. For tagged files the profile description must read Linear
ProPhoto RGB. This is a name check, not ICC validation. After installation,
run these commands from the repository root.

    python examples/lock_exposure.py --out prints --reference img/test/portrait_leaves_32bit_linear_prophoto_rgb.tif --box 405 636 453 669
    python examples/lock_exposure.py --out series --reference card.tif --box 80 60 180 160 --offset 0.5 frame1.tif frame2.tif
    python examples/lock_exposure.py --out more --ev 1.25 frame3.tif

Replace 1.25 with the EV printed by the first run to reuse its gain.
A lock preserves relative input exposures, including deliberate changes.
Grain and glare can still vary between prints.
"""

import argparse
import math
from contextlib import closing
from pathlib import Path

import colour
import numpy as np
import OpenImageIO as oiio
from PIL import Image, ImageCms

from spektrafilm import Simulator, digest_params, init_params


def read_frame(path):
    if path.suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError(f"Expected a linear ProPhoto RGB TIFF: {path}")
    reader = oiio.ImageInput.open(str(path))
    if reader is None:
        raise ValueError(f"Cannot open TIFF: {path}")
    with closing(reader):
        spec = reader.spec()
        if reader.format_name() != "tiff" or tuple(spec.channelnames) != ("R", "G", "B"):
            raise ValueError(f"Expected an RGB TIFF: {path}")
        if spec.get_int_attribute("Orientation", 1) != 1:
            raise ValueError(f"Export upright pixels before selecting a patch: {path}")
        if spec.format.basetype not in (oiio.UINT8, oiio.UINT16, oiio.HALF, oiio.FLOAT):
            raise ValueError(f"Unsupported TIFF sample type {spec.format}: {path}")
        if spec.getattribute("ICCProfile") is not None:
            description = spec.get_string_attribute("ICCProfile:profile_description").lower()
            if "".join(description.split()) != "linearprophotorgb":
                raise ValueError(f"Expected a Linear ProPhoto RGB profile: {path}")
        image = reader.read_image(oiio.FLOAT)
    if image is None or image.ndim != 3 or not np.isfinite(image).all():
        raise ValueError(f"Cannot read finite RGB pixels: {path}")
    return image


def meter_ev(image, box, offset=0.0):
    """Place the reference patch at the camera meter's middle gray plus offset."""
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= image.shape[1] and 0 <= y0 < y1 <= image.shape[0]):
        raise ValueError("The box must have positive area and fit inside the reference.")
    patch = image[y0:y1, x0:x1]
    y = np.median(colour.RGB_to_XYZ(patch, "ProPhoto RGB")[..., 1])
    if not math.isfinite(y) or y <= 0:
        raise ValueError("The reference patch needs positive finite median luminance.")
    # Same 0.184 target as measure_autoexposure_ev(method="median").
    return math.log2(0.184) - math.log2(y) + offset


def save_proof(path, rgb):
    """Create an 8-bit sRGB proof without replacing any existing file."""
    if not np.isfinite(rgb).all():
        raise ValueError(f"Non-finite print: {path}")
    pixels = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
    with path.open("xb") as stream:
        Image.fromarray(pixels).save(stream, format="PNG", icc_profile=profile.tobytes())


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--reference", type=Path, help="Linear ProPhoto RGB TIFF to meter.")
    source.add_argument("--ev", type=float, help="Reuse an exposure in stops, without metering.")
    parser.add_argument("--box", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                        help="Pixel edges from top left, excluding X1 and Y1.")
    parser.add_argument("--offset", type=float, help="Stops above metered gray (default 0).")
    parser.add_argument("--out", type=Path, required=True, help="Directory for 8-bit sRGB PNG proofs.")
    parser.add_argument("frames", nargs="*", type=Path, help="TIFFs to print (default: reference alone).")
    args = parser.parse_args(argv)
    if args.reference and not args.box:
        parser.error("--reference requires --box")
    if args.ev is not None and (args.box or args.offset is not None or not args.frames):
        parser.error("--ev requires frames and cannot be combined with --box or --offset")

    frames = args.frames or [args.reference]
    outputs = [args.out / f"{i:03d}_{p.stem}.png" for i, p in enumerate(frames, 1)]
    for path in outputs:
        if path.exists() or path.is_symlink():
            parser.error(f"Refusing to overwrite {path}")

    try:
        ev = args.ev
        if args.reference:
            ev = meter_ev(read_frame(args.reference), args.box, args.offset or 0.0)
        with np.errstate(over="ignore", under="ignore"):
            gain = np.exp2(ev)
            if not 0 < np.float32(gain) < np.inf:
                raise ValueError("EV must yield a positive finite gain.")
        print(f"Reuse with --ev={ev:.17g}")

        params = init_params(film_profile="kodak_portra_400", print_profile="kodak_portra_endura")
        params.io.input_color_space = "ProPhoto RGB"
        params.io.input_cctf_decoding = False
        params.io.output_color_space = "sRGB"
        params.io.output_cctf_encoding = True
        # Scale the linear source as the meter would. Changing camera exposure
        # compensation instead can also change the enlarger's print balance.
        params.camera.auto_exposure = False
        simulator = Simulator(digest_params(params))
        for frame, output in zip(frames, outputs):
            image = read_frame(frame) * gain
            if not np.isfinite(image).all() or np.max(np.abs(image)) > np.finfo(np.float32).max:
                raise ValueError(f"Exposure is too large for {frame}")
            args.out.mkdir(parents=True, exist_ok=True)
            save_proof(output, simulator.process(image))
            print(output)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
