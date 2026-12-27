"""Develop once, then reprint a Portra 400 proof without the source photograph.

    python examples/saved_negative.py develop portrait.npz --ev 1
    python examples/saved_negative.py print portrait.npz endura.png
    python examples/saved_negative.py print portrait.npz fuji.png --paper fuji --yellow 4 --magenta -2 --exposure 1.1

For your own photograph, add --photo scene.tif to develop. Supply one upright
float32 linear ProPhoto RGB TIFF. Untagged input relies on your declaration.
The two accepted ICC profiles are the bundled portrait's and LargeRGB-elle-V2-g10.

Keep the source. These are 35 mm proofs up to 1000 pixels on the long edge,
with automatic metering, camera compensation in stops, and film grain. Use
your own NPZs in the same checkout and environment. The checksum detects
accidental edits. It does not freeze the simulator or paper database.
Reprints use the paper's neutral filtration plus your CC shifts, normal print
compensation and no random glare. The PNG is an 8-bit sRGB preview.
"""
import argparse
import warnings
from contextlib import closing
from hashlib import sha256
from importlib.resources import files
from math import prod
from pathlib import Path
from zipfile import ZIP_STORED, BadZipFile, ZipFile

import numpy as np
import OpenImageIO as oiio
from PIL import Image, ImageCms

from spektrafilm import digest_params, init_params, simulate
from spektrafilm.runtime.topology import Tap
from spektrafilm.utils.io import read_neutral_print_filters
from spektrafilm.utils.preview import resize_for_preview


PORTRAIT = Path(__file__).resolve().parents[1] / "img/test/portrait_leaves_32bit_linear_prophoto_rgb.tif"
LINEAR_PROPHOTO = {
    "41bb564ccb07e32e009d3210f10caf76d0ae2c413abc2e891c9667b842d1bbe3",
    "df7b2c677645f1ca5364b52e62f8db04ca61f80163792942f3e409a84a6b12ed",
}
FILM = "kodak_portra_400"
PAPERS = {"endura": "kodak_portra_endura", "fuji": "fujifilm_crystal_archive_typeii"}
RECIPE = "cmy_film-35mm-auto-v1"
LIMIT = 1000


def read_photo(path):
    source = oiio.ImageInput.open(str(path))
    if not source:
        raise ValueError("Could not open the photograph")
    with closing(source):
        spec = source.spec()
        if (source.format_name() != "tiff" or spec.format != oiio.FLOAT
                or spec.get_int_attribute("oiio:BitsPerSample") != 32
                or spec.get_int_attribute("Orientation", 1) != 1
                or spec.get_int_attribute("tiff:PhotometricInterpretation") != 2
                or spec.depth != 1 or any(t != oiio.FLOAT for t in spec.channelformats)
                or tuple(spec.channelnames) != ("R", "G", "B")):
            raise ValueError("Use an upright float32 RGB TIFF")
        short, long = sorted((spec.height, spec.width))
        if short < 16 or long > 60 * short or short * long > 100_000_000:
            raise ValueError("Use a TIFF up to 100 MP with at least 16 pixels on the short side at proof size")
        profile = spec.getattribute("ICCProfile")
        if profile is None:
            warnings.warn("No embedded profile. Assuming linear ProPhoto RGB.")
        elif sha256(bytes(profile)).hexdigest() not in LINEAR_PROPHOTO:
            raise ValueError("Unrecognized linear ProPhoto RGB profile")
        photo = source.read_image(format=oiio.FLOAT)
        if photo is None or not np.isfinite(photo).all() or source.seek_subimage(1, 0):
            raise ValueError("Use one TIFF image with finite pixels")
    return resize_for_preview(photo, LIMIT)


def check_frame(frame, ev):
    if (frame.ndim != 3 or frame.shape[2] != 3 or min(frame.shape[:2]) < 1
            or max(frame.shape[:2]) > LIMIT or frame.dtype not in (np.float32, np.float64)
            or not np.isfinite(frame).all() or not -10 <= ev <= 10):
        raise ValueError("Expected finite float RGB or CMY up to 1000 pixels and camera EV in [-10, 10]")


def develop(image, ev=0.0):
    check_frame(image, ev)
    params = init_params(FILM)
    params.camera.exposure_compensation_ev = ev
    params.taps.collect = Tap.CMY_FILM  # After grain, before the enlarger.
    return simulate(image, params)


def metadata(cmy, ev):
    profile = files("spektrafilm.data.profiles") / f"{FILM}.json"
    data = dict(film=FILM, recipe=RECIPE, profile_sha256=sha256(profile.read_bytes()).hexdigest(), ev=float(ev))
    digest = sha256(repr((data, cmy.shape, cmy.dtype.str)).encode())
    digest.update(np.ascontiguousarray(cmy))
    return dict(data, sha256=digest.hexdigest())


def save_negative(path, cmy, ev):
    check_frame(cmy, ev)
    info = metadata(cmy, ev)
    with Path(path).open("xb") as stream:
        np.savez(stream, cmy=cmy, **info)


def load_negative(path):
    # Bound each uncompressed NPY member before NumPy allocates its array.
    names = {"film", "recipe", "profile_sha256", "ev", "sha256", "cmy"}
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(f"{key}.npy" for key in names):
            raise ValueError("Expected a saved Portra 400 negative")
        arrays = {}
        for key in names:
            member = archive.getinfo(f"{key}.npy")
            limit = LIMIT * LIMIT * 24 if key == "cmy" else 256
            if member.compress_type != ZIP_STORED or member.file_size > limit + 1024:
                raise ValueError("Unexpected NPZ member")
            with archive.open(member) as stream:
                if np.lib.format.read_magic(stream) != (1, 0):
                    raise ValueError("Unexpected array format")
                shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                if key == "cmy":
                    valid = (dtype in (np.float32, np.float64) and len(shape) == 3
                             and shape[2] == 3 and 0 < min(shape) <= max(shape) <= LIMIT)
                else:
                    valid = shape == () and (dtype == np.float64 if key == "ev" else dtype.kind == "U")
                if not valid or stream.tell() + dtype.itemsize * prod(shape) != member.file_size:
                    raise ValueError("Unexpected array shape or size")
                stream.seek(0)
                arrays[key] = np.load(stream, allow_pickle=False)
    cmy = arrays.pop("cmy")
    ev = arrays["ev"].item()
    check_frame(cmy, ev)
    if any(arrays[key].item() != value for key, value in metadata(cmy, ev).items()):
        raise ValueError("Negative damaged or incompatible with this film profile or recipe")
    return cmy, ev


def reprint(cmy, ev, *, paper="endura", exposure=1.0, yellow=0, magenta=0):
    check_frame(cmy, ev)
    if paper not in PAPERS or not np.isfinite(exposure) or exposure <= 0:
        raise ValueError("Choose endura or fuji and a positive print exposure multiplier")
    params = init_params(FILM, PAPERS[paper])
    if FILM not in read_neutral_print_filters().get(PAPERS[paper], {}).get(params.enlarger.illuminant, {}):
        raise ValueError("Missing neutral filtration for this film and paper")
    # The enlarger's mid-gray reference still depends on camera compensation.
    params.camera.exposure_compensation_ev = ev
    params.print_render.glare.active = False
    params.taps.inject = Tap.CMY_FILM
    params = digest_params(params)
    enlarger = params.enlarger
    ymin, mmin = -enlarger.y_filter_neutral, -enlarger.m_filter_neutral
    if not (ymin <= yellow <= 200 and mmin <= magenta <= 200):
        raise ValueError(f"For {paper}, use Y in [{ymin:g}, 200] and M in [{mmin:g}, 200] CC")
    enlarger.print_exposure = exposure
    enlarger.y_filter_shift = yellow
    enlarger.m_filter_shift = magenta
    rgb = simulate(cmy, params, digest_params_first=False)
    if not np.isfinite(rgb).all():
        raise ValueError("Non-finite print")
    return rgb


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("develop", help="Make a new Portra 400 NPZ")
    capture.add_argument("negative", type=Path)
    capture.add_argument("--photo", type=Path, default=PORTRAIT, help="Upright linear ProPhoto RGB float32 TIFF")
    capture.add_argument("--ev", type=float, default=0.0, help="Camera compensation in stops")
    proof = commands.add_parser("print", help="Reprint a saved negative as a new sRGB PNG")
    proof.add_argument("negative", type=Path)
    proof.add_argument("output", type=Path)
    proof.add_argument("--paper", choices=PAPERS, default="endura")
    proof.add_argument("--exposure", type=float, default=1.0, help="Print exposure multiplier")
    proof.add_argument("--yellow", type=int, default=0, help="Y shift in CC")
    proof.add_argument("--magenta", type=int, default=0, help="M shift in CC")
    args = parser.parse_args(argv)
    if args.negative.suffix.lower() != ".npz":
        parser.error("Use a .npz file for the negative")
    output = args.negative if args.command == "develop" else args.output
    if args.command == "print" and output.suffix.lower() != ".png":
        parser.error("Use a .png file for the proof")
    if output.exists():
        parser.error(f"Choose a new output path. {output} already exists.")
    try:
        if args.command == "develop":
            save_negative(output, develop(read_photo(args.photo), args.ev), args.ev)
        else:
            cmy, ev = load_negative(args.negative)
            rgb = reprint(cmy, ev, paper=args.paper, exposure=args.exposure, yellow=args.yellow, magenta=args.magenta)
            pixels = np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
            with output.open("xb") as stream:
                Image.fromarray(pixels).save(stream, "PNG", icc_profile=profile.tobytes())
    except (BadZipFile, EOFError, OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
