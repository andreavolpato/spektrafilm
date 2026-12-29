"""Run from the repository root with python -m examples.selective_scan."""

from pathlib import Path

import colour
import numpy as np

from spektrafilm.utils.io import load_image_oiio, save_image_oiio

from . import GOLD, PORTRA, selective_scan
from .color import _lab


def main():
    image = load_image_oiio("img/test/portrait_leaves_32bit_linear_prophoto_rgb.tif")
    scene = colour.RGB_to_RGB(image, "ProPhoto RGB", "ITU-R BT.2020")
    folder = Path("build/selective_scan")
    folder.mkdir(parents=True, exist_ok=True)
    for stock in (GOLD, PORTRA):
        metered, selected, decision = selective_scan(scene, stock)
        pair = np.hstack([metered, selected]) / 65535
        path = folder / f"{stock}.tif"
        save_image_oiio(str(path), pair, bit_depth=16, color_space="sRGB")

        # The two halves differ only by selective separation.
        change = _lab(selected / 65535) - _lab(metered / 65535)
        distances = np.linalg.norm(change, axis=-1)
        print(
            f"{path}  strength={decision.strength:.4f}  "
            f"green return limit={decision.green_return:.2f}  "
            f"median ΔE76={np.median(distances):.3f}  "
            f"max |ΔL*|={np.abs(change[..., 0]).max():.5f}"
        )


if __name__ == "__main__":
    main()
