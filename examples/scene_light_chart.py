"""See what changes when you relight a chart before exposing the negative.

    python examples/scene_light_chart.py --light FL11
    python examples/scene_light_chart.py --light BB3200 --patch "dark skin" --save chart.png

Pick the same patch in both stocks. The prints keep the cast of the scene light.
The readout asks a separate question: after cancelling the shift of a flat grey
card in layer exposure, how far does this patch still move?

Each stock uses its own reference light and neutral printer settings. The model
uses the Colour incandescent spectrum for T. BB3200 is a separate black body.
The reflectances are Colour's "ColorChecker N Ohta" data (Ohta, 1997). A chart
patch named for skin isn't a model of a particular person or shooting condition.
"""
import argparse
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import colour
import numpy as np

from spektrafilm import Simulator, digest_params, init_params
from spektrafilm.config import SPECTRAL_SHAPE, STANDARD_OBSERVER_CMFS
from spektrafilm.model.illuminants import standard_illuminant
from spektrafilm.runtime.topology import Tap


STOCKS = {"kodak_vision3_250d": "250D", "kodak_vision3_500t": "500T"}
LIGHTS = {"D55": "D55 daylight", "D65": "D65 daylight", "T": "Incandescent",
          "BB3200": "3200 K black body", "FL11": "FL11 fluorescent"}
GREY = 0.184
EPSILON = 1e-10  # FilmingStage.expose adds this before taking log10.


@dataclass(frozen=True)
class Chart:
    film: str
    reference: str
    lights: tuple[str, ...]
    patches: tuple[str, ...]
    log_exposure: np.ndarray  # light, patch, film layer
    rgb: np.ndarray           # encoded sRGB output
    residual_ev: np.ndarray   # R-G and B-G in stops, relative to the change in flat grey


def _equal_illuminance(power):
    """Match photopic illuminance on the model grid. The common wavelength step cancels."""
    y = power @ STANDARD_OBSERVER_CMFS[:, 1]
    if not np.isfinite(y) or y <= 0 or np.any(power < 0):
        raise ValueError("Expected a non-negative spectrum with positive photopic power")
    return power / y


def _reflectances():
    chart = colour.SDS_COLOURCHECKERS["ColorChecker N Ohta"]
    grid = SPECTRAL_SHAPE.wavelengths
    if len(chart) != 24 or any(not np.array_equal(sd.wavelengths, grid) for sd in chart.values()):
        raise ValueError("Expected the 24 Ohta patches on the film spectral grid")
    # The printed grey patches have their own reflectance curves. Add a flat control.
    return (*chart, "Flat grey"), np.vstack([sd.values for sd in chart.values()] + [np.full(grid.size, GREY)])


def simulate_chart(film, lights):
    """Expose measured reflectances, then develop, print on 2383 and scan as usual."""
    lights = tuple(lights)
    if film not in STOCKS or not lights or any(light not in LIGHTS for light in lights):
        raise ValueError("Choose a supported stock and at least one scene light")
    params = init_params(film, "kodak_2383")
    params.io.input_color_space = params.io.output_color_space = "sRGB"
    params.io.input_cctf_decoding = False
    params.io.output_cctf_encoding = True
    params.debug.lut_mode = True  # Independent samples, fixed exposure, no spatial or random effects.
    params = digest_params(params)
    reference = params.film.info.reference_illuminant
    patches, reflectances = _reflectances()
    if not np.array_equal(params.film.data.wavelengths, SPECTRAL_SHAPE.wavelengths):
        raise ValueError("Film and chart wavelength grids must match")
    sensitivity = np.power(10.0, params.film.data.log_sensitivity)
    sensitivity[np.isnan(sensitivity)] = 0.0  # Missing sensitivity samples follow the filming stage.

    # Calibrate once at the stock's reference light. A separate grey balance for
    # each lamp would remove the very cast we want to see in the prints.
    meter = deepcopy(params)
    meter.taps.collect = Tap.LOG_E_FILM
    grey_log = Simulator(meter).process(np.full((1, 1, 3), GREY))[0, 0]
    lamps = np.stack([_equal_illuminance(standard_illuminant(name)) for name in (reference, *lights)])
    raw = (lamps[:, None, :] * reflectances) @ sensitivity
    if not np.all(np.isfinite(raw)) or np.any(raw <= 0):
        raise ValueError("Each chart patch must expose every film layer")
    scale = (10.0 ** grey_log - EPSILON) / raw[0, -1]
    log_exposure = np.log10(raw[1:] * scale + EPSILON)
    params.taps.inject = Tap.LOG_E_FILM
    rgb = Simulator(params).process(log_exposure.copy())

    # Work in exposure ratios, before development or display clipping.
    shift = np.log2(raw[1:] / raw[0])
    relative = shift - shift[:, -1:, :]
    residual = relative[..., [0, 2]] - relative[..., [1]]
    return Chart(film, reference, lights, patches, log_exposure, rgb, residual)


def draw_sheet(fig, charts, light, patch, *, interactive=True):
    """Share the selection across stocks and lights, without rerunning the engine."""
    from matplotlib import patheffects
    from matplotlib.patches import Rectangle

    ink, muted, accent = "#f6f2e9", "#b7b9b9", "#ffcf8e"
    axes, labels = [], []
    fig.set_size_inches((11.05, 6.5) if interactive else (13.6, 8))
    fig.set_facecolor("#191b1c")

    def label(x, y, text, size=11, color=ink, **kwargs):
        item = fig.text(x, y, text, color=color, va="center", **kwargs)
        labels.append((item, size))

    def fit_labels(event=None):
        scale = min(1.2, fig.get_figwidth() / 11, fig.get_figheight() / 6.5) if interactive else 1
        for item, size in labels:
            item.set_fontsize(size * scale)
        fig.canvas.draw_idle()

    def select(lamp, index):
        nonlocal light, patch
        light, patch = lamp, index
        fig.clear()
        axes.clear()
        labels.clear()
        label(.035, .946, "Scene light on film", 21, weight="bold")
        label(.965, .946, LIGHTS[light], 17, accent, ha="right")
        label(.035, .895, "Matched illuminance   /   Each stock keeps its own printer balance   /   2383 print", 11, muted)
        for chart, y in zip(charts, (.515, .146)):
            i, ref = chart.lights.index(light), chart.lights.index(chart.reference)
            for x, source, heading in (
                (.035, ref, f"{STOCKS[chart.film]}   /   {LIGHTS[chart.reference]}"),
                (.335, i, LIGHTS[light]),
            ):
                label(x, y + .323, heading, 12, weight="bold")
                ax = fig.add_axes([x, y, .269, .305])
                axes.append(ax)
                ax.imshow(chart.rgb[source, :-1].reshape(4, 6, 3), interpolation="nearest")
                ax.set_axis_off()
                row, col = divmod(patch, 6)
                marker = Rectangle((col - .44, row - .44), .88, .88, fill=False, ec="white", lw=1.5)
                marker.set_path_effects([patheffects.withStroke(linewidth=3.5, foreground="black")])
                ax.add_patch(marker)

            name = chart.patches[patch]
            label(.646, y + .323, name[:1].upper() + name[1:], 13, weight="bold")
            label(.646, y + .243, "Layer shift (EV)", color=muted)
            for x, name in ((.87, "R − G"), (.965, "B − G")):
                label(x, y + .243, name, color=muted, ha="right")
            change = (chart.log_exposure[i] - chart.log_exposure[ref]) / np.log10(2)
            shift = change[..., [0, 2]] - change[..., [1]]
            for dy, name, values, color in (
                (.18, "Flat grey", shift[-1], ink),
                (.117, "Selected patch", shift[patch], ink),
                (.046, "Patch minus grey", chart.residual_ev[i, patch], accent),
            ):
                label(.646, y + dy, name, color=color)
                for x, value in zip((.87, .965), values):
                    label(x, y + dy, f"{value:+z.3f}", 12, color, ha="right", family="monospace")
        label(.035, .087, "Prints show the scene cast. The numbers compare negative-layer exposures "
              "with the reference at left.", 11, muted)
        if interactive:
            label(.035, .039, "Click a patch. Use 1–5 for D55, D65, incandescent, 3200 K or FL11.", color=accent)
        else:
            label(.035, .039, "ColorChecker N Ohta   /   18.4% flat grey control   /   sRGB simulation", color=muted)
        fit_labels()

    def click(event):
        if event.button != 1 or event.inaxes not in axes or event.inaxes.get_navigate_mode():
            return
        if event.xdata is None or event.ydata is None:
            return
        col, row = round(event.xdata), round(event.ydata)
        if 0 <= col < 6 and 0 <= row < 4:
            select(light, row * 6 + col)

    def key(event):
        if event.key in ("1", "2", "3", "4", "5"):
            select(tuple(LIGHTS)[int(event.key) - 1], patch)

    if interactive:
        fig.canvas.mpl_connect("resize_event", fit_labels)
        fig.canvas.mpl_connect("button_press_event", click)
        fig.canvas.mpl_connect("key_press_event", key)
    select(light, patch)


def main():
    parser = argparse.ArgumentParser(description="Compare chart patches under a different scene light.")
    parser.add_argument("--light", choices=LIGHTS, default="FL11")
    parser.add_argument("--patch", choices=tuple(colour.SDS_COLOURCHECKERS["ColorChecker N Ohta"]), default="blue")
    parser.add_argument("--save", type=Path, help="write a new sRGB PNG instead of opening a window")
    args = parser.parse_args()
    if args.save and (args.save.suffix.lower() != ".png" or args.save.exists()):
        parser.error("Choose a new PNG path")

    if args.save:
        import matplotlib
        matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    charts = [simulate_chart(film, LIGHTS) for film in STOCKS]
    with plt.style.context("default"):
        fig = plt.figure()
        draw_sheet(fig, charts, args.light, charts[0].patches.index(args.patch), interactive=not args.save)
        if args.save:
            from PIL import ImageCms
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
            with args.save.open("xb") as output:
                fig.savefig(output, format="png", dpi=125, pil_kwargs={"icc_profile": profile.tobytes()})
            plt.close(fig)
        else:
            plt.show()


if __name__ == "__main__":
    main()
