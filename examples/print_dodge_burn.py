"""Dodge a face and burn in the background on the same paper print.

    python examples/print_dodge_burn.py
    python examples/print_dodge_burn.py --srgb portrait.jpg

Choose the radius and signed change in paper exposure, then click a print.
Dodge (-) holds back light to lighten the print. Burn (+) adds light to
darken it. Each adjustment is uniform inside half its radius and fades out
in stops to the rim. Separate adjustments add in stops, not exposure times.
This preview edits the paper dose, not the negative or the input file.
"""

import argparse
from pathlib import Path

import numpy as np

from spektrafilm import digest_params, init_params
from spektrafilm.runtime.pipeline import SimulationPipeline
from spektrafilm.runtime.topology import Tap
from spektrafilm.utils.io import load_image_oiio
from spektrafilm.utils.preview import resize_for_preview


def exposure_map(shape, moves):
    """Combine (x, y, radius in pixels, stops) on a zero-based print grid."""
    h, w = shape
    y, x = np.ogrid[:h, :w]
    stops = np.zeros(shape)
    for cx, cy, radius, amount in moves:
        if not np.isfinite([cx, cy, radius, amount]).all() or radius <= 0 or abs(amount) > 2:
            raise ValueError("Use a positive radius and at most two stops per adjustment")
        t = np.clip(2 - 2 * np.hypot(x - cx, y - cy) / radius, 0, 1)
        stops += amount * t**2 * (3 - 2*t)
    if np.any(np.abs(stops) > 4):
        raise ValueError("Overlap exceeds four stops. Try a smaller change.")
    return stops


def apply_exposure(log_e, stops):
    """Scale only the light term of PrintingStage.expose, preserving its log guard."""
    if log_e.ndim != 3 or log_e.shape[2] != 3 or stops.shape != log_e.shape[:2]:
        raise ValueError("Expected a two-dimensional exposure map matching the three paper layers")
    if not np.isfinite(log_e).all() or not np.all(np.abs(stops) <= 4):
        raise ValueError("Expected finite paper exposures and adjustments within four stops")
    result = log_e.astype(float, copy=True)
    active = stops != 0
    dose = np.maximum(10**result[active] - 1e-10, 0)
    result[active] = np.log10(dose * np.exp2(stops[active, None]) + 1e-10)
    return result


def make_print(image, *, srgb=False):
    """Expose paper once from a linear ProPhoto image or a prepared sRGB photo."""
    p = init_params()
    p.io.input_color_space = "sRGB" if srgb else "ProPhoto RGB"
    p.io.input_cctf_decoding = False
    p.io.output_color_space = "sRGB"
    p.io.output_cctf_encoding = True
    p.io.scan_film = False
    p.debug.deactivate_stochastic_effects = True
    p.enlarger.preflash_exposure = 0
    p.enlarger.diffusion_filter.active = False
    p.scanner.white_correction = p.scanner.black_correction = False
    p.scanner.unsharp_mask = (0, 0)
    p.scanner.lens_blur = 0
    if image.ndim != 3 or image.shape[2] != 3 or not image.size or not np.isfinite(image).all():
        raise ValueError("Choose a finite three-channel photograph")
    if image.dtype.kind != "f" or (srgb and (image.min() < 0 or image.max() > 1)):
        raise ValueError("Expected floating-point RGB, with sRGB scaled to [0, 1]")
    if min(image.shape[:2]) * 420 < max(image.shape[:2]):
        raise ValueError("Photo is too narrow for the preview")
    if srgb:
        from colour.models import eotf_sRGB

        image = eotf_sRGB(image)
    pipeline = SimulationPipeline(digest_params(p))
    return pipeline, pipeline.process(resize_for_preview(image, 420), collect=Tap.LOG_E_PRINT)


def draw_prints(fig, pipeline, log_e):
    """Reprint from the original dose on every change, including Undo."""
    from matplotlib.patches import Circle
    from matplotlib import patheffects
    from matplotlib.widgets import Button, Slider

    def develop(exposure):
        return pipeline.process(exposure, inject=Tap.LOG_E_PRINT).clip(0, 1)

    straight = develop(log_e)
    h, w = straight.shape[:2]
    size = min(h, w)
    fig.set_size_inches(11, min(8, max(5, 3.45 * h / w + 2.7)))
    fig.set_facecolor("#f5f4ef")
    left, right, mask = axes = fig.subplots(1, 3, sharex=True, sharey=True)
    fig.subplots_adjust(left=.025, right=.975, bottom=.285, top=.88, wspace=.035)
    for ax, name in zip(axes, ("Straight print", "Working print", "Paper exposure")):
        ax.set_title(name, loc="left", fontsize=11, weight="bold")
        ax.set_axis_off()
    left.imshow(straight, origin="upper")
    working = right.imshow(straight, origin="upper")
    paper = mask.imshow(np.zeros((h, w)), vmin=-4, vmax=4, cmap="RdBu_r", origin="upper")
    caption = fig.text(.025, .225, "Click a print to adjust the paper exposure.", fontsize=10)
    fig.text(.975, .225, "Blue −4 · dodge        Red +4 · burn", ha="right", fontsize=9)
    amount = Slider(fig.add_axes([.14, .12, .41, .04]), "Stops", -2, 2,
                    valinit=-.5, valstep=.1, valfmt="%+.1f")
    radius = Slider(fig.add_axes([.14, .05, .41, .04]), "Radius (px)", 1, max(2, size),
                    valinit=max(1, round(size / 6)), valstep=1, valfmt="%d")
    undo = Button(fig.add_axes([.665, .055, .14, .1]), "Undo")
    clear = Button(fig.add_axes([.825, .055, .14, .1]), "Clear")
    moves = []
    rings = []
    for ax in axes:
        ring = Circle((0, 0), radius.val, fill=False, visible=False, edgecolor="white", linewidth=1)
        ring.set_path_effects([patheffects.withStroke(linewidth=2, foreground="black")])
        rings.append(ax.add_patch(ring))

    def inside(event):
        return (event.inaxes in axes and not event.inaxes.get_navigate_mode()
                and event.xdata is not None and event.ydata is not None
                and -.5 <= event.xdata < w - .5 and -.5 <= event.ydata < h - .5)

    def hover(event):
        visible = event.name == "motion_notify_event" and inside(event)
        if visible or rings[0].get_visible():
            for ring in rings:
                ring.set_visible(visible)
                if visible:
                    ring.set_center((event.xdata, event.ydata))
                    ring.set_radius(radius.val)
            fig.canvas.draw_idle()

    def show(proposal):
        try:
            stops = exposure_map((h, w), proposal)
        except ValueError as exc:
            caption.set_text(str(exc))
        else:
            # With glare, blur and sharpening off, each paper pixel is independent.
            # Reprint just the covered pixels, always from the original exposure.
            image = straight.copy()
            active = stops != 0
            if np.any(active):
                local = apply_exposure(log_e[active, None], stops[active, None])
                image[active] = develop(local)[:, 0]
            moves[:] = proposal
            working.set_data(image)
            paper.set_data(stops)
            caption.set_text(f"{len(moves)} steps    /    {stops.min():+.2f} to {stops.max():+.2f} stops")
        fig.canvas.draw_idle()

    def click(event):
        if event.button == 1 and inside(event) and abs(amount.val) > 1e-6:
            show([*moves, (event.xdata, event.ydata, radius.val, round(amount.val, 1))])

    undo.on_clicked(lambda event: show(moves[:-1]) if event.button == 1 else None)
    clear.on_clicked(lambda event: show([]) if event.button == 1 else None)
    fig.canvas.mpl_connect("motion_notify_event", hover)
    fig.canvas.mpl_connect("figure_leave_event", hover)
    fig.canvas.mpl_connect("button_press_event", click)
    return amount, radius, undo, clear


def main():
    from matplotlib import pyplot as plt

    parser = argparse.ArgumentParser(description="Dodge and burn one simulated paper print.")
    parser.add_argument("--srgb", type=Path, help="oriented sRGB photo, three channels, no ICC conversion")
    args = parser.parse_args()
    sample = Path(__file__).resolve().parents[1] / "img/test/portrait_leaves_32bit_linear_prophoto_rgb.tif"
    try:
        pipeline, log_e = make_print(load_image_oiio(str(args.srgb or sample)), srgb=args.srgb is not None)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    with plt.style.context("default"):
        fig = plt.figure()
        # Keep the widgets alive as long as the window is open.
        _controls = draw_prints(fig, pipeline, log_e)
        plt.show()


if __name__ == "__main__":
    main()
