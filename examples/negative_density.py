"""Trace a line through the simulated dye layers of one negative.

    python examples/negative_density.py
    python examples/negative_density.py --srgb scene.png --csv line.csv
    python examples/negative_density.py --line 40 120 300 220 --csv edge.csv --no-show

Drag across a feature in the print, then move over the curves to locate a
sample. Click for a single cell. Close the window to write the last selection
if requested. Coordinates are zero-based (column, row) on the simulated frame.
Neither the channel densities nor the distances are instrument readings.

The bundled image is linear ProPhoto RGB. For another photo supply a three-
channel file in the named space, oriented as desired. No ICC conversion is
performed. The long edge is limited to 1024 pixels before film formation.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from colour.models import eotf_sRGB

from spektrafilm import digest_params, init_params
from spektrafilm.runtime.pipeline import SimulationPipeline
from spektrafilm.runtime.topology import Tap
from spektrafilm.utils.io import load_image_oiio
from spektrafilm.utils.preview import resize_for_preview


def read_photo(path, *, srgb):
    image = load_image_oiio(str(path))
    if image.ndim != 3 or image.shape[-1] != 3 or not image.size or not np.isfinite(image).all():
        raise ValueError("Expected a finite three-channel RGB photo")
    if min(image.shape[:2]) * 1024 < max(image.shape[:2]):
        raise ValueError("Photo is too narrow for this example")
    # Both resizing and the camera's auto-exposure multiplier need linear light.
    return resize_for_preview(eotf_sRGB(image) if srgb else image, 1024)


def develop(image, *, color_space="ProPhoto RGB"):
    """Print the very same Portra 400 negative being sampled. Input is linear."""
    params = init_params()
    params.io.input_color_space = color_space
    params.io.input_cctf_decoding = False
    params.io.output_color_space = "sRGB"
    params.io.output_cctf_encoding = True
    params.io.crop = False
    params.io.upscale_factor = 1.0
    params = digest_params(params)
    # No crop, preview pass or upsampling. The model uses the long edge.
    pitch_um = 1000 * params.camera.film_format_mm / max(image.shape[:2])
    pipeline = SimulationPipeline(params)
    negative = pipeline.process(image, collect=Tap.CMY_FILM)
    photo = pipeline.process(negative, inject=Tap.CMY_FILM)
    if negative.shape != image.shape or photo.shape != image.shape:
        raise ValueError("Expected matching negative and print grids")
    if not np.isfinite(negative).all() or not np.isfinite(photo).all():
        raise ValueError("Non-finite result in the negative or print")
    return np.clip(photo, 0, 1), negative, pitch_um


def check_line(line, w, h):
    x0, y0, x1, y1 = line
    if not (0 <= x0 < w and 0 <= x1 < w and 0 <= y0 < h and 0 <= y1 < h):
        raise ValueError(f"Choose endpoints inside the {w} × {h} frame")


def sample(negative, pitch_um, line):
    """Inclusive nearest cells along the ideal segment. Half ties round up."""
    check_line(line, negative.shape[1], negative.shape[0])
    x0, y0, x1, y1 = line
    dx, dy = x1 - x0, y1 - y0
    steps = max(abs(dx), abs(dy))
    index = np.arange(steps + 1)
    x = x0 + (index * dx + steps // 2) // max(1, steps)
    y = y0 + (index * dy + steps // 2) // max(1, steps)
    distance = np.linspace(0, pitch_um * np.hypot(dx, dy), steps + 1)
    return distance, x, y, negative[y, x]


def inspect_print(photo, negative, pitch_um, line):
    import matplotlib.pyplot as plt

    fig, (frame, plot) = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
    frame.imshow(photo, interpolation="nearest")
    frame.set_title("Drag on the print from A to B")
    frame.set_axis_off()
    guide, = frame.plot([], [], "w-", lw=1.4, marker="o", ms=4, mec="black")
    marker, = frame.plot([], [], "o", mfc="none", mec="black", mew=2, ms=9)
    tags = [frame.annotate(t, (0, 0), xytext=(0, 7), textcoords="offset points", ha="center",
                           color="white", bbox=dict(facecolor="black", alpha=.65, pad=1))
            for t in ("A", "B")]
    frame.set_autoscale_on(False)
    plot.set(xlabel="Distance from A (µm)", ylabel="Simulated layer density",
             title="Portra 400  ·  Move here to inspect")
    plot.grid(alpha=0.2)
    curves = [plot.plot([], [], style, color=color, label=label)[0]
              for label, style, color in (("C", "-", "#007c91"),
                                          ("M", "--", "#be2770"), ("Y", ":", "#9b6900"))]
    plot.legend(loc="lower center", bbox_to_anchor=(.5, 1.08), ncols=3, frameon=False)
    cursor = plot.axvline(0, color="0.3", lw=0.8)
    reading = fig.supxlabel("", fontsize=10)
    fig.canvas.manager.set_window_title("Portra 400  |  Negative density")
    start = None
    trace = None

    def point(event):
        # imshow places pixel centres at integers, with y increasing down.
        h, w = negative.shape[:2]
        return min(w - 1, max(0, int(event.xdata + .5))), min(h - 1, max(0, int(event.ydata + .5)))

    def locate(i):
        distance, x, y, values = trace
        c, m, yellow = values[i]
        cursor.set_xdata([distance[i]] * 2)
        marker.set_data([x[i]], [y[i]])
        reading.set_text(f"({x[i]}, {y[i]})     {distance[i]:.2f} µm"
                         f"           C {c:.5f}      M {m:.5f}      Y {yellow:.5f}")
        fig.canvas.draw_idle()

    def select(segment):
        nonlocal trace, line
        line = segment
        trace = sample(negative, pitch_um, line)
        distance, x, y, values = trace
        guide.set_data(x[[0, -1]], y[[0, -1]])
        tags[0].xy, tags[1].xy = (x[0], y[0]), (x[-1], y[-1])
        tags[1].set_visible(len(x) > 1)
        for curve, channel in zip(curves, values.T):
            curve.set_data(distance, channel)
            curve.set_marker("o" if len(x) == 1 else "")
        plot.set_xlim((0, distance[-1]) if len(x) > 1 else (-pitch_um / 2, pitch_um / 2))
        plot.xaxis.set_visible(len(x) > 1)
        plot.set_autoscaley_on(True)  # A previous toolbar zoom may have locked the range.
        plot.relim()
        plot.autoscale_view(scalex=False)
        locate(len(x) // 2)

    def press(event):
        nonlocal start
        if event.button == 1 and event.inaxes is frame and not frame.get_navigate_mode():
            start = point(event)

    def move(event):
        if start is not None and event.inaxes is frame:
            guide.set_data(*zip(start, point(event)))
            fig.canvas.draw_idle()
        elif start is None and event.inaxes is plot and not plot.get_navigate_mode():
            locate(np.argmin(np.abs(trace[0] - event.xdata)))

    def release(event):
        nonlocal start
        if start is not None and event.button == 1:
            first, start = start, None
            select((*first, *point(event)) if event.inaxes is frame else line)

    select(line)
    fig.canvas.mpl_connect("button_press_event", press)
    fig.canvas.mpl_connect("motion_notify_event", move)
    fig.canvas.mpl_connect("button_release_event", release)
    plt.show(block=True)
    if plt.fignum_exists(fig.number):
        plt.close(fig)
        raise RuntimeError("Choose an interactive Matplotlib backend or use --no-show with --csv")
    return line


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--srgb", type=Path)
    source.add_argument("--linear-prophoto", type=Path)
    parser.add_argument("--line", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    if args.no_show and not args.csv:
        parser.error("Use --csv with --no-show")
    if args.csv and args.csv.exists():
        parser.error("Choose a new CSV file")
    portrait = Path(__file__).resolve().parents[1] / "img/test/portrait_leaves_32bit_linear_prophoto_rgb.tif"
    try:
        image = read_photo(args.srgb or args.linear_prophoto or portrait, srgb=args.srgb is not None)
        h, w = image.shape[:2]
        line = args.line or (0, h // 2, w - 1, h // 2)
        check_line(line, w, h)
        photo, negative, pitch = develop(image, color_space="sRGB" if args.srgb else "ProPhoto RGB")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if not args.no_show:
        line = inspect_print(photo, negative, pitch, line)
    if args.csv:
        distance, x, y, values = sample(negative, pitch, line)
        try:
            with args.csv.open("x", newline="", encoding="utf-8") as output:
                rows = csv.writer(output)
                rows.writerow(("distance_um", "column", "row", "simulated_D_C", "simulated_D_M", "simulated_D_Y"))
                for d, col, row, channels in zip(distance, x, y, values, strict=True):
                    rows.writerow((float(d), int(col), int(row), *map(float, channels)))
        except OSError as error:
            parser.error(f"Could not finish {args.csv}. Check for a partial file. {error}")
        print(f"Wrote {len(x)} cells from {tuple(line[:2])} to {tuple(line[2:])} in {args.csv}")


if __name__ == "__main__":
    main()
