"""Try a soft contrast mask on one negative with linked pan and zoom.

Run python examples/print_contrast_mask.py from a checkout. Adjust the
sliders and press Reprint. Compare the shadows and inspect strong edges for
halos. Lower the start percentile to reach more of the print. White on the
map means one stop less exposure on the paper. Black leaves the dose alone,
though scanner sharpening can still affect nearby pixels. This demonstration
cannot recover detail missing from the negative.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider

from spektrafilm import digest_params, init_params
from spektrafilm.model.contrast_mask import apply_contrast_mask
from spektrafilm.runtime.pipeline import SimulationPipeline
from spektrafilm.runtime.topology import Tap
from spektrafilm.utils.io import load_image_oiio
from spektrafilm.utils.preview import resize_for_preview


def compare_prints(image):
    """Compare prints from a linear ProPhoto RGB image."""
    params = init_params()
    params.io.input_color_space = "ProPhoto RGB"
    params.io.input_cctf_decoding = False
    params.io.output_color_space = "sRGB"
    params.io.output_cctf_encoding = True
    params.print_render.glare.active = False  # Avoid random glare differences.
    params.enlarger.preflash_exposure = 0

    # Keep the same negative, grain and scan references for every comparison.
    pipeline = SimulationPipeline(digest_params(params))
    log_e = pipeline.process(image, collect=Tap.LOG_E_PRINT)
    original = pipeline.process(log_e, inject=Tap.LOG_E_PRINT)

    fig, axes = plt.subplots(1, 3, figsize=(12, 7), sharex=True, sharey=True)
    fig.subplots_adjust(left=.02, right=.98, bottom=.23, top=.93, wspace=.04)
    # Clip only for display. Scanned values can be outside the screen gamut.
    axes[0].imshow(original.clip(0, 1))
    axes[0].set_title("Straight print")
    axes[1].set_title("Light held back (0 to 1 stop)")
    for ax in axes:
        ax.set_axis_off()

    side = max(log_e.shape[:2])
    strength = Slider(fig.add_axes([.18, .145, .53, .033]), "Strength", 0, 1, valinit=.5, valstep=.01)
    sigma = Slider(fig.add_axes([.18, .09, .53, .033]), "Blur sigma (px)", 1, max(2, side // 8),
                   valinit=max(1, side // 50), valstep=1)
    start = Slider(fig.add_axes([.18, .035, .53, .033]), "Start percentile", 0, 100, valinit=50, valstep=1)
    button = Button(fig.add_axes([.82, .065, .14, .08]), "Reprint")

    def reprint(event=None):
        masked, stops = apply_contrast_mask(log_e, sigma_px=sigma.val, strength=strength.val,
                                            start_percentile=start.val)
        result = pipeline.process(masked, inject=Tap.LOG_E_PRINT).clip(0, 1)
        if not axes[1].images:
            axes[1].imshow(stops, cmap="gray", vmin=0, vmax=1)
            axes[2].imshow(result)
        else:
            axes[1].images[0].set_data(stops)
            axes[2].images[0].set_data(result)
        axes[2].set_title(f"Masked print ({strength.val:.2f}, {sigma.val:g} px, P{start.val:g})")
        fig.canvas.draw_idle()

    button.on_clicked(reprint)
    reprint()
    plt.show()


if __name__ == "__main__":
    portrait = Path(__file__).resolve().parents[1] / "img/test/portrait_leaves_32bit_linear_prophoto_rgb.tif"
    compare_prints(resize_for_preview(load_image_oiio(str(portrait)), 600))
