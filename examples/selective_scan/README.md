# Selective Scan

This example explores a question about automatic negative inversion. When a
scan looks warm, how much of that warmth was already in the scene? One way
to investigate is to send a gray wedge through the same negative, reader
and grade as the photograph. If the wedge also comes out yellow, it gives
us a reference for separating colors at each lightness.

## Try it

From the repository root with the development dependencies installed, run

```sh
python -m examples.selective_scan
python -m pytest -q tests/test_selective_scan.py
```

The example converts the bundled linear ProPhoto RGB portrait to linear
Rec.2020. It writes two 16-bit sRGB TIFFs under `build/selective_scan/`,
one each for Gold 200 and Portra 800. Each shows **metered on the left**
and **selective on the right**. Look at the leaves and the skin in their
shade. Both sides use identical exposure and density windows.

To try a positive digital image of your own, start with white-balanced,
scene-linear Rec.2020 (D65) floating-point RGB, with middle gray near 0.18.
Keep highlight values above one. Develop raw files separately.

```python
from examples.selective_scan import GOLD, PORTRA, selective_scan
from spektrafilm.utils.io import load_image_oiio, save_image_oiio

scene = load_image_oiio("linear_rec2020.exr")
metered, selected, decision = selective_scan(scene, GOLD)
print(decision)
save_image_oiio("selected.tif", selected / 65535, bit_depth=16, color_space="sRGB")
```

Swap `GOLD` for `PORTRA` to compare. A strength of zero gives the exact
metered pixels. The green return value limits the fraction of removed
yellow that a qualifying pixel can recover.

## From negative to display

1. **Develop.** The `cmy_film` tap gives developed dye densities with local
   layer interactions. LUT mode disables automatic exposure, grain and
   spatial effects. There is no paper stage.
2. **Read.** Combine dyes and base, then integrate transmitted D50 light
   against three assumed Gaussian bands (650, 550 and 450 nm, σ = 22 nm).
   Divide by the open beam in each band before taking the negative base-10
   logarithm. The reader samples this step on a 65³ grid uniform in
   `log1p(256 × RGB)` and interpolates trilinearly. Only the density lookup
   clamps channels to [0, 16]. The meter sees the original values, so
   avoid large negative components or an already tone-mapped input.
3. **Invert.** Use neutral exposures at −6 and +4 stops from 0.18 as fixed
   endpoints. Move each endpoint up to 75% toward the corresponding
   per-channel frame percentile (0.5 or 99.5). Reduce that weight when
   any channel spans less than a quarter of its fixed range. Map density
   linearly between the resulting endpoints to *encoded* sRGB values.
   This last step is a rendering convention. The bands and windows are
   assumptions, and the example has no device calibration.
4. **Meter.** Sample every seventh row and column of a preview up to
   1,600 pixels on the long edge. Gold uses median exposure and an optional
   `baseline_ev` hint. Portra uses the 90th percentile. Both accept
   `bias_ev` for camera exposure compensation. These hints default to
   zero and affect the display grade only. A bounded color adjustment
   uses mean red–green and blue–green differences in normalized RGB.
   As the share below −4 stops rises from 30% to 80%, borrow up to 72%
   of the limited chromatic difference from the fixed inversion.
5. **Separate.** Render a neutral wedge from −12 to +6 stops. Estimate its
   a* and b* in bins of 0.1 L*, interpolating gaps and smoothing along L*.
   Look for midtones that share the wedge's cast and cluster in one broad
   or two narrow hue windows. Downweight intrinsically warm, nearly
   neutral or single-hue sources. For example, as the weighted mean
   resultant length of source hues rises from 0.95 to 0.965, separation
   fades to zero. Where the wedge is yellow, reduce part of the shared
   cast and expand small chromatic differences from the wedge.
6. **Keep some yellow in greens.** As eligible greens grow from 4% to 8%
   weighted coverage, allow up to 52% of the yellow just removed to return.
   The adjustment targets unchanged L*. Gamut compression and 16-bit
   rounding can leave small residuals.

The numerical settings are empirical preferences. The reader uses a simple
open inversion in place of the device-specific curves and color transform
used when developing the meter. Changing the reader can change the wedge,
the decision and the final pixels. To compare another inversion, supply
`reader(preview, stock)` as documented in [the function](./__init__.py).
Freeze its settings before reading the wedge, samples and tiles.

## Interpreting a comparison

The program reports the median pixelwise ΔE76 between the halves and the
largest absolute lightness change in D65 CIELAB. These describe the size
of the edit. There is no ground-truth scan here. A crop or a different
white balance may change the result, and a green wall can qualify just as
easily as a leaf. A single LUT cannot reproduce the frame analysis.

[The tests](../../tests/test_selective_scan.py) include a direct spectral
check away from grid points, a neutral scale, and a synthetic blue highlight
that deliberately stresses automatic levels. The tolerances are local
regression checks. They say nothing about agreement with physical film.

## References

- [spektrafilm by Andrea Volpato](https://github.com/andreavolpato/spektrafilm).
  The [Gold 200](../../src/spektrafilm/data/profiles/kodak_gold_200.json) and
  [Portra 800](../../src/spektrafilm/data/profiles/kodak_portra_800.json)
  profiles are used unchanged under [CC BY-SA 4.0](../../SPEKTRAFILM_LICENSE.txt).
  The example code follows the project's [GPLv3 license](../../LICENSE).
- [ISO/CIE 11664-4:2019](https://www.iso.org/standard/74166.html) for
  CIELAB and Euclidean color differences.
- [IEC 61966-2-1 sRGB encoding](https://registry.color.org/rgb-registry/srgb)
  for the display primaries and transfer function.
