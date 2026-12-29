"""Frame metering and selective color separation in D65 CIELAB."""

from dataclasses import dataclass

import colour
import numpy as np
from scipy.ndimage import gaussian_filter1d


LUMA = np.array([0.2627, 0.6780, 0.0593], dtype=np.float32)
GOLD = "kodak_gold_200"
PORTRA = "kodak_portra_800"

# Normalize XYZ by the sRGB white for the Lab nonlinearity. Keep the same
# white for the inverse so neutral inputs remain on the gray axis.
_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
])
_TO_XYZ = (_XYZ / _XYZ.sum(axis=1, keepdims=True)).astype(np.float32)
_FROM_XYZ = np.linalg.inv(_TO_XYZ)


def _lab(rgb):
    linear = np.where(rgb < 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055)**2.4)
    xyz = linear @ _TO_XYZ.T
    f = np.where(xyz > (6/29)**3, np.cbrt(xyz), (841/108) * xyz + 4/29)
    x, y, z = np.moveaxis(f, -1, 0)
    return np.stack([116*y - 16, 500*(x - y), 200*(y - z)], axis=-1)


def _codes(lab, knee):
    """Compress toward gray at fixed Y near the sRGB boundary, then encode."""
    lightness, a, b = np.moveaxis(lab, -1, 0)
    y = (lightness.clip(0, 100) + 16) / 116
    f = np.stack([y + a/500, y, y - b/200], axis=-1)
    xyz = np.where(f > 6/29, f**3, (f - 4/29) * (108/841))
    gray = xyz[..., 1:2].clip(0, 1)
    delta = xyz @ _FROM_XYZ.T - gray
    radius = np.maximum(
        delta.max(axis=-1, keepdims=True) / np.maximum(1 - gray, 1e-7),
        -delta.min(axis=-1, keepdims=True) / np.maximum(gray, 1e-7),
    )
    excess = np.maximum(radius - knee, 0)
    compressed = knee + (1 - knee) * excess / (excess + (1 - knee))
    linear = (gray + delta * (compressed / np.maximum(knee, radius))).clip(0, 1)
    rgb = np.where(linear < 0.0031308, 12.92*linear, 1.055*linear**(1/2.4) - 0.055)
    return np.rint(rgb * 65535).astype(np.uint16)


def _ramp(value, start, stop):
    """Cubic smoothstep. Reversed endpoints give a falling ramp."""
    t = np.clip((value - start) / (stop - start), 0, 1)
    return t*t*(3 - 2*t)


def make_meter(sample, stock, baseline_ev, bias_ev):
    """Measure the source once. Apply the same grade to frame and gray wedge."""
    stops = np.log2(np.maximum(sample @ LUMA, 0.0001) / 0.18)
    median, bright = np.percentile(stops, [50, 90])
    balance = sample / np.maximum(sample.sum(axis=-1, keepdims=True), 1e-5)
    red, green, blue = np.moveaxis(balance, -1, 0)
    means = np.array([(red - green).mean(), (blue - green).mean()], dtype=float)
    rg, bg = means.clip(-0.2, 0.2)
    cast = np.array([50*rg - 30*bg, 18*rg - 60*bg], dtype=np.float32)
    if stock == GOLD:
        level = np.clip(-0.33 * (median + 2 - bias_ev), -0.8, 0.8)
        ev = 0.3 * level + 0.2 * np.clip(baseline_ev, -0.6, 0.6)
        cast = cast * np.clip((abs(bg) - 0.015) * 11, 0, 1) * 0.65
        toe, saturation = 2.0, 1.0
    elif stock == PORTRA:
        ev = 0.4 * np.clip(-0.30 * (bright + 0.05 - bias_ev), -0.7, 0.7)
        cast *= 0.5
        toe, saturation = 2.5, 0.95
    else:
        raise ValueError(f"Unsupported film profile {stock!r}")

    gain = np.float32(2**ev)
    fixed_share = 0.72 * _ramp(np.mean(stops < -4), 0.30, 0.80)

    def meter(automatic, fixed):
        lab = _lab(automatic)
        light = lab[..., :1] / 100
        tone = gain * light / (1 + (gain - 1) * light)
        lab[..., :1] = 100*tone + toe*(1 - 2*tone)
        chroma = lab[..., 1:]
        chroma[:] = chroma * saturation + 4*tone*(1 - tone)*cast
        if fixed_share:
            chroma += fixed_share * np.clip(_lab(fixed)[..., 1:] - chroma, -20, 20)
        return _codes(lab, knee=0.94)

    return meter


def neutral_axis(wedge):
    """Mean a*, b* per tenth of L*. Interpolate gaps before smoothing."""
    light, a, b = _lab(wedge / np.float32(65535)).T
    bins = np.rint(light * 10).astype(int).clip(0, 1000)
    x = np.arange(1001)
    count = np.bincount(bins, minlength=x.size)
    used = count > 0

    def mean(channel):
        total = np.bincount(bins, weights=channel, minlength=x.size)
        return np.interp(x, x[used], total[used] / count[used])

    axis = np.column_stack([mean(a), mean(b)]).astype(np.float32)
    return gaussian_filter1d(axis, sigma=7, radius=23, axis=0, mode="nearest")


def _reference(axis, light):
    pos = 10 * light
    index = pos.astype(int).clip(0, 999)
    t = (pos - index.astype(np.float32))[..., None]
    return (1 - t) * axis[index] + t * axis[index + 1]


def _concentration(a, b, weight):
    """Largest weighted share in one broad or two disjoint narrow hue windows."""
    angle = np.arctan2(b, a) * (60 / np.pi)
    left = np.floor(angle).astype(int)
    t = angle - left
    hist = np.bincount((left % 120).ravel(), (weight * (1 - t)).ravel(), minlength=120)
    hist += np.bincount(((left + 1) % 120).ravel(), (weight * t).ravel(), minlength=120)
    hist /= max(hist.sum(), 1)
    bins = np.arange(120)
    distance = np.abs(bins[:, None] - bins)
    degrees = 3 * np.minimum(distance, 120 - distance)
    broad = _ramp(degrees, 33, 19) @ hist
    narrow = _ramp(degrees, 21, 10) @ hist
    pairs = narrow[:, None] + narrow
    return max(broad.max(), pairs[degrees >= 42].max())


def _source_evidence(sample):
    """Evaluate source hue at a common luminance, before negative development."""
    y = sample @ LUMA
    valid = _ramp(y, 0.003, 0.013) * _ramp(y, 4, 2)
    normalized = sample * (0.18 / np.maximum(y, 0.0001))[..., None]
    # Both spaces use D65. Derive the matrix from the published primaries.
    srgb = colour.RGB_COLOURSPACES["sRGB"]
    matrix = np.linalg.solve(
        colour.normalised_primary_matrix(srgb.primaries, srgb.whitepoint),
        colour.RGB_COLOURSPACES["ITU-R BT.2020"].matrix_RGB_to_XYZ,
    )
    rgb = colour.cctf_encoding((normalized @ matrix.T).clip(0, 1), function="sRGB")
    _, a, b = np.moveaxis(_lab(rgb), -1, 0)
    chroma = np.hypot(a, b)
    weight = valid * _ramp(chroma, 4, 14)
    unit = weight / np.maximum(chroma, 1)
    alignment = np.hypot((unit*a).sum(), (unit*b).sum()) / max(weight.sum(), 1e-6)
    warm_axis = (0.5*a + 0.8660254*b) / np.maximum(chroma, 1)
    warmth = (weight * _ramp(warm_axis, 0.65, 0.90)).mean()
    return (
        _ramp(weight.mean(), 0.18, 0.30)
        * _ramp(warmth, 0.25, 0.18)
        * _ramp(alignment, 0.965, 0.95)
    )


def _strength(sample, lab, reference):
    light, a, b = np.moveaxis(lab, -1, 0)
    chroma = np.hypot(a, b)
    axis_chroma = np.linalg.norm(reference, axis=-1)
    projection = (reference * lab[..., 1:]).sum(axis=-1) / (axis_chroma + 0.01)
    # Does the scan share the cast of the neutral wedge at similar lightness?
    agreement = (
        _ramp(projection / np.maximum(axis_chroma, 12), 0.08, 0.94)
        * _ramp(projection / (chroma + 0.1), 0.35, 0.90)
    )
    mid = _ramp(light, 9, 22) * _ramp(light, 91, 77)
    shared = (mid * agreement).sum() / max(mid.sum(), 1)
    base = _ramp(shared, 0.48, 0.72) * _ramp(mid.mean(), 0.24, 0.63)

    # Require a restricted scan palette and evidence of more hues in the source.
    weight = _ramp(light, 8, 19) * _ramp(light, 93, 85) * _ramp(chroma, 4, 14)
    coverage = _ramp(weight.mean(), 0.40, 0.55)
    concentration = _ramp(_concentration(a, b, weight), 0.74, 0.86)
    return float(base * coverage * concentration * _source_evidence(sample))


def _separate(lab, reference, strength):
    light = lab[..., 0]
    fade = _ramp(light, 2, 15) * _ramp(light, 99, 89) * _ramp(reference[..., 1], 2, 19)
    residual = lab[..., 1:] - reference
    da, db = np.moveaxis(residual, -1, 0)
    blue = _ramp(-db, 1, 15)
    side = _ramp(np.abs(da), 5, 29)
    retain = 0.445 - 0.32*blue - 0.15*side*(1 - blue)
    scale = 1 + 0.22 / (1 + (np.hypot(da, db)/26)**2)
    target = residual * scale[..., None] + reference * retain[..., None]
    adjusted = lab.copy()
    adjusted[..., 1:] += (strength * fade)[..., None] * (target - lab[..., 1:])

    # A pixel must be green relative to the wedge and still yellow-green
    # after separation. This is a color test and cannot identify foliage.
    a, b = np.moveaxis(adjusted[..., 1:], -1, 0)
    green = (
        _ramp(-da, 0.5, 4.5) * _ramp(db, -3, 3)
        * _ramp(b, 1, 7) * _ramp(-a, 2, 7)
        * _ramp(-a / np.maximum(np.hypot(a, b), 1), 0.22, 0.58)
    )
    return adjusted, green


@dataclass(frozen=True)
class Decision:
    """Fraction of separation to apply and ceiling on lost yellow to restore."""

    strength: float
    green_return: float


def decide(sample, metered, axis):
    lab = _lab(metered / np.float32(65535))
    reference = _reference(axis, lab[..., 0])
    strength = _strength(sample, lab, reference)
    if not strength:
        return Decision(0.0, 0.0)
    _, green = _separate(lab, reference, strength)
    area = float(green.mean())
    return Decision(strength, float(0.52 * _ramp(area, 0.04, 0.08)))


def apply_decision(metered, axis, decision):
    if not decision.strength:
        return metered
    lab = _lab(metered / np.float32(65535))
    reference = _reference(axis, lab[..., 0])
    adjusted, green = _separate(lab, reference, decision.strength)
    lost_yellow = np.maximum(lab[..., 2] - adjusted[..., 2], 0)
    adjusted[..., 2] += decision.green_return * green * lost_yellow
    result = _codes(adjusted, knee=0.995)
    unchanged = np.all(adjusted == lab, axis=-1, keepdims=True)
    return np.where(unchanged, metered, result)
