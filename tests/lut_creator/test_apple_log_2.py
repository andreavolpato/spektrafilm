"""Apple Log 2 camera inputs across the LUT registry and the OCIO export."""
import colour
import numpy as np
import pytest

from spektrafilm_lut_creator import color_spaces as cs
from spektrafilm_lut_creator import ocio_emit
from spektrafilm_lut_creator.builders import BundleBuilder

from .factories import make_bundle_spec


def test_apple_log_2_uses_the_same_curve_but_different_primaries():
    assert cs.resolve("applelog2") == "Apple Log 2"
    assert cs.resolve("applelog") == "Apple Log"
    assert cs.get("Apple Log 2").role == ("input",)
    assert cs.get("Apple Log").primaries == "ITU-R BT.2020"
    neutral = np.repeat(np.linspace(0, 1, 11)[:, None], 3, axis=1)
    np.testing.assert_allclose(cs.to_xyz(neutral, "Apple Log 2"),
                               cs.to_xyz(neutral, "Apple Log"), atol=1e-12, rtol=0)

    # D65 XYZ for full-strength linear primaries, including the negative
    # blue Y component. A matched encode/decode round trip alone misses a
    # substitution of another gamut in both directions.
    rgb = cs.encode_cctf(np.eye(3), "Apple Log")
    expected = [[0.6514914802, 0.2704812904, -0.0233638324],
                [0.2215531133, 0.8160372589, -0.0350875971],
                [0.0774113336, -0.0865185493, 1.1475091803]]
    np.testing.assert_allclose(cs.to_xyz(rgb, "Apple Log 2"), expected, atol=1e-9, rtol=0)


def test_apple_wide_gamut_preserves_a_host_definition(monkeypatch):
    original = colour.RGB_COLOURSPACES
    spaces = type(original)(original.copy())
    monkeypatch.setattr(colour, "RGB_COLOURSPACES", spaces)
    correct = spaces[cs.get("Apple Log 2").primaries]
    # Matching forward conversion is insufficient for QA's XYZ -> camera path.
    host = colour.RGB_Colourspace(
        "Apple Wide Gamut", correct.primaries, correct.whitepoint,
        matrix_RGB_to_XYZ=correct.matrix_RGB_to_XYZ, matrix_XYZ_to_RGB=np.eye(3),
    )
    spaces[host.name] = host
    key = cs._apple_wide_gamut()
    assert spaces[host.name] is host
    np.testing.assert_allclose(spaces[key].matrix_XYZ_to_RGB, correct.matrix_XYZ_to_RGB)
    assert cs._apple_wide_gamut() == key


def test_apple_log_2_is_input_only():
    source = make_bundle_spec(ocio_config=True, input_color_space="applelog2")
    assert ocio_emit.is_supported(source)
    assert ocio_emit.unsupported_reason(source) == ""
    destination = make_bundle_spec(ocio_config=True, output_color_space="applelog2")
    assert not ocio_emit.is_supported(destination)
    assert "Apple Log 2" in ocio_emit.unsupported_reason(destination)


@pytest.mark.parametrize("camera,ap0", [
    ("Apple Log",   (0.153334766, 0.083515430, 0.032948254)),
    ("Apple Log 2", (0.160302015, 0.091223177, 0.026405713)),
])
def test_apple_log_reference_vectors(camera, ap0):
    """Use OCIO's published non-neutral sample to distinguish the two gamuts."""
    # https://github.com/AcademySoftwareFoundation/OpenColorIO/blob/v2.6.0/tests/cpu/transforms/BuiltinTransform_tests.cpp#L540-L548
    ocio = pytest.importorskip("PyOpenColorIO")

    spec = make_bundle_spec(input_color_space=camera, ocio_config=True)
    bundle = BundleBuilder(spec).build()
    config = ocio.Config.CreateFromStream(ocio_emit.emit_ocio_config(bundle, spec))
    config.validate()
    assert (config.getMajorVersion(), config.getMinorVersion()) == (2, 4)

    # Exercise both directions independently. A round trip alone would
    # also pass if the same wrong primaries were used in both directions.
    encoded = (0.5, 0.4, 0.3)
    for src, dst, sample, expected in (
        (camera, "ACES2065-1", encoded, ap0),
        ("ACES2065-1", camera, ap0, encoded),
    ):
        rgb = np.array([sample], dtype=np.float32)
        config.getProcessor(src, dst).getDefaultCPUProcessor().applyRGB(rgb)
        np.testing.assert_allclose(rgb[0], expected, atol=1e-6, rtol=0)
