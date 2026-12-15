from PIL import Image, ImageEnhance, ImageOps

from inference.detectors.ir_input import grayscale_hotspot_source, is_native_gray


def test_native_gray_l_and_rgb_keep_pixels_at_gray80():
    gray = Image.new("L", (3, 1))
    gray.putdata([0, 128, 255])
    expected = gray.convert("RGB")
    for source in (gray, expected):
        assert grayscale_hotspot_source(source, .8).tobytes() == expected.tobytes()
        assert is_native_gray(source)


def test_color_gray80_matches_pillow_conversion():
    source = Image.new("RGB", (2, 1))
    source.putdata([(240, 30, 90), (10, 10, 11)])
    expected = ImageEnhance.Brightness(ImageOps.grayscale(source).convert("RGB")).enhance(.8)
    assert grayscale_hotspot_source(source, .8).tobytes() == expected.tobytes()
    assert not is_native_gray(source)
    assert grayscale_hotspot_source(source).tobytes() == ImageOps.grayscale(source).convert("RGB").tobytes()
