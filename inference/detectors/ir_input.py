"""IR gray conversion shared by panel detection, the Hotspot detector and RAG."""
from PIL import Image, ImageChops, ImageEnhance, ImageOps


def grayscale_hotspot_source(source: Image.Image, color_brightness: float = 1.0) -> Image.Image:
    """Convert the real input, scaling only originally colored imagery."""
    native_gray = is_native_gray(source)
    gray = ImageOps.grayscale(source).convert('RGB')
    return gray if native_gray or color_brightness == 1.0 else ImageEnhance.Brightness(gray).enhance(color_brightness)


def is_native_gray(source: Image.Image) -> bool:
    if source.mode == "L":
        return True
    if source.mode not in {"RGB", "RGBA"}:
        return False
    channels = source.convert("RGB").split()
    return ImageChops.difference(channels[0], channels[1]).getbbox() is None and ImageChops.difference(
        channels[0], channels[2]
    ).getbbox() is None
