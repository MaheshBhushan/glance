"""Name the colours in an image."""

from functools import cache

import numpy as np
from PIL import Image

NAMED = {
    "black": (15, 15, 15), "dark gray": (70, 70, 70), "gray": (130, 130, 130),
    "light gray": (200, 200, 200), "white": (250, 250, 250), "red": (205, 35, 35),
    "dark red": (110, 20, 25), "orange": (240, 135, 30), "brown": (115, 75, 45),
    "tan": (195, 160, 120), "yellow": (245, 215, 50), "olive": (115, 115, 45),
    "green": (55, 160, 70), "dark green": (25, 75, 40), "light green": (160, 215, 150),
    "teal": (25, 140, 140), "light blue": (155, 200, 240), "blue": (35, 100, 220),
    "navy": (20, 30, 85), "purple": (125, 55, 165), "pink": (240, 155, 185),
}  # fmt: skip
NAMES = list(NAMED)


def to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB 0-255 to CIELAB, where distance follows how different two colours look."""
    c = rgb.astype(np.float32) / 255
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array(
        [[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]], np.float32
    )
    xyz /= np.array([0.9505, 1.0, 1.089], np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    x, y, z = f[..., 0], f[..., 1], f[..., 2]
    return np.stack([116 * y - 16, 500 * (x - y), 200 * (y - z)], axis=-1)


PALETTE = to_lab(np.array(list(NAMED.values())))


def nearest(pixels: np.ndarray) -> np.ndarray:
    """Index into NAMES of the closest colour, for every pixel."""
    # Rounding to 5 bits leaves 32768 possible colours, so a lookup table replaces the arithmetic.
    p = (pixels >> 3).astype(np.int32)
    return _table()[p[..., 0] << 10 | p[..., 1] << 5 | p[..., 2]]


@cache
def _table() -> np.ndarray:
    n = np.arange(32768)
    lab = to_lab(np.stack([n >> 10, n >> 5 & 31, n & 31], axis=-1) * 8 + 4)
    return ((lab[:, None] - PALETTE[None]) ** 2).sum(axis=-1).argmin(axis=1).astype(np.uint8)


def dominant(image: Image.Image) -> list[tuple[str, float]]:
    """Colour names with their share of the area, largest first."""
    pixels = np.asarray(image.resize((96, 96), Image.Resampling.NEAREST))
    share = np.bincount(nearest(pixels).ravel(), minlength=len(NAMES)) / (96 * 96)
    return [(NAMES[i], float(share[i])) for i in np.argsort(-share, kind="stable") if share[i] > 0]
