"""Find what is drawn in an image besides text: straight borders, coloured areas, remaining strokes."""

import math
from dataclasses import replace
from statistics import median

import cv2
import numpy as np

from .color import NAMES, nearest
from .model import Area, Box, Line, Segment

Interval = tuple[float, float, float]  # position across the line, start, end


def char_width(lines: list[Line], width: int) -> float:
    """Typical width of one letter; it sets the scale of the character grid."""
    if not lines:
        return width / 100
    return max(1.0, median(w for line in lines for w in [line.box.width / len(line.text)] * len(line.text)))


def shrink(pixels: np.ndarray, lines: list[Line], side: int) -> tuple[np.ndarray, list[Line], float]:
    """Reduce a photo to at most `side` pixels, with its text boxes. Returns the scale used."""
    height, width = pixels.shape[:2]
    scale = side / max(height, width)
    if scale >= 1:
        return pixels, lines, 1.0
    small = cv2.resize(pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return small, [replace(t, box=t.box.scaled(scale)) for t in lines], scale


def level(pixels: np.ndarray, lines: list[Line]) -> tuple[np.ndarray, list[Line]]:
    """Turn a tilted photo upright, using the common slope of its text."""
    slope = median(line.angle for line in lines) if lines else 0.0
    if not math.radians(0.3) < abs(slope) < math.radians(30):
        return pixels, lines
    height, width = pixels.shape[:2]
    cos, sin = math.cos(slope), math.sin(slope)
    corners = np.array([[0, 0], [width, 0], [0, height], [width, height]]) @ np.array(
        [[cos, -sin], [sin, cos]]
    )
    left, top = corners.min(axis=0)
    size = np.ceil(np.ptp(corners, axis=0)).astype(int)
    matrix = np.array([[cos, sin, -left], [-sin, cos, -top]])
    turned = cv2.warpAffine(pixels, matrix, size.tolist(), borderMode=cv2.BORDER_REPLICATE)
    out = []
    for line in lines:
        cx, cy = matrix @ ((line.box.x0 + line.box.x1) / 2, line.box.cy, 1)
        half_w = line.box.width / 2
        # The outline of a sloped line is taller than its letters.
        half_h = max(line.box.height - line.box.width * abs(math.tan(slope)), line.box.height / 4) / 2
        out.append(Line(line.text, Box(cx - half_w, cy - half_h, cx + half_w, cy + half_h), line.score))
    return turned, out


def is_flat(pixels: np.ndarray) -> bool:
    """True for screenshots, diagrams and charts: most neighbouring pixels are equal, unlike in a photo."""
    rows = len(pixels) - len(pixels) % 2
    upper, lower = (pixels[i:rows:8].astype(np.int16) for i in (0, 1))  # every eighth row is a fair sample
    lower = lower[: len(upper)]
    upper = upper[: len(lower)]
    same = (np.abs(lower - upper)[:, 1:].max(axis=2) <= 2) & (np.abs(np.diff(lower, axis=1)).max(axis=2) <= 2)
    return float(same.mean()) > 0.6


def _edges(pixels: np.ndarray, axis: int, lines: list[Line]) -> np.ndarray:
    """Colour steps along an axis, 0-255, blanked where text stands."""
    p = pixels.astype(np.int16)
    step = np.zeros(pixels.shape[:2], np.uint8)
    diff = np.abs(np.diff(p, axis=axis)).max(axis=2).astype(np.uint8)
    step[: diff.shape[0], : diff.shape[1]] = diff
    for line in lines:
        # Text outlines are generous and may cover a border, so blank a little less.
        inset = line.box.height * 0.12
        y0, y1 = int(line.box.y0 + inset), int(line.box.y1 - inset) + 1
        step[max(0, y0) : max(0, y1), max(0, int(line.box.x0)) : max(0, int(line.box.x1) + 1)] = 0
    return step


def _runs(mask: np.ndarray, length: int, flat: bool) -> list[Interval]:
    """Horizontal runs of at least `length` pixels."""
    if not flat:
        # A photographed line is slightly sloped and steps between rows. A screenshot needs no such
        # tolerance, and with it the top of a circle would count as straight.
        mask = cv2.dilate(mask, np.ones((3, 1), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, length), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    return [(y + h / 2, x, x + w) for x, y, w, h, _ in stats[1:].tolist() if h <= max(8, w / 8)]


def join(runs: list[Interval], near: float, gap: float) -> list[Interval]:
    """Merge runs that are one border: the two edges of a stroke, or parts split by text."""
    out: list[Interval] = []
    group: list[Interval] = []

    def close() -> None:
        if not group:
            return
        at = sum(g[0] for g in group) / len(group)
        start, end = None, 0.0
        for _, a, b in sorted(group, key=lambda g: g[1]):
            if start is None:
                start, end = a, b
            elif a <= end + gap:
                end = max(end, b)
            else:
                out.append((at, start, end))
                start, end = a, b
        out.append((at, start, end))

    for run in sorted(runs):
        if group and run[0] - group[0][0] > near:
            close()
            group = []
        group.append(run)
    close()
    return out


def snap(runs: list[Interval], across: list[Interval], reach: float) -> list[Interval]:
    """Extend line ends to a crossing border nearby, which closes rounded corners."""

    def end(at: float, value: float) -> float:
        hits = [c[0] for c in across if abs(c[0] - value) <= reach and c[1] - reach <= at <= c[2] + reach]
        return min(hits, key=lambda x: abs(x - value), default=value)

    return [(at, end(at, a), end(at, b)) for at, a, b in runs]


def borders(
    pixels: np.ndarray, lines: list[Line], char: float, flat: bool
) -> tuple[list[Segment], np.ndarray]:
    """Straight borders, and a mask of the strokes that are not part of one."""
    threshold = 9 if flat else 28
    down, right = _edges(pixels, 0, lines), _edges(pixels, 1, lines)
    shortest = round(max(12, 2.5 * char) if flat else max(24, pixels.shape[1] / 12))
    flat_runs = _runs((down > threshold).astype(np.uint8), shortest, flat)
    tall_runs = _runs((right > threshold).astype(np.uint8).T, shortest, flat)
    row_gap, near = 4 * char, max(3.0, 0.8 * char)
    across = join(flat_runs, near, 2 * char)
    upright = join(tall_runs, near, row_gap)
    reach = max(6.0, 2 * char)
    across, upright = snap(across, upright, reach), snap(upright, across, reach)

    segments = [Segment(a, at, b, at) for at, a, b in across if b > a]
    segments += [Segment(at, a, at, b) for at, a, b in upright if b > a]

    strokes = (np.maximum(down, right) > 40).astype(np.uint8)
    pad = max(2, round(near / 2))
    for s in segments:
        cv2.rectangle(
            strokes, (int(s.x0) - pad, int(s.y0) - pad), (int(s.x1) + pad, int(s.y1) + pad), 0, thickness=-1
        )
    return segments, strokes.astype(bool)


def areas(pixels: np.ndarray, char: float) -> list[Area]:
    """Areas filled with one colour that is not the page colour, largest first."""
    names = nearest(pixels)
    page = int(np.bincount(names.ravel()).argmax())
    smallest = max(2 * char, 6)
    out = []
    for i in np.unique(names):
        if i == page:
            continue
        mask = cv2.morphologyEx((names == i).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
        for x, y, w, h, count in stats[1:].tolist():
            # Thin or sparse regions are borders and letters.
            if min(w, h) >= smallest and count >= 0.3 * w * h:
                out.append(Area(NAMES[i], Box(x, y, x + w, y + h)))
    return sorted(out, key=lambda a: -a.box.area)


def text_colors(pixels: np.ndarray, line: Line) -> tuple[np.ndarray, np.ndarray]:
    """RGB of the letters and of the background behind them."""
    b = line.box
    height, width = pixels.shape[:2]
    x0, y0 = min(width - 1, max(0, int(b.x0))), min(height - 1, max(0, int(b.y0)))
    crop = pixels[y0 : max(y0 + 1, int(b.y1)), x0 : max(x0 + 1, int(b.x1))].reshape(-1, 3)
    coarse = (crop >> 4).astype(np.int32) @ np.array([256, 16, 1])
    back = np.median(crop[coarse == np.bincount(coarse).argmax()], axis=0)
    distance = np.abs(crop - back).sum(axis=1)
    letters = np.median(crop[distance >= 0.75 * distance.max()], axis=0)
    return letters.astype(np.uint8), back.astype(np.uint8)
