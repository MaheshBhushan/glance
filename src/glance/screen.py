"""Redraw an image on a character grid: borders, text and strokes where they are in the image."""

from dataclasses import dataclass

import cv2
import numpy as np

from .model import Line, Segment

UP, DOWN, LEFT, RIGHT = 1, 2, 4, 8
GLYPHS = " │││─┘┐┤─└┌├─┴┬┼"  # indexed by the directions a cell connects to
BRAILLE = np.array([[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]])
MAX_COLUMNS = 160


@dataclass(slots=True)
class Screen:
    cells: np.ndarray  # one character per cell
    edges_x: np.ndarray  # pixel position of each column border
    edges_y: np.ndarray
    owner: np.ndarray  # index of the text line in a cell, or -1

    def plain(self) -> str:
        return "\n".join("".join(row).rstrip() for row in self.cells).strip("\n")


def text_rows(lines: list[Line]) -> list[list[Line]]:
    rows: list[list[Line]] = []
    for line in sorted(lines, key=lambda t: t.box.cy):
        if rows:
            first = rows[-1][0]
            if line.box.cy - first.box.cy < min(line.box.height, first.box.height) / 2:
                rows[-1].append(line)
                continue
        rows.append([line])
    return [sorted(row, key=lambda t: t.box.x0) for row in rows]


def _place_rows(
    lines: list[Line], levels: list[float], cell: float
) -> tuple[dict[int, int], dict[float, int]]:
    """Give every row of text and every horizontal border its own row, keeping gaps in proportion."""
    anchors: list[tuple[float, list[Line] | None]] = [(y, None) for y in levels]
    anchors += [(sum(t.box.cy for t in row) / len(row), row) for row in text_rows(lines)]
    anchors.sort(key=lambda a: a[0])
    of_text, of_level = {}, {}
    row, previous = 0, 0.0
    for y, texts in anchors:
        row += max(1, round((y - previous) / cell))
        previous = y
        if texts is None:
            of_level[y] = row
        else:
            of_text.update({id(t): row for t in texts})
    return of_text, of_level


def _place_columns(
    lines: list[Line], uprights: list[Segment], of_text: dict[int, int], cell: float
) -> tuple[dict[int, int], dict[float, int]]:
    """Choose columns so that text keeps its full length and stays on its side of every border."""
    levels = sorted({s.x0 for s in uprights})
    starts: list[list[Line]] = []
    for line in sorted(lines, key=lambda t: t.box.x0):
        if starts and line.box.x0 - starts[-1][0].box.x0 < cell / 2:
            starts[-1].append(line)  # left-aligned text shares a column
        else:
            starts.append([line])
    node = {x: i for i, x in enumerate(levels)}
    node_of = {id(t): len(levels) + i for i, group in enumerate(starts) for t in group}
    column = np.array([round(x / cell) for x in levels] + [round(g[0].box.x0 / cell) for g in starts], int)

    # Each rule says: node b stands at least `d` columns right of node a.
    rules = [(node[a], node[b], 1) for a, b in zip(levels, levels[1:], strict=False)]
    by_row: dict[int, list[Line]] = {}
    for line in sorted(lines, key=lambda t: t.box.x0):
        by_row.setdefault(of_text[id(line)], []).append(line)
    for row in by_row.values():
        rules += [
            (node_of[id(a)], node_of[id(b)], len(a.text) + 1) for a, b in zip(row, row[1:], strict=False)
        ]
    for line in lines:
        middle = (line.box.x0 + line.box.x1) / 2
        beside = [s.x0 for s in uprights if s.y0 <= line.box.cy <= s.y1]
        if before := [x for x in beside if x < middle]:
            rules.append((node[max(before)], node_of[id(line)], 1))
        if after := [x for x in beside if x >= middle]:
            rules.append((node_of[id(line)], node[min(after)], len(line.text)))
    if rules:
        a, b, d = np.array(sorted(rules)).T
        for _ in range(len(column) + 1):  # the bound ends the loop if rules contradict each other
            moved = column.copy()
            np.maximum.at(moved, b, column[a] + d)
            if (moved == column).all():
                break
            column = moved
    return (
        {id(t): int(column[node_of[id(t)]]) for t in lines},
        {x: int(column[node[x]]) for x in levels},
    )


def _scale(points: dict[float, int], size: int, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Pixel and cell coordinates of the anchors, both increasing, for interpolation between them."""
    pixels, cells = [0.0], [0.0]
    for pixel, at in sorted(points.items()):
        if pixel > pixels[-1] and at + 0.5 > cells[-1]:
            pixels.append(pixel)
            cells.append(at + 0.5)
    if size > pixels[-1]:
        cells.append(cells[-1] + max(0.5, (size - pixels[-1]) / cell))
        pixels.append(size)
    return np.array(pixels), np.array(cells)


def draw(
    lines: list[Line],
    segments: list[Segment],
    strokes: np.ndarray | None,
    size: tuple[int, int],
    char: float,
    max_columns: int = MAX_COLUMNS,
) -> Screen:
    width, height = size
    cell_w = max(char, width / max_columns)
    cell_h = 2 * cell_w  # a terminal cell is about twice as tall as it is wide
    uprights = [s for s in segments if s.x0 == s.x1]
    levels = [s for s in segments if s.y0 == s.y1]

    of_text, of_level = _place_rows(lines, sorted({s.y0 for s in levels}), cell_h)
    text_column, of_upright = _place_columns(lines, uprights, of_text, cell_w)

    px, cx = _scale(of_upright or {t.box.x0: text_column[id(t)] for t in lines}, width, cell_w)
    py, cy = _scale({**{t.box.cy: of_text[id(t)] for t in lines}, **of_level}, height, cell_h)

    def column(x: float) -> int:
        return of_upright[x] if x in of_upright else int(np.interp(x, px, cx))

    def row(y: float) -> int:
        return of_level[y] if y in of_level else int(np.interp(y, py, cy))

    ends = [text_column[id(t)] + len(t.text) for t in lines]
    columns = max([int(np.ceil(cx[-1])), *ends, *(c + 1 for c in of_upright.values())])
    rows = max(
        [int(np.ceil(cy[-1])), *(r + 1 for r in of_text.values()), *(r + 1 for r in of_level.values())]
    )

    links = np.zeros((rows, columns), np.uint8)
    for s in levels:
        a, b, r = min(column(s.x0), columns - 1), min(column(s.x1), columns - 1), of_level[s.y0]
        links[r, a:b] |= RIGHT
        links[r, a + 1 : b + 1] |= LEFT
    for s in uprights:
        a, b, c = min(row(s.y0), rows - 1), min(row(s.y1), rows - 1), of_upright[s.x0]
        links[a:b, c] |= DOWN
        links[a + 1 : b + 1, c] |= UP
    cells = np.array(list(GLYPHS))[links]

    if strokes is not None and strokes.any():
        # Everything that is not a straight border (icons, curves, arrows) becomes braille dots.
        ys, xs = np.nonzero(strokes)
        dx = np.minimum((np.interp(xs, px, cx) * 2).astype(int), columns * 2 - 1)
        dy = np.minimum((np.interp(ys, py, cy) * 4).astype(int), rows * 4 - 1)
        dots = np.zeros((rows * 4, columns * 2), bool)
        dots[dy, dx] = True
        grid = dots.reshape(rows, 4, columns, 2).transpose(0, 2, 1, 3)
        codes = (grid * BRAILLE).sum(axis=(2, 3))
        free = (links == 0) & (codes > 0)
        cells[free] = [chr(0x2800 + c) for c in codes[free]]

    owner = np.full((rows, columns), -1)
    for i, line in enumerate(lines):
        r, c = of_text[id(line)], text_column[id(line)]
        cells[r, c : c + len(line.text)] = list(line.text)
        owner[r, c : c + len(line.text)] = i
    edges_x = np.interp(np.arange(columns + 1), cx, px)
    edges_y = np.interp(np.arange(rows * 2 + 1) / 2, cy, py)
    return Screen(cells, edges_x, edges_y, owner)


def _backdrop(
    pixels: np.ndarray, lines: list[Line], styles: list[tuple[np.ndarray, np.ndarray]], cell: int, flat: bool
) -> np.ndarray:
    """The image without what the screen draws itself, so letters and borders do not show twice."""
    clean = pixels.copy()
    for line, (_, back) in zip(lines, styles, strict=True):
        b = line.box
        clean[max(0, int(b.y0)) : max(0, int(b.y1) + 1), max(0, int(b.x0)) : max(0, int(b.x1) + 1)] = back
    if flat:
        return cv2.medianBlur(
            clean, min(255, max(3, cell | 1))
        )  # a median drops thin lines, keeps areas crisp
    return cv2.blur(clean, (max(1, cell // 2), max(1, cell // 2)))


def colored(
    screen: Screen,
    pixels: np.ndarray,
    lines: list[Line],
    styles: list[tuple[np.ndarray, np.ndarray]],
    flat: bool,
) -> str:
    """The screen in 24-bit colour: empty cells show the image itself, two pixels per cell."""
    rows, columns = screen.cells.shape
    height, width = pixels.shape[:2]
    soft = _backdrop(pixels, lines, styles, round(width / columns), flat)
    xs = np.clip((screen.edges_x[:-1] + screen.edges_x[1:]) / 2, 0, width - 1).astype(int)
    ys = np.clip((screen.edges_y[:-1] + screen.edges_y[1:]) / 2, 0, height - 1).astype(int)
    shade = soft[ys][:, xs]
    out = []
    for r in range(rows):
        parts, last = [], None
        for c in range(columns):
            char, top, bottom = screen.cells[r, c], shade[2 * r, c], shade[2 * r + 1, c]
            if screen.owner[r, c] >= 0:
                ink, back = styles[screen.owner[r, c]]
            elif char == " ":
                char, ink, back = "▀", top, bottom
            else:
                back = top
                x0, x1 = int(screen.edges_x[c]), int(screen.edges_x[c + 1]) + 1
                y0, y1 = int(screen.edges_y[2 * r]), int(screen.edges_y[2 * r + 2]) + 1
                patch = pixels[y0:y1, x0:x1].reshape(-1, 3)
                distance = np.abs(patch.astype(np.int16) - back).sum(axis=1)
                ink = patch[distance.argmax()] if len(patch) else back
            style = (*ink.tolist(), *back.tolist())
            if style != last:
                parts.append("\x1b[38;2;{};{};{};48;2;{};{};{}m".format(*style))
                last = style
            parts.append(char)
        out.append("".join(parts) + "\x1b[0m")
    return "\n".join(out)
