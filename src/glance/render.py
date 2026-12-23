"""Turn a Glance into text. Data in, string out, no IO."""

import math
from collections import Counter
from dataclasses import asdict
from statistics import median
from string import ascii_letters

from .model import Box, Glance, Line, Thing

MAP_COLUMNS = 64
MAX_LISTED = 40
SCALE = "percent of width from the left, percent of height from the top"
CELL_ASPECT = 2  # a terminal cell is about twice as tall as it is wide


def layout(lines: list[Line]) -> str:
    """Place each line on a character grid, so columns, tables and indentation survive."""
    if not lines:
        return ""
    # A photographed page is rarely level: undo the common slope, or rows drift into each other.
    slope = median(line.angle for line in lines)
    cos, sin = math.cos(slope), math.sin(slope)
    char = median(w for line in lines for w in [line.box.width / len(line.text)] * len(line.text))

    placed = []
    for line in lines:
        cx = (line.box.x0 + line.box.x1) / 2
        x = cx * cos + line.box.cy * sin - line.box.width / 2
        y = line.box.cy * cos - cx * sin
        # The outline of a sloped line is taller than its letters.
        height = max(line.box.height - line.box.width * abs(math.tan(slope)), char)
        placed.append((x, y, height, line.text))
    placed.sort(key=lambda p: p[1])

    rows: list[list[tuple[float, float, float, str]]] = []
    for item in placed:
        if rows:
            first = rows[-1][0]
            if item[1] - first[1] < min(item[2], first[2]) / 2:
                rows[-1].append(item)
                continue
        rows.append([item])

    left = min(p[0] for p in placed)
    out: list[str] = []
    previous = None
    for row in rows:
        y, height = median(p[1] for p in row), median(p[2] for p in row)
        if previous and y - previous[0] > 1.25 * (height + previous[1]):
            out.append("")
        previous = (y, height)
        text = ""
        for x, _, _, words in sorted(row):
            column = round((x - left) / char)
            text = text.ljust(max(column, len(text) + 2 if text else 0)) + words
        out.append(text)
    return "\n".join(out)


def mark(i: int) -> str:
    """One character per object, so neighbours on the map cannot run together."""
    return ascii_letters[i] if i < len(ascii_letters) else "*"


def object_map(things: list[Thing], width: int, height: int) -> str:
    """Draw lettered boxes where the objects are."""
    rows = max(4, min(48, round(MAP_COLUMNS * height / width / CELL_ASPECT)))
    grid = [[" "] * MAP_COLUMNS for _ in range(rows)]

    def cells(thing: Thing) -> tuple[int, int, int, int]:
        b = thing.box
        x0 = min(MAP_COLUMNS - 1, int(b.x0 / width * MAP_COLUMNS))
        y0 = min(rows - 1, int(b.y0 / height * rows))
        x1 = min(MAP_COLUMNS - 1, max(x0, math.ceil(b.x1 / width * MAP_COLUMNS) - 1))
        y1 = min(rows - 1, max(y0, math.ceil(b.y1 / height * rows) - 1))
        return x0, y0, x1, y1

    # Large boxes first, so small objects stay visible on top of them.
    order = sorted(range(len(things)), key=lambda i: -things[i].box.area)
    for i in order:
        x0, y0, x1, y1 = cells(things[i])
        if x1 == x0 or y1 == y0:
            continue  # too small for an outline; its letter marks it
        for x in range(x0 + 1, x1):
            grid[y0][x] = grid[y1][x] = "─"
        for y in range(y0 + 1, y1):
            grid[y][x0] = grid[y][x1] = "│"
        grid[y0][x0], grid[y0][x1], grid[y1][x0], grid[y1][x1] = "┌┐└┘"
    for i in order:
        x0, y0, x1, y1 = cells(things[i])
        grid[y0][x0 + 1 if x1 - x0 > 1 and y1 > y0 else x0] = mark(i)

    border = "+" + "-" * MAP_COLUMNS + "+"
    return "\n".join([border, *("|" + "".join(row) + "|" for row in grid), border])


def uncertain(lines: list[Line]) -> str:
    doubtful = [f'"{line.text}" {line.score:.0%}' for line in lines if line.score < 0.8]
    return "uncertain readings: " + ", ".join(doubtful) if doubtful else ""


def styles(g: Glance) -> str:
    """Text whose colours differ from the most common ones; colour often marks errors, links and buttons."""
    weight: Counter[str] = Counter()
    for line, style in zip(g.lines, g.text_colors, strict=True):
        weight[style] += len(line.text)
    usual = weight.most_common(1)[0][0]
    rows = [f"text colors (the rest is {usual}):"]
    for style in list(weight)[:MAX_LISTED]:
        if style != usual:
            texts = [t.text for t, s in zip(g.lines, g.text_colors, strict=True) if s == style]
            more = f" and {len(texts) - 8} more" if len(texts) > 8 else ""
            rows.append(f"  {style}: " + ", ".join(f'"{t[:60]}"' for t in texts[:8]) + more)
    return "\n".join(rows) if len(rows) > 1 else ""


def percent(box: Box, g: Glance) -> str:
    x0, x1 = (round(100 * v / g.width) for v in (box.x0, box.x1))
    y0, y1 = (round(100 * v / g.height) for v in (box.y0, box.y1))
    return f"x {x0}-{x1}  y {y0}-{y1}"


def as_text(g: Glance) -> str:
    colors = ", ".join(f"{name} {share:.0%}" for name, share in g.colors[:5] if share >= 0.03)
    parts = [f"image: {g.source} ({g.width}x{g.height} px)\ncolors: {colors}"]
    if g.caption:
        parts.append(f"description (from a small model, can be wrong; trust the rest):\n{g.caption}")
    if g.screen:
        parts.append(
            f"screen (the image redrawn: borders, text, and braille dots for other shapes):\n{g.screen}"
        )
    if g.lines:
        if not g.screen:
            parts.append(f"text (placed as in the image):\n{layout(g.lines)}")
        if doubtful := uncertain(g.lines):
            parts.append(doubtful)
    else:
        parts.append("text: none found")
    if g.text_colors and (colored := styles(g)):
        parts.append(colored)
    if g.areas:
        rows = [f"filled areas ({SCALE}):"]
        rows += [f"  {a.color}  {percent(a.box, g)}" for a in g.areas[:MAX_LISTED]]
        if len(g.areas) > MAX_LISTED:
            rows.append(f"  and {len(g.areas) - MAX_LISTED} smaller ones")
        parts.append("\n".join(rows))
    if g.things:
        pad = max(len(t.label) for t in g.things)
        rows = [f"objects ({SCALE}):"]
        for i, t in enumerate(g.things):
            rows.append(f"  {mark(i)} {t.label:<{pad}}  {percent(t.box, g)}")
        parts.append("\n".join(rows))
        if not g.borders:  # a drawn screen already shows where things are
            parts.append(f"map (letters are the objects above):\n{object_map(g.things, g.width, g.height)}")
    return "\n\n".join(parts)


def as_dict(g: Glance) -> dict:
    """The whole result; boxes are pixels in the upright image."""
    return asdict(g) | {"colors": dict(g.colors), "layout": layout(g.lines)}
