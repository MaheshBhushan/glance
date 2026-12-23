"""Look at one image: decode it, run the engines, and compose the answer."""

import io
import json
from argparse import Namespace
from functools import cached_property
from threading import RLock

import numpy as np
from PIL import Image, ImageOps

from . import color, render, screen, shapes
from .color import NAMES, nearest
from .model import Glance, Segment
from .ocr import Reader, sideways

FEW_LINES = 5  # an image with less text than this is a picture first


def decode(data: bytes, rotate: int) -> Image.Image:
    with Image.open(io.BytesIO(data)) as opened:
        image = ImageOps.exif_transpose(opened)
        if image.has_transparency_data:
            # Transparent pixels often hold black; show them on white, as a viewer would.
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
        image = image.convert("RGB")
    return image.rotate(-rotate, expand=True) if rotate else image


def redraw(g: Glance, image: Image.Image, columns: int | None) -> tuple[bool, str]:
    """Fill in the borders, areas, text colours and the redrawn screen.

    With `columns` the screen is in colour and fitted to a terminal that wide. Returns whether this
    is an ordinary photo, which borders cannot describe, and a note for the user.
    """
    pixels, lines, scale = np.asarray(image), g.lines, 1.0
    flat = shapes.is_flat(pixels)
    if not flat:
        pixels, lines, scale = shapes.shrink(pixels, lines, 1600)
    pixels, lines = shapes.level(pixels, lines)
    char = shapes.char_width(lines, pixels.shape[1])
    # Walls, shelves and shadows in an ordinary photo would all count as borders.
    document = len(lines) >= FEW_LINES
    borders, strokes = [], None
    if flat or document:
        borders, strokes = shapes.borders(pixels, lines, char, flat)
        g.borders = [Segment(*(v / scale for v in (s.x0, s.y0, s.x1, s.y1))) for s in borders]
    inks = [shapes.text_colors(pixels, line) for line in lines]
    if flat:
        g.areas = shapes.areas(pixels, char)
        g.text_colors = [" on ".join(NAMES[i] for i in nearest(np.stack(pair))) for pair in inks]
    photo = not (flat or document)
    if photo and columns is None:
        return True, ""
    drawn = screen.draw(
        lines,
        borders,
        strokes if flat else None,
        (pixels.shape[1], pixels.shape[0]),
        char,
        columns or screen.MAX_COLUMNS,
    )
    if columns is None:
        g.screen = drawn.plain()
        return photo, ""
    # Without automatic wrapping a screen wider than the terminal is cut off instead of falling apart.
    g.screen = f"\x1b[?7l{screen.colored(drawn, pixels, lines, inks, flat)}\x1b[?7h"
    needed = drawn.cells.shape[1]
    if needed <= columns:
        return photo, ""
    return photo, (
        f"glance: {g.source}: the terminal shows {columns} of {needed} columns; "
        "widen it, shrink its font, or use: glance --color always IMAGE | less -RS"
    )


class Looker:
    """The engines, each loaded when first needed and kept for the next image."""

    def __init__(self) -> None:
        self._lock = RLock()
        self._florence = None

    @cached_property
    def _reader(self) -> Reader:
        return Reader()

    def reader(self) -> Reader:
        with self._lock:
            return self._reader

    def florence(self, brief: bool = False):
        with self._lock:
            if self._florence is None:
                from .vision import BRIEF_SIDE, SIDE, Florence

                self._florence = Florence(BRIEF_SIDE if brief else SIDE)
            return self._florence

    def warm(self, pictures: bool, brief: bool = False) -> None:
        """Load ahead of the first image, but never start a download the user did not cause."""
        self.reader()
        if pictures:
            from .vision import cached_model

            if cached_model():
                self.florence(brief)

    def answer(self, data: bytes, name: str, args: Namespace, columns: int | None) -> tuple[str, str]:
        """Return the text for stdout and the notes for stderr."""
        try:
            image = decode(data, args.rotate)
        except Image.UnidentifiedImageError:
            raise ValueError("not an image that can be read") from None
        except Image.DecompressionBombError as e:
            raise ValueError(str(e)) from None
        g = Glance(name, image.width, image.height, colors=color.dominant(image))
        g.lines = self.reader().read(image)
        notes = []
        if sideways(g.lines):
            notes.append(f"glance: {name}: text looks sideways, try --rotate 90 or --rotate 270")
        if args.text and not args.json and (doubtful := render.uncertain(g.lines)):
            notes.append(f"glance: {name}: {doubtful}")
        if args.brief:
            if len(g.lines) < FEW_LINES:
                g.caption = self.florence(brief=True).brief(image)
        elif not args.text:
            photo, note = redraw(g, image, columns)
            if note:
                notes.append(note)
            if photo or args.describe:
                g.caption, g.things = self.florence().look(image)
        if args.json:
            output = json.dumps(render.as_dict(g), ensure_ascii=False)
        else:
            output = render.layout(g.lines) if args.text else render.as_text(g)
        return output, "\n".join(notes)
