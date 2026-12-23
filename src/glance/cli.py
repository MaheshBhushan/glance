"""The glance command. stdout carries the result; stderr carries diagnostics."""

import argparse
import io
import json
import os
import shutil
import sys
import time
from collections.abc import Iterable

from PIL import Image, ImageOps

from . import paste
from .model import Glance, Segment

EPILOG = """examples:
  glance                             wait for Ctrl+V, read the pasted image, repeat
  glance photo.jpg                   everything: the image redrawn, colours, and objects in a photo
  glance -t screenshot.png           only the text, in its layout (no picture model)
  glance --clipboard                 the image you just copied
  grim - | glance -                  image bytes from a pipe
  glance --json photo.jpg | jq .things

Everything runs on this machine. The first photo downloads the picture model (370 MB)."""


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="glance",
        description="Turn an image into plain text that an LLM or agent can read.",
        epilog=EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("images", nargs="*", metavar="IMAGE", help="image file, or - for stdin")
    p.add_argument("--clipboard", action="store_true", help="read the image on the clipboard")
    p.add_argument("-t", "--text", action="store_true", help="print only the text, in its layout")
    p.add_argument(
        "--describe",
        action="store_true",
        help="run the picture model on screenshots and documents too; photos always get it",
    )
    p.add_argument("--json", action="store_true", help="print one JSON object per image, one per line")
    p.add_argument(
        "--rotate", type=int, choices=(90, 180, 270), default=0, help="turn a sideways image clockwise first"
    )
    p.add_argument(
        "--color",
        choices=("auto", "always", "never"),
        default="auto",
        help="redraw the image in colour; auto does so on a terminal, not in a pipe",
    )
    p.add_argument("-q", "--quiet", action="store_true", help="no timing on stderr")
    args = p.parse_args(argv)
    if args.images and args.clipboard:
        p.error("give image files or --clipboard, not both")
    if not (args.images or args.clipboard or sys.stdin.isatty()):
        p.error("give image files, - or --clipboard")
    return args


def load(source: str, rotate: int) -> Image.Image:
    if source == paste.CLIPBOARD:
        file = paste.clipboard_image()
    else:
        file = io.BytesIO(sys.stdin.buffer.read()) if source == "-" else source
    with Image.open(file) as opened:
        image = ImageOps.exif_transpose(opened)
        if image.has_transparency_data:
            # Transparent pixels often hold black; show them on white, as a viewer would.
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
        image = image.convert("RGB")
    return image.rotate(-rotate, expand=True) if rotate else image


def redraw(g: Glance, image: Image.Image, color: bool) -> bool:
    """Fill in the borders, areas, text colours and the redrawn screen.

    Returns True for an ordinary photo, which borders cannot describe.
    """
    import numpy as np

    from . import screen, shapes
    from .color import NAMES, nearest

    pixels, lines, scale = np.asarray(image), g.lines, 1.0
    flat = shapes.is_flat(pixels)
    if not flat:
        pixels, lines, scale = shapes.shrink(pixels, lines, 1600)
    pixels, lines = shapes.level(pixels, lines)
    char = shapes.char_width(lines, pixels.shape[1])
    # Walls, shelves and shadows in an ordinary photo would all count as borders.
    document = len(lines) >= 5
    borders, strokes = [], None
    if flat or document:
        borders, strokes = shapes.borders(pixels, lines, char, flat)
        g.borders = [Segment(*(v / scale for v in (s.x0, s.y0, s.x1, s.y1))) for s in borders]
    inks = [shapes.text_colors(pixels, line) for line in lines]
    if flat:
        g.areas = shapes.areas(pixels, char)
        g.text_colors = [" on ".join(NAMES[i] for i in nearest(np.stack(pair))) for pair in inks]
    photo = not (flat or document)
    if photo and not color:
        return True
    columns = shutil.get_terminal_size().columns if color else screen.MAX_COLUMNS
    drawn = screen.draw(
        lines, borders, strokes if flat else None, (pixels.shape[1], pixels.shape[0]), char, columns
    )
    if not color:
        g.screen = drawn.plain()
        return photo
    # Without automatic wrapping a screen wider than the terminal is cut off instead of falling apart.
    g.screen = f"\x1b[?7l{screen.colored(drawn, pixels, lines, inks, flat)}\x1b[?7h"
    needed = drawn.cells.shape[1]
    if needed > columns:
        print(
            f"glance: {g.source}: the terminal shows {columns} of {needed} columns; "
            "widen it, shrink its font, or use: glance --color always IMAGE | less -RS",
            file=sys.stderr,
        )
    return photo


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.images or args.clipboard:
            return run(args, args.images or [paste.CLIPBOARD])
        run(args, paste.pastes())
        return 0
    except KeyboardInterrupt:
        return 130


def run(args: argparse.Namespace, sources: Iterable[str]) -> int:
    from . import color, render
    from .ocr import Reader, sideways

    in_color = not args.json and (
        args.color == "always"
        or (args.color == "auto" and sys.stdout.isatty() and not os.environ.get("NO_COLOR"))
    )
    reader = florence = None
    failed = False
    for n, source in enumerate(sources):
        start = time.perf_counter()
        try:
            image = load(source, args.rotate)
        except (OSError, Image.DecompressionBombError) as e:
            print(f"glance: {source}: {e}", file=sys.stderr)
            failed = True
            continue
        name = "stdin" if source == "-" else source
        g = Glance(name, image.width, image.height, colors=color.dominant(image))
        reader = reader or Reader()
        g.lines = reader.read(image)
        if sideways(g.lines):
            print(f"glance: {name}: text looks sideways, try --rotate 90 or --rotate 270", file=sys.stderr)
        if args.text and not args.json and (doubtful := render.uncertain(g.lines)):
            print(f"glance: {name}: {doubtful}", file=sys.stderr)
        if not args.text:
            photo = redraw(g, image, in_color)
            if photo or args.describe:
                if florence is None:
                    from .vision import Florence

                    florence = Florence()
                g.caption, g.things = florence.look(image)

        if args.json:
            print(json.dumps(render.as_dict(g), ensure_ascii=False), flush=True)
        else:
            if n:
                print()
            if args.text and len(args.images) > 1:
                print(f"image: {name}")
            print(render.layout(g.lines) if args.text else render.as_text(g), flush=True)
        if not args.quiet:
            print(f"glance: {name}: {time.perf_counter() - start:.1f} s", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
