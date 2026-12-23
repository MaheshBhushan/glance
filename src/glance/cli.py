"""The glance command. stdout carries the result; stderr carries diagnostics."""

import argparse
import os
import shutil
import sys
import time
from collections.abc import Iterable
from pathlib import Path

from . import cache, server

CLIPBOARD = "clipboard"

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
    p.add_argument(
        "--brief",
        action="store_true",
        help="the text, or one sentence about an image with little text; the fastest full answer",
    )
    p.add_argument(
        "--warm",
        action="store_true",
        help="use a background process that keeps the engines loaded; it ends after 5 idle minutes",
    )
    p.add_argument("--later", action="store_true", help="with --warm: let other requests go first")
    p.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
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
    p.add_argument("--fresh", action="store_true", help="look again, even at an image seen before")
    p.add_argument("-q", "--quiet", action="store_true", help="no timing on stderr")
    args = p.parse_args(argv)
    if args.images and args.clipboard:
        p.error("give image files or --clipboard, not both")
    if args.brief and (args.text or args.describe):
        p.error("--brief cannot be combined with --text or --describe")
    if args.serve:
        return args
    if not (args.images or args.clipboard or sys.stdin.isatty()):
        p.error("give image files, - or --clipboard")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.serve:
            server.serve()
            return 0
        if args.images or args.clipboard:
            return run(args, args.images or [CLIPBOARD])
        return prompt(args)
    except KeyboardInterrupt:
        return 130


def prompt(args: argparse.Namespace) -> int:
    """Answer pasted images until the user quits."""
    from threading import Thread

    from .look import Looker
    from .paste import pastes

    looker = Looker()
    # The user needs a moment to paste, which is enough to load most of what the answer needs.
    Thread(target=looker.warm, args=(not args.text,), daemon=True).start()
    run(args, pastes(), looker)
    return 0


def read(source: str) -> bytes:
    if source == CLIPBOARD:
        from .paste import clipboard_image

        return clipboard_image()
    return sys.stdin.buffer.read() if source == "-" else Path(source).read_bytes()


def options(args: argparse.Namespace) -> tuple:
    """The arguments that change an answer."""
    return args.text, args.brief, args.json, args.describe, args.rotate


def run(args: argparse.Namespace, sources: Iterable[str], looker=None) -> int:
    in_color = not args.json and (
        args.color == "always"
        or (args.color == "auto" and sys.stdout.isatty() and not os.environ.get("NO_COLOR"))
    )
    # Only a coloured screen is fitted to the terminal.
    columns = shutil.get_terminal_size().columns if in_color else None
    failed = False
    warm = server.Client(args, columns) if args.warm and args.images else None
    for n, source in enumerate(sources):
        start = time.perf_counter()
        name = "stdin" if source == "-" else source
        try:
            answer = warm.answer(source) if warm and source != "-" else None
            if answer is None:
                data = read(source)
                key = cache.key(data, name, *options(args), columns)
                answer = None if args.fresh else cache.get(key)
            if answer is None:
                # Importing the engines takes longer than a remembered answer does.
                if looker is None:
                    from .look import Looker

                    looker = Looker()
                answer = looker.answer(data, name, args, columns)
                cache.put(key, *answer)
        except (OSError, ValueError) as e:
            print(f"glance: {name}: {e}", file=sys.stderr)
            failed = True
            continue
        output, notes = answer
        if n and not args.json:
            print()
        if args.text and not args.json and len(args.images) > 1:
            print(f"image: {name}")
        print(output, flush=True)
        if notes:
            print(notes, file=sys.stderr)
        if not args.quiet:
            print(f"glance: {name}: {time.perf_counter() - start:.2f} s", file=sys.stderr)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
