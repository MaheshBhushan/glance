"""Images from the clipboard, and the prompt that waits for a paste. This file owns the terminal input."""

import os
import shlex
import subprocess
import sys
import termios
import tty
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .cli import CLIPBOARD

PROMPT = "Press Ctrl+V to paste an image, or drop an image file here. Press q to quit."
PASTE_START, PASTE_END = b"\x1b[200~", b"\x1b[201~"
CTRL_D, CTRL_V, ESCAPE = b"\x04", b"\x16", b"\x1b"


def _wl_paste(*args: str) -> bytes:
    got = subprocess.run(["wl-paste", *args], capture_output=True)
    if got.returncode:
        raise OSError("the clipboard is empty")
    return got.stdout


def clipboard_image() -> bytes:
    """The copied image, or the image file that a file manager copied."""
    types = _wl_paste("--list-types").decode().split("\n")
    images = [t for t in types if t.startswith("image/") and t != "image/svg+xml"]
    if images:
        return _wl_paste("--type", "image/png" if "image/png" in images else images[0])
    if "text/uri-list" in types and (files := paths(_wl_paste("--type", "text/uri-list").decode())):
        return Path(files[0]).read_bytes()
    raise OSError("no image on the clipboard")


def paths(text: str) -> list[str]:
    """The files named by pasted or dropped text: plain, shell-quoted, or file:// lines."""

    def local(word: str) -> str:
        return unquote(urlsplit(word).path) if word.startswith("file://") else os.path.expanduser(word)

    lines = [local(line.strip()) for line in text.splitlines() if line.strip()]
    if lines and all(os.path.isfile(line) for line in lines):
        return lines
    try:
        words = [local(word) for word in shlex.split(text)]
    except ValueError:  # unbalanced quote: ordinary text
        return []
    return words if all(os.path.isfile(word) for word in words) else []


def next_paste(read: Callable[[], bytes]) -> list[str] | None:
    """Wait for one paste and return its sources: CLIPBOARD or file paths. None means quit.

    An empty list means the paste was text that names no file.
    """
    while True:
        data = read()
        if data in (b"", b"q", CTRL_D, ESCAPE):
            return None
        if data in (CTRL_V, b"\r", b"\n"):
            return [CLIPBOARD]
        if data.startswith(PASTE_START):
            while PASTE_END not in data:
                more = read()
                if not more:
                    return None
                data += more
            text = data[len(PASTE_START) : data.index(PASTE_END)].decode(errors="replace")
            # A terminal that pastes only text sends an empty paste when the clipboard holds an image.
            return paths(text) if text.strip() else [CLIPBOARD]
        if len(data) > 1 and not data.startswith(ESCAPE):
            return paths(data.decode(errors="replace"))


@contextmanager
def _key_mode(fd: int) -> Iterator[None]:
    saved = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        print("\x1b[?2004h", end="", file=sys.stderr, flush=True)
        yield
    finally:
        print("\x1b[?2004l", end="", file=sys.stderr, flush=True)
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


def pastes() -> Iterator[str]:
    """Prompt on the terminal and yield each pasted source until the user quits."""
    fd = sys.stdin.fileno()
    with _key_mode(fd):
        while True:
            print(f"\n{PROMPT}", file=sys.stderr, flush=True)
            termios.tcflush(fd, termios.TCIFLUSH)  # keys pressed while the last image was processed
            sources = next_paste(lambda: os.read(fd, 65536))
            if sources is None:
                return
            if not sources:
                print("glance: that is text, not an image file", file=sys.stderr)
                continue
            print("Reading the image...", file=sys.stderr, flush=True)
            yield from sources
