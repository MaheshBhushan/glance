"""Remember finished answers, so a repeated image costs a file read instead of a second look.

Answers live in the user's runtime directory. That is memory, private to the user and emptied at
logout, because a screenshot can hold things that do not belong on a disk.
"""

import json
import os
from hashlib import sha256
from pathlib import Path

KEEP = 200


def folder() -> Path | None:
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    return Path(runtime) / "glance" if runtime else None


def key(image: bytes, *options: object) -> str:
    # Any change to the program must retire the old answers.
    program = [(f.name, f.stat().st_size, f.stat().st_mtime_ns) for f in Path(__file__).parent.glob("*.py")]
    digest = sha256(json.dumps([sorted(program), options]).encode())
    digest.update(image)
    return digest.hexdigest()


def get(name: str) -> tuple[str, str] | None:
    """The stored output and its notes."""
    if (place := folder()) is None:
        return None
    try:
        output, notes = json.loads((place / name).read_text())
    except (OSError, ValueError):
        return None
    return output, notes


def put(name: str, output: str, notes: str) -> None:
    if (place := folder()) is None:
        return
    try:
        place.mkdir(mode=0o700, exist_ok=True)
        part = place / f"{name}.{os.getpid()}"
        part.write_text(json.dumps([output, notes]))
        part.replace(place / name)  # a reader never sees half an answer
        old = sorted(place.iterdir(), key=lambda f: f.stat().st_mtime, reverse=True)[KEEP:]
        for file in old:
            file.unlink(missing_ok=True)
    except OSError:
        pass  # a full or missing runtime directory only costs the shortcut
