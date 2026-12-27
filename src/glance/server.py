"""Keep the engines loaded between commands.

`glance --warm` hands its images to a process that listens on a socket only this user can open. The
first such command starts it; it ends when nobody has asked for five minutes. Whatever goes wrong
with it, the command reads the image itself.
"""

import ctypes
import json
import os
import socket
import subprocess
import sys
import time
from argparse import Namespace
from contextlib import suppress
from fcntl import LOCK_EX, LOCK_NB, flock
from itertools import count
from pathlib import Path
from queue import PriorityQueue
from resource import RLIM_INFINITY, RLIMIT_NICE, getrlimit
from threading import Thread

from . import cache

IDLE = 300  # seconds
NORMAL, BACKGROUND = 0, 15  # niceness while somebody waits, and while reading ahead
START = 10  # seconds a new process may take to listen


def address() -> Path | None:
    # A changed program gets its own process, so an update is never answered by old code.
    if (place := cache.folder()) is None:
        return None
    return place.with_name(f"glance-{cache.key(b'')[:12]}.sock")


class Client:
    """Sends all images at once and hands out the answers in the order they were sent."""

    def __init__(self, args: Namespace, columns: int | None) -> None:
        self.stream = None
        try:
            if (link := connect()) is None:
                return
            files = [s for s in args.images if s != "-"]
            request = {
                "files": [[s, str(Path(s).absolute())] for s in files],
                "options": vars(args) | {"images": []},
                "columns": columns,
            }
            link.sendall(json.dumps(request).encode() + b"\n")
            self.stream = link.makefile("rb")
        except OSError:
            pass

    def answer(self, source: str) -> tuple[str, str] | None:
        """The output and its notes, or None when the caller has to look for itself."""
        if self.stream is None:
            return None
        try:
            reply = json.loads(self.stream.readline())
        except (OSError, ValueError):  # the process ended; an empty line is no JSON either
            self.stream = None
            return None
        if "error" in reply:
            raise ValueError(reply["error"])
        return reply["output"], reply["notes"]


def connect() -> socket.socket | None:
    if (path := address()) is None:
        return None
    started = None
    while True:
        link = socket.socket(socket.AF_UNIX)
        try:
            link.connect(str(path))
            return link
        except (FileNotFoundError, ConnectionRefusedError):
            link.close()
        if started is None:
            started = time.monotonic()
            subprocess.Popen(
                [sys.executable, "-c", "from glance.cli import main; main(['--serve'])"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                cwd="/",
                start_new_session=True,
            )
        elif time.monotonic() - started > START:
            return None
        time.sleep(0.02)


def _release() -> None:
    """Give the allocator's free pages back; loading and decoding leave hundreds of MB it would keep."""
    with suppress(AttributeError, OSError):  # not glibc
        ctypes.CDLL("libc.so.6").malloc_trim(0)


def _warm(looker) -> None:
    looker.warm(True, True)
    _release()


def serve(idle: float = IDLE) -> None:
    if (path := address()) is None:
        return
    with open(path.with_suffix(".lock"), "w") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            return  # two commands started one each; the other one answers
        path.unlink(missing_ok=True)
        with socket.socket(socket.AF_UNIX) as door:
            old = os.umask(0o177)
            door.bind(str(path))
            os.umask(old)
            door.listen()
            door.settimeout(idle)
            _accept(door)
            path.unlink(missing_ok=True)


def _accept(door: socket.socket) -> None:
    from .look import Looker

    looker, jobs, number = Looker(), PriorityQueue(), count()
    Thread(target=_warm, args=(looker,), daemon=True).start()
    Thread(target=_work, args=(looker, jobs), daemon=True).start()
    while True:
        try:
            link, _ = door.accept()
        except TimeoutError:
            if jobs.unfinished_tasks:
                continue
            return
        # A client that connects and stays silent must not block the others.
        Thread(target=_receive, args=(link, jobs, number), daemon=True).start()


def _priority(nice: int) -> None:
    """Set every thread, because the engines keep their own. Without the right to go back up, stay."""
    limit = getrlimit(RLIMIT_NICE)[0]
    if limit != RLIM_INFINITY and 20 - limit > NORMAL:
        return
    for thread in os.listdir("/proc/self/task"):
        with suppress(OSError):  # it may just have ended
            os.setpriority(os.PRIO_PROCESS, int(thread), nice)


def _receive(link: socket.socket, jobs: PriorityQueue, number) -> None:
    try:
        with link.makefile("rb") as stream:
            request = json.loads(stream.readline())
    except (OSError, ValueError):
        link.close()
        return
    args = Namespace(**request["options"])
    for name, file in request["files"]:
        jobs.put((args.later, next(number), link, name, file, args, request["columns"]))


def _work(looker, jobs: PriorityQueue) -> None:
    from .cli import options

    gone = set()  # clients that hung up; nobody needs the rest of their images
    while True:
        _, _, link, name, file, args, columns = jobs.get()
        try:
            if link in gone:
                continue
            computed = False
            try:
                data = Path(file).read_bytes()
                key = cache.key(data, name, *options(args), columns)
                answer = None if args.fresh else cache.get(key)
                if answer is None:
                    _priority(BACKGROUND if args.later else NORMAL)
                    answer = looker.answer(data, name, args, columns)
                    cache.put(key, *answer)
                    computed = True
                reply = {"output": answer[0], "notes": answer[1]}
            except Exception as e:  # one bad image must not end the process for everybody
                reply = {"error": str(e) or type(e).__name__}
            try:
                link.sendall(json.dumps(reply).encode() + b"\n")
            except OSError:
                gone.add(link)
            if computed:
                _release()  # after the reply, so the client never waits for it
        finally:
            jobs.task_done()
