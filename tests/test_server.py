import json
from threading import Event, Thread

import pytest

from glance import server
from glance.cli import main


class FakeLooker:
    """Answers with the file's own bytes; an image named `slow` waits until told."""

    def __init__(self):
        self.seen, self.busy, self.release = [], Event(), Event()

    def warm(self, pictures, brief):
        pass

    def answer(self, data, name, args, columns):
        self.seen.append(data.decode())
        if data == b"slow":
            self.busy.set()
            self.release.wait(5)
        if data == b"bad":
            raise ValueError("not an image that can be read")
        return json.dumps({"source": name, "text": data.decode()}), ""


@pytest.fixture
def looker(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr(server, "_priority", lambda nice: None)
    fake = FakeLooker()
    monkeypatch.setattr("glance.look.Looker", lambda: fake)
    running = Thread(target=server.serve, args=(0.3,))
    running.start()
    while not list(tmp_path.glob("*.sock")):
        pass
    yield fake
    fake.release.set()
    running.join(5)
    assert not running.is_alive()  # it ends by itself when idle
    assert not list(tmp_path.glob("*.sock"))


def files(tmp_path, *names):
    for name in names:
        (tmp_path / name).write_text(name)
    return [str(tmp_path / name) for name in names]


def test_answers_come_in_order_and_a_bad_image_stops_nothing(looker, tmp_path, capsys):
    paths = files(tmp_path, "a", "bad", "b")
    assert main(["--json", "-q", "--warm", *paths]) == 1
    out = capsys.readouterr()
    assert [json.loads(line)["source"] for line in out.out.splitlines()] == [paths[0], paths[2]]
    assert f"{paths[1]}: not an image" in out.err


def test_a_waiting_user_goes_before_images_read_ahead(looker, tmp_path):
    ahead = files(tmp_path, "slow", "later1", "later2")
    background = Thread(target=main, args=(["--json", "-q", "--warm", "--later", *ahead],))
    background.start()
    looker.busy.wait(5)
    now = Thread(target=main, args=(["--json", "-q", "--warm", *files(tmp_path, "now")],))
    now.start()
    while not now.is_alive():
        pass
    Event().wait(0.2)  # the request is queued while `slow` is being read
    looker.release.set()
    now.join(5)
    background.join(5)
    assert looker.seen == ["slow", "now", "later1", "later2"]


def test_images_of_a_client_that_hung_up_are_dropped(looker, tmp_path):
    link = server.connect()
    names = files(tmp_path, "slow", *(f"n{i}" for i in range(20)))
    options = {k: False for k in ("text", "brief", "json", "describe", "fresh", "later")} | {"rotate": 0}
    request = {"files": [[n, n] for n in names], "options": options, "columns": None}
    link.sendall(json.dumps(request).encode() + b"\n")
    looker.busy.wait(5)
    link.close()
    looker.release.set()
    Event().wait(0.2)
    assert len(looker.seen) < 5


def test_without_the_process_the_command_looks_itself(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.setattr("glance.look.Looker", FakeLooker)
    monkeypatch.setattr(server, "connect", lambda: None)
    assert main(["--json", "-q", "--warm", *files(tmp_path, "a")]) == 0
    assert json.loads(capsys.readouterr().out)["text"] == "a"
