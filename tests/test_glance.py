import io
import json
import math

import pytest
from PIL import Image, ImageDraw, ImageFont

from glance import cache, cli, look, paste
from glance.model import Box, Glance, Line, Thing
from glance.ocr import OVERLAP, SIDE, merge, plan, sideways
from glance.render import as_text, layout, object_map
from glance.vision import banned_tokens, parse_located


@pytest.fixture(autouse=True)
def own_cache(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path_factory.mktemp("runtime")))


def line(text, x, y, char=10, height=20, angle=0.0):
    return Line(text, Box(x, y, x + char * len(text), y + height), 1.0, angle)


def picture(rows, size=(700, 300)):
    image = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(image)
    for x, y, text in rows:
        draw.text((x, y), text, font=ImageFont.load_default(26), fill="black")
    return image


def test_table_columns_line_up_whatever_order_the_engine_returns():
    out = layout(
        [line("9.50", 300, 42), line("Item", 0, 0), line("Coffee", 0, 40), line("Price", 300, 2)]
    ).split("\n")
    assert out[0].split() == ["Item", "Price"]
    assert out[-1].split() == ["Coffee", "9.50"]
    assert out[0].index("Price") == out[-1].index("9.50")


def test_large_gap_becomes_one_blank_line():
    assert (
        layout([line("a b c", 0, 0), line("d e f", 0, 25), line("g h i", 0, 300)]) == "a b c\nd e f\n\ng h i"
    )


def test_wide_text_never_overwrites_its_neighbour():
    out = layout(
        [line("HEADLINE", 0, 0, char=2), line("next", 20, 0, char=20), line("x" * 30, 0, 60, char=20)]
    )
    assert out.split("\n")[0] == "HEADLINE  next"


def test_tilted_page_keeps_its_rows():
    slope = math.radians(8)
    lines = []
    for row in range(4):
        for column in range(3):
            x, y = column * 300 + 30, row * 30
            cx, cy = x * math.cos(slope) - y * math.sin(slope), x * math.sin(slope) + y * math.cos(slope)
            lines.append(Line(f"r{row}c{column}ab", Box(cx - 30, cy - 14, cx + 30, cy + 14), 1.0, slope))
    rows = [r.split() for r in layout(lines).split("\n") if r]
    assert rows == [[f"r{r}c{c}ab" for c in range(3)] for r in range(4)]


def test_strips_cover_a_long_screenshot_at_full_width():
    scale, strips = plan(1000, 12000)
    assert scale == 1
    assert strips[0][0] == 0 and strips[-1][1] == 12000
    assert all(a[1] - b[0] == OVERLAP for a, b in zip(strips, strips[1:], strict=False))
    assert plan(3840, 2160) == (SIDE / 3840, [(0, 1440)])


def test_line_read_by_two_strips_is_kept_once():
    first, again, below = line("same", 0, 100), line("same", 1, 101), line("same", 0, 130)
    assert merge([first], [again, below]) == [first, below]


def test_sideways_needs_a_majority_of_upright_words():
    upright = Line("Total", Box(0, 0, 20, 100), 1.0)
    assert sideways([upright, upright, line("ok then", 0, 0)])
    assert not sideways([upright, line("ok then", 0, 0), line("fine", 0, 40)])
    assert not sideways([])


def test_parse_located_reads_several_boxes_per_label():
    text = "cat<loc_0><loc_100><loc_500><loc_900><loc_500><loc_0><loc_999><loc_700>"
    text += "tv set<loc_1><loc_2><loc_3><loc_4>"
    things = parse_located(text, 1000, 500)
    assert [t.label for t in things] == ["cat", "cat", "tv set"]
    assert things[0].box == Box(0, 50, 500, 450)
    assert parse_located("No object detected.", 10, 10) == []


def test_banned_tokens_blocks_a_repeated_trigram():
    assert banned_tokens([1, 2, 3, 1, 2]) == [3]
    assert banned_tokens([1, 2, 3, 4]) == []


def test_map_survives_objects_on_the_border_and_specks():
    things = [Thing("all", Box(0, 0, 100, 100)), Thing("speck", Box(99.9, 99.9, 100, 100))]
    rows = object_map(things, 100, 100).split("\n")
    assert len({len(r) for r in rows}) == 1
    assert "a" in rows[1] and "b" in rows[-2]


def test_image_without_text_or_objects_says_so():
    assert "text: none found" in as_text(Glance("x.png", 10, 10))


def test_text_mode_reads_a_real_image(tmp_path, capsys):
    path = tmp_path / "bill.png"
    picture([(40, 40, "Coffee"), (400, 40, "9.50"), (40, 100, "Total"), (400, 100, "12.75")]).save(path)
    assert cli.main(["-t", "-q", str(path)]) == 0
    out = capsys.readouterr().out
    assert [row.split() for row in out.splitlines() if row] == [["Coffee", "9.50"], ["Total", "12.75"]]


def test_long_screenshot_loses_and_repeats_nothing(tmp_path, capsys):
    rows = [(30, 20 + i * 60, f"Message number {i:03}") for i in range(100)]
    path = tmp_path / "chat.png"
    picture(rows, (600, 6050)).save(path)
    cli.main(["-t", "-q", "--json", str(path)])
    found = [entry["text"] for entry in json.loads(capsys.readouterr().out)["lines"]]
    assert sorted(found) == [text for _, _, text in rows]


def test_one_bad_file_does_not_stop_the_rest(tmp_path, capsys):
    good, bad = tmp_path / "good.png", tmp_path / "bad.png"
    picture([(40, 40, "Still here")]).save(good)
    bad.write_text("not an image")
    assert cli.main(["-t", str(bad), str(good)]) == 1
    captured = capsys.readouterr()
    assert "Still here" in captured.out and "bad.png" in captured.err


def test_phone_photo_orientation_is_applied(tmp_path):
    exif = Image.Exif()
    exif[274] = 6
    path = tmp_path / "phone.jpg"
    Image.new("RGB", (40, 20)).save(path, exif=exif)
    assert look.decode(path.read_bytes(), 0).size == (20, 40)
    assert look.decode(path.read_bytes(), 90).size == (40, 20)


def test_transparent_pixels_become_white():
    buffer = io.BytesIO()
    Image.new("RGBA", (4, 4), (0, 0, 0, 0)).save(buffer, "PNG")
    assert look.decode(buffer.getvalue(), 0).getpixel((0, 0)) == (255, 255, 255)


@pytest.mark.parametrize("argv", [[], ["a.png", "--clipboard"], ["--bogus"]])
def test_bad_arguments_fail_before_any_work(argv, monkeypatch):
    monkeypatch.setattr("sys.stdin", io.StringIO())
    with pytest.raises(SystemExit) as stop:
        cli.main(argv)
    assert stop.value.code == 2


def keys(*chunks):
    feed = iter(chunks)
    return lambda: next(feed, b"")


@pytest.mark.parametrize("key", [b"\x16", b"\r", b"\n", b"\x1b[200~\x1b[201~"])
def test_paste_key_takes_the_clipboard(key):
    assert paste.next_paste(keys(b"\x1b[A", b"x", key)) == [cli.CLIPBOARD]


@pytest.mark.parametrize("key", [b"q", b"\x04", b"\x1b", b""])
def test_quit_keys_end_the_prompt(key):
    assert paste.next_paste(keys(key)) is None


def test_dropped_files_are_found_however_the_terminal_writes_them(tmp_path):
    first, second = tmp_path / "my photo.png", tmp_path / "b.png"
    first.touch()
    second.touch()
    escaped = str(first).replace(" ", "\\ ")
    assert paste.paths(str(first)) == [str(first)]
    assert paste.paths(f"{escaped} '{second}'") == [str(first), str(second)]
    assert paste.paths(f"{first.as_uri()}\r\n{second.as_uri()}\r\n") == [str(first), str(second)]
    split = keys(b"\x1b[200~" + escaped[:5].encode(), escaped[5:].encode() + b"\x1b[201~")
    assert paste.next_paste(split) == [str(first)]


def test_pasted_prose_names_no_file():
    assert paste.next_paste(keys(b"\x1b[200~it's just text\x1b[201~")) == []


def redrawn(image, lines=()):
    g = Glance("x", image.width, image.height, lines=list(lines))
    look.redraw(g, image, None)
    return g


def test_table_borders_meet_in_junctions():
    image = Image.new("RGB", (400, 200), "white")
    draw = ImageDraw.Draw(image)
    for y in (20, 100, 180):
        draw.line((20, y, 380, y), fill="#ccc")
    for x in (20, 200, 380):
        draw.line((x, 20, x, 180), fill="#ccc")
    rows = redrawn(image).screen.split("\n")
    corners = [[c for c in row if c not in " ─│"] for row in rows]
    assert [c for c in corners if c] == [["┌", "┬", "┐"], ["├", "┼", "┤"], ["└", "┴", "┘"]]


def test_long_text_stays_inside_its_box():
    image = Image.new("RGB", (600, 200), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 20, 200, 180), outline="black")
    draw.rectangle((220, 20, 580, 180), outline="black")
    narrow = Line("much narrower letters here", Box(30, 90, 190, 110), 1.0)
    wide = Line("WIDE LETTERS", Box(230, 90, 570, 110), 1.0)
    text = next(r for r in redrawn(image, [narrow, wide]).screen.split("\n") if "WIDE" in r)
    cells = [c.strip() for c in text.split("│") if c.strip()]
    assert cells == ["much narrower letters here", "WIDE LETTERS"]


def test_circle_becomes_dots_not_a_box():
    image = Image.new("RGB", (600, 400), "white")
    ImageDraw.Draw(image).ellipse((200, 100, 400, 300), outline="black", width=3)
    g = redrawn(image, [line("label", 20, 350)])
    assert not set(g.screen) & set("─│┌┐└┘")
    assert any("\u2800" < c <= "\u28ff" for c in g.screen)


def test_colours_of_bars_and_text_are_reported():
    image = picture([(300, 40, "Plain words here")], (700, 300))
    draw = ImageDraw.Draw(image)
    draw.rectangle((50, 100, 120, 280), fill="#d62728")
    draw.text((300, 150), "Error", font=ImageFont.load_default(26), fill="#d02020")
    lines = [
        Line("Plain words here", Box(298, 40, 500, 72), 1.0),
        Line("Error", Box(298, 150, 365, 182), 1.0),
    ]
    g = redrawn(image, lines)
    assert [a.color for a in g.areas] == ["red"]
    report = as_text(g)
    assert 'red on white: "Error"' in report and "the rest is black on white" in report
    assert "red  x 7-17  y 33-94" in report


def test_photo_without_text_gets_no_false_borders():
    noise = Image.effect_noise((400, 300), 60).convert("RGB")
    g = Glance("x", 400, 300)
    assert look.redraw(g, noise, None) == (True, "")
    assert g.borders == [] and g.screen == ""


def test_colour_screen_shows_the_picture():
    image = Image.new("RGB", (400, 200), "#1a73e8")
    g = Glance("x", 400, 200)
    look.redraw(g, image, 100)
    assert "\x1b[38;2;26;115;232;48;2;26;115;232m" in g.screen


def test_picture_model_is_left_out_for_screenshots(tmp_path, capsys, monkeypatch):
    def refuse(*_):
        raise AssertionError("the picture model must not load")

    monkeypatch.setattr("glance.vision.Florence", refuse)
    path = tmp_path / "shot.png"
    picture([(40, 40, "Settings")]).save(path)
    assert cli.main(["-q", str(path)]) == 0
    assert "Settings" in capsys.readouterr().out
    with pytest.raises(AssertionError, match="must not load"):
        cli.main(["-q", "--describe", str(path)])


def test_borders_of_a_large_photo_keep_image_coordinates():
    image = Image.effect_noise((3200, 2400), 8).convert("RGB")
    ImageDraw.Draw(image).line((400, 1200, 2800, 1200), fill="black", width=12)
    g = redrawn(image, [line(f"text {i}", 600, 200 + 100 * i, char=40, height=60) for i in range(6)])
    assert any(abs(s.y0 - 1200) < 15 and s.x0 < 450 and s.x1 > 2750 for s in g.borders)


def test_repeated_image_is_answered_without_the_engines(tmp_path, capsys, monkeypatch):
    path = tmp_path / "shot.png"
    picture([(40, 40, "Settings")]).save(path)
    cli.main(["-q", str(path)])
    first = capsys.readouterr().out
    monkeypatch.setattr(look.Looker, "answer", lambda *_: ("looked again", ""))
    cli.main(["-q", str(path)])
    assert capsys.readouterr().out == first
    for changed in (["--fresh"], ["--rotate", "90"], ["--json"], ["-t"]):
        cli.main(["-q", *changed, str(path)])
        assert "looked again" in capsys.readouterr().out
    picture([(40, 40, "Edited")]).save(path)
    cli.main(["-q", str(path)])
    assert "looked again" in capsys.readouterr().out


def test_cache_is_private_bounded_and_optional(monkeypatch):
    monkeypatch.setattr(cache, "KEEP", 3)
    for i in range(6):
        cache.put(f"k{i}", "out", "")
    assert len(list(cache.folder().iterdir())) == 3
    assert cache.folder().stat().st_mode & 0o077 == 0
    (cache.folder() / "broken").write_text("{")
    assert cache.get("broken") is None
    monkeypatch.delenv("XDG_RUNTIME_DIR")
    cache.put("k", "out", "")
    assert cache.get("k") is None
