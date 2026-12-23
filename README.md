# glance

Turns an image into plain text, so an LLM or agent without vision can work with it.

```bash
glance                        # wait for Ctrl+V, read the pasted image, repeat
glance photo.jpg              # the image redrawn, colours, and objects in a photo
glance -t screenshot.png      # only the text, placed as in the image
glance --clipboard            # the image you just copied
grim - | glance -             # image bytes from a pipe
glance --json photo.jpg       # everything as JSON, boxes in pixels
```

A screenshot is redrawn with its borders, text and shapes in place:

```
┌───────────────────────────────────┐   ┌────────────┬─────────┬───────┐
│Sign in                            │   │Item        │Qty      │Price  │
│ ┌───────────────────────────────┐ │   ├────────────┼─────────┼───────┤
│ │you@example.com                │ │   │Coffee      │2        │7,00   │
│ └───────────────────────────────┘ │   ├────────────┼─────────┼───────┤
│Wrong password                     │   │Bread       │1        │3,95   │
│ ┌─────────────┐                   │   └────────────┴─────────┴───────┘
│ │  Continue   │                   │
│ └─────────────┘                   │
└───────────────────────────────────┘

text colors (the rest is black on white):
  red on white: "Wrong password"
  white on blue: "Continue"
```

Icons, curves and arrows appear as braille dots. On a terminal the same screen is drawn in the
image's own colours; a pipe gets plain characters (`--color` overrides this).

A photo becomes a description, a list of objects and a map:

```
objects (percent of width from the left, percent of height from the top):
  a cat     x 2-50  y 12-99
  b cat     x 54-100  y 5-77
  c remote  x 6-27  y 15-24
```

## Install

```bash
uv tool install .
```

Everything runs on the CPU of this machine; no image leaves it. The first photo
downloads the picture model (370 MB) into the Hugging Face cache.

## How it works

| Part | File | Engine |
|---|---|---|
| Text | `ocr.py` | RapidOCR with PP-OCRv6, one line per core |
| Description and objects | `vision.py` | Florence-2 base on OpenVINO and ONNX Runtime |
| Borders, coloured areas, strokes | `shapes.py` | OpenCV |
| Redrawn image | `screen.py` | NumPy |
| Report, `-t` layout, map | `render.py` | plain Python |

## Limits

- The description comes from a small model and can be wrong, most often on screenshots and documents.
  Those skip it unless you add `--describe`.
- The grid is as coarse as the text: shapes smaller than about two letters turn into a few dots.
- Only screenshots, diagrams and documents with five or more lines of text get their borders
  redrawn. In other photos the objects and a map stand in for them.
- Images turned by 90 or 180 degrees need `--rotate`, unless the camera recorded the orientation.

## Development

```bash
uv run pytest
uv run ruff check
```
