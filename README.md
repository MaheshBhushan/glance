# glance

Turns an image into plain text, so an LLM or agent without vision can work with it.

```bash
glance                        # wait for Ctrl+V, read the pasted image, repeat
glance photo.jpg              # description, text, objects with positions, map
glance -t screenshot.png      # only the text, placed as in the image
glance --clipboard            # the image you just copied
grim - | glance -             # image bytes from a pipe
glance --json photo.jpg       # everything as JSON, boxes in pixels
```

A receipt becomes:

```
                 Bäckerei Müller
                  Straße 12, 94469 Deggendorf

Artikel                      Menge            Preis
Brötchen                     4                2,40 €
Käsekuchen                   1                3,95 €
```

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

Everything runs on the CPU of this machine; no image leaves it. The first run without `-t`
downloads the picture model (275 MB) into the Hugging Face cache.

## How it works

| Part | File | Engine |
|---|---|---|
| Text | `ocr.py` | RapidOCR with PP-OCRv6 |
| Description and objects | `vision.py` | Florence-2 base, quantized, on ONNX Runtime |
| Text layout and map | `render.py` | plain Python |

## Limits

- The description comes from a small model and can be wrong, most often on screenshots and documents.
- Charts and diagrams yield their labels, not their bars, lines or arrows.
- Images turned by 90 or 180 degrees need `--rotate`, unless the camera recorded the orientation.

## Development

```bash
uv run pytest
uv run ruff check
```
