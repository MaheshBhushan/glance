"""Read text with RapidOCR (PP-OCRv6 models, shipped inside the package). This file owns the OCR engine."""

import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from .model import Box, Line
from .shapes import is_flat

SIDE = 2560  # longest side given to the detector; 4K screenshots stay readable at this size
OVERLAP = 256  # shared rows between strips, so a line cut by one strip is whole in the next
EDGE = 3
PHOTO_SIDE = 1600  # longest side of a photo while looking for text


def plan(width: int, height: int) -> tuple[float, list[tuple[int, int]]]:
    """Return the scale for the image and the (top, bottom) rows of each strip, in scaled pixels.

    Shrinking a long scrolling screenshot to fit would make its text unreadable, so an image more
    than twice as tall as it is wide keeps its width and is read in overlapping strips.
    """
    if height <= 2 * width:
        scale = min(1.0, SIDE / max(width, height))
        return scale, [(0, round(height * scale))]
    scale = min(1.0, SIDE / width)
    rows, top = round(height * scale), 0
    strips = []
    while True:
        strips.append((top, min(top + SIDE, rows)))
        if top + SIDE >= rows:
            return scale, strips
        top += SIDE - OVERLAP


def merge(lines: list[Line], strip: list[Line]) -> list[Line]:
    """Add a strip's lines, skipping those the previous strip already read."""
    return lines + [new for new in strip if not any(new.box.overlap(old.box) > 0.5 for old in lines)]


def sideways(lines: list[Line]) -> bool:
    """True when most multi-letter lines stand upright, as in a photo turned by 90 degrees."""
    words = [line for line in lines if len(line.text) >= 3]
    return sum(line.box.height > line.box.width for line in words) * 2 > len(words)


class ParallelRecognizer:
    """Read text lines side by side, one per core.

    The engine reads batches of six one after another and splits each over all cores. One line per
    core takes about half the time, and lines are not padded to the width of the longest neighbour.
    """

    def __init__(self, recognizer) -> None:
        self.recognizer = recognizer
        self.pool = ThreadPoolExecutor(os.process_cpu_count() or 1)

    def __call__(self, request):
        from rapidocr.ch_ppocr_rec.typings import TextRecInput, TextRecOutput

        crops = [request.img] if isinstance(request.img, np.ndarray) else request.img
        # Longest first, so that no core is left with a long line at the end.
        order = sorted(range(len(crops)), key=lambda i: -crops[i].shape[1] / crops[i].shape[0])
        jobs = {i: self.pool.submit(self.recognizer, TextRecInput(img=crops[i])) for i in order}
        read = [jobs[i].result() for i in range(len(crops))]
        return TextRecOutput(
            imgs=crops,
            txts=tuple(r.txts[0] for r in read),
            scores=[r.scores[0] for r in read],
            word_results=tuple(r.word_results[0] for r in read),
            elapse=0.0,
        )


class Reader:
    """The loaded OCR engine. Reuse one instance for many images."""

    def __init__(self) -> None:
        from rapidocr import EngineType, RapidOCR

        # The engine's classifier for upside-down lines flips upright ones: it garbled 29 of 341
        # clean lines in a chat screenshot. `--rotate 180` covers the images it was meant for.
        self.engine = RapidOCR(
            params={
                "Global.log_level": "critical",
                "Global.max_side_len": SIDE,
                "Global.use_cls": False,
                "Det.engine_type": EngineType.OPENVINO,
                "EngineConfig.onnxruntime.intra_op_num_threads": 1,
            }
        )
        self.engine.text_rec = ParallelRecognizer(self.engine._load_rec_model())
        self.detector = self.engine._load_det_model()

    def read(self, image: Image.Image) -> list[Line]:
        scale, strips = plan(image.width, image.height)
        if scale < 1:
            image = image.resize(
                (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                Image.Resampling.LANCZOS,
            )
        pixels = np.asarray(image)
        # Letters in a photo are large, so finding them needs fewer pixels than reading them does.
        # Screenshots can hold tiny text, and small images are enlarged.
        reduce = len(strips) == 1 and max(image.size) > PHOTO_SIDE and not is_flat(pixels)
        self.detector.limit_type, self.detector.limit_side_len = (
            ("max", PHOTO_SIDE) if reduce else ("min", 736)
        )
        pixels = pixels[:, :, ::-1]  # the engine takes BGR
        lines: list[Line] = []
        for top, bottom in strips:
            found = self._read_strip(pixels[top:bottom], top, bottom < image.height, scale)
            lines = merge(lines, found)
        return lines

    def _read_strip(self, pixels: np.ndarray, top: int, more_below: bool, scale: float) -> list[Line]:
        result = self.engine(pixels)
        if result.boxes is None:
            return []
        lines = []
        for quad, text, score in zip(result.boxes, result.txts, result.scores, strict=True):
            (x0, y0), (x1, y1) = quad.min(axis=0), quad.max(axis=0)
            cut = (top > 0 and y0 <= EDGE) or (more_below and y1 >= len(pixels) - EDGE)
            if cut or not text.strip():
                continue
            dx, dy = quad[1] - quad[0]
            box = Box(*(float(v) / scale for v in (x0, y0 + top, x1, y1 + top)))
            lines.append(Line(text.strip(), box, float(score), math.atan2(dy, dx)))
        return lines
