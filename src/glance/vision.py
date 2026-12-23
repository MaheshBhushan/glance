"""Describe the picture itself: caption and located objects, from Florence-2 on the CPU.

This file owns the model. It runs the quantized ONNX export directly, so no torch is needed.
OpenVINO runs the image encoder, the slowest part, about twice as fast as ONNX Runtime does.
"""

import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from .model import Box, Thing

REPO = "onnx-community/Florence-2-base-ft"
REVISION = "e88a44eaf3791a35eae0c5a47b3dbcd36e67eb6f"
VISION = "onnx/vision_encoder_fp16.onnx"  # smaller versions miss small objects
GRAPHS = ("embed_tokens", "encoder_model", "decoder_model_merged")
FILES = ["tokenizer.json", VISION, *(f"onnx/{g}_int8.onnx" for g in GRAPHS)]

SIDE = 768
# Four times faster and right about the scene, but it miscounts. Sizes between the two give nonsense.
BRIEF_SIDE = 384
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
LAYERS, HEADS, HEAD_DIM = 6, 12, 64
BOS, EOS, DECODER_START = 0, 2, 2

BRIEF = "What does the image describe?"
CAPTION = "Describe with a paragraph what is shown in the image."
OBJECTS = "Locate the objects with category name in the image."

LOCATED = re.compile(r"([^<>]*)((?:<loc_\d+>){4,})")


def _snapshot(local_only: bool) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(REPO, revision=REVISION, allow_patterns=FILES, local_files_only=local_only))


def cached_model() -> Path | None:
    """Path of the model if it is already on this machine."""
    try:
        path = _snapshot(True)
    except FileNotFoundError:  # LocalEntryNotFoundError: nothing cached yet
        return None
    return path if all((path / f).exists() for f in FILES) else None


def model_dir() -> Path:
    """Path of the model. The first call downloads about 370 MB."""
    return cached_model() or _snapshot(False)


def compile_vision(path: Path, side: int):
    import openvino

    core = openvino.Core()
    graph = core.read_model(path)
    graph.reshape([1, 3, side, side])
    return core.compile_model(graph, "CPU", {"PERFORMANCE_HINT": "LATENCY"})


def parse_located(text: str, width: int, height: int) -> list[Thing]:
    """Parse `label<loc_x0><loc_y0><loc_x1><loc_y1>...`; positions are thousandths of the image."""
    things = []
    for label, locs in LOCATED.findall(text):
        nums = [int(n) for n in re.findall(r"\d+", locs)]
        for i in range(0, len(nums) - 3, 4):
            x0, y0, x1, y1 = (n / 1000 for n in nums[i : i + 4])
            if x1 > x0 and y1 > y0 and label.strip():
                things.append(Thing(label.strip(), Box(x0 * width, y0 * height, x1 * width, y1 * height)))
    return things


def banned_tokens(ids: list[int], n: int = 3) -> list[int]:
    """Tokens that would repeat an n-gram already in `ids`; the model loops without this rule."""
    if len(ids) < n:
        return []
    tail = ids[len(ids) - n + 1 :]
    return [ids[i + n - 1] for i in range(len(ids) - n + 1) if ids[i : i + n - 1] == tail]


class Florence:
    """The loaded model. Loading takes over a second, so reuse one instance for many images."""

    def __init__(self, side: int = SIDE):
        from tokenizers import Tokenizer

        path = model_dir()
        opts = ort.SessionOptions()
        opts.log_severity_level = 3

        def session(graph: str) -> ort.InferenceSession:
            return ort.InferenceSession(
                path / f"onnx/{graph}_int8.onnx", opts, providers=["CPUExecutionProvider"]
            )

        # Loading is mostly single-threaded, so the parts load side by side.
        self.pool = ThreadPoolExecutor(4)
        vision = self.pool.submit(compile_vision, path / VISION, side)
        self.embed, self.encoder, self.decoder = self.pool.map(session, GRAPHS)
        self.path, self.visions = path / VISION, {side: vision.result()}
        self.tokenizer = Tokenizer.from_file(path / "tokenizer.json").compile()

    def look(self, image: Image.Image) -> tuple[str, list[Thing]]:
        """Return a caption and the located objects."""
        features = self.encode_image(image)
        objects = self.pool.submit(self.generate, features, OBJECTS, 512)
        caption = self.generate(features, CAPTION, 256)
        things = parse_located(objects.result(), image.width, image.height)
        # A "poster" or "screenshot" that fills the frame is the image itself.
        return caption, [t for t in things if t.box.area < 0.95 * image.width * image.height]

    def brief(self, image: Image.Image) -> str:
        """Return one sentence, in about a fifth of the time `look` takes."""
        return self.generate(self.encode_image(image, BRIEF_SIDE), BRIEF, 64)

    def encode_image(self, image: Image.Image, side: int = SIDE) -> np.ndarray:
        if side not in self.visions:
            self.visions[side] = compile_vision(self.path, side)
        # The model expects a square; stretching keeps every position a plain fraction of the image.
        pixels = np.asarray(image.resize((side, side), Image.Resampling.BICUBIC), np.float32) / 255
        pixels = ((pixels - MEAN) / STD).transpose(2, 0, 1)[None]
        return self.visions[side]([pixels])[0]

    def generate(self, features: np.ndarray, prompt: str, max_tokens: int) -> str:
        ids = np.array([self.tokenizer.encode(prompt).ids], np.int64)
        embeds = np.concatenate([features, self._embed(ids)], axis=1)
        mask = np.ones(embeds.shape[:2], np.int64)
        hidden = self.encoder.run(None, {"inputs_embeds": embeds, "attention_mask": mask})[0]

        empty = np.zeros((1, HEADS, 0, HEAD_DIM), np.float32)
        kinds = ("decoder.key", "decoder.value", "encoder.key", "encoder.value")
        past = {f"past_key_values.{i}.{k}": empty for i in range(LAYERS) for k in kinds}
        names = [o.name for o in self.decoder.get_outputs()]

        out = [DECODER_START]
        for step in range(max_tokens):
            feed = {
                "encoder_hidden_states": hidden,
                "encoder_attention_mask": mask,
                "inputs_embeds": self._embed(np.array([[out[-1]]], np.int64)),
                "use_cache_branch": np.array([step > 0]),
                **past,
            }
            result = dict(zip(names, self.decoder.run(None, feed), strict=True))
            for name in past:
                # Cross-attention entries are only valid from the first step; later ones come back empty.
                if step == 0 or ".decoder." in name:
                    past[name] = result[name.replace("past_key_values", "present")]
            if step == 0:
                out.append(BOS)
                continue
            logits = result["logits"][0, -1]
            logits[banned_tokens(out)] = -np.inf
            token = int(logits.argmax())
            if token == EOS:
                break
            out.append(token)
        text = self.tokenizer.decode(out, skip_special_tokens=False)
        return re.sub(r"</?s>|<pad>", "", text).strip()

    def _embed(self, ids: np.ndarray) -> np.ndarray:
        return self.embed.run(None, {"input_ids": ids})[0]
