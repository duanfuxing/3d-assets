"""Pinned Chinese CLIP encoders. No downloads on a request or GPU allocations."""

import hashlib
import threading
from functools import lru_cache

import numpy as np
from PIL import Image

REPO = "Xenova/chinese-clip-vit-base-patch16"
REV = "f26904860903e70e050b8f48255e5f48401816e9"
WEIGHTS = {
    "model_quantized.onnx": "a2c2849329eafb24100acec5a9421a39f8cb445296444c5c98855b69e5e7a751",
    "tokenizer.json": "7dfbf1966ebf99d471c3796e9b457329d2b2182b817e144f1e904b957745c839",
}
VERSION = REV + "-rgb-v1"
PREFIX = "3d-assets/library/nvidia-simready/c8164c030c55-white-v1/"
CATALOG = "6126be30cb2951369f16e2c7de095bdb5e7290af44edac3a4d9838e09a3030c1"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if x.shape[-1] != 512 or not np.all(np.isfinite(norm) & (norm > 1e-8)):
        raise ValueError("invalid embedding")
    return x / norm


def profile(image):
    """Small luminance map for detecting rescaled copies of known thumbnails."""
    im = image.convert("RGBA")
    gray = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("L")
    return np.asarray(
        gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.uint8
    ).ravel()


def thumbnail_profiles(root, rows):
    values = []
    for row in rows:
        path = root / row["thumbnail"]
        if digest(path) != row["thumbnail_sha256"]:
            raise ValueError("thumbnail checksum mismatch")
        with Image.open(path) as im:
            values.append(profile(im))
    return np.stack(values)


def pixels(image):
    im = image.convert("RGBA")
    im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im).convert("RGB")
    array = (
        np.asarray(im.resize((224, 224), Image.Resampling.BICUBIC), dtype=np.float32)
        / 255
    )
    return (
        (
            (array - [0.48145466, 0.4578275, 0.40821073])
            / [0.26862954, 0.26130258, 0.27577711]
        )
        .transpose(2, 0, 1)
        .astype("float32")
    )


class Encoder:
    def __init__(self, root, threads=2):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if not all(digest(root / name) == sha for name, sha in WEIGHTS.items()):
            raise ValueError("invalid Chinese CLIP files")
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=52)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(root / "model_quantized.onnx"), opts, providers=["CPUExecutionProvider"]
        )
        self.lock = threading.Lock()

    def run(self, images, text, output):
        with self.lock:
            ids = np.array([self.tokenizer.encode(text).ids], dtype=np.int64)
            values = self.session.run(
                [output],
                {
                    "input_ids": ids,
                    "pixel_values": images,
                    "attention_mask": np.ones_like(ids),
                },
            )
        return normalize(values[0])

    @lru_cache(maxsize=256)
    def text(self, text):
        return self.run(np.zeros((1, 3, 224, 224), np.float32), text, "text_embeds")[0]

    def image(self, im):
        return self.run(pixels(im)[None], "物品", "image_embeds")[0]
