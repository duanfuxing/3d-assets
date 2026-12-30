"""Build a verified, offline public search index. Run before starting the API."""

import argparse
import json
import os
import sys
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asset_service.semantic import (
    CATALOG,
    PREFIX,
    REPO,
    REV,
    VERSION,
    WEIGHTS,
    Encoder,
    digest,
    thumbnail_profiles,
)
from asset_service.storage import origin


def fetch(path, sha, url):
    if path.exists() and digest(path) == sha:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    for i in range(4):
        try:
            with requests.get(url, stream=True, timeout=(10, 150)) as r:
                r.raise_for_status()
                with tmp.open("wb") as out:
                    for b in r.iter_content(1024 * 256):
                        out.write(b)
            if digest(tmp) != sha:
                raise ValueError("checksum mismatch")
            tmp.replace(path)
            return
        except (OSError, ValueError, requests.RequestException):
            if i == 3:
                raise RuntimeError("could not verify " + path.name) from None
            time.sleep(2**i)


def build(root, base, mirror, threads):
    root.mkdir(exist_ok=True, parents=True)
    fetch(root / "catalog.json", CATALOG, base + "/" + PREFIX + "catalog.json")
    catalog = json.loads((root / "catalog.json").read_text())
    rows = catalog["items"]
    assert catalog["keyPrefix"] == PREFIX and len(rows) == 2595
    for name, sha in WEIGHTS.items():
        file = "onnx/" + name if name.endswith("onnx") else name
        fetch(root / name, sha, f"{mirror}/{REPO}/resolve/{REV}/{file}")

    def thumbnail(r):
        fetch(
            root / r["thumbnail"],
            r["thumbnail_sha256"],
            base + "/" + PREFIX + r["thumbnail"],
        )

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(thumbnail, rows))
    decoder = root / "meshoptimizer-0.25.0.tgz"
    fetch(
        decoder,
        "dc81f04fda9e01efe4d46636b813b28a5376a72ab0628717f73c0a05eb465d5b",
        "https://registry.npmjs.org/meshoptimizer/-/meshoptimizer-0.25.0.tgz",
    )
    with tarfile.open(decoder) as tar:
        for name in ("meshopt_decoder.js", "LICENSE.md"):
            (root / name).write_bytes(tar.extractfile("package/" + name).read())
    vectors = []
    if (root / "library.npz").exists():
        with np.load(root / "library.npz", allow_pickle=False) as previous:
            if (
                str(previous["encoder"]) == VERSION
                and str(previous["catalog"]) == CATALOG
                and previous["vectors"].shape == (len(rows), 512)
            ):
                if (
                    "profiles" in previous
                    and previous["profiles"].shape == (len(rows), 1024)
                    and previous["profiles"].dtype == np.uint8
                ):
                    print("verified existing index", len(rows))
                    return
                vectors = previous["vectors"]
    if not len(vectors):
        encoder = Encoder(root, threads)
        # Dynamic quantization uses per-batch ranges. Keep single-image queries reproducible.
        for i, r in enumerate(rows):
            with Image.open(root / r["thumbnail"]) as im:
                vectors.append(encoder.image(im))
            if (i + 1) % 250 == 0:
                print("encoded", i + 1, flush=True)
    profiles = thumbnail_profiles(root, rows)
    f = root / "library.tmp"
    with f.open("wb") as out:
        np.savez(
            out,
            vectors=np.stack(vectors),
            catalog=CATALOG,
            encoder=VERSION,
            profiles=profiles,
        )
    f.replace(root / "library.npz")
    print("library ready", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(os.getenv("SEARCH_ROOT") or "var/search")
    )
    parser.add_argument(
        "--origin", default=os.getenv("LIBRARY_ORIGIN") or os.getenv("TOS_CDN_HOST")
    )
    parser.add_argument(
        "--mirror",
        choices=["https://huggingface.co", "https://hf-mirror.com"],
        default="https://hf-mirror.com",
    )
    parser.add_argument("--threads", type=int, choices=range(1, 17), default=4)
    args = parser.parse_args()
    if not args.origin:
        parser.error("--origin is the public HTTPS TOS bucket origin")
    build(args.root, origin(args.origin), args.mirror, args.threads)
