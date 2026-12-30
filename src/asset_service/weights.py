#!/usr/bin/env python3
"""Install only the pinned Tencent geometry files. No account or hub cache required."""

import argparse
import fcntl
import hashlib
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
QUICK = "Hunyuan3D-2mini"
FINE = "Hunyuan3D-2.1"
REVISIONS = {
    QUICK: "d6cd48eca6b830f96fa9454b0bf7b80a4c4c1e2d",
    FINE: "b753cdd70750bff62518f1bd74e6266621211552",
}


@dataclass(frozen=True)
class Resource:
    repo: str
    path: str
    size: int
    sha256: str

    @property
    def url(self):
        return f"https://modelscope.cn/models/Tencent-Hunyuan/{self.repo}/resolve/{REVISIONS[self.repo]}/{self.path}"

    @property
    def relative(self):
        return Path(self.repo) / self.path


FILES = (
    Resource(
        QUICK,
        "hunyuan3d-dit-v2-mini-turbo/config.yaml",
        1664,
        "be28205844da01bd5d3c5ba5160f5886fb9765d542483f9d12bda8f17324db5e",
    ),
    Resource(
        QUICK,
        "hunyuan3d-vae-v2-mini-turbo/config.yaml",
        335,
        "75315e176c36b290b317f187a46adc08f01a7193836f8e77767eec76e868d2ab",
    ),
    Resource(
        FINE,
        "hunyuan3d-dit-v2-1/config.yaml",
        2078,
        "a9e9b66f0163a9b827d730633ac88f47fcc8e3071dcbb9ee12d88ef7537c5c6e",
    ),
    Resource(
        QUICK,
        "hunyuan3d-vae-v2-mini-turbo/model.fp16.safetensors",
        407410402,
        "5dcaca67a8da9e7079fb7b55714a572d0651ac95983bb43099913feaf6738f94",
    ),
    Resource(
        QUICK,
        "hunyuan3d-dit-v2-mini-turbo/model.fp16.safetensors",
        3822584202,
        "bdbcef30dd0149a281e17d5b5b1fdad1122c904e098a42f3100e04e03c247bc4",
    ),
    Resource(
        FINE,
        "hunyuan3d-dit-v2-1/model.fp16.ckpt",
        7366389768,
        "6b519fc7242f78e9b5f47ea4d55668fe3d944a2d27332f4ca68d29a6ff603f5e",
    ),
)


def select(mode):
    return [
        f
        for f in FILES
        if mode == "all" or f.repo == (QUICK if mode == "quick" else FINE)
    ]


def valid(path, item):
    if not path.is_file() or path.stat().st_size != item.size:
        return False
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest() == item.sha256


def transfer(session, item, temp):
    offset = temp.stat().st_size if temp.exists() else 0
    if offset == item.size:
        return
    if offset > item.size:
        temp.unlink()
        offset = 0
    headers = {"Accept-Encoding": "identity"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    with session.get(item.url, headers=headers, stream=True, timeout=(15, 90)) as resp:
        resp.raise_for_status()
        if not resp.url.startswith("https://"):
            raise ValueError("non-HTTPS response")
        if resp.status_code == 206:
            if (
                resp.headers.get("Content-Range")
                != f"bytes {offset}-{item.size - 1}/{item.size}"
            ):
                raise ValueError("unexpected Content-Range")
        elif resp.status_code == 200:
            offset = 0  # A CDN may ignore Range. Never append a full response.
        else:
            raise ValueError(f"unexpected HTTP {resp.status_code}")
        length = resp.headers.get("Content-Length")
        if length and int(length) != item.size - offset:
            raise ValueError("unexpected Content-Length")
        started = last = time.monotonic()
        received = 0
        with temp.open("ab" if offset else "wb") as fp:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                received += len(chunk)
                if offset + received > item.size:
                    raise ValueError("oversized body")
                fp.write(chunk)
                now = time.monotonic()
                if now - last >= 10:
                    print(
                        f"  {(offset + received) / item.size:.1%}  {received / (now - started) / 1e6:.2f} MB/s",
                        flush=True,
                    )
                    last = now
            fp.flush()
            os.fsync(fp.fileno())
        if offset + received != item.size:
            raise ValueError("interrupted download")


def install(session, folder, item, attempts=4):
    target = folder / item.relative
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(target.name + ".part")
    if temp.is_symlink() or target.is_symlink():
        raise ValueError(f"refusing symlink: {item.relative}")
    if valid(target, item):
        print("Verified, skipping", item.relative, flush=True)
        return
    for attempt in range(attempts):
        try:
            print(f"ModelScope {item.relative}  {item.size:,} bytes", flush=True)
            transfer(session, item, temp)
            if not valid(temp, item):
                temp.unlink(missing_ok=True)
                raise ValueError("SHA-256 mismatch")
            temp.replace(target)
            print("Verified", item.relative, flush=True)
            return
        except (ValueError, requests.RequestException) as exc:
            if isinstance(exc, requests.HTTPError):
                reason = f"HTTP {exc.response.status_code}"
            elif isinstance(exc, requests.RequestException):
                reason = type(exc).__name__
            else:
                reason = str(exc)
            if attempt + 1 == attempts:
                raise RuntimeError(f"{item.relative}: {reason}") from None
            print(f"Retrying: {reason}", file=sys.stderr, flush=True)
            time.sleep(2**attempt)


def verify(folder, items):
    errors = [
        str(item.relative) for item in items if not valid(folder / item.relative, item)
    ]
    if errors:
        raise ValueError("missing or corrupt: " + ", ".join(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(os.getenv("HY3D_ENGINE_ROOT") or ROOT / "var/engine") / "models"
    parser.add_argument("--model-dir", type=Path, default=default)
    parser.add_argument("--mode", choices=("quick", "fine", "all"), default="all")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Only check local sizes and SHA-256; never access the network",
    )
    args = parser.parse_args()
    folder = args.model_dir.resolve()
    items = select(args.mode)
    if args.verify:
        verify(folder, items)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        with (
            (folder / ".download.lock").open("a") as lock,
            requests.Session() as session,
        ):
            fcntl.flock(lock, fcntl.LOCK_EX)
            for item in items:
                install(session, folder, item)
    print(f"OK: {len(items)} files, {sum(f.size for f in items):,} bytes, {folder}")
