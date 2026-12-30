"""Run each configured GPU lane with a local sample and validate the GLBs."""

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asset_service.images import foreground, inspect_glb
from asset_service.native import Engine

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--mode", choices=("quick", "fine", "hd", "all"), default="all")
    args = parser.parse_args()
    os.environ.setdefault("ASSET_RUNTIME", str(ROOT / "var/runtime-assets"))
    os.environ.setdefault("QUICK_CONCURRENCY", "2")
    os.environ.setdefault("FINE_CONCURRENCY", "1")
    jobs = []
    for mode, limit in (("quick", 2), ("fine", 1)):
        key = mode.upper() + "_CONCURRENCY"
        if args.mode not in ("all", mode) and not (
            mode == "fine" and args.mode == "hd"
        ):
            os.environ[key] = "0"
        n = int(os.environ[key])
        if not 0 <= n <= limit:
            parser.error(f"invalid {key}")
        jobs.extend(["hd" if args.mode == "hd" else mode] * n)
    if not jobs:
        parser.error("no GPU lanes enabled")
    png = foreground(args.image.read_bytes())
    start = time.monotonic()
    engine = Engine(
        Path(os.getenv("HY3D_ENGINE_ROOT") or ROOT / "var/engine").resolve()
    )
    print(f"Load and verify: {time.monotonic() - start:.2f}s", flush=True)

    def check(mode):
        start = time.monotonic()
        data, _ = engine.run(mode, png, seed=42, height=1.0)
        _, meta = inspect_glb(data, 1.0)
        print(
            mode,
            f"{time.monotonic() - start:.2f}s",
            len(data),
            "bytes",
            meta,
            flush=True,
        )

    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        list(pool.map(check, jobs))
    if args.mode == "all" and "fine" in jobs:
        check("hd")
    print("Peak reserved MiB", engine.torch.cuda.max_memory_reserved() // 2**20)


if __name__ == "__main__":
    main()
