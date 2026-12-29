"""Collect the offline runtime on the authorized GPU host, never its settings."""

import hashlib
import os
import shutil
import sys
import tarfile
from pathlib import Path

root = Path(os.getenv("HY3D_EXISTING_DIR", "../hydual")).resolve()
dest = Path("var/runtime-assets")
dest.mkdir(exist_ok=True, parents=True)


def digest(p):
    with p.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


for name, sha in [
    (
        "app/model-viewer.min.js",
        "8367184a607fbe07a78b650c0d359e5ebbd96f7e2b22f95f761f559b63430386",
    ),
    ("app/MODEL-VIEWER-LICENSE", None),
    (
        "models/u2netp.onnx",
        "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8",
    ),
]:
    p = root / name
    if sha and digest(p) != sha:
        raise ValueError(name)
    shutil.copyfile(p, dest / p.name)
if "--gpu" in sys.argv:
    names = ["engine.py", "src/2/LICENSE", "src/2/NOTICE", "src/2.1/LICENSE"]
    for sub in ["src/2/hy3dgen", "src/2.1/hy3dshape", "models"]:
        for p in sorted((root / sub).rglob("*")):
            if (
                p.is_file()
                and p.suffix in {".py", ".yaml", ".onnx", ".ckpt", ".safetensors"}
                and not p.is_symlink()
            ):
                names.append(str(p.relative_to(root)))
    if not all(
        any(n.endswith(ext) for n in names) for ext in (".ckpt", ".safetensors")
    ):
        raise ValueError("missing weights")
    target = Path("var/hy3d-runtime.tar")
    with tarfile.open(target.with_suffix(".tmp"), "w") as tar:
        for n in names:
            p = root / n
            if p.is_symlink() or not p.is_file():
                raise ValueError(n)
            tar.add(p, arcname="engine/" + n, recursive=False)
    target.with_suffix(".tmp").replace(target)
    target.with_suffix(".sha256").write_text(digest(target) + "  " + target.name + "\n")
    print(target, target.stat().st_size, digest(target))

for version in ("2", "2.1"):
    shutil.copyfile(
        root / "src" / version / "LICENSE", dest / ("HUNYUAN-" + version + ".txt")
    )
