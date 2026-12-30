"""Build a deployable source distribution without credentials or job data."""

import hashlib
import os
import tarfile
from pathlib import Path


def digest(p):
    with p.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def build():
    from prepare_engine import sources

    os.umask(0o077)
    paths = []
    for root in ("deploy", "scripts", "web", "src", "tests", "docs"):
        for p in sorted(Path(root).rglob("*")):
            if (
                p.is_file()
                and not p.is_symlink()
                and p.suffix
                in {".py", ".mjs", ".js", ".html", ".css", ".sql", ".sh", ".md", ".txt"}
                and "__pycache__" not in p.parts
            ):
                paths.append(p)
    labels = Path("src/asset_service/simready_zh.json")
    if labels.is_symlink() or not labels.is_file():
        raise ValueError("missing public labels")
    paths.append(labels)
    for f in ("README.md", ".env.example"):
        if Path(f).is_file():
            paths.append(Path(f))
    for name in (
        "model-viewer.min.js",
        "MODEL-VIEWER-LICENSE",
        "u2netp.onnx",
        "HUNYUAN-2.txt",
        "HUNYUAN-2.1.txt",
    ):
        p = Path("var/runtime-assets") / name
        if p.is_symlink() or not p.is_file():
            raise ValueError("runtime not prepared")
        paths.append(p)
    for p in sources(Path("var/runtime-assets/hunyuan")):
        if p.is_symlink() or not p.is_file():
            raise ValueError("run deploy/prepare_engine.py first")
        paths.append(p)
    dest = Path("var/releases")
    dest.mkdir(exist_ok=True)

    def normalize(info):
        info.mode = 0o755 if info.name.endswith(".sh") else 0o644
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mtime = 0
        return info

    archive = dest / "3d-assets.tar.gz"
    with tarfile.open(archive.with_suffix(".partial"), "w:gz") as tar:
        for p in paths:
            tar.add(p, arcname=p.as_posix(), filter=normalize, recursive=False)
    archive.with_suffix(".partial").replace(archive)
    (dest / "SHA256SUMS").write_text(digest(archive) + "  " + archive.name + "\n")
    with tarfile.open(archive, "r") as tar:
        names = tar.getnames()
        assert (
            "web/admin.html" in names
            and "src/asset_service/schema.sql" in names
            and "deploy/production.py" in names
        )
        assert not any(
            p.startswith((".env/", ".local/", ".git/")) or p == ".env" for p in names
        )
        for p in paths:
            if hashlib.sha256(
                tar.extractfile(p.as_posix()).read()
            ).hexdigest() != digest(p):
                raise ValueError("release mismatch")
    print("release", len(paths), archive, archive.stat().st_size, digest(archive))


if __name__ == "__main__":
    build()
