"""Prepare geometry code for the application bundle, separately from the weights."""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

VERSIONS = {
    "2": ("f8db63096c8282cb27354314d896feba5ba6ff8a", "hy3dgen/shapegen"),
    "2.1": ("cb8965df64dd1b462fd77cbe86d7728e6b2e23ef", "hy3dshape/hy3dshape"),
}


def checkout(folder, version, revision, package):
    remote = f"https://github.com/Tencent-Hunyuan/Hunyuan3D-{version}.git"
    folder.mkdir()

    def git(*args):
        subprocess.run(["git", *args], cwd=folder, check=True)

    git("init", "-q")
    git("remote", "add", "origin", remote)
    git("fetch", "--no-tags", "--depth=1", "--filter=blob:none", "origin", revision)
    paths = [package, "LICENSE"]
    if version == "2":
        paths.extend(["hy3dgen/__init__.py", "NOTICE"])
    git("checkout", revision, "--", *paths)


def sources(root):
    for version, (_, package) in VERSIONS.items():
        folder = root / version
        yield folder / "LICENSE"
        if version == "2":
            yield folder / "NOTICE"
            yield folder / "hy3dgen/__init__.py"
        module = folder / package
        if not (module / "pipelines.py").is_file():
            raise ValueError(f"missing geometry sources: {module}")
        yield from sorted(module.rglob("*.py"))


def prepare(dest, source=None):
    if dest.exists():
        for path in sources(dest):
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"invalid runtime: {path}")
        print("Using packaged geometry code", dest)
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "geometry"
        if source is None:
            source = Path(temp)
            for version, (revision, package) in VERSIONS.items():
                checkout(source / version, version, revision, package)
        for path in sources(source):
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"invalid source: {path}")
            target = stage / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            if path.name == "__init__.py" and path.parent.name in (
                "shapegen",
                "hy3dshape",
            ):
                lines = path.read_text().splitlines(keepends=True)
                target.write_text(
                    "# Modified for 3d-assets: skip optional mesh postprocessors.\n"
                    + "".join(
                        line
                        for line in lines
                        if not line.startswith("from .postprocessors import ")
                    )
                )
            else:
                shutil.copyfile(path, target)
        stage.rename(dest)
        print("Prepared geometry code", dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        help="trusted source tree with 2/ and 2.1/ instead of GitHub",
    )
    args = parser.parse_args()
    prepare(
        Path(os.environ.get("ASSET_RUNTIME", "var/runtime-assets")) / "hunyuan",
        args.source,
    )
