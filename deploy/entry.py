import json
import os
import runpy
import sys

os.environ.update(json.load(sys.stdin))
action = sys.argv[1]
if action == "client_check":
    import subprocess
    from pathlib import Path

    binary = next(
        Path("../hydual/qa/lib").glob("python*/site-packages/playwright/driver/node")
    )
    subprocess.run(
        [binary, "scripts/verify-client.mjs"],
        check=True,
        env={k: os.environ[k] for k in ("API_KEY", "API_PORT", "PATH")},
    )
    sys.exit(0)
if action == "release_check":
    import subprocess
    import tarfile
    import tempfile
    from pathlib import Path

    # The CPU-only venv cannot load native PyTorch pipelines.
    python = Path.cwd() / "var/clean/bin/python"
    if os.environ.get("HY3D_ENGINE_ROOT"):
        python = Path(sys.executable)
        os.environ["HY3D_ENGINE_ROOT"] = str(
            Path(os.environ["HY3D_ENGINE_ROOT"]).resolve()
        )
    if os.environ.get("QA_TAGGER") == "1":
        os.environ["TAGGER_ROOT"] = str(
            Path(os.environ.get("TAGGER_ROOT") or "var/tagger/models").resolve()
        )
        os.environ["QA_TAGGER_PYTHON"] = str(Path.cwd() / "var/tagger/venv/bin/python")
    sample = Path(os.environ.get("QA_SAMPLE", "../hydual/samples/demo.png")).resolve()
    with tempfile.TemporaryDirectory(dir="var") as temp:
        app = Path(temp).resolve()
        with tarfile.open("var/releases/3d-assets.tar.gz") as stream:
            stream.extractall(app, filter="data")
        (app / "var/log").mkdir()
        clean = dict(os.environ, QA_SAMPLE=str(sample), PYTHONPATH=str(app / "src"))
        subprocess.run(
            [python, "deploy/production_check.py"], env=clean, cwd=app, check=True
        )
        print("unpacked release verified")
    sys.exit(0)
if action == "clean_check":
    os.execv(
        "var/clean/bin/python", ["var/clean/bin/python", "deploy/production_check.py"]
    )
if action in [
    "storage",
    "db",
    "verify",
    "accept",
    "fault",
    "stats",
    "benchmark",
    "browser",
    "restore",
    "audit",
    "soak",
    "production_check",
]:
    runpy.run_path("deploy/" + action + ".py", run_name="__main__")
elif action == "migrate":
    from asset_service.db import migrate

    migrate()
elif action == "test":
    os.execv(sys.executable, [sys.executable, "-m", "pytest", "-q", "tests"])
else:
    runpy.run_path("deploy/manage.py", run_name="__main__")
