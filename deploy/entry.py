import json
import os
import runpy
import sys

config = json.load(sys.stdin)
if (
    config.get("QA_MIXED") == "1"
    and sys.argv[1] == "release_check"
    and not os.getenv("QA_CHILD")
):
    import subprocess
    import time

    path = f"var/qa-mixed-{int(time.time())}.log"
    with open(path, "xb") as log:
        p = subprocess.Popen(
            [sys.executable, "-u", __file__, sys.argv[1]],
            env=dict(os.environ, QA_CHILD="1"),
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        p.stdin.write(json.dumps(config).encode())
        p.stdin.close()
    print("mixed acceptance", p.pid, path)
    sys.exit(0)
os.environ.update(config)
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
    paths = ["tests/ui_tagging.py"] if os.getenv("QA_UI") == "1" else ["tests"]
    os.execv(sys.executable, [sys.executable, "-m", "pytest", "-q", *paths])
else:
    runpy.run_path("deploy/manage.py", run_name="__main__")
