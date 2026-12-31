import os
import signal
import subprocess
import sys
import time
from pathlib import Path

E = os.environ
op = sys.argv[1]
directory = Path.cwd()


def running(kind):
    f = Path("var/" + kind + ".pid")
    if f.exists():
        pid = int(f.read_text())
        p = Path("/proc") / str(pid)
        try:
            if (p / "cwd").resolve() == directory and (
                "asset_service." + kind
            ).encode() in (p / "cmdline").read_bytes():
                return pid
        except FileNotFoundError:
            pass


def stop(kind):
    pid = running(kind)
    if pid:
        os.kill(pid, signal.SIGTERM)
        for _ in range(200):
            if not running(kind):
                return
            time.sleep(0.1)
        raise SystemExit(kind + " still running")


def start(kind):
    if running(kind):
        return
    common = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "PYTHONPATH": "src",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    keys = {
        "WORKER_TOKEN",
        "WORKER_ID",
        "MAX_IMAGE_PIXELS",
        "QUICK_CONCURRENCY",
        "FINE_CONCURRENCY",
    }
    if kind in {"worker", "tagger"} and E.get("GPU_DEVICE"):
        common["CUDA_VISIBLE_DEVICES"] = E["GPU_DEVICE"]
        if kind == "worker":
            common["GPU_DEVICE"] = E["GPU_DEVICE"]
    executable = sys.executable
    if kind == "tagger":
        args = ["asset_service.tagger"]
        executable = "var/tagger/venv/bin/python"
        E.setdefault("TAGGER_API_URL", "http://127.0.0.1:" + E["API_PORT"])
        common["OMP_NUM_THREADS"] = "8"
        keys = {
            k
            for k in E
            if k
            in {
                "TAGGER_TOKEN",
                "TAGGER_API_URL",
                "TAGGER_DEVICE",
                "TAGGER_PRECISION",
                "TAGGER_ROOT",
                "TAGGER_IDLE_SECONDS",
            }
        }
    elif kind == "api":
        root = E.get("HY3D_ENGINE_ROOT")
        native = root and not (Path(root) / "engine.py").is_file()
        E.setdefault("GEOMETRY_PROFILE", "full" if native else "legacy")
        if E["GEOMETRY_PROFILE"] == "full" and not native and op == "start":
            raise SystemExit("full geometry requires a native HY3D_ENGINE_ROOT")
        args = [
            "uvicorn",
            "asset_service.api:app",
            "--host",
            "127.0.0.1",
            "--port",
            E["API_PORT"],
            "--no-access-log",
        ]
        keys.update(
            [
                "API_KEY",
                "REDIS_URL",
                "REDIS_PREFIX",
                "DATABASE_URL",
                "STORAGE_BACKEND",
                "MAX_UPLOAD_BYTES",
                "GEOMETRY_PROFILE",
                "SEARCH_ROOT",
                "LIBRARY_ORIGIN",
            ]
        )
        keys.update(
            k
            for k in E
            if k.startswith(("TOS_", "QUICK_", "FINE_", "TASK_", "DEFAULT_"))
        )
    else:
        args = ["asset_service.worker"]
        if E.get("HY3D_ENGINE_ROOT"):
            keys.add("HY3D_ENGINE_ROOT")
        else:
            keys.update(("HY3D_INTERNAL_URL", "HY3D_API_TOKEN"))
        keys.update(
            [
                "WORKER_API_URL",
                "HY3D_REQUEST_TIMEOUT_SECONDS",
                "TASK_HEARTBEAT_SECONDS",
            ]
        )
    keys.update(
        k
        for k in E
        if k == "ASSET_RUNTIME"
        or (
            kind == "api"
            and k
            in (
                "OPS_TOKEN",
                "CLIENTS_JSON",
                "NODES_JSON",
                "ALERT_WEBHOOK",
                "SERVICE_PROVIDER",
                "TAGGER_USE_SOURCE",
                "TAGGER_TOKEN",
            )
        )
    )
    env = common | {k: E[k] for k in keys if k in E}
    with open("var/log/" + kind, "ab") as log:
        p = subprocess.Popen(
            [executable, "-m", *args],
            env=env,
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
    Path("var/" + kind + ".pid").write_text(str(p.pid))
    time.sleep(2)
    if p.poll() is not None:
        raise SystemExit(kind + " startup failed")
    print(kind, p.pid)


if op == "stop":
    stop("tagger")
    stop("worker")
    stop("api")
else:
    if (int(E["QUICK_CONCURRENCY"]), int(E["FINE_CONCURRENCY"])) != (2, 1):
        raise SystemExit("invalid capacity")
    if (
        not E.get("API_KEY")
        or not E.get("WORKER_TOKEN")
        or not (E.get("HY3D_ENGINE_ROOT") or E.get("HY3D_API_TOKEN"))
    ):
        raise SystemExit("missing tokens")
    if op in ("api", "start"):
        start("api")
    if op in ("worker", "start"):
        start("worker")
    if op == "start" and E.get("TAGGER_TOKEN"):
        start("tagger")
