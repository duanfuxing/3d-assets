"""Production entrypoint. No workstation or SSH credentials are required."""

import hashlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "src"))
E = os.environ


def config(path):
    source = Path(path)
    if source.stat().st_mode & 0o077:
        raise SystemExit("configuration must be private (0600)")
    for line in source.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if value[:1] in ("'", '"') and value[-1:] == value[:1]:
            value = value[1:-1]
        if value:
            E.setdefault(key.strip(), value)


def prepared(role):
    defaults = dict(
        API_HOST="127.0.0.1",
        API_PORT="7100",
        WORKER_ID="gpu-1",
        REDIS_PREFIX="asset3d:",
        TASK_HEARTBEAT_SECONDS="10",
        HY3D_REQUEST_TIMEOUT_SECONDS="150",
        QUICK_CONCURRENCY="2",
        FINE_CONCURRENCY="1",
        QUICK_STEPS="5",
        FINE_STEPS="15",
        QUICK_MODEL="Hunyuan3D-2mini-Turbo",
        FINE_MODEL="Hunyuan3D-2.1",
        QUICK_RESOLUTION="128",
        FINE_RESOLUTION="256",
        MAX_UPLOAD_BYTES="10485760",
        MAX_IMAGE_PIXELS="16000000",
        GEOMETRY_PROFILE="full",
        STORAGE_BACKEND="tos",
        TOS_PREFIX="3d-assets/",
        ASSET_RUNTIME="var/runtime-assets",
        TASK_LEASE_SECONDS="90",
        TASK_TIMEOUT_SECONDS="300",
    )
    for key, val in defaults.items():
        E.setdefault(key, val)
    E.update(
        PYTHONPATH=str(ROOT / "src"),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )

    def require(*keys):
        for key in keys:
            if not E.get(key):
                raise SystemExit("missing " + key)

    if role in {"worker", "tagger"} and E.get("GPU_DEVICE"):
        E.setdefault("CUDA_VISIBLE_DEVICES", E["GPU_DEVICE"])
    if role == "backup":
        require("DATABASE_URL", "BACKUP_DIR", "BACKUP_KEY_HEX")
        return [sys.executable, "deploy/backup.py"]
    if role == "tagger":
        from asset_service.tagger import endpoint, model_name

        require("TAGGER_TOKEN", "TAGGER_API_URL")
        endpoint(E["TAGGER_API_URL"])
        if len(E["TAGGER_TOKEN"]) < 24 or E.get("TAGGER_DEVICE", "cpu") not in (
            "cpu",
            "cuda",
        ):
            raise SystemExit("invalid tagger configuration")
        if not 0 <= int(E.get("TAGGER_IDLE_SECONDS", "30")) <= 3600:
            raise SystemExit("invalid TAGGER_IDLE_SECONDS")
        root = Path(E.get("TAGGER_ROOT") or "var/tagger/models") / model_name()
        if not (root / "model.safetensors.index.json").is_file():
            raise SystemExit("run deploy/install.sh tagger")
        if "--check" in sys.argv:
            subprocess.run(
                [sys.executable, "scripts/download_tagger.py", "--verify"], check=True
            )
            from asset_service.tagger import Vision

            Vision()
        E["OMP_NUM_THREADS"] = "8"
        return [sys.executable, "-m", "asset_service.tagger"]
    runtime = Path(E["ASSET_RUNTIME"])
    if role == "api":
        from asset_service import principals
        from asset_service.storage import Store

        require("DATABASE_URL", "REDIS_URL", "OPS_TOKEN", "SERVICE_PROVIDER")
        if not E.get("CLIENTS_JSON"):
            require("API_KEY")
        if not E.get("NODES_JSON"):
            require("WORKER_TOKEN")
        from asset_service.settings import api_settings

        principals.validate()
        api_settings()
        Store()
        if "--check" in sys.argv:
            from asset_service.discovery import library

            library()
        args = [
            sys.executable,
            "-m",
            "uvicorn",
            "asset_service.api:app",
            "--host",
            E["API_HOST"],
            "--port",
            E["API_PORT"],
            "--no-access-log",
            "--no-proxy-headers",
            "--limit-concurrency",
            "128",
            "--timeout-graceful-shutdown",
            "90",
        ]
        if E.get("TLS_CERT") or E.get("TLS_KEY"):
            require("TLS_CERT", "TLS_KEY")
            if "--check" in sys.argv:
                import ssl

                ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(
                    E["TLS_CERT"], E["TLS_KEY"]
                )
            args += ["--ssl-certfile", E["TLS_CERT"], "--ssl-keyfile", E["TLS_KEY"]]
        elif E["API_HOST"] not in ("127.0.0.1", "::1"):
            raise SystemExit("public binding requires TLS")
        component = "model-viewer.min.js"
        expected = "8367184a607fbe07a78b650c0d359e5ebbd96f7e2b22f95f761f559b63430386"
    elif role == "worker":
        from asset_service.settings import service_url

        require("WORKER_API_URL", "WORKER_TOKEN")
        service_url(E["WORKER_API_URL"])
        if (
            int(E["TASK_HEARTBEAT_SECONDS"]) <= 0
            or int(E["HY3D_REQUEST_TIMEOUT_SECONDS"]) <= 0
        ):
            raise SystemExit("invalid heartbeat or request timeout")
        if not E.get("HY3D_ENGINE_ROOT") and not E.get("HY3D_INTERNAL_URL"):
            E["HY3D_ENGINE_ROOT"] = str(ROOT / "var/engine")
        if not E.get("HY3D_ENGINE_ROOT"):
            require("HY3D_INTERNAL_URL", "HY3D_API_TOKEN")
            service_url(E["HY3D_INTERNAL_URL"], legacy=True)
        elif not (Path(E["HY3D_ENGINE_ROOT"]) / "engine.py").is_file():
            from asset_service.weights import select, verify

            for mode, code in [
                ("quick", "2/hy3dgen/shapegen"),
                ("fine", "2.1/hy3dshape/hy3dshape"),
            ]:
                if int(E[mode.upper() + "_CONCURRENCY"]) > 0:
                    if not (runtime / "hunyuan" / code / "pipelines.py").is_file():
                        raise SystemExit(
                            "missing inference code, run deploy/prepare_engine.py"
                        )
                    if "--check" in sys.argv:
                        verify(Path(E["HY3D_ENGINE_ROOT"]) / "models", select(mode))
        if (
            not 0 <= int(E["QUICK_CONCURRENCY"]) <= 2
            or not 0 <= int(E["FINE_CONCURRENCY"]) <= 1
            or int(E["QUICK_CONCURRENCY"]) + int(E["FINE_CONCURRENCY"]) == 0
        ):
            raise SystemExit("invalid capacity")
        args = [sys.executable, "-m", "asset_service.worker"]
        component = "u2netp.onnx"
        expected = "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"
    else:
        raise SystemExit("role must be api, worker, tagger or backup")
    with open(runtime / component, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise SystemExit("runtime hash mismatch")
    return args


def child_env(role):
    shared = {
        "HOME",
        "PATH",
        "LANG",
        "PYTHONPATH",
        "PYTHONDONTWRITEBYTECODE",
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "LD_LIBRARY_PATH",
        "ASSET_RUNTIME",
        "SSL_CERT_FILE",
        "REQUESTS_CA_BUNDLE",
    }
    if role == "api":
        keys = shared | {
            "DATABASE_URL",
            "PGSSLMODE",
            "PGSSLROOTCERT",
            "REDIS_URL",
            "REDIS_PREFIX",
            "CLIENTS_JSON",
            "NODES_JSON",
            "WORKER_TOKEN",
            "WORKER_ID",
            "OPS_TOKEN",
            "API_KEY",
            "SERVICE_PROVIDER",
            "ALERT_WEBHOOK",
            "STORAGE_BACKEND",
            "GEOMETRY_PROFILE",
            "LIBRARY_ORIGIN",
            "TAGGER_TOKEN",
            "TAGGER_USE_SOURCE",
            "SEARCH_ROOT",
            "MAX_IMAGE_PIXELS",
            "MAX_UPLOAD_BYTES",
        }
        keys.update(
            k
            for k in E
            if k.startswith(("TOS_", "TASK_", "QUICK_", "FINE_", "DEFAULT_"))
        )
    elif role == "tagger":
        keys = shared | {
            "TAGGER_TOKEN",
            "TAGGER_API_URL",
            "TAGGER_DEVICE",
            "TAGGER_PRECISION",
            "TAGGER_ROOT",
            "TAGGER_IDLE_SECONDS",
            "CUDA_VISIBLE_DEVICES",
        }
    elif role == "backup":
        keys = shared | {
            "DATABASE_URL",
            "BACKUP_DIR",
            "BACKUP_KEY_HEX",
            "BACKUP_KEEP_DAYS",
            "ALERT_WEBHOOK",
            "PGSSLMODE",
            "PGSSLROOTCERT",
        }
    else:
        keys = shared | {
            "WORKER_TOKEN",
            "WORKER_API_URL",
            "HY3D_ENGINE_ROOT",
            "HY3D_INTERNAL_URL",
            "HY3D_API_TOKEN",
            "HY3D_REQUEST_TIMEOUT_SECONDS",
            "GPU_DEVICE",
            "CUDA_VISIBLE_DEVICES",
            "QUICK_CONCURRENCY",
            "FINE_CONCURRENCY",
            "TASK_HEARTBEAT_SECONDS",
            "MAX_IMAGE_PIXELS",
            "TORCH_HOME",
        }
    return {k: E[k] for k in keys if k in E}


def supervise(args, env):
    child = None
    ending = False

    def shutdown(*_):
        nonlocal ending
        ending = True
        if child and child.poll() is None:
            child.terminate()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    failures = 0
    while not ending:
        start = time.monotonic()
        child = subprocess.Popen(args, env=env, stdin=subprocess.DEVNULL)
        if ending:
            child.terminate()
        child.wait()
        if ending:
            break
        failures = 0 if time.monotonic() - start > 60 else failures + 1
        print("child exited", child.returncode, "restarting", flush=True)
        time.sleep(min(30, 2 ** min(5, failures)))


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) < 2:
        raise SystemExit(
            "production.py api|worker|tagger|backup [private-config] [--check]"
        )
    role = sys.argv[1]
    if len(sys.argv) > 2 and not sys.argv[2].startswith("--"):
        config(sys.argv[2])
    command = prepared(role)
    env = child_env(role)
    if "--check" in sys.argv:
        print(role, "configuration OK")
    elif role == "backup" or "--single" in sys.argv:
        os.execve(sys.executable, command, env)
    else:
        supervise(command, env)
