"""Deploy a source allowlist. Never upload .env or a private key."""

import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])


def read():
    d = {}
    for line in Path(".env").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if value[:1] in ("'", '"') and value[-1:] == value[:1]:
            value = value[1:-1]
        d[key.strip()] = value
    return d


def ssh(command, data=None, forward=False, output=None):
    r, w = os.pipe()
    os.write(w, (cfg["GPU_SSH_PASSWORD"] + "\n").encode())
    os.close(w)
    try:
        subprocess.run(
            [
                "sshpass",
                "-d",
                str(r),
                "ssh",
                "-T",
                "-o",
                "StrictHostKeyChecking=yes",
                "-o",
                "UserKnownHostsFile=" + cfg["GPU_SSH_KNOWN_HOSTS"],
                "-o",
                "ConnectTimeout=12",
                "-o",
                "ServerAliveInterval=30",
                "-p",
                cfg["GPU_SSH_PORT"],
                *(
                    [
                        "-N",
                        "-o",
                        "ExitOnForwardFailure=yes",
                        "-L",
                        "127.0.0.1:7100:127.0.0.1:" + cfg["API_PORT"],
                    ]
                    if forward
                    else []
                ),
                cfg["GPU_SSH_USER"] + "@" + cfg["GPU_SSH_HOST"],
                *([command] if command else []),
            ],
            input=data,
            stdout=output,
            pass_fds=(r,),
            check=True,
        )
    except subprocess.CalledProcessError as e:
        raise SystemExit(e.returncode)
    finally:
        os.close(r)


cfg = read()
folder = shlex.quote(cfg["GPU_WORK_DIR"])
op = sys.argv[1]
if op == "tunnel":
    print("Open http://127.0.0.1:7100/ while this SSH session is active", flush=True)
    try:
        ssh(None, forward=True)
    except KeyboardInterrupt:
        pass
elif op in ("fetch-release", "fetch-engine"):
    local = Path(".local/releases")
    local.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.umask(0o077)
    items = (
        ["releases/3d-assets.tar.gz", "releases/SHA256SUMS"]
        if op == "fetch-release"
        else ["hy3d-runtime.tar", "hy3d-runtime.sha256"]
    )
    for name in items:
        dest = local / Path(name).name
        tmp = dest.with_suffix(".part")
        with tmp.open("wb") as out:
            ssh("cd " + folder + " && cat var/" + name, output=out)
        tmp.replace(dest)
        print(dest, dest.stat().st_size)
elif op == "sync":
    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w:gz") as tar:
        for root in ["src", "tests", "deploy", "web", "scripts", "docs"]:
            for p in Path(root).rglob("*"):
                if (
                    p.suffix
                    in {
                        ".py",
                        ".sql",
                        ".sh",
                        ".txt",
                        ".js",
                        ".html",
                        ".css",
                        ".mjs",
                        ".md",
                    }
                    and p.is_file()
                    and not p.is_symlink()
                ):
                    tar.add(p)
        for extra in [
            "README.md",
            ".env.example",
            "src/asset_service/simready_zh.json",
        ]:
            if not Path(extra).is_symlink():
                tar.add(extra)
    ssh(f"umask 077; mkdir -p {folder} && cd {folder} && tar xzmf -", stream.getvalue())
elif op == "inspect":
    ssh(
        f"nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv; df -h /root/autodl-tmp /; command -v redis-server; ls /usr/lib/postgresql || :; ls -ld {folder} /root/autodl-tmp/hydual/env || :; curl -fsS --max-time 4 http://127.0.0.1:6008/healthz; echo; date"
    )
elif op == "run":
    ssh("cd " + folder + " && " + sys.argv[2])
elif op in (
    "storage",
    "db",
    "migrate",
    "test",
    "start",
    "verify",
    "accept",
    "stop",
    "worker",
    "api",
    "fault",
    "stats",
    "benchmark",
    "browser",
    "restore",
    "audit",
    "soak",
    "production_check",
    "clean_check",
    "release_check",
    "client_check",
):
    base = {"DATABASE_URL", "REDIS_URL", "REDIS_PREFIX"}
    tos_keys = {
        "TOS_SOURCE_KEY_HEX",
        "TOS_REGION",
        "TOS_BUCKET",
        "TOS_ENDPOINT",
        "TOS_ACCESS_KEY_ID",
        "TOS_SECRET_ACCESS_KEY",
        "TOS_SECURITY_TOKEN",
        "TOS_CDN_HOST",
        "TOS_PREFIX",
        "STORAGE_BACKEND",
    }
    core = {
        "OPS_TOKEN",
        "SERVICE_PROVIDER",
        "CLIENTS_JSON",
        "NODES_JSON",
        "ALERT_WEBHOOK",
        "ASSET_RUNTIME",
        "API_KEY",
        "WORKER_TOKEN",
        "API_PORT",
        "API_HOST",
        "WORKER_ID",
        "WORKER_API_URL",
        "HY3D_API_TOKEN",
        "HY3D_INTERNAL_URL",
        "HY3D_ENGINE_ROOT",
        "HY3D_REQUEST_TIMEOUT_SECONDS",
        "TASK_QUEUE_LIMIT",
        "TASK_LEASE_SECONDS",
        "TASK_MAX_ATTEMPTS",
        "TASK_HEARTBEAT_SECONDS",
        "TASK_TIMEOUT_SECONDS",
        "QUICK_CONCURRENCY",
        "FINE_CONCURRENCY",
        "GPU_DEVICE",
        "MAX_UPLOAD_BYTES",
        "MAX_IMAGE_PIXELS",
        "DEFAULT_HEIGHT_M",
        "DEFAULT_SEED",
        "GEOMETRY_PROFILE",
        "SEARCH_ROOT",
        "LIBRARY_ORIGIN",
        "TAGGER_TOKEN",
        "TAGGER_API_URL",
        "TAGGER_USE_SOURCE",
        "TAGGER_ROOT",
        "TAGGER_DEVICE",
        "TAGGER_PRECISION",
        "TAGGER_IDLE_SECONDS",
        "QA_SAMPLE",
        "QUICK_MODEL",
        "FINE_MODEL",
        "QUICK_STEPS",
        "FINE_STEPS",
        "QUICK_RESOLUTION",
        "FINE_RESOLUTION",
    }
    allowed = {
        "storage": tos_keys,
        "db": base,
        "migrate": base,
        "test": base,
        "stop": set(),
        "soak": {"API_KEY", "API_PORT", "OPS_TOKEN"},
        "client_check": {"API_KEY", "API_PORT"},
        "verify": {"API_KEY", "API_PORT"},
        "stats": base,
        "benchmark": base | {"API_KEY", "API_PORT"},
        "browser": {"API_KEY", "API_PORT", "OPS_TOKEN"},
        "restore": base,
        "accept": base | {"API_KEY", "API_PORT"},
    }.get(op, base | tos_keys | core)
    conf = {k: v for k, v in cfg.items() if k in allowed}
    if op == "test":
        for option in ("QA_UI", "CHECK_MODELSCOPE"):
            if os.getenv(option) == "1":
                conf[option] = "1"
    if op in {"production_check", "release_check"} and os.getenv("QA_TAGGER") == "1":
        conf["QA_TAGGER"] = "1"
        if op == "release_check" and os.getenv("QA_MIXED") == "1":
            conf["QA_MIXED"] = "1"
        if os.getenv("QA_EXPECT_TAG"):
            conf["QA_EXPECT_TAG"] = os.environ["QA_EXPECT_TAG"]
    if op in {"production_check", "release_check"} and os.getenv("QA_SAMPLE"):
        conf["QA_SAMPLE"] = os.environ["QA_SAMPLE"]
    if op in {"production_check", "release_check", "test"} and os.getenv(
        "QA_SEARCH_ROOT"
    ):
        conf["SEARCH_ROOT"] = os.environ["QA_SEARCH_ROOT"]
    ssh(
        "cd "
        + folder
        + " && umask 077 && PYTHONPATH=src .venv/bin/python deploy/entry.py "
        + op,
        json.dumps(conf).encode(),
    )
else:
    raise SystemExit("unknown action")
