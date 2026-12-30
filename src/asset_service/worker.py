import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from .geometry import FULL_PIPELINE, PRESETS
from .images import foreground

E = os.environ
API = E["WORKER_API_URL"]
OLD = E.get("HY3D_INTERNAL_URL", "")
engine = None
native = False
available = threading.Event()
TIMEOUT = int(E["HY3D_REQUEST_TIMEOUT_SECONDS"])


class Failure(Exception):
    pass


def call(path, method="GET", lease=None, old=False, **kw):
    headers = {
        "Authorization": "Bearer " + E["HY3D_API_TOKEN" if old else "WORKER_TOKEN"]
    }
    if lease:
        headers["lease"] = lease
    if old and method == "POST":
        headers["Content-Type"] = "image/png"
    with requests.Session() as session:
        session.trust_env = False
        session.verify = E.get("REQUESTS_CA_BUNDLE") or True
        r = session.request(
            method,
            (OLD if old else API) + path,
            headers=headers,
            timeout=(5, TIMEOUT),
            allow_redirects=False,
            **kw,
        )
    if r.status_code in (401, 403):
        raise Failure("auth")
    if old:
        if r.status_code == 429:
            raise Failure("busy")
        if r.status_code == 404:
            raise Failure("upstream_missing")
        if r.status_code in (400, 413, 415, 422):
            raise Failure("invalid_image")
    if not old and path.endswith("/result") and r.status_code == 422:
        raise Failure("invalid_glb")
    if not 200 <= r.status_code < 300:
        raise Failure("transport" if old else "storage")
    return r


def process(task):
    base = "/internal/" + task["id"]
    config = task["config"]
    stop = threading.Event()

    def post(action, **kw):
        return call(base + "/" + action, "POST", lease=task["lease"], **kw).json()

    def heartbeat():
        while not stop.wait(int(E["TASK_HEARTBEAT_SECONDS"])):
            try:
                post("pulse")
            except Exception:
                pass

    def stage(name, **kw):
        if post("pulse", params=dict(stage=name, **kw))["cancel"]:
            raise Failure("cancelled")

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        stage("preprocessing")
        src = call(base + "/input", lease=task["lease"])
        try:
            png = (
                src.content
                if src.headers.get("X-Processed") == "1"
                else foreground(src.content)
            )
        except (ValueError, OSError):
            raise Failure("invalid_image")
        stage("generating")
        if engine is not None:
            full = config.get("pipeline") == FULL_PIPELINE
            if full and (
                not native
                or PRESETS[config["mode"]] != (config["steps"], config["resolution"])
            ):
                raise Failure("invalid_glb")
            glb, _ = engine.run(
                config["mode"],
                png,
                seed=config["seed"],
                height=config["height_m"],
                **({"legacy": not full} if native else {}),
            )
            stage("postprocessing")
            post("result", files={"model": ("model.glb", glb), "fg": ("fg.png", png)})
            return
        job = task["upstream"]
        if not job:
            params = {k: config[k] for k in ("height_m", "seed", "mode")}
            stage("generating", submitting=True)
            try:
                job = call(
                    "/v1/jobs", "POST", old=True, params=params, data=png
                ).json()["id"]
            except Failure as exc:
                if str(exc) in ("busy", "auth", "invalid_image"):
                    raise
                raise Failure("submission_unknown") from exc
            except Exception as exc:
                raise Failure("submission_unknown") from exc
        stage("generating", upstream=job)
        path = "/v1/jobs/" + job
        start = time.monotonic()
        while time.monotonic() - start < TIMEOUT:
            state = call(path, old=True).json()["state"]
            if state == "done":
                break
            if state == "error":
                raise Failure("upstream_error")
            time.sleep(0.32)
        else:
            raise Failure("timeout")
        stage("postprocessing")
        glb = call(path + "/model.glb", old=True).content
        post("result", files={"model": ("model.glb", glb), "fg": ("fg.png", png)})
    except Exception as exc:
        code = (
            exc.args[0]
            if isinstance(exc, Failure)
            else ("timeout" if isinstance(exc, requests.Timeout) else "transport")
        )
        print(task["id"], code, type(exc).__name__, flush=True)
        post("fail", params={"code": code})
    finally:
        stop.set()


def loop(mode):
    while True:
        try:
            if not available.wait(3):
                continue
            t = call(
                "/internal/claim", "POST", params={"mode": mode, "full_mesh": native}
            ).json()
            if t:
                process(t)
        except Exception as e:
            print(mode, type(e).__name__, flush=True)
            time.sleep(3)


def telemetry():
    while True:
        try:
            index = E.get("GPU_DEVICE", "0")
            line = subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    index,
                    "--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu,name",
                    "--format=csv,noheader,nounits",
                ],
                timeout=5,
                text=True,
            )
            used, total, util, temp, gpu = map(str.strip, line.split(",", 4))
            ready = engine is not None
            if not ready:
                try:
                    with requests.Session() as s:
                        s.trust_env = False
                        r = s.get(OLD + "/healthz", timeout=4, allow_redirects=False)
                        ready = r.status_code == 200 and r.json().get("ready") is True
                except Exception:
                    pass
            payload = dict(
                used_mib=int(used),
                total_mib=int(total),
                utilization_pct=int(util),
                temperature_c=int(temp),
                gpu=gpu,
                ready=ready,
            )
            state = call("/internal/node", "POST", json=payload).json()
            if ready and not state["paused"]:
                available.set()
            else:
                available.clear()
        except Exception as e:
            available.clear()
            print("telemetry", type(e).__name__, flush=True)
        time.sleep(10)


def initialize_engine(folder):
    root = Path(folder).resolve()
    if not (root / "engine.py").exists():
        from .native import Engine as LocalEngine

        return LocalEngine(root)
    before = Path.cwd()
    sys.path.insert(0, str(root))
    try:
        from engine import Engine

        sys.path[:0] = [str(root / "src/2"), str(root / "src/2.1/hy3dshape")]
        obj = Engine()
        obj.configure(int(E["QUICK_CONCURRENCY"]), int(E["FINE_CONCURRENCY"]))
        return obj
    finally:
        os.chdir(before)


if __name__ == "__main__":
    if not API.startswith(("https://", "http://127.0.0.1:")):
        raise ValueError("worker requires TLS")
    if E.get("HY3D_ENGINE_ROOT"):
        native = not (Path(E["HY3D_ENGINE_ROOT"]) / "engine.py").exists()
        engine = initialize_engine(E["HY3D_ENGINE_ROOT"])
    elif not OLD.startswith("http://127.0.0.1:"):
        raise ValueError("legacy engine must be local")
    threading.Thread(target=telemetry, daemon=True).start()
    with ThreadPoolExecutor(3) as pool:
        for m in ("quick", "fine"):
            for _ in range(int(E[m.upper() + "_CONCURRENCY"])):
                pool.submit(loop, m)
