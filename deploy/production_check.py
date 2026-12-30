"""Exercise the real release launcher with an isolated schema, TLS and separate worker."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import requests

from asset_service import db as d

sys.path.insert(0, "deploy")
from backup import decrypt, dump

E = os.environ


def backup_check(tmp):
    root = Path("/var/lib/3d-asset-service/runtime/usr")
    if root.exists():
        E["PATH"] = str(root / "lib/postgresql/14/bin") + ":" + E["PATH"]
        E["LD_LIBRARY_PATH"] = str(root / "lib/x86_64-linux-gnu")
    E["BACKUP_DIR"] = str(tmp)
    E["BACKUP_KEY_HEX"] = os.urandom(32).hex()
    result = dump()
    with tempfile.TemporaryFile() as plain:
        decrypt(result, plain)
        plain.seek(0)
        assert b" TABLE public tasks " in subprocess.check_output(
            ["pg_restore", "-l"], stdin=plain
        )
    print("encrypted backup verified", flush=True)


@contextmanager
def launch(role, env):
    with open("var/log/rehearsal-" + role, "ab") as log:
        p = subprocess.Popen(
            [sys.executable, "deploy/production.py", role],
            env=env,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
        try:
            yield p
        finally:
            p.terminate()
            try:
                p.wait(20)
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(15)


def eventually(fn, attempts=80):
    for _ in range(attempts):
        try:
            if fn():
                return
        except requests.ConnectionError:
            pass
        time.sleep(0.5)
    raise RuntimeError("rehearsal timed out")


schema = "qa_" + d.uid()
with d.db() as c:
    c.execute("CREATE SCHEMA " + schema)
try:
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        tmp = Path(folder)
        backup_check(tmp)
        cert = tmp / "cert.pem"
        private = tmp / "key.pem"
        subprocess.run(
            [
                "openssl",
                "req",
                "-x509",
                "-newkey",
                "rsa:2048",
                "-nodes",
                "-keyout",
                private,
                "-out",
                cert,
                "-days",
                "1",
                "-subj",
                "/CN=localhost",
                "-addext",
                "subjectAltName=IP:127.0.0.1",
            ],
            check=True,
            stderr=subprocess.DEVNULL,
        )
        one, two, node, operator = [d.uid() for _ in range(4)]
        base = "https://127.0.0.1:17109"
        api = {
            k: v
            for k, v in E.items()
            if k.startswith("TOS_")
            or k in ("DATABASE_URL", "REDIS_URL", "PATH", "LANG")
        }
        api.update(
            API_PORT="17109",
            SERVICE_PROVIDER="演练环境",
            TLS_KEY=str(private),
            TLS_CERT=str(cert),
            OPS_TOKEN=operator,
            CLIENTS_JSON=json.dumps(
                {"blue": {"tokens": [one], "queue": 2}, "green": {"tokens": [two]}}
            ),
            NODES_JSON=json.dumps({"gpua": {"tokens": [node], "quick": 1, "fine": 1}}),
            REDIS_PREFIX="asset3d:" + schema + ":",
            DATABASE_URL=E["DATABASE_URL"] + "?options=-csearch_path%3D" + schema,
        )
        worker = dict(
            PATH=E["PATH"],
            WORKER_API_URL=base,
            WORKER_TOKEN=node,
            **(
                {"HY3D_ENGINE_ROOT": str(Path(E["HY3D_ENGINE_ROOT"]).resolve())}
                if E.get("HY3D_ENGINE_ROOT")
                else {
                    "HY3D_API_TOKEN": E["HY3D_API_TOKEN"],
                    "HY3D_INTERNAL_URL": E["HY3D_INTERNAL_URL"],
                }
            ),
            REQUESTS_CA_BUNDLE=str(cert),
            QUICK_CONCURRENCY="1",
        )

        def call(path, token=one, method="GET", code=200, **kwargs):
            resp = requests.request(
                method,
                base + path,
                headers={"Authorization": "Bearer " + token},
                verify=str(cert),
                timeout=30,
                **kwargs,
            )
            assert resp.status_code == code, (path, resp.status_code)
            if resp.headers.get("content-type", "").startswith("application/json"):
                return resp.json()

        def ready():
            return call("/v1/health")["ready"]

        with launch("api", api) as parent:
            eventually(ready)
            assert call("/provider")["name"] == "演练环境"
            call("/licenses/2.1")
            call("/ops/status", one, code=401)
            call("/v1/tasks", node, code=401)
            assert call("/v1/tasks", two)["items"] == []

            def pid():
                return int(
                    Path(f"/proc/{parent.pid}/task/{parent.pid}/children")
                    .read_text()
                    .split()[0]
                )

            child = pid()
            os.kill(child, signal.SIGTERM)
            time.sleep(1)
            eventually(ready)
            assert child != pid()
            print("TLS, auth, child recovery OK", flush=True)
            with launch("worker", worker):
                eventually(
                    lambda: call("/ops/status", operator)["nodes"][0]["telemetry"].get(
                        "ready"
                    ),
                    attempts=360,
                )
                call("/ops/nodes/gpua?paused=true", operator, "POST")
                t = call(
                    "/v1/tasks",
                    method="POST",
                    files={
                        "image": (
                            "sample.png",
                            Path(
                                E.get("QA_SAMPLE", "../hydual/samples/demo.png")
                            ).read_bytes(),
                        )
                    },
                    code=202,
                )
                path = t["status_url"]
                asset = "/v1/assets/" + t["asset_id"]
                call(path, two, code=404)
                call(asset, two, code=404)
                time.sleep(2)
                assert call(path)["state"] == "queued"
                call("/ops/nodes/gpua?paused=false", operator, "POST")
                eventually(lambda: call(path)["state"] == "completed")
                item = call(
                    asset, method="PATCH", json={"name": "演练", "tags": ["桌椅"]}
                )
                assert item["tags"] == ["桌椅"]
                assert call("/v1/assets?q=演练")["items"][0]["id"] == t["asset_id"]
                assert (
                    requests.get(
                        item["versions"][0]["urls"]["model"], timeout=15
                    ).content[:4]
                    == b"glTF"
                )
                call(asset, two, "DELETE", 404)
                call(asset, one, "DELETE", 202)

                def clean():
                    with d.psycopg.connect(api["DATABASE_URL"]) as c:
                        return (
                            c.execute(
                                "SELECT count(*) FROM objects WHERE removed IS NULL"
                            ).fetchone()[0]
                            == 0
                        )

                eventually(clean)
                print(
                    "HTTPS worker, tenant isolation, pause, edit, public model and cleanup OK"
                )
finally:
    with d.db() as c:
        if not d.one(c, "SELECT to_regclass(%s) as t", schema + ".objects")[
            "t"
        ] or not d.one(c, "SELECT 1 FROM " + schema + ".objects WHERE removed IS NULL"):
            c.execute("DROP SCHEMA " + schema + " CASCADE")
        else:
            print("retained for recovery", schema)
