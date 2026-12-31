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
            [
                E["QA_TAGGER_PYTHON"] if role == "tagger" else sys.executable,
                "deploy/production.py",
                role,
            ],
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
            or k
            in (
                "DATABASE_URL",
                "REDIS_URL",
                "PATH",
                "LANG",
                "SEARCH_ROOT",
                "LIBRARY_ORIGIN",
            )
        }
        root = E.get("HY3D_ENGINE_ROOT")
        full = bool(root and not (Path(root) / "engine.py").is_file())
        api.update(
            GEOMETRY_PROFILE="full" if full else "legacy",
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
        if E.get("QA_TAGGER") == "1":
            api["TAGGER_TOKEN"] = d.uid()
            api["TAGGER_USE_SOURCE"] = E.get("TAGGER_USE_SOURCE", "0")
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

        mixed = E.get("QA_MIXED") == "1"
        if mixed:
            assert (
                full
                and E.get("TAGGER_PRECISION") == "fp8"
                and E.get("QA_TAGGER") == "1"
            )
            base = "https://127.0.0.1:17110"
            api.update(
                API_PORT="17110",
                CLIENTS_JSON=json.dumps(
                    {
                        "soak" + d.uid()[:10]: {
                            "tokens": [one],
                            "queue": 24,
                            "daily": 300,
                        },
                        "green": {"tokens": [two]},
                    }
                ),
                NODES_JSON=json.dumps(
                    {"gpua": {"tokens": [node], "quick": 2, "fine": 1}}
                ),
            )
            worker.update(QUICK_CONCURRENCY="2", WORKER_API_URL=base)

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
            assert [m["mode"] for m in call("/v1/models")] == (
                ["quick", "fine", "hd"] if full else ["quick", "fine"]
            )
            assert call("/provider")["name"] == "演练环境"
            call("/licenses/2.1")
            call("/ops/status", one, code=401)
            call("/v1/tasks", node, code=401)
            assert call("/v1/tasks", two)["items"] == []

            if E.get("SEARCH_ROOT"):
                categories = call("/v1/library/categories")
                assert categories["total"] == 2595 and len(categories["items"]) == 192
                call("/v1/search?q=chair", node, code=401)
                found = call("/v1/search", params={"q": "帮我找一把办公椅"})
                assert "chair_office" in found["items"][0]["id"]
                kettle = call("/v1/library/kitchenware_kettle_a01")
                model = requests.get(
                    base + "/v1/library/" + kettle["id"] + "/model.glb",
                    headers={"Authorization": "Bearer " + one},
                    verify=str(cert),
                    timeout=60,
                )
                assert d.digest(model.content) == kettle["sha256"]
                assert (
                    call("/v1/resolve", method="POST", data={"q": "找一只烧水壶"})[
                        "action"
                    ]
                    == "matched"
                )
                assert call("/v1/tasks")["items"] == []
                print(
                    "public search, resolve without tasks, proxy checksum OK",
                    flush=True,
                )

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
                if mixed:
                    import mixed_soak

                    tag_env = dict(
                        PATH=E["PATH"],
                        LANG="C.UTF-8",
                        TAGGER_TOKEN=api["TAGGER_TOKEN"],
                        TAGGER_API_URL=base,
                        TAGGER_DEVICE=E["TAGGER_DEVICE"],
                        TAGGER_PRECISION=E["TAGGER_PRECISION"],
                        TAGGER_ROOT=E["TAGGER_ROOT"],
                        TAGGER_IDLE_SECONDS="180",
                        REQUESTS_CA_BUNDLE=str(cert),
                    )
                    with launch("tagger", tag_env):
                        mixed_soak.run(call, api, one, two, eventually)
                    sys.exit(0)
                call("/ops/nodes/gpua?paused=true", operator, "POST")
                resolve = bool(E.get("SEARCH_ROOT"))
                t = call(
                    "/v1/resolve" if resolve else "/v1/tasks",
                    data={"generate_if_missing": "true", "q": "演练专用参考图"}
                    if resolve
                    else {},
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
                if resolve:
                    assert t["action"] == "task"
                    t = t["task"]
                path = t["status_url"]
                asset = "/v1/assets/" + t["asset_id"]
                call(path, two, code=404)
                call(asset, two, code=404)
                time.sleep(2)
                assert call(path)["state"] == "queued"
                call("/ops/nodes/gpua?paused=false", operator, "POST")

                def completed(url):
                    task = call(url)
                    assert task["state"] not in ("failed", "cancelled"), (
                        task["mode"],
                        task["error"],
                    )
                    return task["state"] == "completed"

                eventually(lambda: completed(path), attempts=240)
                if full:

                    def verify_version(mode, version):
                        from asset_service.images import inspect_glb

                        m = version["manifest"]
                        assert m["config"]["faces"] is None
                        assert (
                            m["config"]["resolution"]
                            == {"quick": 128, "fine": 256, "hd": 384}[mode]
                        )
                        assert version["mode"] == mode
                        model = version["urls"]["model"]
                        assert "/3d-assets/" in model
                        resp = requests.get(model, timeout=80)
                        resp.raise_for_status()
                        assert d.digest(resp.content) == m["files"]["model"]["sha256"]
                        auth_file = requests.get(
                            base + asset + "/versions/" + version["id"] + "/model.glb",
                            headers={"Authorization": "Bearer " + one},
                            verify=str(cert),
                            timeout=90,
                        )
                        assert auth_file.content == resp.content
                        mesh, meta = inspect_glb(resp.content, m["config"]["height_m"])
                        assert len(mesh.faces) > 8400 and meta == m["quality"]
                        for kind in ("thumbnail", "views", "metadata"):
                            body = requests.get(
                                version["urls"][kind], timeout=30
                            ).content
                            assert d.digest(body) == m["files"][kind]["sha256"]
                            if kind == "metadata":
                                assert json.loads(body)["quality"] == meta
                            else:
                                assert body[8:12] == b"WEBP"
                        print("verified", mode, len(resp.content), meta, flush=True)

                    verify_version("quick", call(asset)["versions"][0])
                    for mode in ["hd", "fine"]:
                        url = asset + "/refine" + ("?mode=hd" if mode == "hd" else "")
                        submitted = call(url, method="POST", code=202)
                        assert submitted["asset_id"] == t["asset_id"]
                        eventually(
                            lambda: completed(submitted["status_url"]), attempts=360
                        )
                        v = call(asset)["versions"][0]
                        verify_version(mode, v)
                        assert call(url, method="POST")["reused"]
                        if mode == "hd":
                            preferred = v["id"]
                    assert call(asset)["preferred"] == preferred
                    assert len(call(asset)["versions"]) == 3
                    assert call("/v1/tasks?mode=hd")["items"][0]["mode"] == "hd"
                item = call(
                    asset, method="PATCH", json={"name": "演练", "tags": ["桌椅"]}
                )
                assert item["tags"] == ["桌椅"]
                assert call("/v1/assets?q=演练")["items"][0]["id"] == t["asset_id"]
                assert (
                    requests.get(
                        item["versions"][0]["urls"]["model"], timeout=60
                    ).content[:4]
                    == b"glTF"
                )
                if resolve:
                    hits = call("/v1/search", params={"scope": "tenant", "q": "桌椅"})
                    assert hits["items"][0]["id"] == t["asset_id"]
                    assert (
                        call(
                            "/v1/search", two, params={"scope": "tenant", "q": "桌椅"}
                        )["total"]
                        == 0
                    )
                    original = Path(E["QA_SAMPLE"]).read_bytes()
                    assert (
                        call(
                            "/v1/resolve",
                            method="POST",
                            files={"image": ("q.png", original)},
                        )["item"]["id"]
                        == t["asset_id"]
                    )
                    thumbnail = requests.get(
                        item["versions"][0]["urls"]["thumbnail"], timeout=30
                    ).content
                    by_image = call(
                        "/v1/search/image",
                        method="POST",
                        files={"image": ("q.webp", thumbnail)},
                        data={"scope": "tenant"},
                    )
                    assert by_image["items"][0]["id"] == t["asset_id"]
                    assert (
                        call(
                            "/v1/search/image",
                            two,
                            "POST",
                            files={"image": ("q.webp", thumbnail)},
                            data={"scope": "tenant"},
                        )["total"]
                        == 0
                    )
                    print(
                        "private label, source reuse, vector lookup, isolation OK",
                        flush=True,
                    )
                expected_hit = None
                if E.get("QA_TAGGER") == "1":
                    tagging_url = asset + "/tagging"
                    state = call(tagging_url)
                    assert (
                        state["state"] == "queued"
                        and state["version"] == item["preferred"]
                    )
                    call(tagging_url, two, code=404)
                    call("/internal/tagging/jobs/claim", node, "POST", 401, json={})
                    tagenv = dict(
                        PATH=E["PATH"],
                        LANG="C.UTF-8",
                        OMP_NUM_THREADS="8",
                        PYTHONPATH=str(Path("src").resolve()),
                        TAGGER_TOKEN=api["TAGGER_TOKEN"],
                        TAGGER_API_URL=base,
                        TAGGER_DEVICE=E.get("TAGGER_DEVICE", "cpu"),
                        TAGGER_PRECISION=E.get("TAGGER_PRECISION", "bf16"),
                        REQUESTS_CA_BUNDLE=str(cert),
                        TAGGER_ROOT=E.get("TAGGER_ROOT") or "var/tagger/models",
                    )
                    subprocess.run(
                        [
                            E.get("QA_TAGGER_PYTHON") or "var/tagger/venv/bin/python",
                            "-m",
                            "asset_service.tagger",
                            "--once",
                        ],
                        env=tagenv,
                        check=True,
                        timeout=540,
                    )
                    done = call(tagging_url)
                    assert (
                        done["state"] == "completed"
                        and done["version"] == item["preferred"]
                    )
                    assert call(asset)["tags"] == ["桌椅"]
                    if E.get("TAGGER_PRECISION") == "fp8":
                        assert done["model"] == "Qwen3-VL-4B-Instruct-FP8/v2"
                    assert done["reference_used"] == (
                        api.get("TAGGER_USE_SOURCE") == "1"
                    )
                    print(
                        "verified",
                        done["model"],
                        "reference",
                        done["reference_used"],
                        flush=True,
                    )
                    label = done["labels"]["name"]
                    assert (
                        call("/v1/assets", params={"q": label})["items"][0]["id"]
                        == t["asset_id"]
                    )
                    params = {"scope": "tenant", "q": label}
                    matched = call("/v1/search", params=params)["items"][0]
                    assert (
                        label in matched["auto_tags"] and matched["id"] == t["asset_id"]
                    )
                    assert not call("/v1/search", two, params=params)["items"]
                    if E.get("QA_EXPECT_TAG"):
                        params["q"] = E["QA_EXPECT_TAG"]
                        expected_hit = any(
                            r["id"] == t["asset_id"] and r["match"] == "auto_tag"
                            for r in call("/v1/search", params=params)["items"]
                        )
                    batch = {"asset_ids": [t["asset_id"]], "force": True}
                    call("/v1/tagging/batch", two, "POST", 404, json=batch)
                    call("/v1/tagging/batch", one, "POST", 202, json=batch)
                    assert call(tagging_url)["state"] == "queued"
                    assert call("/v1/search", params={"scope": "tenant", "q": label})[
                        "items"
                    ]
                    fix = {
                        "version": done["version"],
                        "labels": done["labels"] | {"aliases": ["专用校正词"]},
                    }
                    call(tagging_url, two, "PUT", 404, json=fix)
                    assert (
                        call(tagging_url, one, "PUT", json=fix)["model"] == "manual/v1"
                    )
                    assert (
                        call("/v1/tagging/batch", one, "POST", 202, json=batch)[
                            "items"
                        ][t["asset_id"]]
                        == "completed"
                    )
                    assert call(
                        "/v1/search", params={"scope": "tenant", "q": "专用校正词"}
                    )["items"]
                    print(
                        "asynchronous tagger, preferred version, searchable labels and isolation OK",
                        flush=True,
                    )
                call(asset, two, "DELETE", 404)
                call(asset, one, "DELETE", 202)

                if resolve:
                    assert (
                        call("/v1/search", params={"scope": "tenant", "q": "桌椅"})[
                            "total"
                        ]
                        == 0
                    )
                    with d.psycopg.connect(api["DATABASE_URL"]) as c:
                        assert (
                            c.execute("SELECT count(*) FROM asset_search").fetchone()[0]
                            == 0
                        )

                if E.get("QA_TAGGER") == "1":
                    with d.psycopg.connect(api["DATABASE_URL"]) as c:
                        assert (
                            c.execute("SELECT count(*) FROM asset_tagging").fetchone()[
                                0
                            ]
                            == 0
                        )

                def clean():
                    with d.psycopg.connect(api["DATABASE_URL"]) as c:
                        return (
                            c.execute(
                                "SELECT count(*) FROM objects WHERE removed IS NULL"
                            ).fetchone()[0]
                            == 0
                        )

                eventually(clean)
                if expected_hit is not None:
                    assert expected_hit, "expected query did not match automatic labels"
                    print("expected query matched via automatic labels", flush=True)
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
