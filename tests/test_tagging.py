"""Integration tests use a private PostgreSQL schema and in-memory previews."""

import base64
import io
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient
from PIL import Image

from asset_service import api, db as d, tagger, tagging, principals
from asset_service.storage import location


LABELS = dict(
    name="电热水壶",
    category="厨具",
    aliases=["烧水壶", "电水壶", "电水壶"],
    appearance=["弧形提手"],
    functions=["烧开水"],
    scenes=["茶水间"],
    industries=["餐饮"],
    interactions=["倒水"],
    related_objects=["茶杯"],
    exclude=["咖啡机"],
)
AUTH = {"Authorization": "Bearer " + "t" * 32}


@pytest.fixture
def env(monkeypatch):
    schema = "labels_" + d.uid()
    with d.db() as c:
        c.execute("CREATE SCHEMA " + schema)
    try:
        with monkeypatch.context() as m:
            m.setenv(
                "DATABASE_URL",
                d.E["DATABASE_URL"] + "?options=-csearch_path%3D" + schema,
            )
            m.setenv("REDIS_PREFIX", "asset3d:" + schema + ":")
            m.setenv("TAGGER_TOKEN", "t" * 32)
            m.setenv(
                "CLIENTS_JSON",
                json.dumps(
                    {"main": {"tokens": ["a" * 32]}, "other": {"tokens": ["b" * 32]}}
                ),
            )
            m.setenv("WORKER_TOKEN", "w" * 32)
            m.setenv("WORKER_ID", "gpu")
            m.setenv("MAX_UPLOAD_BYTES", "10485760")
            m.setattr(api.discovery, "library", lambda: None)
            m.setattr(api, "inspect_glb", lambda data, h: (None, {"faces": 500}))
            m.setattr(api, "previews", lambda mesh: (b"thumb", b"views"))
            d.migrate()

            class Store:
                data = {}

                def put(self, key, body):
                    self.data[key] = body
                    return {"key": key, "sha256": d.digest(body)}

                def get(self, key):
                    return self.data[key]

                def url(self, key):
                    return "https://example.org/" + key

            store = Store()
            m.setattr(api, "store", lambda: store)
            http = TestClient(api.app, headers={"Authorization": "Bearer " + "a" * 32})
            yield http, store
            http.close()
    finally:
        with d.db() as c:
            c.execute("DROP SCHEMA " + schema + " CASCADE")


def publish(asset=None, mode="quick"):
    t = d.submit(
        "main",
        d.uid(),
        {"mode": mode, "height_m": 1},
        "hash",
        None if asset else lambda _: "original",
        asset=asset,
    )[0]
    lease = d.claim(mode, "gpu")["lease"]
    api.publish(
        t["id"], UploadFile(io.BytesIO(b"glb")), UploadFile(io.BytesIO(b"fg")), lease
    )
    return t["asset"], lease


def test_ignore_preview_color_and_generic_actions():
    labels = tagging.Labels.model_validate(
        LABELS
        | dict(
            appearance=["白色", "灰白色外壳", "几何造型", "弧形提手"],
            interactions=["使用", "放置", "倒水"],
        )
    )
    assert labels.appearance == ["弧形提手"]
    assert labels.interactions == ["倒水"]
    assert not {"白色", "放置", "茶杯", "咖啡机"}.intersection(labels.keywords())


def test_automatic_name_matches_synonyms_when_model_omits_aliases():
    search = api.discovery
    labels = tagging.Labels.model_validate(LABELS | dict(aliases=[], functions=[]))
    row = dict(id="abcd", name="道具", tags=[], auto_tags=labels.keywords())
    for q in ["烧水壶", "电水壶", "给我找一只能烧开水的壶", "kettle"]:
        text = search.term(q)
        assert search.match_text(text, search.infer(text), row) == (0.88, "auto_tag")
    for q in ["水杯", "不是水壶", "咖啡机"]:
        assert not search.match_text(q, search.infer(q), row)


def test_publish_and_tag_tenant_isolation(env):
    c, store = env
    a, v = publish()
    url = "/v1/assets/" + a
    assert c.get(url).json()["tagging"]["state"] == "queued"
    assert c.get("/v1/queue").json()["tagging"]["queued"] == 1
    assert (
        c.get("/v1/queue", headers={"Authorization": "Bearer " + "b" * 32}).json()[
            "tagging"
        ]["queued"]
        == 0
    )
    assert c.post("/internal/tagging/jobs/claim").status_code == 401
    assert (
        c.post(
            "/internal/tagging/jobs/claim",
            headers={"Authorization": "Bearer " + "w" * 32},
        ).status_code
        == 401
    )
    assert c.get(url, headers=AUTH).status_code == 401
    job = c.post("/internal/tagging/jobs/claim", headers=AUTH, json={}).json()["job"]
    assert set(job) == {"version", "lease", "thumbnail", "views"}
    assert base64.b64decode(job["views"]) == b"views"
    assert c.post(url + "/tagging").json()["state"] == "running"
    c.patch(url, json=dict(name="道具十三", tags=["手填"]))
    payload = dict(version=v, lease=job["lease"], labels=LABELS)
    assert (
        c.post(
            "/internal/tagging/jobs/complete",
            headers=AUTH,
            json=payload | {"labels": LABELS | {"name": "x" * 33}},
        ).status_code
        == 422
    )
    assert (
        c.post(
            "/internal/tagging/jobs/complete", headers=AUTH, json=payload
        ).status_code
        == 200
    )
    assert (
        c.post(
            "/internal/tagging/jobs/complete", headers=AUTH, json=payload
        ).status_code
        == 409
    )
    item = c.get(url).json()
    assert item["tags"] == ["手填"] and item["name"] == "道具十三"
    assert item["tagging"]["state"] == "completed"
    assert c.get("/v1/queue").json()["tagging"]["completed"] == 1
    assert c.post(url + "/tagging").json()["state"] == "completed"
    other = {"Authorization": "Bearer " + "b" * 32}
    for q in ["电热水壶", "烧水壶", "茶水间", "倒水", "手填"]:
        res = c.get("/v1/search", params=dict(q=q, scope="tenant")).json()
        assert res["items"][0]["id"] == a
        assert c.get("/v1/assets", params=dict(q=q)).json()["items"][0]["id"] == a
        assert not c.get(
            "/v1/search", params=dict(q=q, scope="tenant"), headers=other
        ).json()["items"]
    for q in ["咖啡机", "茶杯"]:
        assert (
            c.get("/v1/search", params=dict(q=q, scope="tenant")).json()["total"] == 0
        )
    assert c.get(url + "/tagging", headers=other).status_code == 404
    assert c.post(url + "/tagging", headers=other).status_code == 404
    hits = api.discovery.rank("main", store, "烧水壶", scope="tenant")
    assert (
        hits[0]["match"] == "auto_tag" and api.discovery.choose(hits, "烧水壶") is None
    )
    assert c.delete(url).status_code == 202
    assert c.get(url + "/tagging").status_code == 404
    with d.db() as db:
        assert not d.one(db, "SELECT 1 FROM asset_tagging")


def test_claim_race_recovery_retry_and_delete(env):
    c, _ = env
    a, v = publish()
    with ThreadPoolExecutor(5) as pool:
        jobs = list(filter(None, pool.map(lambda _: tagging.claim(), range(5))))
    assert len(jobs) == 1
    old = jobs[0]["lease"]
    with d.db() as db:
        db.execute("UPDATE asset_tagging SET expires=now()-interval '1 second'")
    job = tagging.claim()
    assert job["lease"] != old
    with pytest.raises(d.Problem):
        tagging.finish(v, old, tagging.Labels(**LABELS))
    tagging.finish(v, job["lease"])
    assert not tagging.claim()
    with d.db() as db:
        db.execute("UPDATE asset_tagging SET due=now()")
    third = tagging.claim()
    assert (
        c.post(
            "/internal/tagging/jobs/fail",
            headers=AUTH,
            json={"version": v, "lease": third["lease"]},
        ).status_code
        == 200
    )
    url = f"/v1/assets/{a}/tagging"
    assert c.get(url).json()["state"] == "failed"
    assert c.post(url).json()["state"] == "queued"
    last = tagging.claim()
    c.delete("/v1/assets/" + a)
    with pytest.raises(d.Problem):
        tagging.finish(v, last["lease"], tagging.Labels(**LABELS))


def test_upgrade_supersedes_old_lease(env):
    c, _ = env
    a, old = publish()
    job = tagging.claim()
    _, hd = publish(a, "hd")
    assert tag_state(c, a)["version"] == hd
    with pytest.raises(d.Problem):
        tagging.finish(old, job["lease"], tagging.Labels(**LABELS))
    current = tagging.claim()
    assert current["version"] == hd
    tagging.finish(hd, current["lease"], tagging.Labels(**LABELS))
    publish(a, "fine")
    assert tag_state(c, a)["version"] == hd
    assert not tagging.claim()


def tag_state(c, a):
    return c.get("/v1/assets/" + a + "/tagging").json()


def test_disabled_and_old_asset_backfill(env, monkeypatch):
    c, store = env
    monkeypatch.delenv("TAGGER_TOKEN")
    a, v = publish()
    assert tag_state(c, a)["state"] == "disabled" and not tagging.claim()
    assert c.post(f"/v1/assets/{a}/tagging").status_code == 503
    monkeypatch.setenv("TAGGER_TOKEN", "t" * 32)
    assert c.post(f"/v1/assets/{a}/tagging").status_code == 202
    store.data[location("main", a, v, "views.webp")] = b"changed"
    assert (
        c.post("/internal/tagging/jobs/claim", headers=AUTH, json={}).status_code == 503
    )
    assert tag_state(c, a)["error"] == "preview"
    monkeypatch.setenv("TAGGER_TOKEN", "w" * 32)
    with pytest.raises(ValueError):
        principals.validate()


def test_worker_format_and_protocol():
    assert tagger.endpoint("http://127.0.0.1:7100").endswith("/internal/tagging/jobs/")
    with pytest.raises(ValueError):
        tagger.endpoint("http://example.org")
    images = {}
    for k, size in [("thumbnail", (448, 448)), ("views", (1280, 320))]:
        body = io.BytesIO()
        Image.new("RGB", size).save(body, "WEBP")
        images[k] = base64.b64encode(body.getvalue())
    assert len(tagger.inputs(images)) == 2
    assert tagger.decode("```json\n" + json.dumps(LABELS) + "\n```") == LABELS

    class Predictor:
        def predict(self, job):
            return LABELS

        def release(self):
            pass

    calls = []

    def post(route, data):
        calls.append((route, data))
        return {"job": {"version": "v", "lease": "l"}}

    assert tagger.run_once(post, Predictor())
    assert calls[-1] == ("complete", dict(version="v", lease="l", labels=LABELS))


def test_fp8_gate_and_repair(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("TAGGER_PRECISION", "fp8")
    monkeypatch.setenv("TAGGER_DEVICE", "cpu")
    with pytest.raises(ValueError):
        tagger.model_name()
    monkeypatch.setenv("TAGGER_DEVICE", "cuda")
    assert tagger.model_name().endswith("-FP8")
    device = tagger.Vision.__new__(tagger.Vision)
    device.torch = SimpleNamespace(
        cuda=SimpleNamespace(mem_get_info=lambda: (mib * 1024**2, 0))
    )
    device.device = "cuda"
    device.fp8 = True
    device.model = None
    for mib, accepted in [(8703, False), (8704, True)]:
        assert device.ready() is accepted
    device.model = object()
    for mib, accepted in [(2047, False), (2048, True)]:
        assert device.ready() is accepted
    data = LABELS | dict(category=["厨具"], aliases="水壶", scenes=None, name="水,}壶")
    repaired = tagger.decode(json.dumps(data)[:-1] + ",}")
    assert repaired == LABELS | dict(
        category="厨具", aliases=["水壶"], scenes=[], name="水,}壶"
    )
    with pytest.raises(ValueError):
        tagger.decode('{"name": "incomplete')
    with pytest.raises(ValueError):
        tagging.Labels.model_validate(
            tagger.decode(json.dumps(LABELS | dict(name=["a", "b"])))
        )


def test_correction_and_retag_preserve_human_work(env):
    c, store = env
    key, v = publish()
    url = "/v1/assets/" + key + "/tagging"
    job = tagging.claim()
    tagging.finish(
        v,
        job["lease"],
        tagging.Labels.model_validate(LABELS),
        model="Qwen3-VL-4B-Instruct-FP8/v2",
    )
    assert c.get(url).json()["model"].endswith("-FP8/v2")
    batch = "/v1/tagging/batch"
    other = {"Authorization": "Bearer " + "b" * 32}
    data = dict(asset_ids=[key, key], force=True)
    assert c.post(batch, json=data, headers=other).status_code == 404
    assert c.post(batch, json=dict(asset_ids=[key] * 51)).status_code == 422
    assert (
        c.post(batch, json=dict(asset_ids=[key, "f" * 32], force=True)).status_code
        == 404
    )
    assert c.get(url).json()["state"] == "completed"
    assert c.post(batch, json=data).json()["items"] == {key: "queued"}
    assert c.get("/v1/assets?q=烧水壶").json()["items"]
    old = tagging.claim()
    assert c.post(url + "?force=true").json()["state"] == "running"
    assert api.discovery.rank("main", store, "电水壶", scope="tenant")
    patch = dict(version=v, labels=LABELS | dict(name="保温杯", aliases=["保温水杯"]))
    assert c.put(url, json=patch, headers=other).status_code == 404
    assert c.put(url, json=patch | dict(version=d.uid())).status_code == 409
    assert c.put(url, json=patch).json()["model"] == "manual/v1"
    assert c.post(batch, json=data).json()["items"] == {key: "completed"}
    assert not tagging.claim()
    with pytest.raises(d.Problem):
        tagging.finish(v, old["lease"], tagging.Labels.model_validate(LABELS))
    assert not c.get("/v1/assets?q=电热水壶").json()["items"]
    assert c.get("/v1/assets?q=保温水杯").json()["items"][0]["id"] == key


def test_optional_reference_and_description(env, monkeypatch):
    c, store = env
    monkeypatch.setenv("MAX_IMAGE_PIXELS", "16000000")
    monkeypatch.setenv("QUICK_MODEL", "quick")
    img = io.BytesIO()
    Image.new("RGB", (120, 75), "orange").save(img, "PNG")
    response = c.post(
        "/v1/tasks",
        data={"name": "烧水壶", "description": "弯曲的长嘴"},
        files={"image": ("photo.png", img.getvalue())},
    )
    assert response.status_code == 202, response.text[:200]
    key = response.json()["asset_id"]
    url = "/v1/assets/" + key
    assert c.get(url).json()["description"] == "弯曲的长嘴"
    assert (
        c.patch(url, json=dict(name="新名称", tags=[])).json()["description"]
        == "弯曲的长嘴"
    )
    lease = d.claim("quick", "gpu", full_mesh=True)["lease"]
    api.publish(
        response.json()["task_id"],
        UploadFile(io.BytesIO(b"glb")),
        UploadFile(io.BytesIO(b"fg")),
        lease,
    )
    row = tagging.claim()
    monkeypatch.delenv("TAGGER_USE_SOURCE", raising=False)
    assert "reference" not in tagging.previews(row, store)
    monkeypatch.setenv("TAGGER_USE_SOURCE", "1")
    job = tagging.previews(row, store)
    im = Image.open(io.BytesIO(base64.b64decode(job["reference"])))
    assert im.size == (448, 448) and im.format == "WEBP"
    assert not {"original", "digest", "tenant", "asset"}.intersection(job)
    assert "长嘴" in tagger.prompt_for(job) and "图三" in tagger.prompt_for(job)
    assert "reference" not in tagging.previews(row | dict(digest="bad"), store)
    assert "reference" not in tagging.previews(
        row | dict(original=location("other", key, "source", "original.png")), store
    )
    hits = c.get("/v1/search?q=长嘴&scope=tenant").json()["items"]
    assert hits[0]["match"] == "description" and not api.discovery.choose(hits, "长嘴")
    assert "_fingerprint" not in hits[0]


def test_tagger_monitor_and_misses(env, monkeypatch):
    c, _ = env
    monkeypatch.setenv("OPS_TOKEN", "o" * 32)
    path = "/internal/tagging/jobs/heartbeat"
    body = dict(
        id=d.uid(),
        state="waiting",
        free_mib=1200,
        device="cuda",
        model="Qwen3-VL-4B-Instruct-FP8/v2",
    )
    assert c.post(path, json=body).status_code == 401
    assert c.post(path, json=body, headers=AUTH).json() == {"backlog": False}
    assert c.get("/v1/search?q=隐私搜索词&scope=tenant").json()["total"] == 0
    assert c.get("/ops/status").status_code == 401
    report = c.get(
        "/ops/status", headers={"Authorization": "Bearer " + "o" * 32}
    ).json()
    assert report["taggers"][0]["telemetry"]["state"] == "waiting"
    assert report["discovery_today"] == [dict(channel="text", outcome="miss", n=1)]
    with d.db() as db:
        assert "隐私搜索词" not in str(
            db.execute("SELECT * FROM discovery_daily").fetchall()
        )


def test_retry_publication_after_storage_error(env, monkeypatch):
    _, store = env
    task = d.submit(
        "main",
        d.uid(),
        {"mode": "quick", "height_m": 1},
        "sample",
        lambda _: "original",
    )[0]
    lease = d.claim("quick", "gpu")["lease"]

    def send():
        api.publish(
            task["id"],
            UploadFile(io.BytesIO(b"glb")),
            UploadFile(io.BytesIO(b"fg")),
            lease,
        )

    with monkeypatch.context() as m:
        put = store.put

        def fail_metadata(key, data):
            if key.endswith("metadata.json"):
                raise TimeoutError
            return put(key, data)

        m.setattr(store, "put", fail_metadata)
        with pytest.raises(TimeoutError):
            send()
    with d.db() as db:
        assert not d.one(db, "SELECT 1 FROM versions")
        assert not d.one(db, "SELECT 1 FROM asset_tagging")
    send()
    with d.db() as db:
        assert d.one(db, "SELECT count(*) AS n FROM versions")["n"] == 1
        assert d.one(db, "SELECT count(*) AS n FROM asset_tagging")["n"] == 1


@pytest.mark.parametrize("code", ["oom", "invalid_output", "inference"])
def test_runtime_failure_releases_and_retries(env, code):
    c, _ = env
    key, _ = publish()
    released = []

    class OutOfMemoryError(RuntimeError):
        pass

    class Broken:
        def predict(self, job):
            raise {
                "oom": OutOfMemoryError(),
                "invalid_output": ValueError(),
                "inference": RuntimeError(),
            }[code]

        def release(self):
            released.append(True)

    def post(route, payload):
        res = c.post("/internal/tagging/jobs/" + route, headers=AUTH, json=payload)
        assert res.status_code == 200
        return res.json()

    with pytest.raises((OutOfMemoryError, RuntimeError, ValueError)):
        tagger.run_once(post, Broken())
    state = tag_state(c, key)
    assert released == [True] and state["state"] == "queued" and state["error"] == code
    assert not tagging.claim()


def test_backlog_heartbeat_and_expired_worker(env, monkeypatch):
    c, _ = env
    monkeypatch.setenv("OPS_TOKEN", "o" * 32)
    d.submit(
        "main",
        d.uid(),
        {"mode": "quick", "height_m": 1},
        "delayed",
        lambda _: "original",
    )
    with d.db() as db:
        db.execute("UPDATE tasks SET due=now()-interval '1 minute'")
    res = c.post(
        "/internal/tagging/jobs/heartbeat",
        headers=AUTH,
        json=dict(
            id=d.uid(),
            model="Qwen3-VL-4B-Instruct-FP8/v2",
            free_mib=2750,
            state="loaded",
            device="cuda",
        ),
    )
    assert res.json()["backlog"] is True
    with d.db() as db:
        db.execute("UPDATE tagger_status SET seen=now()-interval '3 minutes'")
    report = c.get(
        "/ops/status", headers={"Authorization": "Bearer " + "o" * 32}
    ).json()
    assert not report["taggers"][0]["online"]


def test_cleanup_drains_only_due_objects(env, monkeypatch):
    _, store = env
    monkeypatch.setattr(store, "remove", lambda key: store.data.pop(key), raising=False)
    with d.db() as db:
        for i in range(api.GC_BATCH + 2):
            key = location("main", d.uid(), d.uid(), "thumbnail.webp")
            store.put(key, b"test")
            db.execute(
                "INSERT INTO objects(key,asset,gc_after) VALUES(%s,%s,now()+make_interval(hours=>%s))",
                (key, d.uid(), 1 if i == api.GC_BATCH + 1 else -1),
            )
    assert api.gc() == api.GC_BATCH
    assert api.gc() == 1
    assert api.gc() == 0
    assert list(store.data) == [key]
