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
