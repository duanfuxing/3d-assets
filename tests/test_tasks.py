from concurrent.futures import ThreadPoolExecutor

import pytest

import asset_service.db as d
from asset_service.storage import checked, location


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    schema = "qa_" + d.uid()
    with d.db() as c:
        c.execute("CREATE SCHEMA " + schema)
    with monkeypatch.context() as m:
        m.setenv(
            "DATABASE_URL", d.E["DATABASE_URL"] + "?options=-csearch_path%3D" + schema
        )
        m.setenv("REDIS_PREFIX", "asset3d:" + schema + ":")
        d.migrate()
        yield
    with d.db() as c:
        c.execute("DROP SCHEMA " + schema + " CASCADE")


def new(k="key", h="1"):
    return d.submit("main", k, {"mode": "quick"}, h, lambda _: "original")[0]["id"]


def test_repeated():
    with ThreadPoolExecutor(12) as pool:
        ids = list(pool.map(lambda _: new(), range(100)))
    assert len(set(ids)) == 1
    assert new("different") == ids[0]
    with pytest.raises(d.Problem) as ex:
        new("key", "changed")
    assert ex.value.status == 409
    with d.db() as c:
        assert d.one(c, "select count(*) n from outbox")["n"] == 1
        with pytest.raises(d.Problem):
            d.owned(c, "tasks", "other", ids[0])


def test_lease(monkeypatch):
    key = new()
    d.sweep()
    k = d.channel("quick")
    assert d.queue().lpop(k).decode() == key
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(lambda n: d.claim("quick", n), ["n1", "n2"])
    assert bool(a) != bool(b)
    old = (a or b)["lease"]
    d.pulse(key, old, "generating", "job-id")
    with d.db() as c:
        c.execute("UPDATE tasks SET expires=now()-interval '1 second'")
    d.sweep()
    with pytest.raises(d.Problem):
        d.pulse(key, old)
    with d.db() as c:
        c.execute("UPDATE tasks SET due=now()")
    monkeypatch.setenv("REDIS_URL", "redis://127.0.0.1:1")
    d.sweep()
    current = d.claim("quick", "n1" if a else "n2")
    assert current["upstream"] == "job-id" and current["lease"] != old
    assert d.cancel("main", key) == "cancel_requested"
    assert d.pulse(key, current["lease"])["cancel"]
    with d.db() as c:
        d.close_attempt(c, d.leased(c, key, current["lease"]), "cancelled")
    assert d.cancel("main", key) == "cancelled"


def test_limits():
    ids = [new(str(i), str(i)) for i in range(4)]
    d.cancel("main", ids[0])
    assert d.claim("quick", "x")["id"] == ids[1]
    assert d.claim("quick", "x")["id"] == ids[2]
    assert d.claim("quick", "x") is None
    assert d.claim("quick", "y")["id"] == ids[3]


def test_failed():
    key = new()
    for i in range(3):
        t = d.claim("quick", "n")
        with d.db() as c:
            d.close_attempt(c, d.leased(c, key, t["lease"]), "exception")
            c.execute("update tasks set due=now()")
    assert d.claim("quick", "n") is None
    with d.db() as c:
        assert d.owned(c, "tasks", "main", key)["state"] == "failed"


def test_keys():
    key = location("main", d.uid(), d.uid(), "model.glb")
    for x in (
        "",
        key.replace("3d-assets", "other"),
        key.replace("main", ".."),
        key.replace("main", "%2e%2e"),
        key + "/../x",
        key + "?cb",
        "/" + key,
        key.replace("/", "\\"),
        key.replace("main", "main/evil"),
    ):
        with pytest.raises(ValueError):
            checked(x)


def test_busy_timeout_capacity(monkeypatch):
    monkeypatch.setenv("TASK_QUEUE_LIMIT", "1")
    key = new()
    assert key == new("duplicate")
    with pytest.raises(d.Problem) as ex:
        new("two", "2")
    assert ex.value.status == 429
    t = d.claim("quick", "gpu")
    with d.db() as c:
        d.close_attempt(c, d.leased(c, key, t["lease"]), "busy", busy=True)
        assert d.owned(c, "tasks", "main", key)["failures"] == 0
        c.execute("UPDATE tasks SET due=now()")
    d.claim("quick", "gpu")
    with d.db() as c:
        c.execute("UPDATE tasks SET started=now()-interval '1 hour'")
    d.sweep()
    with d.db() as c:
        assert d.owned(c, "tasks", "main", key)["failures"] == 1


def test_redis_recovery(monkeypatch):
    key = new()
    with monkeypatch.context() as m:
        m.setenv("REDIS_URL", "redis://127.0.0.1:1")
        d.sweep()
    with d.db() as c:
        assert d.one(c, "select sent_at from outbox")["sent_at"] is None
    d.sweep()
    assert d.queue().lpop(d.channel("quick")).decode() == key
    monkeypatch.setenv("REDIS_PREFIX", "asset3d:" + d.uid() + ":")
    with d.db() as c:
        c.execute("UPDATE outbox SET sent_at=now()-interval '1 minute'")
    d.sweep()
    assert d.queue().lpop(d.channel("quick")).decode() == key


def test_config(monkeypatch):
    from asset_service.storage import Store

    monkeypatch.setenv("STORAGE_BACKEND", "tos")
    monkeypatch.setenv("TOS_PREFIX", "3d-assets/")
    monkeypatch.delenv("TOS_BUCKET", raising=False)
    with pytest.raises(ValueError, match="missing TOS_BUCKET"):
        Store()
    monkeypatch.setenv("TOS_PREFIX", "other/")
    with pytest.raises(ValueError, match="TOS_PREFIX"):
        Store()


@pytest.mark.parametrize("failure", ["interrupted", "cancel"])
def test_partial_upload(monkeypatch, failure):
    import io

    from fastapi import UploadFile

    from asset_service import api

    monkeypatch.setenv("WORKER_ID", "gpu")
    monkeypatch.setattr(api.discovery, "library", lambda: None)
    monkeypatch.setattr(api, "previews", lambda mesh: (b"a", b"b"))
    monkeypatch.setattr(api, "inspect_glb", lambda data, h: (None, {"faces": 8000}))
    test = d.submit(
        "main", "one", {"mode": "quick", "height_m": 1}, "hash", lambda _: "original"
    )[0]
    writes = {}

    class FakeStore:
        def put(self, key, data):
            if key.endswith("metadata.json"):
                if failure == "cancel":
                    d.cancel("main", test["id"])
                elif not any(x.endswith("metadata.json") for x in writes):
                    writes[key] = data
                    raise IOError("injected")
            writes[key] = data
            return {"key": key}

        def remove(self, key):
            writes.pop(key, None)

    monkeypatch.setattr(api, "store", lambda: FakeStore())

    def publish():
        t = d.claim("quick", "gpu")
        return api.publish(
            test["id"],
            UploadFile(io.BytesIO(b"model")),
            UploadFile(io.BytesIO(b"fg")),
            t["lease"],
        )

    if failure == "cancel":
        assert publish()["state"] == "cancelled"
    else:
        with pytest.raises(IOError):
            publish()
    with d.db() as c:
        assert not d.one(c, "SELECT 1 FROM versions")
        assert not d.one(c, "SELECT 1 FROM objects WHERE gc_after IS NULL")
        t = d.owned(c, "tasks", "main", test["id"])
        if failure != "cancel":
            d.close_attempt(c, t, "storage")
            c.execute("UPDATE tasks SET due=now()")
    if failure != "cancel":
        publish()
        with d.db() as c:
            assert d.one(c, "SELECT count(*) n FROM versions")["n"] == 1
    with d.db() as c:
        c.execute("UPDATE objects SET gc_after=now() WHERE gc_after IS NOT NULL")
    api.gc()
    assert len(writes) == (0 if failure == "cancel" else 5)


def test_encrypted_sources(monkeypatch):
    import types

    from cryptography.exceptions import InvalidTag
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    from asset_service.storage import Store

    s = Store.__new__(Store)
    s.cipher = AESGCM(AESGCM.generate_key(bit_length=256))
    s.bucket = "qa"
    objects = {}

    class Stub:
        def put_object(self, bucket, key, content, **opts):
            objects[key] = content

        def get_object(self, bucket, key):
            return types.SimpleNamespace(read=lambda: objects[key])

        def head_object(self, bucket, key):
            return types.SimpleNamespace(content_length=len(objects[key]))

    s.client = Stub()
    obj = location("main", d.uid(), "source", "original.png")
    body = b"test image"
    s.put(obj, body)
    assert s.get(obj) == body and body not in objects[obj]
    other = location("main", d.uid(), "source", "original.png")
    objects[other] = objects[obj]
    with pytest.raises(InvalidTag):
        s.get(other)
    public = location("main", d.uid(), d.uid(), "model.glb")
    s.put(public, body)
    assert objects[public] == body
    s.base = s.cdn = "https://example.org"
    artifact = location("source", d.uid(), d.uid(), "model.glb")
    original = location("source", d.uid(), "source", "original.png")
    s.put(artifact, body)
    s.put(original, body)
    assert objects[artifact] == body and s.url(artifact).endswith(artifact)
    assert objects[original] != body and s.get(original) == body
    with pytest.raises(ValueError):
        s.url(original)


def test_node_acl_and_fairness(monkeypatch):
    import json

    from asset_service import principals as acl

    monkeypatch.setenv(
        "NODES_JSON",
        json.dumps({k: dict(tokens=[d.uid()], quick=1) for k in ["n1", "n2"]}),
    )
    keys = [new(str(i), str(i)) for i in range(3)]
    second = d.submit("blue", "one", {"mode": "quick"}, "1", lambda _: "original")[0]
    t = d.claim("quick", "n1")
    assert t["id"] == keys[0]
    assert not d.claim("quick", "n1") and not d.claim("quick", "bad")
    assert d.claim("quick", "n2")["id"] == second["id"]
    marker = acl.node_context.set("n2")
    try:
        with pytest.raises(d.Problem):
            d.pulse(t["id"], t["lease"])
    finally:
        acl.node_context.reset(marker)
    d.pulse(t["id"], t["lease"], "generating", "known")
    with d.db() as c:
        c.execute("UPDATE tasks SET expires=now()-interval '1 second'")
    d.sweep()
    with d.db() as c:
        c.execute("UPDATE tasks SET due=now() WHERE id=%s", (keys[0],))
        c.execute("UPDATE workers SET paused=true WHERE id='n1'")
    assert d.claim("quick", "n1") is None
    with d.db() as c:
        c.execute(
            "UPDATE tasks SET due=now()+interval '1 hour' WHERE id<>%s", (keys[0],)
        )
    next_attempt = d.claim("quick", "n2")
    assert next_attempt["id"] == keys[0] and next_attempt["upstream"] is None


def test_submit_unknown():
    key = new()
    t = d.claim("quick", "n1")
    d.pulse(key, t["lease"], "generating", submitting=True)
    with d.db() as c:
        c.execute("UPDATE tasks SET expires=now()-interval '1 second'")
    d.sweep()
    with d.db() as c:
        job = d.owned(c, "tasks", "main", key)
        assert job["state"] == "failed" and job["error"] == "submission_unknown"


def test_hooks_and_quota(monkeypatch):
    import hashlib
    import hmac
    import json

    import requests

    from asset_service import api
    from asset_service import operations as ops
    from asset_service import principals as acl

    secret = d.uid()
    token = d.uid()
    monkeypatch.setenv(
        "CLIENTS_JSON",
        json.dumps(
            {
                "main": dict(
                    tokens=[token, d.uid()],
                    daily=1,
                    per_minute=1,
                    webhook="https://example.invalid/hook",
                    secret=secret,
                )
            }
        ),
    )
    monkeypatch.setenv("WORKER_TOKEN", d.uid())
    acl.validate()
    assert api.client("Bearer " + token) == "main"
    with pytest.raises(d.Problem):
        api.worker("Bearer " + token)
    api.admit("main")
    with pytest.raises(d.Problem):
        api.admit("main")
    key = new()
    d.cancel("main", key)
    with pytest.raises(d.Problem):
        new("next", "2")
    calls = []

    def fake(self, url, data, headers, **kwargs):
        assert not kwargs["allow_redirects"]
        assert (
            headers["X-Signature"]
            == "sha256="
            + hmac.new(
                secret.encode(),
                headers["X-Timestamp"].encode() + b"." + data,
                hashlib.sha256,
            ).hexdigest()
        )
        assert json.loads(data)["state"] == "cancelled"
        calls.append(headers["X-Event-ID"])
        if len(calls) == 1:
            raise requests.Timeout()
        return type("Response", (), {"status_code": 204, "close": lambda self: None})()

    monkeypatch.setattr(requests.Session, "post", fake)
    ops.deliver()
    with d.db() as c:
        assert d.one(c, "select error from deliveries")["error"] == "Timeout"
        c.execute("UPDATE deliveries SET due=now()")
    assert ops.deliver() and not ops.deliver()
    assert len(calls) == 2 and calls[0] == calls[1]


def test_upgrade_mode_constraint_and_history():
    old = new()
    with d.db() as c:
        c.execute("ALTER TABLE tasks DROP CONSTRAINT tasks_geometry_mode")
        c.execute(
            "ALTER TABLE tasks ADD CONSTRAINT tasks_mode_check CHECK(mode IN ('quick','fine'))"
        )
    d.migrate()
    d.migrate()
    with d.db() as c:
        assert d.owned(c, "tasks", "main", old)["mode"] == "quick"
    t = d.submit("main", "hd", {"mode": "hd"}, "1", lambda _: "original")[0]
    assert t["mode"] == "hd"


def test_shared_lane_capability_and_fair_claim(monkeypatch):
    from asset_service.geometry import FULL_PIPELINE

    monkeypatch.setenv("FINE_CONCURRENCY", "1")

    def add(mode):
        return d.submit(
            "main",
            mode,
            {"mode": mode, "pipeline": FULL_PIPELINE},
            "same",
            lambda _: "original",
        )[0]

    hd, fine = add("hd"), add("fine")
    assert d.channel("hd") == d.channel("fine") != d.channel("quick")
    assert d.claim("fine", "node", full_mesh=False) is None
    t = d.claim("fine", "node")
    assert t["id"] == hd["id"]
    assert d.claim("fine", "node") is None and d.claim("hd", "node") is None
    assert d.claim("fine", "other")["id"] == fine["id"]


def test_pipeline_cache_separation():
    from asset_service.geometry import FULL_PIPELINE, LEGACY_PIPELINE

    def add(pipeline):
        return d.submit(
            "main",
            "",
            {"mode": "fine", "pipeline": pipeline},
            "same",
            lambda _: "original",
        )

    old, _ = add(LEGACY_PIPELINE)
    full, reused = add(FULL_PIPELINE)
    assert not reused and old["id"] != full["id"]
    assert add(FULL_PIPELINE)[1]
    assert d.claim("fine", "compat", full_mesh=False)["id"] == old["id"]
