import io
import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from asset_service import api, db as d, discovery as search
from asset_service.semantic import normalize


@pytest.fixture
def http(monkeypatch):
    def vector(i):
        v = np.zeros(512, np.float32)
        v[i] = 1
        return v

    def row(k, name, tags, parts=False):
        return dict(
            id=k,
            source="library",
            name=name,
            tags=tags,
            category=k.split("_")[0],
            stage_import="parts" if parts else "single",
            parts=[],
            urls={"model": "https://example.org/fixed.glb"},
            bytes=4,
            sha256=d.digest(b"glTF"),
        )

    rows = [
        row("chair_office_black", "椅子 · 办公", ["椅子", "办公", "黑色"]),
        row("kitchenware_kettle_a", "厨具 · 水壶", ["水壶"]),
        row("set_office", "组合场景", [], True),
    ]
    lib = SimpleNamespace(
        rows=rows,
        by_id={r["id"]: r for r in rows},
        categories=[],
        vectors=np.stack([vector(i) for i in range(3)]),
        hashes={},
        encoder=SimpleNamespace(
            image=lambda im: vector(1), text=lambda text: vector(2)
        ),
    )
    monkeypatch.setenv(
        "CLIENTS_JSON",
        json.dumps({"blue": {"tokens": ["token-a"]}, "green": {"tokens": ["token-b"]}}),
    )
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "10485760")
    api.store.cache_clear()
    monkeypatch.setattr(api, "Store", lambda: object())
    monkeypatch.setattr(search, "library", lambda: lib)
    monkeypatch.setattr(search, "private_rows", lambda tenant, *args: [])
    client = TestClient(api.app, headers={"Authorization": "Bearer token-a"})
    yield client, lib
    api.store.cache_clear()
    client.close()


def png():
    buf = io.BytesIO()
    Image.new("RGB", (100, 100), "red").save(buf, "PNG")
    return {"image": ("test.png", buf.getvalue())}


def test_search_access_and_paging(http):
    c, lib = http
    for path in [
        "library",
        "library/categories",
        "search?q=test",
        "library/chair_office_black/model.glb",
    ]:
        assert (
            c.get("/v1/" + path, headers={"Authorization": "Bearer wrong"}).status_code
            == 401
        )
    p = c.get("/v1/library?limit=1").json()
    assert p["total"] == 3 and p["next"] == 1
    assert c.get("/v1/library?offset=1").json()["items"][0]["id"] != p["items"][0]["id"]
    assert c.get("/v1/library?category=chair").json()["total"] == 1
    assert c.get("/v1/library/nothing").status_code == 404
    assert c.get("/v1/library/chair_office_black/model.glb?part=2").status_code == 404
    assert c.get("/v1/search?q=+").status_code == 422
    assert c.get("/v1/search?q=x&scope=other").status_code == 422


@pytest.mark.parametrize(
    "query",
    [
        "办公椅",
        "帮我找一把办公椅",
        "电脑椅",
        "黑色办公椅",
        "office chair",
        "chair_office_black",
    ],
)
def test_alias_resolution_and_no_generation(http, query):
    c, _ = http
    res = c.post("/v1/resolve", data={"q": query, "generate_if_missing": True})
    assert res.status_code == 200
    assert res.json()["item"]["id"] == "chair_office_black"


def test_no_automatic_semantic_or_split_match(http):
    c, _ = http
    for query in ("不在库中的物品", "set_office"):
        body = c.post("/v1/resolve", data={"q": query}).json()
        assert body["item"] is None and body["action"] == "candidates"
    assert (
        c.post("/v1/resolve", data={"q": "不存在", "generate_if_missing": True}).json()[
            "code"
        ]
        == "image_required"
    )
    assert c.post("/v1/resolve").status_code == 422


def test_search_images_and_fallback(http, monkeypatch):
    c, lib = http
    assert (
        c.post("/v1/search/image", files={"image": ("bad", b"bad")}).status_code == 422
    )
    res = c.post("/v1/search/image", files=png())
    assert res.json()["items"][0]["id"] == "kitchenware_kettle_a"
    assert c.post("/v1/resolve", files=png()).json()["action"] == "matched"
    lib.encoder.image = lambda im: np.zeros(512)
    assert c.post("/v1/resolve", files=png()).json()["action"] == "not_found"
    calls = []

    def stub(*args, **kwargs):
        calls.append((args, kwargs))
        return api.JSONResponse({"task_id": "t"}, 202)

    monkeypatch.setattr(api, "submit", stub)
    monkeypatch.setattr(api, "admit", lambda tenant: None)
    monkeypatch.setattr(api, "cfg", lambda m, h, s: {"mode": m})
    res = c.post(
        "/v1/resolve",
        files=png(),
        data={"generate_if_missing": "true", "mode": "hd"},
        headers={"Idempotency-Key": "restore"},
    )
    assert res.status_code == 202 and res.json()["task"]["task_id"] == "t"
    assert len(calls) == 1 and calls[0][0][:3] == ("blue", "restore", {"mode": "hd"})


def test_tenant_priority_and_exact_source(http, monkeypatch):
    c, _ = http

    def own(tenant, store, vector):
        if tenant == "blue":
            yield (
                dict(source="tenant", name="水壶", tags=["备用"], id="blue-only"),
                None,
                d.digest(png()["image"][1]),
            )

    monkeypatch.setattr(search, "private_rows", own)
    assert c.post("/v1/resolve", data={"q": "水壶"}).json()["item"]["id"] == "blue-only"
    assert c.post("/v1/resolve", files=png()).json()["item"]["id"] == "blue-only"
    assert (
        "blue-only"
        not in c.get(
            "/v1/search?q=水壶", headers={"Authorization": "Bearer token-b"}
        ).text
    )
    assert "blue-only" not in c.get("/v1/search?q=水壶&scope=library").text


def test_download_integrity(http, monkeypatch):
    c, _ = http
    from contextlib import nullcontext

    monkeypatch.setattr(
        search.requests,
        "get",
        lambda *a, **kw: nullcontext(
            SimpleNamespace(status_code=200, raw=io.BytesIO(b"fake"))
        ),
    )
    assert (
        c.get("/v1/library/chair_office_black/model.glb").json()["code"]
        == "object_corrupt"
    )


def test_pinned_files_and_invalid_vectors(tmp_path):
    (tmp_path / "catalog.json").write_text("{}")
    with pytest.raises(ValueError):
        search.Library(tmp_path, "https://example.org")
    with pytest.raises(ValueError):
        normalize(np.zeros(512))
