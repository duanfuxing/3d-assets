"""Check the exact public vocabulary shipped with the server."""

import hashlib
import json
import os
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from asset_service import discovery, public_labels


def test_complete_snapshot():
    bundle = json.loads(public_labels.BUNDLED.read_bytes())
    keys = list(bundle["items"])
    assert len(keys) == 2595
    items = public_labels.load_labels(keys)
    assert items["engineComponent_spark_plug_b01"][0] == "火花塞"
    assert items["powerTool_heatGun_electric_a01"][0] == "热风枪"
    assert items["misc_printerPaper_a01"][0] == "打印纸"
    assert not any("色" in term for row in items.values() for term in row)
    with pytest.raises(ValueError, match="catalog"):
        public_labels.load_labels(keys[:-1])
    with pytest.raises(ValueError, match="checksum"):
        public_labels.load_labels(keys, checksum="0" * 64)


def test_malformed_label_is_rejected(tmp_path):
    item = {
        "catalog": public_labels.CATALOG,
        "fields": public_labels.FIELDS,
        "items": {"asset": ["<script>"] + [""] * 6},
    }
    f = tmp_path / "invalid.json"
    f.write_text(json.dumps(item))
    with pytest.raises(ValueError, match="invalid label"):
        public_labels.load_labels(
            ["asset"], f, hashlib.sha256(f.read_bytes()).hexdigest()
        )


def test_automatic_name_and_scene_cannot_authorize_reuse():
    terms = ["叉子", "餐叉", "长柄", "进餐", "餐桌", "叉取", "餐饮"]
    row = dict(
        id="sample",
        name="餐具",
        tags=[],
        source="library",
        auto_tags=terms,
        auto_labels=public_labels.structured(terms),
    )
    for q in ("叉子", "餐叉", "进餐", "餐饮"):
        score, reason = discovery.match_text(q, discovery.infer(q), row)
        assert reason == "auto_tag"
        assert discovery.choose([row | dict(match=reason, score=score)], q) is None
    assert discovery.match_text("餐桌", None, row) is None
    assert discovery.match_text("餐具", None, row)[1] == "name"


def test_real_public_candidates(monkeypatch):
    root = Path(os.environ.get("SEARCH_ROOT") or "var/search")
    if not (root / "library.npz").is_file():
        pytest.skip("requires local public library index")
    lib = discovery.Library(root, "https://example.org")
    monkeypatch.setattr(discovery, "library", lambda: lib)
    assert len(lib.rows) == 2595 and len(lib.categories) == 192
    for q, expected in [
        ("车灯", "bodypart_headlight"),
        ("火花塞", "enginecomponent_spark_plug"),
        ("热风枪", "powertool_heatgun"),
    ]:
        hits = discovery.rank("", None, q, scope="library", browse=True)
        assert expected in hits[0]["id"].lower()
        assert hits[0]["match"] == "auto_tag"
        assert discovery.choose(hits, q) is None
    assert not discovery.rank("", None, "一张餐桌", scope="library", browse=True)
    monkeypatch.setattr(discovery, "private_rows", lambda *args: [])
    app = FastAPI()
    app.include_router(discovery.router(lambda: "qa", lambda: None, None))
    with TestClient(app) as client:
        hit = client.get(
            "/v1/search", params={"scope": "library", "q": "火花塞"}
        ).json()["items"][0]
        assert hit["match"] == "auto_tag" and "火花塞" in hit["auto_tags"]
        detail = client.get("/v1/library/" + hit["id"]).json()
        assert detail["auto_labels"]["name"] == "火花塞"
        assert detail["notice"].endswith("NOTICE.txt")
        response = client.post("/v1/resolve", data={"q": "火花塞"}).json()
        assert response["action"] == "candidates" and response["item"] is None
