"""Authenticated discovery over an immutable catalog and live tenant-owned versions."""

import json
import os
import re
from typing import Literal
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests
from fastapi import APIRouter, Depends, File, Form, Header, Query, UploadFile
from fastapi.responses import JSONResponse, Response

from . import db as d
from .geometry import Mode
from .images import inspect_image
from .semantic import CATALOG, PREFIX, VERSION, Encoder, digest, normalize
from .storage import origin

ALIASES = {
    "办公椅": (
        "办公椅子",
        "电脑椅",
        "办公室椅子",
        "办公室椅",
        "转椅",
        "officechair",
        "chairoffice",
    ),
    "水壶": ("电热水壶", "电水壶", "热水壶", "烧水壶", "茶壶", "kettle"),
    "椅子": ("椅", "chair"),
    "办公桌": ("写字台", "写字桌", "书桌", "desk"),
    "杯子": ("马克杯", "咖啡杯", "水杯", "mug"),
    "冰箱": ("电冰箱", "refrigerator"),
    "沙发": ("sofa", "couch"),
    "电脑显示器": ("电脑屏幕", "computermonitor"),
    "键盘": ("电脑键盘", "keyboard"),
    "台灯": ("床头灯", "lamptable"),
    "叉车": ("forklift",),
    "灭火器": ("fireextinguisher",),
    "鼠标": ("computermouse",),
    "垃圾桶": ("垃圾箱", "trashcan"),
    "急救箱": ("医药箱", "firstaidkit"),
}
SYNONYMS = {word: key for key, words in ALIASES.items() for word in (key, *words)}
NOISE = re.compile(
    r"^(?:请|帮我|给我|我想要|我需要|我要|找一下|找一找|找|搜索|来|一个|一把|一张|一台|一只|一套|一件|一辆|一款|一盏|一瓶|一支)+|(?:的模型|模型|道具|白模|吧)$"
)


def clean(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def term(query):
    text = clean(query)
    return NOISE.sub("", text) or text


def lexical(query, row):
    if not query:
        return None
    name = clean(row["name"])
    ident = clean(row["id"])
    if query == ident:
        return (1.0, "id")
    if query == name:
        return (0.99, "name")
    tags = [clean(t) for t in row["tags"]]
    if query in tags:
        return (0.97, "tag")
    for color in ("黑色", "白色", "绿色", "红色", "蓝色"):
        if (
            query.startswith(color)
            and query != color
            and (color in tags or color in name)
        ):
            if lexical(query[len(color) :].removeprefix("的"), row):
                return (0.965, "attribute")
    syn = SYNONYMS.get(query)
    if syn:
        words = (syn, *ALIASES[syn])
        if any(t == syn or SYNONYMS.get(t) == syn for t in [name, *tags]):
            return (0.96, "alias")
        if any(len(w) > 1 and (w in ident or w in name) for w in words):
            return (0.94, "alias")
    if any(query in field for field in (name, ident, *tags)):
        return (0.91, "keyword")
    return None


def limit_image(upload):
    data = upload.file.read(int(os.environ["MAX_UPLOAD_BYTES"]) + 1)
    if len(data) > int(os.environ["MAX_UPLOAD_BYTES"]):
        raise d.Problem(413, "image_size")
    try:
        return data, inspect_image(data)[0]
    except Exception:
        raise d.Problem(422, "invalid_image") from None


def public(row, base):
    files = {key: base + row[key] for key in ("model", "thumbnail")}
    parts = [{**p, "model": base + p["model"]} for p in row["parts"]]
    return dict(
        source="library",
        id=row["id"],
        name=row["title_zh"],
        category=row["category"],
        category_zh=row["category_zh"],
        tags=row["keywords_zh"],
        urls=files,
        stage_import=row["stage_import"],
        parts=parts,
        triangles=row["triangles"],
        size_m=row["size_m"],
        bytes=row["bytes"],
        sha256=row["sha256"],
        license="CC BY 4.0",
        notice=base + "NOTICE.txt",
    )


class Library:
    def __init__(self, root, base):
        path = root / "catalog.json"
        if digest(path) != CATALOG:
            raise ValueError("wrong catalog revision")
        catalog = json.loads(path.read_bytes())
        if catalog["keyPrefix"] != PREFIX:
            raise ValueError("invalid prefix")
        self.rows = [public(r, base + "/" + PREFIX) for r in catalog["items"]]
        self.by_id = {r["id"]: r for r in self.rows}
        self.hashes = {r["thumbnail_sha256"]: r["id"] for r in catalog["items"]}
        with np.load(root / "library.npz", allow_pickle=False) as data:
            if str(data["catalog"]) != CATALOG or str(data["encoder"]) != VERSION:
                raise ValueError("rebuild index")
            self.vectors = normalize(data["vectors"])
        if self.vectors.shape != (len(self.rows), 512):
            raise ValueError("wrong number of vectors")
        self.encoder = Encoder(root)
        counts = Counter((r["category"], r["category_zh"]) for r in self.rows)
        self.categories = [
            dict(id=k, name=v, count=n) for (k, v), n in sorted(counts.items())
        ]


@lru_cache(maxsize=1)
def library():
    root = Path(os.getenv("SEARCH_ROOT") or "var/search")
    if not (root / "library.npz").exists():
        if os.getenv("SEARCH_ROOT"):
            raise RuntimeError("SEARCH_ROOT has no prepared index")
        return None
    base = (
        os.getenv("LIBRARY_ORIGIN")
        or os.getenv("TOS_CDN_HOST")
        or os.environ["TOS_BUCKET"] + "." + os.environ["TOS_ENDPOINT"]
    )
    return Library(root, origin(base))


def require():
    lib = library()
    if lib is None:
        raise d.Problem(503, "library_not_ready")
    return lib


def save_vector(c, version, vector):
    c.execute(
        """INSERT INTO asset_search(version,encoder,embedding) VALUES(%s,%s,%s)
    ON CONFLICT(version) DO UPDATE SET encoder=excluded.encoder,embedding=excluded.embedding""",
        (version, VERSION, vector.tolist()),
    )


def private_rows(tenant, store, vector):
    with d.db() as c:
        use_pg = (
            vector is not None
            and d.one(c, "SELECT to_regtype('vector') IS NOT NULL AS ok")["ok"]
        )
        expr = (
            "1-(s.embedding::vector <=> %s::vector) AS similarity"
            if use_pg
            else "s.embedding"
            if vector is not None
            else "NULL AS embedding"
        )
        args = [json.dumps(vector.tolist())] if use_pg else []
        rows = c.execute(
            """SELECT a.id,a.name,a.tags,a.digest,v.id AS version,v.mode,v.manifest->'files' AS files,"""
            + expr
            + """
            FROM assets a JOIN versions v ON v.id=a.preferred AND v.asset=a.id
            LEFT JOIN asset_search s ON s.version=v.id AND s.encoder=%s
            WHERE a.tenant=%s AND a.deleted IS NULL""",
            args + [VERSION, tenant],
        ).fetchall()
    for r in rows:
        score = r.get("similarity")
        if vector is not None and r.get("embedding") is not None:
            score = float(np.dot(vector, np.array(r["embedding"], dtype=np.float32)))
        urls = {
            k: store.url(v["key"])
            for k, v in r["files"].items()
            if k in ("model", "thumbnail")
        }
        yield (
            dict(
                source="tenant",
                id=r["id"],
                name=r["name"],
                tags=r["tags"],
                version_id=r["version"],
                mode=r["mode"],
                urls=urls,
            ),
            score,
            r["digest"],
        )


def rank(
    tenant, store, q="", data=None, im=None, scope="all", category="", browse=False
):
    lib = library() if scope == "tenant" else require()
    if im is not None and not lib:
        raise d.Problem(503, "library_not_ready")
    text = term(q)
    if not text and im is None and not browse:
        raise d.Problem(422, "query_required")
    hashed = d.digest(data) if data else None
    vector = None
    if im is not None:
        vector = lib.encoder.image(im)
    elif lib and text and not browse:
        vector = lib.encoder.text(q.strip())
    hits = []

    def consider(row, similarity, exact):
        match = lexical(text, row)
        sim = float(similarity) if similarity is not None else -1.0
        if exact:
            score, reason = 1.0, "image_digest"
        elif browse and not text:
            score, reason = 0.0, "catalog"
        elif im is not None:
            if sim < 0.65:
                return
            score, reason = sim, "image" if not match else "image_keyword"
        elif match:
            score, reason = match
        elif not browse and len(text) > 1 and sim >= 0.405:
            score, reason = min(0.85, sim), "semantic"
        else:
            return
        hits.append((score, sim, row | dict(score=round(score, 6), match=reason)))

    if scope != "library":
        for row, sim, source in private_rows(tenant, store, vector):
            consider(row, sim, hashed is not None and source == hashed)
    if scope != "tenant":
        scores = (
            np.einsum("ij,j->i", lib.vectors, vector) if vector is not None else None
        )
        for i, row in enumerate(lib.rows):
            if category and row["category"] != category:
                continue
            consider(
                row,
                scores[i] if scores is not None else None,
                hashed is not None and lib.hashes.get(hashed) == row["id"],
            )
    hits.sort(key=lambda t: (-t[0], t[2]["source"] != "tenant", -t[1], t[2]["id"]))
    # Keep literal matches free of semantic noise. A CLIP cosine is not a probability.
    if im is not None:
        if hits:
            hits = [h for h in hits if h[0] >= hits[0][0] - 0.12][:50]
    elif hits and hits[0][2]["match"] == "semantic":
        hits = [h for h in hits if h[0] >= hits[0][0] - 0.025][:12]
    else:
        hits = [h for h in hits if h[2]["match"] != "semantic"]
    return [h[2] for h in hits]


def page(rows, offset, limit):
    return {
        "total": len(rows),
        "next": offset + limit if offset + limit < len(rows) else None,
        "items": rows[offset : offset + limit],
    }


def choose(hits, q):
    for item in hits:
        if item.get("stage_import") == "parts":
            continue
        if item["match"] in ("id", "image_digest", "name", "tag", "alias", "attribute"):
            return item
        if (
            item["match"] in ("image", "image_keyword")
            and item["score"] >= 0.95
            and (not q.strip() or item["match"] == "image_keyword")
        ):
            return item
    return None


def router(client, store, create):
    r = APIRouter(prefix="/v1", tags=["Discovery"])

    @r.get("/library/categories")
    def categories(tenant=Depends(client)):
        lib = require()
        return dict(total=len(lib.rows), items=lib.categories)

    @r.get("/library")
    def browse(
        q: str = Query("", max_length=120),
        category: str = Query("", max_length=80),
        offset: int = Query(0, ge=0),
        limit: int = Query(30, ge=1, le=100),
        tenant=Depends(client),
    ):
        rows = rank(tenant, None, q, scope="library", category=category, browse=True)
        return page(rows, offset, limit)

    @r.get("/library/{key}")
    def detail(key: str, tenant=Depends(client)):
        item = require().by_id.get(key)
        if not item:
            raise d.Problem(404, "not_found")
        return item

    @r.get("/library/{key}/model.glb")
    def download(key: str, part: int = Query(0, ge=0, le=2), tenant=Depends(client)):
        item = detail(key, tenant)
        if part > len(item["parts"]):
            raise d.Problem(404, "not_found")
        file = item["parts"][part - 1] if part else item
        url = file["model"] if part else item["urls"]["model"]
        with requests.get(
            url, stream=True, allow_redirects=False, timeout=(5, 40)
        ) as res:
            if res.status_code != 200:
                raise d.Problem(503, "library_unavailable")
            body = res.raw.read(file["bytes"] + 1)
        if len(body) != file["bytes"] or d.digest(body) != file["sha256"]:
            raise d.Problem(503, "object_corrupt")
        return Response(body, media_type="model/gltf-binary")

    @r.get("/search")
    def search(
        q: str = Query(..., min_length=1, max_length=120),
        scope: Literal["all", "tenant", "library"] = "all",
        offset: int = Query(0, ge=0),
        limit: int = Query(20, ge=1, le=100),
        tenant=Depends(client),
    ):
        return page(rank(tenant, store(), q, scope=scope), offset, limit)

    @r.post("/search/image")
    def similar(
        image: UploadFile = File(...),
        scope: Literal["all", "tenant", "library"] = Form("all"),
        limit: int = Form(12, ge=1, le=50),
        tenant=Depends(client),
    ):
        data, im = limit_image(image)
        return page(rank(tenant, store(), data=data, im=im, scope=scope), 0, limit)

    @r.post("/resolve")
    def resolve(
        q: str = Form("", max_length=120),
        image: UploadFile | None = File(None),
        generate_if_missing: bool = Form(False),
        mode: Mode = Form("quick"),
        height_m: float = Form(1, ge=0.01, le=100),
        seed: int = Form(42, ge=0, lt=2**31),
        name: str = Form("", max_length=100),
        tenant=Depends(client),
        idempotency_key: str = Header("", max_length=128),
    ):
        data, im = limit_image(image) if image else (None, None)
        hits = rank(tenant, store(), q, data, im)
        best = choose(hits, q)
        if best:
            return dict(action="matched", item=best, candidates=hits[:5])
        if not generate_if_missing:
            return dict(
                action="candidates" if hits else "not_found",
                item=None,
                candidates=hits[:5],
            )
        if image is None:
            raise d.Problem(422, "image_required")
        image.file.seek(0)
        result = create(
            image,
            mode,
            height_m,
            seed,
            name.strip() or q.strip()[:100] or "道具",
            tenant,
            idempotency_key,
        )
        return JSONResponse(
            dict(action="task", task=json.loads(result.body)),
            status_code=result.status_code,
        )

    return r
