"""Authenticated discovery over an immutable catalog and live tenant-owned versions."""

import json
import logging
import os
import re
from typing import Literal
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import requests
from PIL import Image
from fastapi import APIRouter, Depends, File, Form, Header, Query, UploadFile
from fastapi.responses import JSONResponse, Response

from . import db as d
from .geometry import Mode
from .public_labels import load_labels, structured
from .images import inspect_image
from .semantic import CATALOG, PREFIX, VERSION, Encoder, digest, normalize
from .semantic import profile, thumbnail_profiles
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
    "灭火器支架": ("灭火器架", "fireextinguisherstand"),
    "菜刀": ("厨房刀", "厨刀", "kitchenwareknife"),
    "头盔": ("防护头盔", "ppehelmet"),
    "鼠标": ("computermouse",),
    "垃圾桶": ("垃圾箱", "trashcan"),
    "急救箱": ("医药箱", "firstaidkit"),
    "矿泉水瓶": ("瓶装水", "矿泉水", "纯净水", "bottledwater"),
    "安全帽": ("工地安全帽", "hardhat"),
    "烤面包机": ("吐司机", "多士炉", "toaster"),
    "洗碗机": ("dishwasher",),
    "打印机": ("办公打印机", "computerprinteroffice"),
    "传送带": ("输送带", "conveyorbelt"),
    "轮椅": ("wheelchair",),
    "手推车": ("推货车", "handtruck", "trolley"),
    "餐盘": ("餐托盘", "dishwareplastictray"),
    "货运托盘": ("货物托盘", "仓库托盘", "palletblock"),
    "消毒器械托盘": ("医疗托盘", "消毒托盘", "traysterilization"),
    "手推搬运车": ("手动搬运车", "handtruckconvertible"),
    "粉彩笔": ("粉蜡笔", "stationarypastel"),
    "剪刀": ("utensilsscissors",),
    "清洁推车": ("保洁车", "trolleycleaning"),
    "餐车": ("送餐车", "trolleycatering"),
    "钢笔": ("stationerypenmetal",),
    "吸顶灯": ("天花板灯", "lampceiling"),
    "洗手池": ("洗手盆", "洗脸池"),
    "听诊器": ("stethoscope",),
    "体温计": ("温度计", "thermometer"),
    "绷带": ("医用绷带", "bandage"),
    "订书机": ("订书器", "stapler"),
    "收银机": ("pos机", "computerterminalpos"),
    "条码扫描器": ("扫码枪", "条码枪", "computerscannerbarcode"),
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
        # Avoid confusing "chair" with "wheelchair" or "desk" with "desktop".
        tokens = "_" + row["id"].casefold() + "_"
        if any(
            len(w) > 1
            and (
                (w in ident if w not in {"chair", "desk"} else f"_{w}_" in tokens)
                or w in name
            )
            for w in words
        ):
            return (0.94, "alias")
    if any(query in field for field in (name, ident, *tags)):
        return (0.91, "keyword")
    return None


# Inferred uses are candidates only. Never discard qualifiers and claim an exact hit.
USES = (
    ("角磨机", r"^(?:手持式?)?(?:研磨机|角向磨光机|手砂轮)$"),
    ("水壶", r"(?:烧|煮)(?:热|开)?水|把水(?:烧|煮)开"),
    (
        "办公椅",
        r"(?:会议|办公|电脑|游戏|电竞|工位).*(?:椅|座位)|(?:椅|座位).*(?:会议|办公|游戏)",
    ),
    ("办公桌", r"(?:办公|写字|学习|电脑).*(?:桌|台子)"),
    ("台灯", r"(?:床头|书桌|看书|阅读|桌面).*灯"),
    ("灭火器支架", r"灭火器.*架"),
    ("灭火器", r"(?:灭火|扑灭.*火|扑救.*火)"),
    ("菜刀", r"切(?:菜|肉|水果).*刀"),
    ("安全帽", r"(?:工地|施工|保护头部|防砸).*帽"),
    ("烤面包机", r"烤(?:吐司|面包)"),
    ("冰箱", r"(?:冷藏|冷冻|保鲜).*(?:家电|机器|食物|柜|箱)"),
    ("传送带", r"(?:流水线|输送).*(?:物料|货物|设备|带)"),
    ("轮椅", r"(?:病人|患者|行动不便).*(?:移动|椅子|座椅)"),
    ("杯子", r"(?:喝水|喝茶|喝咖啡).*杯"),
    ("打印机", r"打印.*(?:文件|纸张|文档)"),
    ("手推车", r"(?:搬运|运送).*货物.*车"),
    ("垃圾桶", r"(?:扔|收集|放).*垃圾"),
)
NOUNS = sorted((s for s in SYNONYMS if len(s) >= 2), key=len, reverse=True)


def infer(text):
    if not text or text in SYNONYMS or re.search("不要|不含|排除|不是|除了", text):
        return None
    for target, pattern in USES:
        if re.search(pattern, text):
            return target
    for word in NOUNS:
        if text.endswith(word):
            return SYNONYMS[word]
    return None


@lru_cache(maxsize=32768)
def normalized_label(value):
    return clean(value)


def match_text(text, inferred, row):
    direct = lexical(text, row)
    if direct:
        return direct
    if inferred:
        hint = lexical(inferred, row)
        if hint and hint[1] != "keyword":
            return (0.89, "intent")
    if len(text) > 1 and row.get("description") and text in clean(row["description"]):
        return (0.865, "description")
    if text and row.get("auto_tags"):
        # Generated labels can surface suggestions but never authorize reuse.
        if labels := row.get("auto_labels"):
            words = [normalized_label(word) for word in row["auto_tags"]]
            names = [
                normalized_label(w)
                for w in (labels["name"], *labels["aliases"])
                if normalized_label(w) in words
            ]
            if text in names:
                return (0.90, "auto_tag")
            concept = inferred or SYNONYMS.get(text)
            if concept and any(SYNONYMS.get(w, w) == concept for w in names):
                return (0.88, "auto_tag")
            if len(text) > 1 and any(text in w for w in names):
                return (0.875, "auto_tag")
            # A dining table as a setting does not make a fork a table.
            if text.endswith(
                (
                    "桌",
                    "椅",
                    "柜",
                    "床",
                    "架",
                    "壶",
                    "锅",
                    "灯",
                    "杯",
                    "刀",
                    "箱",
                    "台",
                    "车",
                )
            ):
                return None
            if text in words:
                return (0.87, "auto_tag")
            if len(text) > 1 and any(text in w for w in words):
                return (0.86, "auto_tag")
            return None
        words = [clean(word) for word in row["auto_tags"]]
        if text in words:
            return (0.90, "auto_tag")
        concept = inferred or SYNONYMS.get(text)
        if concept and any(SYNONYMS.get(w, w) == concept for w in words):
            return (0.88, "auto_tag")
        if len(text) > 1 and any(text in w for w in words):
            return (0.86, "auto_tag")
    return None


def limit_image(upload):
    data = upload.file.read(int(os.environ["MAX_UPLOAD_BYTES"]) + 1)
    if len(data) > int(os.environ["MAX_UPLOAD_BYTES"]):
        raise d.Problem(413, "image_size")
    try:
        return data, inspect_image(data)[0]
    except Exception:
        raise d.Problem(422, "invalid_image") from None


CATEGORY_HINTS = {
    "pallet": "货运托盘",
    "tray": "消毒器械托盘",
    "handTruck": "手推搬运车",
    "trolley": "餐饮、清洁及医疗推车",
    "stationary": "粉彩笔",
    "stationery": "书写及办公文具",
    "tool": "手工及电动工具",
    "tools": "消防工具",
    "utensil": "餐厨用具",
    "utensils": "剪刀",
}


def public(row, base):
    files = {key: base + row[key] for key in ("model", "thumbnail")}
    parts = [{**p, "model": base + p["model"]} for p in row["parts"]]
    return dict(
        source="library",
        id=row["id"],
        name=row["title_zh"],
        category=row["category"],
        category_zh=row["category_zh"],
        category_hint=CATEGORY_HINTS.get(row["category"]),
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
        labels = load_labels([r["id"] for r in self.rows])
        for row in self.rows:
            # This catalog mistranslates surgical headlamps as automotive lamps.
            if row["id"] == "headlight_surgical_a01":
                row.update(
                    name="手术头灯", category_zh="手术头灯", tags=["手术头灯", "手术"]
                )
            terms = labels[row["id"]]
            row["auto_tags"] = [word for word in terms if word]
            row["auto_labels"] = structured(terms)
        self.hashes = {}
        for row in catalog["items"]:
            self.hashes.setdefault(row["thumbnail_sha256"], set()).add(row["id"])
        with np.load(root / "library.npz", allow_pickle=False) as data:
            if str(data["catalog"]) != CATALOG or str(data["encoder"]) != VERSION:
                raise ValueError("rebuild index")
            self.vectors = normalize(data["vectors"])
            # Old indexes have verified local thumbnails but no cached luminance maps.
            maps = (
                data["profiles"]
                if "profiles" in data
                else thumbnail_profiles(root, catalog["items"])
            )
            if maps.shape != (len(self.rows), 1024) or maps.dtype != np.uint8:
                raise ValueError("invalid thumbnail profiles")
            self.profiles = maps.astype(np.float32)
        if self.vectors.shape != (len(self.rows), 512):
            raise ValueError("wrong number of vectors")
        self.encoder = Encoder(root)
        counts = Counter((r["category"], r["category_zh"]) for r in self.rows)
        self.categories = [
            dict(id=k, name=v, count=n, hint=CATEGORY_HINTS.get(k))
            for (k, v), n in sorted(counts.items())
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
        or os.environ["TOS_BUCKET"]
        + "."
        + origin(os.environ["TOS_ENDPOINT"]).removeprefix("https://")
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


def fingerprint(im):
    # Edge directions survive resizing and recompression. Never store a source thumbnail.
    im = im.convert("RGBA")
    image = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
    luma = np.asarray(
        image.convert("L").resize((17, 17), Image.Resampling.LANCZOS), dtype=np.int16
    )
    edges = np.concatenate([np.diff(luma, axis=i).ravel() for i in (0, 1)])
    if np.count_nonzero(abs(edges) > 8) < 50:
        return None
    return np.packbits(np.concatenate([edges > 5, edges < -5])).tobytes()


def near_copy(a, b):
    if not a or not b or len(a) != len(b):
        return False
    return (int.from_bytes(a, "big") ^ int.from_bytes(b, "big")).bit_count() <= 22


def record(tenant, channel, outcome):
    # Aggregate only. A metrics outage must never prevent discovery.
    try:
        with d.db() as c:
            c.execute("SET LOCAL lock_timeout='150ms'")
            c.execute(
                """INSERT INTO discovery_daily(tenant,channel,outcome) VALUES(%s,%s,%s)
                ON CONFLICT(day,tenant,channel,outcome) DO UPDATE SET hits=discovery_daily.hits+1""",
                (tenant, channel, outcome),
            )
    except d.psycopg.Error:
        logging.getLogger("discovery").warning("statistics unavailable")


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
            """SELECT a.id,a.name,a.description,a.tags,a.digest,j.keywords,j.labels,v.id AS version,v.mode,v.manifest->'files' AS files,"""
            + ("a.fingerprint," if vector is not None else "")
            + expr
            + """
            FROM assets a JOIN versions v ON v.id=a.preferred AND v.asset=a.id
            LEFT JOIN asset_search s ON s.version=v.id AND s.encoder=%s
            LEFT JOIN asset_tagging j ON j.version=v.id AND j.labels IS NOT NULL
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
                description=r["description"],
                auto_labels=r["labels"],
                _fingerprint=r.get("fingerprint"),
                auto_tags=r["keywords"] or [],
                version_id=r["version"],
                mode=r["mode"],
                urls=urls,
            ),
            score,
            r["digest"],
        )


def copies(lib, im):
    """Return close raster matches and whether the nearest is clearly separated."""
    if getattr(lib, "profiles", None) is None:
        return {}
    query = profile(im).astype(np.float32)
    if query.std() < 3:
        return {}
    delta = lib.profiles - query
    distance = np.sqrt(np.einsum("ij,ij->i", delta, delta) / query.size)
    order = np.argsort(distance)
    result = {}
    for i in order:
        if distance[i] > 2.5:
            break
        clear = (
            i == order[0]
            and distance[i] <= 1.6
            and (len(order) == 1 or distance[order[1]] - distance[i] >= 1.0)
        )
        result[i] = (float(distance[i]), bool(clear))
    return result


STRONG = ("id", "name", "tag", "alias", "attribute")


def related_public_objects(first, second):
    # In this catalog, the first two tokens identify a product family.
    # Do not interpret private asset UUIDs as category labels.
    if first["source"] != "library" or second["source"] != "library":
        return True

    def family(row):
        stem = re.sub(r"_[a-z]+[0-9]+$", "", row["id"].casefold())
        return stem.split("_")[:2]

    return family(first) == family(second)


def rank(
    tenant, store, q="", data=None, im=None, scope="all", category="", browse=False
):
    lib = library() if scope == "tenant" else require()
    if im is not None and not lib:
        raise d.Problem(503, "library_not_ready")
    text = term(q)
    if not text and im is None and not browse:
        raise d.Problem(422, "query_required")
    inferred = infer(text)
    hashed = d.digest(data) if data else None
    vector = None
    near = {}
    if im is not None:
        vector = lib.encoder.image(im)
        if scope != "tenant" and hashed not in lib.hashes:
            near = copies(lib, im)
    elif lib and text and not browse:
        vector = lib.encoder.text(q.strip())
    hits = []

    def consider(row, similarity, exact, copy=None):
        sim = float(similarity) if similarity is not None else -1.0
        details = {}
        if im is not None:
            if not exact and not copy and sim < 0.65:
                return
            match = match_text(text, inferred, row)
            details["similarity"] = round(sim, 6)
            if text:
                details["text_match"] = match[1] if match else None
            if exact:
                score, reason = 1.0, "image_digest"
            elif copy:
                error, clear = copy
                score, reason = 0.999 - 0.01 * error, "image_copy"
                details["ambiguous"] = not clear
            else:
                # Text can reorder close semantic candidates but cannot overrule a copy.
                boost = 0.06 if match and match[1] in STRONG else 0.03 if match else 0
                score, reason = (
                    min(sim + boost, 1.06) * 0.91,
                    "image_keyword" if match else "image",
                )
        elif browse and not text:
            score, reason = 0.0, "catalog"
        elif match := match_text(text, inferred, row):
            score, reason = match
        elif not browse and len(text) > 1 and sim >= 0.425:
            score, reason = min(0.85, sim), "semantic"
        else:
            return
        hits.append(
            (score, sim, row | dict(score=round(score, 6), match=reason, **details))
        )

    if scope != "library":
        key = fingerprint(im) if im is not None else None
        for row, sim, source in private_rows(tenant, store, vector):
            same = near_copy(row.pop("_fingerprint", None), key)
            consider(
                row,
                sim,
                hashed is not None and source == hashed,
                (0.5, True) if same and sim is not None and sim >= 0.90 else None,
            )
    if scope != "tenant":
        scores = (
            np.einsum("ij,j->i", lib.vectors, vector) if vector is not None else None
        )
        identical = lib.hashes.get(hashed, ())
        for i, row in enumerate(lib.rows):
            if category and row["category"] != category:
                continue
            consider(
                row,
                scores[i] if scores is not None else None,
                row["id"] in identical,
                near.get(i),
            )
    hits.sort(key=lambda t: (-t[0], t[2]["source"] != "tenant", -t[1], t[2]["id"]))
    if im is not None and hits:
        top = hits[0][2]
        if top["match"] == "image_digest":
            top["ambiguous"] = len(hits) > 1 and hits[1][2]["match"] == "image_digest"
        elif top["match"] == "image_copy":
            # Public copies already have an absolute distance and a separation test.
            if any(
                h[2]["match"] == "image_copy"
                and (top["source"] == "tenant" or h[2]["source"] == "tenant")
                for h in hits[1:]
            ):
                top["ambiguous"] = True
        else:
            # Compare raw similarities before truncating or applying a lexical boost.
            runner = max((h[1] for h in hits[1:]), default=-1.0)
            top["ambiguous"] = hits[0][1] - runner < 0.035
        hits = [h for h in hits if h[0] >= hits[0][0] - 0.12][:50]
    elif hits and hits[0][2]["match"] == "semantic":
        # Require corroboration for weaker embeddings, especially outside the catalog.
        hits = [h for h in hits if h[0] >= hits[0][0] - 0.025][:12]
        corroborated = len(hits) >= 2 and related_public_objects(hits[0][2], hits[1][2])
        if hits[0][0] < 0.44 or (not corroborated and hits[0][0] < 0.50):
            return []
    else:
        hits = [h for h in hits if h[2]["match"] != "semantic"]
        categories = {
            h[2]["category"] for h in hits if clean(h[2].get("category_zh", "")) == text
        }
        if len(categories) > 1:
            # Present one example of each meaning before repeats of the same class.
            leading, rest = [], []
            for hit in hits:
                row = hit[2]
                if row["source"] == "library":
                    row["ambiguous"] = True
                    if row["category"] in categories:
                        categories.remove(row["category"])
                        leading.append(hit)
                        continue
                if not rest and row["source"] == "tenant":
                    leading.append(hit)
                else:
                    rest.append(hit)
            hits = leading + rest
    return [h[2] for h in hits]


def page(rows, offset, limit):
    return {
        "total": len(rows),
        "next": offset + limit if offset + limit < len(rows) else None,
        "items": rows[offset : offset + limit],
    }


def choose(hits, q):
    if not hits:
        return None
    item = hits[0]
    if item.get("ambiguous") or item.get("stage_import") == "parts":
        return None
    reason = item["match"]
    if reason in STRONG:
        return item
    if q.strip() and item.get("text_match") not in STRONG:
        return None
    if reason == "image_digest":
        return item
    if reason == "image_copy" and item["similarity"] >= 0.78:
        return item
    if reason in ("image", "image_keyword") and item["similarity"] >= 0.97:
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
        hits = rank(tenant, store(), q, scope=scope)
        if not offset:
            record(tenant, "text", "hits" if hits else "miss")
        return page(hits, offset, limit)

    @r.post("/search/image")
    def similar(
        image: UploadFile = File(...),
        q: str = Form("", max_length=120),
        scope: Literal["all", "tenant", "library"] = Form("all"),
        limit: int = Form(12, ge=1, le=50),
        tenant=Depends(client),
    ):
        data, im = limit_image(image)
        hits = rank(tenant, store(), q, data=data, im=im, scope=scope)
        record(tenant, "image", "hits" if hits else "miss")
        return page(hits, 0, limit)

    @r.post("/resolve")
    def resolve(
        q: str = Form("", max_length=120),
        image: UploadFile | None = File(None),
        generate_if_missing: bool = Form(False),
        mode: Mode = Form("quick"),
        height_m: float = Form(1, ge=0.01, le=100),
        seed: int = Form(42, ge=0, lt=2**31),
        name: str = Form("", max_length=100),
        description: str = Form("", max_length=300),
        tenant=Depends(client),
        idempotency_key: str = Header("", max_length=128),
    ):
        data, im = limit_image(image) if image else (None, None)
        hits = rank(tenant, store(), q, data, im)
        best = choose(hits, q)
        record(
            tenant, "resolve", "matched" if best else "candidates" if hits else "miss"
        )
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
            description,
        )
        return JSONResponse(
            dict(action="task", task=json.loads(result.body)),
            status_code=result.status_code,
        )

    return r
