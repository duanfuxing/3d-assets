import hmac
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, Header, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from . import db as d
from . import discovery, tagging
from .settings import api_settings
from . import operations as ops
from . import principals as acl
from .geometry import (
    FULL_PIPELINE,
    LEGACY_PIPELINE,
    MAX_FOREGROUND_BYTES,
    MAX_MODEL_BYTES,
    PRESETS,
    Mode,
    lane,
    modes_for_lane,
)
from .images import inspect_glb, inspect_image, previews
from .storage import Store, location

E = os.environ
log = logging.getLogger("asset")
logging.getLogger("tos").setLevel(logging.ERROR)


def auth(token, key):
    if (
        not token
        or not E.get(key)
        or not hmac.compare_digest(token.encode(), ("Bearer " + E[key]).encode())
    ):
        raise d.Problem(401, "unauthorized")


def client(authorization: str = Header("")):
    tenant = acl.identify(authorization, acl.clients())
    if not tenant:
        raise d.Problem(401, "unauthorized")
    return tenant


def worker(authorization: str = Header("")):
    node = acl.identify(authorization, acl.nodes())
    if not node:
        raise d.Problem(401, "unauthorized")
    return node


def operator(authorization: str = Header("")):
    auth(authorization, "OPS_TOKEN")


@lru_cache
def store():
    return Store()


def full_mesh_enabled():
    return E.get("GEOMETRY_PROFILE", "full") == "full"


def supported_modes():
    return [
        m
        for m in d.MODES
        if (m != "hd" or full_mesh_enabled())
        and any(node.get(lane(m), 0) > 0 for node in acl.nodes().values())
    ]


def cfg(mode, height, seed):
    if not 0.01 <= height <= 100 or not 0 <= seed < 2**31:
        raise d.Problem(422, "parameters")
    if mode not in supported_modes():
        raise d.Problem(422, "mode_unavailable")
    m = lane(mode).upper()
    steps, resolution = PRESETS[mode]
    full = full_mesh_enabled()
    return dict(
        mode=mode,
        height_m=height,
        seed=seed,
        model=E[m + "_MODEL"],
        steps=steps,
        resolution=resolution,
        faces=None if full else 8000,
        pipeline=FULL_PIPELINE if full else LEGACY_PIPELINE,
    )


def track(key, asset, attempt=None):
    with d.db() as c:
        c.execute(
            """INSERT INTO objects(key,asset,attempt,gc_after) VALUES(%s,%s,%s,now()+interval '24 hours')
            ON CONFLICT(key) DO NOTHING""",
            (key, asset, attempt),
        )


GC_BATCH = 16


def gc():
    removed = 0
    with d.db() as c:
        rows = c.execute(
            """SELECT key FROM objects WHERE removed IS NULL AND gc_after<now()
        ORDER BY gc_after LIMIT %s FOR UPDATE SKIP LOCKED""",
            (GC_BATCH,),
        ).fetchall()
        for v in rows:
            try:
                store().remove(v["key"])
            except Exception as exc:
                log.error("gc %s", type(exc).__name__)
                c.execute(
                    "UPDATE objects SET gc_after=now()+interval '5 minutes' WHERE key=%s",
                    (v["key"],),
                )
                continue
            c.execute("UPDATE objects SET removed=now() WHERE key=%s", (v["key"],))
            removed += 1
        c.execute("""UPDATE assets SET purged=now() WHERE deleted IS NOT NULL AND purged IS NULL
          AND NOT EXISTS(SELECT FROM objects WHERE objects.asset=assets.id AND removed IS NULL)""")
    return removed


def collect(stop):
    delay = 15
    while not stop.wait(delay):
        delay = 15
        try:
            if gc() == GC_BATCH:
                delay = 0.5
        except Exception as exc:
            log.error("object cleanup %s", type(exc).__name__)


def maintain(stop):
    while not stop.wait(0.55):
        try:
            d.sweep()
        except Exception as e:
            log.error("scheduler %s", type(e).__name__)


@asynccontextmanager
async def lifespan(app):
    acl.validate()
    api_settings()
    d.migrate()
    store()
    discovery.library()
    stop = threading.Event()
    t = threading.Thread(target=maintain, args=(stop,), daemon=True)
    t.start()
    cleaner = threading.Thread(target=collect, args=(stop,), daemon=True)
    monitor = threading.Thread(target=ops.loop, args=(stop,), daemon=True)
    monitor.start()
    cleaner.start()
    yield
    stop.set()
    t.join(3)
    cleaner.join(3)
    monitor.join(3)


app = FastAPI(
    lifespan=lifespan,
    title="3D Asset Service",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)


@app.middleware("http")
async def limits(req: Request, call_next):
    rid = d.uid()
    req.state.rid = rid
    path = req.url.path
    if path.startswith(("/internal/", "/v1/", "/ops/")) and path != "/v1/health":
        value = req.headers.get("Authorization", "")
        try:
            if path.startswith("/internal/tagging/jobs/"):
                auth(value, "TAGGER_TOKEN")
            elif path.startswith("/internal/"):
                acl.node_context.set(worker(value))
            elif path.startswith("/ops/"):
                operator(value)
            else:
                client(value)
        except d.Problem:
            return JSONResponse({"code": "unauthorized", "request_id": rid}, 401)
    if req.method in ("POST", "PUT", "PATCH"):
        size = req.headers.get("content-length", "")
        max_body = int(E["MAX_UPLOAD_BYTES"])
        if path.startswith("/internal/") and path.endswith("/result"):
            max_body = MAX_MODEL_BYTES + MAX_FOREGROUND_BYTES
        if not (size.isdigit() and len(size) < 12) or int(size) > max_body + 1048576:
            return JSONResponse({"code": "body_limit", "request_id": rid}, 413)
    try:
        r = await call_next(req)
    except Exception as ex:
        log.error("request %s %s", rid, type(ex).__name__)
        r = JSONResponse(
            {"code": "temporarily_unavailable", "retryable": True, "request_id": rid},
            503,
        )
    r.headers["X-Request-ID"] = rid
    r.headers["Cache-Control"] = "no-store"
    r.headers["X-Content-Type-Options"] = "nosniff"
    r.headers["X-Frame-Options"] = "DENY"
    r.headers["Referrer-Policy"] = "no-referrer"
    return r


@app.exception_handler(d.Problem)
async def problem(req, exc):
    return JSONResponse(
        {
            "request_id": req.state.rid,
            "code": exc.code,
            "message": exc.code,
            "retryable": exc.status in (429, 503),
        },
        exc.status,
        headers={"Retry-After": "4"} if exc.status == 429 else {},
    )


@app.exception_handler(RequestValidationError)
async def invalid(req, exc):
    return JSONResponse({"code": "invalid_input", "request_id": req.state.rid}, 422)


@app.get("/")
def home():
    return FileResponse("web/index.html")


@app.get("/viewer.js")
def viewer():
    return FileResponse(
        Path(E.get("ASSET_RUNTIME", "var/runtime-assets")) / "model-viewer.min.js",
        media_type="text/javascript",
    )


@app.get("/meshopt.js", include_in_schema=False)
def meshopt():
    root = Path(E.get("SEARCH_ROOT") or "var/search")
    if not (root / "meshopt_decoder.js").is_file():
        raise d.Problem(404, "not_found")
    return FileResponse(root / "meshopt_decoder.js", media_type="text/javascript")


@app.get("/v1/health")
def health():
    with d.db() as c:
        c.execute("SELECT 1")
    return {"ready": True}


@app.get("/v1/models")
def models(tenant=Depends(client)):
    return [cfg(m, 1.0, 42) for m in supported_modes()]


@app.get("/v1/openapi.json")
def openapi(tenant=Depends(client)):
    return app.openapi()


def view(t):
    return {
        k: t[k]
        for k in (
            "id",
            "state",
            "mode",
            "config",
            "created",
            "started",
            "changed",
            "finished",
            "error",
            "failures",
            "parent",
        )
    } | {"task_id": t["id"], "asset_id": t["asset"], "result": t["result"]}


def submit(*args, **kw):
    t, reused = d.submit(*args, **kw)
    if reused and t["state"] == "completed":
        with d.db() as c:
            v = d.one(c, "SELECT manifest FROM versions WHERE task=%s", t["id"])
        if not v:
            raise d.Problem(503, "missing_version")
        for o in v["manifest"]["files"].values():
            if d.digest(store().get(o["key"])) != o["sha256"]:
                raise d.Problem(503, "object_corrupt")
    return JSONResponse(
        {
            "task_id": t["id"],
            "asset_id": t["asset"],
            "mode": t["mode"],
            "state": t["state"],
            "reused": reused,
            "status_url": "/v1/tasks/" + t["id"],
        },
        200 if t["state"] == "completed" else 202,
    )


@app.post("/v1/tasks")
def create(
    image: UploadFile = File(...),
    mode: Mode = Form("quick"),
    height_m: float = Form(float(E.get("DEFAULT_HEIGHT_M", 1))),
    seed: int = Form(int(E.get("DEFAULT_SEED", 42))),
    name: str = Form("道具", max_length=100),
    tenant=Depends(client),
    idempotency_key: str = Header("", max_length=128),
    description: str = Form("", max_length=300),
):
    admit(tenant)
    data = image.file.read()
    if len(data) > int(E["MAX_UPLOAD_BYTES"]):
        raise d.Problem(413, "image_size")
    try:
        im, fmt = inspect_image(data)
    except Exception:
        raise d.Problem(422, "invalid_image")

    def upload(a):
        key = location(tenant, a, "source", "original." + fmt)
        track(key, a)
        store().put(key, data)
        return key

    return submit(
        tenant,
        idempotency_key,
        cfg(mode, height_m, seed),
        d.digest(data),
        upload,
        name=name,
        description=description.strip(),
        fingerprint=discovery.fingerprint(im),
    )


app.include_router(discovery.router(client, lambda: store(), create))


@app.get("/v1/tasks/{key}")
def task(key: str, tenant=Depends(client)):
    with d.db() as c:
        t = d.owned(c, "tasks", tenant, key)
        x = view(t)
        x["ahead"] = (
            d.one(
                c,
                "SELECT count(*) n FROM tasks WHERE tenant=%s AND mode=ANY(%s) AND state IN ('queued','retry_wait') AND due<%s",
                tenant,
                modes_for_lane(t["mode"]),
                t["due"],
            )["n"]
            if t["state"] in ("queued", "retry_wait")
            else None
        )
        return x


@app.post("/v1/tasks/{key}/cancel")
def cancel(key: str, tenant=Depends(client)):
    return {"state": d.cancel(tenant, key)}


@app.post("/v1/tasks/{key}/retry")
def retry(
    key: str, tenant=Depends(client), idempotency_key: str = Header("", max_length=128)
):
    with d.db() as c:
        t = d.owned(c, "tasks", tenant, key)
        if t["state"] not in ("failed", "cancelled"):
            raise d.Problem(409, "not_retryable")
        a = d.owned(c, "assets", tenant, t["asset"])
    admit(tenant)
    return submit(
        tenant, idempotency_key, t["config"], a["digest"], asset=a["id"], parent=key
    )


@app.post("/v1/assets/{key}/refine")
def refine(
    key: str,
    tenant=Depends(client),
    idempotency_key: str = Header("", max_length=128),
    mode: Literal["fine", "hd"] = "fine",
):
    admit(tenant)
    with d.db() as c:
        a = d.owned(c, "assets", tenant, key)
        t = d.one(
            c,
            "SELECT * FROM tasks WHERE asset=%s AND state='completed' ORDER BY created DESC LIMIT 1",
            key,
        )
        if not t:
            raise d.Problem(409, "no_source_version")
    return submit(
        tenant,
        idempotency_key,
        cfg(mode, t["config"]["height_m"], t["config"]["seed"]),
        a["digest"],
        asset=key,
    )


def page(table, tenant, cursor, limit, query, mode=None):
    limit = max(1, min(100, limit))
    condition = (
        """ AND deleted IS NULL AND (name ILIKE %s OR description ILIKE %s OR EXISTS (
          SELECT 1 FROM unnest(assets.tags) AS t WHERE t ILIKE %s)
          OR EXISTS (SELECT 1 FROM asset_tagging j,unnest(j.keywords) AS w
          WHERE j.version=assets.preferred AND j.labels IS NOT NULL AND w ILIKE %s))"""
        if table == "assets"
        else " AND (state=%s OR %s='') AND EXISTS(SELECT 1 FROM assets WHERE assets.id=tasks.asset AND deleted IS NULL)"
    )
    params = (
        [tenant] + ["%" + query + "%"] * 4
        if table == "assets"
        else [tenant, query, query]
    )
    if mode:
        condition += " AND mode=%s"
        params.append(mode)
    with d.db() as c:
        if cursor:
            anchor = d.owned(c, table, tenant, cursor)
            condition += " AND (created,id)<(%s,%s)"
            params.extend([anchor["created"], cursor])
        fields = (
            "*"
            if table == "assets"
            else "*,(SELECT name FROM assets WHERE assets.id=tasks.asset) AS name"
        )
        rows = c.execute(
            "SELECT "
            + fields
            + " FROM "
            + table
            + " WHERE tenant=%s"
            + condition
            + " ORDER BY created DESC,id DESC LIMIT %s",
            params + [limit + 1],
        ).fetchall()
    return {
        "items": [
            view(r) | {"name": r["name"]}
            if table == "tasks"
            else {
                k: r[k]
                for k in ("id", "name", "preferred", "created", "tags", "description")
            }
            for r in rows[:limit]
        ],
        "next": rows[limit - 1]["id"] if len(rows) > limit else None,
    }


@app.get("/v1/tasks")
def tasks(
    cursor: str = "",
    limit: int = 30,
    state: str = "",
    tenant=Depends(client),
    mode: Mode | None = None,
):
    return page("tasks", tenant, cursor, limit, state, mode)


@app.get("/v1/assets")
def assets(cursor: str = "", limit: int = 30, q: str = "", tenant=Depends(client)):
    return page("assets", tenant, cursor, limit, q)


@app.get("/v1/assets/{key}")
def asset(key: str, tenant=Depends(client)):
    with d.db() as c:
        a = d.owned(c, "assets", tenant, key)
        versions = c.execute(
            "SELECT id,task,mode,created,manifest FROM versions WHERE asset=%s ORDER BY created DESC",
            (key,),
        ).fetchall()
        tag_status = tagging.status(c, a["preferred"])
        for v in versions:
            v["urls"] = {
                k: store().url(o["key"]) for k, o in v["manifest"]["files"].items()
            }
    return {
        "asset_id": key,
        "name": a["name"],
        "tags": a["tags"],
        "description": a["description"],
        "preferred": a["preferred"],
        "tagging": tag_status,
        "versions": versions,
    }


@app.delete("/v1/assets/{key}")
def delete(key: str, tenant=Depends(client)):
    with d.db() as c:
        d.owned(c, "assets", tenant, key, True)
        if d.one(
            c,
            "SELECT 1 FROM tasks WHERE asset=%s AND state NOT IN ('failed','completed','cancelled')",
            key,
        ):
            raise d.Problem(409, "active_tasks")
        c.execute(
            "INSERT INTO audit_events(owner,action,target) VALUES(%s,'delete',%s)",
            (tenant, key),
        )
        c.execute(
            "DELETE FROM asset_search WHERE version IN (SELECT id FROM versions WHERE asset=%s)",
            (key,),
        )
        c.execute(
            "DELETE FROM asset_tagging WHERE version IN (SELECT id FROM versions WHERE asset=%s)",
            (key,),
        )
        c.execute(
            "UPDATE assets SET deleted=now(),fingerprint=NULL,description='' WHERE id=%s",
            (key,),
        )
        c.execute(
            "UPDATE objects SET gc_after=now() WHERE asset=%s AND removed IS NULL",
            (key,),
        )
    return JSONResponse({"state": "deleting"}, 202)


@app.get("/v1/queue")
def status(tenant=Depends(client)):
    with d.db() as c:
        tag_counts = tagging.counts(c, tenant)
        counts = c.execute(
            "SELECT mode,state,count(*) AS n FROM tasks WHERE tenant=%s GROUP BY mode,state",
            (tenant,),
        ).fetchall()
        nodes = c.execute(
            "SELECT count(*) AS n FROM workers WHERE seen>now()-interval '40 seconds'"
        ).fetchone()
        latency = c.execute(
            """SELECT mode,avg(extract(epoch from finished-started))::float AS seconds
           FROM tasks WHERE tenant=%s AND state='completed' GROUP BY mode""",
            (tenant,),
        ).fetchall()
        totals = d.one(
            c,
            """
            SELECT COALESCE(sum(reuse_count),0)::int reused,
              count(*) FILTER (WHERE state='failed') failed,
              count(*) FILTER (WHERE state='completed') completed,
              count(*) FILTER (WHERE state NOT IN ('completed','cancelled','failed')) in_flight
            FROM tasks WHERE tenant=%s""",
            tenant,
        )
        errors = c.execute(
            """
            SELECT code,count(*) n FROM task_events e JOIN tasks t ON e.task=t.id
            WHERE t.tenant=%s AND code IS NOT NULL GROUP BY code""",
            (tenant,),
        ).fetchall()
        stages = c.execute(
            """
            WITH spans AS (
               SELECT t.mode,e.state,lead(e.at) OVER(PARTITION BY e.task ORDER BY e.id)-e.at AS elapsed
               FROM task_events e JOIN tasks t ON e.task=t.id
               WHERE t.tenant=%s AND t.state='completed' AND t.created>now()-interval '24 hours'
            ) SELECT mode,state,avg(extract(epoch FROM elapsed))::float seconds
              FROM spans WHERE elapsed IS NOT NULL GROUP BY mode,state""",
            (tenant,),
        ).fetchall()
    return dict(
        totals=totals,
        error_counts=errors,
        stage_seconds_24h=stages,
        queue_limit=acl.quota(tenant, "queue", int(E.get("TASK_QUEUE_LIMIT", 100))),
        failure_rate=totals["failed"] / max(1, totals["completed"] + totals["failed"]),
        counts=counts,
        tagging=tag_counts,
        workers=nodes["n"],
        average=latency,
        capacity={
            m: sum(x.get(m, 0) for x in acl.nodes().values()) for m in ("quick", "fine")
        },
        mode_lanes={m: lane(m) for m in supported_modes()},
    )


@app.get("/v1/assets/{key}/versions/{version}/model.glb")
def download(key: str, version: str, tenant=Depends(client)):
    with d.db() as c:
        d.owned(c, "assets", tenant, key)
        v = d.one(
            c, "SELECT manifest FROM versions WHERE asset=%s AND id=%s", key, version
        )
        if not v:
            raise d.Problem(404, "not_found")
    return Response(
        store().get(v["manifest"]["files"]["model"]["key"]),
        media_type="model/gltf-binary",
    )


@app.post("/internal/claim", dependencies=[Depends(worker)], include_in_schema=False)
def claim(mode: Mode, full_mesh: bool = False):
    t = d.claim(mode, acl.node_context.get(), full_mesh=full_mesh)
    if not t:
        try:
            if d.queue().brpop(d.channel(mode), timeout=1):
                t = d.claim(mode, acl.node_context.get(), full_mesh=full_mesh)
        except d.redis.RedisError:
            time.sleep(0.8)
    return t


@app.post(
    "/internal/{key}/pulse", dependencies=[Depends(worker)], include_in_schema=False
)
def pulse(
    key: str,
    lease: str = Header(),
    stage: str | None = None,
    upstream: str | None = None,
    submitting: bool = False,
):
    return d.pulse(key, lease, stage, upstream, submitting)


@app.post(
    "/internal/{key}/fail", dependencies=[Depends(worker)], include_in_schema=False
)
def fail(
    key: str,
    code: Literal[
        "busy",
        "submission_unknown",
        "upstream_error",
        "upstream_missing",
        "timeout",
        "transport",
        "invalid_image",
        "invalid_glb",
        "storage",
        "cancelled",
        "auth",
    ],
    lease: str = Header(),
):
    with d.db() as c:
        t = d.leased(c, key, lease)
        if code in ("upstream_missing", "upstream_error"):
            c.execute(
                "UPDATE tasks SET upstream=NULL,upstream_node=NULL WHERE id=%s", (key,)
            )
        d.close_attempt(
            c,
            t,
            code,
            code not in ("invalid_image", "invalid_glb", "auth", "submission_unknown"),
            code == "busy",
        )
    return {"ok": True}


@app.get(
    "/internal/{key}/input", dependencies=[Depends(worker)], include_in_schema=False
)
def source(key: str, lease: str = Header()):
    with d.db() as c:
        t = d.leased(c, key, lease)
        a = d.owned(c, "assets", t["tenant"], t["asset"])
        fg = location(t["tenant"], a["id"], "source", "foreground.png")
        ready = d.one(
            c,
            "SELECT key FROM objects WHERE key=%s AND gc_after IS NULL AND removed IS NULL",
            fg,
        )
    data = store().get(fg if ready else a["original"])
    if not ready and d.digest(data) != a["digest"]:
        raise d.Problem(503, "source_corrupt")
    return Response(
        data,
        media_type="application/octet-stream",
        headers={"X-Processed": str(int(bool(ready)))},
    )


@app.post(
    "/internal/{key}/result", dependencies=[Depends(worker)], include_in_schema=False
)
def publish(
    key: str, model: UploadFile = File(), fg: UploadFile = File(), lease: str = Header()
):
    with d.db() as c:
        t = d.leased(c, key, lease)
        if t["state"] == "cancel_requested":
            d.close_attempt(c, t, "cancelled")
            return {"state": "cancelled"}
    asset = t["asset"]

    def path(name):
        return location(t["tenant"], asset, lease, name)

    if (model.size or 0) > MAX_MODEL_BYTES or (fg.size or 0) > MAX_FOREGROUND_BYTES:
        raise d.Problem(413, "body_limit")
    data = model.file.read(MAX_MODEL_BYTES + 1)
    if len(data) > MAX_MODEL_BYTES:
        raise d.Problem(413, "body_limit")
    try:
        mesh, quality = inspect_glb(data, t["config"]["height_m"])
        thumb, views = previews(mesh)
    except Exception as e:
        log.warning("invalid glb %s %s", key, type(e).__name__)
        raise d.Problem(422, "invalid_glb")
    lib = discovery.library()
    vector = lib.encoder.image(inspect_image(thumb)[0]) if lib else None
    d.pulse(key, lease, "uploading")
    files = {
        "model": ("model.glb", data),
        "thumbnail": ("thumbnail.webp", thumb),
        "views": ("views.webp", views),
    }

    def upload(pair):
        name, body = pair
        obj = path(name)
        track(obj, asset, lease)
        return store().put(obj, body)

    foreground = location(t["tenant"], asset, "source", "foreground.png")
    track(foreground, asset)
    with d.db() as c:
        ready = d.one(
            c,
            "SELECT key FROM objects WHERE key=%s AND gc_after IS NULL AND removed IS NULL",
            foreground,
        )
    if not ready:
        store().put(foreground, fg.file.read())
    with ThreadPoolExecutor(3) as pool:
        items = dict(zip(files, pool.map(upload, files.values())))
    manifest = {
        "coordinates": {"unit": "m", "up": "Y", "ground": 0, "pivot": "bottom_center"},
        "version_id": lease,
        "asset_id": asset,
        "config": t["config"],
        "quality": quality,
        "files": items,
    }
    items["metadata"] = upload(
        ("metadata.json", json.dumps(manifest, ensure_ascii=False).encode())
    )
    result = {
        "version_id": lease,
        "quality": quality,
        "asset_url": "/v1/assets/" + asset,
    }
    with d.db() as c:
        t = d.leased(c, key, lease)
        if t["state"] == "cancel_requested":
            d.close_attempt(c, t, "cancelled")
            return {"state": "cancelled"}
        # Serialize preference updates when different nodes finish the same asset.
        d.owned(c, "assets", t["tenant"], asset, True)
        c.execute(
            "INSERT INTO versions(id,task,asset,mode,manifest) VALUES(%s,%s,%s,%s,%s)",
            (lease, key, asset, t["mode"], d.J(manifest)),
        )
        if vector is not None:
            discovery.save_vector(c, lease, vector)
        changed = c.execute(
            """UPDATE assets SET preferred=%s WHERE id=%s AND (
            preferred IS NULL OR %s='hd' OR (%s='fine' AND NOT EXISTS(
            SELECT 1 FROM versions WHERE id=assets.preferred AND mode='hd')))""",
            (lease, asset, t["mode"], t["mode"]),
        )
        if changed.rowcount:
            tagging.preferred(c, asset, lease)
        c.execute(
            """UPDATE tasks SET state='completed',result=%s,finished=now(),changed=now(),lease=NULL,
            node=NULL,expires=NULL WHERE id=%s""",
            (d.J(result), key),
        )
        c.execute(
            "UPDATE attempts SET finished=now(),status='completed' WHERE id=%s",
            (lease,),
        )
        c.execute(
            "UPDATE objects SET gc_after=NULL WHERE attempt=%s OR key=%s",
            (lease, foreground),
        )
        d.event(c, key, "completed")
    return result


def admit(tenant):
    limit = acl.quota(tenant, "per_minute", 60)
    with d.db() as c:
        r = d.one(
            c,
            """INSERT INTO admissions VALUES(%s,date_trunc('minute',now()),1)
            ON CONFLICT(tenant) DO UPDATE SET minute=excluded.minute,
            requests=CASE WHEN admissions.minute=excluded.minute THEN admissions.requests+1 ELSE 1 END
            RETURNING requests""",
            tenant,
        )
    if r["requests"] > limit:
        raise d.Problem(429, "rate_limited")


app.include_router(tagging.router(client, lambda: store(), admit))


class Labels(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    tags: list[str] = Field(max_length=12)
    description: str | None = Field(default=None, max_length=300)


@app.patch("/v1/assets/{key}")
def update_asset(key: str, labels: Labels, tenant=Depends(client)):
    if not labels.name.strip() or any(
        not s.strip() or len(s) > 32 for s in labels.tags
    ):
        raise d.Problem(422, "invalid_labels")
    with d.db() as c:
        d.owned(c, "assets", tenant, key, True)
        c.execute(
            "UPDATE assets SET name=%s,tags=%s,description=COALESCE(%s,description) WHERE id=%s",
            (
                labels.name.strip(),
                list(dict.fromkeys(s.strip() for s in labels.tags)),
                labels.description.strip() if labels.description is not None else None,
                key,
            ),
        )
        c.execute(
            "INSERT INTO audit_events(owner,action,target) VALUES(%s,'edit',%s)",
            (tenant, key),
        )
    return asset(key, tenant)


class Telemetry(BaseModel):
    ready: bool
    used_mib: int = Field(ge=0, le=1000000)
    total_mib: int = Field(ge=0, le=1000000)
    utilization_pct: int = Field(ge=0, le=100)
    temperature_c: int = Field(ge=0, le=150)
    gpu: str = Field(max_length=100)


@app.post("/internal/node", include_in_schema=False)
def heartbeat(info: Telemetry, node=Depends(worker)):
    with d.db() as c:
        row = d.one(
            c,
            """INSERT INTO workers(id,seen,telemetry) VALUES(%s,now(),%s)
            ON CONFLICT(id) DO UPDATE SET seen=now(),telemetry=excluded.telemetry RETURNING paused""",
            node,
            d.J(info.model_dump()),
        )
    return row


@app.get("/ops/status", dependencies=[Depends(operator)], include_in_schema=False)
def ops_status():
    return ops.report()


@app.post(
    "/ops/nodes/{node}", dependencies=[Depends(operator)], include_in_schema=False
)
def drain(node: str, paused: bool):
    if node not in acl.nodes():
        raise d.Problem(404, "node")
    with d.db() as c:
        c.execute(
            """INSERT INTO workers(id,seen,paused) VALUES(%s,now()-interval '1 day',%s)
         ON CONFLICT(id) DO UPDATE SET paused=excluded.paused""",
            (node, paused),
        )
        c.execute(
            "INSERT INTO audit_events(owner,action,target) VALUES('ops',%s,%s)",
            ("pause" if paused else "resume", node),
        )
    return {"paused": paused}


@app.get("/admin")
def dashboard():
    return FileResponse("web/admin.html")


@app.get("/provider", include_in_schema=False)
def provider():
    return {"name": E.get("SERVICE_PROVIDER") or "内部联调环境"}


@app.get("/licenses/{version}", include_in_schema=False)
def license_file(version: Literal["2", "2.1"]):
    return FileResponse(
        Path(E.get("ASSET_RUNTIME", "var/runtime-assets"))
        / ("HUNYUAN-" + version + ".txt"),
        media_type="text/plain",
    )
