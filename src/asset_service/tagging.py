"""Durable, version-bound image labeling. Inference runs outside API transactions."""

import base64
import logging
import os
import unicodedata
from typing import Annotated, Literal
from PIL import Image

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from . import db as d
from .storage import location

MODEL = "Qwen3-VL-4B-Instruct/v1"
Word = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=32)
]
Words = Annotated[list[Word], Field(max_length=8)]


class Labels(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: Word
    category: Word
    aliases: Words
    appearance: Words
    functions: Words
    scenes: Words
    industries: Words
    interactions: Words
    related_objects: Words
    exclude: Words

    @field_validator("*")
    @classmethod
    def clean(cls, value):
        for text in value if isinstance(value, list) else [value]:
            if any(unicodedata.category(ch).startswith("C") for ch in text):
                raise ValueError("invalid label")
        return list(dict.fromkeys(value)) if isinstance(value, list) else value

    @field_validator("appearance")
    @classmethod
    def visible_shape(cls, words):
        # The preview uses one neutral material for every asset.
        return [
            w
            for w in words
            if "色" not in w
            and w not in {"白模", "纯白", "灰白", "几何造型", "无纹理", "无贴图"}
        ]

    @field_validator("interactions", "functions")
    @classmethod
    def specific_action(cls, words):
        return [w for w in words if w not in {"使用", "放置", "操作", "摆放"}]

    def keywords(self):
        # Related and excluded items are never positive matches.
        words = [
            self.name,
            self.category,
            *self.aliases,
            *self.appearance,
            *self.functions,
            *self.scenes,
            *self.industries,
            *self.interactions,
        ]
        return list(
            dict.fromkeys(
                w
                for w in words
                if w
                not in {
                    "未知",
                    "不确定",
                    "无",
                    "其他",
                    "无法判断",
                    "白模",
                    "模型",
                    "道具",
                    "影视导演台",
                    "三维模型",
                    "3D模型",
                }
                and w not in self.exclude
            )
        )


def enabled():
    return bool(os.getenv("TAGGER_TOKEN"))


def enqueue(c, version, force=False):
    c.execute(
        """INSERT INTO asset_tagging(version) VALUES(%s)
    ON CONFLICT(version) DO UPDATE SET state='queued',attempts=0,updated=now(),
      due=now(),error=NULL,lease=NULL,expires=NULL WHERE asset_tagging.state='failed'
        OR (%s AND asset_tagging.state='completed' AND asset_tagging.model IS DISTINCT FROM 'manual/v1')""",
        (version, force),
    )


def preferred(c, asset, version):
    # Called with the asset locked by publish().
    c.execute(
        """DELETE FROM asset_tagging j USING versions v
        WHERE j.version=v.id AND v.asset=%s AND v.id<>%s AND j.state<>'completed'""",
        (asset, version),
    )
    if enabled():
        enqueue(c, version)


def status(c, version):
    entry = d.one(
        c,
        "SELECT version,state,attempts,error,updated,model,labels,reference_used FROM asset_tagging WHERE version=%s",
        version,
    )
    return dict(
        enabled=enabled(),
        **(
            entry
            or dict(
                version=version,
                state="not_queued" if enabled() else "disabled",
                labels=None,
            )
        ),
    )


def counts(c, tenant=None):
    rows = c.execute(
        """SELECT j.state,count(*) AS n FROM asset_tagging j
      JOIN assets a ON a.preferred=j.version
      WHERE a.deleted IS NULL AND (%s::text IS NULL OR a.tenant=%s)
      GROUP BY j.state""",
        (tenant, tenant),
    )
    return {state: 0 for state in ("queued", "running", "completed", "failed")} | {
        row["state"]: row["n"] for row in rows
    }


def claim():
    with d.db() as c:
        c.execute("""UPDATE asset_tagging SET state=CASE WHEN attempts>=3 THEN 'failed' ELSE 'queued' END,
          due=now(),error='timeout',updated=now(),lease=NULL,expires=NULL
          WHERE state='running' AND expires<=now()""")
        row = d.one(
            c,
            """SELECT j.version,a.tenant,a.id AS asset,a.name,a.description,a.original,a.digest,v.manifest->'files' AS files
           FROM asset_tagging j JOIN versions v ON v.id=j.version
           JOIN assets a ON a.id=v.asset AND a.preferred=v.id
           WHERE a.deleted IS NULL AND j.state='queued' AND j.due<=now()
           ORDER BY j.due,j.version LIMIT 1 FOR UPDATE OF j SKIP LOCKED""",
        )
        if row:
            row["lease"] = d.uid()
            c.execute(
                """UPDATE asset_tagging SET state='running',attempts=attempts+1,
               updated=now(),expires=now()+interval '10 minutes',lease=%s,error=NULL
               WHERE version=%s""",
                (row["lease"], row["version"]),
            )
        return row


def finish(
    version, lease, labels=None, error="inference", model=MODEL, reference_used=False
):
    with d.db() as c:
        if labels is None:
            cur = c.execute(
                """UPDATE asset_tagging SET state=CASE WHEN attempts>=3 THEN 'failed' ELSE 'queued' END,
                due=now()+interval '15 seconds'*attempts, lease=NULL,expires=NULL,updated=now(),error=%s
                WHERE version=%s AND lease=%s AND state='running' AND expires>now()""",
                (error, version, lease),
            )
        else:
            cur = c.execute(
                """UPDATE asset_tagging j SET state='completed',labels=%s,keywords=%s,
                 model=%s,reference_used=%s,lease=NULL,expires=NULL,updated=now(),error=NULL
                 WHERE j.version=%s AND j.lease=%s AND state='running' AND expires>now()
                 AND EXISTS(SELECT 1 FROM versions v JOIN assets a ON a.id=v.asset
                 WHERE j.version=v.id AND a.preferred=v.id AND a.deleted IS NULL)""",
                (
                    d.J(labels.model_dump()),
                    labels.keywords(),
                    model,
                    reference_used,
                    version,
                    lease,
                ),
            )
        if not cur.rowcount:
            raise d.Problem(409, "stale_tagging_lease")
    return {"accepted": True}


class Ticket(BaseModel):
    version: str = Field(pattern="^[a-f0-9]{32}$")
    lease: str = Field(pattern="^[a-f0-9]{32}$")


class Failure(Ticket):
    error: Literal["oom", "invalid_output", "inference"] = "inference"


class Result(Ticket):
    reference_used: bool = False
    model: str = Field(default=MODEL, pattern=r"^Qwen3-VL-4B-Instruct(-FP8)?/v[12]$")
    labels: Labels


class Batch(BaseModel):
    asset_ids: list[Annotated[str, Field(pattern="^[a-f0-9]{32}$")]] = Field(
        min_length=1, max_length=50
    )
    force: bool = False


class Correction(BaseModel):
    version: str = Field(pattern="^[a-f0-9]{32}$")
    labels: Labels


class Heartbeat(BaseModel):
    id: str = Field(pattern="^[a-f0-9]{32}$")
    model: str = Field(pattern=r"^Qwen3-VL-4B-Instruct(-FP8)?/v2$")
    device: Literal["cuda", "cpu"]
    state: Literal["waiting", "idle", "loaded", "busy"]
    free_mib: int | None = Field(default=None, ge=0, le=2000000)


def reference(row, store):
    from .images import inspect_image, encode

    key = row["original"]
    if key not in {
        location(row["tenant"], row["asset"], "source", "original." + fmt)
        for fmt in ("jpg", "png", "webp")
    }:
        raise ValueError("unexpected source")
    data = store.get(key)
    if d.digest(data) != row["digest"]:
        raise ValueError("source mismatch")
    im, _ = inspect_image(data)
    im.thumbnail((448, 448), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (448, 448), "white")
    canvas.paste(im, ((448 - im.width) // 2, (448 - im.height) // 2), im)
    return base64.b64encode(encode(canvas, "WEBP")).decode()


def previews(row, store):
    result = {k: row[k] for k in ("version", "lease")}
    for kind in ("thumbnail", "views"):
        meta = row["files"][kind]
        key = location(row["tenant"], row["asset"], row["version"], kind + ".webp")
        if meta["key"] != key:
            raise ValueError("unexpected preview")
        body = store.get(key)
        if d.digest(body) != meta["sha256"] or len(body) > 2_000_000:
            raise ValueError("invalid preview")
        result[kind] = base64.b64encode(body).decode()
    if row.get("name") and row["name"] not in ("道具", "新道具"):
        result["name"] = row["name"][:100]
    if row.get("description"):
        result["description"] = row["description"][:300]
    if os.getenv("TAGGER_USE_SOURCE") == "1":
        try:
            result["reference"] = reference(row, store)
        except Exception:
            logging.getLogger("tagging").warning(
                "source unavailable, using verified previews"
            )
    return result


def router(client, store, admit):
    r = APIRouter(tags=["Tagging"])

    @r.get("/v1/assets/{key}/tagging")
    def get(key: str, tenant=Depends(client)):
        with d.db() as c:
            a = d.owned(c, "assets", tenant, key)
            return status(c, a["preferred"])

    @r.post("/v1/assets/{key}/tagging", status_code=202)
    def retry(key: str, force: bool = False, tenant=Depends(client)):
        if not enabled():
            raise d.Problem(503, "tagging_disabled")
        admit(tenant)
        with d.db() as c:
            a = d.owned(c, "assets", tenant, key, True)
            if not a["preferred"]:
                raise d.Problem(409, "asset_not_ready")
            enqueue(c, a["preferred"], force)
            return status(c, a["preferred"])

    @r.post("/v1/tagging/batch", status_code=202)
    def batch(body: Batch, tenant=Depends(client)):
        if not enabled():
            raise d.Problem(503, "tagging_disabled")
        admit(tenant)
        with d.db() as c:
            items = {}
            for key in sorted(set(body.asset_ids)):
                a = d.owned(c, "assets", tenant, key, True)
                if not a["preferred"]:
                    raise d.Problem(409, "asset_not_ready")
                enqueue(c, a["preferred"], body.force)
                items[key] = status(c, a["preferred"])["state"]
            return {"items": items}

    @r.put("/v1/assets/{key}/tagging")
    def correct(key: str, body: Correction, tenant=Depends(client)):
        admit(tenant)
        with d.db() as c:
            a = d.owned(c, "assets", tenant, key, True)
            if body.version != a["preferred"]:
                raise d.Problem(409, "stale_version")
            c.execute(
                """INSERT INTO asset_tagging(version,state,model,labels,keywords)
                VALUES(%s,'completed','manual/v1',%s,%s)
                ON CONFLICT(version) DO UPDATE SET state='completed',model=excluded.model,reference_used=false,
                labels=excluded.labels,keywords=excluded.keywords,lease=NULL,expires=NULL,
                updated=now(),error=NULL""",
                (body.version, d.J(body.labels.model_dump()), body.labels.keywords()),
            )
            c.execute(
                "INSERT INTO audit_events(owner,action,target) VALUES(%s,'correct_labels',%s)",
                (tenant, body.version),
            )
            return status(c, body.version)

    @r.post("/internal/tagging/jobs/heartbeat", include_in_schema=False)
    def heartbeat(info: Heartbeat):
        with d.db() as c:
            c.execute("DELETE FROM tagger_status WHERE seen < now()-interval '1 day'")
            c.execute(
                """INSERT INTO tagger_status(id,telemetry) VALUES(%s,%s)
                ON CONFLICT(id) DO UPDATE SET seen=now(),telemetry=excluded.telemetry""",
                (info.id, d.J(info.model_dump(exclude={"id"}))),
            )
            delayed = d.one(
                c,
                """SELECT EXISTS(SELECT FROM tasks WHERE state IN ('queued','retry_wait')
                AND due<now()-interval '30 seconds') AS backlog""",
            )
            return {"backlog": delayed["backlog"]}

    # The API middleware requires the separate tagger credential on this prefix.
    @r.post("/internal/tagging/jobs/claim", include_in_schema=False)
    def take():
        row = claim()
        if not row:
            return {"job": None}
        try:
            return {"job": previews(row, store())}
        except Exception:
            finish(row["version"], row["lease"], error="preview")
            raise d.Problem(503, "tagging_preview") from None

    @r.post("/internal/tagging/jobs/complete", include_in_schema=False)
    def complete(result: Result):
        return finish(
            result.version,
            result.lease,
            result.labels,
            model=result.model,
            reference_used=result.reference_used,
        )

    @r.post("/internal/tagging/jobs/fail", include_in_schema=False)
    def fail(ticket: Failure):
        return finish(ticket.version, ticket.lease, error=ticket.error)

    return r
