"""Durable, version-bound image labeling. Inference runs outside API transactions."""

import base64
import os
import unicodedata
from typing import Annotated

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
                if w not in {"未知", "不确定", "无", "其他", "无法判断"}
                and w not in self.exclude
            )
        )


def enabled():
    return bool(os.getenv("TAGGER_TOKEN"))


def enqueue(c, version):
    c.execute(
        """INSERT INTO asset_tagging(version) VALUES(%s)
    ON CONFLICT(version) DO UPDATE SET state='queued',attempts=0,updated=now(),
      due=now(),error=NULL,lease=NULL,expires=NULL WHERE asset_tagging.state='failed'""",
        (version,),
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
        "SELECT version,state,attempts,error,updated,model,labels FROM asset_tagging WHERE version=%s",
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
            """SELECT j.version,a.tenant,a.id AS asset,v.manifest->'files' AS files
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


def finish(version, lease, labels=None, error="inference"):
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
                 model=%s,lease=NULL,expires=NULL,updated=now(),error=NULL
                 WHERE j.version=%s AND j.lease=%s AND state='running' AND expires>now()
                 AND EXISTS(SELECT 1 FROM versions v JOIN assets a ON a.id=v.asset
                 WHERE j.version=v.id AND a.preferred=v.id AND a.deleted IS NULL)""",
                (d.J(labels.model_dump()), labels.keywords(), MODEL, version, lease),
            )
        if not cur.rowcount:
            raise d.Problem(409, "stale_tagging_lease")
    return {"accepted": True}


class Ticket(BaseModel):
    version: str = Field(pattern="^[a-f0-9]{32}$")
    lease: str = Field(pattern="^[a-f0-9]{32}$")


class Result(Ticket):
    labels: Labels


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
    return result


def router(client, store, admit):
    r = APIRouter(tags=["Tagging"])

    @r.get("/v1/assets/{key}/tagging")
    def get(key: str, tenant=Depends(client)):
        with d.db() as c:
            a = d.owned(c, "assets", tenant, key)
            return status(c, a["preferred"])

    @r.post("/v1/assets/{key}/tagging", status_code=202)
    def retry(key: str, tenant=Depends(client)):
        if not enabled():
            raise d.Problem(503, "tagging_disabled")
        admit(tenant)
        with d.db() as c:
            a = d.owned(c, "assets", tenant, key, True)
            if not a["preferred"]:
                raise d.Problem(409, "asset_not_ready")
            enqueue(c, a["preferred"])
            return status(c, a["preferred"])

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
        return finish(result.version, result.lease, result.labels)

    @r.post("/internal/tagging/jobs/fail", include_in_schema=False)
    def fail(ticket: Ticket):
        return finish(ticket.version, ticket.lease)

    return r
