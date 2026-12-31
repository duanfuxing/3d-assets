import hashlib
import json
import os
import uuid
from contextlib import contextmanager
from pathlib import Path

import psycopg
import redis
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb as J

from . import principals as acl
from .geometry import FULL_PIPELINE, PRESETS, lane, modes_for_lane

E = os.environ
ACTIVE = (
    "leased",
    "preprocessing",
    "generating",
    "postprocessing",
    "uploading",
    "cancel_requested",
)
DONE = ("failed", "completed", "cancelled")
MODES = tuple(PRESETS)
MAX = int(E.get("TASK_MAX_ATTEMPTS", 3))
LEASE = int(E.get("TASK_LEASE_SECONDS", 90))
TIMEOUT = int(E.get("TASK_TIMEOUT_SECONDS", 300))


def uid():
    return uuid.uuid4().hex


def digest(data):
    return hashlib.sha256(data).hexdigest()


class Problem(Exception):
    def __init__(self, status, code):
        self.status = status
        self.code = code


@contextmanager
def db():
    with psycopg.connect(
        E["DATABASE_URL"], connect_timeout=4, row_factory=dict_row
    ) as c:
        yield c


def one(c, q, *args):
    return c.execute(q, args).fetchone()


def migrate():
    with db() as c:
        c.execute("SELECT pg_advisory_xact_lock(356012109)")
        c.execute(Path(__file__).with_name("schema.sql").read_text())


def event(c, task, state, code=None):
    c.execute(
        "insert into task_events(task,state,code) values(%s,%s,%s)", (task, state, code)
    )

    if state in DONE and E.get("CLIENTS_JSON"):
        t = one(c, "select tenant,asset,result from tasks where id=%s", task)
        if acl.clients().get(t["tenant"], {}).get("webhook"):
            eid = uid()
            payload = {
                "id": eid,
                "task_id": task,
                "asset_id": t["asset"],
                "state": state,
                "code": code,
                "result": t["result"],
            }
            c.execute(
                "INSERT INTO deliveries(id,tenant,task,payload) VALUES(%s,%s,%s,%s) ON CONFLICT(task) DO NOTHING",
                (eid, t["tenant"], task, J(payload)),
            )


def owned(c, table, tenant, ident, lock=False):
    assert table in ("tasks", "assets")
    clause = " AND deleted IS NULL" if table == "assets" else ""
    row = one(
        c,
        "SELECT * FROM "
        + table
        + " WHERE tenant=%s AND id=%s"
        + clause
        + (" FOR UPDATE" if lock else ""),
        tenant,
        ident,
    )
    if not row:
        raise Problem(404, "not_found")
    return row


def submit(
    tenant,
    idem,
    config,
    source_hash,
    store_source=None,
    asset=None,
    parent=None,
    name="道具",
    description="",
    fingerprint=None,
):
    signature = digest(json.dumps([source_hash, config], sort_keys=True).encode())
    scope = digest(json.dumps([signature, asset, parent]).encode())
    with db() as c:
        for k in ([tenant + ":id:" + idem] if idem else []) + [
            tenant + ":sig:" + signature
        ]:
            one(c, "SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", k)
        if idem:
            prev = one(
                c,
                "SELECT * FROM requests WHERE tenant=%s AND idempotency=%s",
                tenant,
                idem,
            )
            if prev:
                if prev["signature"] != scope:
                    raise Problem(409, "key_reused")
                t = owned(c, "tasks", tenant, prev["task"])
                owned(c, "assets", tenant, t["asset"])
                c.execute(
                    "UPDATE tasks SET reuse_count=reuse_count+1 WHERE id=%s", (t["id"],)
                )
                return t, True
        found = one(
            c,
            """SELECT t.* FROM tasks t JOIN assets a ON t.asset=a.id
            WHERE t.tenant=%s AND signature=%s AND a.deleted IS NULL
            AND t.state NOT IN ('failed','cancelled','cancel_requested')
            AND (%s::text IS NULL OR t.asset=%s) ORDER BY t.created DESC LIMIT 1""",
            tenant,
            signature,
            asset,
            asset,
        )
        if found:
            if idem:
                c.execute(
                    "INSERT INTO requests VALUES(%s,%s,%s,%s)",
                    (tenant, idem, scope, found["id"]),
                )
            owned(c, "assets", tenant, found["asset"], True)
            c.execute(
                "UPDATE tasks SET reuse_count=reuse_count+1 WHERE id=%s", (found["id"],)
            )
            return found, True
        if one(
            c,
            "SELECT count(*) n FROM tasks WHERE tenant=%s AND state NOT IN ('completed','failed','cancelled')",
            tenant,
        )["n"] >= acl.quota(tenant, "queue", int(E.get("TASK_QUEUE_LIMIT", 100))):
            raise Problem(429, "queue_full")
        if asset:
            owned(c, "assets", tenant, asset, True)
        else:
            asset = uid()
            original = store_source(asset)
            c.execute(
                "INSERT INTO assets(id,tenant,name,original,digest,description,fingerprint) VALUES(%s,%s,%s,%s,%s,%s,%s)",
                (asset, tenant, name, original, source_hash, description, fingerprint),
            )
            c.execute(
                "UPDATE objects SET gc_after=NULL WHERE key=%s AND asset=%s",
                (original, asset),
            )
        one(
            c,
            "SELECT pg_advisory_xact_lock(hashtextextended(%s,0))",
            "intake:" + tenant,
        )
        if one(
            c,
            "SELECT count(*) n FROM tasks WHERE tenant=%s AND state NOT IN ('completed','failed','cancelled')",
            tenant,
        )["n"] >= acl.quota(tenant, "queue", int(E.get("TASK_QUEUE_LIMIT", 100))):
            raise Problem(429, "queue_full")
        daily = acl.quota(tenant, "daily", 0)
        if (
            daily
            and one(
                c,
                "SELECT count(*) AS n FROM tasks WHERE tenant=%s AND created>=date_trunc('day',now(),'UTC')",
                tenant,
            )["n"]
            >= daily
        ):
            raise Problem(429, "daily_quota")
        ident = uid()
        t = one(
            c,
            """INSERT INTO tasks(id,tenant,asset,config,signature,mode,parent)
            VALUES(%s,%s,%s,%s,%s,%s,%s) RETURNING *""",
            ident,
            tenant,
            asset,
            J(config),
            signature,
            config["mode"],
            parent,
        )
        c.execute("INSERT INTO outbox(task) VALUES(%s)", (ident,))
        if idem:
            c.execute(
                "INSERT INTO requests VALUES(%s,%s,%s,%s)", (tenant, idem, scope, ident)
            )
        event(c, ident, "queued")
        return t, False


def close_attempt(c, t, code, retry=True, busy=False):
    if (
        t.get("submitting")
        and not busy
        and code not in ("invalid_image", "auth", "cancelled")
    ):
        retry = False
        code = "submission_unknown"
    cancelled = t["state"] == "cancel_requested"
    fail = t["failures"] + (0 if busy or cancelled else 1)
    state = (
        "cancelled"
        if cancelled
        else ("retry_wait" if retry and fail < MAX else "failed")
    )
    delay = 5 if busy else min(60, 2**fail)
    c.execute(
        """UPDATE tasks SET state=%s,submitting=false,lease=NULL,node=NULL,expires=NULL,failures=%s,
        error=%s,changed=now(),due=now()+make_interval(secs=>%s),
        finished=CASE WHEN %s THEN now() END WHERE id=%s""",
        (state, fail, code, delay, state in DONE, t["id"]),
    )
    c.execute(
        "UPDATE attempts SET finished=now(),status=%s WHERE id=%s", (state, t["lease"])
    )
    event(c, t["id"], state, code)
    if state == "retry_wait":
        c.execute("UPDATE outbox SET sent_at=NULL WHERE task=%s", (t["id"],))


def claim(mode, node, *, full_mesh=True):
    if mode not in MODES:
        raise Problem(422, "mode")
    if mode == "hd" and not full_mesh:
        return
    slot = lane(mode)
    eligible = modes_for_lane(mode) if full_mesh and mode == "fine" else [mode]
    with db() as c:
        c.execute(
            "INSERT INTO workers(id,seen) VALUES(%s,now()) ON CONFLICT(id) DO UPDATE SET seen=now()",
            (node,),
        )
        one(c, "SELECT pg_advisory_xact_lock(hashtextextended(%s,0))", "slots:" + slot)
        if one(c, "SELECT paused FROM workers WHERE id=%s", node)["paused"]:
            return
        limit = (
            acl.nodes().get(node, {}).get(slot, 0)
            if E.get("NODES_JSON")
            else int(E.get(slot.upper() + "_CONCURRENCY", 2 if mode == "quick" else 1))
        )
        if (
            one(
                c,
                "SELECT count(*) n FROM tasks WHERE mode=ANY(%s) AND node=%s AND lease IS NOT NULL",
                modes_for_lane(slot),
                node,
            )["n"]
            >= limit
        ):
            return
        t = one(
            c,
            """SELECT t.* FROM tasks t LEFT JOIN dispatch f ON f.tenant=t.tenant AND f.mode=%s
            WHERE t.mode=ANY(%s) AND (%s OR t.config->>'pipeline' IS DISTINCT FROM %s)
            AND t.state IN ('queued','retry_wait') AND t.due<=now()
            AND (t.upstream_node IS NULL OR t.upstream_node=%s OR NOT EXISTS(
              SELECT FROM workers w WHERE w.id=t.upstream_node AND w.seen>now()-interval '40 seconds' AND NOT w.paused))
            ORDER BY f.last_run NULLS FIRST,t.due,t.created LIMIT 1 FOR UPDATE OF t SKIP LOCKED""",
            slot,
            eligible,
            full_mesh,
            FULL_PIPELINE,
            node,
        )
        if not t:
            return
        c.execute(
            "INSERT INTO dispatch VALUES(%s,%s,clock_timestamp()) ON CONFLICT(tenant,mode) DO UPDATE SET last_run=clock_timestamp()",
            (t["tenant"], slot),
        )
        if t["upstream_node"] and t["upstream_node"] != node:
            c.execute(
                "UPDATE tasks SET upstream=NULL,upstream_node=NULL WHERE id=%s",
                (t["id"],),
            )
        lease = uid()
        row = one(
            c,
            """UPDATE tasks SET state='leased',lease=%s,node=%s,expires=now()+make_interval(secs=>%s),
           generation=generation+1,started=now(),changed=now(),error=NULL WHERE id=%s RETURNING *""",
            lease,
            node,
            LEASE,
            t["id"],
        )
        c.execute(
            "INSERT INTO attempts(id,task,generation,node) VALUES(%s,%s,%s,%s)",
            (lease, row["id"], row["generation"], node),
        )
        event(c, t["id"], "leased")
        return {k: row[k] for k in ("id", "mode", "lease", "config", "upstream")}


def leased(c, key, lease):
    t = one(
        c,
        "SELECT * FROM tasks WHERE id=%s AND lease=%s AND expires>now() FOR UPDATE",
        key,
        lease,
    )
    if (
        not t
        or not lease
        or (acl.node_context.get() and acl.node_context.get() != t["node"])
    ):
        raise Problem(409, "lease_expired")
    return t


def pulse(key, lease, stage=None, upstream=None, submitting=False):
    with db() as c:
        t = leased(c, key, lease)
        if t["state"] == "cancel_requested":
            return {"cancel": True}
        if submitting:
            c.execute("UPDATE tasks SET submitting=true WHERE id=%s", (key,))
        if upstream:
            c.execute(
                "UPDATE tasks SET upstream_node=node,submitting=false WHERE id=%s",
                (key,),
            )
        if stage:
            if stage not in ACTIVE[:-1] or ACTIVE.index(stage) < ACTIVE.index(
                t["state"]
            ):
                raise Problem(409, "stage")
            if stage != t["state"]:
                event(c, key, stage)
        c.execute(
            """UPDATE tasks SET expires=now()+make_interval(secs=>%s),changed=now(),state=coalesce(%s,state),
            upstream=coalesce(%s,upstream) WHERE id=%s""",
            (LEASE, stage, upstream, key),
        )
        c.execute("UPDATE workers SET seen=now() WHERE id=%s", (t["node"],))
    return {"cancel": False}


def cancel(tenant, key):
    with db() as c:
        t = owned(c, "tasks", tenant, key, True)
        if t["state"] == "cancelled":
            return "cancelled"
        if t["state"] in DONE:
            raise Problem(409, "terminal")
        state = "cancel_requested" if t["lease"] else "cancelled"
        c.execute(
            "UPDATE tasks SET state=%s,changed=now(),finished=CASE WHEN lease IS NULL THEN now() END WHERE id=%s",
            (state, key),
        )
        event(c, key, state)
        return state


def queue():
    return redis.Redis.from_url(
        E["REDIS_URL"], socket_connect_timeout=1, socket_timeout=2
    )


def channel(mode):
    return E["REDIS_PREFIX"] + "notify:" + lane(mode)


def sweep():
    with db() as c:
        for t in c.execute(
            """SELECT * FROM tasks WHERE lease IS NOT NULL AND
          (expires<=now() OR started<now()-make_interval(secs=>%s)) FOR UPDATE SKIP LOCKED""",
            (TIMEOUT,),
        ).fetchall():
            close_attempt(c, t, "lease_timeout")
        rows = c.execute("""SELECT o.task,t.mode FROM outbox o JOIN tasks t ON o.task=t.id
          WHERE t.state IN ('queued','retry_wait') AND t.due<=now()
          AND (o.sent_at IS NULL OR o.sent_at<now()-interval '15 seconds') LIMIT 100 FOR UPDATE OF o SKIP LOCKED""").fetchall()
    if not rows:
        return
    cache = queue()
    try:
        with cache.pipeline(transaction=False) as p:
            for row in rows:
                k = channel(row["mode"])
                p.lpush(k, row["task"]).ltrim(k, 0, 255).expire(k, 60)
            p.execute()
    except redis.RedisError:
        return
    with db() as c:
        c.execute(
            "UPDATE outbox SET sent_at=now() WHERE task=ANY(%s)",
            ([r["task"] for r in rows],),
        )
