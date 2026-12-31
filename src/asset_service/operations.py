"""Monitor worker telemetry and deliver signed callbacks with an outbox lease."""

import hashlib
import hmac
import json
import logging
import os
import time

import requests

from . import db as d
from . import principals as acl
from . import tagging

log = logging.getLogger("ops")


def deliver():
    claim = d.uid()
    with d.db() as c:
        row = d.one(
            c,
            """UPDATE deliveries SET claimed=%s, due=now()+interval '90 seconds',attempts=attempts+1
            WHERE id=(SELECT id FROM deliveries WHERE delivered IS NULL AND due<=now() AND attempts<8
            ORDER BY due LIMIT 1 FOR UPDATE SKIP LOCKED) RETURNING *""",
            claim,
        )
    if not row:
        return False
    error = None
    try:
        entry = acl.clients()[row["tenant"]]
        raw = json.dumps(row["payload"], sort_keys=True, separators=(",", ":")).encode()
        stamp = str(int(time.time()))
        sig = hmac.new(
            entry["secret"].encode(), stamp.encode() + b"." + raw, hashlib.sha256
        ).hexdigest()
        with requests.Session() as http:
            http.trust_env = False
            r = http.post(
                entry["webhook"],
                data=raw,
                headers={
                    "Content-Type": "application/json",
                    "X-Event-ID": row["id"],
                    "X-Timestamp": stamp,
                    "X-Signature": "sha256=" + sig,
                },
                timeout=(3, 8),
                allow_redirects=False,
                stream=True,
            )
            if not 200 <= r.status_code < 300:
                error = "http_" + str(r.status_code)
            r.close()
    except Exception as exc:
        error = type(exc).__name__
    with d.db() as c:
        c.execute(
            """UPDATE deliveries SET claimed=NULL,error=%s,due=now()+make_interval(secs=>%s),
            delivered=CASE WHEN %s THEN now() END WHERE id=%s AND claimed=%s""",
            (error, 5 * 2 ** row["attempts"], not error, row["id"], claim),
        )
    return True


def report():
    nodes = acl.nodes()
    with d.db() as c:
        tag_counts = tagging.counts(c)
        taggers = c.execute("""SELECT id,seen,telemetry,seen>now()-interval '120 seconds' AS online
            FROM tagger_status ORDER BY seen DESC LIMIT 25""").fetchall()
        label_errors = c.execute("""SELECT error,count(*) AS n FROM asset_tagging
            WHERE state='failed' GROUP BY error""").fetchall()
        searches = c.execute("""SELECT channel,outcome,sum(hits)::bigint AS n FROM discovery_daily
            WHERE day=CURRENT_DATE GROUP BY channel,outcome ORDER BY channel,outcome""").fetchall()
        tag_overdue = d.one(
            c,
            """SELECT count(*) n FROM asset_tagging WHERE
          (state='queued' AND due<now()-interval '10 minutes')
          OR (state='running' AND expires<now())""",
        )["n"]
        latest = {
            n["id"]: n
            for n in c.execute(
                "SELECT *,seen>now()-interval '40 seconds' online FROM workers"
            )
        }
        usage = c.execute("""SELECT node,count(*) attempts,sum(extract(epoch FROM coalesce(finished,now())-started))::float seconds
            FROM attempts WHERE started>=now()-interval '24 hours' GROUP BY node""").fetchall()
        failed = d.one(
            c,
            "SELECT count(*) n FROM deliveries WHERE delivered IS NULL AND attempts>=8",
        )["n"]
        tasks = c.execute(
            "SELECT mode,state,count(*) n FROM tasks WHERE created>=now()-interval '24 hours' GROUP BY mode,state"
        ).fetchall()
        overdue = d.one(
            c,
            "SELECT count(*) n FROM tasks WHERE state IN ('queued','retry_wait') AND due<now()-interval '10 minutes'",
        )["n"]
        leaks = d.one(
            c,
            "SELECT count(*) n FROM objects WHERE removed IS NULL AND gc_after<now()-interval '1 hour'",
        )["n"]
        errors = d.one(
            c,
            "SELECT count(*) n FROM tasks WHERE state='failed' AND finished>now()-interval '5 minutes'",
        )["n"]
    alerts = []
    if tag_counts["failed"]:
        alerts.append("tagging_failed")
    if (
        tagging.enabled()
        and tag_counts["queued"]
        and not tag_counts["running"]
        and not any(t["online"] for t in taggers)
    ):
        alerts.append("tagger_offline")
    if tag_overdue:
        alerts.append("tagging_delayed")
    if overdue:
        alerts.append("queue_delayed")
    if failed:
        alerts.append("webhook_exhausted")
    if leaks:
        alerts.append("cleanup_delayed")
    if errors:
        alerts.append("task_failure")
    workers = []
    for name, settings in nodes.items():
        n = latest.get(
            name, {"id": name, "online": False, "paused": False, "telemetry": {}}
        )
        workers.append(
            n | {"quick": settings.get("quick", 0), "fine": settings.get("fine", 0)}
        )
        if not n["paused"]:
            if not n["online"]:
                alerts.append("offline:" + name)
            elif not n["telemetry"].get("ready"):
                alerts.append("engine_unavailable:" + name)
            elif n["telemetry"].get("temperature_c", 0) >= 87:
                alerts.append("temperature:" + name)
    for item in usage:
        node = nodes.get(item["node"], {})
        item["slot_cost_estimate"] = round(
            item["seconds"]
            * float(node.get("hourly_cost", 0))
            / 3600
            / max(1, node.get("quick", 0) + node.get("fine", 0)),
            5,
        )
    try:
        d.queue().ping()
    except Exception:
        alerts.append("redis_offline")
    return dict(
        nodes=workers,
        usage_24h=usage,
        tasks_24h=tasks,
        tagging=tag_counts,
        taggers=taggers,
        tag_errors=label_errors,
        discovery_today=searches,
        alerts=alerts,
        undelivered=failed,
    )


def notify(alerts):
    url = os.getenv("ALERT_WEBHOOK")
    log.warning("alert %s", alerts)
    if url:
        if not url.startswith("https://"):
            raise ValueError("alert endpoint")
        with requests.Session() as http:
            http.trust_env = False
            r = http.post(
                url,
                json={"service": "3d-asset-service", "alerts": alerts},
                timeout=6,
                allow_redirects=False,
            )
            if not 200 <= r.status_code < 300:
                raise OSError("alert rejected")


def loop(stop):
    check = time.monotonic() + 45
    last = []
    prune = 0
    while not stop.is_set():
        try:
            if time.monotonic() >= prune:
                prune = time.monotonic() + 3600
                with d.db() as c:
                    c.execute("DELETE FROM discovery_daily WHERE day<CURRENT_DATE-29")
            if time.monotonic() >= check:
                check = time.monotonic() + 30
                try:
                    alerts = report()["alerts"]
                except Exception:
                    alerts = ["database_unavailable"]
                if alerts != last:
                    notify(alerts)
                    last = alerts
            if not deliver():
                stop.wait(1)
        except Exception as exc:
            log.error("ops %s", type(exc).__name__)
            stop.wait(4)
