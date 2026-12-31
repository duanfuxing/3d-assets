"""Server-owned principals. Configured values never originate in an HTTP request."""

import hmac
import json
import os
import re
from contextvars import ContextVar
from urllib.parse import urlsplit

E = os.environ
node_context = ContextVar("worker_id", default=None)
tenant_pattern = re.compile(r"[a-z][a-z0-9_-]{0,47}")


def clients():
    return json.loads(E.get("CLIENTS_JSON") or "{}") or {
        "main": {"tokens": [E["API_KEY"]]}
    }


def nodes():
    return json.loads(E.get("NODES_JSON") or "{}") or {
        E.get("WORKER_ID", "gpu-1"): {
            "tokens": [E["WORKER_TOKEN"]],
            "quick": int(E.get("QUICK_CONCURRENCY", 2)),
            "fine": int(E.get("FINE_CONCURRENCY", 1)),
        }
    }


def quota(tenant, key, default):
    if not E.get("CLIENTS_JSON"):
        return default
    return int(clients().get(tenant, {}).get(key, default))


def validate():
    seen = set()
    for group, entries in [("client", clients()), ("node", nodes())]:
        for name, entry in entries.items():
            if not tenant_pattern.fullmatch(name) or name in (
                "accept",
                "checks",
                "backups",
            ):
                raise ValueError("invalid principal")
            if not isinstance(entry.get("tokens"), list) or not entry["tokens"]:
                raise ValueError("no tokens")
            for token in entry["tokens"]:
                if (
                    not isinstance(token, str)
                    or len(token) < 24
                    or token in seen
                    or any(c.isspace() for c in token)
                ):
                    raise ValueError("short or duplicate token")
                seen.add(token)
            if group == "node":
                if not (
                    type(entry.get("quick", 0)) is int
                    and type(entry.get("fine", 0)) is int
                    and 0 <= entry.get("quick", 0) <= 2
                    and 0 <= entry.get("fine", 0) <= 1
                    and entry.get("quick", 0) + entry.get("fine", 0) > 0
                ):
                    raise ValueError("capacity")
                if not 0 <= float(entry.get("hourly_cost", 0)) <= 100000:
                    raise ValueError("hourly_cost")
            else:
                for key in ("queue", "daily", "per_minute"):
                    if type(entry.get(key, 1)) is not int or entry.get(key, 1) < 1:
                        raise ValueError(key)
                if entry.get("webhook"):
                    u = urlsplit(entry["webhook"])
                    if (
                        u.scheme != "https"
                        or not u.hostname
                        or u.username
                        or u.password
                        or u.fragment
                        or len(entry.get("secret", "")) < 24
                    ):
                        raise ValueError("webhook configuration")
    tagger = E.get("TAGGER_TOKEN")
    if tagger and (
        len(tagger) < 24
        or tagger in seen
        or tagger == E.get("OPS_TOKEN")
        or any(t.isspace() for t in tagger)
    ):
        raise ValueError("invalid tagger token")
    if E.get("OPS_TOKEN") and (E["OPS_TOKEN"] in seen or len(E["OPS_TOKEN"]) < 24):
        raise ValueError("ops token")


def identify(value, group):
    if value:
        for name, entry in group.items():
            for token in entry["tokens"]:
                if hmac.compare_digest(value.encode(), ("Bearer " + token).encode()):
                    return name
    return None
