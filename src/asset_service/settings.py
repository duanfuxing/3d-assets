"""Validate the same settings at deployment and process startup."""

import os
from urllib.parse import urlsplit


def service_url(value, *, legacy=False):
    url = urlsplit(value)
    if (
        not url.hostname
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
        or url.path not in ("", "/")
        or url.port == 0
        or any(c.isspace() for c in value)
    ):
        raise ValueError("invalid service URL")
    local = url.hostname in {"localhost", "127.0.0.1", "::1"}
    if legacy and not local:
        raise ValueError("legacy engine must be local")
    if url.scheme != "https" and not (url.scheme == "http" and local):
        raise ValueError("service requires TLS outside loopback")
    return value.rstrip("/")


def api_settings():
    E = os.environ
    if E.get("GEOMETRY_PROFILE", "full") not in ("full", "legacy"):
        raise RuntimeError("invalid GEOMETRY_PROFILE")
    if [
        int(E[k])
        for k in (
            "QUICK_STEPS",
            "FINE_STEPS",
            "QUICK_RESOLUTION",
            "FINE_RESOLUTION",
        )
    ] != [5, 15, 128, 256]:
        raise RuntimeError("configuration differs from active HY3D backend")
    if E.get("TAGGER_USE_SOURCE", "0") not in {"0", "1"}:
        raise ValueError("TAGGER_USE_SOURCE must be 0 or 1")
    for key in (
        "TASK_LEASE_SECONDS",
        "TASK_TIMEOUT_SECONDS",
        "TASK_MAX_ATTEMPTS",
        "TASK_QUEUE_LIMIT",
        "MAX_UPLOAD_BYTES",
        "MAX_IMAGE_PIXELS",
    ):
        if int(E.get(key, 1)) < 1:
            raise ValueError("invalid " + key)
    if int(E.get("TASK_HEARTBEAT_SECONDS", 10)) not in range(
        1, int(E.get("TASK_LEASE_SECONDS", 90))
    ):
        raise ValueError("heartbeat must be positive and shorter than lease")
