import sys
import uuid

import requests

from asset_service.storage import Store, location


def safe(exc):
    print(
        "FAILED",
        type(exc).__name__,
        getattr(exc, "status_code", ""),
        getattr(exc, "code", ""),
    )


s = None
wrote = False
phase = "config"
try:
    s = Store()
    key = location("checks", uuid.uuid4().hex, uuid.uuid4().hex, "metadata.json")
    body = b'{"probe":"3d-assets"}'
    phase = "put"
    s.put(key, body)
    wrote = True
    for cdn in (False, True):
        phase = "cdn" if cdn else "origin"
        r = requests.get(s.url(key, cdn), timeout=20, allow_redirects=False)
        print(phase, r.status_code, r.content == body, flush=True)
        if not r.ok or r.content != body:
            raise ValueError("anonymous read failed")
except Exception as exc:
    print(phase)
    safe(exc)
    sys.exit(1)
finally:
    if s and phase != "config":
        try:
            s.remove(key)
            print("probe removed")
        except Exception as exc:
            print("check cleanup", key)
            safe(exc)
            sys.exit(2)
# Probe a harmless source, never send a user upload to the public CDN for this check.
key = location("checks", uuid.uuid4().hex, "source", "original.png")
try:
    s.put(key, b"private-read-check")
    for host in (s.base, s.cdn):
        r = requests.get(host + "/" + key, timeout=15, allow_redirects=False)
        assert r.status_code in (200, 403, 404)
        if r.status_code == 200:
            assert (
                b"private-read-check" not in r.content
                and len(r.content) == len(b"private-read-check") + 28
            )
        print("source read status", r.status_code, "plaintext not exposed")
finally:
    s.remove(key)
