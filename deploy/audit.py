"""Scan the deployed allowlist and application logs for configured secrets."""

import os
from pathlib import Path
from urllib.parse import urlsplit

from asset_service import db as d

values = [
    os.environ.get(k)
    for k in (
        "API_KEY",
        "OPS_TOKEN",
        "WORKER_TOKEN",
        "TOS_ACCESS_KEY_ID",
        "TOS_SECRET_ACCESS_KEY",
        "TOS_SECURITY_TOKEN",
        "TOS_SOURCE_KEY_HEX",
        "HY3D_API_TOKEN",
    )
]
values.extend(urlsplit(os.environ[k]).password for k in ("DATABASE_URL", "REDIS_URL"))
targets = [
    f
    for root in ("src", "deploy", "web", "scripts", "tests", "docs", "var/log")
    for f in Path(root).rglob("*")
    if f.is_file() and f.suffix != ".pyc"
]
targets += [Path("README.md"), Path(".env.example")]
assert not Path(".env").exists()
for f in targets:
    b = f.read_bytes()
    assert not any(s.encode() in b for s in values if s), str(f)
print("secret scan passed", len(targets), "files")
with d.db() as c:
    assert not d.one(c, "SELECT 1 FROM objects WHERE key NOT LIKE '3d-assets/%%'")
    print(
        "registry OK",
        c.execute(
            "SELECT count(*) AS published FROM versions v JOIN assets a ON a.id=v.asset WHERE a.deleted IS NULL"
        ).fetchone(),
    )
