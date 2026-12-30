"""Index existing preferred thumbnails with the API configuration, skipping deleted assets."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asset_service import db as d
from asset_service.discovery import require, save_vector
from asset_service.images import inspect_image
from asset_service.semantic import VERSION
from asset_service.storage import Store


def main():
    d.migrate()
    encoder = require().encoder
    store = Store()
    with d.db() as c:
        rows = c.execute(
            """SELECT a.id,v.id AS version,v.manifest->'files'->'thumbnail' AS thumb
        FROM assets a JOIN versions v ON a.preferred=v.id AND v.asset=a.id
        WHERE a.deleted IS NULL AND NOT EXISTS(SELECT 1 FROM asset_search s WHERE s.version=v.id AND s.encoder=%s)""",
            (VERSION,),
        ).fetchall()
    failures = 0
    for r in rows:
        try:
            meta = r["thumb"]
            body = store.get(meta["key"])
            if d.digest(body) != meta["sha256"]:
                raise ValueError("thumbnail checksum")
            vector = encoder.image(inspect_image(body)[0])
            with d.db() as c:
                if d.one(
                    c,
                    "SELECT id FROM assets WHERE id=%s AND preferred=%s AND deleted IS NULL FOR UPDATE",
                    r["id"],
                    r["version"],
                ):
                    save_vector(c, r["version"], vector)
        except Exception as exc:
            failures += 1
            print("failed", r["version"], type(exc).__name__)
    print("checked", len(rows), "failures", failures)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
