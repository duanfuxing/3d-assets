"""Isolated restart exercise. Only run when the service is idle."""

import runpy
import sys

sys.path.insert(0, "deploy")
import time
import uuid
from pathlib import Path

from verify import check, files, req, send, wait

from asset_service import db as d

check()
with d.db() as c:
    assert not d.one(
        c, "SELECT id FROM tasks WHERE state NOT IN ('completed','cancelled','failed')"
    )


def manage(action):
    sys.argv[1] = action
    runpy.run_path("deploy/manage.py", run_name="__main__")


img = Path("../hydual/samples/demo.png").read_bytes()
seed = uuid.uuid4().int % 1000000000
t = send(img, seed, "fine", 1.17, "恢复验收")
assert not t["reused"]
with d.db() as c:
    for _ in range(100):
        x = d.owned(c, "tasks", "main", t["task_id"])
        if x["upstream"]:
            break
        time.sleep(0.1)
    assert x["upstream"]
    print("stopping during", x["state"], x["id"], flush=True)
try:
    manage("stop")
    manage("api")
    assert req("tasks/" + t["task_id"])["asset_id"] == t["asset_id"]
    files(req("assets/" + Path("var/demo.id").read_text().strip()))
    other = send(img, seed + 1, "quick", 0.25, "取消验收")
    assert not other["reused"]
    assert req("tasks/" + other["task_id"] + "/cancel", "POST")["state"] == "cancelled"
    retry = req("tasks/" + other["task_id"] + "/retry", "POST")
    assert (
        retry["task_id"] != other["task_id"] and retry["asset_id"] == other["asset_id"]
    )
finally:
    manage("start")
assert wait(retry)["state"] == "completed"
r = wait(t)
assert r["state"] == "completed"
with d.db() as c:
    restored = d.owned(c, "tasks", "main", t["task_id"])
    assert restored["generation"] == 2 and restored["upstream"] == x["upstream"]
    assert (
        d.one(c, "SELECT count(*) n FROM versions WHERE task=%s", t["task_id"])["n"]
        == 1
    )
print("recovered same job, generation 2, one publication", flush=True)
for a in [t["asset_id"], other["asset_id"]]:
    req("assets/" + a, "DELETE")
    req("assets/" + a, expected=(404,))
