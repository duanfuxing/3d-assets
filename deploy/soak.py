"""Bounded continuous GPU verification. Only remove assets created by this run."""

import json
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, "deploy")
import requests
from verify import base, check, req, send

check()
img = Path("../hydual/samples/demo.png").read_bytes()


def monitor():
    resp = requests.get(
        base + "/ops/status",
        headers={"Authorization": "Bearer " + os.environ["OPS_TOKEN"]},
        timeout=10,
    )
    assert resp.status_code == 200
    return resp.json()


def job(mode):
    start = time.monotonic()
    t = send(img, uuid.uuid4().int % 2000000000, mode=mode, name="QA continuous")
    assert not t["reused"]
    for _ in range(360):
        r = req("tasks/" + t["task_id"])
        if r["state"] in ("failed", "cancelled", "completed"):
            break
        time.sleep(0.5)
    assert r["state"] == "completed", r["error"]
    req("assets/" + t["asset_id"], "DELETE")
    return round(time.monotonic() - start, 3)


with (
    ThreadPoolExecutor(3) as pool,
    open("var/soak-" + uuid.uuid4().hex[:8] + ".jsonl", "x") as out,
):
    for k in range(20):
        futures = [pool.submit(job, m) for m in ("quick", "quick", "fine")]
        samples = []
        while not all(f.done() for f in futures):
            info = monitor()
            samples.append(info["nodes"][0]["telemetry"].get("used_mib", 0))
            time.sleep(1)
        times = [f.result() for f in futures]
        row = dict(round=k, elapsed=times, used_mib=max(samples), alerts=info["alerts"])
        print(json.dumps(row), file=out, flush=True)
        print(row, flush=True)
