import hashlib
import os
import time
from pathlib import Path

import requests

base = "http://127.0.0.1:" + os.environ["API_PORT"]


def req(path, method="GET", expected=(200, 202), idem=None, **kwargs):
    headers = {"Authorization": "Bearer " + os.environ["API_KEY"]}
    if idem:
        headers["Idempotency-Key"] = idem
    r = requests.request(
        method,
        base + "/v1/" + path,
        headers=headers,
        timeout=80,
        allow_redirects=False,
        **kwargs,
    )
    assert r.status_code in expected, (
        path,
        r.status_code,
        r.text[:90]
        if r.headers.get("content-type", "").startswith("application/json")
        else "",
    )
    return r.json()


def check():
    assert requests.get(base + "/v1/tasks", timeout=5).status_code == 401
    assert (
        requests.post(base + "/internal/claim?mode=quick", timeout=5).status_code == 401
    )
    assert req("health")["ready"]
    assert {m["mode"] for m in req("models")} == set(
        req("queue")["mode_lanes"]
    ) and req("queue")["workers"] >= 1
    print(
        "API ready",
        req("queue")["capacity"],
        len(req("openapi.json")["paths"]),
        "paths",
        flush=True,
    )
    req("tasks?mode=quick")
    req("assets")
    if Path("var/demo.id").exists():
        asset_id = Path("var/demo.id").read_text().strip()
        demo = req("assets/" + asset_id, expected=(200, 404))
        if "versions" in demo:
            files(demo)
            for v in demo["versions"]:
                print(v["mode"], v["urls"]["model"], v["urls"]["views"])


def wait(t):
    seen = ""
    for _ in range(420):
        r = req(t["status_url"][4:])
        if r["state"] != seen:
            seen = r["state"]
            print(t["task_id"][:8], seen, r["error"], flush=True)
        if seen in ("completed", "failed", "cancelled"):
            return r
        time.sleep(0.5)
    raise RuntimeError("timeout")


def send(
    data, seed, mode="quick", height=0.65, name="验收", idem=None, expected=(200, 202)
):
    return req(
        "tasks",
        "POST",
        expected,
        idem,
        files={"image": ("source", data)},
        data={"mode": mode, "seed": seed, "name": name, "height_m": height},
    )


def files(a):
    for v in a["versions"]:
        assert set(v["urls"]) == {"model", "thumbnail", "views", "metadata"}
        for k, url in v["urls"].items():
            m = v["manifest"]["files"][k]
            assert (
                url.startswith("https://") and "/3d-assets/" in url and "?" not in url
            )
            r = requests.get(url, timeout=40)
            assert (
                r.status_code == 200
                and hashlib.sha256(r.content).hexdigest() == m["sha256"]
            ), (k, r.status_code, len(r.content), m["size"])
            if k == "metadata":
                assert r.json()["version_id"] == v["id"]
            if k == "model":
                assert r.content[:4] == b"glTF"
            if k in ("views", "thumbnail"):
                assert r.content[8:12] == b"WEBP"
        print("assets verified", v["mode"], v["manifest"]["quality"], flush=True)


if __name__ == "__main__":
    check()
