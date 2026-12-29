"""Run real end-to-end jobs. Only delete newly created QA assets."""

import io
import json
import subprocess
import sys
import threading
import time

sys.path.insert(0, "deploy")
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import PngImagePlugin
from verify import check, req, send

from asset_service import db as d
from asset_service.images import Image, encode, inspect_image, np, render, trimesh

sample = Path("../hydual/samples/demo.png").read_bytes()
im = inspect_image(sample)[0]
check()


def unique():
    info = PngImagePlugin.PngInfo()
    info.add_text("qa", uuid.uuid4().hex)
    stream = io.BytesIO()
    im.save(stream, "PNG", pnginfo=info)
    return stream.getvalue()


def props():
    def box(ext, pos):
        return trimesh.creation.box(ext).apply_translation(pos)

    def ring(r, pos):
        return trimesh.creation.torus(
            major_radius=r, minor_radius=0.045
        ).apply_translation(pos)

    def cyl(r, h, y):
        return (
            trimesh.creation.cylinder(radius=r, height=h)
            .apply_transform(
                trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])
            )
            .apply_translation((0, y, 0))
        )

    legs = [
        box((0.045, 0.68, 0.045), (x, 0.34, z))
        for x in (-0.48, 0.48)
        for z in (-0.29, 0.29)
    ]
    for i, parts in enumerate(
        (
            legs + [box((1.1, 0.08, 0.74), (0, 0.72, 0))],
            [
                ring(0.42, (0, 0.56, 0)),
                box((0.63, 0.1, 0.38), (0, 0.05, 0)),
                cyl(0.04, 0.1, 0.12),
            ],
            [cyl(0.3, 0.68, 0.34), ring(0.17, (0.32, 0.36, 0))],
            [cyl(0.26, 0.08, 0.04), cyl(0.03, 0.74, 0.4), cyl(0.35, 0.38, 0.83)],
            legs
            + [box((1.1, 0.1, 0.75), (0, 0.7, 0)), box((1.1, 0.6, 0.1), (0, 1, 0.32))],
        )
    ):
        image = render(trimesh.util.concatenate(parts), -20, 512)
        arr = np.array(image)
        mask = (arr == [232, 237, 243]).all(-1)
        if i == 4:
            y, x = np.indices(mask.shape)
            arr[mask] = np.stack(
                [
                    105 + 30 * np.cos(x / 22),
                    140 + 25 * np.sin(y / 12),
                    144 + 50 * np.sin(x / 30 + y / 20),
                ],
                -1,
            )[mask]
            image = Image.fromarray(arr)
        if i == 3:
            arr[~mask] = np.maximum(arr[~mask], 212)
            image = Image.fromarray(arr)
        if i in (0, 1, 3):
            image.putalpha(Image.fromarray((~mask).astype("uint8") * 255))
        yield encode(image, ["PNG", "WEBP", "JPEG", "PNG", "JPEG"][i])


def monitor():
    while not stop.wait(0.5):
        try:
            raw = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.used,utilization.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            gpu.append(list(map(int, raw.strip().split(","))))
        except Exception:
            pass


def job(m, body, h):
    ts = time.monotonic()
    t = send(body, 42, m, h, "QA-" + run)
    assert not t["reused"]
    received = time.monotonic()
    for _ in range(600):
        r = req("tasks/" + t["task_id"])
        if r["state"] in d.DONE:
            break
        time.sleep(0.35)
    end = time.monotonic()
    with d.db() as c:
        result = c.execute(
            "SELECT state,at FROM task_events WHERE task=%s ORDER BY id",
            (t["task_id"],),
        ).fetchall()
    stages = {
        a["state"]: round((b["at"] - a["at"]).total_seconds(), 3)
        for a, b in zip(result, result[1:])
    }
    row = {
        "task": t["task_id"],
        "mode": m,
        "state": r["state"],
        "error": r["error"],
        "intake": round(received - ts, 3),
        "elapsed": round(end - ts, 3),
        "stages": stages,
        "quality": (r["result"] or {}).get("quality"),
    }
    if r["state"] in d.DONE:
        req("assets/" + t["asset_id"], "DELETE")
    return row


run = uuid.uuid4().hex[:12]
stop = threading.Event()
gpu = []
threading.Thread(target=monitor, daemon=True).start()
print("run", run, "sample sha256", d.digest(sample), flush=True)
with open("var/benchmark-" + run + ".jsonl", "x") as log, ThreadPoolExecutor(6) as pool:
    for q, f, n in [
        (1, 0, 5),
        (0, 1, 3),
        (2, 0, 3),
        (1, 1, 3),
        (2, 1, 3),
        (3, 1, 3),
        (2, 2, 3),
        (4, 1, 1),
    ]:
        combo = f"{q}+{f}"
        start = time.monotonic()
        rows = []
        gpu.clear()
        for i in range(n):
            bodies = list(props()) if q == 4 else [unique() for _ in range(q + f)]
            modes = ["quick"] * q + ["fine"] * f
            tasks = [
                pool.submit(job, m, b, [0.25, 0.65, 1.17][k % 3])
                for k, (m, b) in enumerate(zip(modes, bodies))
            ]
            for task in tasks:
                row = task.result()
                rows.append(row)
                print(json.dumps(dict(combo=combo, **row)), file=log, flush=True)
        print(
            combo,
            len(rows),
            sum(r["state"] == "completed" for r in rows),
            round(time.monotonic() - start, 2),
            max(gpu or [[0]])[0],
            [(r["state"], r["error"]) for r in rows if r["error"]],
            flush=True,
        )
stop.set()
