"""Live two-hour acceptance run. Requires the isolated production_check schema."""

import json
import os
from pathlib import Path
import subprocess
import time

from asset_service import db as d


def run(call, api, one, two, eventually):
    sample = Path(os.environ["QA_SAMPLE"]).read_bytes()
    started = time.monotonic()
    peak = 0

    def elapsed():
        return int(time.monotonic() - started)

    def snapshot(c):
        nonlocal peak
        used = int(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--id=0",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            ).strip()
        )
        peak = max(peak, used)
        row = c.execute("""SELECT count(*) AS submitted,
            count(*) FILTER (WHERE t.state='completed') AS generated,
            count(*) FILTER (WHERE j.state='completed') AS tagged,
            count(*) FILTER (WHERE t.state IN ('failed','cancelled') OR j.state='failed') AS failed,
            sum(t.failures) AS retries,sum(greatest(j.attempts-1,0)) AS tag_retries
            FROM tasks t LEFT JOIN versions v ON v.task=t.id LEFT JOIN asset_tagging j ON j.version=v.id""").fetchone()
        print(
            json.dumps(
                dict(
                    seconds=elapsed(),
                    gpu_mib=used,
                    peak_mib=peak,
                    submitted=row[0],
                    generated=row[1],
                    tagged=row[2],
                    failed=row[3],
                    retries=row[4],
                    tag_retries=row[5],
                )
            ),
            flush=True,
        )
        return row[2] + row[3] == row[0]

    with d.psycopg.connect(api["DATABASE_URL"], autocommit=True) as c:
        try:
            for group in range(70):
                for idx, mode in enumerate(
                    ("quick", "quick", "hd" if group % 2 else "fine")
                ):
                    job = call(
                        "/v1/tasks",
                        one,
                        "POST",
                        202,
                        data={
                            "mode": mode,
                            "seed": 1234 + group * 3 + idx,
                            "name": "热水壶",
                        },
                        files={"image": ("kettle.png", sample, "image/png")},
                    )
                    assert not job["reused"]
                    if group % 10 == 0:
                        call(job["status_url"], two, code=404)
                deadline = min(7200, (group + 1) * 103)
                while elapsed() < deadline:
                    snapshot(c)
                    time.sleep(max(0, min(15, deadline - elapsed())))
            while not snapshot(c):
                if elapsed() > 9600:
                    raise RuntimeError("drain timed out")
                time.sleep(15)
            metrics = c.execute("""SELECT t.mode,count(*),
             round(percentile_cont(0.5) WITHIN GROUP (ORDER BY extract(epoch FROM t.finished-t.created))::numeric,2),
             round(percentile_cont(0.95) WITHIN GROUP (ORDER BY extract(epoch FROM t.finished-t.created))::numeric,2),
             round(percentile_cont(0.95) WITHIN GROUP (ORDER BY extract(epoch FROM j.updated-v.created))::numeric,2),
             count(*) FILTER(WHERE j.state='completed' AND j.model='Qwen3-VL-4B-Instruct-FP8/v2'),
             count(*) FILTER(WHERE array_to_string(j.keywords,',') LIKE '%壶%')
             FROM tasks t LEFT JOIN versions v ON v.task=t.id LEFT JOIN asset_tagging j ON j.version=v.id GROUP BY t.mode""").fetchall()
            print("mode,count,p50,p95,tag_p95,fp8,kettle", metrics, flush=True)
            assert sum(m[5] for m in metrics) == 210 and elapsed() >= 7200
        finally:
            for (key,) in c.execute(
                "SELECT id FROM assets WHERE deleted IS NULL"
            ).fetchall():
                call("/v1/assets/" + key, one, "DELETE", 202)
            eventually(
                lambda: not c.execute(
                    "SELECT 1 FROM objects WHERE removed IS NULL LIMIT 1"
                ).fetchone(),
                attempts=4800,
            )
            print("QA objects removed", flush=True)
