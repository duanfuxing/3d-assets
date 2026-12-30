import json
import statistics
import subprocess
from pathlib import Path

from asset_service import db as d

with d.db() as c:
    for name, sql in {
        "tasks": "select mode,state,count(*) n from tasks group by mode,state",
        "objects": "select count(*) filter(where removed is null and gc_after is null) live,count(*) filter(where removed is null and gc_after is not null) pending,count(*) filter(where removed is not null) cleaned from objects",
        "errors": "select code,count(*) n from task_events where code is not null group by code",
        "workers": "select count(*) n from workers where seen>now()-interval '40 seconds'",
        "duplicates": "select count(*)-count(distinct task) n from requests",
    }.items():
        print(name, c.execute(sql).fetchall())
print("redis", d.queue().ping())
subprocess.run(
    ["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv"]
)
for f in sorted(Path("var").glob("benchmark-*.jsonl"))[-1:]:
    rows = [json.loads(line) for line in f.read_text().splitlines()]
    print(
        "benchmark",
        f,
        len(rows),
        "warnings",
        sum(bool((r["quality"] or {}).get("warnings")) for r in rows),
    )
    for k in sorted(set((r["combo"], r["mode"]) for r in rows)):
        group = [
            r
            for r in rows
            if k == (r["combo"], r["mode"]) and r["state"] == "completed"
        ]
        labels = [
            "intake",
            "queued",
            "preprocessing",
            "generating",
            "postprocessing",
            "uploading",
            "elapsed",
        ]
        print(
            *k,
            len(group),
            *(
                round(
                    statistics.median(
                        r.get(label, r["stages"].get(label, 0)) for r in group
                    ),
                    2,
                )
                for label in labels
            ),
        )
    for r in rows[-5:]:
        print(r["task"][:8], r["state"], (r["quality"] or {}).get("warnings"))
