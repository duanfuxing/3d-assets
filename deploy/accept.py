import sys

sys.path.insert(0, "deploy")
import uuid
from pathlib import Path

from verify import check, files, req, send, wait

from asset_service import db as d

check()
seed = uuid.uuid4().int % 1000000000
k = uuid.uuid4().hex
img = Path("../hydual/samples/demo.png").read_bytes()
send(b"not_an_image", seed, expected=(422,))
send(img, seed, height=0, expected=(422,))
send(b"x" * (10485760 + 1), seed, expected=(413,))
t = send(img, seed, idem=k)
assert not t["reused"]
a = t["asset_id"]
print("asset", a, flush=True)
assert send(img, seed, idem=k)["task_id"] == t["task_id"]
send(img, seed + 1, idem=k, expected=(409,))
quick = wait(t)
assert quick["state"] == "completed"
assert send(img, seed)["reused"]
f = req("assets/" + a + "/refine", "POST")
assert f["asset_id"] == a
assert req("assets/" + a)["versions"][0]["mode"] == "quick"
fine = wait(f)
assert fine["state"] == "completed"
asset = req("assets/" + a)
assert (
    len(asset["versions"]) == 2 and asset["preferred"] == fine["result"]["version_id"]
)
files(asset)
with d.db() as c:
    assert (
        d.one(
            c, "SELECT count(*) n FROM objects WHERE asset=%s AND gc_after IS NULL", a
        )["n"]
        == 10
    )
print("verified", a, flush=True)
Path("var/demo.id").write_text(a)
