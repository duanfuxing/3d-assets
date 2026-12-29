"""Back up to a restricted local file and validate against a new temporary DB."""

import subprocess
import uuid
from pathlib import Path

base = Path("/var/lib/3d-asset-service")
home = base / "assetpg"
bin = base / "runtime/usr/lib/postgresql/14/bin"
lib = base / "runtime/usr/lib/x86_64-linux-gnu"


def command(name, *args, **kw):
    cmd = [
        "runuser",
        "-u",
        "assetpg",
        "--",
        "env",
        "LD_LIBRARY_PATH=" + str(lib),
        str(bin / name),
        "-h",
        str(home),
        "-p",
        "55432",
        *args,
    ]
    return subprocess.run(
        cmd, cwd=home, check=True, env={"PATH": "/usr/sbin:/usr/bin:/bin"}, **kw
    )


target = "qa_restore_" + uuid.uuid4().hex
dump = Path("var") / (target + ".dump")
with dump.open("xb") as file:
    command("pg_dump", "-Fc", "-d", "asset3d", stdout=file)
command("createdb", target)
try:
    with dump.open("rb") as file:
        command("pg_restore", "--exit-on-error", "-d", target, stdin=file)
    query = """SELECT count(*),count(*) FILTER (WHERE a.deleted IS NULL AND
        (v.manifest->'files'->'model'->>'key') LIKE '3d-assets/%')
        FROM versions v JOIN tasks t ON t.id=v.task JOIN assets a ON a.id=t.asset
        WHERE t.state='completed'"""

    def count(db):
        return command(
            "psql", "-XAt", "-d", db, "-c", query, capture_output=True, text=True
        ).stdout.strip()

    result = count(target)
    assert result == count("asset3d") and int(result.split("|")[1]) > 0
    print("verified backup", dump, dump.stat().st_size, result)
finally:
    command("dropdb", target)
