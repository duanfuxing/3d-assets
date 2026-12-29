"""Bootstrap two isolated, loopback-only services for the single GPU test host."""

import hashlib
import os
import pwd
import shutil
import socket
import subprocess as sp
import time
from pathlib import Path as P
from urllib.parse import urlsplit

import psycopg
import redis

pg = urlsplit(os.environ["DATABASE_URL"])
rd = urlsplit(os.environ["REDIS_URL"])
assert (
    pg.hostname == rd.hostname == "127.0.0.1" and pg.port == 55432 and rd.port == 56379
)
assert pg.username == "asset3d" and pg.path == "/asset3d"
assert all(p and p.isalnum() and len(p) >= 32 for p in (pg.password, rd.password))
base = P("/var/lib/3d-asset-service")
runtime = base / "runtime"
base.mkdir(exist_ok=True)
base.chmod(0o711)
if not runtime.exists():
    shutil.copytree("var/runtime", runtime, symlinks=True)
    sp.run(["chmod", "-R", "a+rX", str(runtime)], check=True)
pgbin = runtime / "usr/lib/postgresql/14/bin"
lib = runtime / "usr/lib/x86_64-linux-gnu"


def home(name):
    path = base / name
    try:
        u = pwd.getpwnam(name)
    except KeyError:
        sp.run(
            ["useradd", "-r", "-M", "-d", str(path), "-s", "/usr/sbin/nologin", name],
            check=True,
        )
        u = pwd.getpwnam(name)
    assert u.pw_dir == str(path) and u.pw_uid > 0
    path.mkdir(exist_ok=True)
    path.chmod(0o700)
    os.chown(path, u.pw_uid, u.pw_gid)
    return path


def run(who, args, stdin=None):
    cmd = [
        "runuser",
        "-u",
        who,
        "--",
        "env",
        "LD_LIBRARY_PATH=" + str(lib),
        "LANG=C.UTF-8",
    ] + [str(x) for x in args]
    return sp.run(
        cmd,
        input=stdin,
        cwd=base / who,
        text=True,
        check=True,
        env={"PATH": "/usr/sbin:/usr/bin:/bin"},
    )


def open_port(port):
    with socket.socket() as s:
        return not s.connect_ex(("127.0.0.1", port))


p = home("assetpg")
r = home("assetrd")
if not (p / "pg/PG_VERSION").exists():
    if open_port(pg.port):
        raise RuntimeError("port busy")
    run(
        "assetpg",
        [
            pgbin / "initdb",
            "-D",
            "pg",
            "--auth-local=peer",
            "--auth-host=scram-sha-256",
            "--locale=C.UTF-8",
            "--encoding=UTF8",
        ],
    )
if not open_port(pg.port):
    run(
        "assetpg",
        [
            pgbin / "pg_ctl",
            "-D",
            "pg",
            "-o",
            f"-h 127.0.0.1 -p 55432 -k {p}",
            "-l",
            "pg.log",
            "-w",
            "start",
        ],
    )
sql = """SET password_encryption='scram-sha-256';
SELECT 'CREATE ROLE asset3d LOGIN' WHERE NOT EXISTS(SELECT FROM pg_roles WHERE rolname='asset3d')\\gexec
SELECT 'CREATE DATABASE asset3d OWNER asset3d' WHERE NOT EXISTS(SELECT FROM pg_database WHERE datname='asset3d')\\gexec
"""
run(
    "assetpg",
    [
        pgbin / "psql",
        "-X",
        "-h",
        p,
        "-p",
        "55432",
        "-d",
        "postgres",
        "-v",
        "ON_ERROR_STOP=1",
    ],
    sql + "ALTER ROLE asset3d PASSWORD '" + pg.password + "';\n",
)
if not open_port(rd.port):
    digest = hashlib.sha256(rd.password.encode()).hexdigest()
    config = f"""bind 127.0.0.1
port 56379
protected-mode yes
user default on #{digest} ~asset3d:* +@all -@dangerous +ping +info
appendonly yes
daemonize yes
pidfile {r}/redis.pid
logfile {r}/redis.log
dir {r}
"""
    run("assetrd", [runtime / "usr/bin/redis-server", "-"], config)
    time.sleep(1)
with psycopg.connect(pg.geturl()) as c:
    print(c.execute("select current_database(),current_user").fetchone())
print("redis", redis.Redis.from_url(rd.geturl()).ping())
