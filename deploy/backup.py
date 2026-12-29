"""Encrypted PostgreSQL backups to a dedicated, optionally remote mounted directory."""

import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from asset_service.operations import notify

E = os.environ
MAGIC = b"asset3d-pg-v1\0"


def pg():
    u = urlsplit(E["DATABASE_URL"])
    values = dict(
        PATH=E["PATH"],
        PGHOST=u.hostname or "localhost",
        PGDATABASE=unquote(u.path[1:]),
        PGPORT=str(u.port or 5432),
        PGUSER=unquote(u.username or ""),
        PGPASSWORD=unquote(u.password or ""),
        PGCONNECT_TIMEOUT="8",
    )
    for key in ("sslmode", "sslrootcert", "sslcert", "sslkey"):
        opt = "PG" + key.upper()
        if opt in E:
            values[opt] = E[opt]
        if key in parse_qs(u.query):
            values[opt] = parse_qs(u.query)[key][0]
    if "LD_LIBRARY_PATH" in E:
        values["LD_LIBRARY_PATH"] = E["LD_LIBRARY_PATH"]
    return values


def key():
    k = bytes.fromhex(E["BACKUP_KEY_HEX"])
    if len(k) != 32:
        raise ValueError("BACKUP_KEY_HEX")
    return algorithms.AES(k)


def encrypt(source, out):
    nonce = os.urandom(12)
    cipher = Cipher(key(), modes.GCM(nonce)).encryptor()
    cipher.authenticate_additional_data(MAGIC)
    out.write(MAGIC + nonce)
    while chunk := source.read(1048576):
        out.write(cipher.update(chunk))
    out.write(cipher.finalize() + cipher.tag)


def decrypt(path, out):
    with path.open("rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError("bad archive")
        nonce = f.read(12)
        start = f.tell()
        remain = f.seek(-16, 2) - start
        tag = f.read(16)
        f.seek(start)
        cipher = Cipher(key(), modes.GCM(nonce, tag)).decryptor()
        cipher.authenticate_additional_data(MAGIC)
        while remain > 0:
            chunk = f.read(min(1048576, remain))
            if not chunk:
                raise ValueError("short archive")
            remain -= len(chunk)
            out.write(cipher.update(chunk))
        out.write(cipher.finalize())


def dump():
    folder = Path(E["BACKUP_DIR"])
    if not folder.is_dir():
        raise ValueError("backup mount missing")
    basename = (
        "asset3d-"
        + time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        + "-"
        + uuid.uuid4().hex
    )
    partial = folder / (basename + ".partial")
    target = folder / (basename + ".pgenc")
    try:
        key()
        with (
            partial.open("xb") as file,
            subprocess.Popen(
                ["pg_dump", "--no-password", "--no-owner", "-Fc"],
                stdout=subprocess.PIPE,
                env=pg(),
            ) as p,
        ):
            encrypt(p.stdout, file)
            file.flush()
            os.fsync(file.fileno())
            if p.wait():
                raise OSError("pg_dump failed")
        with open(os.devnull, "wb") as sink:
            decrypt(partial, sink)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    days = max(2, int(E.get("BACKUP_KEEP_DAYS", 14)))
    for f in folder.glob(
        "asset3d-????????T??????Z-????????????????????????????????.pgenc"
    ):
        if (
            f.is_file()
            and not f.is_symlink()
            and f.stat().st_mtime < time.time() - 86400 * days
        ):
            f.unlink()
    print(target.name, flush=True)
    return target


if __name__ == "__main__":
    os.umask(0o077)
    try:
        if len(sys.argv) == 4 and sys.argv[1] == "decrypt":
            dest = Path(sys.argv[3])
            with dest.open("xb") as out:
                try:
                    decrypt(Path(sys.argv[2]), out)
                except BaseException:
                    dest.unlink(missing_ok=True)
                    raise
        elif len(sys.argv) == 1:
            dump()
        else:
            raise SystemExit("backup.py [decrypt INPUT NEW_DUMP]")
    except Exception:
        notify(["backup_failed"])
        raise
