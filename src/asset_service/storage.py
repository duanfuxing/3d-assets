"""Only canonical object keys produced by this service can reach TOS."""

import hashlib
import os
import re
from urllib.parse import urlsplit

import tos
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

PREFIX = "3d-assets/"
NAME = r"[a-f0-9]{32}"
KEY = re.compile(
    rf"3d-assets/([a-z][a-z0-9_-]{{0,47}})/{NAME}/(source|{NAME})/(original\.(?:png|jpg|webp)|foreground\.png|model\.glb|thumbnail\.webp|views\.webp|metadata\.json)"
)
MIME = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "webp": "image/webp",
    "glb": "model/gltf-binary",
    "json": "application/json",
}


def checked(key):
    match = KEY.fullmatch(key)
    if not match or (match[2] == "source") != match[3].startswith(
        ("original.", "foreground.")
    ):
        raise ValueError("object outside asset namespace")
    return key


def is_source(key):
    # A tenant may itself be named "source". Only the version segment selects the ACL.
    return checked(key).split("/")[-2] == "source"


def location(tenant, asset, version, filename):
    return checked(f"{PREFIX}{tenant}/{asset}/{version}/{filename}")


def origin(host):
    u = urlsplit(host if "://" in host else "https://" + host)
    if (
        u.scheme != "https"
        or not u.hostname
        or u.path not in ("", "/")
        or u.query
        or u.fragment
        or u.username
        or u.password
    ):
        raise ValueError("invalid TOS host")
    return "https://" + u.netloc


class Store:
    def __init__(self):
        e = os.environ
        if e.get("TOS_PREFIX") != PREFIX or e.get("STORAGE_BACKEND") != "tos":
            raise ValueError(
                "TOS_PREFIX must equal 3d-assets/ and STORAGE_BACKEND must equal tos"
            )
        for k in (
            "TOS_BUCKET",
            "TOS_ENDPOINT",
            "TOS_REGION",
            "TOS_ACCESS_KEY_ID",
            "TOS_SECRET_ACCESS_KEY",
        ):
            if not e.get(k):
                raise ValueError("missing " + k)
        if not re.fullmatch("[a-fA-F0-9]{64}", e.get("TOS_SOURCE_KEY_HEX", "")):
            raise ValueError("missing TOS_SOURCE_KEY_HEX")
        self.cipher = AESGCM(bytes.fromhex(e["TOS_SOURCE_KEY_HEX"]))
        self.bucket = e["TOS_BUCKET"]
        service = origin(e["TOS_ENDPOINT"])
        if not re.fullmatch(r"https://tos-[a-z0-9-]+\.volces\.com", service):
            raise ValueError("unexpected TOS service host")
        self.base = origin(self.bucket + "." + urlsplit(service).netloc)
        self.cdn = origin(e.get("TOS_CDN_HOST") or self.base)
        self.client = tos.TosClientV2(
            e["TOS_ACCESS_KEY_ID"],
            e["TOS_SECRET_ACCESS_KEY"],
            service,
            e["TOS_REGION"],
            security_token=e.get("TOS_SECURITY_TOKEN") or None,
            connection_time=8,
            socket_timeout=30,
            max_retry_count=2,
        )

    def put(self, key, body):
        public = not is_source(key)
        raw = body
        if not public:
            nonce = os.urandom(12)
            body = nonce + self.cipher.encrypt(nonce, raw, key.encode())
        try:
            self.client.put_object(
                self.bucket,
                key,
                content=body,
                content_length=len(body),
                forbid_overwrite=True,
                content_type=MIME[key.rsplit(".", 1)[-1]]
                if public
                else "application/octet-stream",
                acl=tos.ACLType.ACL_Public_Read if public else tos.ACLType.ACL_Private,
            )
        except tos.exceptions.TosServerError as err:
            if err.status_code != 409:
                raise
        self.verify(key, raw)
        return {
            "key": key,
            "size": len(body),
            "sha256": hashlib.sha256(body).hexdigest(),
        }

    def verify(self, key, body):
        head = self.client.head_object(self.bucket, checked(key))
        if (
            head.content_length != len(body) + (28 if is_source(key) else 0)
            or self.get(key) != body
        ):
            raise IOError("TOS content mismatch")

    def get(self, key):
        data = self.client.get_object(self.bucket, checked(key)).read()
        if is_source(key):
            return self.cipher.decrypt(data[:12], data[12:], key.encode())
        return data

    def url(self, key, cdn=True):
        if is_source(key):
            raise ValueError("source is not public")
        return (self.cdn if cdn else self.base) + "/" + key

    def remove(self, key):
        self.client.delete_object(self.bucket, checked(key))
