"""Read versioned public semantics. No inference or tenant data at query time."""

import hashlib
import json
from pathlib import Path
import re

from .semantic import CATALOG

FIELDS = (
    "name",
    "aliases",
    "appearance",
    "functions",
    "scenes",
    "interactions",
    "industries",
)
BUNDLED = Path(__file__).with_name("simready_zh.json")
CHECKSUM = "57fd041dfc049dcd972dea75577f83ad08a25d9e5948b6d75fb8c41d388e14e3"


def validate(values):
    if not isinstance(values, list) or len(values) != len(FIELDS) or not values[0]:
        raise ValueError("invalid label dimensions")
    if not all(
        isinstance(w, str) and re.fullmatch(r"[\u4e00-\u9fffA-Za-z0-9]{0,16}", w)
        for w in values
    ):
        raise ValueError("invalid label term")


def load_labels(ids, path=BUNDLED, checksum=CHECKSUM):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError("wrong public label checksum")
    pack = json.loads(data)
    items = pack["items"]
    if (
        pack["catalog"] != CATALOG
        or pack["fields"] != list(FIELDS)
        or set(items) != set(ids)
        or len(items) != len(ids)
    ):
        raise ValueError("public labels do not match catalog")
    for values in items.values():
        validate(values)
    return items


def structured(values):
    return {
        "name": values[0],
        **{k: [v] if v else [] for k, v in zip(FIELDS[1:], values[1:], strict=True)},
    }
