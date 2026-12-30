"""Geometry presets and physical worker lanes shared by API and inference."""

from typing import Literal

Mode = Literal["quick", "fine", "hd"]
PRESETS = {"quick": (5, 128), "fine": (15, 256), "hd": (15, 384)}
FULL_PIPELINE = "hydual-2-u2netp-1-full"
LEGACY_PIPELINE = "hydual-1-u2netp-1"
MAX_MODEL_BYTES = 128 * 1024 * 1024
MAX_TRIANGLES = 4_000_000
MAX_FOREGROUND_BYTES = 12 * 1024 * 1024


def lane(mode):
    return "fine" if mode == "hd" else mode


def modes_for_lane(mode):
    return ["fine", "hd"] if lane(mode) == "fine" else ["quick"]
