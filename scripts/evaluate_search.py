"""Measure public-library retrieval locally. Never submit generation or write the DB."""

import argparse
import io
import json
import os
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asset_service import discovery

# Expected object families, not a claim that every modifier is represented.
QUERIES = {
    "帮我找一把办公椅": "chair_office",
    "电脑椅": "chair_office",
    "黑色办公椅": "chair_office_amf_black",
    "烧水壶": "kettle",
    "一盏台灯": "lamp_table",
    "电脑显示器": "computer_monitor",
    "一张书桌": "desk_",
    "咖啡杯": "mug",
    "电冰箱": "refrigerator",
    "叉车": "forklift",
    "垃圾桶": "trashcan",
    "医药箱": "firstaidkit",
    "沙发": "sofa",
    "鼠标": "computer_mouse",
    "灭火器": "fireextinguisher",
    "键盘": "keyboard",
    "微波炉": None,
    "矿泉水瓶": "bottledwater",
    "一张餐桌": None,
    "会议室里用的椅子": "chair_office",
    "可以烧水的厨房电器": "kettle",
    "红色的灭火器": "fireextinguisher",
    "坐着打游戏的椅子": "chair_office",
    "芭蕾舞鞋": None,
    "魔法飞毯": None,
    "月球基地的反重力摩托车": None,
    "火星上的独角兽": None,
    "不存在的道具xyz": None,
}


DETAIL_QUERIES = {
    "火花塞": "enginecomponent_spark_plug",
    "曲轴": "enginecomponent_crankshaft",
    "凸轮轴": "enginecomponent_camshaft",
    "机油滤清器": "enginecomponent_oil_filter",
    "正时链条": "enginecomponent_timing_chain",
    "活塞": "enginecomponent_cylinder_piston",
    "车门": "bodypart_door",
    "后视镜": "bodypart_car_",
    "雨刮器": "bodypart_wiper_blades",
    "保险杠": "bodypart_bumper",
    "车灯": "bodypart_headlight",
    "空气压缩机": "equipment_aircompressor",
    "台虎钳": "equipment_bench_vise",
    "警报器": "equipment_alarm_siren",
    "斜口钳": "handtool_pliers_diagonal_cutting",
    "卡簧钳": "handtool_pliers_circlip",
    "眼镜": "eyeglasses",
    "高尔夫球": "misc_golfball",
    "花瓶": "misc_glass_vase",
    "胶带座": "misc_tape_dispenser",
    "乒乓球拍": "misc_toy_pongpaddle_bat",
    "海绵": "cleaning_sponge",
    "毛巾": "cleaning_towel",
    "肥皂": "cleaning_barsoap",
    "洗洁精": "cleaning_dishsoap",
    "汤勺": "kitchenware_ladle",
    "擀面杖": "kitchenware_rollingpin",
    "卡尺": "instrument_caliper",
    "手术刀柄": "instrument_scalpel_handle",
    "鼻钳": "instrument_nasal_forceps",
    "骨钩": "instrument_bone_hook",
    "手钻": "instrument_hand_drill",
    "打字机": None,
    "长笛": None,
    "篮球架": None,
    "独木舟": None,
}


SPECIALIST_QUERIES = {
    "刹车片": "brakesystem_",
    "制动总泵": "brakesystem_brake_master_cylinder",
    "冷却液储罐": "coolingsystem_coolant_reservoir",
    "扭矩扳手": "handtool_wrench_torque",
    "管钳": "handtool_wrench_pipe",
    "链条扳手": "handtool_wrench_chain",
    "冲击扳手": "powertool_impact_wrench",
    "电钻": "powertool_drill",
    "热风枪": "powertool_heatgun",
    "往复锯": "powertool_saw_reciprocating",
    "研磨机": "powertool_grinder",
    "止血钳": "instrument_artery_forceps",
    "汽车引擎盖": "bodypart_hood",
    "升降台": "equipment_lifttable",
    "液体漏斗": "servicetool_funnel",
    "卷线盘": "equipment_cord_reel",
}


def evaluate(label, cases):
    latency, errors = [], []
    first = five = selected = wrong = 0
    for query, expected in cases:
        start = perf_counter()
        if isinstance(query, str):
            q = query
            hits = discovery.rank("", None, q, scope="library")
        else:
            q = ""
            im = discovery.inspect_image(query)[0]
            hits = discovery.rank("", None, data=query, im=im, scope="library")
        item = discovery.choose(hits, q)
        latency.append((perf_counter() - start) * 1000)

        def success(row):
            if label == "category":
                return row["category"] == expected
            if label == "text":
                return expected in row["id"].lower()
            return row["id"] == expected

        if expected is None:
            top1 = top5 = not hits
        else:
            top1 = bool(hits) and success(hits[0])
            top5 = any(success(h) for h in hits[:5])
        first += top1
        five += top5
        selected += item is not None
        bad = item is not None and (expected is None or not success(item))
        wrong += bad
        if not top1 or bad:
            errors.append(
                [
                    q or expected,
                    hits[0]["id"] if hits else None,
                    item["id"] if item else None,
                ]
            )
    print(
        label,
        len(latency),
        "top1",
        first,
        "top5",
        five,
        "auto",
        selected,
        "wrong",
        wrong,
        "p50/p95 ms",
        np.round(np.percentile(latency, [50, 95]), 1),
        "misses",
        errors[:6],
        flush=True,
    )


def images(root, rows, size=0, quality=0):
    for row in rows:
        data = (root / row["thumbnail"]).read_bytes()
        if size:
            im = Image.open(io.BytesIO(data)).convert("RGBA")
            rgb = Image.alpha_composite(
                Image.new("RGBA", im.size, "white"), im
            ).convert("RGB")
            rgb.thumbnail((size, size))
            out = io.BytesIO()
            rgb.save(out, "JPEG", quality=quality)
            data = out.getvalue()
        yield data, row["id"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(os.getenv("SEARCH_ROOT") or "var/search")
    )
    parser.add_argument(
        "--suite",
        choices=[
            "all",
            "text",
            "category",
            "jpeg",
            "original",
            "extra",
            "detail",
            "specialist",
        ],
        default="all",
    )
    args = parser.parse_args()
    os.environ.update(SEARCH_ROOT=str(args.root), LIBRARY_ORIGIN="https://example.org")
    lib = discovery.require()
    rows = json.loads((args.root / "catalog.json").read_bytes())["items"]
    sample = [next(r for r in rows if r["category"] == c["id"]) for c in lib.categories]
    extra = [
        next(r for r in reversed(rows) if r["category"] == c["id"])
        for c in lib.categories
    ]
    print(
        "assets",
        len(rows),
        "categories",
        len(sample),
        "extra unique vs first",
        sum(x != y for x, y in zip(sample, extra)),
        flush=True,
    )
    if args.suite in ("text", "all"):
        evaluate("text", [(q, key) for q, key in QUERIES.items() if key])
        evaluate("negative", [(q, None) for q, key in QUERIES.items() if key is None])
    if args.suite in ("detail", "all"):
        evaluate("text", [(q, key) for q, key in DETAIL_QUERIES.items() if key])
        evaluate(
            "negative", [(q, None) for q, key in DETAIL_QUERIES.items() if key is None]
        )
    if args.suite in ("specialist", "all"):
        evaluate("text", list(SPECIALIST_QUERIES.items()))
    if args.suite in ("category", "all"):
        evaluate("category", [(c["name"], c["id"]) for c in lib.categories])
    if args.suite in ("jpeg", "all"):
        evaluate("jpeg", images(args.root, sample, 160, 65))
    if args.suite in ("original", "all"):
        evaluate("original", images(args.root, sample))
    if args.suite in ("extra", "all"):
        evaluate("extra", images(args.root, extra, 104, 45))
