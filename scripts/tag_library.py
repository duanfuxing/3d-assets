"""Offline public-only thumbnail labeling. Run with the tagger environment."""

import argparse
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import sys
import time

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from asset_service.semantic import CATALOG, PREFIX, digest
from asset_service.tagger import Vision, model_name
from asset_service.public_labels import FIELDS, validate

PROMPT = """为白模道具编写中文检索词。参考英文名称和目录信息识别准确具体物品，结合图片判断形状。严格只返回一个由7个简体中文字符串组成的JSON数组，依次是具体品名、同义别称、可见外形、具体用途、典型场景、人物动作、行业。每项只能写一个短词，不超过8个字。别称不确定时重复品名。不要猜测颜色、品牌、材质或添加关联物。
例如 ["螺丝刀","起子","十字刀头","拧螺丝","维修车间","旋拧","维修"]
英文名："""


def revision(name):
    return hashlib.sha256((name + "v2" + PROMPT).encode()).hexdigest()[:16]


def description(row):
    name = re.sub(r"_[a-z]?\d+$", "", row["id"])
    name = re.sub(r"([a-z])([A-Z])", r"\1 \2", name.replace("_", " "))
    return name + "\n中文目录：" + row["title_zh"]


def thumbnail(root, row):
    data = (root / row["thumbnail"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != row["thumbnail_sha256"]:
        raise ValueError("thumbnail checksum: " + row["id"])
    with Image.open(io.BytesIO(data), formats=["WEBP"]) as im:
        if im.size != (256, 256):
            raise ValueError("thumbnail dimensions")
        return Image.alpha_composite(
            Image.new("RGBA", im.size, "white"), im.convert("RGBA")
        ).convert("RGB")


def generate(root, rows, batch, device, directory, precision):
    import torch

    if device == "cuda" and torch.cuda.mem_get_info()[0] < 14 * 1024**3:
        raise RuntimeError("need idle GPU for public indexing")
    vision = Vision(device, precision)
    proc, model = vision.load()
    proc.tokenizer.padding_side = "left"
    start = time.monotonic()
    for i in range(0, len(rows), batch):
        group = rows[i : i + batch]
        prompts = [
            proc.apply_chat_template(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": PROMPT + description(r)},
                        ],
                    }
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for r in group
        ]
        data = proc(
            text=prompts,
            images=[thumbnail(root, r) for r in group],
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.inference_mode():
            tokens = model.generate(**data, max_new_tokens=80, do_sample=False)
        lines = proc.batch_decode(
            tokens[:, data["input_ids"].shape[1] :], skip_special_tokens=True
        )
        for r, line in zip(group, lines, strict=True):
            out = directory / (r["id"] + ".json")
            tmp = out.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"id": r["id"], "text": line.strip()}, ensure_ascii=False)
            )
            tmp.replace(out)
        del tokens, data
        peak = torch.cuda.max_memory_allocated() // 1048576 if device == "cuda" else 0
        print(
            i + len(group),
            "/",
            len(rows),
            round(time.monotonic() - start, 1),
            "s",
            peak,
            "MiB",
            flush=True,
        )


# Reviewed exceptions for this immutable catalog. Keep labels out of authoritative tags.
REVIEWED = {
    "instrument_scalpel_handle_a01": "手术刀柄 刀柄 长柄 固定刀片 手术室 握持 医疗",
    "instrument_hand_drill_b01": "手钻 手动钻孔机 T型手柄 钻孔 - 手摇 -",
    "bodyPart_headlight_c01": "汽车前大灯 车灯 灯体结构 道路照明 车头 照明 汽车制造",
    "bodyPart_door_front_b01": "前车门 汽车前门 门板 进出车辆 汽车 开门 汽车制造",
    "chair_office_amf_black_a01": "办公椅 电脑椅 椅身 坐姿办公 办公室 就座 办公",
    "computer_mouse_office_b01": "鼠标 电脑鼠标 - 光标控制 办公桌 点击 办公",
    "consumable_lightBulb_h7_a01": "H7灯泡 H7汽车灯泡 圆柱形 照明 汽车 安装 汽车维修",
    "fixture_soapDispenser_wallMounted_a01": "皂液器 洗手液机 壁挂式 取洗手液 洗手间 洗手 清洁",
    "ppe_eyeProtection_goggles_a01": "护目镜 防护眼镜 - 眼部防护 工地 佩戴 劳保",
    "ppe_faceProtection_faceShield_a01": "防护面罩 防护面屏 - 面部防护 作业现场 佩戴 劳保",
}
FAMILIES = {
    "brakeSystem_brake_master_cylinder_": "制动主缸 制动总泵 缸体 制动控制 汽车 - 汽车维修",
    "brakeSystem_brake_booster_": "制动助力器 刹车助力器 - 制动助力 汽车 - 汽车维修",
    "brakeSystem_brakes_assembly_": "制动总成 刹车总成 - 制动 汽车 - 汽车维修",
    "handTool_screwdriver_torx_": "梅花螺丝刀 星形螺丝刀 六角星形刀头 拧螺丝 维修车间 旋拧 维修",
    "handTool_screwdriver_phillips_": "十字螺丝刀 十字起子 十字刀头 拧螺丝 维修车间 旋拧 维修",
    "handTool_screwdriver_slotted_": "一字螺丝刀 平口起子 平口刀头 拧螺丝 维修车间 旋拧 维修",
    "handTool_pliers_groove_joint_": "水泵钳 沟槽钳 可调钳口 夹持管件 管道维修 夹持 水暖",
    "handTool_pliers_hoseClamp_": "喉箍钳 卡箍钳 - 拆装卡箍 维修车间 夹持 维修",
    "handTool_wrench_pipe_": "管子扳手 管钳 - 拧管件 管道维修 扳动 水暖",
    "handTool_wrench_torque_": "扭力扳手 扭矩扳手 长柄 定扭紧固 维修车间 拧紧螺栓 汽车维修",
    "powerTool_heatGun_": "热风枪 热风机 手持式 热风加热 维修车间 加热 维修",
    "powerTool_grinder_": "角磨机 打磨机 手持式 打磨 工地 研磨 建筑",
    "instrument_artery_forceps_": "动脉钳 止血钳 双环柄 - 手术室 夹持 医疗",
    "instrument_bone_rongeurs_": "咬骨钳 骨钳 钳形 - 手术室 夹持 医疗",
    "bodyPart_hood_": "汽车引擎盖 发动机盖 弧形盖板 覆盖引擎 车头 掀开 汽车制造",
    "serviceTool_funnel_flexibleSpout_": "软管漏斗 液体漏斗 弯管 加注液体 维修车间 倾倒 维修",
    "equipment_cord_reel_electric_": "电源卷线器 卷线盘 圆形卷筒 收纳电线 作业现场 收线 电工",
    "equipment_bench_vise_": "台虎钳 台钳 台式夹具 夹持工件 车间 夹紧工件 机械加工",
    "misc_printerPaper_": "打印纸 复印纸 纸叠 打印 办公室 取纸 办公",
    "screen_hospital_": "医用屏风 隔断屏风 - 遮挡视线 病房 分隔空间 医疗",
    "headlight_surgical_": "手术头灯 医用头灯 - 手术照明 手术室 佩戴 医疗",
    "wheelAssembly_tire_": "轮胎 车胎 环形 车辆行驶 修理厂 更换轮胎 汽车",
}
TRANSLATIONS = {
    "sourdough bread": "酸种面包",
    "双极 dissecting 剪": "双极解剖剪",
    "太阳 visor": "遮阳板",
    "自持 retractors": "自持式牵开器",
    "Granny Smith苹果": "青苹果",
}


def parse(key, text):
    reviewed = REVIEWED.get(key) or next(
        (v for k, v in FAMILIES.items() if key.startswith(k)), None
    )
    if reviewed:
        values = reviewed.split()
    else:
        raw = text.strip().removeprefix("```json").removesuffix("```").strip()
        if raw.startswith("[") and raw.endswith('"') and raw.count(",") == 6:
            raw += "]"
        values = json.loads(raw)
    if (
        not isinstance(values, list)
        or len(values) != 7
        or not all(isinstance(v, str) for v in values)
    ):
        raise ValueError("review invalid label: " + key)
    result = []
    for v in values:
        v = v.strip().split("/")[0]
        v = TRANSLATIONS.get(v, v)
        v = re.sub("[红黄蓝绿黑白灰橙紫粉棕银金]色", "", v)
        if (
            v
            in {
                "-",
                "未知",
                "不确定",
                "无",
                "使用",
                "放置",
                "操作",
                "手持",
                "静置",
                "摆放",
                "物品",
                "其它",
                "其他",
                "道具",
                "影视道具",
            }
            or v in result
        ):
            v = ""
        result.append(v)
    validate(result)
    return result


def export(catalog, directory, output, name):
    items = {}
    for row in catalog["items"]:
        key = row["id"]
        entry = json.loads((directory / (key + ".json")).read_bytes())
        if entry["id"] != key or key in items:
            raise ValueError("unexpected asset")
        items[key] = parse(key, entry["text"])
    header = dict(
        catalog=CATALOG,
        fields=FIELDS,
        model=name,
        prompt=revision(name),
        credit=catalog["credit"],
        original=catalog["original"],
        source=catalog["source"],
        license=catalog["licenseUrl"],
        changes="Chinese search annotations from thumbnails and names, with reviewed corrections.",
    )
    lines = [json.dumps(header, ensure_ascii=False)[:-1] + ', "items": {']
    lines.append(
        ",\n".join(
            json.dumps(k) + ": " + json.dumps(v, ensure_ascii=False)
            for k, v in items.items()
        )
    )
    lines.append("}}\n")
    tmp = output.with_suffix(".partial")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(output)
    print(
        len(items),
        "items",
        sum(bool(v) for row in items.values() for v in row),
        "labels",
        digest(output),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root", type=Path, default=Path(os.getenv("SEARCH_ROOT") or "var/search")
    )
    p.add_argument(
        "--export",
        type=Path,
        help="Compile existing results only. Never starts inference.",
    )
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--device", choices=["cpu", "cuda"], default=os.getenv("TAGGER_DEVICE", "cuda")
    )
    p.add_argument(
        "--precision",
        choices=["bf16", "fp8"],
        default=os.getenv("TAGGER_PRECISION", "bf16"),
    )
    args = p.parse_args()
    if not 1 <= args.batch <= 128 or args.limit < 0:
        p.error("invalid batch or limit")
    name = model_name(args.precision, "cuda" if args.export else args.device)
    file = args.root / "catalog.json"
    if digest(file) != CATALOG:
        raise ValueError("wrong catalog")
    catalog = json.loads(file.read_bytes())
    if catalog["keyPrefix"] != PREFIX:
        raise ValueError("wrong prefix")
    directory = args.root / "labels-work" / (CATALOG[:12] + "-" + revision(name))
    directory.mkdir(parents=True, exist_ok=True)
    print(directory, flush=True)
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.export:
            export(catalog, directory, args.export, name)
            return
        rows = [
            r
            for r in catalog["items"]
            if not (directory / (r["id"] + ".json")).is_file()
        ]
        random.Random(42).shuffle(rows)
        if rows:
            generate(
                args.root,
                rows[: args.limit or None],
                args.batch,
                args.device,
                directory,
                args.precision,
            )


if __name__ == "__main__":
    main()
