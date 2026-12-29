import io
import math
import os
from functools import lru_cache

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageOps


def inspect_image(data):
    with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as img:
        if (
            img.width * img.height > int(os.environ.get("MAX_IMAGE_PIXELS", 16000000))
            or min(img.size) < 32
        ):
            raise ValueError("image_size")
        fmt = img.format
        im = ImageOps.exif_transpose(img).convert("RGBA")
    if im.getchannel("A").getextrema()[1] < 128:
        raise ValueError("empty")
    return im, {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}[fmt]


def encode(im, fmt):
    buf = io.BytesIO()
    im.save(buf, format=fmt, quality=90)
    return buf.getvalue()


@lru_cache
def session():
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        os.path.join(
            os.environ.get("ASSET_RUNTIME", "var/runtime-assets"), "u2netp.onnx"
        ),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def foreground(image):
    im, _ = inspect_image(image)
    im.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
    if im.getchannel("A").getextrema()[0] >= 250:
        pixels = np.asarray(im.convert("RGB").resize((320, 320)), dtype=np.float32)
        pixels /= max(1, float(pixels.max()))
        pixels -= [0.485, 0.456, 0.406]
        pixels /= [0.229, 0.224, 0.225]
        model = session()
        a = model.run(
            [model.get_outputs()[0].name],
            {model.get_inputs()[0].name: pixels.transpose(2, 0, 1)[None]},
        )[0][0, 0]
        a = (a - a.min()) / max(float(np.ptp(a)), 1e-6)
        im.putalpha(
            Image.fromarray((a * 255).astype("uint8")).resize(
                im.size, Image.Resampling.LANCZOS
            )
        )
    if np.count_nonzero(np.asarray(im.getchannel("A")) > 127) < 128:
        raise ValueError("empty_mask")
    return encode(im, "PNG")


def render(mesh, angle, size):
    a, b = math.radians(angle), math.radians(13)
    x, y, z = mesh.vertices.T
    v = np.array(
        [math.cos(a) * x + math.sin(a) * z, y, math.cos(a) * z - math.sin(a) * x]
    )
    v[1], v[2] = (
        math.cos(b) * v[1] - math.sin(b) * v[2],
        math.sin(b) * v[1] + math.cos(b) * v[2],
    )
    v = v.T
    v -= (v.max(0) + v.min(0)) / 2
    v *= size * 1.65 / max(np.ptp(v[:, 0]), np.ptp(v[:, 1]))
    v[:, 1] *= -1
    v[:, :2] += size
    t = v[mesh.faces]
    normal = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    normal[normal[:, 2] > 0] *= -1
    colors = np.clip(164 + 71 * (normal @ [0.4, 0.6, -0.65]), 100, 245).astype(int)
    out = Image.new("RGB", (size * 2, size * 2), (232, 237, 243))
    draw = ImageDraw.Draw(out)
    for i in np.argsort(t[:, :, 2].mean(1)):
        light = int(colors[i])
        draw.polygon(t[i, :, :2].flatten().tolist(), fill=(light, light + 2, light + 5))
    return out.resize((size, size), Image.Resampling.LANCZOS)


def inspect_glb(data, height):
    import json

    if data[:4] != b"glTF" or len(data) != int.from_bytes(data[8:12], "little"):
        raise ValueError("glb_header")
    header = json.loads(data[20 : 20 + int.from_bytes(data[12:16], "little")])
    if any("uri" in x for x in header["buffers"] + header.get("images", [])):
        raise ValueError("external resource")
    if len(header["meshes"]) != 1:
        raise ValueError("mesh_count")
    prim = header["meshes"][0]["primitives"][0]
    if "NORMAL" not in prim["attributes"] or "material" not in prim:
        raise ValueError("material")
    mat = header["materials"][prim["material"]]
    color = mat.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1])
    if not mat.get("doubleSided") or not all(0.75 <= v <= 1 for v in color):
        raise ValueError("material_color")
    mesh = trimesh.load(io.BytesIO(data), file_type="glb", force="mesh", process=False)
    if (
        not 20 <= len(mesh.faces) <= 8400
        or not np.isfinite(mesh.vertices).all()
        or mesh.extents.min() <= 0
    ):
        raise ValueError("mesh")
    if mesh.faces.min() < 0 or mesh.faces.max() >= len(mesh.vertices):
        raise ValueError("indices")
    acc = header["accessors"][prim["attributes"]["NORMAL"]]
    view = header["bufferViews"][acc["bufferView"]]
    if (
        acc["componentType"] != 5126
        or acc["type"] != "VEC3"
        or acc["count"] != len(mesh.vertices)
    ):
        raise ValueError("normal_layout")
    offset = (
        28
        + int.from_bytes(data[12:16], "little")
        + view.get("byteOffset", 0)
        + acc.get("byteOffset", 0)
    )
    normals = np.ndarray(
        (acc["count"], 3),
        dtype="<f4",
        buffer=data,
        offset=offset,
        strides=(view.get("byteStride", 12), 4),
    )
    if not np.allclose(np.linalg.norm(normals, axis=1), 1, atol=0.005):
        raise ValueError("normals")
    if (
        np.abs(mesh.bounds.mean(0)[[0, 2]]).max() > 0.001
        or abs(mesh.bounds[0, 1]) > 0.001
        or abs(mesh.extents[1] - height) > 0.001
    ):
        raise ValueError("dimensions")
    meta = {
        "faces": len(mesh.faces),
        "size_m": mesh.extents.tolist(),
        "watertight": bool(mesh.is_watertight),
        "components": int(mesh.body_count),
        "warnings": [],
    }
    if not meta["watertight"]:
        meta["warnings"].append("open_mesh")
    if meta["components"] > 1:
        meta["warnings"].append("multiple_components")
    return mesh, meta


def previews(mesh):
    thumb = render(mesh, -28, 448)
    strip = Image.new("RGB", (1280, 320))
    for i, angle in enumerate((0, 90, 180, 270)):
        strip.paste(render(mesh, angle, 320), (320 * i, 0))
    return encode(thumb, "WEBP"), encode(strip, "WEBP")
