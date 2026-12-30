import io
import math
import os
from functools import lru_cache

import numpy as np
import trimesh
from PIL import Image, ImageOps

from .geometry import MAX_MODEL_BYTES, MAX_TRIANGLES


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
    # Orthographic z-buffer. Bound temporary storage even for million-face assets.
    a, b = math.radians(angle), math.radians(13)
    sa, ca, sb, cb = math.sin(a), math.cos(a), math.sin(b), math.cos(b)
    rotation = np.array([[ca, 0, sa], [sb * sa, cb, -sb * ca], [-cb * sa, sb, cb * ca]])
    v = mesh.vertices @ rotation.T
    v -= (v.max(0) + v.min(0)) / 2
    v *= size * 1.65 / max(np.ptp(v[:, 0]), np.ptp(v[:, 1]))
    v[:, 1] *= -1
    v[:, :2] += size
    normals = mesh.vertex_normals @ rotation.T
    normals[normals[:, 2] < 0] *= -1
    light = np.clip(164 + 71 * (normals @ [0.4, 0.6, 0.65]), 100, 245).astype(
        np.float32
    )
    v = v.astype(np.float32)
    width = size * 2
    depth = np.full(width * width, -np.inf, np.float32)
    intensity = np.zeros(width * width, np.uint8)
    for start in range(0, len(mesh.faces), 65536):
        ids = mesh.faces[start : start + 65536]
        tri = v[ids]
        lo = np.ceil(tri[:, :, :2].min(axis=1)).astype(np.int32)
        span = np.floor(tri[:, :, :2].max(axis=1)).astype(np.int32) - lo + 1
        counts = span[:, 0] * span[:, 1]
        ends = counts.cumsum()
        first = base = 0
        while first < len(ids):
            last = max(first + 1, int(ends.searchsorted(base + 900000, side="right")))
            idx = np.repeat(np.arange(first, last), counts[first:last])
            # Number the pixel candidates within each projected bounding box.
            local = np.arange(base, ends[last - 1]) - (ends[idx] - counts[idx])
            first, base = last, ends[last - 1]
            if not len(idx):
                continue
            dy, dx = np.divmod(local, span[idx, 0])
            x = (lo[idx, 0] + dx).astype(np.int32)
            y = (lo[idx, 1] + dy).astype(np.int32)
            p, q, r = tri[idx].transpose(1, 0, 2)
            u = q - p
            w = r - p
            det = u[:, 0] * w[:, 1] - u[:, 1] * w[:, 0]
            ox = x.astype(np.float32) - p[:, 0]
            oy = y.astype(np.float32) - p[:, 1]
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (ox * w[:, 1] - oy * w[:, 0]) / det
                t = (u[:, 0] * oy - u[:, 1] * ox) / det
                valid = (s >= 0) & (t >= 0) & (s + t <= 1) & (det != 0)
            pix = y[valid] * width + x[valid]
            s, t = s[valid], t[valid]
            z = p[valid, 2] + s * u[valid, 2] + t * w[valid, 2]
            np.maximum.at(depth, pix, z)
            front = z == depth[pix]
            i, j, k = ids[idx[valid][front]].T
            s, t = s[front], t[front]
            intensity[pix[front]] = light[i] * (1 - s - t) + light[j] * s + light[k] * t
    colors = np.full((width * width, 3), (232, 237, 243), dtype=np.uint8)
    hit = intensity > 0
    colors[hit] = intensity[hit, None] + np.array([0, 2, 5], np.uint8)
    return Image.fromarray(colors.reshape(width, width, 3)).resize(
        (size, size), Image.Resampling.LANCZOS
    )


def inspect_glb(data, height):
    import json

    if (
        len(data) > MAX_MODEL_BYTES
        or data[:4] != b"glTF"
        or len(data) != int.from_bytes(data[8:12], "little")
    ):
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
    if (
        len(header["meshes"][0]["primitives"]) != 1
        or sum("mesh" in node for node in header.get("nodes", [])) != 1
        or prim.get("mode", 4) != 4
    ):
        raise ValueError("single triangle mesh required")
    if header["accessors"][prim["indices"]]["count"] > MAX_TRIANGLES * 3:
        raise ValueError("mesh too large")
    mesh = trimesh.load(io.BytesIO(data), file_type="glb", force="mesh", process=False)
    if (
        not 20 <= len(mesh.faces) <= MAX_TRIANGLES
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
        "vertices": len(mesh.vertices),
        "bytes": len(data),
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
