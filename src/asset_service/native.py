"""Run local, verified Tencent geometry weights. Worker inputs are foreground PNGs."""

import copy
import io
import os
import sys
from pathlib import Path
from queue import Queue

import numpy as np
import trimesh
from PIL import Image

from .geometry import PRESETS, lane


def export(mesh, height, *, legacy=False):
    if mesh is None or not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
        raise ValueError("invalid geometry")
    m = trimesh.Trimesh(
        vertices=mesh.vertices.copy(), faces=mesh.faces.copy(), process=False
    )
    if legacy:
        # Finish already queued v1 tasks according to their stored contract.
        m.merge_vertices()
        m.update_faces(m.nondegenerate_faces())
        m.update_faces(m.unique_faces())
        m.remove_unreferenced_vertices()
        if len(m.faces) > 8000:
            m = m.simplify_quadric_decimation(face_count=8000)
    else:
        # Preserve even very thin nonzero triangles. FlashVDM can repeat indices.
        keep = m.area_faces > 0
        if not keep.all():
            m.update_faces(keep)
    m.remove_unreferenced_vertices()
    if not len(m.faces) or not np.isfinite(m.vertices).all() or m.extents.min() <= 0:
        raise ValueError("invalid simplified geometry")
    center = m.bounds.mean(0)
    center[1] = m.bounds[0, 1]
    m.apply_translation(-center).apply_scale(height / m.extents[1])
    m.apply_translation([0, -m.bounds[0, 1], 0])
    normals = m.vertex_normals.copy()
    bad = np.linalg.norm(normals, axis=1) < 0.5
    if bad.any():
        normals[bad] = [0, 1, 0]
        m.vertex_normals = normals
    m.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=[224, 226, 230, 255],
            metallicFactor=0.0,
            roughnessFactor=0.8,
            doubleSided=True,
        )
    )
    return trimesh.exchange.gltf.export_glb(trimesh.Scene(m), include_normals=True)


def load(mode, models):
    if mode == "quick":
        from hy3dgen.shapegen.models.autoencoders import ShapeVAE
        from hy3dgen.shapegen.pipelines import Hunyuan3DDiTFlowMatchingPipeline

        folder = str(models / "Hunyuan3D-2mini")
        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            folder,
            subfolder="hunyuan3d-dit-v2-mini-turbo",
            use_safetensors=True,
            variant="fp16",
        )
        pipe.vae = ShapeVAE.from_pretrained(
            folder, subfolder="hunyuan3d-vae-v2-mini-turbo", use_safetensors=True
        )
        pipe.enable_flashvdm(topk_mode="merge", replace_vae=False)
        return pipe
    from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

    return Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        str(models / "Hunyuan3D-2.1"),
        subfolder="hunyuan3d-dit-v2-1",
        use_safetensors=False,
        variant="fp16",
    )


class Engine:
    def __init__(self, root):
        os.environ.update(
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HY3DGEN_DEBUG="0",
            TOKENIZERS_PARALLELISM="false",
        )
        from .weights import select, verify

        slots = {
            mode: int(os.environ[mode.upper() + "_CONCURRENCY"])
            for mode in ("quick", "fine")
        }
        models = root / "models"
        src = (
            Path(os.environ.get("ASSET_RUNTIME", "var/runtime-assets")).resolve()
            / "hunyuan"
        )
        for mode, n in slots.items():
            if n:
                verify(models, select(mode))
        sys.path[:0] = [str(src / "2"), str(src / "2.1/hy3dshape")]
        import torch

        torch.set_num_threads(2)
        torch.manual_seed(42)
        self.torch = torch
        self.lanes = {}
        for mode, count in slots.items():
            if not count:
                continue
            queue = self.lanes[mode] = Queue()
            primary = load(mode, models)
            for i in range(count):
                pipeline = primary
                if i:
                    pipeline = copy.copy(primary)
                    pipeline.scheduler = copy.deepcopy(primary.scheduler)
                    pipeline.vae = copy.deepcopy(primary.vae)
                queue.put((pipeline, torch.cuda.Stream()))
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def run(self, mode, data, seed, height, *, legacy=False):
        torch = self.torch
        image = Image.open(io.BytesIO(data)).convert("RGBA")
        steps, resolution = PRESETS[mode]
        queue = self.lanes[lane(mode)]
        pipe, stream = queue.get()
        try:
            quick = mode == "quick"
            options = {"num_chunks": 20000} if quick else {}
            with torch.no_grad(), torch.cuda.stream(stream):
                mesh = pipe(
                    image=image,
                    num_inference_steps=steps,
                    octree_resolution=resolution,
                    generator=torch.Generator("cuda").manual_seed(seed),
                    output_type="trimesh",
                    enable_pbar=False,
                    **options,
                )[0]
                stream.synchronize()
        finally:
            queue.put((pipe, stream))
        return export(mesh, height, legacy=legacy), {}
