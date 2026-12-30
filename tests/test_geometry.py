import numpy as np
import pytest
import trimesh
from fastapi.testclient import TestClient

from asset_service import api, geometry, images, native


def test_full_export_preserves_nonzero_faces(monkeypatch):
    mesh = trimesh.creation.icosphere(subdivisions=5)
    original = mesh.faces.copy()
    mesh.faces = np.vstack([original, [0, 0, 1]])

    def unexpected(*args, **kwargs):
        pytest.fail("full export must not decimate")

    monkeypatch.setattr(trimesh.Trimesh, "simplify_quadric_decimation", unexpected)
    blob = native.export(mesh, 0.243)
    model, report = images.inspect_glb(blob, 0.243)
    assert np.array_equal(model.faces, original)
    assert report["faces"] == 20480 and report["watertight"]
    assert report["vertices"] == len(mesh.vertices) and report["bytes"] == len(blob)
    assert report["warnings"] == []
    assert images.render(model, 0, 48).getpixel((24, 24)) != (232, 237, 243)


def test_limits_and_invalid_geometry(monkeypatch):
    mesh = trimesh.creation.icosphere()
    glb = native.export(mesh, 1)
    monkeypatch.setattr(images, "MAX_TRIANGLES", 100)
    with pytest.raises(ValueError, match="mesh"):
        images.inspect_glb(glb, 1)
    with pytest.raises(ValueError):
        native.export(
            trimesh.Trimesh(
                vertices=[[0, 0, 0], [1, 1, 1]], faces=[[0, 0, 1]], process=False
            ),
            1,
        )


def test_presets_and_legacy(monkeypatch):
    for k, v in {
        "WORKER_TOKEN": "x",
        "QUICK_MODEL": "mini",
        "FINE_MODEL": "2.1",
        "GEOMETRY_PROFILE": "full",
    }.items():
        monkeypatch.setenv(k, v)
    modes = api.models("tenant")
    assert [(x["mode"], x["steps"], x["resolution"], x["faces"]) for x in modes] == [
        ("quick", 5, 128, None),
        ("fine", 15, 256, None),
        ("hd", 15, 384, None),
    ]
    assert all(x["pipeline"] == geometry.FULL_PIPELINE for x in modes)
    monkeypatch.setenv("FINE_CONCURRENCY", "0")
    assert api.supported_modes() == ["quick"]
    monkeypatch.setenv("FINE_CONCURRENCY", "1")
    monkeypatch.setenv("GEOMETRY_PROFILE", "legacy")
    assert api.supported_modes() == ["quick", "fine"]
    assert api.cfg("fine", 1, 42)["faces"] == 8000
    with pytest.raises(api.d.Problem) as exc:
        api.cfg("hd", 1, 42)
    assert exc.value.status == 422


def test_internal_model_limit_is_separate(monkeypatch):
    monkeypatch.setenv("API_KEY", "client")
    monkeypatch.setenv("WORKER_TOKEN", "worker")
    monkeypatch.setenv("MAX_UPLOAD_BYTES", "1024")
    client = TestClient(api.app)

    # Header-only probes fail validation without uploading large buffers.
    def post(path, key, size):
        return client.post(
            path,
            headers={"Authorization": "Bearer " + key, "Content-Length": str(size)},
        ).status_code

    assert post("/v1/tasks", "client", 25000000) == 413
    assert post("/internal/abc/result", "worker", 25000000) == 422
    assert post("/internal/abc/result", "worker", 200000000) == 413
    assert post("/internal/abc/result", "client", 25000000) == 401
