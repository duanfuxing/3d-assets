"""Opt-in browser check with no TOS writes, external assets or GPU inference."""

import io
import os
import socket
import subprocess
import threading
import time
from pathlib import Path

import trimesh
import uvicorn
from fastapi import UploadFile
import pytest
from asset_service import api, db as d, tagging, native, images
from test_tagging import LABELS

pytest_plugins = ["test_tagging"]


@pytest.fixture
def browser_service(env, monkeypatch):
    _, store = env
    monkeypatch.setattr(api, "inspect_glb", images.inspect_glb)
    monkeypatch.setattr(api, "previews", images.previews)
    monkeypatch.setattr(store, "url", lambda key: "/fixture/" + key)
    for k, v in dict(
        QUICK_MODEL="mini",
        FINE_MODEL="full",
        OPS_TOKEN=d.uid(),
        QUICK_STEPS="5",
        FINE_STEPS="15",
        QUICK_RESOLUTION="128",
        FINE_RESOLUTION="256",
    ).items():
        monkeypatch.setenv(k, v)
    task = d.submit(
        "main",
        d.uid(),
        api.cfg("quick", 1, 45),
        "generated",
        lambda _: "original",
        name="练习球",
    )[0]
    lease = d.claim("quick", "gpu")["lease"]
    blob = native.export(trimesh.creation.icosphere(), 1)
    api.publish(
        task["id"], UploadFile(io.BytesIO(blob)), UploadFile(io.BytesIO(b"fg")), lease
    )
    job = tagging.claim()
    tagging.finish(job["version"], job["lease"], tagging.Labels.model_validate(LABELS))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(
            uvicorn.Config(api.app, access_log=False, lifespan="off")
        )
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [sock]}, daemon=True
        )
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(0.05)
            assert server.started
            yield str(sock.getsockname()[1]), task["asset"]
        finally:
            server.should_exit = True
            thread.join(10)


def test_browser(browser_service):
    port, key = browser_service
    subprocess.run(
        [str(Path("../hydual/qa/bin/python")), "deploy/browser.py", "correction", "qa"],
        env=dict(
            PATH=os.environ["PATH"],
            API_PORT=port,
            API_KEY="a" * 32,
            OPS_TOKEN=os.environ["OPS_TOKEN"],
        ),
        check=True,
        timeout=90,
    )
    with d.db() as c:
        asset = d.owned(c, "assets", "main", key)
        assert asset["description"] == "训练用球"
        assert tagging.status(c, asset["preferred"])["model"] == "manual/v1"
