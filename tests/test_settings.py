"""Checks for role settings that can otherwise fail only after launch."""

import pytest
from asset_service import settings, principals
from asset_service.tagger import model_name


@pytest.mark.parametrize(
    "url",
    [
        "http://worker.example.org:7100",
        "http://127.0.0.1:7100@worker.invalid",
        "https://test.invalid/path",
        "https://test.invalid?key=x",
        "https://test.invalid:99999",
    ],
)
def test_reject_invalid_service_root(url):
    with pytest.raises(ValueError):
        settings.service_url(url)


def test_urls_and_precision():
    assert settings.service_url("https://example.org/") == "https://example.org"
    assert (
        settings.service_url("http://127.0.0.1:6008/", legacy=True)
        == "http://127.0.0.1:6008"
    )
    with pytest.raises(ValueError):
        settings.service_url("https://other.test", legacy=True)
    assert model_name("fp8", "cuda").endswith("-FP8")
    assert model_name("bf16", "cpu").endswith("Instruct")
    with pytest.raises(ValueError):
        model_name("fp8", "cpu")


def test_api_settings(monkeypatch):
    for key, val in dict(
        QUICK_STEPS=5, FINE_STEPS=15, QUICK_RESOLUTION=128, FINE_RESOLUTION=256
    ).items():
        monkeypatch.setenv(key, str(val))
    settings.api_settings()
    for k, v in (
        ("GEOMETRY_PROFILE", "unknown"),
        ("QUICK_STEPS", "1"),
        ("TAGGER_USE_SOURCE", "yes"),
        ("TASK_LEASE_SECONDS", "10"),
        ("MAX_UPLOAD_BYTES", "0"),
    ):
        with monkeypatch.context() as m:
            m.setenv(k, v)
            with pytest.raises((RuntimeError, ValueError)):
                settings.api_settings()


def test_capacity_must_be_integer(monkeypatch):
    monkeypatch.setenv("API_KEY", "a" * 32)
    monkeypatch.setenv(
        "NODES_JSON", '{"gpu":{"tokens":["abcdefghijklmnopqrstuvwxyz"],"quick":1.5}}'
    )
    with pytest.raises(ValueError, match="capacity"):
        principals.validate()
