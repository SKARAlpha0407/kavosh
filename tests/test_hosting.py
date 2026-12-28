"""Settings that matter only when the API runs on a hosting platform."""
import pytest

from backend.app import embedders, ratelimit


def test_the_platform_header_identifies_the_visitor():
    headers = {"x-real-ip": "203.0.113.7", "x-forwarded-for": "10.0.0.1"}
    assert ratelimit.client_key(headers, "100.64.0.2", "x-real-ip") == "203.0.113.7"


def test_without_the_setting_a_forged_header_is_ignored():
    assert ratelimit.client_key({"x-real-ip": "203.0.113.7"}, "198.51.100.4") == "198.51.100.4"


def test_a_missing_platform_header_falls_back_to_the_peer():
    assert ratelimit.client_key({}, "100.64.0.2", "x-real-ip") == "100.64.0.2"


def test_onnx_backend_refuses_a_model_it_cannot_reproduce(monkeypatch):
    monkeypatch.setenv("EMBED_BACKEND", "onnx")
    with pytest.raises(ValueError):
        embedders.get_embedder("BAAI/bge-small-en-v1.5")
    monkeypatch.setattr(embedders, "_REGISTRY", {})
    assert isinstance(embedders.get_embedder("all-MiniLM-L6-v2"), embedders.OnnxMiniLMEmbedder)
