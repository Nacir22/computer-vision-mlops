"""API endpoint tests via FastAPI TestClient + the tiny ONNX model (torch-free)."""
from __future__ import annotations


def test_health(api_client):
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "classification" in body["models_loaded"]


def test_model_info(api_client):
    resp = api_client.get("/model/info")
    assert resp.status_code == 200
    models = {m["task"]: m for m in resp.json()["models"]}
    assert models["classification"]["loaded"] is True
    assert models["detection"]["loaded"] is False


def test_predict_classification(api_client, sample_jpeg):
    resp = api_client.post("/predict/classification",
                           files={"file": ("test.jpg", sample_jpeg, "image/jpeg")})
    assert resp.status_code == 200
    body = resp.json()
    assert body["predictions"], "should always return at least the top class"
    assert 0.0 <= body["predictions"][0]["confidence"] <= 1.0
    assert body["latency_ms"] > 0


def test_predict_rejects_bad_content_type(api_client):
    resp = api_client.post("/predict/classification",
                           files={"file": ("evil.txt", b"not an image", "text/plain")})
    assert resp.status_code == 415


def test_predict_rejects_corrupt_image(api_client):
    resp = api_client.post("/predict/classification",
                           files={"file": ("bad.jpg", b"\xff\xd8garbage", "image/jpeg")})
    assert resp.status_code == 422


def test_unloaded_model_returns_503(api_client, sample_jpeg):
    resp = api_client.post("/predict/detection",
                           files={"file": ("test.jpg", sample_jpeg, "image/jpeg")})
    assert resp.status_code == 503


def test_benchmark_endpoint(api_client):
    resp = api_client.post("/benchmark", params={"task": "classification",
                                                 "iterations": 3})
    assert resp.status_code == 200
    body = resp.json()
    assert body["mean_ms"] > 0 and body["fps"] > 0
    assert body["provider"] == "CPUExecutionProvider"
