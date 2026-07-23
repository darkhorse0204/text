from __future__ import annotations

import sys
from pathlib import Path

_project_root = Path(__file__).resolve().parent.parent
if str(_project_root) not in sys.path:
    sys.path.insert(0, str(_project_root))

from fastapi.testclient import TestClient

from website.backend.app import app

client = TestClient(app)


def test_health_ok():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_system_info_lists_four_modalities_with_only_text_active():
    response = client.get("/api/system-info")
    assert response.status_code == 200
    modalities = {m["name"]: m["status"] for m in response.json()["modalities"]}
    assert modalities == {
        "text": "active",
        "image": "pending",
        "audio": "pending",
        "video": "pending",
    }


def test_cost_endpoint_returns_measured_fields():
    response = client.get("/api/cost")
    assert response.status_code == 200
    body = response.json()
    assert body["latency_ms"]["cheap_path_total"] >= 0
    assert body["model"]["size_mb"] >= 0
    assert body["compute"]["gpu_used"] is False


def test_metrics_includes_recent_predictions_key():
    response = client.get("/api/metrics")
    assert response.status_code == 200
    assert "recent_predictions" in response.json()


def test_analyze_records_recent_prediction():
    long_text = (
        "The committee reviewed the proposal in detail. "
        "Moreover, several members raised concerns about the budget. "
        "In conclusion, the proposal was tabled until next quarter. "
    ) * 5
    response = client.post("/api/analyze", json={"text": long_text})
    assert response.status_code == 200

    recent = client.get("/api/metrics").json()["recent_predictions"]
    assert len(recent) >= 1
    assert recent[0]["verdict"] == response.json()["verdict"]


def test_frontend_pages_serve_html():
    for path in ("/", "/analyzer", "/batch", "/dashboard", "/cost", "/guide", "/about"):
        response = client.get(path)
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]


def test_swagger_docs_not_shadowed_by_guide_page():
    # /guide (not /docs) was chosen specifically so FastAPI's built-in
    # Swagger UI keeps working at /docs.
    response = client.get("/docs")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_cors_does_not_allow_credentials():
    response = client.options(
        "/api/health",
        headers={
            "Origin": "http://example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert response.headers.get("access-control-allow-credentials") != "true"


def test_feedback_roundtrip(tmp_path, monkeypatch):
    from website.backend import feedback_store

    monkeypatch.setattr(feedback_store, "_FEEDBACK_DIR", tmp_path)
    monkeypatch.setattr(feedback_store, "_FEEDBACK_FILE", tmp_path / "reviewed.jsonl")

    response = client.post(
        "/api/feedback",
        json={
            "text": "This is a long enough sentence to count as real feedback text.",
            "correct_label": "human",
            "model_verdict": "Likely AI-Generated",
            "model_probability": 0.77,
        },
    )
    assert response.status_code == 200
    assert response.json()["total"] == 1

    summary = client.get("/api/feedback/summary").json()
    assert summary["total"] == 1
    assert summary["corrected"] == 1


def test_feedback_rejects_invalid_label():
    response = client.post(
        "/api/feedback",
        json={
            "text": "Some text.",
            "correct_label": "robot",
            "model_verdict": "Likely Human",
            "model_probability": 0.1,
        },
    )
    assert response.status_code == 400
