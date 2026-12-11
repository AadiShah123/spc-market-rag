from __future__ import annotations

from fastapi.testclient import TestClient

from app.api.main import app


def test_health_and_dashboard_routes() -> None:
    client = TestClient(app)

    h_resp = client.get("/api/health")
    assert h_resp.status_code == 200
    payload = h_resp.json()
    assert payload["status"] == "ok"
    assert payload["calibration_version"] == "mc_v1_1_normal_iid"
    assert payload["process_rss_mb"] > 0

    ui_resp = client.get("/")
    assert ui_resp.status_code == 200
    assert "Equity Anomaly Surveillance" in ui_resp.text