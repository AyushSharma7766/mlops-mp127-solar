"""Tests for the FastAPI prediction service using TestClient."""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def _valid_payload():
    return {
        "panel_area_m2": 30.0,
        "sunshine_hours": 7.0,
        "temp_c": 35.0,
        "dust_days": 10,
        "panel_age_yr": 5.0,
        "cloud_cover_pct": 40,
        "roof_type": "flat",
        "area": "Old City",
    }


def test_health_returns_ok():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_predict_valid_request():
    resp = client.post("/predict", json=_valid_payload())
    assert resp.status_code == 200
    body = resp.json()
    assert "prediction" in body
    assert isinstance(body["prediction"], float)


def test_predict_rejects_panel_area_above_95():
    """Client rule 1: panel_area_m2 > 95 must be rejected with 422."""
    payload = _valid_payload()
    payload["panel_area_m2"] = 100.0
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_rejects_negative_panel_age():
    """Client rule 2: panel_age_yr < 0 must be rejected with 422."""
    payload = _valid_payload()
    payload["panel_age_yr"] = -1.0
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422
