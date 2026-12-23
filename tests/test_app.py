from fastapi.testclient import TestClient
from app.main import app

def test_health_reports_engine():
    response = TestClient(app).get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["analysis_engine"] == "ttanalytics-vendored"

def test_homepage_served():
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert "RallySense" in response.text
