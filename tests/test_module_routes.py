from fastapi.testclient import TestClient
from app.main import app

def test_version_and_routes():
    c=TestClient(app)
    assert c.get("/api/health").json()["version"]=="0.6.0"
    assert c.get("/api/jobs/invalid").status_code==404
    assert c.post("/api/calibration/frame",files={"video":("bad.txt",b"x")}).status_code==400
    assert c.get("/static/report.js").status_code==200
    assert c.get("/static/calibration.js").status_code==200

    assert c.get("/static/advanced.js").status_code==200
    assert "simForm" in c.get("/").text
