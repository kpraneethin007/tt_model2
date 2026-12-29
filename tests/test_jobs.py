from fastapi.testclient import TestClient
from app.main import app

def test_unknown_job():
    c=TestClient(app)
    assert c.get("/api/jobs/not-a-job").status_code==404
    assert c.post("/api/jobs/not-a-job/cancel").status_code==404

def test_empty_upload():
    assert TestClient(app).post("/api/analyze",files={"video":("x.mp4",b"")}).status_code==400
