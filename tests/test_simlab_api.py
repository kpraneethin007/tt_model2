from app.routes_simlab import Shot,simulate
def test_simulation_response():
    r=simulate(Shot())
    assert r["experimental"] and r["speed_kmh"]>0
    assert len(r["path"])>1

from fastapi.testclient import TestClient
from app.main import app

def test_http_simulation():
    client=TestClient(app)
    r=client.post("/api/simlab/shot",json={})
    assert r.status_code==200
    data=r.json()
    assert data["experimental"] and data["speed_kmh"]>0
    assert len(data["path"])>1
    assert client.post("/api/simlab/shot",json={"tilt":90}).status_code==422
