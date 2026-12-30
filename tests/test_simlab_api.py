from app.routes_simlab import Shot,simulate
def test_simulation_response():
    r=simulate(Shot())
    assert r["experimental"] and r["speed_kmh"]>0
    assert len(r["path"])>1
