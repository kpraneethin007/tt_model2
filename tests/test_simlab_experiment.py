import numpy as np
from simlab.engine.reachability import assess
from simlab.engine.sensitivity import material_sweep
from simlab.engine.equipment import Equipment

def test_reachable():
    r=assess([.5,0,0],[0,.5,0],[0],[[0,0,1]],[[.5,0,0]],[-1],[1],[2])
    assert r["position_velocity_feasible"]

def test_material_sweep():
    rows=material_sweep([-1.5,0,1.1],[-5,0,0],[0,0,0],[2,0,0],[1,0,0],Equipment(),"restitution",[.4,.8])
    assert rows[1]["velocity"][0]>rows[0]["velocity"][0]
