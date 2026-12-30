import numpy as np
from simlab.engine.legacy_adapter import to_legacy,from_legacy,ballistic_launch,synthetic_rally

def test_coordinate_roundtrip():
    p=np.array([[-1.37,-.7625,.76],[1.37,.7625,.76]])
    assert np.allclose(to_legacy(p),[[0,0,0],[274,152.5,0]])
    assert np.allclose(from_legacy(to_legacy(p)),p)

def test_ballistic_launch():
    p=np.array([-1.5,0,1.]);target=np.array([1.,.2,.78]);t=.4
    v=ballistic_launch(p,target,t)
    assert np.allclose(p+v*t+np.array([0,0,-9.81])*t*t/2,target)

def test_rally_adapter():
    p,frames,bounces=synthetic_rally(2,30)
    assert len(frames)==len(bounces)==2
    assert np.allclose(bounces[:,2],.76)
