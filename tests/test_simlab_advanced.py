import numpy as np
from simlab.engine.calibration import fit_restitution
from simlab.engine.kinematics3d import forward,inverse_position

def test_fit():
    assert np.isclose(fit_restitution([2,4,6],[1,2,3])["restitution"],.5)

def test_jacobian():
    q=[.3,.4];axes=[[0,0,1],[0,1,0]];links=[[.3,0,0],[.2,0,0]]
    p,R,J=forward(q,axes,links)
    for i in range(2):
        shifted=q.copy();shifted[i]+=1e-6
        assert np.allclose((forward(shifted,axes,links)[0]-p)/1e-6,J[:,i],atol=1e-6)
