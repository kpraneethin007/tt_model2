import numpy as np
from simlab.engine.contact import impact
from simlab.engine.equipment import Equipment
from simlab.engine.human import racket_state

def test_normal_restitution():
    v,w=impact([-10,0,0],[0,0,0],[0,0,0],[1,0,0],Equipment(.8,0))
    assert np.allclose(v,[8,0,0])
    assert np.allclose(w,0)

def test_planar_chain():
    p,v=racket_state([0,0],[1,0],[.3,.2])
    assert np.allclose(p,[.5,0])
    assert np.allclose(v,[0,.5])
