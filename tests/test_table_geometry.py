import numpy as np
from app.table_geometry import order_corners

def test_rotated_rectangle():
    for deg in (0,30,60,90,135):
        t=np.radians(deg)
        p=np.array([[-100,-50],[100,-50],[100,50],[-100,50]])@np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
        q=order_corners(p)
        assert np.isclose(np.linalg.norm(q[1]-q[0]),100)
        assert np.isclose(np.linalg.norm(q[2]-q[1]),200)
