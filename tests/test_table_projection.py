import numpy as np
from ttanalytics.camera import valid_table_projection

def test_table_projection():
    p=np.array([[20,20],[80,20],[80,60],[20,60]],dtype=float)
    assert valid_table_projection(np.eye(3),p,(100,100))
    assert not valid_table_projection(np.array([[1,0,100],[0,1,0],[0,0,1.]]),p,(100,100))
    assert not valid_table_projection(np.diag([0.,1.,1.]),p,(100,100))
