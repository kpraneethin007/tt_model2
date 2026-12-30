import numpy as np
from simlab.engine.compare import compare

def test_compare():
    r=compare([-1.5,0,1.1],[1,0,.78],.5)
    assert np.isfinite(r["launch_m_s"]).all()
    assert len(r["path"])>1
    assert r["baseline_target_m"]==[1,0,.78]
