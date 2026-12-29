"""SI units; gravity, approximate quadratic drag and table bounce."""
import numpy as np
G=9.81
TABLE_Z=.76
R=.02
def step(p,v,dt):
    v=v+np.array([0.,0.,-G])*dt-.12*np.linalg.norm(v)*v*dt
    p=p+v*dt
    if p[2]<TABLE_Z+R and abs(p[0])<1.37 and abs(p[1])<.7625 and v[2]<0:
        p[2]=TABLE_Z+R
        v[2]*=-.88
        v[:2]*=.94
    return p,v
