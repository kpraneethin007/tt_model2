"""3D flight in SI units. Coefficients are provisional, not fitted."""
import numpy as np
MASS=.0027
RADIUS=.02
INERTIA=2/3*MASS*RADIUS**2
TABLE_Z=.76

def acceleration(v,omega,drag=.12,magnus=.0004):
    return np.array([0.,0.,-9.81])-drag*np.linalg.norm(v)*v+magnus*np.cross(omega,v)

def flight(position,velocity,spin,dt=.001,limit=2.):
    p=np.array(position,dtype=float);v=np.array(velocity,dtype=float);w=np.array(spin,dtype=float)
    path=[p.tolist()];net_clear=True
    for _ in range(int(limit/dt)):
        old=p.copy()
        v+=acceleration(v,w)*dt;p+=v*dt
        path.append(p.tolist())
        if old[0]<0<=p[0]:
            f=-old[0]/(p[0]-old[0]);cross=old+f*(p-old)
            if abs(cross[1])<=.7625+RADIUS and cross[2]<.9125+RADIUS:
                net_clear=False;break
        if old[2]>TABLE_Z+RADIUS>=p[2] and v[2]<0:
            f=(TABLE_Z+RADIUS-old[2])/(p[2]-old[2]);land=old+f*(p-old)
            return {"legal":bool(net_clear and 0<land[0]<=1.37 and abs(land[1])<=.7625),"landing":land.tolist(),"path":path}
    return {"legal":False,"landing":None,"path":path}
