"""Spatial serial chain with revolute joints; no muscle or balance model."""
import numpy as np

def rotation(axis,angle):
    a=np.asarray(axis,dtype=float);norm=np.linalg.norm(a)
    if norm<1e-12: raise ValueError("Zero joint axis")
    x,y,z=a/norm
    K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+np.sin(angle)*K+(1-np.cos(angle))*(K@K)

def forward(angles,axes,links):
    if not len(angles)==len(axes)==len(links): raise ValueError("Joint count mismatch")
    R=np.eye(3);p=np.zeros(3);origins=[];world_axes=[]
    for q,a,l in zip(angles,axes,links):
        a=np.asarray(a,dtype=float);origins.append(p.copy());world_axes.append(R@(a/np.linalg.norm(a)))
        R=R@rotation(a,q);p=p+R@np.asarray(l)
    J=np.column_stack([np.cross(a,p-o) for a,o in zip(world_axes,origins)])
    return p,R,J

def inverse_position(target,initial,axes,links,lower,upper,iterations=100):
    q=np.clip(np.asarray(initial,dtype=float),lower,upper)
    for _ in range(iterations):
        p,R,J=forward(q,axes,links);err=np.asarray(target)-p
        if np.linalg.norm(err)<1e-4: break
        dq=J.T@np.linalg.solve(J@J.T+.001*np.eye(3),err)
        q=np.clip(q+np.clip(dq,-.2,.2),lower,upper)
    p,_,_=forward(q,axes,links)
    return {"angles_rad":q.tolist(),"error_m":float(np.linalg.norm(np.asarray(target)-p))}
