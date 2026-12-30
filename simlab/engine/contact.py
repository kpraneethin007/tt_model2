"""Rigid moving-plane impulse model with Coulomb-limited tangential impulse."""
import numpy as np
from .ball import MASS,RADIUS,INERTIA

def impact(velocity,spin,racket_velocity,normal,equipment):
    v=np.asarray(velocity,dtype=float);w=np.asarray(spin,dtype=float)
    n=np.asarray(normal,dtype=float);norm=np.linalg.norm(n)
    if norm<1e-9: raise ValueError("Zero normal")
    n=n/norm;r=-RADIUS*n
    rel=v+np.cross(w,r)-np.asarray(racket_velocity)
    vn=float(rel@n)
    if vn>=0: raise ValueError("Ball is separating")
    jn=-(1+equipment.restitution)*MASS*vn
    tangent=rel-vn*n
    jt=-tangent/(1/MASS+RADIUS**2/INERTIA)
    mag=np.linalg.norm(jt)
    if mag>equipment.friction*jn: jt*=equipment.friction*jn/mag
    impulse=jn*n+jt
    return v+impulse/MASS,w+np.cross(r,impulse)/INERTIA
