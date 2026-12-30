"""Bridge original TT Analytics centimetre coordinates to SimLab SI coordinates."""
import numpy as np
from ttanalytics.synthetic import _flight, Camera, simulate_rally

def to_legacy(position):
    return (np.asarray(position,dtype=float)-np.array([-1.37,-.7625,.76]))*100

def from_legacy(position):
    return np.asarray(position,dtype=float)/100+np.array([-1.37,-.7625,.76])

def ballistic_launch(position,target,time_s):
    if not np.isfinite(time_s) or time_s<=0: raise ValueError("Positive flight time required")
    return _flight(to_legacy(position),to_legacy(target),time_s)/100

def project(camera,positions):
    return camera.project(to_legacy(positions))

def synthetic_rally(shots,fps,seed=0):
    p,frames,bounces=simulate_rally(shots,fps,seed)
    return from_legacy(p),frames,from_legacy(np.column_stack([bounces,np.zeros(len(bounces))])) if bounces else np.empty((0,3))
