"""Fit effective restitution from measured normal impacts; no brand assumptions."""
import numpy as np

def fit_restitution(incoming,outgoing):
    x=np.asarray(incoming,dtype=float);y=np.asarray(outgoing,dtype=float)
    if x.shape!=y.shape or x.ndim!=1 or len(x)<2 or not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(x<=0) or np.any(y<0):
        raise ValueError("Need paired positive incoming and nonnegative outgoing normal speeds")
    e=float(np.clip(x@y/(x@x),0,1))
    residual=y-e*x
    return {"restitution":e,"rmse_m_s":float(np.sqrt(np.mean(residual**2))),"samples":len(x),"speed_range_m_s":[float(x.min()),float(x.max())]}
