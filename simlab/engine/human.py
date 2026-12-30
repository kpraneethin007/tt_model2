"""Initial planar serial-chain kinematics; not a full human dynamics model."""
import numpy as np

def racket_state(angles,angular_rates,lengths):
    q=np.cumsum(np.asarray(angles,dtype=float))
    dq=np.cumsum(np.asarray(angular_rates,dtype=float))
    l=np.asarray(lengths,dtype=float)
    if not len(q)==len(dq)==len(l): raise ValueError("Length mismatch")
    position=np.array([np.sum(l*np.cos(q)),np.sum(l*np.sin(q))])
    velocity=np.array([-np.sum(l*np.sin(q)*dq),np.sum(l*np.cos(q)*dq)])
    return position,velocity
