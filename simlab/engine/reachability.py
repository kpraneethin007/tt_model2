"""Check contact position and linear racket velocity against a bounded serial chain."""
import numpy as np
from .kinematics3d import inverse_position,forward

def assess(target,velocity,initial,axes,links,lower,upper,rate_limits):
    result=inverse_position(target,initial,axes,links,lower,upper)
    q=result["angles_rad"];p,R,J=forward(q,axes,links)
    limits=np.asarray(rate_limits,dtype=float)
    if len(limits)!=len(q) or np.any(limits<=0): raise ValueError("Invalid rate limits")
    desired=np.asarray(velocity,dtype=float)
    rates=np.zeros(len(q))
    # Projected gradient on bounded least squares.
    step=1/(np.linalg.norm(J,2)**2+1e-9)
    for _ in range(300):
        rates=np.clip(rates-step*J.T@(J@rates-desired),-limits,limits)
    error=float(np.linalg.norm(J@rates-desired))
    return {**result,"rates_rad_s":rates.tolist(),"velocity_error_m_s":error,"position_velocity_feasible":bool(result["error_m"]<.01 and error<.2),"orientation_checked":False}
