"""Compare gravity-only launch baseline against extended flight with identical initial state."""
import numpy as np
from .legacy_adapter import ballistic_launch
from .ball import flight

def compare(position,target,time_s,spin=(0,0,0)):
    v=ballistic_launch(position,target,time_s)
    result=flight(position,v,spin)
    landing=result["landing"]
    return {"launch_m_s":v.tolist(),"baseline_target_m":list(target),"extended_landing_m":landing,"extended_legal":result["legal"],"target_error_m":None if landing is None else float(np.linalg.norm(np.asarray(landing[:2])-np.asarray(target[:2]))),"path":result["path"]}
