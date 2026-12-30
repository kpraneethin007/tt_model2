"""Deterministic racket parameter sweep; ranks legal returns by target error."""
import itertools
import numpy as np
from .contact import impact
from .ball import flight

def sweep(position,velocity,spin,target,equipment,speeds=(3,6,9),tilts=(-15,0,15),lifts=(2,5,8)):
    results=[]
    for speed,tilt,lift in itertools.product(speeds,tilts,lifts):
        a=np.radians(tilt)
        try: v,w=impact(velocity,spin,[speed,0,lift],[np.cos(a),0,np.sin(a)],equipment)
        except ValueError: continue
        result=flight(position,v,w)
        if result["legal"]:
            error=float(np.linalg.norm(np.array(result["landing"][:2])-np.asarray(target)))
            results.append({"speed":speed,"tilt":tilt,"lift":lift,"error_m":error,"outgoing_velocity":v.tolist(),"spin_rad_s":w.tolist(),"landing":result["landing"]})
    return sorted(results,key=lambda x:x["error_m"])
