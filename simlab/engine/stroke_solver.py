"""Rank racket candidates by target accuracy and simulated robustness."""
import numpy as np
from .optimizer import sweep
from .robustness import evaluate

def solve(position,velocity,spin,target,equipment,top_k=5,trials=30,seed=7):
    candidates=sweep(position,velocity,spin,target,equipment)
    ranked=[]
    for c in candidates[:top_k]:
        a=np.radians(c["tilt"])
        robust=evaluate(position,velocity,spin,target,equipment,[c["speed"],0,c["lift"]],[np.cos(a),0,np.sin(a)],n=trials,seed=seed)
        ranked.append({**c,**robust})
    return sorted(ranked,key=lambda c:(-c["legal_fraction"],c["mean_target_error_m"] if c["mean_target_error_m"] is not None else float("inf")))
